import json
import asyncio
import os
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch
from uuid import uuid4

from pydantic import ValidationError
import httpx

from app.job_execution import JobAborted, JobExecution, current_execution
from app.llm_client import ModelResponseFormatError
from app.models import LLMCallMetrics, ResearchRequest
from app.research_skills import load_skills
from app.research_tools import MAX_TOOL_CALLS, ResearchTools, ToolAction
from app.rubric import RUBRIC_CRITERIA


SNAPSHOT = {"snapshot_id": "frozen-test", "query": "test mechanism", "metadata": {}, "papers": [
    {"title": "Mechanism study", "abstract": "A study of the mechanism and control groups.",
     "authors": [], "url": "https://example.invalid/study"}]}
DOCUMENT = {"id": "D1", "chunks": [
    {"id": "C1", "text": "Initial selected passage.", "page": 1, "start": 0, "kind": "paragraph"},
    {"id": "C2", "text": "Mechanism evidence outside the initial selected passage.", "page": 2, "start": 0, "kind": "paragraph"},
    {"id": "C3", "text": "Control group results in table.", "page": 3, "start": 0, "kind": "table"},
]}


class StubLLM:
    def __init__(self, execution):
        self.execution = execution
        self.calls = []
        self.sent = []
        self.response_models = {}
        self.prompt_tokens = self.completion_tokens = self.total_tokens = 0
        self.evidence_id = "C2"
        self.ready_immediately = False
        self.block_plans = False
        self.use_four_planning_rounds = False
        self.planning_actions = []
        self.revision_outputs = []
        self.verification_outputs = []
        self.malformed_plan = False
        self.malformed_plan_once = False
        self.malformed_plan_error = "expected_top_level_json_object"
        self.plan_repairs = []
        self.specification_errors = []
        self.specification_requests = []
        self.revision_schema_failures = 0
        self.revision_prompts = []
        self.audit_rows = []
        self.final_proposal = None
        self.draft_proposal = None
        self.revised_primary_design = None
        self.review_decision = {"high_impact_defects": ["Specify a matched control group."], "revision_needed": True}
        self.verification = {"high_impact_defects": [], "revision_needed": False}

    async def complete_json(self, system, prompt, *, stage, reviewer=False, response_model=None, force_json_mode=False):
        if self.block_plans and stage.startswith("agent_plan_"):
            raise JobAborted("model_budget_exhausted")
        async def operation(limit):
            self.sent.append(stage)
            self.response_models[stage] = response_model
            if stage == "agent_specification":
                self.specification_requests.append((json.loads(prompt), force_json_mode))
                if self.specification_errors:
                    error = self.specification_errors.pop(0)
                    self.calls.append(LLMCallMetrics(
                        stage=stage, operation="completion", model="test", total_tokens=30,
                        error_type="ModelResponseFormatError", response_error=error,
                    ))
                    raise ModelResponseFormatError(error)
            if stage == "agent_revision":
                self.revision_prompts.append(json.loads(prompt))
                if self.revision_schema_failures:
                    self.revision_schema_failures -= 1
                    self.calls.append(LLMCallMetrics(
                        stage=stage, operation="completion", model="test", total_tokens=30,
                        error_type="ModelResponseFormatError", response_error="response_schema_mismatch",
                        response_validation_issues=["specification.evidence_ids: list_type"],
                    ))
                    raise ModelResponseFormatError("response_schema_mismatch")
            if stage == "agent_plan_1" and "response_repair" in json.loads(prompt):
                self.plan_repairs.append({**json.loads(prompt)["response_repair"], "force_json_mode": force_json_mode})
            if stage == "agent_plan_1" and (self.malformed_plan or
               (self.malformed_plan_once and self.sent.count(stage) == 1)):
                self.calls.append(LLMCallMetrics(
                    stage=stage, operation="completion", model="test", total_tokens=30,
                    error_type="ModelResponseFormatError", response_error=self.malformed_plan_error,
                ))
                raise ModelResponseFormatError(self.malformed_plan_error)
            self.calls.append(LLMCallMetrics(stage=stage, operation="completion", model="test", total_tokens=30))
            if stage in getattr(self, "staged_outputs", {}):
                return self.staged_outputs[stage](json.loads(prompt))
            plans = {
                "agent_plan_1": {"evidence_gap": "Need mechanism evidence", "ready": False, "actions": [
                    {"tool": "search_document_evidence", "arguments": {"query": "mechanism"}, "reason": "Find mechanism evidence"}]},
                "agent_plan_2": {"evidence_gap": "Read the original passage", "ready": False, "actions": [
                    {"tool": "read_evidence", "arguments": {"ids": ["C2"]}, "reason": "Read the matching source"}]},
                "agent_plan_3": {"evidence_gap": "", "ready": True, "actions": []},
                "agent_specification": {"gap": "A specific mechanism gap", "question": "Does the mechanism improve outcomes?",
                    "hypothesis": "The mechanism improves the stated metric.", "mechanism": "An explicit proposed mechanism",
                    "methodology": "Compare a treatment with an appropriate control.", "baselines": ["Control"],
                    "metrics": ["Outcome change"], "limitations": ["Evidence is limited to the frozen pool."], "evidence_ids": ["C2"],
                    "primary_design": {"comparison": "matched control", "outcome": "outcome change"}},
                "agent_proposal": {"proposal": "Draft proposal with a falsifiable mechanism hypothesis and clear evidence limitations. " * 2},
                "agent_review": self.review_decision,
                "agent_revision_check": self.verification,
                "agent_revision": {"proposal": "Revised proposal specifying a matched control group and clear evidence limitations (P1). " * 2},
                "claim_evidence": {"claims": self.audit_rows},
                "evaluation": {"criterion_scores": [{"criterion": item.name, "score": item.weight / 2,
                    "level": "mid", "justification": "Limited evidence"} for item in RUBRIC_CRITERIA
                    if item.name != getattr(self, "missing_score", None)]},
            }
            plans["agent_specification"]["evidence_ids"] = [self.evidence_id]
            if hasattr(self, "schedule_repair"):
                plans["agent_specification"]["primary_design"] = self.schedule_repair["primary_design"]
                plans["agent_specification_repair"] = {**plans["agent_specification"], **self.schedule_repair}
            if self.draft_proposal:
                plans["agent_proposal"]["proposal"] = self.draft_proposal
            if self.final_proposal:
                plans["agent_revision"]["proposal"] = self.final_proposal
            plans["agent_revision"]["specification"] = {**plans["agent_specification"], "methodology": "Revised methodology with a matched control group.", "hypothesis": "The revised hypothesis isolates the matched-control comparison."}
            for stage_name in ("agent_proposal", "agent_revision"):
                plans[stage_name]["proposal"] += "\nCompare a matched control on outcome change."
            if self.revised_primary_design:
                plans["agent_revision"]["specification"]["primary_design"] = self.revised_primary_design
            if self.use_four_planning_rounds:
                plans["agent_plan_4"] = plans["agent_plan_3"]
                plans["agent_plan_3"] = {"evidence_gap": "", "ready": False, "actions": [
                    {"tool": "read_evidence", "arguments": {"ids": ["C1"]}, "reason": "Read related evidence"}]}
            if self.ready_immediately:
                plans["agent_plan_1"] = {"evidence_gap": "", "ready": True, "actions": []}
            if self.planning_actions and stage.startswith("agent_plan_"):
                turn = int(stage.rsplit("_", 1)[1]) - 1
                actions = self.planning_actions[turn:turn + 1]
                return {"evidence_gap": "", "ready": not actions, "actions": actions}
            index = self.sent.count(stage) - 1
            if stage == "agent_revision" and self.revision_outputs:
                plans[stage]["proposal"] = self.revision_outputs[index] + " Compare a matched control on outcome change."
            if stage == "agent_revision_check" and self.verification_outputs:
                return self.verification_outputs[index]
            return plans[stage]
        return await self.execution.model_call(stage, "test", [system, prompt, str(reviewer)],
                                               operation, self.calls, completion=True)


class AutonomousTest(unittest.IsolatedAsyncioTestCase):
    async def test_crossover_schedule_is_repaired_before_drafting(self):
        from app.autonomous import run_autonomous

        execution = JobExecution(uuid4(), [], AsyncMock())
        execution.delivery_quality_v4 = True
        client = StubLLM(execution)
        client.schedule_repair = {
            "primary_design": {
                "comparison": "matched control crossover", "outcome": "outcome change",
                "assessment_time": "14 days after each block",
            },
            "study_schedule": {
                "intervention_start_week": 3, "intervention_end_week": 4, "primary_arms": ["A", "B"],
                "sequences": [[{"start_week": 3, "duration_weeks": 1, "topic": "loops", "arm": "A"},
                               {"start_week": 4, "duration_weeks": 1, "topic": "functions", "arm": "B"}],
                              [{"start_week": 3, "duration_weeks": 1, "topic": "loops", "arm": "B"},
                               {"start_week": 4, "duration_weeks": 1, "topic": "functions", "arm": "A"}]],
                "assessment_anchor": "block_end", "primary_delay_days": 14, "precision_basis": "not_estimated",
                "confirmatory_analysis": {
                    "assignment_unit": "lab section", "contrast_scope": "across_sequences",
                    "included_arms": ["A", "B"], "selection_rule": "fixed",
                },
            },
        }
        client.draft_proposal = "Matched control crossover assesses outcome change 14 days after each block (P1)."
        client.review_decision = {"high_impact_defects": []}
        request = ResearchRequest(topic="Feedback and delayed outcomes", execution_mode="autonomous",
                                  generation_model="test", reviewer_model="test", embedding_model="test",
                                  tool_protocol="json", temperature=0.3)
        tools = ResearchTools(execution, SNAPSHOT, [("P1", DOCUMENT)])
        token = current_execution.set(execution)
        try:
            with (patch("app.autonomous.settings", SimpleNamespace(database_url="test", rag_enabled=True)),
                  patch("app.rag.retrieve_checkpointed", AsyncMock(return_value=SNAPSHOT)),
                  patch("app.research_tools.ResearchTools.from_snapshot", AsyncMock(return_value=tools))):
                result = await run_autonomous(client, request)
        finally:
            current_execution.reset(token)
        self.assertLess(client.sent.index("agent_specification_repair"), client.sent.index("agent_proposal"))
        self.assertEqual(result.agent_execution["specification"]["study_schedule"]["primary_delay_days"], 14)
        self.assertNotIn("structured_crossover_schedule_missing", result.agent_execution["report_quality"]["warnings"])

    async def test_abstract_effect_triggers_revision_and_schema_repair_is_bounded(self):
        from app.autonomous import run_autonomous

        snapshot = {**SNAPSHOT, "papers": [*SNAPSHOT["papers"], {
            "title": "Abstract-only study", "authors": [], "abstract": "Reported Cohen's d = 0.92.",
            "url": "https://example.invalid/abstract",
        }]}
        for failures in (1, 2):
            with self.subTest(failures=failures):
                execution = JobExecution(uuid4(), [], AsyncMock())
                execution.delivery_quality_v4 = True
                client = StubLLM(execution)
                client.revision_schema_failures = failures
                client.review_decision = {"high_impact_defects": []}
                client.draft_proposal = "A matched control measures outcome change. Study reports Cohen's d = 0.92 [cite:P2]."
                request = ResearchRequest(topic="Feedback and delayed outcomes", execution_mode="autonomous",
                                          generation_model="test", reviewer_model="test", embedding_model="test",
                                          tool_protocol="json", temperature=0.3)
                tools = ResearchTools(execution, snapshot, [("P1", DOCUMENT)])
                token = current_execution.set(execution)
                try:
                    with (patch("app.autonomous.settings", SimpleNamespace(database_url="test", rag_enabled=True)),
                          patch("app.rag.retrieve_checkpointed", AsyncMock(return_value=snapshot)),
                          patch("app.research_tools.ResearchTools.from_snapshot", AsyncMock(return_value=tools))):
                        result = await run_autonomous(client, request)
                finally:
                    current_execution.reset(token)
                self.assertEqual(len(client.revision_prompts), 2)
                first, retry = client.revision_prompts
                self.assertEqual(first["effects_without_fulltext"], ["Cohen's d = 0.92 [P2]"])
                self.assertEqual(retry["response_repair"]["issues"], ["specification.evidence_ids: list_type"])
                self.assertEqual(result.agent_execution["revision_count"], int(failures == 1))
                self.assertEqual("0.92" in result.proposal, failures == 2)
                if failures == 2:
                    self.assertEqual(result.delivery_status, "needs_revision")
                    self.assertEqual(result.agent_execution["revision_stop_reason"], "revision_unavailable")

    async def test_unfixed_noninferiority_and_missing_score_remain_visible(self):
        from app.autonomous import run_autonomous
        from app.partial_results import partial_result

        execution = JobExecution(uuid4(), [], AsyncMock())
        execution.delivery_quality_v4 = True
        client = StubLLM(execution)
        client.draft_proposal = (
            "For routine tasks, arm A yields delayed retention non-inferior to arm B "
            "(upper bound of the two-sided 95% CI for A−B below a pre-specified margin)."
        )
        client.final_proposal = client.draft_proposal + " Recruitment remains under discussion."
        client.review_decision = client.verification = {"high_impact_defects": [], "revision_needed": False}
        client.missing_score = RUBRIC_CRITERIA[-1].name
        request = ResearchRequest(topic="Feedback and delayed outcomes", execution_mode="autonomous",
                                  generation_model="test", reviewer_model="test", embedding_model="test",
                                  tool_protocol="json", temperature=0.3)
        tools = ResearchTools(execution, SNAPSHOT, [("P1", DOCUMENT)])
        token = current_execution.set(execution)
        try:
            with (patch("app.autonomous.settings", SimpleNamespace(database_url="test", rag_enabled=True)),
                  patch("app.rag.retrieve_checkpointed", AsyncMock(return_value=SNAPSHOT)),
                  patch("app.research_tools.ResearchTools.from_snapshot", AsyncMock(return_value=tools))):
                result = await run_autonomous(client, request)
        finally:
            current_execution.reset(token)
        self.assertIn("agent_revision_check", client.sent)
        self.assertEqual(result.agent_execution["review_status"], "issues_remain")
        self.assertIn("noninferiority_decision_rule_mismatch", result.agent_execution["report_quality"]["warnings"])
        self.assertEqual(result.delivery_status, "needs_revision")
        self.assertIsNone(result.evaluation)
        self.assertEqual(result.agent_execution["evaluation_status"], "incomplete")
        artifacts = partial_result({"id": execution.job_id, "status": "succeeded", "progress": execution.progress})
        self.assertEqual(artifacts["evaluation_status"], "incomplete")

    async def test_explicit_direction_conflict_triggers_revision_and_verification(self):
        from app.autonomous import run_autonomous

        execution = JobExecution(uuid4(), [], AsyncMock())
        execution.delivery_quality_v4 = True
        client = StubLLM(execution)
        client.draft_proposal = (
            "The proposal evaluates a delayed outcome against a matched control (P1). "
            "Falsified if the CI excludes zero in the predicted direction."
        )
        client.review_decision = {"high_impact_defects": [], "revision_needed": False}
        request = ResearchRequest(topic="Feedback and delayed outcomes", execution_mode="autonomous",
                                  generation_model="test", reviewer_model="test", embedding_model="test",
                                  tool_protocol="json", temperature=0.3)
        tools = ResearchTools(execution, SNAPSHOT, [("P1", DOCUMENT)])
        token = current_execution.set(execution)
        try:
            with (patch("app.autonomous.settings", SimpleNamespace(database_url="test", rag_enabled=True)),
                  patch("app.rag.retrieve_checkpointed", AsyncMock(return_value=SNAPSHOT)),
                  patch("app.research_tools.ResearchTools.from_snapshot", AsyncMock(return_value=tools))):
                result = await run_autonomous(client, request)
        finally:
            current_execution.reset(token)
        self.assertEqual(result.agent_execution["revision_count"], 1)
        self.assertIn("agent_revision_check", client.sent)
        self.assertNotIn("hypothesis_decision_direction_conflict", result.agent_execution["report_quality"]["warnings"])

    async def test_overlong_draft_checks_revised_body_and_stops_at_repeated_draft(self):
        from app.autonomous import run_autonomous

        for mode in ("shortened", "still_long", "design_changed"):
            with self.subTest(mode=mode):
                execution = JobExecution(uuid4(), [], AsyncMock())
                execution.delivery_quality_v4 = True
                client = StubLLM(execution)
                client.draft_proposal = ("Evidence-supported design (P1). " + "detail " * 2600)
                client.review_decision = {"high_impact_defects": [], "revision_needed": False}
                if mode == "still_long":
                    client.final_proposal = client.draft_proposal
                if mode == "design_changed":
                    client.revised_primary_design = {"comparison": "matched control", "outcome": "day 14 score"}
                request = ResearchRequest(
                    topic="Feedback and delayed outcomes", execution_mode="autonomous", tool_protocol="json",
                    generation_model="test", reviewer_model="test", embedding_model="test", temperature=0.3,
                )
                tools = ResearchTools(execution, SNAPSHOT, [("P1", DOCUMENT)])
                token = current_execution.set(execution)
                try:
                    with (patch("app.autonomous.settings", SimpleNamespace(database_url="test", rag_enabled=True)),
                          patch("app.rag.retrieve_checkpointed", AsyncMock(return_value=SNAPSHOT)),
                          patch("app.research_tools.ResearchTools.from_snapshot", AsyncMock(return_value=tools))):
                        result = await run_autonomous(client, request)
                finally:
                    current_execution.reset(token)
                quality = result.agent_execution["report_quality"]
                self.assertEqual(client.sent.count("agent_revision"), 2 if mode == "still_long" else 1)
                if mode == "still_long":
                    self.assertEqual(result.agent_execution["revision_stop_reason"], "repeated_draft")
                    self.assertNotIn("agent_revision_check", client.sent)
                    self.assertEqual(result.agent_execution["revision_history"][0]["local_rejection"]["reasons"],
                                     ["proposal_exceeds_body_limit"])
                self.assertEqual("proposal_exceeds_body_limit" in quality["warnings"], mode != "shortened")
                self.assertEqual(quality["body_length"]["limit"], 2500)
                if mode == "shortened":
                    self.assertEqual(result.delivery_status, "ready")
                    self.assertIn("agent_revision_check", client.sent)
                else:
                    self.assertEqual(result.delivery_status, "needs_revision")
                if mode == "design_changed":
                    self.assertEqual(result.agent_execution["revision_count"], 0)
                    self.assertEqual(result.agent_execution["specification"]["primary_design"]["outcome"], "outcome change")

    async def test_planning_can_continue_past_four_rounds_and_stops_when_results_repeat(self):
        from app.autonomous import run_autonomous

        request = ResearchRequest(topic="Feedback and delayed outcomes", execution_mode="autonomous",
                                  generation_model="test", reviewer_model="test", embedding_model="test",
                                  tool_protocol="json", temperature=0.3)
        for repeated in (False, True):
            with self.subTest(repeated=repeated):
                execution = JobExecution(uuid4(), [], AsyncMock())
                client = StubLLM(execution)
                client.planning_actions = [
                    {"tool": "read_evidence", "arguments": {"ids": [key]}, "reason": "Read evidence"}
                    for key in ("C1", "C2", "C3")
                ] + [{"tool": "inspect_visual", "arguments": {"ids": ["C3"]}, "reason": "Inspect the table"}]
                if repeated:
                    client.planning_actions[1] = {**client.planning_actions[0], "return_bytes": 9000}
                tools = ResearchTools(execution, SNAPSHOT, [("P1", DOCUMENT)])
                token = current_execution.set(execution)
                try:
                    with (patch("app.autonomous.settings", SimpleNamespace(database_url="test", rag_enabled=True)),
                          patch("app.rag.retrieve_checkpointed", AsyncMock(return_value=SNAPSHOT)),
                          patch("app.research_tools.ResearchTools.from_snapshot", AsyncMock(return_value=tools))):
                        if repeated:
                            client.evidence_id = "C1"
                        result = await run_autonomous(client, request)
                finally:
                    current_execution.reset(token)
                self.assertEqual("agent_plan_5" in client.sent, not repeated)
                self.assertEqual(result.agent_execution["stop_reason"], "no_new_evidence" if repeated else "evidence_ready")

    async def test_revisions_keep_the_best_reviewed_draft_and_stop_without_progress(self):
        from app.autonomous import run_autonomous

        request = ResearchRequest(topic="Feedback and delayed outcomes", execution_mode="autonomous",
                                  generation_model="test", reviewer_model="test", embedding_model="test",
                                  tool_protocol="json", temperature=0.3)
        defects = ["Specify the scoring protocol.", "Reconcile the endpoint definition.", "Account for clustering."]
        unresolved = {"high_impact_defects": defects, "revision_needed": False}
        for recovers in (True, False):
            with self.subTest(recovers=recovers):
                execution = JobExecution(uuid4(), [], AsyncMock())
                execution.delivery_quality_v4 = True
                client = StubLLM(execution)
                client.revision_outputs = [f"Complete proposed study with measurement plan version {i} (P1)." for i in range(2)]
                client.verification_outputs = [unresolved] * 2
                if recovers:
                    client.verification_outputs[-1] = client.verification
                tools = ResearchTools(execution, SNAPSHOT, [("P1", DOCUMENT)])
                token = current_execution.set(execution)
                try:
                    with (patch("app.autonomous.settings", SimpleNamespace(database_url="test", rag_enabled=True)),
                          patch("app.rag.retrieve_checkpointed", AsyncMock(return_value=SNAPSHOT)),
                          patch("app.research_tools.ResearchTools.from_snapshot", AsyncMock(return_value=tools))):
                        result = await run_autonomous(client, request)
                finally:
                    current_execution.reset(token)
                self.assertEqual(result.agent_execution["revision_count"], 2)
                self.assertEqual(client.sent.count("agent_revision_check"), 2)
                self.assertEqual(result.agent_execution["selected_revision"], 2 if recovers else 0)
                self.assertEqual(result.agent_execution["revision_stop_reason"],
                                 "no_revision_needed" if recovers else "no_verified_progress")
                self.assertEqual(result.delivery_status, "ready" if recovers else "needs_revision")
                if not recovers:
                    history = result.agent_execution["revision_history"]
                    self.assertTrue(all(not revision["accepted"] for revision in history))
                    self.assertEqual(history[-1]["remaining_defects"], defects)
                    self.assertEqual(result.agent_execution["review_status"], "issues_remain")
                    self.assertEqual(result.agent_execution["delivery_diagnostics"], {})
                self.assertIsNotNone(result.evaluation)

    async def test_budget_stop_is_durable_and_keeps_delivery_replayable(self):
        from app.autonomous import run_autonomous

        progress = []
        job_id = uuid4()
        request = ResearchRequest(topic="Test mechanism research", execution_mode="autonomous",
                                  generation_model="test", reviewer_model="test", embedding_model="test", temperature=0.3)
        for attempt in range(2):
            execution = JobExecution(job_id, progress, AsyncMock())
            execution.rag_owner = "alice"
            client = StubLLM(execution)
            client.block_plans = True
            client.evidence_id = "P1"
            tools = ResearchTools(execution, SNAPSHOT, [("P1", DOCUMENT)])
            token = current_execution.set(execution)
            try:
                with (patch("app.autonomous.settings", SimpleNamespace(database_url="test", rag_enabled=True)),
                      patch("app.rag.retrieve_checkpointed", AsyncMock(return_value=SNAPSHOT)),
                      patch("app.research_tools.ResearchTools.from_snapshot", AsyncMock(return_value=tools))):
                    result = await run_autonomous(client, request)
            finally:
                current_execution.reset(token)
            self.assertEqual(result.agent_execution["stop_reason"], "budget_reserved_for_delivery")
            if attempt:
                self.assertEqual(client.sent, [])

    async def test_real_entry_replays_branching_tools_and_revision_without_new_provider_calls(self):
        from app.pipeline import run_research_pipeline

        progress = []
        request = ResearchRequest(topic="Test mechanism research", execution_mode="autonomous",
                                  generation_model="test", reviewer_model="test", embedding_model="test", temperature=0.3)
        sent = []
        results = []
        job_id = uuid4()
        for attempt in range(2):
            execution = JobExecution(job_id, progress, AsyncMock())
            execution.rag_owner = "alice"
            client = StubLLM(execution)
            client.close = AsyncMock()
            tools = ResearchTools(execution, SNAPSHOT, [("P1", DOCUMENT)])
            token = current_execution.set(execution)
            try:
                with (patch("app.autonomous.settings", SimpleNamespace(database_url="test", rag_enabled=True)),
                      patch("app.rag.retrieve_checkpointed", AsyncMock(return_value=SNAPSHOT)),
                      patch("app.research_tools.ResearchTools.from_snapshot", AsyncMock(return_value=tools)),
                      patch("app.pipeline.resolve_options", side_effect=lambda value: value),
                      patch("app.pipeline.LLMClient", return_value=client)):
                    results.append(await run_research_pipeline(request))
            finally:
                current_execution.reset(token)
            self.assertEqual(execution.position, len(progress))
            if attempt == 0:
                sent = client.sent[:]
            else:
                self.assertEqual(client.sent, [])
        self.assertEqual(len(sent), 10)
        self.assertEqual(results[0].proposal, results[1].proposal)
        manifest = results[1].agent_execution
        self.assertEqual(manifest["revision_count"], 1)
        self.assertEqual(results[1].delivery_status, "ready")
        self.assertIn("C2", manifest["evidence_ids"])
        self.assertEqual(manifest["protocol"], "structured_next_action_json")
        self.assertEqual(manifest["usage"]["text_calls"], 10)

    async def test_claim_audit_checks_final_draft_against_read_evidence_only(self):
        from app.autonomous import run_autonomous

        fixture_path = os.path.join(os.path.dirname(__file__), "fixtures", "d2-fixed-evidence.json")
        with open(fixture_path, encoding="utf-8") as handle:
            cases = json.load(handle)["cases"]
        year = cases["dataset-attribution"]["input"]["proposal"]
        counterquote = cases["dataset-attribution"]["input"]["evidence"][0]["text"]
        negative = cases["absence-unknown"]["input"]["proposal"].split(" (P1).", 1)[0] + " (P1)."
        abstract = cases["absence-unknown"]["input"]["evidence"][0]["abstract"]
        verified = "The authors evaluated the 2017 release (P9)."
        unread = "Independent replication confirmed the endpoint (P1)."
        unread_quote = "The endpoint was replicated by an independent group."
        snapshot = {**SNAPSHOT, "papers": [
            {"title": f"Study {index}", "abstract": abstract if index == 1 else unread_quote if index == 4 else "",
             "authors": [], "url": f"https://example.invalid/study/{index}"}
            for index in range(1, 10)
        ]}
        document = {"id": "D9", "chunks": [
            {"id": "C2", "text": f"Mechanism evidence. {counterquote}", "page": 2, "kind": "paragraph", "start": 0},
        ]}
        execution = JobExecution(uuid4(), [], AsyncMock())
        tools = ResearchTools(execution, snapshot, [("P9", document)])
        client = StubLLM(execution)
        client.final_proposal = " ".join([year, negative, verified, unread])
        client.audit_rows = [
            {"claim": year, "verdict": "supported", "paper_id": "P9", "chunk_id": "C2", "excerpt": counterquote},
            {"claim": negative, "verdict": "supported", "paper_id": "P1", "excerpt": abstract},
            {"claim": verified, "verdict": "supported", "paper_id": "P9", "chunk_id": "C2", "excerpt": counterquote},
            {"claim": unread, "verdict": "supported", "paper_id": "P4", "excerpt": unread_quote},
        ]
        request = ResearchRequest(topic="Test mechanism research", execution_mode="autonomous", tool_protocol="json",
                                  generation_model="test", reviewer_model="test", embedding_model="test", temperature=0.3)
        token = current_execution.set(execution)
        try:
            with (patch("app.autonomous.settings", SimpleNamespace(database_url="test", rag_enabled=True)),
                  patch("app.rag.retrieve_checkpointed", AsyncMock(return_value=snapshot)),
                  patch("app.research_tools.ResearchTools.from_snapshot", AsyncMock(return_value=tools)),
                  patch.object(client, "complete_json", wraps=client.complete_json) as model):
                result = await run_autonomous(client, request)
        finally:
            current_execution.reset(token)
        ledger = result.claim_ledger
        self.assertEqual(result.claim_audit_status, "completed")
        self.assertEqual([entry.verdict for entry in ledger.entries],
                         ["insufficient", "insufficient", "supported", "insufficient"])
        self.assertEqual(ledger.entries[2].source.chunk_id, "C2")
        self.assertEqual(ledger.entries[2].source.paper_id, "P9")
        self.assertTrue(all(ledger.entries[index].source is None for index in (0, 1, 3)))
        self.assertEqual(result.agent_execution["delivery_status"], "needs_revision")
        self.assertIn("claims_need_verification", result.agent_execution["report_quality"]["warnings"])
        self.assertEqual(client.sent[-2:], ["claim_evidence", "evaluation"])
        audit_call = next(call for call in model.call_args_list if call.kwargs["stage"] == "claim_evidence")
        self.assertTrue(audit_call.kwargs["reviewer"])
        self.assertIn('"chunk_id": "C2"', audit_call.args[1])
        self.assertNotIn(unread_quote, audit_call.args[1])

    async def test_embedding_fallback_proceeds_to_writing_with_limited_delivery(self):
        from app.autonomous import run_autonomous

        snapshot = {**SNAPSHOT, "metadata": {"embedding_budget_exhausted": True, "ranking_mode": "keyword_only"}}
        execution = JobExecution(uuid4(), [], AsyncMock(), enforce_token_limits=False)
        tools = ResearchTools(execution, snapshot, [("P1", DOCUMENT)])
        client = StubLLM(execution)
        request = ResearchRequest(topic="Test mechanism research", execution_mode="autonomous", tool_protocol="json",
                                  generation_model="test", reviewer_model="test", embedding_model="test", temperature=0.3)
        token = current_execution.set(execution)
        try:
            with (patch("app.autonomous.settings", SimpleNamespace(database_url="test", rag_enabled=True)),
                  patch("app.rag.retrieve_checkpointed", AsyncMock(return_value=snapshot)),
                  patch("app.research_tools.ResearchTools.from_snapshot", AsyncMock(return_value=tools))):
                result = await run_autonomous(client, request)
        finally:
            current_execution.reset(token)
        self.assertIn("agent_proposal", client.sent)
        self.assertIn("agent_revision_check", client.sent)
        self.assertEqual(result.delivery_status, "limited")
        self.assertIn("embedding_budget_exhausted", result.agent_execution["report_quality"]["warnings"])
        self.assertFalse(result.agent_execution["token_limits_enabled"])

    async def test_planning_resumes_retrieval_on_retry(self):
        from app.autonomous import run_autonomous
        from app.research_tools import ActionDecision

        request = ResearchRequest(topic="Feedback and delayed outcomes", execution_mode="autonomous",
                                  generation_model="test", reviewer_model="test", embedding_model="test",
                                  tool_protocol="json", temperature=0.3)
        for error in ("expected_top_level_json_object", "response_schema_rejected"):
            with self.subTest(error=error):
                execution = JobExecution(uuid4(), [], AsyncMock())
                tools = ResearchTools(execution, SNAPSHOT, [("P1", DOCUMENT)])
                client = StubLLM(execution)
                client.malformed_plan_once = True
                client.malformed_plan_error = error
                token = current_execution.set(execution)
                try:
                    with (patch("app.autonomous.settings", SimpleNamespace(database_url="test", rag_enabled=True)),
                          patch("app.rag.retrieve_checkpointed", AsyncMock(return_value=SNAPSHOT)),
                          patch("app.research_tools.ResearchTools.from_snapshot", AsyncMock(return_value=tools))):
                        result = await run_autonomous(client, request)
                finally:
                    current_execution.reset(token)
                self.assertEqual(client.sent.count("agent_plan_1"), 2)
                self.assertIs(client.response_models["agent_plan_1"], ActionDecision)
                self.assertEqual(client.plan_repairs[0]["code"], error)
                self.assertEqual(client.plan_repairs[0]["force_json_mode"], error == "response_schema_rejected")
                self.assertIn("agent_plan_2", client.sent)
                self.assertEqual(result.agent_execution["stop_reason"], "evidence_ready")
                self.assertIn("C2", result.agent_execution["evidence_ids"])
                self.assertEqual(result.agent_execution.get("planning_schema_rejected", False),
                                 error == "response_schema_rejected")

    async def test_specification_retry_reuses_evidence_and_stops_after_two_attempts(self):
        from app.autonomous import run_autonomous

        request = ResearchRequest(topic="Feedback and delayed outcomes", execution_mode="autonomous",
                                  generation_model="test", reviewer_model="test", embedding_model="test",
                                  tool_protocol="json", temperature=0.3)
        malformed = "expected_top_level_json_object"
        cases = [
            ([malformed], False, None),
            (["response_schema_rejected"], True, None),
            ([malformed, malformed], False, "agent_specification_response_invalid"),
            (["model_refusal"], False, "agent_specification_model_refusal"),
        ]
        for errors, force_json_mode, fatal in cases:
            with self.subTest(errors=errors):
                execution = JobExecution(uuid4(), [], AsyncMock())
                tools = ResearchTools(execution, SNAPSHOT, [("P1", DOCUMENT)])
                client = StubLLM(execution)
                client.specification_errors = errors.copy()
                token = current_execution.set(execution)
                try:
                    with (patch("app.autonomous.settings", SimpleNamespace(database_url="test", rag_enabled=True)),
                          patch("app.rag.retrieve_checkpointed", AsyncMock(return_value=SNAPSHOT)) as retrieve,
                          patch("app.research_tools.ResearchTools.from_snapshot", AsyncMock(return_value=tools))):
                        if fatal:
                            with self.assertRaisesRegex(JobAborted, fatal):
                                await run_autonomous(client, request)
                        else:
                            await run_autonomous(client, request)
                        retrieve.assert_awaited_once()
                finally:
                    current_execution.reset(token)
                self.assertEqual("agent_proposal" in client.sent, fatal is None)
                if errors == ["model_refusal"]:
                    self.assertEqual(len(client.specification_requests), 1)
                    continue
                (first, first_mode), (retry, retry_mode) = client.specification_requests
                self.assertFalse(first_mode)
                self.assertEqual(retry_mode, force_json_mode)
                self.assertTrue(first["evidence"]["items"])
                self.assertEqual(first["evidence"], retry["evidence"])
                self.assertEqual(retry["response_repair"]["code"], errors[0])

    async def test_invalid_planning_response_keeps_writing_without_replaying_provider_calls(self):
        from app.autonomous import Proposal, ResearchSpecification, RevisedProposal, ReviewDecision, run_autonomous

        progress = []
        job_id = uuid4()
        request = ResearchRequest(topic="Test mechanism research", execution_mode="autonomous", tool_protocol="json",
                                  generation_model="test", reviewer_model="test", embedding_model="test", temperature=0.3)
        for replay in (False, True):
            execution = JobExecution(job_id, progress, AsyncMock())
            tools = ResearchTools(execution, SNAPSHOT, [])
            client = StubLLM(execution)
            client.evidence_id = "P1"
            client.malformed_plan = True
            token = current_execution.set(execution)
            try:
                with (patch("app.autonomous.settings", SimpleNamespace(database_url="test", rag_enabled=True)),
                      patch("app.rag.retrieve_checkpointed", AsyncMock(return_value=SNAPSHOT)),
                      patch("app.research_tools.ResearchTools.from_snapshot", AsyncMock(return_value=tools))):
                    result = await run_autonomous(client, request)
            finally:
                current_execution.reset(token)
            self.assertEqual(execution.position, len(progress))
            self.assertEqual(result.delivery_status, "limited")
            self.assertEqual(result.agent_execution["stop_reason"], "planning_response_invalid")
            self.assertEqual(result.agent_execution["planning_response_error"], "expected_top_level_json_object")
            self.assertIn("planning_response_invalid", result.agent_execution["report_quality"]["warnings"])
            self.assertEqual([step["tool"] for step in result.agent_execution["actions"]], ["read_papers"])
            if replay:
                self.assertEqual(client.sent, [])
            else:
                self.assertEqual(client.sent.count("agent_plan_1"), 2)
                self.assertNotIn("agent_plan_2", client.sent)
                self.assertIn("agent_proposal", client.sent)
                self.assertIn("agent_revision_check", client.sent)
                self.assertIs(client.response_models["agent_specification"], ResearchSpecification)
                self.assertIs(client.response_models["agent_proposal"], Proposal)
                self.assertIs(client.response_models["agent_revision"], RevisedProposal)
                self.assertIs(client.response_models["agent_review"], ReviewDecision)
                self.assertIs(client.response_models["agent_revision_check"], ReviewDecision)

    async def test_autonomous_scores_after_ten_text_calls(self):
        from app.autonomous import run_autonomous

        execution = JobExecution(uuid4(), [], AsyncMock(), enforce_token_limits=False)
        execution.delivery_quality_v4 = True
        tools = ResearchTools(execution, SNAPSHOT, [("P1", DOCUMENT)])
        client = StubLLM(execution)
        client.use_four_planning_rounds = True
        request = ResearchRequest(topic="Test mechanism research", execution_mode="autonomous", tool_protocol="json",
                                  generation_model="test", reviewer_model="test", embedding_model="test", temperature=0.3)
        token = current_execution.set(execution)
        try:
            with (patch("app.autonomous.settings", SimpleNamespace(database_url="test", rag_enabled=True)),
                  patch("app.rag.retrieve_checkpointed", AsyncMock(return_value=SNAPSHOT)),
                  patch("app.research_tools.ResearchTools.from_snapshot", AsyncMock(return_value=tools))):
                result = await run_autonomous(client, request)
        finally:
            current_execution.reset(token)
        self.assertEqual(len(client.sent), 11)
        self.assertEqual(client.sent[-2:], ["claim_evidence", "evaluation"])
        self.assertIsNotNone(result.evaluation)

    async def test_audit_takes_priority_over_scoring_under_budget_pressure(self):
        from app.autonomous import run_autonomous

        progress = []
        job_id = uuid4()
        request = ResearchRequest(topic="Test mechanism research", execution_mode="autonomous", tool_protocol="json",
                                  generation_model="test", reviewer_model="test", embedding_model="test", temperature=0.3)
        for attempt in range(2):
            execution = JobExecution(job_id, progress, AsyncMock(), call_budget=9)
            tools = ResearchTools(execution, SNAPSHOT, [("P1", DOCUMENT)])
            client = StubLLM(execution)
            token = current_execution.set(execution)
            try:
                with (patch("app.autonomous.settings", SimpleNamespace(database_url="test", rag_enabled=True)),
                      patch("app.rag.retrieve_checkpointed", AsyncMock(return_value=SNAPSHOT)),
                      patch("app.research_tools.ResearchTools.from_snapshot", AsyncMock(return_value=tools))):
                    result = await run_autonomous(client, request)
            finally:
                current_execution.reset(token)
            self.assertEqual(result.claim_ledger.audit_status, "completed")
            self.assertIsNone(result.evaluation)
            self.assertEqual(result.delivery_status, "ready")
            self.assertEqual(result.agent_execution["delivery_diagnostics"], {"evaluation": "model_budget_exhausted"})
            self.assertEqual(execution.position, len(progress))
            self.assertEqual(len(client.sent), 0 if attempt else 9)
        self.assertTrue(any(item["name"] == "artifact:evaluation_unavailable" for item in progress))

    async def test_revision_gate_keeps_readable_reports_and_rejects_invalid_reviews(self):
        from app.autonomous import run_autonomous
        from app.models import ResearchResult

        invalid_width = "The \u00b13 margin is narrower than the \u00b12 margin."
        accepted_width = "The \u00b12 margin is narrower than the \u00b13 margin."
        request = ResearchRequest(topic="Test mechanism research", execution_mode="autonomous", tool_protocol="json",
                                  generation_model="test", reviewer_model="test", embedding_model="test", temperature=0.3)
        cases = [
            ({"high_impact_defects": [invalid_width], "revision_needed": True, "primary_design_change_needed": True},
             None, "limited", "invalid_review_assertion"),
            ({"high_impact_defects": [accepted_width]}, None, "needs_revision", "review_defects_remain"),
            ({"high_impact_defects": [], "revision_needed": True}, None, "ready", None),
            ({"high_impact_defects": [], "unresolved_requirements": ["Collect follow-up data."]},
             None, "needs_revision", "unresolved_design_requirements"),
            ({"high_impact_defects": "invalid"}, None, "needs_revision", "revision_verification_incomplete"),
            (None, "An unread citation (P999) appears in this otherwise complete revised proposal.", "needs_revision",
             "revision_verification_incomplete"),
        ]
        for verification, proposal, status, warning in cases:
            with self.subTest(verification=verification, proposal=proposal):
                execution = JobExecution(uuid4(), [], AsyncMock())
                tools = ResearchTools(execution, SNAPSHOT, [("P1", DOCUMENT)])
                client = StubLLM(execution)
                client.final_proposal = proposal
                if verification is not None:
                    client.verification = verification
                token = current_execution.set(execution)
                try:
                    with (patch("app.autonomous.settings", SimpleNamespace(database_url="test", rag_enabled=True)),
                          patch("app.rag.retrieve_checkpointed", AsyncMock(return_value=SNAPSHOT)),
                          patch("app.research_tools.ResearchTools.from_snapshot", AsyncMock(return_value=tools))):
                        result = await run_autonomous(client, request)
                finally:
                    current_execution.reset(token)
                self.assertEqual(result.delivery_status, status)
                quality_warnings = result.agent_execution["report_quality"]["warnings"]
                if warning is not None:
                    self.assertIn(warning, quality_warnings)
                else:
                    self.assertEqual(quality_warnings, [])
                if verification is not None and verification.get("high_impact_defects") in ([], [invalid_width]):
                    self.assertEqual(client.sent.count("agent_revision"), 1)
                    normalized = result.agent_execution["revision_verification"]
                    self.assertFalse(normalized["revision_needed"])
                    self.assertFalse(normalized["primary_design_change_needed"])
                self.assertNotIn("P999", result.proposal)
                if proposal:
                    self.assertTrue(result.proposal.startswith("Draft proposal"))
                    self.assertEqual(result.agent_execution["revision_count"], 0)
                    self.assertNotIn("agent_revision_check", client.sent)
                serialized = result.model_dump(exclude={"delivery_status"})
                self.assertEqual(ResearchResult.model_validate(serialized).delivery_status, status)

    async def test_coordinator_resumes_reads_and_reports_the_oversized_id_as_unread(self):
        from app.autonomous import run_autonomous

        first = {**SNAPSHOT["papers"][0], "abstract": "校准🧪" * 3000}
        second = {**SNAPSHOT["papers"][0], "url": "https://example.invalid/second"}
        snapshot = {**SNAPSHOT, "papers": [first, second]}
        execution = JobExecution(uuid4(), [], AsyncMock())
        client = StubLLM(execution)
        client.ready_immediately = True
        client.evidence_id = "P2"
        client.final_proposal = "Propose a matched control comparison with an explicit evidence limitation (P2)."
        tools = ResearchTools(execution, snapshot, [])
        request = ResearchRequest(topic="Test mechanism research", execution_mode="autonomous", tool_protocol="json",
                                  generation_model="test", reviewer_model="test", embedding_model="test", temperature=0.3)
        token = current_execution.set(execution)
        try:
            with (patch("app.autonomous.settings", SimpleNamespace(database_url="test", rag_enabled=True)),
                  patch("app.rag.retrieve_checkpointed", AsyncMock(return_value=snapshot)),
                  patch("app.research_tools.ResearchTools.from_snapshot", AsyncMock(return_value=tools))):
                result = await run_autonomous(client, request)
        finally:
            current_execution.reset(token)
        manifest = result.agent_execution
        self.assertEqual(manifest["evidence_ids"], ["P2"])
        self.assertEqual(manifest["pending_read_ids"], ["P1"])
        self.assertEqual(manifest["oversized_read_ids"], ["P1"])
        self.assertEqual(manifest["stop_reason"], "read_incomplete")
        self.assertIn("requested_evidence_unread", manifest["report_quality"]["warnings"])
        self.assertEqual([step["tool"] for step in manifest["actions"]], ["read_papers", "read_papers"])

    async def test_gateway_rejects_foreign_ids_paths_and_invalid_visual_types(self):
        tools = ResearchTools(JobExecution(uuid4(), [], AsyncMock()), SNAPSHOT, [("P1", DOCUMENT)])
        for tool, arguments in (("read_papers", {"ids": ["P999"]}), ("read_evidence", {"ids": ["foreign"]}),
                                ("inspect_visual", {"ids": ["C2"]})):
            with self.assertRaises(ValueError):
                await tools.call(ToolAction(tool=tool, arguments=arguments, reason="Test access boundary"))
        with self.assertRaises(ValidationError):
            await tools.call(ToolAction(tool="read_evidence", arguments={"ids": ["C2"], "path": "outside"}, reason="Invalid path"))
        with self.assertRaises(ValidationError):
            ToolAction(tool="shell", arguments={}, reason="Unknown tool")

    async def test_full_document_search_and_return_budget_and_loop_detection(self):
        tools = ResearchTools(JobExecution(uuid4(), [], AsyncMock()), SNAPSHOT, [("P1", DOCUMENT)])
        action = ToolAction(tool="search_document_evidence", arguments={"query": "mechanism"}, reason="Find body evidence", return_bytes=1024)
        result = await tools.call(action)
        self.assertEqual(result["items"][0]["id"], "C2")
        self.assertLessEqual(len(json.dumps(result, ensure_ascii=False).encode()), 1024)
        self.assertEqual((await tools.call(action))["status"], "repeated_action")
        tools.count = MAX_TOOL_CALLS
        with self.assertRaisesRegex(JobAborted, "tool_budget_exhausted"):
            await tools.call(action)

    async def test_owner_checked_before_loading_documents(self):
        execution = JobExecution(uuid4(), [], AsyncMock())
        execution.rag_owner = "alice"
        with patch("app.rag_store.frozen", AsyncMock(side_effect=ValueError("not owned"))) as frozen:
            with self.assertRaises(ValueError):
                await ResearchTools.from_snapshot(execution, "foreign-snapshot")
            frozen.assert_awaited_once_with("alice", "foreign-snapshot")

    async def test_provider_limits_are_shared_with_nested_execution(self):
        root = JobExecution(uuid4(), [], AsyncMock(), enforce_token_limits=False)
        root.agent_budget = True
        root.agent_embedding_call_budget = 4
        root.progress.append({"name": "rag_retrieval", "children": [{"name": f"embed-{i}", "output": {
            "trace": {"operation": "embedding", "total_tokens": 10}}} for i in range(4)]})
        child = JobExecution(root.job_id, [], AsyncMock())
        child.budget_root = root
        operation = AsyncMock()
        with self.assertRaisesRegex(JobAborted, "model_budget_exhausted"):
            await child.model_call("extra", "test", ["query"], operation, [], completion=False)
        operation.assert_not_awaited()

    def test_skills_are_versioned_and_unknown_names_are_rejected(self):
        text, versions = load_skills(["research-design"])
        self.assertIn("ResearchSpecification", text)
        self.assertEqual(len(versions["research-design"]), 64)
        with self.assertRaises(ValueError):
            load_skills(["../paper-injected-rule"])

    def test_autonomous_experiments_and_baselines_require_separate_protocol(self):
        for extra in ({"condition": "baseline_with_retrieval"}, {"experiment_id": "batch"}, {"target_revision": True}):
            with self.assertRaises(ValidationError):
                ResearchRequest(topic="Test research", execution_mode="autonomous", **extra)


@unittest.skipUnless(os.getenv("RESEARCH_TEST_DATABASE_URL"), "Requires a disposable PostgreSQL database")
class AutonomousDatabaseTest(unittest.TestCase):
    def test_queue_worker_stores_autonomous_result_and_owner_artifacts(self):
        with asyncio.Runner(loop_factory=asyncio.SelectorEventLoop if sys.platform == "win32" else None) as runner:
            runner.run(self.exercise_queue())

    async def exercise_queue(self):
        from dataclasses import replace
        from app import job_store, rag_store, worker
        import app.main as api
        from app.models import Paper

        config = replace(job_store.settings, database_url=os.environ["RESEARCH_TEST_DATABASE_URL"],
                         research_proxy_token=None, rag_enabled=True, staged_proposal=False)
        owner = f"autonomous-{uuid4()}"
        snapshot_id = f"rag-{uuid4()}"
        paper = Paper.model_validate(SNAPSHOT["papers"][0])

        def client_factory(**kwargs):
            client = StubLLM(current_execution.get())
            client.close = AsyncMock()
            client.ready_immediately = True
            client.evidence_id = "P1"
            return client

        with (patch("app.job_store.settings", config), patch("app.worker.settings", config),
              patch("app.main.settings", config), patch("app.autonomous.settings", config),
              patch("app.pipeline.LLMClient", side_effect=client_factory),
              patch("app.pipeline.resolve_options", side_effect=lambda value: value),
              patch("app.worker.resolve_options", side_effect=lambda value: value),
              patch("app.job_store.resolve_options", side_effect=lambda value: value),
              patch("app.worker.connection_for", return_value={"api_key": "test", "base_url": "http://invalid"}),
              patch("app.worker.config_version", return_value="test-code"),
              patch("app.main.config_version", return_value="test-code")):
            await job_store.migrate()
            pool = await rag_store.save_pool(owner, owner, "test mechanism", [paper], {})
            snapshot = {"snapshot_id": snapshot_id, "query": "test mechanism", "metadata": {},
                        "papers": [paper.model_dump(mode="json")]}
            await rag_store.publish(owner, owner, pool["id"], "test-rank", snapshot, [paper])
            api.app.dependency_overrides[api.research_owner] = lambda: owner
            try:
                async with httpx.AsyncClient(transport=httpx.ASGITransport(app=api.app), base_url="http://test") as client:
                    response = await client.post("/api/research/jobs", headers={"Idempotency-Key": owner}, json={
                        "topic": "Test mechanism research", "execution_mode": "autonomous",
                        "generation_model": "test", "reviewer_model": "test", "embedding_model": "test",
                        "temperature": 0.3, "retrieval_mode": "frozen", "retrieval_snapshot_id": snapshot_id})
                    self.assertEqual(response.status_code, 202, response.text)
                    job_id = response.json()["id"]
                    job = await job_store.claim()
                    self.assertEqual(str(job["id"]), job_id)
                    await worker.execute_job(job)
                    status = await client.get(f"/api/research/jobs/{job_id}")
                    self.assertEqual(status.json()["status"], "succeeded", status.text)
                    result = await client.get(f"/api/research/jobs/{job_id}/result")
                    self.assertEqual(result.status_code, 200, result.text)
                    self.assertIn("Revised proposal", result.json()["proposal"])
                    self.assertEqual(result.json()["agent_execution"]["evidence_ids"], ["P1"])
                    self.assertEqual(result.json()["delivery_status"], "limited")
                    artifacts = await client.get(f"/api/research/jobs/{job_id}/artifacts")
                    self.assertTrue(artifacts.json()["artifacts"])
                    api.app.dependency_overrides[api.research_owner] = lambda: "other-owner"
                    denied = await client.get(f"/api/research/jobs/{job_id}/artifacts")
                    self.assertEqual(denied.status_code, 404)
            finally:
                api.app.dependency_overrides.pop(api.research_owner, None)
