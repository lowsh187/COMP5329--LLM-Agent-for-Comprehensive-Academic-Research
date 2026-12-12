import asyncio
import json
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch
from uuid import uuid4

from pydantic import ValidationError

from app.rubric import RUBRIC_CRITERIA
from app.autonomous import (
    CourseDateSpecification, InvalidProposalPatch, MethodAwareSpecification, NoninferiorityDesign,
    PrimaryDesign, ProposalPatch, StagedSpecification,
    merge_specification_patch, run_autonomous,
)
from app.claim_ledger import AuditedClaim
from app.job_execution import JobExecution, current_execution
from app.models import ResearchRequest
from app.proposal_workflow import SectionPatch, apply_sections, select_evidence, version
from app.rag import LiteratureUnavailable
from app.report_quality import measure_proposal
from app.research_tools import ResearchTools, ToolAction
from app.study_schedule import assessment_event_days
from test_autonomous import DOCUMENT, SNAPSHOT, StubLLM


SPEC = {
    "gap": "A study of the available comparison", "question": "Does the mechanism improve outcomes?",
    "hypothesis": "The mechanism improves outcome change.", "mechanism": "Treatment uptake",
    "methodology": "Compare a matched control on outcome change.", "baselines": ["Control"],
    "metrics": ["Outcome change"], "limitations": ["Evidence is limited"], "evidence_ids": ["C2"],
    "primary_design": {"comparison": "matched control", "outcome": "outcome change"},
    "study_schedule": None, "exploratory_hypotheses": [], "competing_explanations": ["Practice"],
    "falsifying_result": "The estimated effect is negative with a precise interval.",
    "target_population": "Learners", "estimand": "Treatment minus control", "data_granularity": "Learner",
    "analysis_model": "Difference in means", "interaction_terms": [], "aggregation_weights": None,
    "sample_size_basis": None, "unknown_requirements": ["Recruitment"],
}

SCHEDULE = {
    "intervention_start_week": 1, "intervention_end_week": 8, "primary_arms": ["automated", "human"],
    "sequences": [
        [{"start_week": 1 + 2 * i, "duration_weeks": 2, "arm": arm, "topic": f"Topic {i}"}
         for i in range(4)] for arm in ("automated", "human")
    ],
    "assessment_anchor": "block_end", "primary_delay_days": 14, "precision_basis": "not_estimated",
    "allocation_design": "parallel", "confirmatory_analysis": {
        "assignment_unit": "lab section", "contrast_scope": "parallel_groups",
        "included_arms": ["automated", "human"], "selection_rule": "fixed",
    },
}


def calendar_rows(*, separate):
    return [{"sequence": sequence, "block_start_week": block["start_week"], "kind": kind,
             "day": 7 * (block["start_week"] - 1 + block["duration_weeks"]) + offset,
             "start_minute": minute, "duration_minutes": 30}
            for sequence, blocks in enumerate(SCHEDULE["sequences"], 1) for block in blocks
            for kind, offset, minute in (("immediate", 0, 600), ("delayed", 14, 660 if separate else 600))]


class ProposalWorkflowTest(unittest.TestCase):
    def test_course_end_week_and_calendar_day_agree_with_the_primary_outcome(self):
        timing = "14 days after the end of week 8 (end of the final instructional block); calendar day 70"
        spec = CourseDateSpecification.model_validate({
            **SPEC, "research_method": "scheduled_intervention",
            "study_schedule": SCHEDULE | {"assessment_anchor": "course_end"},
            "primary_design": SPEC["primary_design"] | {"assessment_time": timing},
        })
        fixed = spec.normalize_assessment("en")
        self.assertEqual(fixed.primary_design.assessment_time, "14 days after the end of the course")
        self.assertEqual(fixed.plan_findings(), [])
        for conflict in (timing.replace("day 70", "day 69"), timing.replace("week 8", "week 7"),
                         timing.replace("14 days", "13 days"),
                         "14 days after the end of the course; calendar day 69"):
            with self.subTest(conflict=conflict):
                candidate = spec.model_copy(update={
                    "primary_design": spec.primary_design.model_copy(update={"assessment_time": conflict}),
                }).normalize_assessment("en")
                self.assertIn("schedule_primary_timing_mismatch", candidate.plan_findings())

    def test_no_literature_still_delivers_a_proposal_and_replays(self):
        async def scenario():
            request = ResearchRequest(topic="Feedback and delayed outcomes", execution_mode="autonomous",
                                      generation_model="test", reviewer_model="test", embedding_model="test",
                                      tool_protocol="json", output_language="en", temperature=0.3)
            with (patch("app.autonomous.settings", SimpleNamespace(database_url="test", rag_enabled=True)),
                  patch("app.native_tools.resolve_protocol", AsyncMock(return_value="json")),
                  patch("app.rag.retrieve", AsyncMock(side_effect=LiteratureUnavailable("no_usable_literature"))) as retrieve):
                progress = []
                job = uuid4()
                for replay in (False, True):
                    execution = JobExecution(job, progress, AsyncMock())
                    execution.staged_proposal = not replay
                    execution.delivery_quality_v4 = True
                    client = StubLLM(execution)
                    client.staged_outputs = {
                        "agent_specification": lambda prompt: self.unverified_specification(prompt),
                        "agent_design_check": lambda _: {"hypothesis": {"score": 80, "issues": []},
                                                        "design": {"score": 81, "issues": []}},
                        "agent_proposal": lambda _: {"proposal": "# Methods\n\nCompare a matched control on outcome "
                                                    "change. Estimate the treatment contrast on a held-out dataset."},
                        "agent_review": lambda _: {"high_impact_defects": [], "targets": []},
                    }
                    token = current_execution.set(execution)
                    try:
                        result = await run_autonomous(client, request)
                    finally:
                        current_execution.reset(token)
                    self.assertFalse(result.papers)
                    self.assertIsNone(result.retrieval_snapshot_id)
                    self.assertTrue(result.agent_execution["literature_unverified"])
                    self.assertIn("literature gap and novelty remain unverified", result.proposal)
                    self.assertIn("held-out dataset", result.proposal)
                    self.assertIn("no_read_evidence", result.agent_execution["report_quality"]["warnings"])
                    self.assertNotIn("agent_gap", client.sent)
                    self.assertNotIn("agent_plan_1", client.sent)
                    if replay:
                        self.assertFalse(client.sent)
                self.assertEqual(retrieve.await_count, 1)

        asyncio.run(scenario())

    def unverified_specification(self, prompt):
        self.assertIn("No source text was available", prompt["instruction"])
        return {**SPEC, "evidence_ids": [], "research_method": "computational"}

    def test_missing_document_preserves_abstract_and_replays_the_fallback(self):
        async def scenario():
            snapshot = {**SNAPSHOT, "metadata": {"fulltext": {"documents": [
                {"paper_id": "P1", "document_id": "missing"},
            ]}}}
            execution = JobExecution(uuid4(), [], AsyncMock())
            with patch("app.fulltext_store.by_id", AsyncMock(side_effect=ValueError("Document version not found"))) as load:
                for _ in range(2):
                    execution.position = 0
                    tools = await ResearchTools.from_snapshot(execution, snapshot["snapshot_id"], authorized_snapshot=snapshot)
                    self.assertFalse(tools.chunks)
                    self.assertEqual(tools.papers["P1"]["abstract"], SNAPSHOT["papers"][0]["abstract"])
                    self.assertEqual(tools.document_failures[0]["reason"], "document_version_missing")
                self.assertEqual(load.await_count, 1)

        asyncio.run(scenario())

    def test_read_failure_is_recorded_without_consuming_available_abstracts(self):
        async def scenario():
            execution = JobExecution(uuid4(), [], AsyncMock())
            tools = ResearchTools(execution, SNAPSHOT, [("P1", DOCUMENT)])
            tools.allow_evidence_fallback = True
            read = ToolAction(tool="read_evidence", arguments={"ids": ["C2"]}, reason="Read methods passage")
            with patch.object(tools, "_execute", side_effect=OSError("body temporarily unavailable")):
                failure = await tools.call(read)
            self.assertEqual(failure["status"], "unavailable")
            self.assertEqual(failure["unavailable_ids"], ["C2"])
            self.assertFalse(failure["items"])
            abstracts = await tools.call(
                ToolAction(tool="read_papers", arguments={"ids": ["P1"]}, reason="Use the available abstract"),
            )
            self.assertEqual(abstracts["items"][0]["abstract"], SNAPSHOT["papers"][0]["abstract"])

        asyncio.run(scenario())

    def test_course_end_alignment_keeps_immediate_events_and_flags_wrong_prose(self):
        course_schedule = SCHEDULE | {"assessment_anchor": "course_end"}
        assessment = SPEC["primary_design"] | {"assessment_time": "14 days after the last day of the final instructional block"}
        rows = [row for row in calendar_rows(separate=True)
                if row["kind"] == "immediate" or row["block_start_week"] == 7]
        rows[-1]["day"] -= 1
        spec = MethodAwareSpecification.model_validate({
            **SPEC, "primary_design": assessment, "study_schedule": course_schedule, "assessment_calendar": rows,
            "research_method": "scheduled_intervention", "immediate_assessment_offset_days": 0,
            "methodology": "The delayed test falls on absolute day 69.",
        })
        self.assertIn("assessment_calendar_offset_invalid", spec.plan_findings())
        fixed = spec.normalize_assessment("en")
        self.assertEqual(fixed.primary_design.assessment_time, "14 days after the end of the course")
        self.assertEqual(len(fixed.assessment_calendar), 10)
        self.assertEqual(fixed.assessment_calendar[-1].day, 70)
        self.assertEqual(fixed.assessment_calendar[-1].start_minute, rows[-1]["start_minute"])
        self.assertEqual(fixed.plan_findings(), ["schedule_methodology_day_mismatch"])
        self.assertEqual(fixed.model_copy(update={"methodology": "The delayed test falls on absolute day 70."}).plan_findings(), [])
        self.assertEqual(len(assessment_event_days(fixed.study_schedule, None)), 2)
        self.assertTrue(fixed.study_schedule.conflicts_with_requested_timing("Test 13 days after the end of the course"))
        self.assertFalse(fixed.study_schedule.conflicts_with_requested_timing("课程结束后第 14 天测量"))
        self.assertFalse(fixed.study_schedule.timing_matches("14 days after the start of the course", structured=True))

    def test_computational_method_needs_no_intervention_schedule(self):
        spec = MethodAwareSpecification.model_validate({
            **SPEC, "research_method": "computational", "methodology": "Compare models on held-out spectra; "
            "prior work used a cluster-randomized trial.", "baselines": ["Conventional peak fitting"],
            "metrics": ["Peak detection F1"], "study_schedule": None,
        })
        self.assertEqual(spec.plan_findings(), [])
        self.assertIn("structured_study_schedule_missing",
                      spec.model_copy(update={"research_method": "scheduled_intervention"}).plan_findings())

    def test_design_phrase_schema_has_twice_the_prompt_limit(self):
        cases = (
            (PrimaryDesign, {"comparison": "Treatment vs control", "outcome": "Test score"},
             {"comparison": 120, "outcome": 80, "assessment_time": 120}),
            (NoninferiorityDesign, {"contrast": "Treatment minus control", "population": "Learners",
                                   "favorable_direction": "higher"}, {"contrast": 80, "population": 80}),
        )
        for model, base, bounds in cases:
            for field, prompt_limit in bounds.items():
                with self.subTest(field=field):
                    schema = model.model_json_schema()["properties"][field]
                    self.assertIn(f"3–{prompt_limit} characters", schema["description"])
                    string_schema = schema["anyOf"][0] if "anyOf" in schema else schema
                    self.assertEqual(string_schema["maxLength"], 2 * prompt_limit)
                    model.model_validate(base | {field: "字" * (2 * prompt_limit)})
                    with self.assertRaises(ValidationError):
                        model.model_validate(base | {field: "字" * (2 * prompt_limit + 1)})
        self.assertIsNone(PrimaryDesign(comparison="Treatment vs control", outcome="Test score").assessment_time)

    def test_local_patch_preserves_other_sections_and_rejects_stale_versions(self):
        original = "# Title\n\nIntro.\n\n## Method\n\nOld method [cite:P1].\n\n## Results\n\nUnchanged."
        base = version(original, SPEC)
        patch = SectionPatch(base_version=base, replacements=[{"section_id": "section-2", "text": "Shorter [cite:P1]."}])
        self.assertIn("## Results\n\nUnchanged.", apply_sections(original, patch, base, {"section-2"}))
        with self.assertRaises(ValueError):
            apply_sections(original, patch, "old", {"section-2"})
        patch.replacements[0].text = "Shorter, but lost the citation."
        with self.assertRaises(ValueError):
            apply_sections(original, patch, base, {"section-2"}, preserve_citations=True)

    def test_packet_preserves_exact_sources_and_counterevidence(self):
        items = [{"id": "noise", "text": "unrelated " * 5000},
                 {"id": "core", "text": "delayed retention", "paper_id": "P1"},
                 {"id": "counter", "text": "negative evidence", "paper_id": "P2"}]
        found = select_evidence(items, "retention", required=["core"], counterevidence=["counter"], max_items=1)
        self.assertEqual({row["id"] for row in found}, {"core", "counter"})

    def test_preflight_detects_collisions_unidentified_timing_and_interaction_inputs(self):
        spec = StagedSpecification.model_validate({
            **SPEC, "study_schedule": SCHEDULE, "immediate_assessment_offset_days": 0,
            "claims_causal_timing_effect": True, "task_type_interaction": True,
        })
        self.assertIn("delayed_and_immediate_assessments_overlap", spec.plan_findings())
        self.assertIn("feedback_timing_effect_not_identified", spec.plan_findings())
        self.assertIn("task_type_interaction_data_or_term_missing", spec.plan_findings())
        self.assertIn("interaction_aggregation_weights_unspecified", spec.plan_findings())

    def test_preflight_reports_missing_structure_and_topic_end_collision(self):
        spec = StagedSpecification.model_validate({
            **SPEC, "primary_design": None, "study_schedule": None,
            "methodology": "Cluster-randomized parallel trial with four topics.",
        })
        self.assertEqual(set(spec.plan_findings()), {"primary_design_missing", "structured_study_schedule_missing"})
        spec = StagedSpecification.model_validate({
            **SPEC, "study_schedule": SCHEDULE | {"assessment_anchor": "topic_end"},
            "immediate_assessment_offset_days": 0,
        })
        self.assertIn("delayed_and_immediate_assessments_overlap", spec.plan_findings())

    def test_patch_can_fill_a_missing_primary_design_but_cannot_replace_an_existing_one(self):
        old = StagedSpecification.model_validate({**SPEC, "primary_design": None})
        patch = ProposalPatch.model_validate({
            "base_version": "v1", "replacements": [{"section_id": "section-1", "text": "Updated."}],
            "specification_changes": [{"field": "primary_design", "value_json": json.dumps(SPEC["primary_design"])}],
        })
        merged = merge_specification_patch(old, patch, allow_primary_change=False, allow_missing_primary=True)
        self.assertEqual(merged.primary_design, StagedSpecification.model_validate(SPEC).primary_design)
        patch.specification_changes[0].value_json = json.dumps({"comparison": "different policy", "outcome": "score"})
        with self.assertRaisesRegex(InvalidProposalPatch, "existing design is locked"):
            merge_specification_patch(merged, patch, allow_primary_change=False, allow_missing_primary=True)
        patch.specification_changes[0].value_json = json.dumps({"endpoint": "score"})
        with self.assertRaisesRegex(InvalidProposalPatch, "primary_design.comparison"):
            merge_specification_patch(old, patch, allow_primary_change=False, allow_missing_primary=True)

    def test_staged_gate_keeps_better_gap_and_scores_provisional_draft_after_failed_repairs(self):
        cases = ((False, False, False), (True, False, False), (True, True, False), (True, False, True))
        for recover, verify_claim, scope_block in cases:
            with self.subTest(recover=recover, verify_claim=verify_claim, scope_block=scope_block):
                coroutine = self.run_staged_calendar_repair(recover, verify_claim, scope_block)
                try:
                    with self.assertRaises(StopIteration):
                        coroutine.send(None)
                finally:
                    coroutine.close()

    def test_course_end_repair_reaches_full_draft_without_full_design_rewrite(self):
        coroutine = self.run_staged_calendar_repair(True, True, False, course_end=True)
        try:
            with self.assertRaises(StopIteration):
                coroutine.send(None)
        finally:
            coroutine.close()

    def test_search_only_plan_reads_discovered_body_before_gap_synthesis(self):
        coroutine = self.run_staged_calendar_repair(True, True, False, search_only=True)
        try:
            with self.assertRaises(StopIteration):
                coroutine.send(None)
        finally:
            coroutine.close()

    def test_mixed_plan_redirects_paragraph_rejects_unknown_id_and_continues(self):
        asyncio.run(self.run_staged_calendar_repair(True, True, False, wrong_visual=True))

    async def run_staged_calendar_repair(self, recover, verify_claim, scope_block, *,
                                         course_end=False, search_only=False, wrong_visual=False, fail_writer=False, fail_evaluation=False,
                                         fail_fallback=False, fail_spec=False):
        execution = JobExecution(uuid4(), [], AsyncMock())
        execution.staged_proposal = True
        execution.delivery_quality_v4 = True
        client = StubLLM(execution)
        gaps = iter([("Better-supported gap", 82), ("Weaker gap", 78)])
        schedule_issue = {"id": "calendar", "field": "study_schedule", "finding": "Missing schedule",
                          "repair_condition": "Schedule assessments", "evidence_ids": []}
        scope_issue = {"id": "DESIGN-SCOPE", "field": "question", "finding": "No condition-specific contrast",
                       "repair_condition": "Distinguish the tested contrast from the broader aim", "evidence_ids": []}
        blocked = {**SPEC, "primary_design": None, "study_schedule": None,
                   "methodology": "Cluster-randomized parallel trial.", "immediate_assessment_offset_days": 0}
        colliding = {**blocked, "primary_design": {**SPEC["primary_design"], "assessment_time": "14 days after each topic"},
                     "study_schedule": SCHEDULE | {"assessment_anchor": "topic_end"}}
        if course_end:
            blocked["methodology"] += " The primary delayed test falls on absolute day 69."
            blocked["assessment_calendar"] = [
                row | {"day": row["day"] - 1} for row in calendar_rows(separate=True)
                if row["kind"] == "immediate" or row["block_start_week"] == 7
            ]
            colliding["study_schedule"] = SCHEDULE | {"assessment_anchor": "course_end"}
            colliding["primary_design"]["assessment_time"] = (
                "14 days after the end of week 8 (end of the final instructional block); calendar day 70"
            )
        claim = "The prior study measured retention."
        replacement = "The prior study measured immediate performance."

        async def audit(*_, only_claims=None):
            if only_claims:
                self.assertEqual(only_claims, [replacement])
                return [AuditedClaim(claim=replacement, claim_type="literature_fact",
                                     verdict="supported" if verify_claim else "insufficient",
                                     status="supported" if verify_claim else "needs_verification")]
            return [AuditedClaim(claim=claim, claim_type="literature_fact", verdict="contradicted",
                                 status="needs_verification")] if recover else []

        def design_review(prompt):
            issues = [schedule_issue] if not prompt["specification"].get("assessment_calendar") else []
            if scope_block:
                issues.append(scope_issue)
            return {"hypothesis": {"score": 80, "issues": []}, "design": {"score": 70, "issues": issues}}

        def search_again(prompt):
            self.assertNotIn("C2", prompt["evidence"]["read_ids"])
            self.assertEqual([row["id"] for row in prompt["evidence"]["unread_candidates"]], ["C2"])
            self.assertEqual(prompt["recent_observations"][-1]["discovered_ids"], ["C2"])
            return {"evidence_gap": "Check the study methods", "evidence_needs": ["Identify the comparator"],
                    "ready": False, "actions": [
                        {"tool": "search_document_evidence", "arguments": {"query": "mechanism"},
                         "reason": "Repeat a search instead of reading the candidate"},
                    ]}

        def generate_gap(prompt):
            if search_only:
                body = next(row for row in prompt["evidence"]["items"] if row["id"] == "C2")
                self.assertEqual((body["page"], body["text"]), (2, DOCUMENT["chunks"][1]["text"]))
                self.assertEqual(prompt["reading_coverage"]["needs"], ["Identify the comparator"])
            return {"gap": next(gaps)[0], "question": SPEC["question"],
                    "significance": "Learning outcomes", "prior_work": "Existing comparison",
                    "difference": "Delayed endpoint", "search_scope": "Frozen papers", "supporting_ids": ["C2"],
                    "counterevidence_ids": [], "direct_comparison": "unknown", "unknowns": [], "evidence_comparisons": []}

        sections = ("\n\n## Background and gap\n\nEvidence is limited.\n\n## Research question\n\n"
                    "What changes learning outcomes?\n\n## Hypothesis\n\nFeedback may change retention.\n\n"
                    "## Analysis\n\nCompare the groups.\n\n## Limitations\n\nTiming requires verification.")
        if fail_spec:
            client.specification_errors = ["expected_top_level_json_object"] * 2

        client.staged_outputs = {
            "agent_plan_3": lambda prompt: self.repeated_read_after_delta(prompt),
            "agent_gap": generate_gap,
            "agent_gap_check": lambda prompt: {"score": 82 if prompt["gap"]["gap"] == "Better-supported gap" else 78,
                                             "issues": [schedule_issue]},
            "agent_specification": lambda _: blocked,
            "agent_design_check": design_review,
            "agent_design_structure_repair": lambda _: {
                key: colliding[key] for key in ("primary_design", "study_schedule")},
            "agent_design_timing_repair": lambda _: {"replacements": [
                "The primary delayed test is scheduled for 14 days after the end of the course.",
            ]},
            "agent_design_repair": lambda prompt: prompt["specification"],
            "agent_design_calendar_repair": lambda _: {"assessment_calendar": calendar_rows(separate=recover)},
            "agent_proposal": lambda _: {"proposal": "# Method\n\nCompare a matched control on outcome change "
                + ("14 days after the end of the course" if course_end else "14 days after each topic")
                + " [cite:P1]. " + claim + sections},
            "agent_review": lambda _: {"high_impact_defects": [], "targets": []},
            "agent_claim_repair": lambda _: {"replacement": replacement},
        }
        if fail_writer:
            client.staged_outputs["agent_proposal"] = lambda _: {"proposal": "Incomplete"}
        if fail_writer or fail_spec:
            client.staged_outputs["agent_proposal_fallback"] = lambda _: {
                "proposal": ("# Methods\n\nThe design remains provisional. " + sections) if not fail_fallback else "Incomplete",
            }
        if fail_evaluation:
            client.missing_score = RUBRIC_CRITERIA[0].name
        if search_only:
            client.staged_outputs["agent_plan_2"] = search_again
        if wrong_visual:
            def mixed_plan(prompt):
                hits = prompt["recent_observations"]
                self.assertTrue(any("C2" in row.get("discovered_ids", []) for row in hits))
                return {"evidence_gap": "Verify the methods and the comparison", "ready": False, "actions": [
                    {"tool": "read_evidence", "arguments": {"ids": ["C3"]}, "reason": "Read the results table"},
                    {"tool": "inspect_visual", "arguments": {"ids": ["C1"]}, "reason": "The paragraph mentions a table"},
                    {"tool": "inspect_visual", "arguments": {"ids": ["unknown"]}, "reason": "Inspect an unavailable chunk"},
                ]}

            client.staged_outputs["agent_plan_3"] = mixed_plan
            client.staged_outputs["agent_plan_4"] = lambda _: {"evidence_gap": "", "ready": True, "actions": []}
        request = ResearchRequest(topic="Feedback and delayed outcomes", execution_mode="autonomous",
                                  generation_model="test", reviewer_model="test", embedding_model="test",
                                  tool_protocol="json", temperature=0.3)
        token = current_execution.set(execution)
        try:
            with (patch("app.autonomous.settings", SimpleNamespace(database_url="test", rag_enabled=True)),
                  patch("app.native_tools.resolve_protocol", AsyncMock(return_value="json")),
                  patch("app.rag.retrieve_checkpointed", AsyncMock(return_value=SNAPSHOT)),
                  patch("app.autonomous.audit_read_evidence", audit),
                  patch("app.research_tools.ResearchTools.from_snapshot",
                        AsyncMock(return_value=ResearchTools(execution, SNAPSHOT, [("P1", DOCUMENT)])))):
                result = await run_autonomous(client, request)
        finally:
            current_execution.reset(token)
        if fail_writer or fail_spec:
            self.assertIn("agent_proposal_fallback", client.sent)
            self.assertIn("evaluation", client.sent)
            self.assertEqual(result.agent_execution["delivery_mode"], "design_template" if fail_fallback else "single_prompt")
            self.assertEqual(result.delivery_status, "needs_revision")
            self.assertIn("## Limitations", result.proposal)
            self.assertEqual(result.evaluation is None, fail_evaluation)
            stages = [row["output"]["stage"] for row in execution.progress if row["name"] == "artifact:stage_event"]
            self.assertIn("agent_specification" if fail_spec else "agent_proposal", stages)
            self.assertIn("writing", stages)
            if fail_evaluation:
                self.assertIn("evaluation", stages)
            return
        self.assertEqual(client.sent.count("agent_design_structure_repair"), int(not fail_spec))
        self.assertEqual(client.sent.count("agent_design_repair"), int(scope_block))
        self.assertEqual(client.sent.count("agent_design_calendar_repair"), 0 if course_end else 1 if recover else 2)
        self.assertEqual(client.sent.count("agent_design_timing_repair"), int(course_end))
        if course_end:
            design = result.agent_execution["specification"]
            self.assertEqual(len(design["assessment_calendar"]), 10)
            self.assertEqual(design["assessment_calendar"][-1]["day"], 70)
            self.assertIn("Calendar day 70", result.proposal)
        self.assertEqual(result.agent_execution["stop_reason"], "evidence_ready" if wrong_visual else "no_new_evidence",
                         (client.sent, result.agent_execution["actions"]))
        self.assertEqual(sum(action["tool"] == "read_evidence" for action in result.agent_execution["actions"]),
                         3 if wrong_visual else 1)
        if wrong_visual:
            adjustments = [row["output"] for row in execution.progress if row["name"] == "artifact:tool_action_adjusted"]
            self.assertEqual([row["status"] for row in adjustments], ["redirected", "invalid_action"])
            self.assertEqual(adjustments[0]["effective_tool"], "read_evidence")
            read_ids = {key for action in result.agent_execution["actions"] if action["tool"] == "read_evidence"
                        for key in action["evidence_ids"]}
            self.assertEqual(read_ids, {"C1", "C2", "C3"})
            searches = [row["output"]["items"] for row in execution.progress
                        if row["name"] == "tool:search_document_evidence"]
            self.assertEqual(searches[0][0]["kind"], "paragraph")
        if search_only:
            names = [row["name"] for row in execution.progress]
            self.assertLess(names.index("tool:read_evidence"), names.index("agent_gap"))
        self.assertEqual(result.gap, "Better-supported gap")
        self.assertTrue(result.agent_execution["evaluation_assessment"]["evidence_limited"])
        if recover and not scope_block:
            self.assertIn("agent_proposal", client.sent)
            self.assertIn("evaluation", client.sent)
            self.assertIsNotNone(result.evaluation)
            self.assertIn("agent_claim_repair", client.sent)
            self.assertIn(replacement if verify_claim else claim, result.proposal)
            entry = result.claim_ledger.entries[0]
            self.assertEqual(entry.verdict, "supported" if verify_claim else "contradicted")
        else:
            self.assertIn("agent_proposal", client.sent)
            self.assertIn("evaluation", client.sent)
            self.assertNotIn("agent_revision", client.sent)
            self.assertIn("## Hypothesis", result.proposal)
            self.assertEqual(result.agent_execution["delivery_mode"], "provisional")
            self.assertEqual(result.agent_execution["revision_stop_reason"], "provisional_design")
            self.assertIsNotNone(result.evaluation)
            if scope_block:
                design = result.agent_execution["intermediate_results"]["research_design"]
                self.assertEqual(design["local_findings"], ["research_question_design_mismatch"])
                events = [row["output"] for row in execution.progress if row["name"] == "artifact:stage_event"]
                design_event = next(event for event in events if event["code"] == "design_unresolved")
                self.assertEqual(design_event["model_reason"], "No condition-specific contrast")

    def test_single_prompt_preserves_full_draft_if_scoring_fails(self):
        asyncio.run(self.run_staged_calendar_repair(False, False, False, fail_writer=True, fail_evaluation=True))

    def test_missing_specification_still_attempts_single_prompt_and_scores(self):
        asyncio.run(self.run_staged_calendar_repair(False, False, False, fail_spec=True))

    def test_unavailable_writers_save_an_explicit_working_draft(self):
        asyncio.run(self.run_staged_calendar_repair(False, False, False, fail_writer=True, fail_fallback=True))

    def repeated_read_after_delta(self, prompt):
        self.assertIn("P1", prompt["evidence"]["read_ids"])
        self.assertEqual([item["id"] for item in prompt["evidence"]["items"]], ["C2"])
        return {"evidence_gap": "No new passage", "ready": False, "actions": [
            {"tool": "read_evidence", "arguments": {"ids": ["C2"]}, "reason": "Read the same passage again"},
        ]}

    def test_staged_revision_compresses_only_length_failure_and_replays(self):
        # These fixed tools and model checkpoints perform no IO or scheduled background work.
        coroutine = self.replay_staged_revision()
        try:
            with self.assertRaises(StopIteration):
                coroutine.send(None)
        finally:
            coroutine.close()

    async def replay_staged_revision(self):
        for length, new_collision in ((2820, False), (2547, True)):
            with self.subTest(length=length):
                job_id = uuid4()
                progress = []
                request = ResearchRequest(topic="Feedback and delayed outcomes", execution_mode="autonomous",
                                          generation_model="test", reviewer_model="test", embedding_model="test",
                                          tool_protocol="json", temperature=0.3)
                draft = "# Methods\n\nCompare a matched control on outcome change [cite:P1]."
                repaired = "Compare a matched control on outcome change, measured 14 days after each block [cite:P1]."
                padding = length - measure_proposal("# Methods\n\n" + repaired, "en")["count"]
                overlong = repaired + " detail" * padding
                self.assertEqual(measure_proposal("# Methods\n\n" + overlong, "en")["count"], length)

                def revision(prompt):
                    if not new_collision and "response_repair" not in prompt:
                        return {
                            "base_version": prompt["base_version"],
                            "replacements": [{"section_id": "section-1", "text": repaired}],
                            "specification_changes": [{"field": "metrics", "value_json": json.dumps(["score"] * 6)}],
                        }
                    if not new_collision:
                        self.assertIn("metrics: too_long", prompt["response_repair"]["issues"])
                    return {
                        "base_version": prompt["base_version"],
                        "replacements": [{"section_id": "section-1", "text": overlong}],
                        "specification_changes": (
                            [{"field": "study_schedule", "value_json": json.dumps(SCHEDULE)},
                             {"field": "immediate_assessment_offset_days", "value_json": "0"}] if new_collision else []
                        ),
                    }

                def compression(prompt):
                    self.assertIn("14 days after each block", prompt["sections"][0]["text"])
                    return {"base_version": prompt["base_version"],
                            "replacements": [{"section_id": "section-1", "text": repaired}]}

                def review(prompt):
                    self.assertIn("section_index", prompt)
                    return {"high_impact_defects": ["Clarify the feedback retention timing."],
                            "targets": [{"finding_index": 1, "section_ids": ["section-1"],
                                         "specification_fields": ["study_schedule"], "evidence_ids": ["C2"]}]}

                for replay in (False, True):
                    execution = JobExecution(job_id, progress, AsyncMock())
                    execution.staged_proposal = not replay
                    execution.delivery_quality_v4 = True
                    client = StubLLM(execution)
                    client.staged_outputs = {
                        "agent_gap": lambda _: {"gap": SPEC["gap"], "question": SPEC["question"],
                            "significance": "Learning outcomes", "prior_work": "Existing comparison",
                            "difference": "Delayed endpoint", "search_scope": "Frozen papers",
                            "supporting_ids": ["C2"], "counterevidence_ids": [], "direct_comparison": "unknown",
                            "unknowns": ["Direct evidence"], "evidence_comparisons": []},
                        "agent_gap_check": lambda _: {"score": 82, "issues": []},
                        "agent_specification": lambda _: SPEC | {"research_method": "computational"},
                        "agent_design_check": lambda _: {"hypothesis": {"score": 80, "issues": []},
                                                        "design": {"score": 81, "issues": []}},
                        "agent_proposal": lambda _: {"proposal": draft},
                        "agent_review": review,
                        "agent_revision": revision,
                        "agent_proposal_compression": compression,
                        "agent_revision_check": lambda _: {
                            "high_impact_defects": [], "resolved_prior_defects": [1], "targets": []},
                    }
                    token = current_execution.set(execution)
                    try:
                        with (patch("app.autonomous.settings", SimpleNamespace(database_url="test", rag_enabled=True)),
                              patch("app.native_tools.resolve_protocol", AsyncMock(return_value="json")),
                              patch("app.rag.retrieve_checkpointed", AsyncMock(return_value=SNAPSHOT)),
                              patch("app.research_tools.ResearchTools.from_snapshot",
                                    AsyncMock(return_value=ResearchTools(execution, SNAPSHOT, [("P1", DOCUMENT)])))):
                            result = await run_autonomous(client, request)
                    finally:
                        current_execution.reset(token)
                    self.assertEqual(execution.position, len(progress))
                    self.assertEqual(result.agent_execution["research_method"], "computational")
                    self.assertEqual(result.agent_execution["initial_specification"]["study_schedule"], None)
                    if replay:
                        self.assertFalse(client.sent)
                    history = result.agent_execution["revision_history"]
                    if new_collision:
                        self.assertIn("delayed_and_immediate_assessments_overlap", history[0]["local_rejection"]["reasons"])
                        self.assertFalse(any(row["name"] == "agent_proposal_compression" for row in progress))
                        self.assertEqual(result.proposal, draft)
                    else:
                        self.assertEqual(history[0]["compression"], "recovered")
                        self.assertEqual(sum(row["name"] == "artifact:proposal_patch_rejected" for row in progress), 1)
                        self.assertIn("14 days after each block", result.proposal)
                        self.assertNotIn(" detail", result.proposal)
                    self.assertEqual(result.agent_execution["intermediate_results"]["research_hypothesis"]["assessment"]["score"], 80)
