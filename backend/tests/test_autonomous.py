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
from app.models import LLMCallMetrics, ResearchRequest
from app.research_skills import load_skills
from app.research_tools import ResearchTools, ToolAction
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
        self.prompt_tokens = self.completion_tokens = self.total_tokens = 0
        self.evidence_id = "C2"
        self.ready_immediately = False
        self.block_plans = False
        self.audit_rows = []
        self.final_proposal = None
        self.verification = {"high_impact_defects": [], "revision_needed": False}

    async def complete_json(self, system, prompt, *, stage, reviewer=False):
        if self.block_plans and stage.startswith("agent_plan_"):
            raise JobAborted("model_budget_exhausted")
        async def operation(limit):
            self.sent.append(stage)
            self.calls.append(LLMCallMetrics(stage=stage, operation="completion", model="test", total_tokens=30))
            plans = {
                "agent_plan_1": {"evidence_gap": "Need mechanism evidence", "ready": False, "actions": [
                    {"tool": "search_document_evidence", "arguments": {"query": "mechanism"}, "reason": "Find mechanism evidence"}]},
                "agent_plan_2": {"evidence_gap": "Read the original passage", "ready": False, "actions": [
                    {"tool": "read_evidence", "arguments": {"ids": ["C2"]}, "reason": "Read the matching source"}]},
                "agent_plan_3": {"evidence_gap": "", "ready": True, "actions": []},
                "agent_specification": {"gap": "A specific mechanism gap", "question": "Does the mechanism improve outcomes?",
                    "hypothesis": "The mechanism improves the stated metric.", "mechanism": "An explicit proposed mechanism",
                    "methodology": "Compare a treatment with an appropriate control.", "baselines": ["Control"],
                    "metrics": ["Outcome change"], "limitations": ["Evidence is limited to the frozen pool."], "evidence_ids": ["C2"]},
                "agent_proposal": {"proposal": "Draft proposal with a falsifiable mechanism hypothesis and clear evidence limitations. " * 2},
                "agent_review": {"high_impact_defects": ["Specify a matched control group."], "revision_needed": True},
                "agent_revision_check": self.verification,
                "agent_revision": {"proposal": "Revised proposal specifying a matched control group and clear evidence limitations (P1). " * 2},
                "claim_evidence": {"claims": self.audit_rows},
                "evaluation": {"criterion_scores": [{"criterion": item.name, "score": item.weight / 2,
                    "level": "mid", "justification": "Limited evidence"} for item in RUBRIC_CRITERIA]},
            }
            plans["agent_specification"]["evidence_ids"] = [self.evidence_id]
            if self.final_proposal:
                plans["agent_revision"]["proposal"] = self.final_proposal
            plans["agent_revision"]["specification"] = {**plans["agent_specification"], "methodology": "Revised methodology with a matched control group.", "hypothesis": "The revised hypothesis isolates the matched-control comparison."}
            if self.ready_immediately:
                plans["agent_plan_1"] = {"evidence_gap": "", "ready": True, "actions": []}
            return plans[stage]
        return await self.execution.model_call(stage, "test", [system, prompt, str(reviewer)],
                                               operation, self.calls, completion=True)


class AutonomousTest(unittest.IsolatedAsyncioTestCase):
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
            (invalid_width, None, "limited", "invalid_review_assertion"),
            (accepted_width, None, "needs_revision", "review_defects_remain"),
            ("", None, "needs_revision", "revision_verification_incomplete"),
            (None, "An unread citation (P999) appears in this otherwise complete revised proposal.", "needs_revision",
             "revision_verification_incomplete"),
        ]
        for defect, proposal, status, warning in cases:
            with self.subTest(defect=defect, proposal=proposal):
                execution = JobExecution(uuid4(), [], AsyncMock())
                tools = ResearchTools(execution, SNAPSHOT, [("P1", DOCUMENT)])
                client = StubLLM(execution)
                client.final_proposal = proposal
                if defect is not None:
                    client.verification = {"high_impact_defects": [defect] if defect else [], "revision_needed": True}
                token = current_execution.set(execution)
                try:
                    with (patch("app.autonomous.settings", SimpleNamespace(database_url="test", rag_enabled=True)),
                          patch("app.rag.retrieve_checkpointed", AsyncMock(return_value=SNAPSHOT)),
                          patch("app.research_tools.ResearchTools.from_snapshot", AsyncMock(return_value=tools))):
                        result = await run_autonomous(client, request)
                finally:
                    current_execution.reset(token)
                self.assertEqual(result.delivery_status, status)
                self.assertIn(warning, result.agent_execution["report_quality"]["warnings"])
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
        tools.count = 18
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
        progress = [{"name": "rag_retrieval", "children": [{"name": f"embed-{i}", "output": {
            "trace": {"operation": "embedding", "total_tokens": 10}}} for i in range(4)]}]
        root = JobExecution(uuid4(), progress, AsyncMock())
        root.agent_budget = True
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
                         research_proxy_token=None, rag_enabled=True)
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
