"""Bounded expansion, immutable snapshots and replay without external/model requests."""
import copy
import os
import unittest
from contextlib import asynccontextmanager, ExitStack
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch
from uuid import uuid4

from pydantic import ValidationError
from app import job_store, rag_store
from app.job_execution import JobAborted, JobExecution, current_execution
from app.literature_expansion import allowed, expand, new_papers
from app.models import LLMCallMetrics, Paper, ResearchRequest
from app.research_tools import ExpandArguments, ResearchTools, ToolAction, tool_definitions

ARGS = {"evidence_gap": "Missing calibration comparison against control groups.",
        "purpose": "missing_comparison", "queries": ["quantum calibration control"]}
PARENT = {"snapshot_id": "parent", "query": "quantum calibration", "metadata": {}, "papers": [
    Paper(title="Quantum calibration baseline", abstract="Quantum calibration baseline evidence.",
          authors=[], url="https://example.invalid/old").model_dump(mode="json")]}
NEW = [Paper(title=f"Quantum calibration control study {i}", abstract=f"Quantum calibration control comparison {i}.",
             authors=[], url=f"https://example.invalid/new{i}") for i in range(27)]

@asynccontextmanager
async def unlocked(*_):
    yield


class Client:
    embedding_model = "test-embed"
    def __init__(self, execution):
        self.execution = execution
        self.calls = []
        self.sent = []
        self.prompt_tokens = self.completion_tokens = self.total_tokens = 0
    async def embed_texts(self, texts, *, stage):
        async def provider(_):
            self.sent.append(stage)
            self.calls.append(LLMCallMetrics(stage=stage, model=self.embedding_model,
                              operation="embedding", prompt_tokens=10, total_tokens=10))
            return [[1.0, 0.1] for _ in texts]
        return await self.execution.model_call(stage, self.embedding_model, texts, provider, self.calls, completion=False)


class ExpansionTest(unittest.IsolatedAsyncioTestCase):
    def test_permissions_schema_and_cross_provider_dedup(self):
        request = ResearchRequest(topic="Quantum calibration", execution_mode="autonomous")
        self.assertTrue(allowed(request))
        for update in ({"allow_external_expansion": False}, {"retrieval_mode": "frozen"},
                       {"retrieval_snapshot_id": "parent"}, {"experiment_id": "exp"},
                       {"retrieval_pool_group": "frozen-pool"}, {"execution_mode": "workflow"}):
            self.assertFalse(allowed(request.model_copy(update=update)))
        self.assertNotIn("expand_literature", [t["name"] for t in tool_definitions()])
        self.assertIn("expand_literature", [t["name"] for t in tool_definitions(allow_expansion=True)])
        for queries in (["https://example.com"], ["x"], ["quantum", "QUANTUM"], ["one", "two", "three"]):
            with self.assertRaises(ValidationError):
                ExpandArguments.model_validate({**ARGS, "queries": queries})
        old = Paper.model_validate(PARENT["papers"][0])
        duplicate = old.model_copy(update={"doi": "10.1234/example", "source": "Crossref"})
        self.assertEqual(new_papers([duplicate, NEW[0]], [old]), [NEW[0]])

    async def test_disabled_tool_and_one_round_cap_are_enforced_server_side(self):
        execution = JobExecution(uuid4(), [], AsyncMock())
        tools = ResearchTools(execution, PARENT, [])
        action = ToolAction(tool="expand_literature", arguments=ARGS, reason="Need a missing control")
        with patch("app.literature_expansion.expand", AsyncMock()) as operation:
            self.assertEqual((await tools.call(action))["status"], "blocked")
            operation.assert_not_called()
        tools = ResearchTools(JobExecution(uuid4(), [], AsyncMock()), PARENT, [])
        tools.configure_expansion(SimpleNamespace(calls=[]), ResearchRequest(topic="Quantum calibration", execution_mode="autonomous"))
        result = {"snapshot": PARENT, "status": "no_matches", "added_ids": [], "diagnostics": {}}
        with patch("app.literature_expansion.expand", AsyncMock(return_value=result)) as operation:
            await tools.call(action)
            action.arguments = {**ARGS, "queries": ["quantum uncertainty control"]}
            self.assertEqual((await tools.call(action))["status"], "blocked")
            self.assertEqual(operation.await_count, 1)

    async def test_local_first_frozen_parent_child_ids_and_restart_without_calls(self):
        await self.run_scenario(local=NEW[:2])

    async def test_external_caps_relevance_and_cache_across_jobs(self):
        await self.run_scenario(local=[])

    async def test_weak_local_candidates_do_not_block_external_expansion(self):
        weak = [NEW[i].model_copy(update={"title": f"Quantum calibration background {i}", "abstract": "Quantum calibration background discussion."}) for i in range(4)]
        await self.run_scenario(local=weak)

    async def test_source_failure_does_not_mark_one_matching_candidate_as_covered(self):
        await self.run_scenario(local=[], source_failure=True)

    async def run_scenario(self, local, *, source_failure=False):
        request = ResearchRequest(topic="Quantum calibration", execution_mode="autonomous", fulltext_mode="auto")
        saved = {}
        published = []
        async def fetch_external(_query, _limit, *, diagnostics, source_timeout_seconds):
            if source_failure:
                diagnostics["sources"] = {"Crossref": {"status": "unavailable"}, "arXiv": {"status": "returned"}}
                return NEW[:1]
            return [*NEW, Paper.model_validate(PARENT["papers"][0]),
                    Paper(title="Game dialogue NPCs", abstract="Dialogue generation in games.", authors=[], url="https://example.invalid/bad")]

        remote = AsyncMock(side_effect=fetch_external)
        async def fetch_parent(owner, snapshot_id):
            self.assertEqual(owner, "alice")
            return copy.deepcopy(saved.get(snapshot_id, PARENT))
        async def publish(owner, key, pool, rank, payload, papers):
            saved[payload["snapshot_id"]] = copy.deepcopy(payload)
            published.append(payload)
        async def ranking(owner, pool, rank):
            return copy.deepcopy(published[-1]) if published else None
        progress = []
        original = copy.deepcopy(PARENT)
        with ExitStack() as stack:
            patches = {
                "app.literature_expansion.rag_store.frozen": fetch_parent,
                "app.literature_expansion.rag_store.build_lock": unlocked,
                "app.literature_expansion.rag_store.head": AsyncMock(side_effect=lambda *_: {"id": "pool"} if published else None),
                "app.literature_expansion.rag_store.ranking": ranking,
                "app.literature_expansion.rag_store.corpus": AsyncMock(return_value=local),
                "app.literature_expansion.rag_store.cached_embeddings": AsyncMock(return_value={}),
                "app.literature_expansion.rag_store.save_pool": AsyncMock(return_value={"id": "pool"}),
                "app.literature_expansion.rag_store.ingest": AsyncMock(side_effect=lambda papers: [str(uuid4()) for _ in papers]),
                "app.literature_expansion.rag_store.link_vectors": AsyncMock(),
                "app.literature_expansion.rag_store.publish": publish,
                "app.literature_expansion.profile_for": lambda *_: ("profile", {}),
                "app.literature_expansion.model_entry": lambda *_: {},
                "app.literature_expansion.search_candidates": remote,
                "app.literature_expansion.fulltext.document": AsyncMock(side_effect=__import__('app.fulltext',fromlist=['FulltextUnavailable']).FulltextUnavailable("no_pdf_link")),
            }
            mocks = {k: stack.enter_context(patch(k, v)) for k,v in patches.items()}
            for attempt in range(3):
                execution = JobExecution(uuid4(), progress if attempt < 2 else [], AsyncMock())
                execution.rag_owner = "alice"
                client = Client(execution)
                token = current_execution.set(execution)
                try:
                    result = await expand(client, request, PARENT, ExpandArguments.model_validate(ARGS))
                    child = result["snapshot"]
                    self.assertEqual(child["papers"][0], original["papers"][0])
                    self.assertNotEqual(child["snapshot_id"], PARENT["snapshot_id"])
                    self.assertEqual(child["metadata"]["external_expansion"]["parent_snapshot_id"], "parent")
                    self.assertLessEqual(len(result["added_ids"]), 5)
                    self.assertEqual(result["added_ids"][0], "P2")
                    coverage = result["diagnostics"]["sources"]
                    self.assertEqual(coverage["stop_reason"],
                                     "expansion_source_failure" if source_failure else "coverage_confirmed")
                    self.assertEqual(coverage["quality"], "limited" if source_failure else "gap_matched")
                    self.assertEqual(len(child["papers"]), len(result["added_ids"])+1)
                    self.assertFalse(any("NPCs" in p["title"] for p in child["papers"]))
                    if attempt:
                        self.assertEqual(client.sent, [])
                    else:
                        self.assertEqual(len(client.sent), 2)
                    self.assertEqual(execution.position, len(execution.progress))
                finally:
                    current_execution.reset(token)
            from app.expansion_ranking import gap_rows,sufficient
            expected_local=sufficient(gap_rows(local,PARENT["query"],ARGS["queries"],ARGS["purpose"]),len(ARGS["queries"]))
            self.assertEqual(remote.await_count, 0 if expected_local else 1)
            self.assertLessEqual(mocks["app.literature_expansion.fulltext.document"].await_count, 2)
        self.assertEqual(PARENT, original)
        self.assertEqual(len(published), 1)

    async def test_coordinator_reads_appended_paper_for_both_protocols_and_replays(self):
        from test_autonomous import StubLLM
        from app.autonomous import run_autonomous
        child = copy.deepcopy(PARENT)
        child["snapshot_id"] = "child"
        child["papers"].append(NEW[0].model_dump(mode="json"))
        class Planner(StubLLM):
            async def complete_json(self, system, prompt, *, stage, reviewer=False, response_model=None):
                if stage in {"agent_plan_1", "agent_plan_2"}:
                    async def provider(_):
                        self.sent.append(stage)
                        self.calls.append(LLMCallMetrics(stage=stage, operation="completion", model="test", total_tokens=30))
                        action = {"tool": "expand_literature", "arguments": ARGS, "reason": "Need control evidence"} if stage.endswith("1") else {
                            "tool": "read_papers", "arguments": {"ids": ["P2"]}, "reason": "Read expanded source evidence"}
                        return {"evidence_gap": "Need calibration controls", "ready": False, "actions": [action]}
                    return await self.execution.model_call(stage, "test", [system, prompt], provider, self.calls, completion=True)
                return await super().complete_json(system, prompt, stage=stage, reviewer=reviewer, response_model=response_model)
            async def complete_tool_turn(self, messages, definitions, *, stage):
                async def provider(_):
                    self.sent.append(stage)
                    self.calls.append(LLMCallMetrics(stage=stage, operation="completion", model="test", total_tokens=30))
                    if stage.endswith("3"):
                        return {"role": "assistant", "content": "Evidence sufficient"}
                    name, args = ("expand_literature", ARGS) if stage.endswith("1") else ("read_papers", {"ids": ["P2"]})
                    return {"role": "assistant", "content": None, "tool_calls": [{"id": "call_"+stage, "type": "function",
                        "function": {"name": name, "arguments": __import__('json').dumps(args)}}]}
                return await self.execution.model_call(stage, "test", [str(messages), str(definitions)], provider, self.calls, completion=True)
        for protocol in ("native", "json"):
            progress = []
            job_id = uuid4()
            for attempt in range(2):
                execution = JobExecution(job_id, progress, AsyncMock()); execution.rag_owner = "alice"
                client = Planner(execution); client.evidence_id = "P2"
                token = current_execution.set(execution)
                try:
                    async def gateway(execution, snapshot_id):
                        return ResearchTools(execution, child if snapshot_id == "child" else PARENT, [])
                    with patch("app.autonomous.settings", SimpleNamespace(database_url="test", rag_enabled=True)), \
                         patch("app.native_tools.resolve_protocol", AsyncMock(return_value=protocol)), \
                         patch("app.rag.retrieve_checkpointed", AsyncMock(return_value=PARENT)), \
                         patch("app.research_tools.ResearchTools.from_snapshot", side_effect=gateway), \
                         patch("app.literature_expansion.expand", AsyncMock(return_value={"snapshot": child,
                             "status": "succeeded", "added_ids": ["P2"], "diagnostics": {"parent_snapshot_id": "parent"}})):
                        result = await run_autonomous(client, ResearchRequest(topic="Quantum calibration", execution_mode="autonomous", tool_protocol=protocol, generation_model="test", reviewer_model="test", embedding_model="test", temperature=0.3))
                    self.assertEqual(result.retrieval_snapshot_id, "child")
                    self.assertEqual(len(result.papers), 2)
                    self.assertIn("P2", result.agent_execution["evidence_ids"])
                    self.assertEqual(result.agent_execution["external_expansion_rounds"], 1)
                    if attempt:
                        self.assertEqual(client.sent, [])
                    self.assertEqual(execution.position, len(progress))
                finally:
                    current_execution.reset(token)

    async def test_owner_checked_before_search_and_unknown_provider_never_retried(self):
        request = ResearchRequest(topic="Quantum calibration", execution_mode="autonomous")
        execution = JobExecution(uuid4(), [], AsyncMock())
        execution.rag_owner = "other"
        client = Client(execution)
        token = current_execution.set(execution)
        try:
            with patch("app.literature_expansion.rag_store.frozen", AsyncMock(side_effect=ValueError("not owned"))), \
                 patch("app.literature_expansion.search_candidates", AsyncMock()) as remote:
                with self.assertRaises(ValueError):
                    await expand(client, request, PARENT, ExpandArguments.model_validate(ARGS))
                remote.assert_not_called()
            progress = [{"name": "literature_expansion", "signature": execution.progress[0]["signature"],
                         "children": [{"name": "embedding", "signature": "unfinished", "reservation": {}}]}]
            retry = JobExecution(uuid4(), progress, AsyncMock()); retry.rag_owner = "alice"
            current_execution.reset(token); token = current_execution.set(retry)
            with self.assertRaisesRegex(JobAborted, "provider_outcome_unknown"):
                await expand(Client(retry), request, PARENT, ExpandArguments.model_validate(ARGS))
        finally:
            current_execution.reset(token)


@unittest.skipUnless(os.getenv("RESEARCH_TEST_DATABASE_URL"), "Requires a disposable PostgreSQL database")
class ExpansionDatabaseTest(unittest.IsolatedAsyncioTestCase):
    async def test_real_snapshot_publication_owner_isolation_and_cache(self):
        config = replace(job_store.settings, database_url=os.environ["RESEARCH_TEST_DATABASE_URL"])
        owner = "expansion-test-" + str(uuid4())
        parent = {**copy.deepcopy(PARENT), "snapshot_id": "rag-" + str(uuid4())}
        from app.embedding_store import cached_vectors
        class CachedClient(Client):
            async def embed_texts(self, texts, *, stage):
                return await cached_vectors(self, texts, stage)
            async def _uncached_embed_texts(self, texts, *, stage):
                return await super().embed_texts(texts, stage=stage)
        with patch("app.job_store.settings", config), \
             patch("app.embedding_store.profile_for", return_value=("test-profile", {})), \
             patch("app.literature_expansion.profile_for", return_value=("test-profile", {})), \
             patch("app.literature_expansion.model_entry", return_value={}), \
             patch("app.literature_expansion.rag_store.corpus", AsyncMock(return_value=[])), \
             patch("app.literature_expansion.search_candidates", AsyncMock(return_value=NEW[:2])) as remote:
            await job_store.migrate()
            pool = await rag_store.save_pool(owner, "parent-key", parent["query"], [Paper.model_validate(p) for p in parent["papers"]], {})
            await rag_store.publish(owner, "parent-key", pool["id"], "parent-rank", parent,
                                    [Paper.model_validate(p) for p in parent["papers"]])
            results = []
            request = ResearchRequest(topic="Quantum calibration", execution_mode="autonomous", fulltext_mode="abstract")
            for _ in range(2):
                execution = JobExecution(uuid4(), [], AsyncMock()); execution.rag_owner = owner
                token = current_execution.set(execution)
                try:
                    result = await expand(CachedClient(execution), request, parent, ExpandArguments.model_validate(ARGS))
                    results.append(result)
                    stored = await rag_store.frozen(owner, result["snapshot"]["snapshot_id"])
                    self.assertEqual(stored["papers"], result["snapshot"]["papers"])
                finally:
                    current_execution.reset(token)
            self.assertEqual(results[0], results[1])
            self.assertEqual(remote.await_count, 1)
            self.assertEqual(await rag_store.frozen(owner, parent["snapshot_id"]), parent)
            with self.assertRaises(ValueError):
                await rag_store.frozen("someone-else", results[0]["snapshot"]["snapshot_id"])
            head = await rag_store.head(owner, "parent-key")
            self.assertEqual(str(head["id"]), str(pool["id"]))

    async def test_completed_embedding_batches_survive_a_crash_before_snapshot_publication(self):
        from app.embedding_store import cached_vectors
        config = replace(job_store.settings, database_url=os.environ["RESEARCH_TEST_DATABASE_URL"])
        owner = "expansion-crash-" + str(uuid4())
        profile = str(uuid4())
        parent = {**copy.deepcopy(PARENT), "snapshot_id": "rag-" + str(uuid4())}
        class CachedClient(Client):
            async def embed_texts(self, texts, *, stage):
                return await cached_vectors(self, texts, stage)
            async def _uncached_embed_texts(self, texts, *, stage):
                return await super().embed_texts(texts, stage=stage)
        with patch("app.job_store.settings", config), \
             patch("app.embedding_store.profile_for", return_value=(profile, {})), \
             patch("app.literature_expansion.profile_for", return_value=(profile, {})), \
             patch("app.literature_expansion.model_entry", return_value={}), \
             patch("app.literature_expansion.rag_store.corpus", AsyncMock(side_effect=[[], NEW[:2]])) as corpus, \
             patch("app.literature_expansion.search_candidates", AsyncMock(return_value=NEW[:2])) as remote:
            await job_store.migrate()
            pool = await rag_store.save_pool(owner, "crash-parent", parent["query"], [Paper.model_validate(p) for p in parent["papers"]], {})
            await rag_store.publish(owner, "crash-parent", pool["id"], "parent-rank", parent,
                                    [Paper.model_validate(p) for p in parent["papers"]])
            publish = rag_store.publish
            progress = []
            request = ResearchRequest(topic="Quantum calibration", execution_mode="autonomous", fulltext_mode="abstract")
            for attempt in range(2):
                execution = JobExecution(uuid4(), progress, AsyncMock()); execution.rag_owner = owner
                token = current_execution.set(execution); client = CachedClient(execution)
                try:
                    with patch("app.literature_expansion.rag_store.publish", AsyncMock(side_effect=RuntimeError("publication interrupted")) if attempt == 0 else publish):
                        if attempt == 0:
                            with self.assertRaisesRegex(RuntimeError, "publication interrupted"):
                                await expand(client, request, parent, ExpandArguments.model_validate(ARGS))
                            self.assertEqual(len(client.sent), 2)
                        else:
                            result = await expand(client, request, parent, ExpandArguments.model_validate(ARGS))
                            self.assertEqual(result["status"], "succeeded")
                            self.assertEqual(client.sent, [])
                            self.assertEqual(len(client.calls), 2)
                            self.assertEqual(corpus.await_count, 1)
                            self.assertEqual(execution.position, len(progress))
                finally:
                    current_execution.reset(token)
            self.assertEqual(remote.await_count, 1)
