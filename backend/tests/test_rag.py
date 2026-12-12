import asyncio
import copy
import os
from contextlib import asynccontextmanager
from datetime import datetime, timezone
import unittest
from dataclasses import replace
from unittest.mock import AsyncMock, patch
from uuid import uuid4

from app import job_store, rag_store
from app.embedding_store import cached_vectors
from app.job_execution import JobAborted, JobExecution, current_execution
from app.models import LLMCallMetrics, Paper, ResearchRequest
from app.rag import canonical_query, relevance, retrieve_checkpointed


class RelevanceTest(unittest.TestCase):
    def test_hybrid_pool_does_not_drop_semantic_hits_when_keywords_fill_the_limit(self):
        rows = {key:{"version_id":key,"payload":{}} for key in "abc"}
        merged = rag_store.merge_candidates([rows["a"],rows["b"]],[rows["c"],rows["a"]],2)
        self.assertEqual([row["version_id"] for row in merged],["a","c"])

    def test_query_identity_and_explicit_weak_candidates(self):
        self.assertEqual(canonical_query('  The application of AI in Cybersecurity '),
                         canonical_query('the application of ai in cybersecurity'))
        unrelated = Paper(title="AI in NPC games", abstract="Artificial intelligence dialogue in games.", authors=[], url="https://example.invalid/game")
        self.assertEqual(relevance(unrelated, "the application of AI in cybersecurity")[2], "domain_mismatch")
        phishing = unrelated.model_copy(update={"title":"AdaPhish", "abstract":"Phishing detection and defense evaluation."})
        self.assertTrue(relevance(phishing,"AI in cybersecurity")[0])
        no_abstract = unrelated.model_copy(update={"title": "Cybersecurity", "abstract": ""})
        self.assertEqual(relevance(no_abstract, "cybersecurity")[2], "metadata_only")


class ColdEmbeddingBudgetTest(unittest.IsolatedAsyncioTestCase):
    async def test_cold_pool_completes_and_replays_under_autonomous_call_budget(self):
        sent = []
        store = {}
        checkpoints = []
        job_id = uuid4()

        async def cached(profile, hashes):
            return {key: store[key] for key in hashes if key in store}

        async def save(profile, config, hashes, vectors):
            store.update(zip(hashes, vectors, strict=True))

        class Client:
            embedding_model = "test"

            def __init__(self, execution):
                self.execution = execution
                self.calls = []
                self.prompt_tokens = self.completion_tokens = self.total_tokens = 0

            async def _uncached_embed_texts(self, texts, *, stage):
                async def paid(_):
                    sent.append((stage, len(texts)))
                    self.calls.append(LLMCallMetrics(stage=stage, model="test", operation="embedding",
                                                    total_tokens=6000))
                    return [[1.0] for _ in texts]
                return await self.execution.model_call(stage, "test", texts, paid, self.calls, completion=False)

        request = ResearchRequest(topic="Fixed cold retrieval", execution_mode="autonomous")
        with (patch("app.embedding_store.profile_for", return_value=("profile", {})),
              patch("app.rag_store.cached_embeddings", side_effect=cached),
              patch("app.rag_store.save_embeddings", side_effect=save)):
            for attempt in range(2):
                execution = JobExecution(job_id, checkpoints, AsyncMock(), enforce_token_limits=False)
                execution.agent_budget = True
                client = Client(execution)

                async def rank(owner):
                    query = request.topic
                    await cached_vectors(client, [query], "rag_query_embedding")
                    vectors = await cached_vectors(client, [query, *[f"Paper {i}" for i in range(100)]],
                                                   "rag_candidate_embedding")
                    return {"count": len(vectors)}

                token = current_execution.set(execution)
                try:
                    snapshot = await retrieve_checkpointed(client, request, operation=rank)
                    self.assertEqual(snapshot["count"], 101)
                    self.assertEqual(execution.provider_usage()["embedding_calls"], 6)
                finally:
                    current_execution.reset(token)
                self.assertEqual(sent, [("rag_query_embedding", 1)] + [("rag_candidate_embedding", 20)] * 5)


    async def test_exhausted_embedding_calls_publish_a_readable_fallback(self):
        from app.embedding_store import input_hash
        from app.literature_clustering import paper_text

        papers = [
            Paper(title=f"Learning feedback study {i}", abstract=f"Programming feedback and retention, trial {i}.",
                  authors=[], url=f"https://example.invalid/{i}")
            for i in range(25)
        ]
        request = ResearchRequest(topic="Programming feedback and retention", execution_mode="autonomous",
                                  fulltext_mode="abstract", max_papers=5)
        pool = {"id": uuid4(), "query": request.topic, "payload": {}}

        @asynccontextmanager
        async def unlocked(*_):
            yield

        for cap, mode in ((0, "keyword_only"), (1, "keyword_only"), (2, "partial_embedding_and_keyword")):
            with self.subTest(cap=cap):
                execution = JobExecution(uuid4(), [], AsyncMock(), enforce_token_limits=False)
                execution.agent_budget = True
                execution.agent_embedding_call_budget = cap
                execution.rag_owner = "alice"
                cache = {}

                async def cached(profile, hashes):
                    return {key: cache[key] for key in hashes if key in cache}

                async def save(profile, config, hashes, vectors):
                    cache.update(zip(hashes, vectors, strict=True))

                class Client:
                    embedding_model = "test"
                    prompt_tokens = completion_tokens = total_tokens = 0

                    def __init__(self):
                        self.execution = execution
                        self.calls = []

                    async def embed_texts(self, texts, *, stage):
                        return await cached_vectors(self, texts, stage)

                    async def _uncached_embed_texts(self, texts, *, stage):
                        async def paid(_):
                            self.calls.append(LLMCallMetrics(stage=stage, model="test", operation="embedding"))
                            return [[1.0] for _ in texts]
                        return await self.execution.model_call(stage, "test", texts, paid, self.calls, completion=False)

                client = Client()
                token = current_execution.set(execution)
                try:
                    with (patch("app.rag.profile_for", return_value=("profile", {})),
                          patch("app.embedding_store.profile_for", return_value=("profile", {})),
                          patch("app.rag.model_entry", return_value={}),
                          patch("app.rag.english_query", AsyncMock(return_value=request.topic)),
                          patch("app.rag_store.build_lock", unlocked),
                          patch("app.rag_store.head", AsyncMock(return_value=None)),
                          patch("app.rag_store.corpus", AsyncMock(return_value=papers)) as corpus,
                          patch("app.rag_store.save_pool", AsyncMock(return_value=pool)),
                          patch("app.rag_store.cached_embeddings", side_effect=cached),
                          patch("app.rag_store.save_embeddings", side_effect=save),
                          patch("app.rag_store.ingest", AsyncMock(return_value=list(range(len(papers))))),
                          patch("app.rag_store.link_vectors", AsyncMock()) as link,
                          patch("app.rag_store.ranking", AsyncMock(return_value=None)),
                          patch("app.rag_store.publish", AsyncMock()) as publish):
                        snapshot = await retrieve_checkpointed(client, request)
                        replayed = JobExecution(execution.job_id, execution.progress, AsyncMock(), enforce_token_limits=False)
                        replayed.agent_budget = True
                        replayed.agent_embedding_call_budget = cap
                        replayed.rag_owner = "alice"
                        replay_client = Client()
                        replay_client.execution = replayed
                        replay_token = current_execution.set(replayed)
                        try:
                            self.assertEqual(await retrieve_checkpointed(replay_client, request), snapshot)
                        finally:
                            current_execution.reset(replay_token)
                        publish.assert_awaited_once()
                finally:
                    current_execution.reset(token)

                self.assertEqual(len(client.calls), cap)
                self.assertEqual(corpus.await_args.args[3], [1.0] if cap else None)
                self.assertTrue(snapshot["metadata"]["embedding_budget_exhausted"])
                self.assertEqual(snapshot["metadata"]["ranking_mode"], mode)
                self.assertEqual(snapshot["metadata"]["quality"], "limited")
                self.assertEqual(len(snapshot["papers"]), request.max_papers)
                if cap == 2:
                    self.assertEqual(set(link.await_args.args[2]), {
                        input_hash(paper_text(p)) for p in papers if input_hash(paper_text(p)) in cache
                    })
                else:
                    link.assert_not_awaited()


@unittest.skipUnless(os.getenv("RESEARCH_TEST_DATABASE_URL"), "Requires a disposable PostgreSQL database")
class RagDatabaseTest(unittest.IsolatedAsyncioTestCase):
    async def test_stable_snapshots_models_refresh_concurrency_vectors_and_recovery(self):
        settings = replace(job_store.settings, database_url=os.environ["RESEARCH_TEST_DATABASE_URL"])
        owner = "rag-test-" + str(uuid4())
        profile_prefix = str(uuid4())
        publications = [Paper(title=f"Cybersecurity intrusion study {i}", abstract=f"Cybersecurity phishing evaluation variant {i}.",
                              authors=[], doi=f"10.5555/{profile_prefix}.{i}", url=f"https://example.invalid/{i}") for i in range(3)]
        publications += [Paper(title="AI in NPC games", abstract="Dialogue and game design.", authors=[], url="https://example.invalid/game")]
        remote = AsyncMock(return_value=publications)
        paid = []

        def profile(model):
            return profile_prefix + model, {"provider": "test", "model": model}

        class Stub:
            def __init__(self, parent, embedding_model="embed-a"):
                self.embedding_model = embedding_model
                self.execution = parent
                self.calls = []
                self.prompt_tokens = self.completion_tokens = self.total_tokens = 0

            async def embed_texts(self, texts, *, stage):
                return await cached_vectors(self, texts, stage)

            async def _uncached_embed_texts(self, texts, *, stage):
                async def operation(_):
                    paid.append((self.embedding_model, list(texts)))
                    await asyncio.sleep(.01)
                    self.calls.append(LLMCallMetrics(stage=stage, model=self.embedding_model, operation="embedding",
                                                   prompt_tokens=10, total_tokens=10))
                    return [[1.0, 0.1 if "variant 1" in text else 0.2, 0.1] for text in texts]
                return await self.execution.model_call(stage, self.embedding_model, texts, operation, self.calls, completion=False)

        async def run(request, saved=None, embedding_model="embed-a"):
            parent = JobExecution(uuid4(), saved or [], AsyncMock())
            parent.rag_owner = owner
            client = Stub(parent, embedding_model)
            token = current_execution.set(parent)
            try:
                result = await retrieve_checkpointed(client, request)
            finally:
                current_execution.reset(token)
            return result, parent

        request = ResearchRequest(topic="the application of ai in cybersecurity", max_papers=2, embedding_model="embed-a")
        with (patch.object(job_store, "settings", settings),
              patch("app.rag.enrich_fulltext", AsyncMock(return_value={"documents": [], "selected_chunks": []})),
              patch("app.rag.profile_for", side_effect=profile),
              patch("app.embedding_store.profile_for", side_effect=profile),
              patch("app.rag.model_entry", return_value={}),
              patch("app.rag.search_candidates", remote)):
            await job_store.migrate()
            await job_store.migrate()
            # Start at an owner-private cold query even when other test data exists.
            results = await asyncio.gather(run(request.model_copy(update={"retrieval_pool_group": owner})),
                                           run(request.model_copy(update={"retrieval_pool_group": owner})))
            first, execution = next(item for item in results if item[1].progress[0]["children"])
            self.assertEqual(results[1][0]["snapshot_id"], first["snapshot_id"])
            self.assertEqual(remote.await_count, 1)
            self.assertEqual(first["metadata"]["selected_count"], 2)
            self.assertNotIn("game", " ".join(p["title"] for p in first["papers"]).lower())
            self.assertEqual(len(execution.progress), 1)
            calls = len(paid)
            same = request.model_copy(update={"retrieval_pool_group": owner, "generation_model": "another-chat",
                                               "topic": "The application of AI in Cybersecurity"})
            reused, _ = await run(same)
            self.assertEqual(reused, first)
            self.assertEqual(len(paid), calls)
            replayed, recovery = await run(request.model_copy(update={"retrieval_pool_group": owner}), copy.deepcopy(execution.progress))
            self.assertEqual(replayed, first)
            self.assertEqual(len(paid), calls)
            self.assertEqual(recovery.used_tokens, execution.used_tokens)
            other, _ = await run(request.model_copy(update={"retrieval_pool_group": owner, "embedding_model": "embed-b"}), embedding_model="embed-b")
            self.assertEqual(other["metadata"]["pool_id"], first["metadata"]["pool_id"])
            self.assertNotEqual(other["snapshot_id"], first["snapshot_id"])
            self.assertEqual(remote.await_count, 1)
            refreshed, _ = await run(request.model_copy(update={"retrieval_mode": "refresh", "retrieval_pool_group": owner}))
            self.assertNotEqual(refreshed["metadata"]["pool_id"], first["metadata"]["pool_id"])
            self.assertEqual(remote.await_count, 2)
            self.assertEqual(await rag_store.frozen(owner, first["snapshot_id"]), first)
            with self.assertRaises(ValueError):
                await rag_store.frozen("another-owner", first["snapshot_id"])
            unknown = copy.deepcopy(execution.progress)
            unknown[0].pop("output")
            unknown[0]["children"][-1].pop("output")
            with self.assertRaisesRegex(JobAborted, "provider_outcome_unknown"):
                await run(request.model_copy(update={"retrieval_pool_group": owner}), unknown)
            # Exercise indexed lexical + database vector recall without remote APIs.
            candidates = await rag_store.corpus("cybersecurity", ["cybersecurity"], profile("embed-a")[0], [1.0,.2,.1], 100)
            self.assertTrue(any(p.title == publications[0].title for p in candidates))
            # Historical imports retain their time and cannot replace a newer head.
            async with job_store.transaction() as connection:
                old_head = await (await connection.execute(
                    "SELECT h.version_id FROM rag_document_heads h JOIN paper_aliases a ON a.paper_id=h.paper_id WHERE a.identifier=%s",
                    ("doi:"+publications[0].doi,),
                )).fetchone()
            await rag_store.ingest([publications[0].model_copy(update={"abstract":"Old cybersecurity abstract."})],
                                   fetched_at=datetime(2020,1,1,tzinfo=timezone.utc))
            async with job_store.transaction() as connection:
                new_head = await (await connection.execute(
                    "SELECT h.version_id FROM rag_document_heads h JOIN paper_aliases a ON a.paper_id=h.paper_id WHERE a.identifier=%s",
                    ("doi:"+publications[0].doi,),
                )).fetchone()
            self.assertEqual(old_head,new_head)
            # The main pipeline must preserve the database snapshot through storage,
            # and must not let model-dependent follow-ups mutate its paper list.
            from app.fallback import fallback_evaluation, fallback_stage_outputs
            from app.pipeline import run_research_pipeline
            from app.research_store import store_run
            from psycopg.types.json import Jsonb
            job_id = uuid4()
            selected_request = same.model_copy(update={"generation_model": "gpt-4o-mini", "reviewer_model": "gpt-4o-mini", "temperature": .3})
            async with job_store.transaction() as connection:
                await connection.execute(
                    "INSERT INTO jobs(id,owner,idempotency_key,request,config_version,status) VALUES (%s,%s,%s,%s,%s,'succeeded')",
                    (job_id,owner,str(job_id),Jsonb(selected_request.model_dump(mode="json")),"test"),
                )
            parent = JobExecution(job_id, [], AsyncMock())
            parent.rag_owner = owner
            client = Stub(parent)
            client.model, client.enabled, client.temperature, client.output_language = "gpt-4o-mini", True, .3, "English"
            client.close = AsyncMock()
            stages = fallback_stage_outputs(selected_request.topic)
            token = current_execution.set(parent)
            try:
                with (patch("app.pipeline.settings", settings), patch("app.pipeline.resolve_options", side_effect=lambda value:value),
                      patch("app.pipeline.LLMClient", return_value=client),
                      patch("app.pipeline.connection_for", return_value={"provider":"test","api_model":"test"}),
                      patch("app.pipeline.generate_evidence_notes", new=AsyncMock(return_value=[])),
                      patch("app.pipeline.cluster_literature", new=AsyncMock(return_value=[])),
                      patch("app.pipeline.run_llm_stages", new=AsyncMock(return_value=(stages,{}))),
                      patch("app.pipeline.run_proposal_refinement", new=AsyncMock(return_value=(stages,None))),
                      patch("app.pipeline.run_logic_graph_check", new=AsyncMock(return_value=None)),
                      patch("app.pipeline.run_evaluation", new=AsyncMock(return_value=fallback_evaluation())),
                      patch("app.pipeline.audit_claims", new=AsyncMock(return_value=[])),
                      patch("app.pipeline.supplement_claim", new_callable=AsyncMock) as supplement):
                    output = await run_research_pipeline(selected_request)
                    supplement.assert_not_awaited()
                self.assertTrue(output.retrieval_snapshot_id.startswith("rag-"))
                async with job_store.transaction() as connection:
                    await store_run(connection,job_id,output,job_id=job_id)
            finally:
                current_execution.reset(token)
