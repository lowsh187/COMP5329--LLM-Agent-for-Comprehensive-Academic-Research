import asyncio
import json
import os
import subprocess
import sys
import unittest
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch
from uuid import uuid4

import httpx
from openai import AsyncOpenAI

from app import job_store
from app.fallback import fallback_evaluation, fallback_stage_outputs
from app.job_execution import JobAborted, JobExecution, config_version
from app.literature_client import search_literature
from app.main import app
from app.models import ClaimEvidence, Evaluation, Paper, ResearchRequest, ResearchResult
from app.pipeline import audit_claims, run_research_pipeline, supplement_claim, supplement_evidence
from app.rubric import RUBRIC_CRITERIA
from app.worker import execute_job


class EvidenceTest(unittest.IsolatedAsyncioTestCase):
    async def test_retrieval_reports_empty_rate_limited_and_unavailable_separately(self):
        def provider(request):
            if request.url.host == "export.arxiv.org":
                return httpx.Response(200, text='<feed xmlns="http://www.w3.org/2005/Atom"/>')
            if request.url.host == "api.semanticscholar.org":
                return httpx.Response(429)
            raise httpx.ReadTimeout("test timeout", request=request)

        real_client = httpx.AsyncClient

        def http_client(**kwargs):
            return real_client(transport=httpx.MockTransport(provider), **kwargs)

        with (
            patch("httpx.AsyncClient", side_effect=http_client),
            patch("app.arxiv_client.wait_for_request_slot", new_callable=AsyncMock),
            patch("app.semantic_scholar_client.wait_for_request_slot", new_callable=AsyncMock),
            patch("app.crossref_client.wait_for_request_slot", new_callable=AsyncMock),
            patch("app.semantic_scholar_client.start_cooldown"),
            patch("app.literature_client.read_json", return_value=None),
            patch("app.literature_client.SOURCE_REQUEST_DELAY_SECONDS", 0),
        ):
            diagnostics = {}
            await search_literature("Controlled query", 5, diagnostics=diagnostics)
        self.assertEqual(
            {source: entry["status"] for source, entry in diagnostics["sources"].items()},
            {"arXiv": "empty", "Semantic Scholar": "rate_limited", "Crossref": "unavailable"},
        )

    async def test_pipeline_audits_an_unsupported_claim_after_enough_notes(self):
        topic = "Enrollment in the trial"
        claim = "The trial enrolled 12 people."
        originals = [
            Paper(title=f"Study {i}", authors=[], abstract=f"Evidence {i}.", url=f"https://example.invalid/{i}")
            for i in (1, 2)
        ]
        addition = Paper(title="Enrollment study", authors=[], abstract=claim, url="https://example.invalid/new")
        model = SimpleNamespace(
            enabled=True, client=None, close=AsyncMock(), calls=[], prompt_tokens=0, completion_tokens=0, total_tokens=0,
            complete_json=AsyncMock(side_effect=[
                {"evidence_notes": [
                    {"paper_id": f"P{i}", "source_excerpt": paper.abstract} for i, paper in enumerate(originals, 1)
                ]},
                {"claims": [{"claim": claim, "supported": False}]},
                {"query": "trial enrollment population"},
                {"evidence_notes": [{"paper_id": "P3", "source_excerpt": claim}]},
                {"claims": [{"claim": claim, "supported": True, "paper_id": "P3", "excerpt": claim}]},
            ]),
        )
        stages = {**fallback_stage_outputs(topic), "proposal": claim}
        with (
            patch("app.pipeline.LLMClient", return_value=model),
            patch("app.pipeline.retrieve_for_run", new=AsyncMock(side_effect=[(originals, {}), ([addition], {})])) as retrieve,
            patch("app.pipeline.rerank_papers_by_query", new=AsyncMock(return_value=(originals, []))),
            patch("app.pipeline.cluster_literature", new=AsyncMock(return_value=[])),
            patch("app.pipeline.run_llm_stages", new=AsyncMock(return_value=(stages, {}))),
            patch("app.pipeline.run_logic_graph_check", new=AsyncMock(return_value=None)),
            patch("app.pipeline.run_evaluation", new=AsyncMock(return_value=fallback_evaluation())),
            patch("app.pipeline.save_retrieval_snapshot", return_value="saved") as snapshot,
            patch("app.pipeline.save_run"),
        ):
            result = await run_research_pipeline(ResearchRequest(topic=topic, pipeline_mode="judgement_light"))
        self.assertEqual(retrieve.await_count, 2)
        self.assertEqual(result.claim_evidence[0].paper_id, "P3")
        self.assertEqual(result.claim_ledger.retrieval_snapshot_id, "saved")
        entry = result.claim_ledger.entries[0]
        self.assertEqual((entry.verdict, entry.source.paper_id, entry.source.excerpt), ("supported", "P3", claim))
        self.assertEqual(result.proposal[entry.proposal_start:entry.proposal_end], claim)
        self.assertNotIn("verdict", result.model_dump(mode="json")["claim_evidence"][0])
        self.assertEqual(result.papers, [*originals, addition])
        self.assertTrue(result.embedding_analysis["retrieval_followup"]["resolved"])
        self.assertEqual(snapshot.call_args.args[2], result.papers)

    async def test_supplement_targets_the_unverified_claim_without_relabeling_papers(self):
        old = Paper(title="Original", authors=[], abstract="Original evidence.", url="https://example.invalid/old")
        new = Paper(title="Additional", authors=[], abstract="The trial enrolled 12 people.", url="https://example.invalid/new")
        model = AsyncMock()
        model.complete_json.side_effect = [
            {"query": "trial enrollment population"},
            {"evidence_notes": [{"paper_id": "P2", "source_excerpt": new.abstract}]},
        ]
        with patch("app.pipeline.retrieve_for_run", new=AsyncMock(return_value=([old, new], {}))) as retrieve:
            papers, notes, details = await supplement_claim(model, "Trial study", "Trial study", [old], new.abstract)
        retrieve.assert_awaited_once()
        self.assertEqual([paper.title for paper in papers], ["Additional"])
        self.assertEqual([note.paper_id for note in notes], ["P2"])
        self.assertEqual(details["claim"], new.abstract)

    async def test_one_followup_and_exact_claim_excerpt(self):
        paper = Paper(title="Trial", authors=[], abstract="The trial included 12 participants.", url="https://doi.org/10.1000/trial")
        llm = AsyncMock()
        llm.complete_json.side_effect = [
            {"query": "trial empirical comparator"},
            {"evidence_notes": [{"paper_id": "P1", "source_excerpt": paper.abstract}]},
        ]
        with patch("app.pipeline.retrieve_for_run", new=AsyncMock(return_value=([paper], {}))) as retrieve:
            papers, notes, details = await supplement_evidence(llm, "Original topic", "Original topic", 5, [], [])
        retrieve.assert_awaited_once_with("trial empirical comparator", 5, "targeted_retrieval")
        self.assertTrue(details["resolved"])
        self.assertEqual(notes[0].paper_id, "P1")
        llm.complete_json.side_effect = None
        llm.complete_json.return_value = {"claims": [
            {"claim": "The trial included 12 participants.", "supported": True, "paper_id": "P1", "excerpt": paper.abstract},
            {"claim": "It improved accuracy.", "supported": True, "paper_id": "P1", "excerpt": "invented quote"},
            {"claim": "This claim was never in the proposal.", "supported": True, "paper_id": "P1", "excerpt": paper.abstract},
        ]}
        claims = await audit_claims(llm, f"{paper.abstract} It improved accuracy.", "", papers)
        self.assertEqual([item.status for item in claims], ["supported", "needs_verification"])
        self.assertEqual(paper.abstract[claims[0].abstract_start:claims[0].abstract_end], claims[0].excerpt)

    async def test_paid_step_is_replayed_and_unconfirmed_payment_is_not_retried(self):
        stored = []

        async def save(value):
            stored[:] = json.loads(json.dumps(value))

        call = AsyncMock(return_value={"answer": 1})
        execution = JobExecution(uuid4(), [], save)
        await execution.step("paid", ["prompt"], call, paid=True)
        recovered = JobExecution(execution.job_id, stored, save)
        self.assertEqual(await recovered.step("paid", ["prompt"], call, paid=True), {"answer": 1})
        call.assert_awaited_once()
        crash = AsyncMock(side_effect=asyncio.CancelledError())
        with self.assertRaises(asyncio.CancelledError):
            await recovered.step("interrupted", [], crash, paid=True)
        restarted = JobExecution(execution.job_id, stored, save)
        await restarted.step("paid", ["prompt"], call, paid=True)
        with self.assertRaisesRegex(JobAborted, "provider_outcome_unknown"):
            await restarted.step("interrupted", [], crash, paid=True)
        crash.assert_awaited_once()


@unittest.skipUnless(os.getenv("RESEARCH_TEST_DATABASE_URL"), "Set RESEARCH_TEST_DATABASE_URL to a disposable PostgreSQL database")
class PostgresTest(unittest.TestCase):
    def test_queue_end_to_end(self):
        with asyncio.Runner(loop_factory=asyncio.SelectorEventLoop if sys.platform == "win32" else None) as runner:
            runner.run(self.exercise_queue())

    async def exercise_queue(self):
        from dataclasses import replace

        import app.main as api
        import app.worker as worker

        settings = replace(
            job_store.settings, database_url=os.environ["RESEARCH_TEST_DATABASE_URL"],
            research_proxy_token="test-proxy-token", llm_api_key="test-only",
            llm_base_url="https://model.invalid/v1",
            jobs_per_user=2, jobs_per_minute=4, job_max_attempts=3,
        )
        owner = f"tester-{uuid4()}"
        topic = {"topic": "Testing checkpoint recovery", "condition": "baseline_with_retrieval"}
        headers = {"X-Research-User": owner, "X-Research-Proxy-Token": settings.research_proxy_token}
        other = {**headers, "X-Research-User": "other"}
        api_path = "/api/research/jobs"
        attempts = []
        provider_mode = "success"

        def provider(request):
            attempts.append(request.url.path)
            if provider_mode == "rate_limited":
                return httpx.Response(429, json={"error": {"message": "test rate limit"}})
            if provider_mode == "timeout":
                raise httpx.ReadTimeout("test timeout", request=request)
            scores = [{"criterion": item.name, "score": item.weight} for item in RUBRIC_CRITERIA]
            prompt = json.loads(request.content)["messages"][-1]["content"]
            output = {"criterion_scores": scores} if '"criterion_scores"' in prompt else {"proposal": "A final draft."}
            return httpx.Response(200, json={
                "id": "test", "model": "mock-model", "object": "chat.completion", "created": 0,
                "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": json.dumps(output)}}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
            })

        def sdk(**kwargs):
            return AsyncOpenAI(
                **kwargs, http_client=httpx.AsyncClient(transport=httpx.MockTransport(provider)),
            )

        with (
            patch.dict(os.environ, {
                "MODEL_CATALOG_FILE": "", "RESEARCH_CHAT_MODELS": "", "RESEARCH_EMBEDDING_MODELS": "",
                "RESEARCH_DEFAULT_GENERATION_MODEL": "", "RESEARCH_DEFAULT_REVIEWER_MODEL": "",
                "RESEARCH_DEFAULT_EMBEDDING_MODEL": "",
            }),
            patch.object(job_store, "settings", settings),
            patch.object(api, "settings", settings),
            patch.object(worker, "settings", settings),
            patch("app.model_options.settings", settings),
            patch("app.llm_client.settings", settings),
            patch("app.llm_client.AsyncOpenAI", side_effect=sdk),
        ):
            await job_store.migrate()
            await job_store.migrate()
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
                self.assertEqual((await client.get("/health")).status_code, 200)
                self.assertEqual((await client.post(api_path, json=topic)).status_code, 401)
                self.assertEqual((await client.post("/api/research/run", json=topic)).status_code, 404)
                same_headers = {**headers, "Idempotency-Key": "same"}
                a, b = await asyncio.gather(*[client.post(api_path, headers=same_headers, json=topic) for _ in range(2)])
                self.assertEqual([a.status_code, b.status_code], [202, 202])
                job_id = a.json()["id"]
                self.assertEqual(job_id, b.json()["id"])
                self.assertEqual((await client.post(api_path, headers=same_headers, json={**topic, "topic": "Different topic"})).status_code, 409)
                self.assertEqual((await client.get(f"{api_path}/{job_id}", headers=other)).status_code, 404)
                self.assertEqual((await client.get(f"{api_path}/{job_id}/result", headers=headers)).status_code, 409)

                job, empty = await asyncio.gather(job_store.claim(), job_store.claim())
                first = job or empty
                self.assertTrue((job is None) != (empty is None))
                self.assertEqual(str(first["id"]), job_id)
                await execute_job(first)
                self.assertEqual(len(attempts), 2)
                response = await client.get(f"{api_path}/{job_id}/result", headers=headers)
                self.assertEqual(response.status_code, 200)
                self.assertEqual(response.json()["metrics"]["total_tokens"], 30)

                concurrent_owner = {**headers, "X-Research-User": owner + "-concurrent"}
                distinct = await asyncio.gather(*(
                    client.post(api_path, headers={**concurrent_owner, "Idempotency-Key": key}, json=topic)
                    for key in ("parallel-a", "parallel-b")
                ))
                self.assertEqual([response.status_code for response in distinct], [202, 202])
                distinct_ids = {response.json()["id"] for response in distinct}
                self.assertEqual(len(distinct_ids), 2)
                claimed = await asyncio.gather(job_store.claim(), job_store.claim())
                self.assertEqual({str(job["id"]) for job in claimed}, distinct_ids)
                await asyncio.gather(*(execute_job(job) for job in claimed))
                for run_id in distinct_ids:
                    response = await client.get(f"{api_path}/{run_id}/result", headers=concurrent_owner)
                    self.assertEqual(response.status_code, 200)
                    self.assertEqual(response.json()["run_id"], run_id)

                req = ResearchRequest(topic="Second research request")
                saved = await job_store.submit(owner, "recover", req, config_version())
                first = await job_store.claim()
                self.assertEqual(first["id"], saved["id"])
                await job_store.checkpoint(first["id"], first["lease_token"], [{"signature": "completed", "output": ["saved"]}])
                async with job_store.transaction() as connection:
                    await connection.execute("UPDATE jobs SET lease_until = now() - interval '1 second' WHERE id = %s", (first["id"],))
                recovered = await job_store.claim()
                self.assertEqual(recovered["attempts"], 2)
                self.assertEqual(recovered["progress"][0]["output"], ["saved"])
                self.assertFalse(await job_store.heartbeat(first["id"], first["lease_token"]))
                with self.assertRaises(job_store.LeaseLost):
                    await job_store.checkpoint(first["id"], first["lease_token"], [])
                paper = Paper(title="Trial", authors=[], abstract="Trial evidence.", url="https://doi.org/10.1000/Test")
                output = ResearchResult(
                    run_id=str(recovered["id"]), topic=req.topic, retrieval_snapshot_id=f"job-{recovered['id']}",
                    papers=[paper], proposal="Trial evidence.", evaluation=Evaluation(
                        clarity=3, logic=3, novelty=3, feasibility=3, literature_alignment=3,
                    ),
                    claim_evidence=[ClaimEvidence(
                        claim="Trial evidence.", status="supported", paper_id="P1", excerpt=paper.abstract,
                        abstract_start=0, abstract_end=len(paper.abstract),
                    )],
                )
                await job_store.finish(recovered["id"], recovered["lease_token"], output=output)
                async with job_store.transaction() as connection:
                    row = await (await connection.execute(
                        "SELECT chunk_id FROM claim_evidence WHERE run_id = %s", (recovered["id"],),
                    )).fetchone()
                self.assertIsNotNone(row["chunk_id"])

                for key in ("cancel", "quota"):
                    response = await client.post(api_path, headers={**headers, "Idempotency-Key": key}, json=topic)
                    self.assertEqual(response.status_code, 202)
                response = await client.post(api_path, headers={**headers, "Idempotency-Key": "over"}, json=topic)
                self.assertEqual(response.status_code, 429)
                running = await job_store.claim()
                job_id = running["id"]
                self.assertEqual((await client.delete(f"{api_path}/{job_id}", headers=other)).status_code, 404)
                response = await client.delete(f"{api_path}/{job_id}", headers=headers)
                self.assertEqual(response.json()["status"], "cancelled")
                self.assertFalse(await job_store.heartbeat(job_id, running["lease_token"]))
                queued = await job_store.claim()
                await job_store.cancel(owner, queued["id"])

                for mode, error in (
                    ("rate_limited", "provider_rate_limited"), ("timeout", "provider_outcome_unknown"),
                ):
                    provider_mode = mode
                    before = len(attempts)
                    saved = await job_store.submit(
                        owner + "-failures", mode, ResearchRequest.model_validate(topic), config_version(),
                    )
                    await execute_job(await job_store.claim())
                    failed = await job_store.read(owner + "-failures", saved["id"])
                    self.assertEqual((failed["status"], failed["error"]), ("failed", error))
                    self.assertEqual(len(attempts), before + 1)

    def test_worker_process_restarts_from_saved_model_response(self):
        with asyncio.Runner(loop_factory=asyncio.SelectorEventLoop if sys.platform == "win32" else None) as runner:
            runner.run(self.exercise_process_restart())

    async def exercise_process_restart(self):
        from dataclasses import replace

        url = os.environ["RESEARCH_TEST_DATABASE_URL"]
        settings = replace(job_store.settings, database_url=url)
        owner = f"restart-{uuid4()}"
        helper = Path(__file__).with_name("worker_test_process.py")
        backend = helper.resolve().parents[1]

        async def wait_until(check, seconds=20):
            async with asyncio.timeout(seconds):
                while True:
                    value = await check()
                    if value:
                        return value
                    await asyncio.sleep(0.2)

        with TemporaryDirectory() as temp, patch.object(job_store, "settings", settings):
            log = Path(temp) / "provider.txt"
            env = {
                **os.environ, "DATABASE_URL": url, "LLM_API_KEY": "test-only", "PHASE1_CALL_LOG": str(log),
                "PYTHONPATH": str(backend),
            }
            await job_store.migrate()
            saved = await job_store.submit(
                owner, "process", ResearchRequest(topic="Process restart test", condition="baseline_with_retrieval"),
                config_version(),
            )
            job_id = saved["id"]

            async def ready():
                row = await job_store.read(owner, job_id)
                return row if row["progress"] and "output" in row["progress"][0] else None

            def start(mode):
                return subprocess.Popen(
                    [sys.executable, str(helper), mode], cwd=backend, env=env,
                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                    creationflags=subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0,
                )

            first = start("pause")
            try:
                first_state = await wait_until(ready)
                self.assertEqual(first_state["attempts"], 1)
            finally:
                if first.poll() is None:
                    first.kill()
                first.wait(timeout=5)

            # Advance the lease to test immediate takeover after terminating the first process.
            async with job_store.transaction() as connection:
                await connection.execute("UPDATE jobs SET lease_until = now() - interval '1 second' WHERE id = %s", (job_id,))
            second = start("resume")
            try:
                async def completed():
                    row = await job_store.read(owner, job_id)
                    return row if row["status"] in {"succeeded", "failed"} else None

                final = await wait_until(completed)
                self.assertEqual(final["status"], "succeeded", final["error"])
                self.assertEqual(final["attempts"], 2)
                self.assertEqual(log.read_text().splitlines(), ["baseline", "evaluation"])
            finally:
                if second.poll() is None:
                    second.kill()
                second.wait(timeout=5)


if __name__ == "__main__":
    unittest.main()
