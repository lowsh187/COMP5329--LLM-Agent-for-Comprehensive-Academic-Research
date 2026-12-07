import unittest
from unittest.mock import AsyncMock, patch
from uuid import uuid4

import httpx

from app.job_execution import JobExecution
from app.llm_client import ModelResponseFormatError
from app.main import app, research_owner
from app.models import LLMCallMetrics
from app.partial_results import partial_result
from app.rubric import build_evaluation_prompt
from app.response_schema import stage_schema


class PartialResultsTest(unittest.IsolatedAsyncioTestCase):
    def test_compact_evaluation_keeps_rubric_and_excludes_repeated_stages(self):
        prompt = build_evaluation_prompt(topic="topic", papers_context="Source text", compact=True,
                                         stage_data={"proposal": "Actual proposal", "summary": "REPEATED_STAGE_TEXT"})
        self.assertIn("Actual proposal", prompt)
        self.assertIn("Source text", prompt)
        self.assertNotIn("REPEATED_STAGE_TEXT", prompt)
        self.assertIsNotNone(stage_schema(prompt, "evaluation"))

    def test_pending_provider_call_marks_usage_incomplete(self):
        result = partial_result({"id": uuid4(), "status": "cancelled", "progress": [
            {"name": "proposal", "signature": "reserved"}]})
        self.assertTrue(result["usage_incomplete"])
        self.assertEqual(result["artifacts"], [])

    async def test_truncation_keeps_draft_and_replays_without_charging_again(self):
        progress = []
        execution = JobExecution(uuid4(), progress, AsyncMock())
        traces = []

        async def draft(limit):
            traces.append(LLMCallMetrics(stage="proposal", operation="completion", model="test", total_tokens=25))
            return {"proposal": "A saved research draft."}

        async def truncated(limit):
            traces.append(LLMCallMetrics(stage="evaluation", operation="completion", model="test", total_tokens=10,
                                         error_type="ModelResponseFormatError", response_error="output_token_limit_reached"))
            raise ModelResponseFormatError("output_token_limit_reached", '{"unfinished":')

        draft_call = AsyncMock(side_effect=draft)
        failed_call = AsyncMock(side_effect=truncated)
        await execution.model_call("proposal", "test", ["input"], draft_call, traces, completion=True)
        with self.assertRaises(RuntimeError):
            await execution.model_call("evaluation", "test", ["input"], failed_call, traces, completion=True)
        recovered = JobExecution(execution.job_id, progress, AsyncMock())
        for name, operation in (("proposal", draft_call), ("evaluation", failed_call)):
            try:
                await recovered.model_call(name, "test", ["input"], operation, [], completion=True)
            except RuntimeError:
                pass
        draft_call.assert_awaited_once()
        failed_call.assert_awaited_once()
        self.assertEqual(recovered.used_tokens, 35)
        self.assertEqual(progress[-1]["output"]["raw_response"], '{"unfinished":')
        result = partial_result({"id": execution.job_id, "status": "failed", "progress": progress})
        self.assertEqual(result["artifacts"][0]["content"]["proposal"], "A saved research draft.")
        self.assertIsNone(result["evaluation"])
        self.assertNotIn("unfinished", str(result))

    async def test_nested_retrieval_usage_is_counted_and_no_scores_invented(self):
        result = partial_result({"id": uuid4(), "status": "failed", "progress": [{
            "name": "rag_retrieval", "children": [{"name": "embedding", "output": {
                "output": [[1, 2]], "trace": {"stage": "embedding", "operation": "embedding", "model": "test", "total_tokens": 7}}}],
            "output": {"snapshot_id": "frozen", "papers": [], "metadata": {}}}]})
        self.assertEqual(result["total_tokens"], 7)
        self.assertEqual(result["artifacts"], [])
        self.assertEqual(result["evidence"]["snapshot_id"], "frozen")
        self.assertEqual(result["evaluation_status"], "unavailable")

    async def test_artifacts_endpoint_uses_owner_and_hides_other_jobs(self):
        job_id = uuid4()
        app.dependency_overrides[research_owner] = lambda: "alice"
        try:
            with patch("app.job_store.read", new_callable=AsyncMock, return_value=None) as read:
                async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
                    response = await client.get(f"/api/research/jobs/{job_id}/artifacts")
                self.assertEqual(response.status_code, 404)
                read.assert_awaited_once_with("alice", job_id)
            with patch("app.job_store.read", new_callable=AsyncMock, return_value={
                "id": job_id, "status": "failed", "progress": [], "error": "job_timeout",
            }):
                async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
                    response = await client.get(f"/api/research/jobs/{job_id}/artifacts")
                self.assertEqual(response.status_code, 200)
                self.assertEqual(response.headers["cache-control"], "no-store")
                self.assertIsNone(response.json()["evaluation"])
        finally:
            app.dependency_overrides.pop(research_owner, None)
