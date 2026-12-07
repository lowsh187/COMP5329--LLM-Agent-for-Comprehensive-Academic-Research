import json
import unittest
from dataclasses import replace
from unittest.mock import patch

import httpx
from openai import AsyncOpenAI

from app.job_execution import JobAborted
from app.llm_client import normalize_stage_object
from app.model_options import settings
from app.review_experiment import model_session


class ResponseFormatTest(unittest.IsolatedAsyncioTestCase):
    def test_only_unambiguous_outer_wrappers_are_repaired(self):
        notes = [{"paper_id": "P1", "source_excerpt": "Exact source quote."}]
        self.assertEqual(normalize_stage_object(notes, "evidence_notes"),
                         ({"evidence_notes": notes}, "wrapped_evidence_note_array"))
        result = {"scholarly_positioning": "Unchanged text"}
        self.assertEqual(normalize_stage_object([result], "scholarly_positioning"),
                         (result, "unwrapped_single_stage_object"))
        invalid = [{"note": "Arbitrary object"}]
        self.assertEqual(normalize_stage_object(invalid, "evidence_notes"), (invalid, None))
        self.assertEqual(normalize_stage_object([result, result], "scholarly_positioning"), ([result, result], None))
        edits = [{"location": "Original text", "basis": "Evidence", "change": "Clarify"}]
        self.assertEqual(normalize_stage_object(edits, "experiment_design_review")[0], {"edits": edits})
        self.assertEqual(normalize_stage_object(edits * 3, "experiment_design_review"), (edits * 3, None))
        scores = [{"criterion": str(i), "score": 1} for i in range(7)]
        self.assertEqual(normalize_stage_object(scores, "independent_final_review")[0], {"criterion_scores": scores})
        self.assertEqual(normalize_stage_object(scores[:1], "independent_final_review"), (scores[:1], None))

    async def test_array_syntax_empty_and_truncated_responses_are_classified_without_retry(self):
        route_settings = replace(settings, llm_api_key="test-only", llm_base_url="https://example.invalid/v1")
        for content, finish, code, root in (
            ('[{"note":"private-source-text"}]', "stop", "expected_top_level_json_object", "list"),
            ('{"note":', "stop", "invalid_json_syntax", None),
            ("", "stop", "empty_response_content", None),
            ('{"note":[]}', "length", "output_token_limit_reached", None),
        ):
            requests = []

            def provider(request):
                body = json.loads(request.content)
                requests.append(body)
                self.assertIn("exactly one JSON OBJECT", body["messages"][0]["content"])
                return httpx.Response(200, json={
                    "id": "test", "model": "mock", "object": "chat.completion", "created": 0,
                    "choices": [{"index": 0, "finish_reason": finish,
                                 "message": {"role": "assistant", "content": content}}],
                    "usage": {"prompt_tokens": 20, "completion_tokens": 10, "total_tokens": 30},
                })

            def sdk(**kwargs):
                return AsyncOpenAI(**kwargs, http_client=httpx.AsyncClient(transport=httpx.MockTransport(provider)))

            with (
                patch.dict("os.environ", {"MODEL_CATALOG_FILE": "", "RESEARCH_CHAT_MODELS": ""}),
                patch("app.model_options.settings", route_settings),
                patch("app.llm_client.AsyncOpenAI", side_effect=sdk),
            ):
                async with model_session(model="qwen4-max") as (client, execution):
                    with self.assertRaisesRegex(JobAborted, "model_response_format_invalid"):
                        await client.complete_json("system", "prompt", stage="evidence_notes")
                    call = client.calls[0]
                    self.assertEqual(call.response_error, code)
                    self.assertEqual(call.response_json_type, root)
                    self.assertEqual(call.http_status, 200)
                    self.assertEqual(execution.used_tokens, 30)
                    self.assertNotIn("private-source-text", call.model_dump_json())
            self.assertEqual(len(requests), 1)

    async def test_session_preserves_safe_call_diagnostics_on_failure(self):
        with (
            patch.dict("os.environ", {"MODEL_CATALOG_FILE": ""}),
            patch("app.model_options.settings", replace(settings, llm_api_key=None)),
            self.assertRaises(JobAborted) as caught,
        ):
            async with model_session(model="qwen4-max") as (client, _):
                from app.models import LLMCallMetrics
                client.calls.append(LLMCallMetrics(stage="evidence_notes", operation="completion", model="qwen4-max",
                                                   error_type="ModelResponseFormatError", response_error="expected_top_level_json_object"))
                raise JobAborted("model_response_format_invalid")
        self.assertEqual(caught.exception.model_calls[0]["response_error"], "expected_top_level_json_object")
