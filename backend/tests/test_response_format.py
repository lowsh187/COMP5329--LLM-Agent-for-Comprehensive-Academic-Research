import json
import unittest
from dataclasses import replace
from pathlib import Path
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

    def test_agent_planning_only_repairs_unambiguous_array_wrappers(self):
        from app.research_tools import ActionDecision

        action = {"tool": "read_papers", "arguments": {"ids": ["P1"]}, "reason": "Read the source"}
        decision = {"evidence_gap": "Need evidence", "actions": [action], "ready": False}
        for payload, normalization in (
            ([decision], "unwrapped_single_stage_object"),
            ([action], "wrapped_agent_action_array"),
        ):
            result, marker = normalize_stage_object(payload, "agent_plan_1")
            self.assertEqual(marker, normalization)
            decoded = ActionDecision.model_validate(result)
            self.assertFalse(decoded.ready)
            self.assertEqual(decoded.actions[0].arguments, action["arguments"])

        for invalid in ([], [decision, decision], [{"tool": "read_papers"}], [action] * 5):
            self.assertEqual(normalize_stage_object(invalid, "agent_plan_1"), (invalid, None))

    def test_agent_planning_accepts_long_evidence_gap_and_keeps_actions(self):
        from app.research_tools import ActionDecision

        evidence_gap = "Missing evidence. " * 100
        actions = [{"tool": "read_papers", "arguments": {"ids": ["P1"]}, "reason": "Read the source"}]
        decision = ActionDecision.model_validate({"evidence_gap": evidence_gap, "actions": actions, "ready": False})
        self.assertEqual(decision.evidence_gap, evidence_gap)
        self.assertEqual([action.model_dump(exclude_unset=True) for action in decision.actions], actions)
        self.assertNotIn("maxLength", ActionDecision.model_json_schema()["properties"]["evidence_gap"])

    def test_agent_planning_ignores_only_echoed_server_execution_ids(self):
        from pydantic import ValidationError
        from app.research_tools import ActionDecision

        action = {"id": "job/tool/20", "tool": "read_papers", "arguments": {"ids": ["P1"]}, "reason": "Read the source"}
        data = {"evidence_gap": "", "actions": [action], "ready": False}
        parsed = ActionDecision.model_validate(data)
        self.assertNotIn("id", parsed.actions[0].model_dump())
        self.assertEqual(parsed.actions[0].arguments, {"ids": ["P1"]})
        action["unexpected"] = True
        with self.assertRaises(ValidationError):
            ActionDecision.model_validate(data)

    async def test_planning_requests_use_the_endpoint_capability(self):
        from app.llm_client import LLMClient
        from app.research_tools import ActionDecision

        decision = {"evidence_gap": "", "actions": [], "ready": True}
        cases = (
            ("qwen", "https://dashscope.aliyuncs.com/compatible-mode/v1", True, False, "json_schema"),
            ("qwen", "https://maas.qianwenaiapi.com/compatible-mode/v1", True, False, "json_schema"),
            ("qwen", "https://cn-hongkong.dashscope.aliyuncs.com/compatible-mode/v1", True, False, "json_schema"),
            ("qwen", "https://ap-southeast-1.maas.qwencloudapi.com/compatible-mode/v1/", True, False, "json_schema"),
            ("qwen", "https://workspace.eu-central-1.maas.aliyuncs.com/compatible-mode/v1", True, False, "json_schema"),
            ("qwen", "https://maas.qianwenaiapi.com/apps/anthropic", True, True, "json_object"),
            ("qwen", "https://dashscope.aliyuncs.com/api/v1", True, False, "json_object"),
            ("qwen", "https://token-plan.maas.qwencloudapi.com/compatible-mode/v1", True, False, "json_object"),
            ("qwen", "https://token-plan.cn-beijing.maas.aliyuncs.com/compatible-mode/v1", True, False, "json_object"),
            ("qwen", "https://api.qwencloud.com/v1", True, False, "json_object"),
            ("qwen", "https://maas.qianwenaiapi.com.example.invalid/compatible-mode/v1", True, False, "json_object"),
            ("qwen", "https://gateway.example.invalid/v1", True, False, "json_object"),
            ("qwen", "https://gateway.example.invalid/v1", True, True, "json_schema"),
            ("openai", "https://api.openai.com/v1", True, False, "json_schema"),
            ("openai", "https://eu.api.openai.com/v1", True, False, "json_object"),
            ("openai", "https://api.openai.com/v1/responses", True, False, "json_object"),
            ("deepseek", "https://api.deepseek.com/v1", False, False, "json_object"),
            ("kimi", "https://api.moonshot.cn/v1", True, False, "json_schema"),
            ("kimi", "https://api.moonshot.ai/v1", True, False, "json_schema"),
            ("kimi", "https://api.moonshot.ai/anthropic", True, False, "json_object"),
        )
        for provider, endpoint, strict, override, expected in cases:
            with self.subTest(provider=provider, endpoint=endpoint, override=override):
                requests = []

                def reply(request):
                    requests.append(json.loads(request.content))
                    return httpx.Response(200, json={
                        "id": "test", "model": "test", "object": "chat.completion", "created": 0,
                        "choices": [{"index": 0, "finish_reason": "stop",
                                     "message": {"role": "assistant", "content": json.dumps(decision)}}],
                    })

                route = {"provider": provider, "base_url": endpoint, "api_key": "test-only", "api_model": "test"}
                entry = {"supports_json_schema": strict, "json_schema_on_custom_endpoint": override}
                sdk = AsyncOpenAI(api_key="test-only", base_url=endpoint,
                                  http_client=httpx.AsyncClient(transport=httpx.MockTransport(reply)))
                with (patch("app.llm_client.connection_for", return_value=route),
                      patch("app.llm_client.model_entry", return_value=entry),
                      patch("app.model_options.model_entry", return_value=entry),
                      patch("app.llm_client.AsyncOpenAI", return_value=sdk)):
                    client = LLMClient("test")
                    try:
                        self.assertEqual(await client.complete_json(
                            "system", "Plan the research", stage="agent_plan_1", response_model=ActionDecision,
                        ), decision)
                        self.assertEqual(client.calls[0].response_format_type, expected)
                    finally:
                        await client.close()
                sent = requests[0]["response_format"]
                self.assertEqual(sent["type"], expected)
                if expected == "json_schema":
                    self.assertTrue(sent["json_schema"]["strict"])
                    schema = sent["json_schema"]["schema"]
                    variants = schema["properties"]["actions"]["items"]["anyOf"]
                    self.assertTrue(all(v["properties"]["arguments"]["additionalProperties"] is False for v in variants))
                    if provider == "openai":
                        self.assertTrue(all(set(v["required"]) == set(v["properties"]) for v in variants))
                        self.assertTrue(all(set(v["properties"]["arguments"]["required"])
                                            == set(v["properties"]["arguments"]["properties"]) for v in variants))

    def test_openai_catalog_enables_schema_for_verified_models(self):
        from app.model_options import chat_schema_profile

        catalog_file = Path(__file__).resolve().parents[1] / "model_catalog.json"
        models = {model["id"]: model for model in json.loads(catalog_file.read_text(encoding="utf-8-sig"))["models"]}
        connection = {"provider": "openai", "base_url": "https://api.openai.com/v1"}
        for model in ("gpt-5.6-sol", "gpt-5.6-terra", "gpt-5.6-luna", "gpt-6-sol", "gpt-6-astra",
                      "gpt-6-luna", "gpt-6.1-sol", "gpt-6.1-terra", "gpt-6.2-sol"):
            with self.subTest(model=model):
                self.assertEqual(chat_schema_profile(models[model], connection), "openai")

    async def test_autonomous_closed_schemas_are_sent_and_validate_single_object_wrappers(self):
        from app.autonomous import Proposal, ResearchSpecification, RevisedProposal, ReviewDecision

        specification = {
            "gap": "A measurable gap", "question": "Does the change help?", "hypothesis": "The change helps",
            "mechanism": "A plausible mechanism", "methodology": "A matched control test",
            "baselines": ["control"], "metrics": ["retention"], "limitations": ["Small dataset"], "evidence_ids": ["P1"],
        }
        draft = {"proposal": "This proposal compares outcomes with a matched control group."}
        bad_specification = {**specification, "evidence_ids": "P1"}
        review = {"high_impact_defects": ["The timing contrast needs randomization."], "revision_needed": True}
        verified = {"high_impact_defects": [], "unresolved_requirements": []}
        cases = (
            ("agent_specification", ResearchSpecification, [specification], True, None),
            ("agent_specification", ResearchSpecification, [bad_specification], True, "response_schema_mismatch"),
            ("agent_specification", ResearchSpecification, [specification, specification], True, "expected_top_level_json_object"),
            ("agent_proposal", Proposal, draft, True, None),
            ("agent_revision", RevisedProposal, {**draft, "specification": specification}, True, None),
            ("agent_specification", ResearchSpecification, [specification], False, None),
            ("agent_review", ReviewDecision, [review], True, None),
            ("agent_review", ReviewDecision, [review, review], True, "expected_top_level_json_object"),
            ("agent_revision_check", ReviewDecision, verified, True, None),
            ("agent_revision_check", ReviewDecision, {"high_impact_defects": "invalid"}, True, "response_schema_mismatch"),
        )
        for stage, model, payload, strict_capable, expected_error in cases:
            with self.subTest(stage=stage, payload=payload, strict_capable=strict_capable):
                requests = []

                def provider(request):
                    requests.append(json.loads(request.content))
                    return httpx.Response(200, json={
                        "id": "test", "model": "qwen4-max", "object": "chat.completion", "created": 0,
                        "choices": [{"index": 0, "finish_reason": "stop",
                                     "message": {"role": "assistant", "content": json.dumps(payload)}}],
                        "usage": {"prompt_tokens": 20, "completion_tokens": 10, "total_tokens": 30},
                    })

                def sdk(**kwargs):
                    return AsyncOpenAI(**kwargs, http_client=httpx.AsyncClient(transport=httpx.MockTransport(provider)))

                route = {"provider": "qwen", "base_url": "https://maas.qianwenaiapi.com/compatible-mode/v1",
                         "api_key": "test-only", "api_model": "qwen4-max"}
                entry = {"supports_json_schema": strict_capable, "supports_json_mode": True}
                with (
                    patch("app.llm_client.connection_for", return_value=route),
                    patch("app.model_options.connection_for", return_value=route),
                    patch("app.llm_client.model_entry", return_value=entry),
                    patch("app.model_options.model_entry", return_value=entry),
                    patch("app.llm_client.AsyncOpenAI", side_effect=sdk),
                ):
                    async with model_session(model="qwen4-max") as (client, _):
                        if expected_error:
                            with self.assertRaisesRegex(JobAborted, "model_response_format_invalid"):
                                await client.complete_json("system", "A prompt without a schema example",
                                                           stage=stage, response_model=model)
                        else:
                            result = await client.complete_json("system", "A prompt without a schema example",
                                                                stage=stage, response_model=model)
                            self.assertEqual(result, payload[0] if isinstance(payload, list) else payload)
                        call = client.calls[0]
                        self.assertEqual(call.response_schema, strict_capable)
                        self.assertEqual(call.response_json_type, type(payload).__name__)
                        self.assertEqual(call.response_error, expected_error)
                        if expected_error == "response_schema_mismatch":
                            field = "evidence_ids" if stage == "agent_specification" else "high_impact_defects"
                            self.assertEqual(call.response_validation_issues, [f"{field}: list_type"])
                        self.assertEqual(call.response_normalization,
                                         "unwrapped_single_stage_object" if isinstance(payload, list) and not expected_error else None)

                self.assertEqual(len(requests), 1)
                expected_format = {"type": "json_object"}
                if strict_capable:
                    expected_format = {"type": "json_schema", "json_schema": {
                        "name": "stage_output", "strict": True, "schema": model.model_json_schema(),
                    }}
                self.assertEqual(requests[0]["response_format"], expected_format)

    async def test_gateway_schema_rejection_allows_explicit_json_mode_fallback(self):
        from app.llm_client import LLMClient, ModelResponseFormatError
        from app.research_tools import ActionDecision

        formats = []
        decision = {"evidence_gap": "", "actions": [], "ready": True}

        def reply(request):
            formats.append(json.loads(request.content)["response_format"]["type"])
            if formats[-1] == "json_schema":
                return httpx.Response(400, json={"error": {
                    "message": "Unsupported response_format type json_schema", "code": "invalid_request",
                }})
            return httpx.Response(200, json={
                "id": "test", "model": "test", "object": "chat.completion", "created": 0,
                "choices": [{"index": 0, "finish_reason": "stop",
                             "message": {"role": "assistant", "content": json.dumps(decision)}}],
            })

        route = {"provider": "qwen", "base_url": "https://gateway.example.invalid/v1",
                 "api_key": "test-only", "api_model": "test"}
        entry = {"supports_json_schema": True, "json_schema_on_custom_endpoint": True}
        sdk = AsyncOpenAI(api_key="test-only", base_url=route["base_url"],
                          http_client=httpx.AsyncClient(transport=httpx.MockTransport(reply)))
        with (patch("app.llm_client.connection_for", return_value=route),
              patch("app.llm_client.model_entry", return_value=entry),
              patch("app.model_options.model_entry", return_value=entry),
              patch("app.llm_client.AsyncOpenAI", return_value=sdk)):
            client = LLMClient("test")
            try:
                with self.assertRaisesRegex(ModelResponseFormatError, "response_schema_rejected"):
                    await client.complete_json("system", "Plan", stage="agent_plan_1", response_model=ActionDecision)
                result = await client.complete_json("system", "Plan", stage="agent_plan_1",
                                                    response_model=ActionDecision, force_json_mode=True)
            finally:
                await client.close()
        self.assertEqual(result, decision)
        self.assertEqual(formats, ["json_schema", "json_object"])
        self.assertEqual(client.calls[0].http_status, 400)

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
