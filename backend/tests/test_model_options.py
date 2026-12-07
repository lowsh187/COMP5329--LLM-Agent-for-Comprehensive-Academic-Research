import asyncio
import json
import os
import unittest
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import httpx
from openai import AsyncOpenAI

from app.llm_client import LLMClient
from app.model_options import public_options, resolve_options, settings
from app.models import BatchExperimentRequest, ResearchRequest
from app.query_translation import QueryTranslationError, english_query
from app.pipeline import run_research_pipeline


MODELS = '[{"id":"chat-a"},{"id":"chat-b","temperature_min":0,"temperature_max":1}]'


class ModelOptionsTest(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        env = patch.dict(os.environ, {
            "MODEL_CATALOG_FILE": "", "RESEARCH_DEFAULT_GENERATION_MODEL": "",
            "RESEARCH_DEFAULT_REVIEWER_MODEL": "", "RESEARCH_DEFAULT_EMBEDDING_MODEL": "",
        })
        env.start()
        self.addCleanup(env.stop)

    async def test_pipeline_keeps_the_topic_and_sends_english_to_retrieval(self):
        topic = "人工智能在原子物理中的应用"
        translated = "artificial intelligence in atomic physics"
        client = SimpleNamespace(
            model="stub", enabled=False, client=None, calls=[], close=AsyncMock(),
            prompt_tokens=0, completion_tokens=0, total_tokens=0,
            complete_json=AsyncMock(return_value={"query": translated}),
        )
        with (
            patch("app.pipeline.LLMClient", return_value=client),
            patch("app.pipeline.retrieve_for_run", new=AsyncMock(return_value=([], {}))) as retrieve,
            patch("app.pipeline.run_llm_stages", new=AsyncMock(side_effect=RuntimeError("stub workflow"))),
            patch("app.pipeline.save_retrieval_snapshot", return_value="snapshot"),
            patch("app.pipeline.save_run"),
        ):
            result = await run_research_pipeline(ResearchRequest(topic=topic))
        retrieve.assert_awaited_once_with(translated, 5, "initial_retrieval")
        self.assertEqual(result.topic, topic)
        self.assertEqual(result.retrieval_query, translated)
        self.assertEqual(result.execution_config["original_topic"], topic)
        self.assertEqual(result.execution_config["actual_output_language"], "zh")

    async def test_selected_models_and_temperature_are_isolated_per_client(self):
        requests = []

        def provider(request):
            body = json.loads(request.content)
            requests.append(body)
            if request.url.path.endswith("embeddings"):
                return httpx.Response(200, json={
                    "object": "list", "model": body["model"],
                    "data": [{"object": "embedding", "index": 0, "embedding": [1.0]}],
                    "usage": {"prompt_tokens": 1, "total_tokens": 1},
                })
            return httpx.Response(200, json={
                "id": "stub", "object": "chat.completion", "created": 0, "model": body["model"],
                "choices": [{"index": 0, "message": {"role": "assistant", "content": "{}"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
            })

        def sdk(**kwargs):
            transport = httpx.MockTransport(provider)
            return AsyncOpenAI(**kwargs, http_client=httpx.AsyncClient(transport=transport))

        route_settings = replace(settings, llm_api_key="test-only", llm_base_url="https://example.invalid/v1")
        with (
            patch.dict(os.environ, {"RESEARCH_CHAT_MODELS": MODELS}),
            patch("app.model_options.settings", route_settings),
            patch("app.llm_client.AsyncOpenAI", side_effect=sdk),
        ):
            a = LLMClient("chat-a", embedding_model="embed-a", reviewer_model="chat-b", temperature=0.7, output_language="Chinese")
            b = LLMClient("chat-b", temperature=0.1)
            self.addAsyncCleanup(a.close)
            self.addAsyncCleanup(b.close)
            await asyncio.gather(a.complete_json("system", "a"), b.complete_json("system", "b"))
            await a.complete_json("system", "review", reviewer=True)
            await a.embed_texts(["text"])
        self.assertCountEqual([(item["model"], item["temperature"]) for item in requests[:2]], [("chat-a", 0.7), ("chat-b", 0.1)])
        self.assertEqual((requests[2]["model"], requests[2]["temperature"]), ("chat-b", 0.3))
        self.assertEqual(requests[3]["model"], "embed-a")
        self.assertIn("Chinese", next(item for item in requests[:2] if item["model"] == "chat-a")["messages"][0]["content"])
        self.assertNotIn("Chinese", requests[2]["messages"][0]["content"])

    async def test_chinese_query_translates_but_original_input_remains(self):
        client = AsyncMock()
        client.model = "chat-a"
        client.complete_json.return_value = {"query": "machine learning in atomic physics"}
        topic = "人工智能在原子物理中的应用"
        self.assertEqual(await english_query(client, topic), "machine learning in atomic physics")
        client.complete_json.assert_awaited_once()
        self.assertEqual(client.complete_json.call_args.kwargs["temperature"], 0)
        client.complete_json.reset_mock()
        self.assertEqual(await english_query(client, "quantum physics"), "quantum physics")
        client.complete_json.assert_not_awaited()
        client.complete_json.return_value = {"query": "仍然是中文"}
        with self.assertRaises(QueryTranslationError):
            await english_query(client, topic)

    def test_model_allowlist_and_temperature_validation(self):
        with patch.dict("os.environ", {"RESEARCH_CHAT_MODELS": MODELS, "RESEARCH_EMBEDDING_MODELS": "embed-a,embed-b"}):
            request = ResearchRequest(
                topic="Test models", generation_model="chat-a", reviewer_model="chat-b",
                embedding_model="embed-b", temperature=0.4, output_language="zh",
            )
            self.assertEqual(resolve_options(request).embedding_model, "embed-b")
            with self.assertRaises(ValueError):
                resolve_options(request.model_copy(update={"generation_model": "not-allowed"}))
            with self.assertRaises(ValueError):
                resolve_options(request.model_copy(update={"generation_model": "chat-b", "temperature": 1.5}))
            self.assertNotIn("key", json.dumps(public_options()).lower())
            batch = BatchExperimentRequest(topics=["中文研究"], **request.model_dump(exclude={"topic", "max_papers", "condition"}))
            self.assertEqual(resolve_options(batch).reviewer_model, "chat-b")
