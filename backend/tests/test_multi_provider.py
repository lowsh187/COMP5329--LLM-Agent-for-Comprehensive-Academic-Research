import json
import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import httpx
from openai import AsyncOpenAI

from app.llm_client import LLMClient
from app.model_options import public_options, resolve_options
from app.models import ResearchRequest


class MultiProviderTest(unittest.IsolatedAsyncioTestCase):
    async def test_generation_reviewer_and_embedding_use_separate_credentials(self):
        requests = []
        definition = {
            "providers": {
                "generation": {"base_url_env": "TEST_GEN_URL", "api_key_env": "TEST_GEN_KEY"},
                "reviewer": {"base_url_env": "TEST_REV_URL", "api_key_env": "TEST_REV_KEY"},
                "embedding": {"base_url_env": "TEST_EMB_URL", "api_key_env": "TEST_EMB_KEY"},
            },
            "models": [
                {"id": "gen-alias", "api_model": "actual-gen", "provider": "generation", "kind": "chat",
                 "supports_temperature": False, "token_limit_parameter": "max_completion_tokens",
                 "request_options": {"reasoning_effort": "low"}},
                {"id": "review-alias", "api_model": "actual-review", "provider": "reviewer", "kind": "chat"},
                {"id": "embed-alias", "api_model": "actual-vector", "provider": "embedding", "kind": "embedding"},
                {"id": "pending", "api_model": "REPLACE_ME", "provider": "generation", "kind": "chat", "enabled": False},
            ],
        }
        def provider(request):
            body = json.loads(request.content)
            requests.append((request.url.host, request.headers["authorization"], body))
            if request.url.path.endswith("embeddings"):
                return httpx.Response(200, json={
                    "object": "list", "model": body["model"],
                    "data": [{"object": "embedding", "index": 0, "embedding": [1.0]}],
                    "usage": {"prompt_tokens": 1, "total_tokens": 1},
                })
            return httpx.Response(200, json={
                "id": "test", "model": body["model"], "object": "chat.completion", "created": 0,
                "choices": [{"index": 0, "message": {"role": "assistant", "content": "{}"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
            })
        def sdk(**kwargs):
            return AsyncOpenAI(**kwargs, http_client=httpx.AsyncClient(transport=httpx.MockTransport(provider)))

        with TemporaryDirectory() as temp:
            path = Path(temp) / "models.json"
            path.write_text(json.dumps(definition), encoding="utf-8")
            env = {
                "MODEL_CATALOG_FILE": str(path),
                "TEST_GEN_URL": "https://generation.invalid/v1", "TEST_GEN_KEY": "generation-secret",
                "TEST_REV_URL": "https://reviewer.invalid/v1", "TEST_REV_KEY": "reviewer-secret",
                "TEST_EMB_URL": "https://embedding.invalid/v1", "TEST_EMB_KEY": "embedding-secret",
            }
            with patch.dict(os.environ, env), patch("app.llm_client.AsyncOpenAI", side_effect=sdk):
                request = resolve_options(ResearchRequest(
                    topic="Example research", generation_model="gen-alias", reviewer_model="review-alias",
                    embedding_model="embed-alias", temperature=0.7,
                ))
                self.assertEqual(request.generation_model, "gen-alias")
                visible = json.dumps(public_options())
                self.assertNotIn("generation-secret", visible)
                self.assertNotIn("generation.invalid", visible)
                self.assertFalse(next(model for model in public_options()["chat_models"] if model["id"] == "pending")["configured"])
                with self.assertRaises(ValueError):
                    resolve_options(request.model_copy(update={"generation_model": "pending"}))
                client = LLMClient("gen-alias", reviewer_model="review-alias", embedding_model="embed-alias")
                try:
                    await client._complete_json("system", "prompt", "test", max_tokens=55)
                    await client.complete_json("system", "review", reviewer=True)
                    await client.embed_texts(["test"])
                    self.assertEqual([call.provider for call in client.calls], ["generation", "reviewer", "embedding"])
                    self.assertEqual([call.requested_model for call in client.calls], ["gen-alias", "review-alias", "embed-alias"])
                finally:
                    await client.close()
        self.assertEqual([(host, auth) for host, auth, _ in requests], [
            ("generation.invalid", "Bearer generation-secret"),
            ("reviewer.invalid", "Bearer reviewer-secret"),
            ("embedding.invalid", "Bearer embedding-secret"),
        ])
        self.assertNotIn("temperature", requests[0][2])
        self.assertEqual(requests[0][2]["max_completion_tokens"], 55)
        self.assertNotIn("max_tokens", requests[0][2])
        self.assertEqual(requests[2][2]["model"], "actual-vector")
