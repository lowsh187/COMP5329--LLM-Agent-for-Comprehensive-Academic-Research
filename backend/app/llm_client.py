import json
from collections.abc import Iterator
from contextlib import contextmanager
from time import perf_counter
from typing import Any, Literal

from httpx import Headers
from openai import APIError, APITimeoutError, AsyncOpenAI

from app.config import settings
from app.job_execution import current_execution
from app.models import LLMCallMetrics


class LLMClient:
    def __init__(self, model: str | None = None) -> None:
        self.enabled = bool(settings.llm_api_key)
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.total_tokens = 0
        self.calls: list[LLMCallMetrics] = []
        self.model = model or settings.llm_model
        self.execution = current_execution.get()
        options = {"max_retries": 0} if self.execution else {}
        self.client = (
            AsyncOpenAI(
                api_key=settings.llm_api_key, base_url=settings.llm_base_url,
                timeout=settings.llm_timeout_seconds, **options,
            )
            if self.enabled
            else None
        )

    async def complete_json(
        self, system_prompt: str, user_prompt: str, *, stage: str = "completion"
    ) -> dict[str, Any]:
        previous = len(self.calls)
        try:
            if self.execution:
                return await self.execution.model_call(
                    stage, self.model, [system_prompt, user_prompt],
                    lambda limit: self._complete_json(system_prompt, user_prompt, stage, limit),
                    self.calls, completion=True,
                )
            return await self._complete_json(system_prompt, user_prompt, stage)
        finally:
            if len(self.calls) > previous:
                call = self.calls[previous]
                self.prompt_tokens += call.prompt_tokens or 0
                self.completion_tokens += call.completion_tokens or 0
                self.total_tokens += call.total_tokens or 0

    async def _complete_json(
        self, system_prompt: str, user_prompt: str, stage: str, max_tokens: int | None = None,
    ) -> dict[str, Any]:
        if not self.client:
            raise RuntimeError("LLM_API_KEY is not configured")

        with self._record_call(stage, "completion", self.model) as call:
            raw = await self.client.chat.completions.with_raw_response.create(
                model=self.model,
                temperature=settings.llm_temperature,
                response_format={"type": "json_object"},
                **({"max_tokens": max_tokens} if max_tokens is not None else {}),
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
            )
            call.retry_count = _retry_count(raw.http_response.request.headers)
            response = raw.parse()
            call.model = response.model or call.model
            if response.usage:
                call.prompt_tokens = response.usage.prompt_tokens
                call.completion_tokens = response.usage.completion_tokens
                call.total_tokens = response.usage.total_tokens
            choice = response.choices[0]
            call.finish_reason = choice.finish_reason
            payload = json.loads(choice.message.content or "{}")
            if not isinstance(payload, dict):
                raise ValueError("Expected a JSON object from the model")
            return payload

    async def embed_texts(self, texts: list[str], *, stage: str = "embedding") -> list[list[float]]:
        if self.execution:
            return await self.execution.model_call(
                stage, settings.embedding_model, texts, lambda _: self._embed_texts(texts, stage),
                self.calls, completion=False,
            )
        return await self._embed_texts(texts, stage)

    async def _embed_texts(self, texts: list[str], stage: str) -> list[list[float]]:
        if not self.client:
            raise RuntimeError("LLM_API_KEY is not configured")
        with self._record_call(stage, "embedding", settings.embedding_model) as call:
            raw = await self.client.embeddings.with_raw_response.create(
                model=settings.embedding_model,
                input=texts,
            )
            call.retry_count = _retry_count(raw.http_response.request.headers)
            response = raw.parse()
            call.model = response.model or call.model
            if response.usage:
                call.prompt_tokens = response.usage.prompt_tokens
                call.total_tokens = response.usage.total_tokens
            vectors = [item.embedding for item in response.data]
            call.finish_reason = "completed"
            return vectors

    @contextmanager
    def _record_call(
        self, stage: str, operation: Literal["completion", "embedding"], model: str
    ) -> Iterator[LLMCallMetrics]:
        call = LLMCallMetrics(stage=stage, operation=operation, model=model)
        self.calls.append(call)
        started_at = perf_counter()
        try:
            yield call
        except BaseException as exc:
            call.error_type = type(exc).__name__
            if isinstance(exc, APIError):
                call.retry_count = _retry_count(exc.request.headers)
            if operation == "completion" and isinstance(exc, APITimeoutError):
                raise TimeoutError(f"LLM request timed out after {settings.llm_timeout_seconds:g} seconds") from exc
            raise
        finally:
            call.latency_ms = round((perf_counter() - started_at) * 1000)


def _retry_count(headers: Headers) -> int | None:
    count = headers.get("x-stainless-retry-count")
    return int(count) if count and count.isdecimal() else None
