import asyncio
import hashlib
from collections.abc import Awaitable, Callable
from contextvars import ContextVar
from functools import lru_cache
from pathlib import Path
from typing import Any
from uuid import UUID

from app.config import settings
from app.models import LLMCallMetrics
from app.research_store import content_hash


class JobAborted(asyncio.CancelledError):
    pass


current_execution: ContextVar["JobExecution | None"] = ContextVar("current_execution", default=None)


@lru_cache
def config_version() -> str:
    digest = hashlib.sha256()
    root = Path(__file__).resolve().parent.parent
    for pattern in ("app/*.py", "prompts/*.txt", "rubrics/*.csv", "requirements.txt"):
        for path in sorted(root.glob(pattern)):
            digest.update(path.relative_to(root).as_posix().encode())
            digest.update(path.read_bytes().replace(b"\r\n", b"\n"))
    digest.update(content_hash([
        settings.llm_base_url, settings.llm_model, settings.llm_temperature, settings.embedding_model,
        settings.job_token_budget, settings.job_call_budget, settings.job_output_tokens,
        settings.job_timeout_seconds, settings.llm_timeout_seconds,
    ]).encode())
    return digest.hexdigest()


class JobExecution:
    def __init__(
        self, job_id: UUID, progress: list[dict], save: Callable[[list[dict]], Awaitable[None]],
    ) -> None:
        self.job_id = job_id
        self.progress = progress
        self.save = save
        self.position = 0
        self.used_tokens = 0
        self.calls = 0

    async def _save(self) -> None:
        try:
            await self.save(self.progress)
        except Exception as exc:
            raise JobAborted("checkpoint_unavailable") from exc

    async def step(
        self, name: str, inputs: Any, operation: Callable[[], Awaitable[Any]], *, paid: bool = False,
    ) -> Any:
        signature = content_hash([name, inputs])
        position = self.position
        self.position += 1
        if position < len(self.progress):
            record = self.progress[position]
            if record["signature"] != signature:
                raise JobAborted("checkpoint_mismatch")
            if "output" not in record:
                raise JobAborted("provider_outcome_unknown")
            return record["output"]

        if paid:
            self.progress.append({"name": name, "signature": signature})
            await self._save()
        output = await operation()
        record = {"name": name, "signature": signature, "output": output}
        if paid:
            self.progress[position] = record
        else:
            self.progress.append(record)
        await self._save()
        return output

    async def model_call(
        self, stage: str, model: str, inputs: list[str],
        operation: Callable[[int], Awaitable[Any]], trace: list[LLMCallMetrics], *, completion: bool,
    ) -> Any:
        estimated_input = 128 + sum(len(value.encode("utf-8")) for value in inputs)
        remaining = settings.job_token_budget - self.used_tokens - estimated_input
        if self.calls >= settings.job_call_budget or remaining <= 0:
            raise JobAborted("model_budget_exhausted")
        output_limit = min(remaining, settings.job_output_tokens) if completion else 0
        trace_length = len(trace)

        async def execute() -> dict:
            try:
                output = await operation(output_limit)
            except Exception as exc:
                if len(trace) == trace_length:
                    raise JobAborted("model_unavailable") from exc
                call = trace[-1]
                if call.error_type in {"APITimeoutError", "APIConnectionError", "InternalServerError"}:
                    raise JobAborted("provider_outcome_unknown") from exc
                return {"error": call.error_type, "trace": call.model_dump(mode="json")}
            return {"output": output, "trace": trace[-1].model_dump(mode="json")}

        record = await self.step(stage, [model, inputs, completion], execute, paid=True)
        if len(trace) == trace_length:
            trace.append(LLMCallMetrics.model_validate(record["trace"]))
        usage = record["trace"]["total_tokens"]
        self.used_tokens += usage if usage is not None else estimated_input + output_limit
        self.calls += 1
        if self.used_tokens > settings.job_token_budget:
            raise JobAborted("model_budget_exhausted")
        if record.get("error") == "RateLimitError":
            raise JobAborted("provider_rate_limited")
        if record.get("error"):
            raise RuntimeError(f"Provider call failed: {record['error']}")
        return record["output"]
