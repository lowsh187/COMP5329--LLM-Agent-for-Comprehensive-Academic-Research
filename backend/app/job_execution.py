import asyncio
import hashlib
import os
from collections.abc import Awaitable, Callable
from contextvars import ContextVar
from functools import lru_cache
from pathlib import Path
from typing import Any
from uuid import UUID

from app.config import settings
from app.models import LLMCallMetrics
from app.research_store import content_hash
from app.model_options import catalog_fingerprint


class JobAborted(asyncio.CancelledError):
    pass


class EmbeddingBudgetExhausted(JobAborted):
    def __init__(self) -> None:
        super().__init__("model_budget_exhausted")


class RecordedModelResponseError(RuntimeError):
    """A confirmed provider response failed format validation."""

    def __init__(self, code: str | None, validation_issues: list[str] | None = None) -> None:
        self.code = code or "model_response_format_invalid"
        self.validation_issues = validation_issues or []
        super().__init__(self.code)


class RecordedProviderError(RuntimeError):
    def __init__(self, code: str) -> None:
        self.code = code
        super().__init__(f"Provider call failed: {code}")


current_execution: ContextVar["JobExecution | None"] = ContextVar("current_execution", default=None)


@lru_cache
def config_version() -> str:
    digest = hashlib.sha256()
    root = Path(__file__).resolve().parent.parent
    for pattern in ("app/*.py", "prompts/*.txt", "skills/*/SKILL.md", "rubrics/*.csv", "requirements.txt"):
        for path in sorted(root.glob(pattern)):
            digest.update(path.relative_to(root).as_posix().encode())
            digest.update(path.read_bytes().replace(b"\r\n", b"\n"))
    digest.update(content_hash([
        settings.llm_base_url, settings.llm_model, settings.llm_temperature, settings.embedding_model,
        settings.job_token_budget, settings.job_call_budget, settings.job_output_tokens, settings.token_limits_enabled,
        settings.job_timeout_seconds, settings.llm_timeout_seconds, settings.agent_embedding_call_budget,
        settings.rag_enabled, settings.rag_candidates, settings.rag_per_source, settings.rag_revision,
        settings.fulltext_enabled, settings.delivery_quality_v4,
        settings.fulltext_ocr,settings.fulltext_context_chars,settings.fulltext_reranker_path,
        settings.fulltext_reranker_revision,
        os.getenv("RESEARCH_CHAT_MODELS"), os.getenv("RESEARCH_EMBEDDING_MODELS"),
        catalog_fingerprint(),
    ]).encode())
    return digest.hexdigest()


class JobExecution:
    def __init__(
        self, job_id: UUID, progress: list[dict], save: Callable[[list[dict]], Awaitable[None]],
        *, token_budget: int | None = None, call_budget: int | None = None,
        strict_model_responses: bool = False,
        compact_outputs: bool = False,
        enforce_token_limits: bool | None = None,
    ) -> None:
        self.job_id = job_id
        self.progress = progress
        self.save = save
        self.position = 0
        self.used_tokens = 0
        self.calls = 0
        self.strict_model_responses = strict_model_responses
        self.compact_outputs = compact_outputs
        self.agent_budget = False
        self.delivery_fallback_enabled = False
        self.agent_embedding_call_budget = settings.agent_embedding_call_budget
        self.delivery_quality_v4 = settings.delivery_quality_v4
        self.budget_root = self
        # Explicit experiment/probe budgets remain authoritative; queued research follows the runtime switch.
        self.enforce_token_limits = (settings.token_limits_enabled if token_budget is None else True) if enforce_token_limits is None else enforce_token_limits
        self.token_budget = settings.job_token_budget if token_budget is None else token_budget
        self.call_budget = settings.job_call_budget if call_budget is None else call_budget

    async def _save(self) -> None:
        try:
            await self.save(self.progress)
        except Exception as exc:
            raise JobAborted("checkpoint_unavailable") from exc

    async def step(
        self, name: str, inputs: Any, operation: Callable[[], Awaitable[Any]], *, paid: bool = False,
        reservation: dict | None = None,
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
            self.progress.append({"name": name, "signature": signature, "reservation": reservation})
            await self._save()
        output = await operation()
        record = {"name": name, "signature": signature, "output": output}
        if reservation:
            record["reservation"] = reservation
        if paid:
            self.progress[position] = record
        else:
            self.progress.append(record)
        await self._save()
        return output

    def provider_usage(self) -> dict:
        from app.partial_results import checkpoint_records

        usage = {"text_tokens": 0, "embedding_tokens": 0, "text_calls": 0, "embedding_calls": 0}
        for record in checkpoint_records(self.budget_root.progress):
            trace = record.get("output", {}).get("trace", {}) if isinstance(record.get("output"), dict) else {}
            if not trace:
                continue
            kind = "text" if trace["operation"] == "completion" else "embedding"
            reserved = record.get("reservation") or {}
            tokens = trace.get("total_tokens")
            usage[f"{kind}_tokens"] += tokens if tokens is not None else reserved.get("input", 170000) + (reserved.get("output") or 0)
            usage[f"{kind}_calls"] += 1
        return usage

    async def model_call(
        self, stage: str, model: str, inputs: list[str],
        operation: Callable[[int | None], Awaitable[Any]], trace: list[LLMCallMetrics], *, completion: bool,
    ) -> Any:
        estimated_input = 128 + sum(len(value.encode("utf-8")) for value in inputs)
        token_limits = self.enforce_token_limits and self.budget_root.enforce_token_limits
        remaining = self.token_budget - self.used_tokens - estimated_input if token_limits else None
        if self.calls >= self.call_budget or (token_limits and remaining <= 0):
            raise JobAborted("model_budget_exhausted")
        output_limit = (min(remaining, settings.job_output_tokens) if token_limits else None) if completion else 0
        stage_limits = {
            "evaluation": 2048, "target_revision_diagnosis": 2048,
            "proposal_critique": 3072, "proposal_logic_graph": 2048,
            "query_translation": 512, "targeted_retrieval_query": 512,
            "agent_specification": 3072, "agent_review": 2048,
            "agent_revision_check": 1024,
            "agent_proposal": 6144, "agent_revision": 6144,
        }
        if token_limits and self.compact_outputs:
            output_limit = min(output_limit, stage_limits.get(stage, output_limit))
            if stage.startswith("agent_plan_"):
                output_limit = min(output_limit, 1024)
        root = self.budget_root
        replay = self.position < len(self.progress)
        if root.agent_budget and not replay:
            usage = self.provider_usage()
            kind = "text" if completion else "embedding"
            token_cap = 150000 if completion else 20000
            if not completion and usage["embedding_calls"] >= root.agent_embedding_call_budget:
                raise EmbeddingBudgetExhausted()
            if token_limits:
                available = min(token_cap - usage[f"{kind}_tokens"],
                                170000 - usage["text_tokens"] - usage["embedding_tokens"]) - estimated_input
                if stage.startswith("agent_plan_"):
                    available -= 50000
                if available <= 0:
                    raise JobAborted("model_budget_exhausted")
                output_limit = min(output_limit, available) if completion else 0
        trace_length = len(trace)

        async def execute() -> dict:
            try:
                output = await operation(output_limit)
            except Exception as exc:
                if len(trace) == trace_length:
                    raise JobAborted("model_unavailable") from exc
                call = trace[-1]
                if (call.error_type in {"APITimeoutError", "APIConnectionError", "InternalServerError"}
                    and not (completion and self.delivery_fallback_enabled)):
                    raise JobAborted("provider_outcome_unknown") from exc
                record = {"error": call.error_type, "trace": call.model_dump(mode="json")}
                if getattr(exc, "raw_response", None):
                    # Retain for owner-scoped diagnosis, separate from public metrics and logs.
                    record["raw_response"] = exc.raw_response
                return record
            return {"output": output, "trace": trace[-1].model_dump(mode="json")}

        record = await self.step(stage, [model, inputs, completion], execute, paid=True,
                                 reservation={"input": estimated_input, "output": output_limit})
        if len(trace) == trace_length:
            trace.append(LLMCallMetrics.model_validate(record["trace"]))
        usage = record["trace"]["total_tokens"]
        self.used_tokens += usage if usage is not None else estimated_input + (output_limit or 0)
        self.calls += 1
        if token_limits and self.used_tokens > self.token_budget:
            raise JobAborted("model_budget_exhausted")
        if token_limits and root.agent_budget:
            usage = self.provider_usage()
            if (usage["text_tokens"] > 150000 or usage["embedding_tokens"] > 20000
                    or usage["text_tokens"] + usage["embedding_tokens"] > 170000):
                raise JobAborted("model_budget_exhausted")
        if record.get("error") == "RateLimitError":
            raise JobAborted("provider_rate_limited")
        if record.get("error") == "ModelResponseFormatError":
            if self.strict_model_responses:
                raise JobAborted("model_response_format_invalid")
            raise RecordedModelResponseError(record["trace"].get("response_error"),
                                             record["trace"].get("response_validation_issues"))
        if record.get("error"):
            raise RecordedProviderError(record["error"])
        return record["output"]
