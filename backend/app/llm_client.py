import json
import re
from collections.abc import Iterator
from contextlib import contextmanager
from time import perf_counter
from typing import Any, Literal

from httpx import Headers
from openai import APIError, APITimeoutError, AsyncOpenAI, BadRequestError
from pydantic import BaseModel, ValidationError

from app.config import settings
from app.job_execution import current_execution
from app.models import LLMCallMetrics
from app.model_options import chat_schema_profile, connection_for, model_entry, request_parameters, temperature_parameter
from app.response_schema import matches_schema, openai_strict_schema, stage_schema


class ModelResponseFormatError(ValueError):
    """Only fixed diagnostic codes; never include provider content or credentials."""

    def __init__(self, code: str, raw_response: str | None = None):
        super().__init__(code)
        self.raw_response = raw_response


JSON_OBJECT_INSTRUCTION = (
    "\nYour entire response must be exactly one JSON OBJECT at the top level. "
    "Use the exact object keys and field types requested in the user prompt. "
    "Never return a bare array, string, number, null, Markdown fences or commentary. "
    "If a result contains a list, place that list inside its named object field."
)


def normalize_stage_object(payload: Any, stage: str) -> tuple[Any, str | None]:
    """Repair only an unambiguous outer wrapper; leave all content and validation intact."""
    if not isinstance(payload, list):
        return payload, None
    if stage.startswith("agent_plan_"):
        if len(payload) == 1 and isinstance(payload[0], dict) and {"evidence_gap", "actions", "ready"} <= payload[0].keys():
            return payload[0], "unwrapped_single_stage_object"
        if 1 <= len(payload) <= 4 and all(
            isinstance(action, dict) and {"tool", "arguments", "reason"} <= action.keys() for action in payload
        ):
            return {"evidence_gap": "", "actions": payload, "ready": False}, "wrapped_agent_action_array"
        return payload, None
    expected = {
        "evidence_notes": {"evidence_notes"},
        "literature_cluster_summary": {"theme", "summary", "limitations", "gap_relevance"},
        "proposal_revision": {"revised_proposal"},
        "proposal_revision_verification": {"required_content_preserved", "changed_claims_supported"},
        "independent_final_review": {"criterion_scores"},
        "experiment_design_review": {"edits"},
        "evidence_and_contribution_review": {"edits"},
    }.get(stage, {stage})
    if len(payload) == 1 and isinstance(payload[0], dict) and expected <= payload[0].keys():
        return payload[0], "unwrapped_single_stage_object"
    if stage == "evidence_notes" and all(
        isinstance(item, dict) and isinstance(item.get("paper_id"), str)
        and isinstance(item.get("source_excerpt"), str) for item in payload
    ):
        return {"evidence_notes": payload}, "wrapped_evidence_note_array"
    if stage in {"experiment_design_review", "evidence_and_contribution_review"} and len(payload) <= 2 and all(
        isinstance(item, dict) and all(isinstance(item.get(key), str) for key in ("location", "basis", "change"))
        for item in payload
    ):
        return {"edits": payload}, "wrapped_specialty_edit_array"
    if stage == "independent_final_review" and len(payload) == 7 and all(
        isinstance(item, dict) and isinstance(item.get("criterion"), str)
        and type(item.get("score")) in (int, float) for item in payload
    ):
        return {"criterion_scores": payload}, "wrapped_criterion_score_array"
    return payload, None


class LLMClient:
    def __init__(
        self, model: str | None = None, *, embedding_model: str | None = None,
        reviewer_model: str | None = None, temperature: float | None = None, output_language: str | None = None,
    ) -> None:
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.total_tokens = 0
        self.calls: list[LLMCallMetrics] = []
        self.model = model or settings.llm_model
        self.embedding_model = embedding_model or settings.embedding_model
        self.reviewer_model = reviewer_model or self.model
        self.temperature = settings.llm_temperature if temperature is None else temperature
        self.output_language = output_language
        self.execution = current_execution.get()
        self.client_options = {"max_retries": 0} if self.execution else {}
        self.primary_connection = connection_for(self.model, "chat")
        self.enabled = bool(self.primary_connection["api_key"] and self.primary_connection["base_url"])
        self.provider_clients: dict[tuple, AsyncOpenAI] = {}
        self.cache_embeddings = False
        self.client = (
            AsyncOpenAI(
                api_key=self.primary_connection["api_key"], base_url=self.primary_connection["base_url"],
                timeout=settings.llm_timeout_seconds, **self.client_options,
            )
            if self.enabled
            else None
        )

    def _get_client(self, connection: dict) -> AsyncOpenAI:
        if not connection["api_key"] or not connection["base_url"]:
            raise RuntimeError("Model provider is not configured")
        key = (connection["provider"], connection["base_url"], connection["api_key"])
        primary = self.primary_connection
        if key == (primary["provider"], primary["base_url"], primary["api_key"]):
            if self.client is None:
                raise RuntimeError("Model provider is not configured")
            return self.client
        if key not in self.provider_clients:
            self.provider_clients[key] = AsyncOpenAI(
                api_key=connection["api_key"], base_url=connection["base_url"],
                timeout=settings.llm_timeout_seconds, **self.client_options,
            )
        return self.provider_clients[key]

    async def close(self) -> None:
        clients = list(self.provider_clients.values())
        if self.client:
            clients.append(self.client)
        for client in clients:
            await client.close()

    async def complete_json(
        self, system_prompt: str, user_prompt: str, *, stage: str = "completion", reviewer: bool = False,
        temperature: float | None = None, response_model: type[BaseModel] | None = None,
        force_json_mode: bool = False,
    ) -> dict[str, Any]:
        model = self.reviewer_model if reviewer else self.model
        chosen_temperature = (0.3 if reviewer else self.temperature) if temperature is None else temperature
        if self.output_language and not reviewer and stage not in {"query_translation", "targeted_retrieval_query"}:
            system_prompt += (
                f" Write generated prose in {self.output_language}. Keep JSON keys, paper IDs, "
                "verbatim source excerpts, URLs and quoted locations unchanged."
            )
        previous = len(self.calls)
        if self.execution and self.execution.compact_outputs and stage in {"proposal_critique", "proposal_logic_graph"}:
            system_prompt += (
                " Keep every diagnostic string below 200 characters and each diagnostic list to at most "
                "three high-impact items. Preserve the required JSON keys. Avoid restating the proposal."
            )
        try:
            if self.execution:
                inputs = [system_prompt, user_prompt, str(chosen_temperature)]
                if response_model is not None:
                    inputs.append(json.dumps(response_model.model_json_schema(), sort_keys=True))
                if force_json_mode:
                    inputs.append("force_json_mode")
                return await self.execution.model_call(
                    stage, model, inputs,
                    lambda limit: self._complete_json(
                        system_prompt, user_prompt, stage, limit, model, chosen_temperature,
                        response_model=response_model, force_json_mode=force_json_mode,
                    ),
                    self.calls, completion=True,
                )
            return await self._complete_json(
                system_prompt, user_prompt, stage, model=model, temperature=chosen_temperature,
                response_model=response_model, force_json_mode=force_json_mode,
            )
        finally:
            if len(self.calls) > previous:
                call = self.calls[previous]
                self.prompt_tokens += call.prompt_tokens or 0
                self.completion_tokens += call.completion_tokens or 0
                self.total_tokens += call.total_tokens or 0

    async def _complete_json(
        self, system_prompt: str, user_prompt: str, stage: str, max_tokens: int | None = None,
        model: str | None = None, temperature: float | None = None,
        *, response_model: type[BaseModel] | None = None, force_json_mode: bool = False,
    ) -> dict[str, Any]:
        alias = model or self.model
        connection = connection_for(alias, "chat")
        client = self._get_client(connection)
        with self._record_call(stage, "completion", connection["api_model"]) as call:
            call.provider = connection["provider"]
            call.requested_model = alias
            parameters = request_parameters(alias, max_tokens)
            schema = None
            profile = None if force_json_mode else chat_schema_profile(model_entry(alias, "chat"), connection)
            if profile:
                if response_model is not None:
                    schema_builder = getattr(response_model, "wire_json_schema", response_model.model_json_schema)
                    schema = schema_builder()
                else:
                    schema = stage_schema(user_prompt, stage)
                if profile == "openai" and schema:
                    schema = openai_strict_schema(schema)
            if schema:
                parameters["response_format"] = {
                    "type": "json_schema", "json_schema": {"name": "stage_output", "strict": True, "schema": schema},
                }
                call.response_schema = True
            call.response_format_type = parameters.get("response_format", {}).get("type", "text")
            try:
                raw = await client.chat.completions.with_raw_response.create(
                    model=connection["api_model"],
                    **temperature_parameter(alias, self.temperature if temperature is None else temperature),
                    **parameters,
                    messages=[
                        {"role": "system", "content": system_prompt + JSON_OBJECT_INSTRUCTION},
                        {"role": "user", "content": user_prompt},
                    ],
                )
            except BadRequestError as exc:
                message = str(getattr(exc, "message", "")).casefold()
                rejected_format = ("response_format" in message and "json_schema" in message and
                                   any(term in message for term in ("unsupported", "not supported", "invalid")))
                if schema and (exc.code in {"invalid_json_schema", "unsupported_response_format"}
                               or str(exc.param or "").startswith("response_format") or rejected_format):
                    call.http_status = exc.status_code
                    call.retry_count = _retry_count(exc.request.headers)
                    call.response_error = "response_schema_rejected"
                    raise ModelResponseFormatError(call.response_error) from None
                raise
            call.retry_count = _retry_count(raw.http_response.request.headers)
            call.http_status = raw.http_response.status_code
            response = raw.parse()
            call.model = response.model or call.model
            if response.usage:
                call.prompt_tokens = response.usage.prompt_tokens
                call.completion_tokens = response.usage.completion_tokens
                call.total_tokens = response.usage.total_tokens
            choice = response.choices[0]
            call.finish_reason = choice.finish_reason
            if choice.finish_reason == "length":
                call.response_error = "output_token_limit_reached"
                raise ModelResponseFormatError(call.response_error, choice.message.content)
            if getattr(choice.message, "refusal", None) or choice.finish_reason == "content_filter":
                call.response_error = "model_refusal"
                raise ModelResponseFormatError(call.response_error)
            if not (choice.message.content or "").strip():
                call.response_error = "empty_response_content"
                raise ModelResponseFormatError(call.response_error)
            try:
                payload = json.loads(choice.message.content)
            except json.JSONDecodeError as exc:
                call.response_error = "invalid_json_syntax"
                raise ModelResponseFormatError(call.response_error, choice.message.content) from exc
            call.response_json_type = type(payload).__name__
            if connection["provider"] == "qwen" or stage.startswith("agent_plan_"):
                payload, call.response_normalization = normalize_stage_object(payload, stage)
            wrapped = (response_model is not None and isinstance(payload, list) and len(payload) == 1
                       and isinstance(payload[0], dict))
            candidate = payload[0] if wrapped else payload
            if not isinstance(candidate, dict):
                call.response_error = "expected_top_level_json_object"
                raise ModelResponseFormatError(call.response_error)
            if response_model is not None:
                try:
                    response_model.model_validate(candidate)
                except ValidationError as exc:
                    call.response_error = "response_schema_mismatch"
                    issues = exc.errors(include_input=False, include_context=False, include_url=False)
                    call.response_validation_issues = [
                        f"{'.'.join(re.sub(r'[^a-zA-Z0-9_]', '_', str(part))[:48] for part in issue['loc']) or '<root>'}: {issue['type']}"
                        for issue in issues[:12]
                    ]
                    raise ModelResponseFormatError(call.response_error) from None
                if wrapped:
                    call.response_normalization = "unwrapped_single_stage_object"
            elif schema and not matches_schema(candidate, schema):
                call.response_error = "response_schema_mismatch"
                raise ModelResponseFormatError(call.response_error)
            return candidate

    async def embed_texts(self, texts: list[str], *, stage: str = "embedding") -> list[list[float]]:
        if self.cache_embeddings:
            from app.embedding_store import cached_vectors
            return await cached_vectors(self, texts, stage)
        return await self._uncached_embed_texts(texts, stage=stage)

    async def complete_tool_turn(self,messages,tools,*,stage,tool_choice='auto'):
        """Checkpoint the entire assistant tool message before dispatching any tool."""
        previous=len(self.calls)
        async def operation(limit):
            from app.native_tools import parse_message
            route=connection_for(self.model,'chat')
            with self._record_call(stage,'completion',route['api_model']) as call:
                call.provider=route['provider'];call.requested_model=self.model
                parameters=request_parameters(self.model,limit)
                if stage.startswith('tool_probe'):
                    parameters=request_parameters(self.model,min(limit or 256,256))
                parameters.pop('response_format',None)
                raw=await self._get_client(route).chat.completions.with_raw_response.create(
                    model=route['api_model'],messages=messages,tools=tools,tool_choice=tool_choice,
                    parallel_tool_calls=False,**temperature_parameter(self.model,self.temperature),**parameters)
                call.http_status=raw.http_response.status_code
                response=raw.parse();call.model=response.model or call.model
                if response.usage:
                    call.prompt_tokens=response.usage.prompt_tokens;call.completion_tokens=response.usage.completion_tokens
                    call.total_tokens=response.usage.total_tokens
                choice=response.choices[0];call.finish_reason=choice.finish_reason
                try:return parse_message(choice.message,choice.finish_reason,tools)
                except ValueError as exc:
                    call.response_error=str(exc)
                    raise ModelResponseFormatError(str(exc),choice.message.content) from exc
        try:
            if self.execution:
                return await self.execution.model_call(stage,self.model,
                    [json.dumps(messages,ensure_ascii=False),json.dumps(tools,ensure_ascii=False),tool_choice,str(self.temperature)],
                    operation,self.calls,completion=True)
            return await operation(1024 if settings.token_limits_enabled else None)
        finally:
            if len(self.calls)>previous:
                call=self.calls[previous]
                self.prompt_tokens+=call.prompt_tokens or 0;self.completion_tokens+=call.completion_tokens or 0
                self.total_tokens+=call.total_tokens or 0

    async def _uncached_embed_texts(self, texts: list[str], *, stage: str) -> list[list[float]]:
        if self.execution:
            return await self.execution.model_call(
                stage, self.embedding_model, texts, lambda _: self._embed_texts(texts, stage),
                self.calls, completion=False,
            )
        return await self._embed_texts(texts, stage)

    async def _embed_texts(self, texts: list[str], stage: str) -> list[list[float]]:
        connection = connection_for(self.embedding_model, "embedding")
        client = self._get_client(connection)
        with self._record_call(stage, "embedding", connection["api_model"]) as call:
            call.provider = connection["provider"]
            call.requested_model = self.embedding_model
            dimension = model_entry(self.embedding_model, "embedding").get("dimensions")
            raw = await client.embeddings.with_raw_response.create(
                model=connection["api_model"],
                input=texts,
                **({"dimensions": dimension} if dimension else {}),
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
            if isinstance(exc, ModelResponseFormatError):
                print(f"[llm] stage={stage} response_error={call.response_error} "
                      f"json_type={call.response_json_type} finish_reason={call.finish_reason}", flush=True)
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
