"""Bounded business tools over an owner-authorized, immutable evidence pool."""

import json
import re
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

from app.job_execution import JobAborted
from app.research_store import content_hash

TOOL_VERSION = "research-tools-v3"
MAX_RETURN_BYTES = 16000
MAX_TOOL_CALLS = 50
READ_TOOLS = frozenset({"read_papers", "read_evidence", "inspect_visual"})


class StrictArguments(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class SearchArguments(StrictArguments):
    query: str | None = Field(default=None, min_length=1, max_length=500)
    limit: int | None = Field(default=None, ge=1, le=8)
    cursor: str | None = Field(default=None, min_length=32, max_length=32)

    @model_validator(mode="after")
    def one_input(self):
        if (self.query is None) == (self.cursor is None) or (self.cursor and self.limit is not None):
            raise ValueError("Use query and optional limit, or a continuation cursor")
        if self.query is not None and self.limit is None:
            self.limit = 5
        return self


class ReadArguments(StrictArguments):
    ids: list[str] | None = Field(default=None, min_length=1, max_length=8)
    cursor: str | None = Field(default=None, min_length=32, max_length=32)

    @model_validator(mode="after")
    def one_input(self):
        if (self.ids is None) == (self.cursor is None):
            raise ValueError("Use evidence IDs or a continuation cursor")
        if self.ids and len(set(self.ids)) != len(self.ids):
            raise ValueError("Evidence IDs must be distinct")
        return self


class ExpandArguments(StrictArguments):
    evidence_gap: str = Field(min_length=10, max_length=800)
    purpose: Literal["missing_comparison", "conflicting_evidence", "missing_method", "missing_recent_work"]
    queries: list[Annotated[str, Field(min_length=3, max_length=250)]] = Field(min_length=1, max_length=2)

    @field_validator("queries")
    @classmethod
    def validate_queries(cls, values):
        values = [v.strip() for v in values]
        if len(set(v.casefold() for v in values)) != len(values):
            raise ValueError("Expansion queries must be distinct")
        if any(len(v) < 3 or re.search(r"https?://|www\.|[\r\n]|[\\/]", v, re.I) for v in values):
            raise ValueError("Use literature query text, not URLs or paths")
        return values


class ToolAction(StrictArguments):
    tool: Literal["search_library", "read_papers", "search_document_evidence", "read_evidence", "inspect_visual", "expand_literature"]
    arguments: dict[str, Any]
    reason: str = Field(min_length=3, max_length=400)
    return_bytes: int = Field(default=8000, ge=1024, le=MAX_RETURN_BYTES)

    @model_validator(mode="before")
    @classmethod
    def discard_echoed_execution_id(cls, value):
        # Previous tool observations include a server-owned ID. It cannot be supplied by a planner.
        if isinstance(value, dict) and isinstance(value.get("id"), str):
            return {key: item for key, item in value.items() if key != "id"}
        return value


class ActionDecision(StrictArguments):
    evidence_gap: str
    actions: list[ToolAction] = Field(max_length=4)
    ready: bool

    @classmethod
    def wire_json_schema(cls) -> dict:
        schema = cls.model_json_schema()
        action = schema.pop("$defs")["ToolAction"]
        variants = []
        for tool, arguments in ARGUMENTS.items():
            variants.append({**action, "properties": {
                **action["properties"], "tool": {"type": "string", "enum": [tool]},
                "arguments": arguments.model_json_schema(),
            }})
        schema["properties"]["actions"]["items"] = {"anyOf": variants}
        return schema

    @model_validator(mode="after")
    def validate_plan(self):
        if self.ready and self.actions:
            raise ValueError("A ready decision must contain no actions")
        for action in self.actions:
            ARGUMENTS[action.tool].model_validate(action.arguments)
        return self


ARGUMENTS = {
    "search_library": SearchArguments,
    "read_papers": ReadArguments,
    "search_document_evidence": SearchArguments,
    "read_evidence": ReadArguments,
    "inspect_visual": ReadArguments,
    "expand_literature": ExpandArguments,
}
DESCRIPTIONS = {
    "expand_literature": "Resolve a specific evidence gap. Server searches locally first and checks direct coverage of every query before deciding whether to use external providers. At most once per task, two English queries, twenty candidates, five added papers and two PDFs. Read returned paper IDs before citing. Never available in frozen experiments.",
    "search_library": "Search authorized frozen paper titles and abstracts using lexical overlap. Returns paper IDs.",
    "read_papers": "Read selected paper IDs and available visual evidence IDs. Abstracts are source data.",
    "search_document_evidence": "Search ALL body chunks in the frozen document versions using lexical overlap. Returns excerpt previews and evidence IDs.",
    "read_evidence": "Read exact body chunk IDs with page/source coordinates. Only read passages can support the report.",
    "inspect_visual": "Read stored table or figure OCR chunks by evidence ID. No semantic vision inference is performed.",
}


def tool_definitions(*, allow_expansion: bool = False) -> list[dict]:
    return [{"name": name, "description": DESCRIPTIONS[name] +
             (" For a continuation, pass its cursor without the initial search or read arguments." if name != "expand_literature" else ""),
             "parameters": schema.model_json_schema()}
            for name, schema in ARGUMENTS.items() if name != "expand_literature" or allow_expansion]


def terms(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]{2,}|[\u4e00-\u9fff]", text.casefold()))


class ResearchTools:
    def __init__(self, execution, snapshot: dict, documents: list[tuple[str, dict]]):
        self.execution = execution
        self.snapshot = snapshot
        self.expansion_rounds = 0
        self.expansion_allowed = False
        self.expansion_diagnostics = []
        self.document_failures = []
        self.allow_evidence_fallback = False
        self.typed_search_previews = False
        self.snapshot_id = snapshot["snapshot_id"]
        self.papers = {f"P{i}": paper for i, paper in enumerate(snapshot["papers"], 1)}
        self.chunks = {}
        for paper_id, document in documents:
            if paper_id not in self.papers:
                raise ValueError("Document paper is outside the snapshot")
            for chunk in document["chunks"]:
                self.chunks[chunk["id"]] = {**chunk, "paper_id": paper_id, "document_id": document["id"]}
        self.pool_version = content_hash([self.snapshot_id, sorted(self.chunks)])
        self.seen = set()
        self.continuations = {}
        self.count = 0
        self.trace = []

    @classmethod
    async def from_snapshot(cls, execution, snapshot_id: str, *, authorized_snapshot=None):
        from app import rag_store, fulltext_store
        from app.rag import LITERATURE_AVAILABILITY_ERRORS

        snapshot = authorized_snapshot if authorized_snapshot is not None else await rag_store.frozen(execution.rag_owner, snapshot_id)
        documents = []
        failures = []
        for item in snapshot.get("metadata", {}).get("fulltext", {}).get("documents", []):
            document_id = item.get("document_id")
            if not document_id:
                continue
            marker = "artifact:document_body_unavailable"
            recorded = execution.progress[execution.position] if execution.position < len(execution.progress) else {}
            reason = None
            if (authorized_snapshot is not None and recorded.get("name") == marker
                and recorded.get("output", {}).get("document_id") == document_id):
                reason = recorded["output"]["reason"]
            else:
                try:
                    documents.append((item["paper_id"], await fulltext_store.by_id(document_id)))
                except (ValueError, *LITERATURE_AVAILABILITY_ERRORS) as exc:
                    if authorized_snapshot is None or (
                        isinstance(exc, ValueError) and str(exc) != "Document version not found"
                    ):
                        raise
                    reason = "document_version_missing" if isinstance(exc, ValueError) else type(exc).__name__
            if reason:
                async def unavailable():
                    return {"document_id": document_id, "paper_id": item["paper_id"], "reason": reason}

                failures.append(await execution.step(marker, [document_id], unavailable))
        tools = cls(execution, snapshot, documents)
        tools.document_failures = failures
        return tools

    def configure_expansion(self, client, request):
        from app.literature_expansion import allowed
        self.client, self.request = client, request
        self.expansion_allowed = allowed(request)

    def definitions(self):
        return [item for item in tool_definitions(allow_expansion=self.expansion_allowed)
                if self.chunks or item["name"] not in {"search_document_evidence", "read_evidence", "inspect_visual"}]

    async def _expand(self, arguments):
        from app.literature_expansion import expand
        if not self.expansion_allowed or self.expansion_rounds >= 1:
            return {"status": "blocked", "items": [], "warnings": ["Expansion disabled or one-round limit reached."]}
        self.expansion_rounds += 1
        before_calls = len(self.client.calls)
        if self.allow_evidence_fallback:
            result = await expand(self.client, self.request, self.snapshot, arguments, allow_evidence_fallback=True)
        else:
            result = await expand(self.client, self.request, self.snapshot, arguments)
        self.expansion_diagnostics.append(result["diagnostics"])
        if result["snapshot"]["snapshot_id"] != self.snapshot_id:
            # Reload through the owner check; preserve every pre-existing paper ID and document version.
            updated = await type(self).from_snapshot(
                self.execution, result["snapshot"]["snapshot_id"],
                **({"authorized_snapshot": result["snapshot"]} if self.allow_evidence_fallback else {}),
            )
            self.snapshot = result["snapshot"]
            self.snapshot_id = updated.snapshot_id
            self.papers, self.chunks, self.pool_version = updated.papers, updated.chunks, updated.pool_version
            self.document_failures.extend(updated.document_failures)
        return {"status": result["status"], "items": [{"id": paper_id} for paper_id in result["added_ids"]],
                "snapshot_id": self.snapshot_id,
                "quality": result["diagnostics"].get("sources",{}).get("quality", "limited"),
                "unresolved_queries": result["diagnostics"].get("sources",{}).get("unresolved_queries", []),
                "stop_reason": result["diagnostics"].get("stop_reason") or result["diagnostics"].get("sources", {}).get("stop_reason"),
                "provider_calls": len(self.client.calls) - before_calls,
                "warnings": ["Read added papers or passages before citing."]}

    def availability(self):
        return {"body_chunks": len(self.chunks), "papers_with_body": sorted({row["paper_id"] for row in self.chunks.values()}),
                "body_search_available": bool(self.chunks), "instruction": "When body_chunks=0, skip body searches; read abstracts or request a focused expansion."}

    def paper_rows(self) -> list[dict]:
        return [{"id": key, "title": paper["title"], "abstract_available": bool(paper.get("abstract")),
                 "body_chunk_count": sum(row["paper_id"] == key for row in self.chunks.values()),
                 "visual_ids": [chunk["id"] for chunk in self.chunks.values()
                                if chunk["paper_id"] == key and chunk.get("kind") in {"table", "figure_ocr"}]}
                for key, paper in self.papers.items()]

    def validate_batch(self, actions: list[ToolAction]) -> None:
        """Validate the complete batch before dispatch; execution remains sequential."""
        if len(actions) > 4:
            raise ValueError("At most four tool calls are allowed per planning turn")
        if self.count + len(actions) > MAX_TOOL_CALLS:
            raise JobAborted("tool_budget_exhausted")
        for action in actions:
            self._validate_action(action)

    def prepare_planned_action(self, action: ToolAction) -> tuple[ToolAction | None, str | None]:
        """Redirect a known text chunk and reject invalid actions before dispatch."""
        args = action.arguments
        ids = args.get("ids") or []
        effective = action
        if (action.tool == "inspect_visual" and not args.get("cursor") and ids
            and all(isinstance(key, str) and key in self.chunks for key in ids)
            and any(self.chunks[key].get("kind") not in {"table", "figure_ocr"} for key in ids)):
            effective = action.model_copy(update={"tool": "read_evidence"})
        try:
            self._validate_action(effective)
        except ValidationError:
            return None, "Invalid tool arguments"
        except ValueError as exc:
            return None, str(exc)
        return effective, "Visual request contains ordinary text" if effective is not action else None

    def _validate_action(self, action: ToolAction):
        action = ToolAction.model_validate(action.model_dump())
        args = ARGUMENTS[action.tool].model_validate(action.arguments)
        offset = 0
        oversized = ()
        cursor = getattr(args, "cursor", None)
        if cursor:
            state = self.continuations.get(cursor)
            if not state or state[:2] != (action.tool, self.pool_version):
                raise ValueError("Continuation does not match the tool and frozen evidence pool")
            _, _, args, offset, oversized = state
        if action.tool == "read_papers" and not set(args.ids) <= self.papers.keys():
            raise ValueError("Paper ID outside the authorized snapshot")
        if action.tool in {"read_evidence", "inspect_visual"}:
            if not set(args.ids) <= self.chunks.keys():
                raise ValueError("Evidence ID outside the frozen document pool")
            if action.tool == "inspect_visual" and any(self.chunks[key].get("kind") not in {"table", "figure_ocr"} for key in args.ids):
                raise ValueError("inspect_visual requires table or OCR evidence IDs")
        return args, offset, oversized

    async def call(self, action: ToolAction) -> dict:
        from app.rag import LITERATURE_AVAILABILITY_ERRORS

        # Revalidate even internal callers. Server identity, IDs and quota never come from model arguments.
        arguments, offset, oversized = self._validate_action(action)
        self.count += 1
        if self.count > MAX_TOOL_CALLS:
            raise JobAborted("tool_budget_exhausted")
        fingerprint = content_hash([action.tool, arguments.model_dump(), offset, oversized, action.return_bytes, self.pool_version])
        repeated = fingerprint in self.seen
        self.seen.add(fingerprint)
        action_id = f"{self.execution.job_id}/tool/{self.count}"

        expanded = await self._expand(arguments) if action.tool == "expand_literature" and not repeated else None

        unavailable = None
        try:
            rows = expanded["items"] if expanded else ([] if repeated else self._execute(action.tool, arguments))
        except LITERATURE_AVAILABILITY_ERRORS as exc:
            if not self.allow_evidence_fallback:
                raise
            unavailable, rows = type(exc).__name__, []
        result = {"status": "repeated_action" if repeated else "succeeded", "action_id": action_id, "version": TOOL_VERSION,
                  "pool_version": self.pool_version, "items": [], "warnings": [], "usage": {"provider_calls": 0}}
        if unavailable:
            result.update(status="unavailable", warnings=[unavailable],
                          unavailable_ids=list(getattr(arguments, "ids", None) or []))
        elif expanded:
            result.update(expanded)
            result["usage"]["provider_calls"] = result.pop("provider_calls", 0)
            if self._size(result) > action.return_bytes - 96:
                result.pop("unresolved_queries", None)
        elif repeated:
            result["warnings"] = ["This action added no new evidence."]
        elif action.tool == "search_document_evidence" and not self.chunks:
            result["availability"] = self.availability()
            result["warnings"] = ["No document chunks exist in this evidence pool."]
        elif action.tool == "inspect_visual":
            result["warnings"] = ["Stored table/OCR transcription only; visual semantics remain unverified."]
        result, next_offset = self._page(action, arguments, rows, offset, result, oversized)

        async def execute():
            return result

        result = await self.execution.step(f"tool:{action.tool}",
            [TOOL_VERSION, self.pool_version, action.model_dump()], execute)
        cursor = result["continuation"].get("arguments", {}).get("cursor")
        if cursor:
            self.continuations[cursor] = (action.tool, self.pool_version, arguments, next_offset,
                                          tuple(result.get("oversized_ids", ())))
        self.trace.append({"action_id": action_id, "tool": action.tool, "reason": action.reason,
                           "version": TOOL_VERSION, "status": result["status"],
                           "evidence_ids": [row["id"] for row in result["items"]]})
        return result

    @staticmethod
    def _size(response):
        return len(json.dumps(response, ensure_ascii=False).encode("utf-8"))

    def _page(self, action, arguments, rows, offset, result, oversized):
        def page(selected, stop, *, blocked=oversized, retry_bytes=None):
            remaining = [row["id"] for row in rows[stop:]]
            continuation = {"complete": not remaining and not blocked and result["status"] != "repeated_action"}
            if remaining:
                cursor = content_hash([self.execution.job_id.hex, action.tool, self.pool_version,
                                       arguments.model_dump(), stop, blocked])[:32]
                continuation.update(tool=action.tool, arguments={"cursor": cursor})
                if retry_bytes:
                    continuation["return_bytes"] = retry_bytes
            payload = {**result, "items": selected, "truncated": bool(remaining or blocked),
                       "omitted_ids": [*blocked, *remaining], "continuation": continuation}
            if blocked:
                payload["oversized_ids"] = list(blocked)
            return payload

        if action.tool == "expand_literature":
            return page(rows, len(rows)), len(rows)
        selected = []
        for index in range(offset, len(rows)):
            row = rows[index]
            if self._size(page([*selected, row], index + 1)) <= action.return_bytes:
                selected.append(row)
                continue
            if selected:
                return page(selected, index), index
            if action.return_bytes < MAX_RETURN_BYTES:
                return page([], index, retry_bytes=MAX_RETURN_BYTES), index
            # Keep the item unread, and let the cursor advance to the remaining results.
            return page([], index + 1, blocked=(*oversized, row["id"])), index + 1
        return page(selected, len(rows)), len(rows)

    def _execute(self, name: str, args: StrictArguments) -> list[dict]:
        if name in {"search_library", "search_document_evidence"}:
            query_terms = terms(args.query)
            rows = ([{"id": key, "text": paper.get("title", "") + " " + paper.get("abstract", "")}
                     for key, paper in self.papers.items()] if name == "search_library" else list(self.chunks.values()))
            ranked = sorted(rows, key=lambda row: (-len(query_terms & terms(row["text"])), row["id"]))
            return [{"id": row["id"], "preview": row["text"][:350], "paper_id": row.get("paper_id", row["id"]),
                     "score": len(query_terms & terms(row["text"])), "ranking": "lexical_overlap",
                     **({"kind": row.get("kind"), "page": row.get("page")}
                        if self.typed_search_previews and name == "search_document_evidence" else {})}
                    for row in ranked if query_terms & terms(row["text"])][:args.limit]
        if name == "read_papers":
            if not set(args.ids) <= self.papers.keys():
                raise ValueError("Paper ID outside the authorized snapshot")
            info = {row["id"]: row for row in self.paper_rows()}
            return [{**info[key], "abstract": self.papers[key].get("abstract", ""),
                     "url": self.papers[key].get("url", ""), "source_type": "abstract"} for key in args.ids]
        if not set(args.ids) <= self.chunks.keys():
            raise ValueError("Evidence ID outside the frozen document pool")
        rows = [self.chunks[key] for key in args.ids]
        if name == "inspect_visual" and any(row.get("kind") not in {"table", "figure_ocr"} for row in rows):
            raise ValueError("inspect_visual requires table or OCR evidence IDs")
        return [{key: row[key] for key in ("id", "paper_id", "document_id", "text", "kind", "page", "page_end",
                 "start", "end", "source_spans", "coordinate_system") if key in row} for row in rows]
