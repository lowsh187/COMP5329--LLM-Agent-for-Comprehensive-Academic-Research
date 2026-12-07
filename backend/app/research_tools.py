"""Bounded business tools over an owner-authorized, immutable evidence pool."""

import json
import re
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from app.job_execution import JobAborted
from app.research_store import content_hash

TOOL_VERSION = "research-tools-v2"


class StrictArguments(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class SearchArguments(StrictArguments):
    query: str = Field(min_length=1, max_length=500)
    limit: int = Field(default=5, ge=1, le=8)


class ReadArguments(StrictArguments):
    ids: list[str] = Field(min_length=1, max_length=8)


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
    return_bytes: int = Field(default=8000, ge=1024, le=16000)


class ActionDecision(StrictArguments):
    evidence_gap: str = Field(max_length=800)
    actions: list[ToolAction] = Field(max_length=4)
    ready: bool


ARGUMENTS = {
    "search_library": SearchArguments,
    "read_papers": ReadArguments,
    "search_document_evidence": SearchArguments,
    "read_evidence": ReadArguments,
    "inspect_visual": ReadArguments,
    "expand_literature": ExpandArguments,
}
DESCRIPTIONS = {
    "expand_literature": "Resolve a specific evidence gap. Server searches the local database first, then arXiv, Semantic Scholar and Crossref only if fewer than two new topic-and-gap-matched papers exist. At most once per task, two English queries, twenty candidates, five added papers and two PDFs. Returns new paper IDs; read them before citing. Never available in frozen experiments.",
    "search_library": "Search authorized frozen paper titles and abstracts using lexical overlap. Returns paper IDs.",
    "read_papers": "Read selected paper IDs and available visual evidence IDs. Abstracts are source data.",
    "search_document_evidence": "Search ALL body chunks in the frozen document versions using lexical overlap. Returns excerpt previews and evidence IDs.",
    "read_evidence": "Read exact body chunk IDs with page/source coordinates. Only read passages can support the report.",
    "inspect_visual": "Read stored table or figure OCR chunks by evidence ID. No semantic vision inference is performed.",
}


def tool_definitions(*, allow_expansion: bool = False) -> list[dict]:
    return [{"name": name, "description": DESCRIPTIONS[name], "parameters": schema.model_json_schema()}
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
        self.count = 0
        self.trace = []

    @classmethod
    async def from_snapshot(cls, execution, snapshot_id: str):
        from app import rag_store, fulltext_store

        snapshot = await rag_store.frozen(execution.rag_owner, snapshot_id)
        documents = []
        for item in snapshot.get("metadata", {}).get("fulltext", {}).get("documents", []):
            if item.get("document_id"):
                documents.append((item["paper_id"], await fulltext_store.by_id(item["document_id"])))
        return cls(execution, snapshot, documents)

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
        result = await expand(self.client, self.request, self.snapshot, arguments)
        self.expansion_diagnostics.append(result["diagnostics"])
        if result["snapshot"]["snapshot_id"] != self.snapshot_id:
            # Reload through the owner check; preserve every pre-existing paper ID and document version.
            updated = await type(self).from_snapshot(self.execution, result["snapshot"]["snapshot_id"])
            self.snapshot = result["snapshot"]
            self.snapshot_id = updated.snapshot_id
            self.papers, self.chunks, self.pool_version = updated.papers, updated.chunks, updated.pool_version
        return {"status": result["status"], "items": [row for row in self.paper_rows() if row["id"] in result["added_ids"]],
                "snapshot_id": self.snapshot_id, "availability": self.availability(),
                "quality": result["diagnostics"].get("sources",{}).get("quality", "limited"),
                "unresolved_queries": result["diagnostics"].get("sources",{}).get("unresolved_queries", []),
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
        if self.count + len(actions) > 18:
            raise JobAborted("tool_budget_exhausted")
        for action in actions:
            self._validate_action(action)

    def _validate_action(self, action: ToolAction):
        action = ToolAction.model_validate(action.model_dump())
        args = ARGUMENTS[action.tool].model_validate(action.arguments)
        if action.tool == "read_papers" and not set(args.ids) <= self.papers.keys():
            raise ValueError("Paper ID outside the authorized snapshot")
        if action.tool in {"read_evidence", "inspect_visual"}:
            if not set(args.ids) <= self.chunks.keys():
                raise ValueError("Evidence ID outside the frozen document pool")
            if action.tool == "inspect_visual" and any(self.chunks[key].get("kind") not in {"table", "figure_ocr"} for key in args.ids):
                raise ValueError("inspect_visual requires table or OCR evidence IDs")
        return args

    async def call(self, action: ToolAction) -> dict:
        # Revalidate even internal callers. Server identity, IDs and quota never come from model arguments.
        arguments = self._validate_action(action)
        self.count += 1
        if self.count > 18:
            raise JobAborted("tool_budget_exhausted")
        fingerprint = content_hash([action.tool, arguments.model_dump(), self.pool_version])
        repeated = fingerprint in self.seen
        self.seen.add(fingerprint)
        action_id = f"{self.execution.job_id}/tool/{self.count}"

        expanded = await self._expand(arguments) if action.tool == "expand_literature" and not repeated else None

        async def execute():
            rows = expanded["items"] if expanded else ([] if repeated else self._execute(action.tool, arguments))
            selected = []
            result = {"status": "repeated_action" if repeated else "succeeded", "action_id": action_id, "version": TOOL_VERSION,
                      "pool_version": self.pool_version, "items": selected, "warnings": [],
                      "truncated": False, "usage": {"provider_calls": 0}}
            if expanded:
                result.update(status=expanded["status"], warnings=expanded["warnings"], snapshot_id=self.snapshot_id)
                result["usage"]["provider_calls"] = expanded.get("provider_calls", 0)
                result["availability"] = expanded.get("availability", self.availability())
                result["quality"] = expanded.get("quality", "limited")
                result["unresolved_queries"] = expanded.get("unresolved_queries", [])
            if action.tool == "search_document_evidence" and not self.chunks:
                result["availability"] = self.availability()
                result["warnings"] = ["No document chunks exist in this evidence pool. Do not repeat body searches until the pool changes."]
            if repeated:
                result["warnings"] = ["This action added no new evidence."]
            elif action.tool == "inspect_visual":
                result["warnings"] = ["Stored table/OCR transcription only; visual semantics remain unverified."]
            for row in rows:
                selected.append(row)
                if len(json.dumps(result, ensure_ascii=False).encode("utf-8")) > action.return_bytes - 256:
                    selected.pop()
                    result["truncated"] = True
                    returned_ids = {item.get("id") for item in selected}
                    result["omitted_ids"] = [item.get("id") for item in rows if item.get("id") not in returned_ids]
                    result["continuation"] = {
                        "tool": action.tool,
                        "arguments": {"ids": result["omitted_ids"]},
                        "complete": False,
                    }
                    result["warnings"] = ["Return budget reached. Continue with omitted_ids before treating the requested evidence as read."]
                    break
            if not result["truncated"]:
                result["omitted_ids"] = []
                result["continuation"] = {"complete": True}
            return result

        result = await self.execution.step(f"tool:{action.tool}",
            [TOOL_VERSION, self.pool_version, action.model_dump()], execute)
        self.trace.append({"action_id": action_id, "tool": action.tool, "reason": action.reason,
                           "version": TOOL_VERSION, "status": result["status"],
                           "evidence_ids": [row["id"] for row in result["items"]]})
        return result

    def _execute(self, name: str, args: StrictArguments) -> list[dict]:
        if name in {"search_library", "search_document_evidence"}:
            query_terms = terms(args.query)
            rows = ([{"id": key, "text": paper.get("title", "") + " " + paper.get("abstract", "")}
                     for key, paper in self.papers.items()] if name == "search_library" else list(self.chunks.values()))
            ranked = sorted(rows, key=lambda row: (-len(query_terms & terms(row["text"])), row["id"]))
            return [{"id": row["id"], "preview": row["text"][:350], "paper_id": row.get("paper_id", row["id"]),
                     "score": len(query_terms & terms(row["text"])), "ranking": "lexical_overlap"}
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
