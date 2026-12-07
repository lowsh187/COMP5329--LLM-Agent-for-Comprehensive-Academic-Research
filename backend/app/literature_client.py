import asyncio
import re
from collections.abc import Awaitable
from typing import Protocol

from app.arxiv_client import fallback_papers, search_arxiv
from app.crossref_client import search_crossref
from app.models import Paper
from app.semantic_scholar_client import search_semantic_scholar
from app.storage import cache_path, read_json, write_json

class SearchFn(Protocol):
    def __call__(self, topic: str, max_results: int, *, diagnostics: dict | None = None) -> Awaitable[list[Paper]]: ...



SOURCES: list[tuple[str, SearchFn]] = [
    ("arXiv", search_arxiv),
    ("Semantic Scholar", search_semantic_scholar),
    ("Crossref", search_crossref),
]
SOURCE_REQUEST_DELAY_SECONDS = 1


async def search_literature(topic: str, max_results: int, *, diagnostics: dict | None = None) -> list[Paper]:
    query = clean_retrieval_query(topic)
    if query != topic.strip():
        print(f"[literature] cleaned query: {query!r}", flush=True)

    path = cache_path("literature", query, max_results)
    cached = read_json(path)
    if isinstance(cached, list):
        papers = [Paper(**item) for item in cached if isinstance(item, dict)]
        if papers and any(paper.source != "Local fallback" for paper in papers):
            if diagnostics is not None:
                diagnostics.update(origin="cache", sources={
                    source: {"status": "not_queried", "selected": sum(p.source == source for p in papers)}
                    for source, _ in SOURCES
                })
            print(f"[literature] cache hit: {path.name}", flush=True)
            return papers

    print(f"[literature] cache miss: {path.name}", flush=True)
    quotas = distribute_quota(max_results, len(SOURCES))
    overfetch = [quota + 2 if quota > 0 else 0 for quota in quotas]

    print(
        "[literature] quotas "
        + ", ".join(f"{source}={quota}" for (source, _), quota in zip(SOURCES, quotas, strict=True)),
        flush=True,
    )

    results: list[list[Paper]] = []
    if diagnostics is not None:
        diagnostics.update(origin="external", sources={})
    for index, ((source_name, search_fn), request_limit) in enumerate(
        zip(SOURCES, overfetch, strict=True),
        start=1,
    ):
        print(f"[literature] source request {index}/{len(SOURCES)}: {source_name}", flush=True)
        source_status: dict = {}
        source_results = await search_fn(query, request_limit, diagnostics=source_status) if request_limit else []
        print(f"[literature] {source_name} returned {len(source_results)} paper(s)", flush=True)
        results.append(source_results)
        if diagnostics is not None:
            diagnostics["sources"][source_name] = {
                "status": "skipped" if not request_limit else "returned" if source_results else "empty",
                "returned": len(source_results),
                **source_status,
            }

        if index < len(SOURCES):
            print(
                f"[literature] waiting {SOURCE_REQUEST_DELAY_SECONDS}s before next source",
                flush=True,
            )
            await asyncio.sleep(SOURCE_REQUEST_DELAY_SECONDS)

    selected: list[Paper] = []
    seen: set[str] = set()

    for source_results, quota in zip(results, quotas, strict=True):
        for paper in source_results:
            if quota <= 0:
                break
            if add_unique_paper(selected, seen, paper):
                quota -= 1

    for source_results in results:
        if len(selected) >= max_results:
            break
        for paper in source_results:
            if len(selected) >= max_results:
                break
            add_unique_paper(selected, seen, paper)

    if selected:
        print(f"[literature] returned {len(selected)} unique paper(s)", flush=True)
        write_json(path, [paper.model_dump(mode="json") for paper in selected])
        return selected

    print("[literature] all sources failed; using local fallback", flush=True)
    return fallback_papers(query)


def clean_retrieval_query(topic: str) -> str:
    query = re.sub(r"\s+", " ", topic).strip()
    query = query.strip("\"'`“”‘’")

    if "|" in query:
        parts = [part.strip(" -:;|") for part in query.split("|")]
        parts = [part for part in parts if part]
        if parts:
            query = max(parts, key=len)

    label_match = re.match(
        r"^(topic|research topic|title|domain|field|area|领域|主题|题目)\s*[:：]\s*(.+)$",
        query,
        flags=re.IGNORECASE,
    )
    if label_match:
        query = label_match.group(2).strip()

    query = re.sub(r"\s+", " ", query).strip(" -:;|")
    return query or topic.strip()


def distribute_quota(total: int, source_count: int) -> list[int]:
    total = max(total, 0)
    base = total // source_count
    remainder = total % source_count
    return [base + (1 if index < remainder else 0) for index in range(source_count)]


def add_unique_paper(selected: list[Paper], seen: set[str], paper: Paper) -> bool:
    keys = set()
    if paper.doi:
        keys.add(f"doi:{paper.doi}")
    if paper.arxiv_id:
        keys.add(f"arxiv:{paper.arxiv_id}")
    if not keys and (title := normalize_title(paper.title)):
        keys.add(f"title:{title}")
    if not keys:
        return False
    duplicate = not seen.isdisjoint(keys)
    seen.update(keys)
    if duplicate:
        return False
    selected.append(paper)
    return True


def normalize_title(title: str) -> str:
    return re.sub(r"[^\w]+", " ", title.casefold()).strip()


async def search_candidates(query: str, per_source: int, *, diagnostics: dict, source_timeout_seconds: float | None = None) -> list[Paper]:
    """Sources expand a candidate pool; source quotas never choose the final Top K."""
    selected, seen = [], set()
    diagnostics.update(origin="external", sources={})
    for index, (source, search) in enumerate(SOURCES):
        status = {}
        try:
            if source_timeout_seconds is None:
                found = await search(query, per_source, diagnostics=status)
            else:
                async with asyncio.timeout(source_timeout_seconds):
                    found = await search(query, per_source, diagnostics=status)
        except (TimeoutError, ValueError) as exc:
            found = []
            status.update(status="unavailable", error_type=type(exc).__name__)
        diagnostics["sources"][source] = {"status": "returned" if found else "empty", "returned": len(found), **status}
        for paper in found:
            if paper.source != "Local fallback":
                add_unique_paper(selected, seen, paper)
        if index < len(SOURCES)-1:
            await asyncio.sleep(SOURCE_REQUEST_DELAY_SECONDS)
    return selected
