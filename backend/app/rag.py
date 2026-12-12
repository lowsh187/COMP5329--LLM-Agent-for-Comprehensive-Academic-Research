"""Database-first retrieval with immutable, owner-scoped candidate and result versions."""

import re
import unicodedata
from uuid import uuid4

import httpx
from psycopg import OperationalError

from app import rag_store
from app.config import settings
from app.embedding_store import input_hash, profile_for
from app.job_execution import EmbeddingBudgetExhausted, JobAborted, JobExecution, current_execution
from app.literature_client import add_unique_paper, clean_retrieval_query, search_candidates
from app.literature_clustering import cosine, paper_text
from app.model_options import model_entry
from app.models import LLMCallMetrics, Paper
from app.query_translation import english_query
from app.research_store import content_hash
from app.fulltext import selection_policy, enrich as enrich_fulltext


RELEVANCE_VERSION = "topic-context-v2"


class LiteratureUnavailable(ValueError):
    """Retrieval finished without a usable evidence set."""


LITERATURE_AVAILABILITY_ERRORS = (LiteratureUnavailable, httpx.HTTPError, OSError, OperationalError)

STOP = set("the a an of in on for to and or with using application applications study studies research paper papers ai artificial intelligence based".split())
DOMAINS = {
    "cybersecurity": {"cybersecurity", "cyber", "phishing", "malware", "intrusion", "ransomware", "cyberattack"},
}


def canonical_query(query):
    return " ".join(unicodedata.normalize("NFKC", clean_retrieval_query(query)).casefold().split())


def terms_for(query):
    return sorted(set(re.findall(r"[^\W_]+", query.casefold(), re.UNICODE)) - STOP)


def relevance(paper, query):
    terms = terms_for(query)
    text = f"{paper.title} {paper.abstract or ''}".casefold()
    words = set(re.findall(r"[^\W_]+", text, re.UNICODE))
    contextual_security = False
    for domain, synonyms in DOMAINS.items():
        contextual_security = domain == "cybersecurity" and bool(re.search(r"\b(?:network|endpoint|computer|information|cloud)(?:[-\s]+\w+){0,2}[-\s]+security\b|\bsecurity[-\s]+(?:of[-\s]+)?(?:networks?|endpoints?|computers?|cloud)\b", text))
        if domain in terms and not words.intersection(synonyms) and not contextual_security:
            return False, 0, "domain_mismatch"
    hits = sum((term == "cybersecurity" and contextual_security) or bool(words.intersection(DOMAINS.get(term, set()))) or
               any(word.startswith(term) or (len(term)>4 and term.startswith(word) and len(word)>4) for word in words)
               for term in terms)
    required = min(2, len(terms)) if len(terms)>=4 else min(1,len(terms))
    if hits < required:
        return False, hits/max(1,len(terms)), "insufficient_topic_overlap"
    if paper.evidence_scope != "abstract":
        return False, hits/max(1,len(terms)), "metadata_only"
    return True, hits/max(1,len(terms)), "rule_based_topic_match" if terms else "broad_query"


def deduplicate(papers):
    selected, seen = [], set()
    for paper in sorted(papers, key=lambda p: (p.evidence_scope != "abstract", p.title.casefold(), p.url)):
        if paper.source != "Local fallback":
            add_unique_paper(selected, seen, paper)
    return selected


async def retrieve(client, request, owner):
    execution = current_execution.get()
    agent_mode = bool(execution and execution.budget_root.agent_budget)
    if request.retrieval_snapshot_id:
        return await rag_store.frozen(owner, request.retrieval_snapshot_id)
    query_key = content_hash([canonical_query(request.topic), request.retrieval_pool_group,
                              settings.rag_revision, settings.rag_candidates, settings.rag_per_source])
    profile, _ = profile_for(client.embedding_model)
    threshold = model_entry(client.embedding_model, "embedding").get("min_retrieval_similarity")
    if threshold is not None and not -1 <= threshold <= 1:
        raise ValueError("Invalid calibrated retrieval threshold")
    rank_key = content_hash([profile, request.max_papers, RELEVANCE_VERSION, threshold,
                             request.fulltext_mode, settings.fulltext_enabled, selection_policy()])
    if agent_mode:
        rank_key = content_hash([rank_key, "agent-on-demand-v1"])
    # Same topic shares candidates across generation AND embedding models.
    async with rag_store.build_lock(content_hash([owner, query_key])):
        embedding_budget_exhausted = False
        pool = await rag_store.head(owner, query_key)
        if request.retrieval_mode == "refresh":
            pool = None
        if pool:
            found = await rag_store.ranking(owner, pool["id"], rank_key)
            if found:
                return found
            papers = await rag_store.pool_papers(pool["id"])
            query = pool["query"]
        else:
            query = await english_query(client, clean_retrieval_query(request.topic))
            try:
                query_vector = (await client.embed_texts([query], stage="rag_query_embedding"))[0]
            except EmbeddingBudgetExhausted:
                query_vector = None
                embedding_budget_exhausted = True
            papers = await rag_store.corpus(query, terms_for(query), profile, query_vector, settings.rag_candidates)
            sources = {"origin": "database", "sources": {}}
            if (request.retrieval_mode == "refresh" or request.retrieval_pool_group
                or sum(relevance(p, query)[0] for p in papers) < request.max_papers):
                async def fetch():
                    diagnostics = {}
                    found = await search_candidates(query, settings.rag_per_source, diagnostics=diagnostics)
                    return {"papers": [p.model_dump(mode="json") for p in found], "sources": diagnostics}
                execution = current_execution.get()
                expanded = await execution.step("rag_external_candidates", [query, settings.rag_per_source], fetch) if execution else await fetch()
                papers.extend(Paper.model_validate(p) for p in expanded["papers"])
                sources = expanded["sources"]
            papers = deduplicate(papers)[:settings.rag_candidates]
            if not papers and not embedding_budget_exhausted:
                raise LiteratureUnavailable("no_usable_literature")
            pool = await rag_store.save_pool(owner, query_key, query, papers, sources)

        if agent_mode and execution.budget_root.enforce_token_limits and not embedding_budget_exhausted:
            # Reuse cached vectors freely. Bound new indexing so evidence selection retains budget.
            known = await rag_store.cached_embeddings(profile, [input_hash(paper_text(p)) for p in papers])
            remaining = max(0, min(8000, 20000 - execution.provider_usage()["embedding_tokens"]))
            remaining -= len(query.encode("utf-8")) + 512
            bounded = []
            for paper in sorted(papers, key=lambda p: (-relevance(p, query)[1], p.title.casefold())):
                text = paper_text(paper)
                cost = 0 if input_hash(text) in known else len(text.encode("utf-8")) + 128
                if cost <= remaining:
                    bounded.append(paper)
                    remaining -= cost
            papers = bounded
            if not papers:
                raise LiteratureUnavailable("no_candidate_within_embedding_budget")
        texts = [paper_text(p) for p in papers]
        hashes = [input_hash(text) for text in [query, *texts]]
        if not embedding_budget_exhausted:
            try:
                vectors = await client.embed_texts([query, *texts], stage="rag_candidate_embedding")
            except EmbeddingBudgetExhausted:
                embedding_budget_exhausted = True
        if embedding_budget_exhausted:
            cached = await rag_store.cached_embeddings(profile, hashes)
            vectors = [cached.get(digest) for digest in hashes]
        query_vector, *candidate_vectors = vectors
        versions = await rag_store.ingest(papers)
        indexed = [(version, digest) for version, digest, vector
                   in zip(versions, hashes[1:], candidate_vectors, strict=True) if vector is not None]
        if indexed:
            indexed_versions, indexed_hashes = zip(*indexed)
            await rag_store.link_vectors(indexed_versions, profile, indexed_hashes)
        scored = []
        for paper, version, vector in zip(papers, versions, candidate_vectors, strict=True):
            eligible, overlap, reason = relevance(paper, query)
            score = cosine(query_vector, vector) if query_vector is not None and vector is not None else None
            if threshold is not None and score is not None and score < threshold:
                eligible, reason = False, "below_calibrated_threshold"
            scored.append({"version": str(version), "paper": paper.model_dump(mode="json"),
                           "cosine": score, "topic_overlap": overlap, "eligible": eligible, "reason": reason})
        scored.sort(key=lambda row: (
            row["cosine"] is None,
            -row["cosine"] if row["cosine"] is not None else -row["topic_overlap"],
            row["version"],
        ))
        selected = [row for row in scored if row["eligible"]][:request.max_papers]
        if not selected and not embedding_budget_exhausted:
            raise LiteratureUnavailable("no_topic_matched_abstract")
        chosen = [Paper.model_validate(row["paper"]) for row in selected]
        snapshot = "rag-" + str(uuid4())
        metadata = {
            "mode": "database_snapshot", "pool_id": str(pool["id"]), "embedding_profile": profile,
            "candidate_count": len(papers), "selected_count": len(chosen), "requested_count": request.max_papers,
            "quality": "complete" if len(chosen) == request.max_papers and not embedding_budget_exhausted else "limited",
            "relevance_policy": RELEVANCE_VERSION + "; not human-calibrated relevance",
            "cosine_threshold": threshold, "sources": pool["payload"],
            "ranking": [{key:value for key,value in row.items() if key != "paper"} for row in scored],
        }
        if embedding_budget_exhausted:
            metadata["embedding_budget_exhausted"] = True
            metadata["ranking_mode"] = "partial_embedding_and_keyword" if any(
                row["cosine"] is not None for row in scored
            ) else "keyword_only"
            # A later job can compute and publish the normal ranking using new quota.
            rank_key = content_hash([rank_key, "embedding-budget-fallback", str(execution.job_id)])
            saved = await rag_store.ranking(owner, pool["id"], rank_key)
            if saved:
                return saved
        if request.fulltext_mode == "auto" and settings.fulltext_enabled:
            metadata["fulltext"] = await enrich_fulltext(client, chosen, [row["version"] for row in selected], query, query_vector)
        else:
            metadata["fulltext"] = {"status": "disabled", "selected_chunks": []}
        payload = {"snapshot_id": snapshot, "papers": [p.model_dump(mode="json") for p in chosen], "query": query, "metadata": metadata}
        await rag_store.publish(owner, query_key, pool["id"], rank_key, payload, chosen)
        return payload


async def retrieve_checkpointed(client, request, *, operation=None, signature_parts=None, record_name="rag_retrieval",
                                on_unavailable=None):
    """Hierarchical checkpoint: cached DB reads must not skip paid parent steps on restart."""
    parent = current_execution.get()
    owner = getattr(parent, "rag_owner", "local")
    signature = content_hash(["rag-retrieval-v1", canonical_query(request.topic), request.max_papers,
                              request.embedding_model, request.retrieval_mode, request.retrieval_snapshot_id,
                              request.fulltext_mode, settings.fulltext_enabled, selection_policy()])
    if signature_parts is not None:
        signature = content_hash([record_name, signature_parts])
    if on_unavailable:
        signature = content_hash([signature, "recoverable_literature_v1"])
    position = parent.position
    parent.position += 1
    if position < len(parent.progress):
        record = parent.progress[position]
        if record["signature"] != signature:
            raise JobAborted("checkpoint_mismatch")
    else:
        record = {"name": record_name, "signature": signature, "children": []}
        parent.progress.append(record)
        await parent._save()

    before_calls = len(client.calls)
    before_totals = client.prompt_tokens, client.completion_tokens, client.total_tokens
    async def save(children):
        record["children"] = children
        await parent._save()

    if "output" not in record:
        if any("output" not in child for child in record["children"]):
            raise JobAborted("provider_outcome_unknown")
        child = JobExecution(parent.job_id, record["children"], save,
                             token_budget=parent.token_budget-parent.used_tokens, call_budget=parent.call_budget-parent.calls,
                             enforce_token_limits=parent.enforce_token_limits)
        child.rag_owner = owner
        child.budget_root = parent.budget_root
        token = current_execution.set(child)
        original_execution = client.execution
        client.execution = child
        try:
            try:
                record["output"] = await operation(owner) if operation else await retrieve(client, request, owner)
            except LITERATURE_AVAILABILITY_ERRORS as exc:
                if not on_unavailable:
                    raise
                if any("output" not in child for child in record["children"]):
                    raise JobAborted("provider_outcome_unknown") from exc
                reason = str(exc) if isinstance(exc, LiteratureUnavailable) else type(exc).__name__
                record["output"] = on_unavailable(reason)
            await parent._save()
        finally:
            client.execution = original_execution
            current_execution.reset(token)
    traces = [item["output"]["trace"] for item in record["children"] if isinstance(item.get("output"), dict) and "trace" in item["output"]]
    client.calls[before_calls:] = [LLMCallMetrics.model_validate(trace) for trace in traces]
    totals = [sum(trace.get(key) or 0 for trace in traces if trace["operation"]=="completion")
              for key in ("prompt_tokens", "completion_tokens", "total_tokens")]
    client.prompt_tokens, client.completion_tokens, client.total_tokens = [a+b for a,b in zip(before_totals,totals,strict=True)]
    parent.used_tokens += sum(trace["total_tokens"] if trace["total_tokens"] is not None else (parent.token_budget if parent.enforce_token_limits else 0) for trace in traces)
    parent.calls += len(traces)
    if (parent.enforce_token_limits and parent.used_tokens > parent.token_budget) or parent.calls > parent.call_budget:
        raise JobAborted("model_budget_exhausted")
    return record["output"]
