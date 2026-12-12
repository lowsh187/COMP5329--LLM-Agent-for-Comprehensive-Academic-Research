"""One bounded, replayable literature expansion producing an immutable child snapshot."""
import asyncio
from copy import deepcopy
from uuid import uuid4

import httpx

from app import fulltext, rag_store
from app.config import settings
from app.embedding_store import input_hash, profile_for
from app.job_execution import EmbeddingBudgetExhausted, current_execution
from app.literature_client import normalize_title, search_candidates
from app.literature_clustering import cosine
from app.expansion_ranking import INDEX_VERSION, VERSION, gap_rows, sufficient, index_text
from app.model_options import model_entry
from app.models import Paper
from app.rag import deduplicate, relevance, retrieve_checkpointed, terms_for
from app.research_store import content_hash

POLICY = "bounded-expansion-v2/" + VERSION
MAX_CANDIDATES = 20
MAX_SELECTED = 5


def allowed(request):
    return bool(request.execution_mode == "autonomous" and request.allow_external_expansion
                and request.retrieval_mode != "frozen" and not request.retrieval_snapshot_id
                and not request.experiment_id and not request.retrieval_pool_group)


def new_papers(candidates, existing):
    # Match title as well as normalized source identifiers across providers.
    titles = {normalize_title(p.title) for p in existing}
    dois = {p.doi for p in existing if p.doi}
    arxiv = {p.arxiv_id for p in existing if p.arxiv_id}
    result = []
    for paper in deduplicate(candidates):
        title = normalize_title(paper.title)
        if title in titles or (paper.doi and paper.doi in dois) or (paper.arxiv_id and paper.arxiv_id in arxiv):
            continue
        result.append(paper)
        titles.add(title)
        if paper.doi:
            dois.add(paper.doi)
        if paper.arxiv_id:
            arxiv.add(paper.arxiv_id)
    return result


async def expand(client, request, parent_snapshot, arguments, *, allow_evidence_fallback=False):
    async def operation(owner):
        # Recheck ownership even if called independently of the tool gateway.
        parent = await rag_store.frozen(owner, parent_snapshot["snapshot_id"])
        profile, _ = profile_for(client.embedding_model)
        threshold = model_entry(client.embedding_model, "embedding").get("min_expansion_similarity")
        if threshold is not None and not -1 <= threshold <= 1:
            raise ValueError("Invalid calibrated retrieval threshold")
        key = content_hash([POLICY, parent["snapshot_id"], arguments.model_dump(), profile,
                            fulltext.selection_policy(), request.fulltext_mode,
                            model_entry(client.embedding_model, "embedding").get("min_expansion_similarity")])
        rank_key = content_hash([POLICY, profile, "original-topic-and-gap", MAX_SELECTED])
        async with rag_store.build_lock(content_hash([owner, key])):
            pool = await rag_store.head(owner, key)
            if pool:
                cached = await rag_store.ranking(owner, pool["id"], rank_key)
                if cached:
                    return cached
            existing = [Paper.model_validate(p) for p in parent["papers"]]
            async def available():
                execution = current_execution.get()
                root = execution.budget_root
                usage = execution.provider_usage()
                # Expansion can need one query batch and one candidate batch.
                return (
                    usage["embedding_calls"] + 2 <= root.agent_embedding_call_budget
                    and usage["embedding_calls"] + usage["text_calls"] + 2 <= root.call_budget
                    and (not execution.enforce_token_limits or usage["embedding_tokens"] < 18000)
                )
            budget_available = await current_execution.get().step("expansion_budget", [POLICY], available)
            if not budget_available:
                return {"snapshot": parent, "status": "budget_reserved", "added_ids": [],
                        "diagnostics": {"reason": "embedding_budget_reserved_for_delivery", "stop_reason": "expansion_budget_reserved"}}
            query = parent["query"] or request.topic
            query_vectors = await client.embed_texts([query, *arguments.queries], stage="expansion_query_embedding")
            qvec, gap_vectors = query_vectors[0], query_vectors[1:]
            async def local_plan():
                rows = []
                for subquery in arguments.queries:
                    rows.extend(await rag_store.corpus(subquery, terms_for(subquery), profile, qvec, MAX_CANDIDATES))
                ranked = gap_rows(new_papers(rows, existing), query, arguments.queries, arguments.purpose, evidence_gap=arguments.evidence_gap)
                return [row["paper"].model_dump(mode="json") for row in ranked[:MAX_CANDIDATES]]
            candidates = [Paper.model_validate(p) for p in await current_execution.get().step(
                "expansion_local_candidates", [POLICY, parent["snapshot_id"], arguments.queries, profile], local_plan)]
            async def local_quality():
                rows = gap_rows(candidates, query, arguments.queries, arguments.purpose, evidence_gap=arguments.evidence_gap)
                # If a semantic threshold is configured, unindexed local candidates cannot establish sufficiency.
                if threshold is not None:
                    known = await rag_store.cached_embeddings(profile, [input_hash(index_text(p,arguments.queries)) for p in candidates])
                    rows = [{**row, "gap_eligible": row["gap_eligible"] and
                             input_hash(index_text(row["paper"],arguments.queries)) in known and
                             cosine(qvec,known.get(input_hash(index_text(row["paper"],arguments.queries)),qvec)) >= threshold} for row in rows]
                return {"sufficient":sufficient(rows,len(arguments.queries)),
                        "qualified":sum(r["gap_eligible"] and bool(r["direct_queries"]) for r in rows),
                        "covered_queries":sorted({q for row in rows if row["gap_eligible"] for q in row["direct_queries"]})}
            local = await current_execution.get().step("expansion_local_quality",[POLICY,arguments.model_dump(),threshold],local_quality)
            diagnostics = {"local_matches": len(candidates), "local_quality": local, "external_queried": False, "queries": [],
                           "max_candidates": MAX_CANDIDATES, "max_new_pdfs": 2,
                           "max_source_requests": 4 * len(arguments.queries), "index_policy": INDEX_VERSION}
            if not local["sufficient"]:
                diagnostics["external_queried"] = True
                for subquery in arguments.queries:
                    async def fetch(q=subquery):
                        sources = {}
                        papers = await search_candidates(q, 3, diagnostics=sources, source_timeout_seconds=15)
                        return {"papers": [p.model_dump(mode="json") for p in papers], "sources": sources}
                    found = await current_execution.get().step("expansion_source_candidates", [POLICY, subquery, 3], fetch)
                    diagnostics["queries"].append({"query": subquery, **found["sources"]})
                    candidates.extend(Paper.model_validate(p) for p in found["papers"])
            ranked = gap_rows(new_papers(candidates,existing),query,arguments.queries,arguments.purpose,
                              evidence_gap=arguments.evidence_gap)[:MAX_CANDIDATES]
            candidates = [row["paper"] for row in ranked]
            diagnostics["source_requests"] = sum(status.get("requests", 0) for query_info in diagnostics["queries"]
                                                 for status in query_info.get("sources", {}).values())
            pool = await rag_store.save_pool(owner, key, query, candidates, diagnostics)
            known = await rag_store.cached_embeddings(profile, [input_hash(index_text(p,arguments.queries)) for p in candidates])
            async def index_plan():
                remaining = max(0,19500-current_execution.get().provider_usage()["embedding_tokens"]) if current_execution.get().enforce_token_limits else None
                chosen = []
                # Gap fit controls priority; short excerpts let up to twenty candidates share one API batch.
                for row in ranked:
                    if not row["gap_eligible"]:
                        continue
                    text = index_text(row["paper"],arguments.queries)
                    cost = 0 if input_hash(text) in known else len(text.encode())+128
                    if remaining is None or cost<=remaining:
                        chosen.append(row["paper"].model_dump(mode="json"))
                        if remaining is not None:
                            remaining-=cost
                return chosen
            bounded = [Paper.model_validate(p) for p in await current_execution.get().step(
                "expansion_index_plan",[POLICY,[p.model_dump(mode="json") for p in candidates]],index_plan)]
            diagnostics["index_budget_limited"] = len(bounded) < sum(row["gap_eligible"] for row in ranked)
            ranking = []
            if bounded:
                texts = [index_text(p,arguments.queries) for p in bounded]
                vectors = await client.embed_texts(texts,stage="expansion_candidate_embedding")
                versions = await rag_store.ingest(bounded)
                await rag_store.link_vectors(versions,profile,[input_hash(t) for t in texts])
                by_title = {normalize_title(r["paper"].title):r for r in ranked}
                for paper,version,vector in zip(bounded,versions,vectors,strict=True):
                    fit = by_title[normalize_title(paper.title)]
                    topic_cos = cosine(qvec,vector)
                    gap_cos = max(cosine(q,vector) for q in gap_vectors)
                    ranking.append({"paper":paper.model_dump(mode="json"),"version":str(version),"cosine":topic_cos,
                                    "gap_cosine":gap_cos,"query_coverage":fit["query_coverage"],"matched_queries":fit["matched_queries"],
                                    "direct_queries":fit["direct_queries"], "coverage_decisions":fit["coverage_decisions"],
                                    "ranking_score":.35*topic_cos+.5*gap_cos+.15*min(1,fit["gap_score"]),
                                    "eligible":threshold is None or topic_cos>=threshold})
            ranking.sort(key=lambda row:(-row["ranking_score"],row["version"]))
            # Cover different requested gaps before adding redundant high-scoring papers.
            selected,covered=[],set()
            remaining_rows=[row for row in ranking if row["eligible"]]
            while remaining_rows and len(selected)<MAX_SELECTED:
                row=max(remaining_rows,key=lambda item:(len(set(item["direct_queries"])-covered),bool(item["direct_queries"]),
                                                       item["ranking_score"],item["version"]))
                selected.append(row); covered.update(row["direct_queries"]); remaining_rows.remove(row)
            direct_count = sum(bool(row["direct_queries"]) for row in selected)
            confirmed = direct_count >= 2 and len(covered) == len(arguments.queries)
            failures = {"cooldown", "rate_limited", "unavailable", "timeout", "failed"}
            diagnostics["source_failures"] = [
                {"query": query_info["query"], "source": source, "status": status.get("status")}
                for query_info in diagnostics["queries"] for source, status in query_info.get("sources", {}).items()
                if status.get("status") in failures
            ]
            diagnostics["quality"] = "gap_matched" if confirmed else "limited"
            diagnostics["direct_candidate_count"] = direct_count
            diagnostics["stop_reason"] = (
                "coverage_confirmed" if confirmed else "expansion_index_budget" if diagnostics["index_budget_limited"]
                else "expansion_source_failure" if diagnostics["source_failures"] else "expansion_coverage_incomplete"
            )
            diagnostics["covered_queries"]=sorted(covered)
            diagnostics["unresolved_queries"]=[q for i,q in enumerate(arguments.queries) if i not in covered]
            metadata = deepcopy(parent["metadata"])
            added_ids = [f"P{len(existing)+i}" for i in range(1, len(selected)+1)]
            details = {"policy": POLICY, "parent_snapshot_id": parent["snapshot_id"], "pool_id": str(pool["id"]),
                       "evidence_gap": arguments.evidence_gap, "purpose": arguments.purpose, "queries": arguments.queries,
                       "sources": diagnostics, "candidate_count": len(candidates), "added_ids": added_ids, "cosine_threshold":threshold,
                       "threshold_scope":INDEX_VERSION,
                       "ranking": [{k: v for k, v in row.items() if k != "paper"} for row in ranking],
                       "rejected": [{"title": p.title, "reason": "topic_mismatch" if not relevance(p,query)[0] else "gap_mismatch" if not next(row for row in ranked if row["paper"] == p)["gap_eligible"] else "index_budget_limit"}
                                    for p in candidates if p not in bounded]}
            metadata["external_expansion"] = details
            docs = metadata.setdefault("fulltext", {}).setdefault("documents", [])
            if request.fulltext_mode == "auto" and settings.fulltext_enabled:
                pdf_selected=set(fulltext.pdf_indices([Paper.model_validate(row["paper"]) for row in selected],2))
                for index, (paper_id,row) in enumerate(zip(added_ids,selected,strict=True)):
                    if index not in pdf_selected:
                        status=fulltext.pdf_availability(Paper.model_validate(row["paper"]))
                        docs.append({"paper_id":paper_id,"status":"outside_pdf_budget" if status=="available_link" else status,"fallback":"abstract"})
                        continue
                    async def load_document(item=row, identifier=paper_id):
                        try:
                            async with asyncio.timeout(160):
                                doc = await fulltext.document(Paper.model_validate(item["paper"]), item["version"])
                            return {"paper_id": identifier, "document_id": doc["id"], "status": "parsed",
                                    "url": doc["url"], "file_hash": doc["file_hash"], "total_chunks": len(doc["chunks"])}
                        except (fulltext.FulltextUnavailable, httpx.HTTPError, TimeoutError, OSError, ValueError) as exc:
                            return {"paper_id": identifier, "status": str(exc) if isinstance(exc,fulltext.FulltextUnavailable) else type(exc).__name__, "fallback": "abstract"}
                    docs.append(await current_execution.get().step("expansion_document",
                                [paper_id, row["version"], fulltext.parser_policy()], load_document))
            combined = [*existing, *(Paper.model_validate(row["paper"]) for row in selected)]
            metadata["initial_candidate_count"] = parent["metadata"].get("candidate_count",len(existing))
            metadata["candidate_count"] = len(existing)+len(candidates)
            metadata["candidate_count_scope"] = "parent_selected_plus_expansion_candidates"
            metadata["initial_selected_count"] = len(existing)
            metadata["selected_count"] = len(combined)
            metadata["expanded_candidate_count"] = len(candidates)
            metadata["quality"] = diagnostics["quality"]
            child = {"snapshot_id": "rag-" + str(uuid4()), "papers": [p.model_dump(mode="json") for p in combined],
                     "query": query, "metadata": metadata}
            result = {"snapshot": child, "status": "succeeded" if selected else "no_matches",
                      "added_ids": added_ids, "diagnostics": details}
            # Cache the result envelope under a separate head, leaving the original query head untouched.
            payload = {**child, "expansion_result": result}
            await rag_store.publish(owner, key, pool["id"], rank_key, payload, combined)
            return result

    async def cached_operation(owner):
        try:
            result = await operation(owner)
        except EmbeddingBudgetExhausted:
            return {"snapshot": parent_snapshot, "status": "budget_reserved", "added_ids": [],
                    "diagnostics": {"reason": "embedding_call_budget_exhausted",
                                    "stop_reason": "expansion_budget_reserved"}}
        # Database cache includes snapshot fields plus this envelope; checkpoints store just the envelope.
        return result.get("expansion_result", result)

    def unavailable(reason):
        return {"snapshot": parent_snapshot, "status": "unavailable", "added_ids": [],
                "diagnostics": {"reason": reason, "stop_reason": "expansion_unavailable"}}

    return await retrieve_checkpointed(client, request, operation=cached_operation,
        signature_parts=[POLICY, parent_snapshot["snapshot_id"], arguments.model_dump(), client.embedding_model,
                         request.fulltext_mode, settings.fulltext_enabled, fulltext.selection_policy()],
        record_name="literature_expansion", on_unavailable=unavailable if allow_evidence_fallback else None)
