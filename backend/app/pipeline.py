import json
from collections.abc import Awaitable, Callable
from time import perf_counter
from typing import Any
from uuid import uuid4

from app.claim_ledger import AuditedClaim, build_claim_ledger, legacy_claim_evidence
from app.config import settings
from app.fallback import fallback_evaluation, fallback_stage_outputs
from app.job_execution import current_execution
from app.literature_clustering import (
    add_candidate_embedding_alignment,
    analyze_text_against_papers,
    cluster_literature,
    format_embedding_evidence,
    format_literature_themes,
    rerank_papers_by_query,
)
from app.literature_client import add_unique_paper, clean_retrieval_query, search_literature
from app.llm_client import LLMClient
from app.model_options import connection_for, resolve_options, temperature_parameter
from app.query_translation import contains_chinese, english_query
from app.models import BaselineResult, Evaluation, EvidenceNote, Paper, ResearchRequest, ResearchResult, RunMetrics
from app.prompts import format_papers_context, load_prompt
from app.rubric import IncompleteRubricError, build_evaluation_prompt, evaluation_from_rubric_response
from app.storage import save_retrieval_snapshot, save_run

SYSTEM_PROMPT = (
    "You are an academic research assistant. Always return valid JSON only. "
    "Keep outputs concise, specific, feasible, and aligned with the retrieved literature."
)

PROMPT_PROFILE_GUIDANCE = {
    "methodology_focused": (
        "Agent prompt profile: methodology_focused. Prioritize rigorous experimental design, "
        "valid baselines, measurable variables, reproducibility, ablations, and concrete evaluation metrics."
    ),
    "novelty_focused": (
        "Agent prompt profile: novelty_focused. Prioritize a non-generic research gap, clear theoretical "
        "or methodological contribution, and explicit differentiation from obvious AI-for-X applications."
    ),
    "literature_grounded": (
        "Agent prompt profile: literature_grounded. Prioritize critical synthesis of prior work, precise "
        "scholarly positioning, and explicit links between claims and available evidence."
    ),
    "causal_rigor": (
        "Agent prompt profile: causal_rigor. Prioritize operationalized constructs, defensible causal "
        "mechanisms, confound control, and boundaries on what can and cannot be concluded."
    ),
    "cost_saving": (
        "Agent prompt profile: cost_saving. Keep each stage concise, avoid redundant restatement, and focus "
        "only on information needed to produce a complete high-quality proposal."
    ),
    "strict_phd": (
        "Agent prompt profile: strict_phd. Use PhD-level standards for specificity, theoretical depth, "
        "methodological rigor, and realistic contribution claims."
    ),
    "target_85_phd": (
        "Agent prompt profile: target_85_phd. Optimize explicitly for a strict rubric score of 85 or above. "
        "Strengthen the proposal beyond generic PhD-level completeness. Make novelty concrete rather than rhetorical: "
        "state exactly what is new, why existing approaches are insufficient, and what scientific understanding will "
        "change if the project succeeds. Add a precise theoretical or mechanistic explanation for why the core idea "
        "should work, not just what the system will do. Make methodology reviewer-proof by naming the baselines, "
        "ablations, controls, measurable variables, data sources, evaluation metrics, and likely failure cases. "
        "Sharpen literature positioning by identifying tensions, missing comparisons, or unresolved limitations in "
        "prior work instead of only summarizing papers. Require operationalized constructs, defensible causal or "
        "mechanistic reasoning, explicit contribution claims, and realistic boundaries on what can be concluded. "
        "Avoid broad AI-for-X framing, vague novelty language, shallow feasibility claims, or contributions that "
        "sound like engineering extensions without research depth."
    ),
    "compact_85": (
        "Agent prompt profile: compact_85. Optimize for the highest strict rubric score by reducing clutter and "
        "making the research design sharply testable. Prefer one precise literature gap, one concrete contribution, "
        "one falsifiable hypothesis, one mechanism-level explanation, one strongest baseline or ablation set, one "
        "metric family, and one negative-result interpretation. Do not add extra claims for completeness. Avoid "
        "overloaded proposal paragraphs, citation dumping, broad AI-for-X framing, and long lists that dilute novelty. "
        "Every stage should preserve only details that improve clarity, novelty, feasibility, literature positioning, "
        "or PhD-level depth under the rubric."
    ),
    "candidate_selection": (
        "Agent prompt profile: candidate_selection. Generate distinguishable alternatives, compare them "
        "against explicit criteria, and choose the option with the strongest research logic."
    ),
}


async def run_research_pipeline(
    request: ResearchRequest,
    papers_override: list[Paper] | None = None,
    retrieval_snapshot_id_override: str | None = None,
    *,
    fixed_paper_order: bool = False,
) -> ResearchResult:
    request = resolve_options(request)
    language = request.output_language
    if language == "auto":
        language = "zh" if contains_chinese(request.topic) else "en"
    llm = LLMClient(
        model=request.generation_model, embedding_model=request.embedding_model,
        reviewer_model=request.reviewer_model, temperature=request.temperature,
        output_language="Chinese" if language == "zh" else "English",
    )
    try:
        if request.execution_mode == "autonomous":
            from app.autonomous import run_autonomous

            return await run_autonomous(llm, request)
        return await _run_research_pipeline(llm, request, papers_override, retrieval_snapshot_id_override, fixed_paper_order)
    finally:
        await llm.close()


async def _run_research_pipeline(
    llm: LLMClient,
    request: ResearchRequest,
    papers_override: list[Paper] | None,
    retrieval_snapshot_id_override: str | None,
    fixed_paper_order: bool,
) -> ResearchResult:
    started_at = perf_counter()
    execution = current_execution.get()
    run_id = str(execution.job_id if execution else uuid4())
    print(f"[pipeline] start run_id={run_id} topic={request.topic!r}", flush=True)
    print(f"[pipeline] condition={request.condition}", flush=True)
    retrieval_query = clean_retrieval_query(request.topic)
    if retrieval_query != request.topic.strip():
        print(f"[pipeline] retrieval query={retrieval_query!r}", flush=True)
    embedding_analysis: dict[str, Any] = {}
    fulltext = {}
    uses_literature = request.condition not in {"baseline_with_retrieval", "multi_stage_without_retrieval"}
    persistent_rag = bool(uses_literature and papers_override is None and execution and settings.database_url and settings.rag_enabled)
    if not uses_literature:
        papers = []
        retrieval_snapshot_id = None
        embedding_analysis["retrieval_mode"] = f"disabled_for_{request.condition}"
        print(f"[pipeline] literature search skipped for condition={request.condition}", flush=True)
    elif papers_override is not None:
        papers = papers_override
        retrieval_snapshot_id = retrieval_snapshot_id_override
        print(f"[pipeline] reusing retrieval snapshot: {retrieval_snapshot_id}", flush=True)
    elif persistent_rag:
        from app.rag import retrieve_checkpointed
        llm.cache_embeddings = True
        retrieved = await retrieve_checkpointed(llm, request)
        papers = [Paper.model_validate(p) for p in retrieved["papers"]]
        retrieval_snapshot_id = retrieved["snapshot_id"]
        retrieval_query = retrieved["query"]
        embedding_analysis["retrieval_database"] = retrieved["metadata"]
        fulltext = retrieved["metadata"].get("fulltext", {})
        embedding_analysis["retrieval_sources"] = retrieved["metadata"].get("sources", {})
        embedding_analysis["retrieval_followup"] = {"skipped": "immutable_snapshot", "resolved": False}
    else:
        print("[pipeline] searching literature sources", flush=True)
        retrieval_query = await english_query(llm, retrieval_query)
        papers, source_status = await retrieve_for_run(retrieval_query, request.max_papers, "initial_retrieval")
        embedding_analysis["retrieval_sources"] = source_status
        retrieval_snapshot_id = None
    if uses_literature and not fixed_paper_order and not persistent_rag:
        embedding_analysis["retrieval_candidates"] = [paper.model_dump(mode="json") for paper in papers]
        papers, rerank_scores = await rerank_papers_by_query(llm, retrieval_query, papers)
        embedding_analysis["retrieval_reranking"] = rerank_scores
    evidence_notes = await generate_evidence_notes(llm, request.topic, papers)
    if uses_literature and papers_override is None and not persistent_rag:
        if llm.enabled and sum(note.paper_id is not None for note in evidence_notes) < min(request.max_papers, 2):
            papers, evidence_notes, followup = await supplement_evidence(
                llm, request.topic, retrieval_query, request.max_papers, papers, evidence_notes,
            )
            embedding_analysis["retrieval_followup"] = followup
    print(f"[pipeline] literature search returned {len(papers)} paper(s)", flush=True)
    literature_themes = [] if not uses_literature else await cluster_literature(llm, papers)
    evidence_notes_context = format_evidence_notes(evidence_notes)
    from app.fulltext import context as fulltext_context
    evidence_notes_context = "\n\n".join(part for part in [evidence_notes_context, fulltext_context(fulltext)] if part)
    themes_context = format_literature_themes(literature_themes)
    retrieval_context = (
        "\n\n".join(part for part in [themes_context, evidence_notes_context] if part)
    )
    context = (
        ""
        if request.condition in {"baseline_with_retrieval", "multi_stage_without_retrieval"}
        else retrieval_context
    )
    context = add_prompt_profile_guidance(context, request.prompt_profile, request.attention_guidance)
    if uses_literature:
        context += (
            "\nLimit factual claims about published work to available evidence. "
            "Treat gaps outside the retrieved evidence as hypotheses to verify."
        )
    group_selection = None
    draft_proposal = None
    proposal_critique = None
    proposal_logic_graph = None
    fallback_reason = None
    judgement_light = request.pipeline_mode == "judgement_light"

    try:
        baseline = None
        if request.condition == "baseline_with_retrieval":
            baseline = await run_baseline(llm, request.topic, context)
            stage_data = {
                "summary": None,
                "literature_tension_graph": None,
                "scholarly_positioning": None,
                "domain_router": None,
                "research_scope": None,
                "concept_definition": None,
                "technical_feasibility": None,
                "gap": None,
                "question": None,
                "research_problem_validity_check": None,
                "research_problem_blueprint": None,
                "blueprint_compliance_check": None,
                "theoretical_mechanism": None,
                "hypothesis": None,
                "operationalization_causal_check": None,
                "methodology": None,
                "novelty_contribution": None,
                "contribution_type_router": None,
                "phd_contribution_design": None,
                "pre_proposal_critique": None,
                "failure_analysis": None,
                "bad_proposal_pattern_detector": None,
                "evidence_claim_alignment": None,
                "proposal": baseline.proposal or "",
            }
            evaluation = await run_evaluation(llm, request.topic, context, stage_data)
            baseline.evaluation = evaluation
        elif request.condition == "multi_stage_group_selection":
            stage_data, group_selection = await run_group_selection_stages(
                llm, request.topic, context, papers, pipeline_mode=request.pipeline_mode
            )
            embedding_analysis["group_selection"] = group_selection
            draft_proposal = stage_data["proposal"]
            if not judgement_light:
                stage_data, proposal_critique = await run_proposal_refinement(
                    llm, request.topic, context, stage_data, evidence_notes_context
                )
            if should_run_target_revision(request):
                stage_data = await run_target_85_revision(
                    llm, request.topic, context, stage_data, evidence_notes_context
                )
            proposal_logic_graph = await run_logic_graph_check(llm, request.topic, context, stage_data)
            evaluation = await run_evaluation(llm, request.topic, context, stage_data)
        else:
            stage_data, stage_embedding_analysis = await run_llm_stages(
                llm, request.topic, context, papers, pipeline_mode=request.pipeline_mode
            )
            embedding_analysis.update(stage_embedding_analysis)
            if request.condition in {"multi_stage_with_retrieval", "multi_stage_without_retrieval", "main_comparison"}:
                draft_proposal = stage_data["proposal"]
                if not judgement_light:
                    stage_data, proposal_critique = await run_proposal_refinement(
                        llm, request.topic, context, stage_data, evidence_notes_context
                    )
                if should_run_target_revision(request):
                    stage_data = await run_target_85_revision(
                        llm, request.topic, context, stage_data, evidence_notes_context
                    )
            if request.condition != "baseline_with_retrieval":
                proposal_logic_graph = await run_logic_graph_check(llm, request.topic, context, stage_data)
            evaluation = await run_evaluation(llm, request.topic, context, stage_data)
        if request.condition == "main_comparison":
            baseline = await run_baseline(llm, request.topic, context)
        print("[pipeline] completed with LLM output", flush=True)
    except Exception as exc:
        if execution:
            # Durable tasks deliver saved artifacts through the owner-scoped endpoint.
            # Keep the original failure and avoid replacing a real draft with demo text.
            raise
        fallback_reason = f"{type(exc).__name__}: {exc}"
        print(f"[pipeline] falling back because: {fallback_reason}", flush=True)
        baseline = None
        evaluation = fallback_evaluation()
        if request.condition == "baseline_with_retrieval":
            baseline = BaselineResult(
                proposal=(
                    "Single-prompt baseline fallback: generate the full research proposal directly from the topic "
                    "without explicit literature summary, gap, question, hypothesis, and methodology stages."
                ),
                evaluation=evaluation,
            )
            stage_data = {
                "summary": None,
                "literature_tension_graph": None,
                "scholarly_positioning": None,
                "domain_router": None,
                "research_scope": None,
                "concept_definition": None,
                "technical_feasibility": None,
                "gap": None,
                "question": None,
                "research_problem_validity_check": None,
                "research_problem_blueprint": None,
                "blueprint_compliance_check": None,
                "theoretical_mechanism": None,
                "hypothesis": None,
                "operationalization_causal_check": None,
                "methodology": None,
                "novelty_contribution": None,
                "contribution_type_router": None,
                "phd_contribution_design": None,
                "pre_proposal_critique": None,
                "failure_analysis": None,
                "bad_proposal_pattern_detector": None,
                "evidence_claim_alignment": None,
                "proposal": baseline.proposal,
            }
        else:
            stage_data = fallback_stage_outputs(request.topic)
            draft_proposal = stage_data.get("proposal")
            if request.condition == "multi_stage_group_selection":
                group_selection = fallback_group_selection(stage_data)
            if request.condition == "main_comparison":
                baseline = BaselineResult(
                    proposal=(
                        "Single-prompt baseline fallback: generate the full research proposal directly from the topic "
                        "without explicit literature summary, gap, question, hypothesis, and methodology stages."
                    ),
                    evaluation=Evaluation(
                        clarity=3,
                        logic=3,
                        novelty=3,
                        feasibility=4,
                        literature_alignment=2,
                        comments="Baseline fallback is usable for comparison but less literature-grounded.",
                    ),
                )

    audited_claims: list[AuditedClaim] = []
    claim_audit_status = None
    if uses_literature and llm.enabled and not fallback_reason and stage_data.get("proposal"):
        audit = await audit_claims(llm, stage_data["proposal"], evidence_notes_context, papers,
                                  **({"fulltext_chunks": fulltext["selected_chunks"]} if fulltext.get("selected_chunks") else {}))
        audited_claims = audit or []
        claim_audit_status = "completed" if audit is not None else "unavailable"
        if papers_override is None and "retrieval_followup" not in embedding_analysis:
            pending = [item.claim for item in audited_claims if item.verdict == "insufficient"]
            if pending:
                additions, notes, detail = await supplement_claim(
                    llm, request.topic, retrieval_query, papers, pending[0],
                )
                embedding_analysis["retrieval_followup"] = detail
                if notes:
                    papers = [*papers, *additions]
                    evidence_notes = [*evidence_notes, *notes]
                    checked = await audit_claims(
                        llm, stage_data["proposal"], format_evidence_notes(evidence_notes), papers,
                        only_claims=pending,
                    )
                    resolved = {item.claim: item for item in checked or [] if item.verdict in ("supported", "contradicted")}
                    audited_claims = [resolved.get(item.claim, item) for item in audited_claims]
                    detail["resolved"] = pending[0] in resolved and resolved[pending[0]].verdict == "supported"

    if uses_literature and papers_override is None:
        retrieval_snapshot_id = retrieval_snapshot_id or (
            f"job-{run_id}" if execution else save_retrieval_snapshot(
                request.topic, request.max_papers, papers, retrieval_query, embedding_analysis
            )
        )

    metrics = RunMetrics(
        condition=request.condition,
        model=request.generation_model,
        temperature=request.temperature,
        retrieval_query=retrieval_query,
        retrieval_snapshot_id=retrieval_snapshot_id,
        latency_ms=round((perf_counter() - started_at) * 1000),
        prompt_tokens=llm.prompt_tokens or None,
        completion_tokens=llm.completion_tokens or None,
        total_tokens=llm.total_tokens or None,
        json_valid=all(call.error_type not in {"JSONDecodeError", "ModelResponseFormatError"} for call in llm.calls),
        required_field_completeness=calculate_field_completeness(stage_data, evaluation, baseline),
        failed_requests=sum(call.error_type is not None for call in llm.calls),
        retry_count=sum(call.retry_count or 0 for call in llm.calls),
        fallback_reason=fallback_reason,
        llm_calls=llm.calls,
    )
    result = ResearchResult(
        execution_config={
            **request.model_dump(include={"generation_model", "embedding_model", "reviewer_model", "temperature", "output_language"}),
            "reviewer_temperature": 0.3, "original_topic": request.topic, "retrieval_query": retrieval_query,
            "generation_temperature_applied": bool(temperature_parameter(request.generation_model, request.temperature)),
            "reviewer_temperature_applied": bool(temperature_parameter(request.reviewer_model, 0.3)),
            "model_routes": {
                role: {key: value for key, value in connection_for(model, kind).items() if key in {"provider", "api_model"}}
                for role, model, kind in (
                    ("generation", request.generation_model, "chat"), ("reviewer", request.reviewer_model, "chat"),
                    ("embedding", request.embedding_model, "embedding"),
                )
            },
            "actual_output_language": ("zh" if contains_chinese(request.topic) else "en") if request.output_language == "auto" else request.output_language,
        },
        run_id=run_id,
        experiment_id=request.experiment_id,
        run_index=request.run_index,
        topic=request.topic,
        condition=request.condition,
        retrieval_query=retrieval_query,
        retrieval_snapshot_id=retrieval_snapshot_id,
        papers=papers,
        literature_themes=literature_themes,
        evidence_notes=evidence_notes,
        claim_evidence=legacy_claim_evidence(audited_claims),
        claim_audit_status=claim_audit_status,
        claim_ledger=build_claim_ledger(
            stage_data["proposal"], papers, audited_claims, claim_audit_status, retrieval_snapshot_id,
        ) if claim_audit_status else None,
        summary=stage_data.get("summary"),
        literature_tension_graph=stage_data.get("literature_tension_graph"),
        scholarly_positioning=stage_data.get("scholarly_positioning"),
        domain_router=stage_data.get("domain_router"),
        research_scope=stage_data.get("research_scope"),
        concept_definition=stage_data.get("concept_definition"),
        technical_feasibility=stage_data.get("technical_feasibility"),
        gap=stage_data.get("gap"),
        question=stage_data.get("question"),
        research_problem_validity_check=stage_data.get("research_problem_validity_check"),
        research_problem_blueprint=stage_data.get("research_problem_blueprint"),
        blueprint_compliance_check=stage_data.get("blueprint_compliance_check"),
        theoretical_mechanism=stage_data.get("theoretical_mechanism"),
        hypothesis=stage_data.get("hypothesis"),
        operationalization_causal_check=stage_data.get("operationalization_causal_check"),
        methodology=stage_data.get("methodology"),
        novelty_contribution=stage_data.get("novelty_contribution"),
        contribution_type_router=stage_data.get("contribution_type_router"),
        phd_contribution_design=stage_data.get("phd_contribution_design"),
        pre_proposal_critique=stage_data.get("pre_proposal_critique"),
        failure_analysis=stage_data.get("failure_analysis"),
        bad_proposal_pattern_detector=stage_data.get("bad_proposal_pattern_detector"),
        evidence_claim_alignment=stage_data.get("evidence_claim_alignment"),
        proposal_logic_graph=proposal_logic_graph,
        proposal=stage_data.get("proposal") or "",
        draft_proposal=draft_proposal,
        proposal_critique=proposal_critique,
        evaluation=evaluation,
        baseline=baseline,
        group_selection=group_selection,
        embedding_analysis=embedding_analysis,
        metrics=metrics,
    )
    if not execution:
        run_path = save_run(request.topic, result, run_id=run_id)
        print(f"[pipeline] saved run: {run_path}", flush=True)
    return result


async def retrieve_for_run(query: str, limit: int, stage: str) -> tuple[list[Paper], dict]:
    execution = current_execution.get()

    async def retrieve() -> dict:
        diagnostics: dict = {}
        papers = await search_literature(query, limit, diagnostics=diagnostics)
        return {"papers": [paper.model_dump(mode="json") for paper in papers], "sources": diagnostics}

    payload = await execution.step(stage, [query, limit], retrieve) if execution else await retrieve()
    return [Paper.model_validate(paper) for paper in payload["papers"]], payload["sources"]


async def supplement_evidence(
    llm: LLMClient, topic: str, query: str, limit: int, papers: list[Paper], notes: list[EvidenceNote],
) -> tuple[list[Paper], list[EvidenceNote], dict]:
    if not papers or all(paper.source == "Local fallback" for paper in papers):
        reason = "retrieval_empty_or_unavailable"
    elif all(paper.evidence_scope == "metadata_only" for paper in papers):
        reason = "source_abstracts_missing"
    else:
        reason = "insufficient_bound_evidence"
    followup_query = await targeted_query(llm, topic, query, papers)
    retrieved, source_status = await retrieve_for_run(followup_query, limit, "targeted_retrieval")
    bound_ids = {note.paper_id for note in notes if note.paper_id}
    grounded = [paper for index, paper in enumerate(papers, start=1) if f"P{index}" in bound_ids]
    seen: set[str] = set()
    candidates: list[Paper] = []
    for paper in [*grounded, *retrieved, *papers]:
        if paper.evidence_scope == "abstract":
            add_unique_paper(candidates, seen, paper)
    candidates = candidates[:limit]
    details = {
        "reason": reason, "query": followup_query, "candidates": [paper.model_dump(mode="json") for paper in retrieved],
        "sources": source_status,
        "resolved": False,
    }
    if candidates and candidates != papers:
        candidate_notes = await generate_evidence_notes(llm, topic, candidates)
        if sum(note.paper_id is not None for note in candidate_notes) > len(bound_ids):
            details["resolved"] = True
            return candidates, candidate_notes, details
    return papers, notes, details


async def targeted_query(llm: LLMClient, topic: str, query: str, papers: list[Paper], claim: str = "") -> str:
    default_query = (
        f"{query[:220]} {claim[:200]}" if claim else f"{query[:440]} systematic review empirical evaluation"
    )
    try:
        response = await llm.complete_json(
            SYSTEM_PROMPT,
            "Write a single literature search query for published studies with empirical findings "
            "or evaluation baselines for this research topic. Focus on a concrete gap in the "
            "available titles and abstracts. Return JSON with a single string key query.\n"
            f"Topic: {topic}\nRetrieved titles: {[paper.title for paper in papers]}"
            f"\nUnverified claim to find supporting or conflicting evidence for: {claim}",
            stage="targeted_retrieval_query",
        )
        proposed = response.get("query")
        if (
            isinstance(proposed, str)
            and 3 <= len(proposed.strip()) <= 500
            and clean_retrieval_query(proposed).casefold() != clean_retrieval_query(query).casefold()
        ):
            return await english_query(llm, proposed.strip())
    except Exception:
        pass
    return await english_query(llm, default_query)


async def supplement_claim(
    llm: LLMClient, topic: str, query: str, papers: list[Paper], claim: str,
) -> tuple[list[Paper], list[EvidenceNote], dict]:
    detail: dict = {"reason": "unverified_key_claim", "claim": claim, "resolved": False}
    limit = min(2, 10 - len(papers))
    if limit <= 0:
        return [], [], {**detail, "skipped": "paper_limit"}
    followup = await targeted_query(llm, topic, query, papers, claim)
    retrieved, sources = await retrieve_for_run(followup, limit, "targeted_retrieval")
    detail.update(query=followup, sources=sources, candidates=[paper.model_dump(mode="json") for paper in retrieved])
    seen: set[str] = set()
    existing: list[Paper] = []
    for paper in papers:
        add_unique_paper(existing, seen, paper)
    additions: list[Paper] = []
    for paper in retrieved:
        if paper.evidence_scope == "abstract":
            add_unique_paper(additions, seen, paper)
    additions = additions[:limit]
    notes = await generate_evidence_notes(
        llm, f"{topic}\nLook for evidence concerning this unverified claim: {claim}",
        additions, first_paper_index=len(papers) + 1,
    )
    return additions, [note for note in notes if note.paper_id], detail


async def audit_claims(
    llm: LLMClient, proposal: str, evidence_context: str, papers: list[Paper],
    *, only_claims: list[str] | None = None,
    fulltext_chunks: list[dict] | None = None,
    read_abstract_ids: set[str] | None = None,
    reviewer: bool = False,
    prioritize_quantitative: bool = False,
) -> list[AuditedClaim] | None:
    try:
        response = await llm.complete_json(
            SYSTEM_PROMPT,
            load_prompt("claim_evidence.txt").format(proposal=proposal, evidence_context=evidence_context)
            + (f"\nOnly review these exact claims: {json.dumps(only_claims)}" if only_claims else "")
            + ("\nPrioritize central source-attributed effect sizes, confidence intervals and outcomes. "
               "Audit each effect size and its named outcome as its own claim. "
               "Check the outcome-to-number mapping against body results or tables. "
               "Label numerical effects supported only by abstracts as insufficient. "
               "When the supplied body results contradict the abstract, use the body results." if prioritize_quantitative else ""),
            stage="claim_evidence",
            **({"reviewer": True} if reviewer else {}),
        )
    except Exception as exc:
        print(f"[pipeline] claim audit unavailable: {type(exc).__name__}", flush=True)
        return None
    items = response.get("claims") if isinstance(response, dict) else None
    if not isinstance(items, list):
        return None
    papers_by_id = {f"P{index}": paper for index, paper in enumerate(papers, start=1)}
    result: list[AuditedClaim] = []
    seen = set()
    for item in items[:5]:
        if not isinstance(item, dict):
            continue
        claim = str(item.get("claim") or "").strip()
        if not claim or claim not in proposal or claim in seen or (only_claims and claim not in only_claims):
            continue
        seen.add(claim)
        claim_type = item.get("claim_type", "literature_fact")
        if claim_type in ("hypothesis", "proposed_design"):
            if not only_claims:
                result.append(AuditedClaim(claim=claim, claim_type=claim_type, verdict="not_applicable",
                                           status="needs_verification"))
            continue
        if claim_type not in ("literature_fact", "inference"):
            continue
        verdict = item.get("verdict")
        if "verdict" not in item and item.get("supported") is True:
            verdict = "supported"
        assessed = verdict in ("supported", "contradicted")
        status = "supported" if verdict == "supported" else "needs_verification"
        paper_id = str(item.get("paper_id") or "").strip().upper()
        paper = papers_by_id.get(paper_id)
        excerpt = str(item.get("excerpt") or "").strip()
        chunk_id = item.get("chunk_id")
        chunk = next((row for row in fulltext_chunks or [] if row["id"] == chunk_id and row["paper_id"] == paper_id), None)
        chunk_start = chunk["text"].find(excerpt) if chunk and excerpt else -1
        if assessed and paper and chunk_start >= 0 and chunk.get("kind") != "figure_ocr":
            from app.evidence_chunks import quote_spans
            locations=quote_spans(chunk,chunk_start,chunk_start+len(excerpt))
            result.append(AuditedClaim(claim=claim, claim_type=claim_type, verdict=verdict,
                status=status, paper_id=paper_id, excerpt=excerpt,
                source_located=True, quote_matched=True, semantic_reviewed=True, semantic_support=verdict == "supported",
                evidence_scope="fulltext", fulltext_chunk_id=chunk["id"], page=locations[0]['page'] if locations else chunk['page'],
                page_end=locations[-1]['page'] if locations else chunk.get('page_end',chunk['page']),
                source_spans=locations,
                source_start=chunk["start"] + chunk_start, source_end=chunk["start"] + chunk_start + len(excerpt)))
            continue
        abstract_available = (
            paper is not None and paper.evidence_scope == "abstract"
            and (read_abstract_ids is None or paper_id in read_abstract_ids)
        )
        start = paper.abstract.find(excerpt) if abstract_available and excerpt and not chunk_id else -1
        if assessed and start >= 0:
            result.append(AuditedClaim(
                claim=claim, claim_type=claim_type, verdict=verdict, status=status, paper_id=paper_id, excerpt=excerpt,
                source_located=True, quote_matched=True, semantic_reviewed=True, semantic_support=verdict == "supported",
                abstract_start=start, abstract_end=start + len(excerpt),
            ))
        else:
            result.append(AuditedClaim(claim=claim, claim_type=claim_type, verdict="insufficient",
                status="needs_verification", paper_id=paper_id if abstract_available or chunk else None,
                source_located=bool(abstract_available or chunk), quote_matched=chunk_start >= 0 or start >= 0,
                semantic_reviewed=True, semantic_support=verdict == "supported" if assessed else (
                    item.get("supported") if isinstance(item.get("supported"), bool) else None)))
    return result if result or not items else None


async def run_llm_stages(
    llm: LLMClient,
    topic: str,
    papers_context: str,
    papers: list[Paper],
    *,
    pipeline_mode: str = "full",
    capture_review: Callable[[str, str], Awaitable[str]] | None = None,
) -> tuple[dict[str, str], dict[str, Any]]:
    embedding_analysis: dict[str, Any] = {}
    use_retrieval_evidence = bool(papers_context.strip())
    summary = await run_text_stage(llm, "literature_summary.txt", topic, papers_context, {}, "summary")
    scholarly_positioning = await run_text_stage(
        llm,
        "scholarly_positioning.txt",
        topic,
        papers_context,
        {"summary": summary},
        "scholarly_positioning",
    )
    literature_tension_graph = await run_text_stage(
        llm,
        "literature_tension_graph.txt",
        topic,
        papers_context,
        {
            "summary": summary,
            "scholarly_positioning": scholarly_positioning,
        },
        "literature_tension_graph",
    )
    domain_router = await run_text_stage(
        llm,
        "domain_router.txt",
        topic,
        papers_context,
        {
            "summary": summary,
            "scholarly_positioning": scholarly_positioning,
            "literature_tension_graph": literature_tension_graph,
        },
        "domain_router",
    )
    research_scope = await run_text_stage(
        llm,
        "research_scope.txt",
        topic,
        papers_context,
        {
            "summary": summary,
            "scholarly_positioning": scholarly_positioning,
            "literature_tension_graph": literature_tension_graph,
            "domain_router": domain_router,
        },
        "research_scope",
    )
    gap_data = await run_json_stage(
        llm,
        "research_gap.txt",
        topic,
        papers_context,
        {
            "summary": summary,
            "scholarly_positioning": scholarly_positioning,
            "literature_tension_graph": literature_tension_graph,
            "domain_router": domain_router,
            "research_scope": research_scope,
        },
        "gap",
    )
    gap = gap_data["gap"]
    concept_definition = await run_text_stage(
        llm,
        "concept_definition.txt",
        topic,
        grounded_context if "grounded_context" in locals() else papers_context,
        {
            "domain_router": domain_router,
            "research_scope": research_scope,
            "gap": gap,
        },
        "concept_definition",
    )
    technical_feasibility = await run_text_stage(
        llm,
        "technical_feasibility.txt",
        topic,
        grounded_context if "grounded_context" in locals() else papers_context,
        {
            "domain_router": domain_router,
            "concept_definition": concept_definition,
            "research_scope": research_scope,
            "gap": gap,
        },
        "technical_feasibility",
    )
    gap_data["supporting_paper_ids"] = validate_paper_ids(gap_data.get("supporting_paper_ids"), papers)
    gap_evidence = (
        await analyze_text_against_papers(llm, "research gap", gap, papers)
        if use_retrieval_evidence
        else None
    )
    if gap_evidence:
        embedding_analysis["gap_validation"] = gap_evidence
    evidence_context = format_embedding_evidence(gap_evidence)
    grounded_context = "\n\n".join(part for part in [papers_context, evidence_context] if part)
    question = await run_text_stage(
        llm,
        "research_question.txt",
        topic,
        grounded_context,
        {
            "summary": summary,
            "literature_tension_graph": literature_tension_graph,
            "scholarly_positioning": scholarly_positioning,
            "domain_router": domain_router,
            "research_scope": research_scope,
            "concept_definition": concept_definition,
            "technical_feasibility": technical_feasibility,
            "gap": gap,
        },
        "question",
    )
    research_problem_validity_check = await run_text_stage(
        llm,
        "research_problem_validity_check.txt",
        topic,
        grounded_context,
        {
            "summary": summary,
            "scholarly_positioning": scholarly_positioning,
            "literature_tension_graph": literature_tension_graph,
            "domain_router": domain_router,
            "research_scope": research_scope,
            "concept_definition": concept_definition,
            "technical_feasibility": technical_feasibility,
            "gap": gap,
            "question": question,
        },
        "research_problem_validity_check",
    )
    theoretical_mechanism = await run_text_stage(
        llm,
        "theoretical_mechanism.txt",
        topic,
        grounded_context,
        {
            "summary": summary,
            "scholarly_positioning": scholarly_positioning,
            "domain_router": domain_router,
            "research_scope": research_scope,
            "concept_definition": concept_definition,
            "technical_feasibility": technical_feasibility,
            "gap": gap,
            "question": question,
            "research_problem_validity_check": research_problem_validity_check,
        },
        "theoretical_mechanism",
    )
    hypothesis = await run_text_stage(
        llm,
        "hypothesis.txt",
        topic,
        grounded_context,
        {
            "summary": summary,
            "scholarly_positioning": scholarly_positioning,
            "domain_router": domain_router,
            "research_scope": research_scope,
            "concept_definition": concept_definition,
            "technical_feasibility": technical_feasibility,
            "gap": gap,
            "question": question,
            "theoretical_mechanism": theoretical_mechanism,
        },
        "hypothesis",
    )
    operationalization_causal_check = await run_text_stage(
        llm,
        "operationalization_causal_check.txt",
        topic,
        grounded_context,
        {
            "summary": summary,
            "scholarly_positioning": scholarly_positioning,
            "domain_router": domain_router,
            "research_scope": research_scope,
            "concept_definition": concept_definition,
            "technical_feasibility": technical_feasibility,
            "gap": gap,
            "question": question,
            "theoretical_mechanism": theoretical_mechanism,
            "hypothesis": hypothesis,
        },
        "operationalization_causal_check",
    )
    methodology_data = await run_json_stage(
        llm,
        "methodology.txt",
        topic,
        grounded_context,
        {
            "summary": summary,
            "scholarly_positioning": scholarly_positioning,
            "domain_router": domain_router,
            "research_scope": research_scope,
            "concept_definition": concept_definition,
            "technical_feasibility": technical_feasibility,
            "gap": gap,
            "question": question,
            "theoretical_mechanism": theoretical_mechanism,
            "hypothesis": hypothesis,
            "operationalization_causal_check": operationalization_causal_check,
        },
        "methodology",
    )
    methodology = methodology_data["methodology"]
    methodology_data["methodology_supporting_paper_ids"] = validate_paper_ids(
        methodology_data.get("methodology_supporting_paper_ids"),
        papers,
    )
    methodology_evidence = (
        await analyze_text_against_papers(llm, "methodology", methodology, papers)
        if use_retrieval_evidence
        else None
    )
    if methodology_evidence:
        embedding_analysis["methodology_citation_support"] = methodology_evidence
    novelty_contribution = await run_text_stage(
        llm,
        "novelty_contribution.txt",
        topic,
        grounded_context,
        {
            "research_scope": research_scope,
            "domain_router": domain_router,
            "concept_definition": concept_definition,
            "technical_feasibility": technical_feasibility,
            "scholarly_positioning": scholarly_positioning,
            "gap": gap,
            "theoretical_mechanism": theoretical_mechanism,
            "methodology": methodology,
        },
        "novelty_contribution",
    )
    contribution_type_router = await run_text_stage(
        llm,
        "contribution_type_router.txt",
        topic,
        grounded_context,
        {
            "summary": summary,
            "scholarly_positioning": scholarly_positioning,
            "literature_tension_graph": literature_tension_graph,
            "domain_router": domain_router,
            "research_scope": research_scope,
            "gap": gap,
            "question": question,
            "research_problem_validity_check": research_problem_validity_check,
            "theoretical_mechanism": theoretical_mechanism,
            "hypothesis": hypothesis,
            "methodology": methodology,
            "novelty_contribution": novelty_contribution,
        },
        "contribution_type_router",
    )
    phd_contribution_design = await run_text_stage(
        llm,
        "phd_contribution_design.txt",
        topic,
        grounded_context,
        {
            "summary": summary,
            "scholarly_positioning": scholarly_positioning,
            "domain_router": domain_router,
            "research_scope": research_scope,
            "concept_definition": concept_definition,
            "technical_feasibility": technical_feasibility,
            "gap": gap,
            "question": question,
            "theoretical_mechanism": theoretical_mechanism,
            "hypothesis": hypothesis,
            "operationalization_causal_check": operationalization_causal_check,
            "methodology": methodology,
            "novelty_contribution": novelty_contribution,
            "contribution_type_router": contribution_type_router,
        },
        "phd_contribution_design",
    )
    research_problem_blueprint = await run_blueprint_stage(
        llm,
        topic,
        grounded_context,
        {
            "literature_tension_graph": literature_tension_graph,
            "research_problem_validity_check": research_problem_validity_check,
            "contribution_type_router": contribution_type_router,
            "gap": gap,
            "question": question,
            "theoretical_mechanism": theoretical_mechanism,
            "hypothesis": hypothesis,
            "methodology": methodology,
            "phd_contribution_design": phd_contribution_design,
        },
    )
    if pipeline_mode == "judgement_light":
        pre_proposal_critique = "Skipped in judgement_light mode; the proposal is constrained by research_problem_blueprint."
    else:
        pre_proposal_critique = await run_text_stage(
            llm,
            "pre_proposal_critique.txt",
            topic,
            grounded_context,
            {
                "summary": summary,
                "scholarly_positioning": scholarly_positioning,
                "domain_router": domain_router,
                "research_scope": research_scope,
                "concept_definition": concept_definition,
                "technical_feasibility": technical_feasibility,
                "gap": gap,
                "question": question,
                "theoretical_mechanism": theoretical_mechanism,
                "hypothesis": hypothesis,
                "operationalization_causal_check": operationalization_causal_check,
                "methodology": methodology,
                "novelty_contribution": novelty_contribution,
                "contribution_type_router": contribution_type_router,
                "phd_contribution_design": phd_contribution_design,
            },
            "pre_proposal_critique",
        )
    failure_analysis = await run_text_stage(
        llm,
        "failure_analysis.txt",
        topic,
        grounded_context,
        {
            "summary": summary,
            "scholarly_positioning": scholarly_positioning,
            "domain_router": domain_router,
            "research_scope": research_scope,
            "concept_definition": concept_definition,
            "technical_feasibility": technical_feasibility,
            "gap": gap,
            "supporting_paper_ids": ", ".join(gap_data.get("supporting_paper_ids") or []),
            "evidence_reasoning": str(gap_data.get("evidence_reasoning") or ""),
            "question": question,
            "research_problem_validity_check": research_problem_validity_check,
            "theoretical_mechanism": theoretical_mechanism,
            "hypothesis": hypothesis,
            "operationalization_causal_check": operationalization_causal_check,
            "methodology": methodology,
            "phd_contribution_design": phd_contribution_design,
            "pre_proposal_critique": pre_proposal_critique,
            "research_problem_blueprint": format_blueprint(research_problem_blueprint),
        },
        "failure_analysis",
    )
    proposal_evidence_context = "\n\n".join(
        part for part in [grounded_context, format_embedding_evidence(methodology_evidence)] if part
    )
    proposal = await run_text_stage(
        llm,
        "proposal.txt",
        topic,
        proposal_evidence_context,
        {
            "summary": summary,
            "literature_tension_graph": literature_tension_graph,
            "scholarly_positioning": scholarly_positioning,
            "domain_router": domain_router,
            "research_scope": research_scope,
            "concept_definition": concept_definition,
            "technical_feasibility": technical_feasibility,
            "gap": gap,
            "supporting_paper_ids": ", ".join(gap_data.get("supporting_paper_ids") or []),
            "evidence_reasoning": str(gap_data.get("evidence_reasoning") or ""),
            "question": question,
            "research_problem_validity_check": research_problem_validity_check,
            "theoretical_mechanism": theoretical_mechanism,
            "hypothesis": hypothesis,
            "operationalization_causal_check": operationalization_causal_check,
            "methodology": methodology,
            "methodology_supporting_paper_ids": ", ".join(methodology_data.get("methodology_supporting_paper_ids") or []),
            "baseline_reasoning": str(methodology_data.get("baseline_reasoning") or ""),
            "failure_analysis": failure_analysis,
            "novelty_contribution": novelty_contribution,
            "contribution_type_router": contribution_type_router,
            "phd_contribution_design": phd_contribution_design,
            "pre_proposal_critique": pre_proposal_critique,
            "research_problem_blueprint": format_blueprint(research_problem_blueprint),
        },
        "proposal",
    )
    blueprint_compliance_check = (
        await run_blueprint_compliance_check(
            llm,
            topic,
            research_problem_blueprint,
            proposal,
        )
        if pipeline_mode == "judgement_light"
        else None
    )
    async def review(prompt_name: str, inputs: dict[str, str], key: str) -> str:
        if capture_review is not None:
            prompt = load_prompt(prompt_name).format(topic=topic, papers_context=proposal_evidence_context, **inputs)
            return await capture_review(key, prompt)
        return await run_text_stage(
            llm,
            prompt_name,
            topic,
            proposal_evidence_context,
            inputs,
            key,
        )

    if pipeline_mode == "judgement_light":
        bad_proposal_pattern_detector = "Skipped in judgement_light mode."
        evidence_claim_alignment = "Skipped in judgement_light mode."
    else:
        bad_proposal_pattern_detector = await review(
            "bad_proposal_pattern_detector.txt",
            {
                "literature_tension_graph": literature_tension_graph,
                "research_problem_validity_check": research_problem_validity_check,
                "contribution_type_router": contribution_type_router,
                "phd_contribution_design": phd_contribution_design,
                "pre_proposal_critique": pre_proposal_critique,
                "proposal": proposal,
            },
            "bad_proposal_pattern_detector",
        )
        evidence_claim_alignment = await review(
            "evidence_claim_alignment.txt",
            {
                "supporting_paper_ids": ", ".join(gap_data.get("supporting_paper_ids") or []),
                "evidence_reasoning": str(gap_data.get("evidence_reasoning") or ""),
                "methodology_supporting_paper_ids": ", ".join(
                    methodology_data.get("methodology_supporting_paper_ids") or []
                ),
                "baseline_reasoning": str(methodology_data.get("baseline_reasoning") or ""),
                "literature_tension_graph": literature_tension_graph,
                "gap": gap,
                "question": question,
                "research_problem_validity_check": research_problem_validity_check,
                "contribution_type_router": contribution_type_router,
                "phd_contribution_design": phd_contribution_design,
                "proposal": proposal,
            },
            "evidence_claim_alignment",
        )
    return (
        {
            "summary": summary,
            "literature_tension_graph": literature_tension_graph,
            "scholarly_positioning": scholarly_positioning,
            "domain_router": domain_router,
            "research_scope": research_scope,
            "concept_definition": concept_definition,
            "technical_feasibility": technical_feasibility,
            "gap": gap,
            "supporting_paper_ids": ", ".join(gap_data.get("supporting_paper_ids") or []),
            "evidence_reasoning": str(gap_data.get("evidence_reasoning") or ""),
            "question": question,
            "research_problem_validity_check": research_problem_validity_check,
            "theoretical_mechanism": theoretical_mechanism,
            "hypothesis": hypothesis,
            "operationalization_causal_check": operationalization_causal_check,
            "methodology": methodology,
            "methodology_supporting_paper_ids": ", ".join(methodology_data.get("methodology_supporting_paper_ids") or []),
            "baseline_reasoning": str(methodology_data.get("baseline_reasoning") or ""),
            "novelty_contribution": novelty_contribution,
            "contribution_type_router": contribution_type_router,
            "phd_contribution_design": phd_contribution_design,
            "research_problem_blueprint": research_problem_blueprint,
            "blueprint_compliance_check": blueprint_compliance_check,
            "pre_proposal_critique": pre_proposal_critique,
            "failure_analysis": failure_analysis,
            "bad_proposal_pattern_detector": bad_proposal_pattern_detector,
            "evidence_claim_alignment": evidence_claim_alignment,
            "proposal": proposal,
        },
        embedding_analysis,
    )


async def run_group_selection_stages(
    llm: LLMClient,
    topic: str,
    papers_context: str,
    papers: list[Paper],
    *,
    pipeline_mode: str = "full",
) -> tuple[dict[str, str], dict[str, Any]]:
    summary = await run_text_stage(llm, "literature_summary.txt", topic, papers_context, {}, "summary")
    scholarly_positioning = await run_text_stage(
        llm,
        "scholarly_positioning.txt",
        topic,
        papers_context,
        {"summary": summary},
        "scholarly_positioning",
    )
    literature_tension_graph = await run_text_stage(
        llm,
        "literature_tension_graph.txt",
        topic,
        papers_context,
        {
            "summary": summary,
            "scholarly_positioning": scholarly_positioning,
        },
        "literature_tension_graph",
    )
    domain_router = await run_text_stage(
        llm,
        "domain_router.txt",
        topic,
        papers_context,
        {
            "summary": summary,
            "scholarly_positioning": scholarly_positioning,
            "literature_tension_graph": literature_tension_graph,
        },
        "domain_router",
    )
    research_scope = await run_text_stage(
        llm,
        "research_scope.txt",
        topic,
        papers_context,
        {
            "summary": summary,
            "scholarly_positioning": scholarly_positioning,
            "literature_tension_graph": literature_tension_graph,
            "domain_router": domain_router,
        },
        "research_scope",
    )
    gap_selection = await run_candidate_selection(
        llm,
        topic=topic,
        papers_context=papers_context,
        stage_name="gap",
        candidate_key="gap_candidates",
        criteria=["specificity", "literature_grounding", "novelty", "feasibility"],
        papers=papers,
        context={
            "summary": summary,
            "scholarly_positioning": scholarly_positioning,
            "literature_tension_graph": literature_tension_graph,
            "domain_router": domain_router,
            "research_scope": research_scope,
        },
    )
    gap = gap_selection["selected_text"]
    gap_supporting_paper_ids = validate_paper_ids(selected_candidate_paper_ids(gap_selection), papers)
    gap_evidence_reasoning = selected_candidate_reason(gap_selection)
    concept_definition = await run_text_stage(
        llm,
        "concept_definition.txt",
        topic,
        papers_context,
        {
            "domain_router": domain_router,
            "research_scope": research_scope,
            "gap": gap,
        },
        "concept_definition",
    )
    technical_feasibility = await run_text_stage(
        llm,
        "technical_feasibility.txt",
        topic,
        papers_context,
        {
            "domain_router": domain_router,
            "concept_definition": concept_definition,
            "research_scope": research_scope,
            "gap": gap,
        },
        "technical_feasibility",
    )

    question = await run_text_stage(
        llm,
        "research_question.txt",
        topic,
        papers_context,
        {
            "summary": summary,
            "literature_tension_graph": literature_tension_graph,
            "scholarly_positioning": scholarly_positioning,
            "domain_router": domain_router,
            "research_scope": research_scope,
            "concept_definition": concept_definition,
            "technical_feasibility": technical_feasibility,
            "gap": gap,
        },
        "question",
    )
    research_problem_validity_check = await run_text_stage(
        llm,
        "research_problem_validity_check.txt",
        topic,
        papers_context,
        {
            "summary": summary,
            "scholarly_positioning": scholarly_positioning,
            "literature_tension_graph": literature_tension_graph,
            "domain_router": domain_router,
            "research_scope": research_scope,
            "concept_definition": concept_definition,
            "technical_feasibility": technical_feasibility,
            "gap": gap,
            "question": question,
        },
        "research_problem_validity_check",
    )
    theoretical_mechanism = await run_text_stage(
        llm,
        "theoretical_mechanism.txt",
        topic,
        papers_context,
        {
            "summary": summary,
            "scholarly_positioning": scholarly_positioning,
            "domain_router": domain_router,
            "research_scope": research_scope,
            "concept_definition": concept_definition,
            "technical_feasibility": technical_feasibility,
            "gap": gap,
            "question": question,
            "research_problem_validity_check": research_problem_validity_check,
        },
        "theoretical_mechanism",
    )
    hypothesis_selection = await run_candidate_selection(
        llm,
        topic=topic,
        papers_context=papers_context,
        stage_name="hypothesis",
        candidate_key="hypothesis_candidates",
        criteria=["testability", "alignment_with_gap", "clarity", "methodological_implication"],
        papers=papers,
        context={
            "summary": summary,
            "scholarly_positioning": scholarly_positioning,
            "domain_router": domain_router,
            "research_scope": research_scope,
            "concept_definition": concept_definition,
            "technical_feasibility": technical_feasibility,
            "gap": gap,
            "question": question,
            "theoretical_mechanism": theoretical_mechanism,
        },
    )
    hypothesis = hypothesis_selection["selected_text"]
    operationalization_causal_check = await run_text_stage(
        llm,
        "operationalization_causal_check.txt",
        topic,
        papers_context,
        {
            "summary": summary,
            "scholarly_positioning": scholarly_positioning,
            "domain_router": domain_router,
            "research_scope": research_scope,
            "concept_definition": concept_definition,
            "technical_feasibility": technical_feasibility,
            "gap": gap,
            "question": question,
            "theoretical_mechanism": theoretical_mechanism,
            "hypothesis": hypothesis,
        },
        "operationalization_causal_check",
    )

    methodology_selection = await run_candidate_selection(
        llm,
        topic=topic,
        papers_context=papers_context,
        stage_name="methodology",
        candidate_key="methodology_candidates",
        criteria=["feasibility", "baseline_design", "evaluation_metrics", "scope_control", "alignment_with_hypothesis"],
        papers=papers,
        context={
            "summary": summary,
            "scholarly_positioning": scholarly_positioning,
            "domain_router": domain_router,
            "research_scope": research_scope,
            "concept_definition": concept_definition,
            "technical_feasibility": technical_feasibility,
            "gap": gap,
            "question": question,
            "theoretical_mechanism": theoretical_mechanism,
            "hypothesis": hypothesis,
            "operationalization_causal_check": operationalization_causal_check,
        },
    )
    methodology = methodology_selection["selected_text"]
    methodology_supporting_paper_ids = validate_paper_ids(selected_candidate_paper_ids(methodology_selection), papers)
    baseline_reasoning = selected_candidate_reason(methodology_selection)
    novelty_contribution = await run_text_stage(
        llm,
        "novelty_contribution.txt",
        topic,
        papers_context,
        {
            "domain_router": domain_router,
            "research_scope": research_scope,
            "concept_definition": concept_definition,
            "technical_feasibility": technical_feasibility,
            "scholarly_positioning": scholarly_positioning,
            "gap": gap,
            "theoretical_mechanism": theoretical_mechanism,
            "methodology": methodology,
        },
        "novelty_contribution",
    )
    contribution_type_router = await run_text_stage(
        llm,
        "contribution_type_router.txt",
        topic,
        papers_context,
        {
            "summary": summary,
            "scholarly_positioning": scholarly_positioning,
            "literature_tension_graph": literature_tension_graph,
            "domain_router": domain_router,
            "research_scope": research_scope,
            "gap": gap,
            "question": question,
            "research_problem_validity_check": research_problem_validity_check,
            "theoretical_mechanism": theoretical_mechanism,
            "hypothesis": hypothesis,
            "methodology": methodology,
            "novelty_contribution": novelty_contribution,
        },
        "contribution_type_router",
    )
    phd_contribution_design = await run_text_stage(
        llm,
        "phd_contribution_design.txt",
        topic,
        papers_context,
        {
            "summary": summary,
            "scholarly_positioning": scholarly_positioning,
            "domain_router": domain_router,
            "research_scope": research_scope,
            "concept_definition": concept_definition,
            "technical_feasibility": technical_feasibility,
            "gap": gap,
            "question": question,
            "theoretical_mechanism": theoretical_mechanism,
            "hypothesis": hypothesis,
            "operationalization_causal_check": operationalization_causal_check,
            "methodology": methodology,
            "novelty_contribution": novelty_contribution,
            "contribution_type_router": contribution_type_router,
        },
        "phd_contribution_design",
    )
    research_problem_blueprint = await run_blueprint_stage(
        llm,
        topic,
        papers_context,
        {
            "literature_tension_graph": literature_tension_graph,
            "research_problem_validity_check": research_problem_validity_check,
            "contribution_type_router": contribution_type_router,
            "gap": gap,
            "question": question,
            "theoretical_mechanism": theoretical_mechanism,
            "hypothesis": hypothesis,
            "methodology": methodology,
            "phd_contribution_design": phd_contribution_design,
        },
    )
    if pipeline_mode == "judgement_light":
        pre_proposal_critique = "Skipped in judgement_light mode; the proposal is constrained by research_problem_blueprint."
    else:
        pre_proposal_critique = await run_text_stage(
            llm,
            "pre_proposal_critique.txt",
            topic,
            papers_context,
            {
                "summary": summary,
                "scholarly_positioning": scholarly_positioning,
                "domain_router": domain_router,
                "research_scope": research_scope,
                "concept_definition": concept_definition,
                "technical_feasibility": technical_feasibility,
                "gap": gap,
                "question": question,
                "theoretical_mechanism": theoretical_mechanism,
                "hypothesis": hypothesis,
                "operationalization_causal_check": operationalization_causal_check,
                "methodology": methodology,
                "novelty_contribution": novelty_contribution,
                "contribution_type_router": contribution_type_router,
                "phd_contribution_design": phd_contribution_design,
            },
            "pre_proposal_critique",
        )
    failure_analysis = await run_text_stage(
        llm,
        "failure_analysis.txt",
        topic,
        papers_context,
        {
            "summary": summary,
            "scholarly_positioning": scholarly_positioning,
            "domain_router": domain_router,
            "research_scope": research_scope,
            "concept_definition": concept_definition,
            "technical_feasibility": technical_feasibility,
            "gap": gap,
            "supporting_paper_ids": ", ".join(gap_supporting_paper_ids),
            "evidence_reasoning": gap_evidence_reasoning,
            "question": question,
            "research_problem_validity_check": research_problem_validity_check,
            "theoretical_mechanism": theoretical_mechanism,
            "hypothesis": hypothesis,
            "operationalization_causal_check": operationalization_causal_check,
            "methodology": methodology,
            "phd_contribution_design": phd_contribution_design,
            "pre_proposal_critique": pre_proposal_critique,
            "research_problem_blueprint": format_blueprint(research_problem_blueprint),
        },
        "failure_analysis",
    )

    proposal = await run_text_stage(
        llm,
        "proposal.txt",
        topic,
        papers_context,
        {
            "summary": summary,
            "scholarly_positioning": scholarly_positioning,
            "domain_router": domain_router,
            "research_scope": research_scope,
            "concept_definition": concept_definition,
            "technical_feasibility": technical_feasibility,
            "gap": gap,
            "supporting_paper_ids": ", ".join(gap_supporting_paper_ids),
            "evidence_reasoning": gap_evidence_reasoning,
            "question": question,
            "research_problem_validity_check": research_problem_validity_check,
            "theoretical_mechanism": theoretical_mechanism,
            "hypothesis": hypothesis,
            "operationalization_causal_check": operationalization_causal_check,
            "methodology": methodology,
            "methodology_supporting_paper_ids": ", ".join(methodology_supporting_paper_ids),
            "baseline_reasoning": baseline_reasoning,
            "failure_analysis": failure_analysis,
            "novelty_contribution": novelty_contribution,
            "contribution_type_router": contribution_type_router,
            "phd_contribution_design": phd_contribution_design,
            "pre_proposal_critique": pre_proposal_critique,
            "research_problem_blueprint": format_blueprint(research_problem_blueprint),
        },
        "proposal",
    )
    blueprint_compliance_check = (
        await run_blueprint_compliance_check(
            llm,
            topic,
            research_problem_blueprint,
            proposal,
        )
        if pipeline_mode == "judgement_light"
        else None
    )
    if pipeline_mode == "judgement_light":
        bad_proposal_pattern_detector = "Skipped in judgement_light mode."
        evidence_claim_alignment = "Skipped in judgement_light mode."
    else:
        bad_proposal_pattern_detector = await run_text_stage(
            llm,
            "bad_proposal_pattern_detector.txt",
            topic,
            papers_context,
            {
                "literature_tension_graph": literature_tension_graph,
                "research_problem_validity_check": research_problem_validity_check,
                "contribution_type_router": contribution_type_router,
                "phd_contribution_design": phd_contribution_design,
                "pre_proposal_critique": pre_proposal_critique,
                "proposal": proposal,
            },
            "bad_proposal_pattern_detector",
        )
        evidence_claim_alignment = await run_text_stage(
            llm,
            "evidence_claim_alignment.txt",
            topic,
            papers_context,
            {
                "supporting_paper_ids": ", ".join(gap_supporting_paper_ids),
                "evidence_reasoning": gap_evidence_reasoning,
                "methodology_supporting_paper_ids": ", ".join(methodology_supporting_paper_ids),
                "baseline_reasoning": baseline_reasoning,
                "literature_tension_graph": literature_tension_graph,
                "gap": gap,
                "question": question,
                "research_problem_validity_check": research_problem_validity_check,
                "contribution_type_router": contribution_type_router,
                "phd_contribution_design": phd_contribution_design,
                "proposal": proposal,
            },
            "evidence_claim_alignment",
        )
    return (
        {
            "summary": summary,
            "literature_tension_graph": literature_tension_graph,
            "scholarly_positioning": scholarly_positioning,
            "domain_router": domain_router,
            "research_scope": research_scope,
            "concept_definition": concept_definition,
            "technical_feasibility": technical_feasibility,
            "gap": gap,
            "supporting_paper_ids": ", ".join(gap_supporting_paper_ids),
            "evidence_reasoning": gap_evidence_reasoning,
            "question": question,
            "research_problem_validity_check": research_problem_validity_check,
            "theoretical_mechanism": theoretical_mechanism,
            "hypothesis": hypothesis,
            "operationalization_causal_check": operationalization_causal_check,
            "methodology": methodology,
            "methodology_supporting_paper_ids": ", ".join(methodology_supporting_paper_ids),
            "baseline_reasoning": baseline_reasoning,
            "novelty_contribution": novelty_contribution,
            "contribution_type_router": contribution_type_router,
            "phd_contribution_design": phd_contribution_design,
            "research_problem_blueprint": research_problem_blueprint,
            "blueprint_compliance_check": blueprint_compliance_check,
            "pre_proposal_critique": pre_proposal_critique,
            "failure_analysis": failure_analysis,
            "bad_proposal_pattern_detector": bad_proposal_pattern_detector,
            "evidence_claim_alignment": evidence_claim_alignment,
            "proposal": proposal,
        },
        {
            "gap": gap_selection,
            "hypothesis": hypothesis_selection,
            "methodology": methodology_selection,
        },
    )


async def run_proposal_refinement(
    llm: LLMClient,
    topic: str,
    papers_context: str,
    stage_data: dict[str, str],
    evidence_context: str,
) -> tuple[dict[str, str], dict[str, Any] | None]:
    try:
        template = load_prompt("proposal_critique.txt")
        data = await llm.complete_json(
            SYSTEM_PROMPT,
            template.format(topic=topic, papers_context=papers_context, **stage_data),
            stage="proposal_critique",
        )
        critique = data.get("critique")
        if not isinstance(critique, dict):
            raise ValueError("LLM response missing critique")
    except Exception as exc:
        print(f"[pipeline] draft kept after proposal critique failed: {type(exc).__name__}", flush=True)
        return stage_data, None
    revised = await apply_proposal_revision(
        llm, topic, papers_context, stage_data, evidence_context, "proposal_revision", critique=critique
    )
    return revised, critique


def should_run_target_revision(request: ResearchRequest) -> bool:
    return request.target_revision and request.condition != "baseline_with_retrieval"


async def run_target_85_revision(
    llm: LLMClient,
    topic: str,
    papers_context: str,
    stage_data: dict[str, str],
    evidence_context: str,
) -> dict[str, str]:
    try:
        diagnosis = await run_evaluation(llm, topic, papers_context, stage_data, stage="target_revision_diagnosis")
    except Exception as exc:
        print(f"[pipeline] draft kept after target revision diagnosis failed: {type(exc).__name__}", flush=True)
        return stage_data
    if diagnosis is None:
        return stage_data
    return await apply_proposal_revision(
        llm, topic, papers_context, stage_data, evidence_context, "target_85_revision",
        target_diagnosis=format_target_revision_diagnosis(diagnosis),
    )


async def apply_proposal_revision(
    llm: LLMClient,
    topic: str,
    papers_context: str,
    stage_data: dict[str, str],
    evidence_context: str,
    stage: str,
    **revision_inputs: str | dict[str, Any],
) -> dict[str, str]:
    original = stage_data["proposal"]
    try:
        template = load_prompt(f"{stage}.txt")
        data = await llm.complete_json(
            SYSTEM_PROMPT,
            template.format(topic=topic, papers_context=papers_context, **stage_data, **revision_inputs),
            stage=stage,
        )
        revised = data.get("revised_proposal")
        if not isinstance(revised, str) or not revised.strip():
            raise ValueError("LLM response missing revised_proposal")
        revised = revised.strip()
        if revised == original.strip():
            return stage_data

        review = await llm.complete_json(
            SYSTEM_PROMPT,
            load_prompt("revision_verification.txt").format(
                topic=topic,
                evidence_context=evidence_context or "No verified abstract excerpts available.",
                original=original,
                revised=revised,
            ),
            stage=f"{stage}_verification",
        )
        if review.get("required_content_preserved") is True and review.get("changed_claims_supported") is True:
            return {**stage_data, "proposal": revised}
        print(f"[pipeline] draft kept after {stage} did not pass verification", flush=True)
    except Exception as exc:
        print(f"[pipeline] draft kept after {stage} failed: {type(exc).__name__}", flush=True)
    return stage_data


def format_target_revision_diagnosis(evaluation: Evaluation) -> str:
    lines = [f"Current strict rubric total: {evaluation.weighted_total or 0}/100."]
    if evaluation.comments:
        lines.append(f"Reviewer summary: {evaluation.comments}")
    if evaluation.rubric_scores:
        ranked_scores = sorted(
            evaluation.rubric_scores,
            key=lambda score: (score.score / score.weight) if score.weight else 0,
        )
        lines.append("Lowest rubric dimensions to fix first:")
        for score in ranked_scores[:4]:
            lines.append(
                f"- {score.criterion}: {score.score}/{score.weight}. "
                f"{score.justification}"
            )
    else:
        lines.extend(
            [
                f"Clarity: {evaluation.clarity}/5",
                f"Logic: {evaluation.logic}/5",
                f"Novelty: {evaluation.novelty}/5",
                f"Feasibility: {evaluation.feasibility}/5",
                f"Literature alignment: {evaluation.literature_alignment}/5",
                f"PhD-level quality: {evaluation.phd_level_quality or 0}/5",
                f"Presentation: {evaluation.presentation or 0}/5",
            ]
        )
    return "\n".join(lines)


async def run_candidate_selection(
    llm: LLMClient,
    topic: str,
    papers_context: str,
    stage_name: str,
    candidate_key: str,
    criteria: list[str],
    papers: list[Paper],
    context: dict[str, str],
) -> dict[str, Any]:
    print(f"[pipeline] LLM group-selection start: {stage_name}", flush=True)
    context_text = "\n".join(f"{key}: {value}" for key, value in context.items())
    criteria_text = ", ".join(criteria)
    user_prompt = f"""
Task: Generate and rank 3 candidate {stage_name} outputs for an academic research proposal.

Topic:
{topic}

Retrieved papers:
{papers_context}

Current context:
{context_text}

Generate exactly 3 candidates. Score each candidate from 1 to 5 on these criteria:
{criteria_text}

When retrieved papers are available, include supporting_paper_ids using the P1, P2, ... labels from the evidence notes.
Select the strongest candidate using group-relative comparison.

Return valid JSON exactly in this structure:
{{
  "candidates": [
    {{
      "id": "{stage_name}_1",
      "text": "...",
      "supporting_paper_ids": ["P1"],
      "scores": {{"{criteria[0]}": 1}},
      "total": 1,
      "reason": "Brief comparison-based reason."
    }}
  ],
  "selected_id": "{stage_name}_1",
  "selected_text": "The selected candidate text."
}}
"""
    data = await llm.complete_json(SYSTEM_PROMPT, user_prompt, stage=f"{stage_name}_candidate_selection")
    candidates = data.get("candidates")
    selected_text = data.get("selected_text")
    if not isinstance(candidates, list) or not candidates:
        raise ValueError(f"LLM response missing {candidate_key}")
    anchor_text = candidate_anchor_text(stage_name, topic, context)
    enhanced_candidates = await add_candidate_embedding_alignment(llm, candidates, anchor_text, papers)
    if enhanced_candidates:
        candidates = enhanced_candidates
        best = max(enhanced_candidates, key=lambda candidate: candidate.get("combined_total", 0))
        selected_text = best.get("text")
        selected_id = best.get("id")
    else:
        selected_id = data.get("selected_id") or first_candidate_id(candidates)
    if not isinstance(selected_text, str) or not selected_text.strip():
        selected_text = extract_best_candidate_text(candidates)
        selected_id = selected_id or first_candidate_id(candidates)
    if not selected_text:
        raise ValueError(f"LLM response missing selected {stage_name}")
    print(f"[pipeline] LLM group-selection done: {stage_name}", flush=True)
    return {
        "candidates": candidates,
        "selected_id": selected_id,
        "selected_text": selected_text.strip(),
        "criteria": criteria,
        "selection_method": "llm_scores_plus_embedding_alignment" if enhanced_candidates else "llm_scores_only",
    }


def candidate_anchor_text(stage_name: str, topic: str, context: dict[str, str]) -> str:
    if stage_name == "gap":
        return f"{topic}\n{context.get('summary', '')}"
    if stage_name == "hypothesis":
        return f"{context.get('gap', '')}\n{context.get('question', '')}\n{context.get('theoretical_mechanism', '')}"
    if stage_name == "methodology":
        return f"{context.get('hypothesis', '')}\n{context.get('operationalization_causal_check', '')}\n{context.get('question', '')}"
    return "\n".join([topic, *context.values()])


def extract_best_candidate_text(candidates: list[Any]) -> str:
    best_candidate: dict[str, Any] | None = None
    best_total = -1
    for candidate in candidates:
        if not isinstance(candidate, dict):
            continue
        total = candidate.get("total")
        if not isinstance(total, int | float):
            scores = candidate.get("scores")
            total = sum(scores.values()) if isinstance(scores, dict) else 0
        if total > best_total:
            best_total = total
            best_candidate = candidate
    if not best_candidate:
        return ""
    text = best_candidate.get("text")
    return text if isinstance(text, str) else ""


def first_candidate_id(candidates: list[Any]) -> str | None:
    first = candidates[0] if candidates else None
    if isinstance(first, dict) and isinstance(first.get("id"), str):
        return first["id"]
    return None


def fallback_group_selection(stage_data: dict[str, str]) -> dict[str, Any]:
    return {
        "gap": {
            "candidates": [{"id": "gap_1", "text": stage_data["gap"], "scores": {}, "total": None, "reason": "Fallback selection."}],
            "selected_id": "gap_1",
            "selected_text": stage_data["gap"],
            "criteria": ["specificity", "literature_grounding", "novelty", "feasibility"],
        },
        "hypothesis": {
            "candidates": [{"id": "hypothesis_1", "text": stage_data["hypothesis"], "scores": {}, "total": None, "reason": "Fallback selection."}],
            "selected_id": "hypothesis_1",
            "selected_text": stage_data["hypothesis"],
            "criteria": ["testability", "alignment_with_gap", "clarity", "methodological_implication"],
        },
        "methodology": {
            "candidates": [{"id": "methodology_1", "text": stage_data["methodology"], "scores": {}, "total": None, "reason": "Fallback selection."}],
            "selected_id": "methodology_1",
            "selected_text": stage_data["methodology"],
            "criteria": ["feasibility", "baseline_design", "evaluation_metrics", "scope_control", "alignment_with_hypothesis"],
        },
    }


async def run_text_stage(
    llm: LLMClient,
    prompt_name: str,
    topic: str,
    papers_context: str,
    previous_outputs: dict[str, str],
    key: str,
) -> str:
    print(f"[pipeline] LLM stage start: {key}", flush=True)
    template = load_prompt(prompt_name)
    user_prompt = template.format(topic=topic, papers_context=papers_context, **previous_outputs)
    data = await llm.complete_json(SYSTEM_PROMPT, user_prompt, stage=key)
    value = extract_stage_value(data, key)
    if not value:
        raise ValueError(f"LLM response missing {key}")
    print(f"[pipeline] LLM stage done: {key}", flush=True)
    return value


async def run_json_stage(
    llm: LLMClient,
    prompt_name: str,
    topic: str,
    papers_context: str,
    previous_outputs: dict[str, str],
    key: str,
) -> dict[str, Any]:
    print(f"[pipeline] LLM stage start: {key}", flush=True)
    template = load_prompt(prompt_name)
    user_prompt = template.format(topic=topic, papers_context=papers_context, **previous_outputs)
    data = await llm.complete_json(SYSTEM_PROMPT, user_prompt, stage=key)
    value = extract_stage_value(data, key)
    if not value:
        raise ValueError(f"LLM response missing {key}")
    data[key] = value
    print(f"[pipeline] LLM stage done: {key}", flush=True)
    return data


async def run_blueprint_stage(
    llm: LLMClient,
    topic: str,
    papers_context: str,
    previous_outputs: dict[str, str],
) -> dict[str, Any]:
    print("[pipeline] LLM stage start: research_problem_blueprint", flush=True)
    template = load_prompt("research_problem_blueprint.txt")
    data = await llm.complete_json(
        SYSTEM_PROMPT,
        template.format(topic=topic, papers_context=papers_context, **previous_outputs),
        stage="research_problem_blueprint",
    )
    blueprint = data.get("research_problem_blueprint")
    if not isinstance(blueprint, dict) or not blueprint:
        raise ValueError("LLM response missing research_problem_blueprint")
    print("[pipeline] LLM stage done: research_problem_blueprint", flush=True)
    return blueprint


async def run_blueprint_compliance_check(
    llm: LLMClient,
    topic: str,
    research_problem_blueprint: dict[str, Any],
    proposal: str,
) -> dict[str, Any]:
    print("[pipeline] LLM stage start: blueprint_compliance_check", flush=True)
    template = load_prompt("blueprint_compliance_check.txt")
    data = await llm.complete_json(
        SYSTEM_PROMPT,
        template.format(
            topic=topic,
            research_problem_blueprint=format_blueprint(research_problem_blueprint),
            proposal=proposal,
        ),
        stage="blueprint_compliance_check",
    )
    check = data.get("blueprint_compliance_check")
    if not isinstance(check, dict) or not check:
        raise ValueError("LLM response missing blueprint_compliance_check")
    print("[pipeline] LLM stage done: blueprint_compliance_check", flush=True)
    return check


def format_blueprint(blueprint: dict[str, Any] | str | None) -> str:
    if not blueprint:
        return ""
    if isinstance(blueprint, str):
        return blueprint
    return json.dumps(blueprint, ensure_ascii=False, indent=2)


def extract_stage_value(data: dict[str, Any], key: str) -> str:
    value = data.get(key)
    if value is None:
        value = data.get(key.replace("_check", ""))
    if value is None and key == "operationalization_causal_check":
        value = (
            data.get("operationalization")
            or data.get("construct_operationalization")
            or data.get("operationalization_table")
            or data.get("causal_check")
            or data.get("constructs")
        )
    if value is None and len(data) == 1:
        value = next(iter(data.values()))
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, (dict, list)):
        return json.dumps(value, ensure_ascii=False, indent=2)
    return ""


async def generate_evidence_notes(
    llm: LLMClient,
    topic: str,
    papers: list[Paper],
    *,
    first_paper_index: int = 1,
) -> list[EvidenceNote]:
    abstracts = {
        f"P{index}": paper
        for index, paper in enumerate(papers, start=first_paper_index)
        if paper.evidence_scope == "abstract"
    }
    if not abstracts:
        return []
    try:
        print("[pipeline] LLM stage start: evidence notes", flush=True)
        template = load_prompt("evidence_notes.txt")
        data = await llm.complete_json(
            SYSTEM_PROMPT,
            template.format(topic=topic, papers_context=format_papers_context(abstracts)),
            stage="evidence_notes",
        )
        notes_data = data.get("evidence_notes")
        if not isinstance(notes_data, list):
            raise ValueError("LLM response missing evidence_notes")
        notes: list[EvidenceNote] = []
        bound_ids: set[str] = set()
        for item in notes_data:
            if not isinstance(item, dict):
                continue
            paper_id = str(item.get("paper_id") or "").strip().upper()
            paper = abstracts.get(paper_id)
            excerpt = str(item.get("source_excerpt") or "").strip()
            start = paper.abstract.find(excerpt) if paper and excerpt else -1
            if paper is None or paper_id in bound_ids or start < 0:
                if paper is None:
                    reason = "missing_or_ineligible_paper_id"
                elif paper_id in bound_ids:
                    reason = "duplicate_paper_id"
                else:
                    reason = "excerpt_missing_or_not_in_abstract"
                print(f"[pipeline] unbound evidence note: paper_id={paper_id[:50]!r} reason={reason}", flush=True)
                notes.append(EvidenceNote(paper_id=None, title="", unbound_reason=reason))
                continue
            bound_ids.add(paper_id)
            notes.append(
                EvidenceNote(
                    paper_id=paper_id,
                    title=paper.title,
                    source_excerpt=excerpt,
                    abstract_start=start,
                    abstract_end=start + len(excerpt),
                    problem=str(item.get("problem") or "").strip(),
                    method=str(item.get("method") or "").strip(),
                    evidence=str(item.get("evidence") or "").strip(),
                    limitation=str(item.get("limitation") or "").strip(),
                    gap_relevance=str(item.get("gap_relevance") or "").strip(),
                )
            )
        print("[pipeline] LLM stage done: evidence notes", flush=True)
        return notes
    except Exception as exc:
        print(f"[pipeline] evidence notes unavailable: {type(exc).__name__}: {exc}", flush=True)
        return []


def format_evidence_notes(notes: list[EvidenceNote]) -> str:
    notes = [note for note in notes if note.paper_id and note.source_excerpt]
    if not notes:
        return ""
    sections = ["Compressed evidence notes for grounding:"]
    for note in notes:
        sections.append(
            "\n".join(
                [
                    f"{note.paper_id}: {note.title or 'Untitled paper'}",
                    f"Verbatim abstract excerpt: {note.source_excerpt}",
                    f"Problem: {note.problem}",
                    f"Method: {note.method}",
                    f"Evidence: {note.evidence}",
                    f"Limitation: {note.limitation}",
                    f"Gap relevance: {note.gap_relevance}",
                ]
            )
        )
    return "\n\n".join(sections)


def add_prompt_profile_guidance(
    context: str,
    prompt_profile: str | None,
    attention_guidance: str | None = None,
) -> str:
    guidance_parts: list[str] = []
    if prompt_profile and prompt_profile != "default":
        profile_guidance = PROMPT_PROFILE_GUIDANCE.get(prompt_profile)
        if profile_guidance:
            guidance_parts.append(profile_guidance)
    if attention_guidance:
        guidance_parts.append(attention_guidance)
    return "\n\n".join(part for part in [context, *guidance_parts] if part)


def validate_paper_ids(value: Any, papers: list[Paper]) -> list[str]:
    allowed_ids = {f"P{index}" for index in range(1, len(papers) + 1)}
    raw_ids: list[str] = []
    if isinstance(value, str):
        raw_ids = [part.strip() for part in value.replace(";", ",").split(",")]
    elif isinstance(value, list):
        raw_ids = [str(item).strip() for item in value]
    valid_ids: list[str] = []
    for raw_id in raw_ids:
        normalized = raw_id.upper()
        if normalized in allowed_ids and normalized not in valid_ids:
            valid_ids.append(normalized)
    return valid_ids


def selected_candidate_paper_ids(selection: dict[str, Any]) -> list[str]:
    selected_id = selection.get("selected_id")
    candidates = selection.get("candidates")
    if not isinstance(candidates, list):
        return []
    selected_candidate = None
    for candidate in candidates:
        if isinstance(candidate, dict) and candidate.get("id") == selected_id:
            selected_candidate = candidate
            break
    if selected_candidate is None:
        selected_candidate = candidates[0] if candidates and isinstance(candidates[0], dict) else None
    if not isinstance(selected_candidate, dict):
        return []
    raw_value = (
        selected_candidate.get("supporting_paper_ids")
        or selected_candidate.get("paper_ids")
        or selected_candidate.get("methodology_supporting_paper_ids")
    )
    if isinstance(raw_value, str):
        return [part.strip().upper() for part in raw_value.replace(";", ",").split(",") if part.strip()]
    if isinstance(raw_value, list):
        return [str(item).strip().upper() for item in raw_value if str(item).strip()]
    return []


def selected_candidate_reason(selection: dict[str, Any]) -> str:
    selected_id = selection.get("selected_id")
    candidates = selection.get("candidates")
    if isinstance(candidates, list):
        for candidate in candidates:
            if isinstance(candidate, dict) and candidate.get("id") == selected_id:
                reason = candidate.get("reason")
                if isinstance(reason, str) and reason.strip():
                    return reason.strip()
    selected_text = selection.get("selected_text")
    return selected_text.strip() if isinstance(selected_text, str) else ""


async def run_logic_graph_check(
    llm: LLMClient,
    topic: str,
    papers_context: str,
    stage_data: dict[str, str],
) -> dict[str, Any] | None:
    try:
        print("[pipeline] LLM stage start: proposal logic graph", flush=True)
        template = load_prompt("proposal_logic_graph.txt")
        data = await llm.complete_json(
            SYSTEM_PROMPT,
            template.format(topic=topic, papers_context=papers_context, **stage_data),
            stage="proposal_logic_graph",
        )
        graph = data.get("proposal_logic_graph")
        if not isinstance(graph, dict):
            raise ValueError("LLM response missing proposal_logic_graph")
        print("[pipeline] LLM stage done: proposal logic graph", flush=True)
        return graph
    except Exception as exc:
        print(f"[pipeline] proposal logic graph unavailable: {type(exc).__name__}: {exc}", flush=True)
        return None


async def run_evaluation(
    llm: LLMClient,
    topic: str,
    papers_context: str,
    stage_data: dict[str, str],
    *,
    stage: str = "evaluation",
    diagnostic_guidance: str = "",
) -> Evaluation | None:
    print("[pipeline] LLM stage start: evaluation", flush=True)
    data = await llm.complete_json(
        SYSTEM_PROMPT + diagnostic_guidance,
        build_evaluation_prompt(topic=topic, papers_context=papers_context, stage_data=stage_data,
                                compact=bool(getattr(current_execution.get(), "compact_outputs", False))),
        stage=stage,
        reviewer=True,
    )
    print("[pipeline] LLM stage done: evaluation", flush=True)
    try:
        return evaluation_from_rubric_response(data)
    except IncompleteRubricError:
        if getattr(current_execution.get(), "delivery_quality_v4", False):
            raise
        return None


async def run_baseline(llm: LLMClient, topic: str, papers_context: str) -> BaselineResult:
    print("[pipeline] LLM stage start: baseline", flush=True)
    template = load_prompt("baseline.txt")
    data = await llm.complete_json(
        SYSTEM_PROMPT, template.format(topic=topic, papers_context=papers_context), stage="baseline"
    )
    proposal = data.get("proposal")
    print("[pipeline] LLM stage done: baseline", flush=True)
    return BaselineResult(proposal=proposal, evaluation=None)


def calculate_field_completeness(
    stage_data: dict[str, str | None],
    evaluation: Evaluation | None,
    baseline: BaselineResult | None,
) -> float:
    if baseline is not None:
        required_values: list[object] = [baseline.proposal, baseline.evaluation]
    else:
        required_values = [
            stage_data.get("summary"),
            stage_data.get("literature_tension_graph"),
            stage_data.get("scholarly_positioning"),
            stage_data.get("domain_router"),
            stage_data.get("research_scope"),
            stage_data.get("concept_definition"),
            stage_data.get("technical_feasibility"),
            stage_data.get("gap"),
            stage_data.get("question"),
            stage_data.get("research_problem_validity_check"),
            stage_data.get("research_problem_blueprint"),
            stage_data.get("blueprint_compliance_check"),
            stage_data.get("theoretical_mechanism"),
            stage_data.get("hypothesis"),
            stage_data.get("operationalization_causal_check"),
            stage_data.get("methodology"),
            stage_data.get("novelty_contribution"),
            stage_data.get("contribution_type_router"),
            stage_data.get("phd_contribution_design"),
            stage_data.get("pre_proposal_critique"),
            stage_data.get("failure_analysis"),
            stage_data.get("bad_proposal_pattern_detector"),
            stage_data.get("evidence_claim_alignment"),
            stage_data.get("proposal"),
            evaluation,
        ]

    present = sum(1 for value in required_values if value)
    return round(present / len(required_values), 3)
