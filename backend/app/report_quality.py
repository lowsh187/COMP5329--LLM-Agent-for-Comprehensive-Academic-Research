"""Local evidence and delivery checks; these do not certify scientific correctness."""
import re
import unicodedata
from decimal import Decimal
from math import sqrt

from app.report_references import CHUNK_CITATION, EXPLICIT_CHUNK_CITATION, PAPER_CITATION, citation_ids
from app.study_schedule import study_schedule_findings


WIDTH_COMPARISON = re.compile(
    r"(?:\+/-|\u00b1)\s*(\d+(?:\.\d+)?)"
    r"[^.!?;\r\n]{0,90}?\b(?:narrower|tighter|smaller)\s+than\b"
    r"[^.!?;\r\n]{0,40}?(?:\+/-|\u00b1)\s*(\d+(?:\.\d+)?)",
    re.IGNORECASE,
)
AFFIRM_NONINFERIORITY = re.compile(
    r"\b(?:will|would|can|does)\s+(?:be used to\s+)?(?:establish|demonstrate|prove)"
    r"\s+non[ -]?inferiority\b", re.IGNORECASE,
)
EQUALITY_TEST = re.compile(r"\b(?:two[ -]sided (?:test|p[ -]value)|test of equality)\b", re.IGNORECASE)
NONSIGNIFICANCE = re.compile(
    r"statistically indistinguishable|(?:not statistically|statistically non[ -]?)\s*significant"
    r"|p[ -]?value\s+(?:exceeds|above|greater than)|\bp\s*>",
    re.IGNORECASE,
)
ATTRIBUTED_EFFECT = re.compile(
    r"\b(?:cohen(?:['’]s)?\s+d|hedges(?:['’]\s*s)?\s+g|(?:odds|risk) ratio)\s*(?:=|of|was|:)\s*[-−]?\d+(?:\.\d+)?",
    re.I,
)
RESOURCE_GUARANTEE = re.compile(
    r"\b(?:gpu allocation|access to (?:the )?restricted (?:evaluation )?data)\b[^.!?;\r\n]{0,120}"
    r"\b(?:is|are) guaranteed\b", re.IGNORECASE,
)
LIMITATION_WARNINGS = {
    "planning_stopped_without_evidence_ready",
    "abstract_only_evidence",
    "read_evidence_omitted_from_context",
    "requested_evidence_unread",
    "invalid_review_assertion",
    "embedding_budget_exhausted",
    "planning_response_invalid",
    "direct_comparison_unknown",
}


ENGLISH_BODY_LIMIT = 2500
CHINESE_BODY_LIMIT = 4000
HEADING = re.compile(r"^ {0,3}(#{1,6})[ \t]+(.+?)[ \t]*\r?$", re.M)
BIBLIOGRAPHY = re.compile(r"(?:references|bibliography|works cited|参考文献|参考书目)", re.I)
INTERNAL_SECTION = re.compile(
    r"(?:what changed in this revision|revision (?:history|notes|summary|log)|"
    r"(?:internal )?evidence (?:citation )?index|tool (?:execution )?log|修订说明|修订记录|证据索引|工具日志)\b",
    re.I,
)
HAN = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\U00020000-\U000323af]")
BODY_WORD = re.compile(r"[^\W_]+(?:[’'-][^\W_]+)*", re.UNICODE)


def report_body(proposal):
    # Exclude a bibliography section, even when someone adds an appendix after it.
    headings = list(HEADING.finditer(proposal))
    parts = []
    start = 0
    for i, heading in enumerate(headings):
        title = re.sub(r"^\d+[.)]\s*", "", heading[2]).strip()
        if heading.start() >= start and BIBLIOGRAPHY.fullmatch(title):
            parts.append(proposal[start:heading.start()])
            start = next((later.start() for later in headings[i + 1:] if len(later[1]) <= len(heading[1])), len(proposal))
    parts.append(proposal[start:])
    return "\n".join(parts)


def measure_proposal(proposal, language):
    body = re.sub(r"https?://[^\s)]+|\[cite:[^\]\n]+\]", " ", report_body(proposal), flags=re.I)
    han_count = len(HAN.findall(body))
    words = len(BODY_WORD.findall(HAN.sub(" ", body)))
    chinese = language == "zh"
    return {
        "count": han_count + words,
        "limit": CHINESE_BODY_LIMIT if chinese else ENGLISH_BODY_LIMIT,
        "unit": "mixed_chinese" if chinese else "words",
    }


def proposal_delivery_findings(proposal, primary_design, length, *, check_assessment_time=True):
    findings = []
    if length["count"] > length["limit"]:
        findings.append("proposal_exceeds_body_limit")
    if any(INTERNAL_SECTION.match(re.sub(r"^\d+[.)]\s*", "", heading[2])) for heading in HEADING.finditer(proposal)):
        findings.append("proposal_contains_internal_sections")
    if primary_design is None:
        findings.append("primary_design_missing")
    else:
        body = report_body(proposal)
        if (not design_phrase_present(primary_design.comparison, body)
            or not design_phrase_present(primary_design.outcome, body, outcome=True)
            or (check_assessment_time and primary_design.assessment_time is not None
                and normalized_assessment_time(primary_design.assessment_time) not in normalized_assessment_time(body))):
            findings.append("primary_design_not_stated")
    return findings


def normalized_design_text(text):
    text = unicodedata.normalize("NFKC", text).casefold()
    return " " + " ".join(BODY_WORD.findall(HAN.sub(r" \g<0> ", text))) + " "


def normalized_assessment_time(text):
    normalized = normalized_design_text(text)
    normalized = re.sub(r"\b(day|week|month) (\d+)\b", r"\2 \1", normalized)
    return re.sub(r"\b(\d+) (day|week|month)s\b", r"\1 \2", normalized)


def design_phrase_present(phrase, body, *, outcome=False):
    if normalized_design_text(phrase) in normalized_design_text(body):
        return True
    # Match named concepts together in a paragraph. Keep group labels and endpoint modifiers.
    connectors = set("a an and against as at by for in on of the through to versus vs using with measured delivered".split())

    def terms(text):
        return set(normalized_design_text(text.replace("-", " ")).split()) - connectors

    required = terms(phrase)
    if outcome and len(required) > 4:
        required -= {"test", "score"}
    return len(required) >= 2 and any(
        required <= terms(paragraph) for paragraph in re.split(r"\n[ \t]*\n", body)
    )


EFFECT_VALUE = re.compile(
    r"\b(?:(?:cohen(?:['’]s)?\s+)?d|(?:hedges(?:['’]s)?\s+)?g|odds ratio|risk ratio)"
    r"\s*(?:=|of|was|:)\s*[-−]?\d+(?:\.\d+)?", re.I,
)
EFFECT_CITATION = re.compile(f"{PAPER_CITATION.pattern}|{CHUNK_CITATION.pattern}", re.I)


def cited_effects(proposal):
    """Yield numeric effects and their nearest citation in the same sentence."""
    for sentence in re.finditer(r"[^\n]+?(?:[.!?](?=\s|$)|(?=\n|$))", proposal):
        passage = sentence.group()
        citations = list(EFFECT_CITATION.finditer(passage))
        if not citations:
            continue
        for effect in EFFECT_VALUE.finditer(passage):
            citation = next((item for item in citations if item.start() >= effect.end()), citations[-1])
            token = (citation.group(1) or citation.group(2) or citation.group()).upper()
            yield sentence.start() + effect.start(), sentence.start() + effect.end(), token


def effects_without_fulltext(proposal, items):
    body_bindings = {row["id"].upper(): row["paper_id"] for row in items if row.get("paper_id")
                     and row.get("text") and row.get("source_type") != "abstract" and row.get("kind") != "figure_ocr"}
    body_papers = set(body_bindings.values())
    return [proposal[start:end] + " [" + token + "]" for start, end, token in cited_effects(proposal)
            if token not in body_papers and token not in body_bindings]


METHOD_REVIEW = (
    "For each primary question check population, estimand, endpoint/time, comparator, assignment and decision rule. "
    "Check what interval supports, contradicts or leaves the hypothesis inconclusive, including noninferiority margins. "
    "For noninferiority with a positive margin M, a larger-is-better contrast requires the lower confidence "
    "bound above -M. A smaller-is-better contrast requires the upper bound below M. "
    "Requiring the whole interval within symmetric bounds is an equivalence rule. "
    "Match the primary comparison and follow-up time across the question, hypotheses, design and analysis. "
    "Compare the hypothesis population and task stratum with the estimand in the primary model. "
    "A contrast averaged across all students cannot verify a hypothesis limited to a mastery subgroup. "
    "For factorial designs specify the exact cells and whether other factors are held fixed or averaged. "
    "Recalculate precision using those cells, stated allocation and the actual planned model. "
    "Check noninferiority and superiority precision separately, including the margin, expected effect, allocation, "
    "clustering, attrition, and how multiple confirmatory claims are tested. "
    "Distinguish a joint policy comparison from a source effect at a fixed delay. "
    "For timing, source and adaptive-feedback effects check that each claimed contrast can be identified by the assignment. "
    "Match each attributed effect size to its named outcome in body results or tables. "
    "Flag abstract/body discrepancies and ambiguous lists of outcomes and effect sizes. "
    "Check that any claimed mechanism has measurements and design variation that distinguish it from competing explanations. "
    "Give the affected passage, reason, and a concrete correction for each blocking defect."
)


NI_HIGHER_COMPARISON = re.compile(
    r"\b(?P<treatment>[A-Za-z])\b.{0,75}\bnon[ -]?inferior\s+to\s+(?:arm\s+)?(?P<control>[A-Za-z])\b"
    r".{0,110}\bupper bound\b.{0,85}\b(?:for|of)\s+(?:arm\s+)?(?P=treatment)\s*-\s*(?:arm\s+)?(?P=control)\b"
    r".{0,65}\b(?:below|less than)\b.{0,60}\bmargin\b",
    re.I,
)
NI_EQUIVALENCE_RULE = re.compile(
    r"\bnon[ -]?inferiority\s+(?:is established\s+)?only if\b[^.!?\n]{0,90}"
    r"\b(?:interval|CI)\s+(?:lies|falls|is)\s+(?:wholly|entirely)\s+(?:within|inside)\b[^.!?\n]{0,50}\bmargin\b",
    re.I,
)
MASTERY_SUBGROUP = re.compile(
    r"\b(?:for|among)\b[^.!?]{0,60}\b(?:low|lower|mid|middle|high|higher)"
    r"(?:[ -]to[ -](?:mid|middle|high))?[- ]mastery (?:students|learners)\b",
    re.I,
)


def method_review_findings(proposal, primary_design=None):
    """Flag narrow contradictions whose direction is explicit in the draft."""
    findings = []
    plain = " ".join(report_body(proposal).replace("*", "").translate(str.maketrans("−–", "--")).split())
    rule = primary_design.noninferiority if primary_design else None
    higher_is_better = bool(rule and rule.favorable_direction == "higher")
    # Legacy prose has no structured direction. Only infer it for explicitly higher scores
    # or retention outcomes, with the same arm order in the claim and CI.
    legacy_higher = not rule and re.search(r"\b(?:higher (?:scores?|retention)|yields (?:delayed )?retention)\b", plain, re.I)
    bound_reversed = (higher_is_better or legacy_higher) and NI_HIGHER_COMPARISON.search(plain)
    if rule:
        contrast = re.escape(" ".join(rule.contrast.translate(str.maketrans("−–", "--")).split()))
        wrong_bound = "upper" if higher_is_better else "lower"
        bound_reversed = bound_reversed or re.search(
            rf"\bnon[ -]?inferior\w*\b[^.!?]{{0,180}}\b{wrong_bound} bound\b"
            rf"[^.!?]{{0,80}}\b(?:for|of)\s+(?:the contrast\s+)?{contrast}(?!\w)",
            plain, re.I,
        )
    if bound_reversed or NI_EQUIVALENCE_RULE.search(plain):
        findings.append("noninferiority_decision_rule_mismatch")
    if (re.search(r"\b(?:hypothesis|hypothesi[sz]e)\b[.:]?[^.!?]{0,140}" + MASTERY_SUBGROUP.pattern, plain, re.I)
        and re.search(r"\b(?:primary|confirmatory) contrasts?\b[^.!?]{0,120}\bmarginal mastery distribution\b", plain, re.I)
        and re.search(r"\bmastery-specific contrasts? (?:is|are) secondary\b", plain, re.I)
    ):
        findings.append("primary_hypothesis_population_mismatch")
    if any(re.match(r"\s*(?:,\s*(?:and\s+)?|and\s+)\s*[-−]?\d", plain[match.end():], re.I)
           for match in ATTRIBUTED_EFFECT.finditer(plain)):
        findings.append("ambiguous_effect_size_mapping")
    if re.search(
        r"\b(?:falsified|refuted)\s+if\b[^\n.;]{0,190}\b(?:excludes|is above|is below)\b"
        r"[^\n.;]{0,100}\bin (?:the )?(?:predicted|hypothesized) direction\b",
        proposal.replace("*", ""), re.I,
    ):
        findings.append("hypothesis_decision_direction_conflict")
    if re.search(
        r"\bfalsified\s+if\b[^\n.;]{0,140}\blower bound\b[^\n.;]{0,140}\bfalls below\b",
        proposal.replace("*", ""), re.I,
    ) and re.search(r"\bnon[ -]?inferior", proposal, re.I):
        findings.append("noninferiority_interval_conflict")
    for paragraph in proposal.splitlines():
        plain = paragraph.replace("*", "")
        effective = re.search(r"\beffective (?:total )?n\s*(?:=|≈|~|of)\s*(\d+)", plain, re.I)
        half_width = re.search(
            r"\b(?:two-sided )?95% CI half-width of (?:roughly |about )?"
            r"(\d+(?:\.\d+)?)(?:[–-](\d+(?:\.\d+)?))?\s*(?:pp|percentage points)\b", plain, re.I,
        )
        if (
            effective and half_width and int(effective[1]) > 0
            and re.search(r"between-arm proportion difference near 0\.5", plain, re.I)
            and float(half_width[2] or half_width[1]) < 0.8 * 196 / sqrt(int(effective[1]))
        ):
            findings.append("two_arm_precision_overstated")
            break
    return findings


def invalid_review_defects(defects):
    """Reject only deterministic reviewer errors; scientific judgement remains external."""
    return [
        defect for defect in defects
        if any(Decimal(first) >= Decimal(second) for first, second in WIDTH_COMPARISON.findall(defect)
               if not re.search(r"\b(?:not|isn't|wasn't)\s+(?:actually\s+)?(?:narrower|tighter|smaller)", defect, re.I))
    ]


def delivery_state(warnings, *, v4):
    if not warnings:
        return "ready"
    if v4 and set(warnings) <= LIMITATION_WARNINGS:
        return "limited"
    return "needs_revision"


def add_claim_audit(quality, ledger, *, proposal=""):
    v4 = quality["version"] == "report-quality-v4"
    if not v4:
        quality["version"] = "report-quality-v3"
    quality["semantic_claim_audit"] = ledger.audit_status
    quality["unverified_claim_count"] = sum(entry.verdict == "insufficient" for entry in ledger.entries)
    quality["contradicted_claim_count"] = sum(entry.verdict == "contradicted" for entry in ledger.entries)
    if ledger.audit_status == "unavailable":
        quality["warnings"].append("claim_audit_unavailable")
    if quality["unverified_claim_count"]:
        quality["warnings"].append("claims_need_verification")
    if quality["contradicted_claim_count"]:
        quality["warnings"].append("claims_contradicted")
    if v4 and proposal:
        body_supported = [
            entry for entry in ledger.entries if entry.verdict == "supported" and entry.source
            and entry.source.scope == "fulltext"
        ]
        unchecked = 0
        for start, end, token in cited_effects(proposal):
            if not any(
                token in {entry.source.paper_id, (entry.source.chunk_id or "").upper()}
                and entry.proposal_start <= start < end <= entry.proposal_end
                for entry in body_supported
            ):
                unchecked += 1
        quality["unchecked_attributed_effects"] = unchecked
        if unchecked:
            quality["warnings"].append("quantitative_claims_without_body_verification")
    quality["status"] = delivery_state(quality["warnings"], v4=v4)


def assess_report(proposal, specification, evidence, stop_reason, review, *,
                  v4=False, rejected_defects=(), revision_diagnostics=(), output_language=None,
                  snapshot_paper_count=None):
    items = evidence['items']
    known = {row['id'] for row in items}
    cited = citation_ids(proposal)
    body_papers = {row["paper_id"] for row in items if row.get("paper_id") and row.get("text")}
    if cited - (known | body_papers):
        raise ValueError('Final report cites paper IDs that were not read')
    chunk_sources = {row["id"].casefold(): row["paper_id"] for row in items if row.get("paper_id") and row.get("text")}
    cited_chunks = {token.casefold() for token in EXPLICIT_CHUNK_CITATION.findall(proposal)}
    cited.update(chunk_sources[token] for token in cited_chunks & chunk_sources.keys())
    if not set(specification.evidence_ids) <= known:
        raise ValueError('Final specification cites evidence that was not read')
    body = [row['id'] for row in items if row.get('text') and row.get('source_type') != 'abstract'
            and (not v4 or row.get('kind') != 'figure_ocr')]
    body_ids = set(body)
    substantive_body_papers = {row["paper_id"] for row in items if row["id"] in body_ids and row.get("paper_id")}
    abstracts = {row["id"] for row in items if (row.get("abstract") or "").strip()}
    evidence_status = "body_evidence_read" if body else "abstract_only" if abstracts else "none"
    warnings = []
    if stop_reason != 'evidence_ready':
        warnings.append('planning_stopped_without_evidence_ready')
    if not body:
        warnings.append('abstract_only_evidence' if abstracts else 'no_read_evidence')
    if not cited:
        warnings.append('no_inline_paper_citations')
    if cited_chunks - chunk_sources.keys():
        warnings.append("unread_inline_chunk_citations")
    if evidence.get('omitted_ids'):
        warnings.append('read_evidence_omitted_from_context')
    if evidence.get("pending_read_ids"):
        warnings.append("requested_evidence_unread")
    if evidence.get("embedding_budget_exhausted"):
        warnings.append("embedding_budget_exhausted")
    if evidence.get("planning_response_invalid"):
        warnings.append("planning_response_invalid")
    # Narrow guard for the concrete error observed in the last run. A full statistical review remains model/human work.
    for match in re.finditer(r'falsifi(?:ed|cation)', proposal, re.I):
        sentence = proposal[match.start():match.start()+650].casefold()
        if 'statistically indistinguishable' in sentence or 'not statistically significant' in sentence:
            warnings.append('nonsignificance_used_as_falsification')
            break
    if review.high_impact_defects or review.revision_needed:
        warnings.append('review_defects_remain')
    invalid_defects = list(dict.fromkeys([*rejected_defects, *invalid_review_defects(review.high_impact_defects)]))
    if invalid_defects:
        warnings.append('invalid_review_assertion')
    if review.unresolved_requirements:
        warnings.append('unresolved_design_requirements')
    length = None
    proposal_checks = []
    if v4:
        method_findings = method_review_findings(proposal, getattr(specification, "primary_design", None))
        method_findings.extend(study_schedule_findings(specification, proposal, require_confirmatory=True))
        warnings.extend(method_findings)
        if output_language:
            length = measure_proposal(proposal, output_language)
            proposal_checks = proposal_delivery_findings(
                proposal, specification.primary_design, length,
                check_assessment_time=not (
                    getattr(specification, "uses_canonical_report_timing", False) and specification.study_schedule
                ),
            )
            warnings.extend(proposal_checks)
        abstract_only = sorted(cited - substantive_body_papers)
        design = [proposal, specification.question, specification.hypothesis, specification.methodology,
                  *specification.metrics]
        paragraphs = [" ".join(paragraph.split()) for field in design for paragraph in re.split(r"\n[ \t]*\n", field)]
        if "noninferiority_decision_rule_mismatch" not in method_findings and any(
            EQUALITY_TEST.search(paragraph) and NONSIGNIFICANCE.search(paragraph)
            and AFFIRM_NONINFERIORITY.search(paragraph)
            for paragraph in paragraphs
        ):
            warnings.append("noninferiority_decision_rule_mismatch")
        if any(RESOURCE_GUARANTEE.search(paragraph) for paragraph in paragraphs):
            warnings.append("unverified_research_resource_guarantee")
        if revision_diagnostics:
            warnings.append("revision_verification_incomplete")
    return {'version': 'report-quality-v4' if v4 else 'report-quality-v2',
            'status': delivery_state(warnings, v4=v4),
            'warnings': warnings, 'body_length': length, 'proposal_checks': proposal_checks,
            'method_checks': method_findings if v4 else [],
            'evidence_status': evidence_status,
            'evidence_coverage': {
                'initial_snapshot_papers': snapshot_paper_count,
                'abstracts_in_context': len(abstracts),
                'body_passages_in_context': len(body_ids),
                'papers_with_body_in_context': len(substantive_body_papers),
            },
            'read_paper_ids': sorted(k for k in known if re.fullmatch(r'P[1-9]\d*', k)),
            'read_body_ids': sorted(body), 'cited_paper_ids': sorted(cited),
            'cited_papers_without_body_evidence': abstract_only if v4 else [],
            'citation_check': 'read_ids_validated_only', 'semantic_claim_audit': 'not_performed',
            'human_verified': False, 'invalid_review_defects': invalid_defects,
            'unresolved_requirements': review.unresolved_requirements}
