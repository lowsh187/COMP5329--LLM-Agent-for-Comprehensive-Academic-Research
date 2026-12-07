"""Local evidence and delivery checks; these do not certify scientific correctness."""
import re
from decimal import Decimal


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
}


def invalid_review_defects(defects):
    """Reject only deterministic reviewer errors; scientific judgement remains external."""
    return [
        defect for defect in defects
        if any(Decimal(first) >= Decimal(second) for first, second in WIDTH_COMPARISON.findall(defect)
               if not re.search(r"\b(?:not|isn't|wasn't)\s+(?:actually\s+)?(?:narrower|tighter|smaller)", defect, re.I))
    ]


def citation_ids(text):
    return set(re.findall(r'\bP[1-9]\d*\b', text))


def delivery_state(warnings, *, v4):
    if not warnings:
        return "ready"
    if v4 and set(warnings) <= LIMITATION_WARNINGS:
        return "limited"
    return "needs_revision"


def add_claim_audit(quality, ledger):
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
    quality["status"] = delivery_state(quality["warnings"], v4=v4)


def assess_report(proposal, specification, evidence, stop_reason, review, *,
                  v4=False, rejected_defects=(), revision_diagnostics=()):
    items = evidence['items']
    known = {row['id'] for row in items}
    cited = citation_ids(proposal)
    body_papers = {row["paper_id"] for row in items if row.get("paper_id") and row.get("text")}
    if cited - (known | body_papers):
        raise ValueError('Final report cites paper IDs that were not read')
    if not set(specification.evidence_ids) <= known:
        raise ValueError('Final specification cites evidence that was not read')
    body = [row['id'] for row in items if row.get('text') and row.get('source_type') != 'abstract'
            and (not v4 or row.get('kind') != 'figure_ocr')]
    warnings = []
    if stop_reason != 'evidence_ready':
        warnings.append('planning_stopped_without_evidence_ready')
    if not body:
        warnings.append('abstract_only_evidence' if items else 'no_read_evidence')
    if not cited:
        warnings.append('no_inline_paper_citations')
    if evidence.get('omitted_ids'):
        warnings.append('read_evidence_omitted_from_context')
    if evidence.get("pending_read_ids"):
        warnings.append("requested_evidence_unread")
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
    if v4:
        design = "\n".join([
            proposal, specification.question, specification.hypothesis, specification.methodology,
            *specification.metrics,
        ])
        if any(
            EQUALITY_TEST.search(section) and NONSIGNIFICANCE.search(section) and AFFIRM_NONINFERIORITY.search(section)
            for section in design.splitlines()
        ):
            warnings.append("noninferiority_decision_rule_mismatch")
        if RESOURCE_GUARANTEE.search(design):
            warnings.append("unverified_research_resource_guarantee")
        if revision_diagnostics:
            warnings.append("revision_verification_incomplete")
    return {'version': 'report-quality-v4' if v4 else 'report-quality-v2',
            'status': delivery_state(warnings, v4=v4),
            'warnings': warnings, 'evidence_status': 'body_evidence_read' if body else 'abstract_only' if items else 'none',
            'read_paper_ids': sorted(k for k in known if re.fullmatch(r'P[1-9]\d*', k)),
            'read_body_ids': sorted(body), 'cited_paper_ids': sorted(cited),
            'citation_check': 'read_ids_validated_only', 'semantic_claim_audit': 'not_performed',
            'human_verified': False, 'invalid_review_defects': invalid_defects,
            'unresolved_requirements': review.unresolved_requirements}
