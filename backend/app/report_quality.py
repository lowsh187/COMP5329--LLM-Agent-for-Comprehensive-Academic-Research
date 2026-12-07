"""Local evidence and delivery checks; these do not certify scientific correctness."""
import re


def invalid_review_defects(defects):
    """Reject only deterministic reviewer errors; scientific judgement remains external."""
    invalid = []
    for defect in defects:
        text = defect.casefold().replace("−", "-")
        widths = re.findall(r'(?:\+/-|±)\s*(\d+(?:\.\d+)?)', text)
        if len(widths) >= 2 and any(word in text for word in ("narrower", "tighter", "smaller")):
            first, second = map(float, widths[:2])
            if first > second:
                invalid.append(defect)
    return invalid


def citation_ids(text):
    return set(re.findall(r'\bP[1-9]\d*\b', text))


def assess_report(proposal, specification, evidence, stop_reason, review):
    items = evidence['items']
    known = {row['id'] for row in items}
    cited = citation_ids(proposal)
    if cited - known:
        raise ValueError('Final report cites paper IDs that were not read')
    if not set(specification.evidence_ids) <= known:
        raise ValueError('Final specification cites evidence that was not read')
    body = [row['id'] for row in items if row.get('text') and row.get('source_type') != 'abstract']
    warnings = []
    if stop_reason != 'evidence_ready':
        warnings.append('planning_stopped_without_evidence_ready')
    if not body:
        warnings.append('abstract_only_evidence' if items else 'no_read_evidence')
    if not cited:
        warnings.append('no_inline_paper_citations')
    if evidence.get('omitted_ids'):
        warnings.append('read_evidence_omitted_from_context')
    # Narrow guard for the concrete error observed in the last run. A full statistical review remains model/human work.
    for match in re.finditer(r'falsifi(?:ed|cation)', proposal, re.I):
        sentence = proposal[match.start():match.start()+650].casefold()
        if 'statistically indistinguishable' in sentence or 'not statistically significant' in sentence:
            warnings.append('nonsignificance_used_as_falsification')
            break
    if review.high_impact_defects or review.revision_needed:
        warnings.append('review_defects_remain')
    invalid_defects = invalid_review_defects(review.high_impact_defects)
    if invalid_defects:
        warnings.append('invalid_review_assertion')
    if review.unresolved_requirements:
        warnings.append('unresolved_design_requirements')
    return {'version': 'report-quality-v2', 'status': 'needs_revision' if warnings else 'ready',
            'warnings': warnings, 'evidence_status': 'body_evidence_read' if body else 'abstract_only' if items else 'none',
            'read_paper_ids': sorted(k for k in known if re.fullmatch(r'P[1-9]\d*', k)),
            'read_body_ids': sorted(body), 'cited_paper_ids': sorted(cited),
            'citation_check': 'read_ids_validated_only', 'semantic_claim_audit': 'not_performed',
            'human_verified': False, 'invalid_review_defects': invalid_defects,
            'unresolved_requirements': review.unresolved_requirements}
