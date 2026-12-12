"""Versioned proposal sections and evidence selection for autonomous research."""

import json
import re
from typing import Literal

from pydantic import Field

from app.report_quality import CHINESE_BODY_LIMIT, HEADING, measure_proposal
from app.report_references import CHUNK_CITATION, citation_ids
from app.research_store import content_hash
from app.research_tools import StrictArguments


class SectionReplacement(StrictArguments):
    section_id: str
    text: str = Field(min_length=1)


class SectionPatch(StrictArguments):
    base_version: str
    replacements: list[SectionReplacement] = Field(min_length=1)


class EvidenceComparison(StrictArguments):
    evidence_id: str
    population: str | None
    intervention: str | None
    comparator: str | None
    outcome: str | None
    measurement_time: str | None
    method_and_result: str | None
    role: Literal["direct", "indirect", "counterevidence"]


class GapAssessment(StrictArguments):
    gap: str
    question: str
    significance: str
    prior_work: str
    difference: str
    search_scope: str
    supporting_ids: list[str]
    counterevidence_ids: list[str]
    direct_comparison: Literal["verified", "unknown"]
    unknowns: list[str]
    evidence_comparisons: list[EvidenceComparison]


class Issue(StrictArguments):
    id: str
    field: str
    finding: str
    repair_condition: str
    evidence_ids: list[str]


class StageAssessment(StrictArguments):
    score: int = Field(ge=0, le=100)
    issues: list[Issue]


class DesignAssessment(StrictArguments):
    hypothesis: StageAssessment
    design: StageAssessment


class ReviewTarget(StrictArguments):
    finding_index: int = Field(ge=1)
    section_ids: list[str]
    specification_fields: list[str]
    evidence_ids: list[str]


def writing_budget(language):
    target = 2200 if language != "zh" else int(CHINESE_BODY_LIMIT * 0.88)
    return {"target": target, "sections": {name: target * percent // 100 for name, percent in (
        ("motivation_and_gap", 23), ("question_and_hypotheses", 14), ("methods_and_analysis", 41),
        ("contribution_and_limitations", 15), ("timeline", 7),
    )}}


def evidence_ids(packet):
    return {row["id"] for row in packet.get("items", [])}


def cited_evidence(text):
    return citation_ids(text) | set(CHUNK_CITATION.findall(text.casefold()))


def check_issue_evidence(review, packet):
    known = evidence_ids(packet)
    if (any(not set(issue.evidence_ids) <= known for issue in review.issues)
        or len({issue.id for issue in review.issues}) != len(review.issues)):
        raise ValueError("Invalid intermediate issue evidence or identity")


def sections(proposal):
    headings = list(HEADING.finditer(proposal))
    if not headings:
        return [{"id": "section-0", "heading": "", "text": proposal}]
    result = [{"id": "section-0", "heading": "", "text": proposal[:headings[0].start()]}]
    for index, heading in enumerate(headings, 1):
        end = headings[index].start() if index < len(headings) else len(proposal)
        result.append({"id": f"section-{index}", "heading": heading[0], "text": proposal[heading.end():end]})
    return result


def version(proposal, specification):
    return content_hash([proposal, specification])


def apply_sections(proposal, patch, base_version, allowed_sections, *, preserve_citations=False):
    if patch.base_version != base_version:
        raise ValueError("Patch targets a different proposal version")
    replacements = {}
    for replacement in patch.replacements:
        key, body = replacement.section_id, replacement.text.strip()
        if key in replacements or key not in allowed_sections or not body or HEADING.search(body):
            raise ValueError("Invalid section replacement")
        replacements[key] = body
    result = []
    for row in sections(proposal):
        body = replacements.get(row["id"])
        if body is None:
            result.append(row["heading"] + row["text"])
            continue
        if preserve_citations and cited_evidence(row["text"]) != cited_evidence(body):
            raise ValueError("Compression changed the section's citations")
        result.append(f'{row["heading"]}\n\n{body}\n\n' if row["heading"] else f"{body}\n\n")
    return "".join(result)


def section_input(proposal, language):
    rows = sections(proposal)
    return [{**row, "body_count": measure_proposal(row["heading"] + row["text"], language)["count"]}
            for row in rows if row["text"].strip()]


def select_evidence(items, query, *, required=(), counterevidence=(), max_items=9, max_bytes=16000,
                    diversify=False):
    """Rank optional evidence, with exact cited and counterevidence IDs taking priority."""
    words = set(re.findall(r"[^\W_]{3,}", query.casefold()))
    required = set(required)
    counterevidence = set(counterevidence)

    def rank(row):
        identities = {row["id"], row.get("paper_id")}
        terms = set(re.findall(r"[^\W_]{3,}", json.dumps(row, ensure_ascii=False).casefold()))
        return (not bool(identities & (required | counterevidence)),
                not bool(identities & counterevidence), not bool(row.get("text")), -len(words & terms))

    result = []
    seen = set()
    ordered = sorted(items, key=rank)
    if diversify:
        source_counts = {}
        def source_order(row):
            source = row.get("paper_id") or row["id"]
            position = source_counts.get(source, 0)
            source_counts[source] = position + 1
            return not bool({row["id"], row.get("paper_id")} & (required | counterevidence)), position
        ordered.sort(key=source_order)
    for row in ordered:
        # A paper citation needs at least one excerpt. Exact chunk IDs are selected individually.
        pinned = row["id"] in required or row["id"] in counterevidence or (
            row.get("paper_id") in required | counterevidence and row["paper_id"] not in seen
        )
        if pinned or (len(result) < max_items and
                      len(json.dumps([*result, row], ensure_ascii=False).encode()) <= max_bytes):
            result.append(row)
            seen.update({row["id"], row.get("paper_id")})
    return result
