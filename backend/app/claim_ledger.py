"""Build the claim ledger from validated evidence audit results."""

import re
from hashlib import sha256

from app.models import (
    ClaimAuditStatus,
    ClaimEvidence,
    ClaimLedger,
    ClaimLedgerEntry,
    ClaimSourceLocation,
    ClaimType,
    ClaimVerdict,
    Paper,
)
from app.research_store import content_hash, object_id


class AuditedClaim(ClaimEvidence):
    claim_type: ClaimType
    verdict: ClaimVerdict


YEAR = re.compile(r"(?<!\d)(?:19|20)\d{2}(?!\d)")
STRONG_NEGATION = re.compile(
    r"\b(?:never|(?:did|do|does|was|were|is|are|has|have|had) not|"
    r"no (?:published |public |available )?(?:study|studies|protocol|protocols|evidence|data))\b"
    r"|(?:未曾|从未|没有|未公开|未发布|不存在)",
    re.IGNORECASE,
)


def constrain_autonomous_claims(audited: list[AuditedClaim]) -> list[AuditedClaim]:
    """Downgrade directly supported claims when required literal evidence is missing."""
    checked = []
    for row in audited:
        if row.verdict == "supported" and row.excerpt and (
            set(YEAR.findall(row.claim)) - set(YEAR.findall(row.excerpt))
            or (STRONG_NEGATION.search(row.claim) and not STRONG_NEGATION.search(row.excerpt))
        ):
            row = AuditedClaim(
                claim=row.claim, claim_type=row.claim_type, verdict="insufficient",
                status="needs_verification", semantic_reviewed=True,
            )
        checked.append(row)
    return checked


def build_claim_ledger(
    proposal: str, papers: list[Paper], audited: list[AuditedClaim],
    audit_status: ClaimAuditStatus, snapshot_id: str | None,
) -> ClaimLedger:
    papers_by_id = {f"P{index}": paper for index, paper in enumerate(papers, start=1)}
    entries = []
    for row in audited:
        start = proposal.find(row.claim)
        if start < 0:
            continue
        source = None
        paper = papers_by_id.get(row.paper_id) if row.paper_id else None
        if paper and row.excerpt and row.quote_matched:
            fulltext = row.evidence_scope == "fulltext"
            source = ClaimSourceLocation(
                paper_id=row.paper_id,
                paper_version_id=str(object_id("version", content_hash(paper.model_dump(mode="json")))),
                scope=row.evidence_scope,
                excerpt=row.excerpt,
                start=row.source_start if fulltext else row.abstract_start,
                end=row.source_end if fulltext else row.abstract_end,
                chunk_id=row.fulltext_chunk_id,
                page=row.page,
                page_end=row.page_end,
                source_spans=row.source_spans,
            )
        entries.append(ClaimLedgerEntry(
            claim=row.claim, claim_type=row.claim_type, verdict=row.verdict,
            proposal_start=start, proposal_end=start + len(row.claim), source=source,
        ))
    return ClaimLedger(
        audit_status=audit_status, proposal_sha256=sha256(proposal.encode("utf-8")).hexdigest(),
        retrieval_snapshot_id=snapshot_id, entries=entries,
    )


def legacy_claim_evidence(audited: list[AuditedClaim]) -> list[ClaimEvidence]:
    rows = []
    for row in audited:
        if row.verdict == "not_applicable":
            continue
        if row.verdict == "contradicted":
            # Existing readers understand an unverified claim. Counterevidence belongs to the ledger.
            rows.append(ClaimEvidence(
                claim=row.claim, status="needs_verification", paper_id=row.paper_id,
                source_located=True, quote_matched=True, semantic_reviewed=True, semantic_support=False,
            ))
        else:
            rows.append(row)
    return rows
