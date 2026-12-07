from hashlib import sha256
import unittest
from unittest.mock import AsyncMock

from app.claim_ledger import build_claim_ledger, legacy_claim_evidence
from app.models import Paper, ResearchResult
from app.pipeline import audit_claims
from app.research_store import content_hash, object_id


class ClaimLedgerTest(unittest.IsolatedAsyncioTestCase):
    async def test_audit_classifies_claims_and_requires_an_exact_source(self):
        paper = Paper(
            title="Evaluation study", authors=[], abstract="We evaluated the 2017 dataset release.",
            url="https://example.invalid/paper",
        )
        claims = [
            "The authors evaluated the 2017 dataset.",
            "This suggests the published results generalize to 2018.",
            "The authors evaluated only the 2018 release.",
            "We hypothesize that the measured effect will replicate.",
            "We plan to run a matched comparison.",
        ]
        proposal = "评估。 " + " ".join(claims)
        rows = [
            {"claim": claims[0], "claim_type": "literature_fact", "verdict": "supported", "paper_id": "P1", "excerpt": paper.abstract},
            {"claim": claims[1], "claim_type": "inference", "verdict": "supported", "paper_id": "P1", "excerpt": "Invented quote."},
            {"claim": claims[2], "claim_type": "literature_fact", "verdict": "contradicted", "paper_id": "P1", "excerpt": paper.abstract},
            {"claim": claims[3], "claim_type": "hypothesis", "verdict": "supported", "paper_id": "P1", "excerpt": paper.abstract},
            {"claim": claims[4], "claim_type": "proposed_design", "verdict": "not_applicable"},
        ]
        llm = AsyncMock()
        llm.complete_json.return_value = {"claims": rows}
        audited = await audit_claims(llm, proposal, paper.abstract, [paper])
        ledger = build_claim_ledger(proposal, [paper], audited, "completed", "frozen-snapshot")
        self.assertEqual(ledger.proposal_sha256, sha256(proposal.encode("utf-8")).hexdigest())
        self.assertEqual([item.verdict for item in ledger.entries],
                         ["supported", "insufficient", "contradicted", "not_applicable", "not_applicable"])
        self.assertEqual([proposal[item.proposal_start:item.proposal_end] for item in ledger.entries], claims)
        location = ledger.entries[2].source
        self.assertEqual(location.paper_version_id, str(object_id("version", content_hash(paper.model_dump(mode="json")))))
        self.assertEqual(paper.abstract[location.start:location.end], location.excerpt)
        self.assertTrue(all(ledger.entries[index].source is None for index in (1, 3, 4)))
        self.assertIsNone(legacy_claim_evidence(audited)[2].excerpt)
        llm.complete_json.assert_awaited_once()

    async def test_invalid_chunk_does_not_fall_back_to_matching_abstract(self):
        claim = "The analysis used both dataset releases."
        paper = Paper(title="Study", authors=[], abstract=claim, url="https://example.invalid/paper")
        llm = AsyncMock()
        llm.complete_json.return_value = {"claims": [{
            "claim": claim, "claim_type": "literature_fact", "verdict": "supported",
            "paper_id": "P1", "chunk_id": "unselected", "excerpt": claim,
        }]}
        audited = await audit_claims(llm, claim, claim, [paper], fulltext_chunks=[])
        ledger = build_claim_ledger(claim, [paper], audited, "completed", None)
        self.assertEqual(ledger.entries[0].verdict, "insufficient")
        self.assertIsNone(ledger.entries[0].source)

    def test_old_result_and_unavailable_audit_are_distinguishable(self):
        payload = {"topic": "Legacy run", "papers": [], "proposal": "Saved result", "evaluation": {
            "clarity": 3, "logic": 3, "novelty": 3, "feasibility": 3, "literature_alignment": 3,
        }}
        self.assertIsNone(ResearchResult.model_validate(payload).claim_ledger)
        ledger = build_claim_ledger(payload["proposal"], [], [], "unavailable", None)
        result = ResearchResult.model_validate({**payload, "claim_ledger": ledger})
        loaded = ResearchResult.model_validate_json(result.model_dump_json())
        self.assertEqual(loaded.claim_ledger.audit_status, "unavailable")
        self.assertEqual(loaded.claim_ledger.entries, [])
