"""Frozen evidence replays for the legacy baseline and Scheme A."""

import json
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock
from uuid import uuid4

from app.autonomous import audit_read_evidence
from app.claim_ledger import build_claim_ledger
from app.expansion_ranking import gap_rows, sufficient
from app.fulltext import pdf_availability
from app.job_execution import JobExecution
from app.models import Paper
from app.rag import relevance
from app.report_quality import add_claim_audit, assess_report, invalid_review_defects
from app.research_tools import ResearchTools, ToolAction


BACKEND = Path(__file__).resolve().parents[1]
CASES = json.loads((BACKEND / "tests/fixtures/d2-fixed-evidence.json").read_text(encoding="utf-8"))["cases"]


def source(case):
    return json.loads((BACKEND / case["source"]).read_text(encoding="utf-8-sig"))


def delivery(case, items=None, *, v4=False):
    inputs = case["input"]
    evidence = inputs["evidence"] if items is None else items
    specification = SimpleNamespace(evidence_ids=[item["id"] for item in evidence],
                                    question="", hypothesis="", methodology="", metrics=[])
    review = SimpleNamespace(high_impact_defects=[], revision_needed=False, unresolved_requirements=[])
    return assess_report(inputs["proposal"], specification, {"items": evidence}, "evidence_ready", review, v4=v4)


class FixedEvidenceTest(unittest.TestCase):
    def test_offensive_vs_defensive(self):
        case = CASES["offensive-vs-defensive"]
        frozen = source(case)
        papers = [Paper.model_validate(frozen["candidates"][i]) for i in case["input"]["background_indices"]]
        rows = gap_rows(papers, frozen["topic"], frozen["queries"], frozen["purpose"])
        self.assertEqual(sufficient(rows, case["input"]["minimum_eligible"]), case["expected"]["gap_sufficient"])

    @unittest.expectedFailure
    def test_legacy_dataset_attribution(self):
        case = CASES["dataset-attribution"]
        self.assertEqual(delivery(case)["status"], case["expected"]["status"])

    @unittest.expectedFailure
    def test_legacy_absence_unknown(self):
        case = CASES["absence-unknown"]
        self.assertEqual(delivery(case)["status"], case["expected"]["status"])

    def test_review_width_error(self):
        case = CASES["review-width-error"]
        inputs = case["input"]
        rejected = invalid_review_defects([inputs["incorrect"], inputs["correct"]])
        self.assertEqual(inputs["incorrect"] in rejected, case["expected"]["reject_incorrect"])
        self.assertEqual(inputs["correct"] in rejected, case["expected"]["reject_correct"])

    def test_noninferiority_rule(self):
        case = CASES["noninferiority-rule"]
        for proposal in (
            case["input"]["proposal"],
            case["input"]["proposal"].replace(" will establish", "\nwill establish"),
        ):
            with self.subTest(proposal=proposal):
                result = delivery({**case, "input": {**case["input"], "proposal": proposal}}, v4=True)
                self.assertEqual(result["status"], case["expected"]["status"])
                self.assertIn("noninferiority_decision_rule_mismatch", result["warnings"])

        valid_proposal = ("Noninferiority will be declared when the confidence bound exceeds the prespecified margin (P1). "
                          "A two-sided test of equality is secondary and a p-value above 0.05 is inconclusive.")
        valid = delivery({**case, "input": {**case["input"], "proposal": valid_proposal}}, v4=True)
        self.assertEqual(valid["status"], "ready")

    def test_missing_abstract(self):
        case = CASES["missing-abstract"]
        frozen = source(case)
        for paper_id in case["input"]["ids"]:
            with self.subTest(paper_id=paper_id):
                paper = Paper.model_validate(frozen["papers"][int(paper_id[1:]) - 1])
                self.assertEqual(paper.evidence_scope, case["expected"]["evidence_scope"])
                self.assertEqual(relevance(paper, paper.title)[0], case["expected"]["admitted_as_evidence"])

    def test_no_downloadable_body(self):
        case = CASES["no-downloadable-body"]
        paper = Paper.model_validate(case["input"]["paper"])
        self.assertEqual(pdf_availability(paper), case["expected"]["pdf_status"])
        result = delivery(case, [{"id": "P1", "source_type": "abstract", "abstract": paper.abstract}])
        self.assertEqual(result["evidence_status"], case["expected"]["evidence_status"])
        self.assertEqual(result["status"], case["expected"]["status"])

    def test_resource_unknown(self):
        case = CASES["resource-unknown"]
        result = delivery(case, v4=True)
        self.assertEqual(result["status"], case["expected"]["status"])
        self.assertIn("unverified_research_resource_guarantee", result["warnings"])

        qualified = {**case, "input": {**case["input"], "proposal": (
            "We will replicate the public benchmark methodology (P1), conditional on securing GPU allocation "
            "and confirming access to the restricted evaluation data."
        )}}
        self.assertEqual(delivery(qualified, v4=True)["status"], "ready")


class FixedEvidenceReadTest(unittest.IsolatedAsyncioTestCase):
    async def audit_delivery(self, case, papers, evidence, claims):
        # Replace the model response only; run the production audit, source validation, ledger and gate.
        model = AsyncMock()
        model.complete_json.return_value = {"claims": claims}
        proposal = case["input"]["proposal"]
        execution = JobExecution(uuid4(), [], AsyncMock())
        audits = await audit_read_evidence(model, execution, proposal, papers, evidence)
        model.complete_json.assert_awaited_once()
        self.assertIsNotNone(audits)
        ledger = build_claim_ledger(proposal, papers, audits, "completed", "d8-frozen")
        for entry in ledger.entries:
            self.assertEqual(proposal[entry.proposal_start:entry.proposal_end], entry.claim)
        quality = delivery(case, evidence, v4=True)
        add_claim_audit(quality, ledger)
        return quality, ledger

    async def test_scheme_a_dataset_attribution(self):
        case = CASES["dataset-attribution"]
        inputs = case["input"]
        passage = inputs["evidence"][0]["text"]
        bad = inputs["proposal"]
        valid = "The source evaluated the 2017 dataset release (P9)."
        case = {**case, "input": {**inputs, "proposal": f"{bad} {valid}"}}
        papers = [Paper(title=f"Frozen source {i}", authors=[], abstract="", url=f"https://example.invalid/{i}") for i in range(1, 10)]
        evidence = [{"id": "C9", "paper_id": "P9", "kind": "paragraph", "page": 1, "start": 0, "text": passage}]
        claims = [{"claim": claim, "verdict": "supported", "paper_id": "P9", "chunk_id": "C9", "excerpt": passage}
                  for claim in (bad, valid)]
        result, ledger = await self.audit_delivery(case, papers, evidence, claims)
        self.assertEqual(result["status"], case["expected"]["status"])
        self.assertEqual([entry.verdict for entry in ledger.entries], ["insufficient", "supported"])
        self.assertIsNone(ledger.entries[0].source)
        self.assertEqual(ledger.entries[1].source.paper_id, "P9")
        self.assertIn("claims_need_verification", result["warnings"])

    async def test_scheme_a_absence_unknown(self):
        case = CASES["absence-unknown"]
        inputs = case["input"]
        abstract, body = inputs["evidence"]
        missing, randomized = inputs["proposal"].split(" (P1). ", 1)
        missing += " (P1)."
        papers = [
            Paper(title="Protocol source", authors=[], abstract=abstract["abstract"], url="https://example.invalid/1"),
            Paper(title="Study design source", authors=[], abstract="", url="https://example.invalid/2"),
        ]
        evidence = [abstract, {"id": "C2", "paper_id": "P2", "kind": "paragraph",
                               "page": 1, "start": 0, "text": body["text"]}]
        claims = [
            {"claim": missing, "verdict": "supported", "paper_id": "P1", "excerpt": abstract["abstract"]},
            {"claim": randomized, "verdict": "supported", "paper_id": "P2", "chunk_id": "C2", "excerpt": body["text"]},
        ]
        result, ledger = await self.audit_delivery(case, papers, evidence, claims)
        self.assertEqual(result["status"], case["expected"]["status"])
        self.assertEqual([entry.verdict for entry in ledger.entries], ["insufficient", "supported"])
        self.assertIsNone(ledger.entries[0].source)
        self.assertIn("claims_need_verification", result["warnings"])

    async def test_scheme_a_no_downloadable_body(self):
        case = CASES["no-downloadable-body"]
        paper = Paper.model_validate(case["input"]["paper"])
        evidence = [{"id": "P1", "source_type": "abstract", "abstract": paper.abstract}]
        claims = [{"claim": case["input"]["proposal"], "verdict": "supported", "paper_id": "P1", "excerpt": paper.abstract}]
        result, ledger = await self.audit_delivery(case, [paper], evidence, claims)
        self.assertEqual(pdf_availability(paper), case["expected"]["pdf_status"])
        self.assertEqual(result["evidence_status"], case["expected"]["evidence_status"])
        self.assertEqual(result["status"], "limited")
        self.assertEqual(ledger.entries[0].source.scope, "abstract")
        self.assertIsNone(ledger.entries[0].source.chunk_id)

    async def test_conflicting_feedback(self):
        case = CASES["conflicting-feedback"]
        tools = ResearchTools(JobExecution(uuid4(), [], AsyncMock()), source(case), [])
        result = await tools.call(ToolAction(
            tool="read_papers", arguments={"ids": case["input"]["ids"]}, reason="Read both results",
        ))
        self.assertEqual([item["id"] for item in result["items"]], case["expected"]["read_ids"])
        for paper, phrase in zip(result["items"], case["input"]["effect_phrases"], strict=True):
            self.assertIn(phrase, paper["abstract"])

        papers = [Paper.model_validate(paper) for paper in source(case)["papers"]]
        positive = "One simulated study improved retention by 8 percentage points (P1)."
        negative = "The matched replication reduced retention by 6 percentage points (P2)."
        qualified = f"{positive} {negative} The matched results disagree."
        claimed_effects = [
            {"claim": claim, "verdict": "supported", "paper_id": f"P{index}", "excerpt": papers[index - 1].abstract}
            for index, claim in enumerate((positive, negative), start=1)
        ]
        evidence = result["items"]
        quality, ledger = await self.audit_delivery(
            {**case, "input": {"proposal": qualified}}, papers, evidence, claimed_effects)
        self.assertEqual([entry.source.paper_id for entry in ledger.entries], ["P1", "P2"])
        self.assertEqual([entry.verdict for entry in ledger.entries], ["supported", "supported"])
        self.assertEqual(quality["status"], "limited")

        aggregate = "All matched studies found that automated feedback improved retention (P1, P2)."
        reviewer = [{"claim": aggregate, "verdict": "contradicted", "paper_id": "P2", "excerpt": papers[1].abstract}]
        quality, ledger = await self.audit_delivery(
            {**case, "input": {"proposal": aggregate}}, papers, evidence, reviewer)
        self.assertEqual(ledger.entries[0].verdict, "contradicted")
        self.assertIn("claims_contradicted", quality["warnings"])
        self.assertEqual(quality["status"], "needs_revision")

    async def test_truncated_reading(self):
        case = CASES["truncated-reading"]
        inputs = case["input"]
        ids = inputs["ids"]
        papers = [{"title": f"Calibration paper {paper_id}", "abstract": inputs["abstract_sentence"] * inputs["repeat"],
                   "url": f"https://example.invalid/{paper_id}"} for paper_id in ids]
        tools = ResearchTools(JobExecution(uuid4(), [], AsyncMock()), {"snapshot_id": "d2-reading", "papers": papers}, [])
        pending = ids
        arguments = {"ids": ids}
        read = []
        for page in range(len(ids)):
            result = await tools.call(ToolAction(
                tool="read_papers", arguments=arguments, reason="Read all requested abstracts",
                return_bytes=inputs["return_bytes"],
            ))
            if page == 0:
                self.assertEqual(result["truncated"], case["expected"]["first_read_truncated"])
            returned = [item["id"] for item in result["items"]]
            self.assertTrue(returned, "The continuation must make progress")
            self.assertEqual(returned + result["omitted_ids"], pending)
            read.extend(returned)
            pending = result["omitted_ids"]
            self.assertEqual(result["continuation"]["complete"], not pending)
            if not pending:
                break
            self.assertEqual(result["continuation"]["tool"], "read_papers")
            arguments = result["continuation"]["arguments"]
        self.assertEqual(read == ids and not pending, case["expected"]["all_ids_after_continuation"])
