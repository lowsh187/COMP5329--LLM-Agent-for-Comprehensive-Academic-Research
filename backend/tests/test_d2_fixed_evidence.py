"""Offline P0 replays. Expected failures represent gaps scheduled for P1."""

import json
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock
from uuid import uuid4

from app.expansion_ranking import gap_rows, sufficient
from app.fulltext import pdf_availability
from app.job_execution import JobExecution
from app.models import Paper
from app.rag import relevance
from app.report_quality import assess_report, invalid_review_defects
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
    def test_dataset_attribution(self):
        case = CASES["dataset-attribution"]
        self.assertEqual(delivery(case)["status"], case["expected"]["status"])

    @unittest.expectedFailure
    def test_absence_unknown(self):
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
        self.assertEqual(delivery(case, v4=True)["status"], case["expected"]["status"])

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
        self.assertEqual(delivery(case, v4=True)["status"], case["expected"]["status"])


class FixedEvidenceReadTest(unittest.IsolatedAsyncioTestCase):
    async def test_conflicting_feedback(self):
        case = CASES["conflicting-feedback"]
        tools = ResearchTools(JobExecution(uuid4(), [], AsyncMock()), source(case), [])
        result = await tools.call(ToolAction(
            tool="read_papers", arguments={"ids": case["input"]["ids"]}, reason="Read both results",
        ))
        self.assertEqual([item["id"] for item in result["items"]], case["expected"]["read_ids"])
        for paper, phrase in zip(result["items"], case["input"]["effect_phrases"], strict=True):
            self.assertIn(phrase, paper["abstract"])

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
