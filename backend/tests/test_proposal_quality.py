import unittest
from types import SimpleNamespace

from app.autonomous import NoninferiorityDesign, PrimaryDesign, ReviewDecision
from app.models import ClaimLedger
from app.quality_calibration import WEIGHTS, score_summary, validate_panel
from app.report_quality import add_claim_audit, assess_report, effects_without_fulltext, measure_proposal, method_review_findings, proposal_delivery_findings
from app.report_references import saved_report_references
from app.rubric import IncompleteRubricError, RUBRIC_CRITERIA, evaluation_from_rubric_response
from app.study_schedule import ConfirmatoryAnalysis, StudySchedule, study_schedule_findings


class ProposalQualityTest(unittest.TestCase):
    def test_primary_arms_and_confirmatory_rule_in_programming_retention_case(self):
        design = PrimaryDesign(
            comparison="Structured automated LLM feedback versus human tutor feedback",
            outcome="Unaided delayed retention", assessment_time="14 days after each block",
        )
        plan = StudySchedule.model_validate({
            "intervention_start_week": 3, "intervention_end_week": 10,
            "primary_arms": ["AUTOMATED", "HUMAN"],
            "sequences": [
                [{"start_week": 3, "duration_weeks": 4, "arm": first, "topic": "Loops"},
                 {"start_week": 7, "duration_weeks": 4, "arm": second, "topic": "Functions"}]
                for first, second in [("HUMAN", "AUTOMATED"), ("AUTOMATED", "HUMAN")]
            ],
            "assessment_anchor": "block_end", "primary_delay_days": 14, "precision_basis": "not_estimated",
            "contrast_within_topic": True,
        })
        spec = SimpleNamespace(primary_design=design, study_schedule=plan, methodology=(
            "Primary contrast averages over prompting cells, sequences and topics. Prespecified fallback: "
            "estimate the arm-by-topic interaction; if |estimate| > 3 percentage points OR its "
            "95% CI excludes zero, the first-period parallel-group analysis becomes the sole confirmatory analysis."
        ))
        self.assertEqual(set(study_schedule_findings(spec)), {
            "primary_confirmatory_arms_mismatch", "confirmatory_analysis_outcome_dependent",
            "schedule_within_topic_contrast_missing",
        })

        plan.allocation_design = "parallel"
        for sequence in plan.sequences:
            sequence[1].arm = sequence[0].arm
        plan.confirmatory_analysis = ConfirmatoryAnalysis(
            assignment_unit="classroom cluster", contrast_scope="parallel_groups",
            included_arms=["AUTOMATED", "HUMAN"], selection_rule="fixed",
        )
        spec.methodology = (
            "Compare structured automated feedback with human tutors. "
            "Prompt variants and arm-by-topic interactions are exploratory."
        )
        self.assertEqual(study_schedule_findings(spec, require_confirmatory=True), [])
        plan.precision_basis = "interval_width"
        self.assertEqual(study_schedule_findings(spec), ["schedule_precision_inputs_missing"])

    def test_evidence_coverage_counts_only_usable_passages_and_abstracts(self):
        spec = SimpleNamespace(primary_design=None, evidence_ids=[], question="", hypothesis="", methodology="", metrics=[])
        quality = assess_report("Study [cite:P1].", spec, {"items": [
            {"id": "P1", "abstract": "Substantive abstract"},
            {"id": "P2", "abstract": ""},
            {"id": "figure", "paper_id": "P2", "text": "OCR text", "kind": "figure_ocr"},
        ]}, "no_new_evidence", ReviewDecision(high_impact_defects=[]), v4=True, snapshot_paper_count=5)
        self.assertEqual(quality["evidence_status"], "abstract_only")
        self.assertEqual(quality["evidence_coverage"], {
            "initial_snapshot_papers": 5, "abstracts_in_context": 1,
            "body_passages_in_context": 0, "papers_with_body_in_context": 0,
        })

    def test_crossover_schedule_checks_interference_and_endpoint_anchor(self):
        plan = StudySchedule.model_validate({
            "intervention_start_week": 3, "intervention_end_week": 14, "primary_arms": ["A", "B"],
            "sequences": [[{"start_week": 3, "duration_weeks": 1, "arm": "A", "topic": "Loops"},
                           {"start_week": 4, "duration_weeks": 1, "arm": "B", "topic": "Loops"}]],
            "assessment_anchor": "block_end", "primary_delay_days": 14, "precision_basis": "interval_width",
            "contrast_within_topic": True,
        })
        design = PrimaryDesign(comparison="A versus B in a crossover", outcome="retention",
                               assessment_time="14 days after each topic",
                               noninferiority=NoninferiorityDesign(contrast="A minus B", population="All students",
                                                                  favorable_direction="higher"))
        spec = SimpleNamespace(primary_design=design, study_schedule=plan)
        self.assertEqual(set(study_schedule_findings(spec, "Test retention 14 days after each block.")), {
            "schedule_weeks_inconsistent", "schedule_retention_window_reexposed", "schedule_primary_timing_mismatch",
        })
        plan.sequences[0][1].start_week = 6
        plan.intervention_end_week = 6
        design.assessment_time = "14 days after each block"
        self.assertEqual(study_schedule_findings(spec, "Test retention two weeks after each block."), [])
        self.assertEqual(study_schedule_findings(
            spec, "Test retention two weeks after each block. The half-width of 1.3 points is adequate."),
            ["schedule_width_claimed_as_power"])

    def test_primary_design_accepts_paraphrase_and_retains_comparator_and_endpoint(self):
        design = PrimaryDesign(
            comparison="Pedagogically-aligned LLM feedback vs human-tutor feedback, same interface and tasks",
            outcome="Delayed programming retention test score (percent correct, isomorphic + transfer items)",
            assessment_time="14 days after final feedback exposure",
        )
        proposal = (
            "Does pedagogically-aligned automated (LLM) feedback yield delayed programming retention, "
            "measured as percent correct on isomorphic and near-transfer items 14 days after final feedback exposure, "
            "that is non-inferior to human-tutor feedback delivered through the same interface on the same tasks?"
        )
        for body, missing in ((proposal, False), (proposal.replace("14 days", "day 14"), False),
                              (proposal.replace("human-tutor", "peer"), True),
                              (proposal.replace("14 days", "28 days"), True)):
            self.assertEqual("primary_design_not_stated" in proposal_delivery_findings(
                body, design, measure_proposal(body, "en")), missing)

    def test_abstract_effect_is_not_covered_by_an_unrelated_fulltext_citation(self):
        body = {"id": "P1", "paper_id": "P1", "text": "Retention data", "kind": "table"}
        proposal = "One result is known [cite:P1]. Study reports code (Cohen's d = 0.92) and report (d = 1.56) [cite:P2]."
        self.assertEqual(effects_without_fulltext(proposal, [body]), ["Cohen's d = 0.92 [P2]", "d = 1.56 [P2]"])
        self.assertEqual(effects_without_fulltext(proposal, [body, {**body, "id": "P2", "paper_id": "P2"}]), [])

    def test_english_body_limit(self):
        design = PrimaryDesign(comparison="arm comparison", outcome="delayed retention")
        prefix = "Arm comparison of delayed retention. "
        for words in (2500, 2501):
            proposal = prefix + "word " * (words - 5) + "\n## References\n" + "reference " * 500
            length = measure_proposal(proposal, "en")
            self.assertEqual(length, {"count": words, "limit": 2500, "unit": "words"})
            self.assertEqual(proposal_delivery_findings(proposal, design, length),
                             ["proposal_exceeds_body_limit"] if words > 2500 else [])

    def test_detects_reversed_noninferiority_bound_in_latest_draft(self):
        bad = (
            "For routine tasks, arm A yields delayed retention non-inferior to arm B "
            "(upper bound of the two-sided 95% CI for A−B below a pre-specified margin)."
        )
        self.assertEqual(method_review_findings(bad), ["noninferiority_decision_rule_mismatch"])
        self.assertEqual(method_review_findings(
            "Non-inferiority only if the CI lies wholly inside the margin."
        ), ["noninferiority_decision_rule_mismatch"])
        for direction, correct, wrong in (("higher", "lower", "upper"), ("lower", "upper", "lower")):
            design = PrimaryDesign(comparison="A against B", outcome="test score", noninferiority=NoninferiorityDesign(
                contrast="A−B", population="routine tasks", favorable_direction=direction))
            rule = f"Noninferiority requires the {correct} bound of the CI for A−B."
            self.assertEqual(method_review_findings(rule, design), [])
            self.assertEqual(method_review_findings(rule.replace(correct, wrong), design),
                             ["noninferiority_decision_rule_mismatch"])

    def test_partial_or_invalid_scores_have_no_total(self):
        rows = [{"criterion": item.name, "score": 0} for item in RUBRIC_CRITERIA]
        self.assertEqual(evaluation_from_rubric_response({"criterion_scores": rows}).weighted_total, 0)
        for invalid in (rows[:-1], rows + rows[0:1], [*rows[:-1], {**rows[-1], "score": "NaN"}]):
            with self.assertRaises(IncompleteRubricError):
                evaluation_from_rubric_response({"criterion_scores": invalid})

    def test_primary_hypothesis_population_matches_confirmatory_analysis(self):
        draft = (
            "Falsifiable hypothesis. For routine tasks among low-to-mid mastery students, A improves retention.\n"
            "The confirmatory contrast is A−B, estimated at the marginal mastery distribution; "
            "the mastery-specific contrasts are secondary."
        )
        self.assertIn("primary_hypothesis_population_mismatch", method_review_findings(draft))
        self.assertNotIn("primary_hypothesis_population_mismatch", method_review_findings(
            draft.replace("estimated at the marginal mastery distribution", "estimated among low-to-mid mastery students")))

    def test_body_counts_reader_sections_and_excludes_bibliography(self):
        proposal = (
            "# Title\n## 0. What Changed in This Revision\n"
            "Matched source comparison and outcome change on day 28. [cite:P1]\n"
            "## References\nhttps://example.org " + "bibliography " * 2100 + "\n"
            "## Appendix\nShort text"
        )
        design = PrimaryDesign(comparison="matched source comparison", outcome="outcome change", assessment_time="day 28")
        length = measure_proposal(proposal, "en")
        self.assertLess(length["count"], 25)
        self.assertEqual(proposal_delivery_findings(proposal, design, length), ["proposal_contains_internal_sections"])
        wrong_timing = proposal.replace("day 28", "day 14")
        self.assertIn("primary_design_not_stated", proposal_delivery_findings(wrong_timing, design, length))
        self.assertEqual(measure_proposal("研究 P99 metric", "zh"), {"count": 4, "limit": 4000, "unit": "mixed_chinese"})

    def test_catches_observed_decision_errors_and_precision_arithmetic(self):
        original = (
            "*Falsified if* the drop-difference CI excludes zero in the predicted direction.\n"
            "*Falsified if* the lower bound of the 95% CI falls below -5pp. Non-inferiority is assessed.\n"
            "Effective n = 324, giving a two-sided 95% CI half-width of roughly 5-6pp "
            "for a between-arm proportion difference near 0.5."
        )
        self.assertEqual(method_review_findings(original), [
            "hypothesis_decision_direction_conflict", "noninferiority_interval_conflict", "two_arm_precision_overstated",
        ])
        corrected = (
            "H4 is supported if the interval excludes zero in the predicted direction.\n"
            "Noninferiority is inconclusive if the interval crosses -5pp.\n"
            "Effective n = 324, giving a 95% CI half-width of roughly 11pp for a between-arm proportion difference near 0.5."
        )
        self.assertEqual(method_review_findings(corrected), [])

    def test_uncorroborated_numeric_source_blocks_delivery(self):
        ledger = ClaimLedger(audit_status="completed", proposal_sha256="test")
        quality = {"version": "report-quality-v4", "warnings": []}
        add_claim_audit(quality, ledger, proposal="P2 reports Cohen's d = 0.92 for code quality.")
        self.assertEqual(quality["unchecked_attributed_effects"], 1)
        self.assertEqual(quality["status"], "needs_revision")

    def test_saved_bindings_use_only_read_passages_and_preserve_unicode(self):
        read_id = "106d4b26-8825-54e1-b585-e648b58e1b95"
        unread_id = "106d4b26-8825-54e1-b585-e648b58e1b96"
        text = "延迟 — 3 × 10⁻²"
        rows = [
            {"name": "tool:search_document_evidence", "output": {"items": [{"id": unread_id, "paper_id": "P1", "text": "Unread"}]}},
            {"name": "tool:read_evidence", "output": {"items": [{"id": read_id, "paper_id": "P1", "page": 4, "text": text}]}},
        ]
        result = {"papers": [{}], "proposal": f"[cite:{read_id}] [cite:{unread_id}] P1"}
        refs = saved_report_references(result, rows)
        self.assertEqual(set(refs), {"P1", read_id})
        self.assertEqual(refs[read_id]["excerpt"], text)
        self.assertEqual(refs[read_id]["page"], 4)

    def test_blind_calibration_requires_shared_input_and_reports_human_error(self):
        case = {"topic": "Feedback", "proposal": "Draft", "evidence": ["Same"], "pair": "pair"}
        validate_panel([{**case, "id": "A"}, {**case, "id": "B"}])
        with self.assertRaisesRegex(ValueError, "identical"):
            validate_panel([{**case, "id": "A"}, {**case, "id": "B", "evidence": ["Different"]}])
        def review(scale):
            scores = [{"criterion": name, "score": weight * scale} for name, weight in WEIGHTS.items()]
            return {"weighted_total": sum(item["score"] for item in scores), "rubric_scores": scores}

        rows = [{"id": "A", "reviews": [review(.6), review(.8)]}]
        human = {"A": {"scores": {name: weight * .7 for name, weight in WEIGHTS.items()},
                      "expected_defects": ["precision"], "reviewer_detected_defects": [[], ["precision"]]}}
        metrics = score_summary(rows, human)
        self.assertEqual(metrics["human_scored_cases"], 1)
        self.assertEqual(metrics["mean_absolute_reviewer_difference"], 20)
        self.assertEqual(metrics["mean_absolute_error_vs_human"], [10, 10])
        self.assertEqual(metrics["cases"][0]["missed_defects"], [["precision"], []])
