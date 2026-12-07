import asyncio
import json
import unittest
from contextlib import asynccontextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from app.fallback import fallback_stage_outputs
from app.job_execution import JobAborted
from app.models import LLMCallMetrics
from app.review_experiment import EXISTING_CHECKS, SPECIALTY_CHECKS, bootstrap_interval, main, prepare_case, run_trial, schedule_reviews, summarize
from app.job_execution import config_version
from app.research_store import content_hash
from app.storage import write_json
from app.rubric import RUBRIC_CRITERIA


class ReviewExperimentTest(unittest.IsolatedAsyncioTestCase):
    async def test_resume_skips_saved_successes_and_unknown_outcomes(self):
        cases = [{
            "snapshot_id": str(index), "topic": f"Topic {index}",
            "stage_data": {"proposal": "Frozen draft"},
            "prompts": {key: "Frozen prompt" for key in EXISTING_CHECKS}, "abstracts": [],
        } for index in range(8)]
        bundle = {"config_version": config_version(), "cases": cases, "cases_hash": content_hash(cases)}
        with TemporaryDirectory() as temp:
            directory = Path(temp)
            source = directory / "input.json"
            output = directory / "results"
            output.mkdir()
            write_json(source, bundle)
            write_json(output / "experiment.json", {
                "config_version": config_version(), "cases_hash": bundle["cases_hash"],
                "review_model": "stub", "split": "development", "repeats": 2, "variants": "ABCD",
            })
            for index, case in enumerate(cases, 1):
                for repeat in (1, 2):
                    for variant in "ABCD":
                        write_json(output / f"{index:02d}-{repeat}-{variant}.json", {
                            "variant": variant, "repeat": repeat, "snapshot_id": case["snapshot_id"],
                            "error": "interrupted_outcome_unknown", "latency_ms": 0,
                            "peak_review_concurrency": 0, "prompt_tokens": 0, "completion_tokens": 0,
                        })
            args = SimpleNamespace(prepare=False, input=source, output=output, review_model="stub", resume=True)
            with patch("app.review_experiment.run_trial", new_callable=AsyncMock) as run:
                await main(args)
                run.assert_not_awaited()
            summary = json.loads((output / "summary.json").read_bytes())
            self.assertEqual(summary["A"]["failures"], 16)
            self.assertEqual(summary["B_vs_A"]["complete_pairs"], 0)
            self.assertTrue((output / "human_review.csv").exists())

    def test_summary_counts_missing_pairs_and_aggregates_repeats_by_topic(self):
        rows = []
        for topic, values in (("one", (2, 4)), ("two", (6, 8))):
            for repeat, gain in enumerate(values, 1):
                for variant, score in (("A", 70), ("B", 70 + gain)):
                    rows.append({
                        "variant": variant, "snapshot_id": topic, "repeat": repeat,
                        "latency_ms": 100, "peak_review_concurrency": 1,
                        "prompt_tokens": 10, "completion_tokens": 5,
                        "review": {"weighted_total": score},
                    })
        result = summarize(rows)
        self.assertEqual(result["B_vs_A"]["complete_pairs"], 4)
        self.assertEqual(result["B_vs_A"]["mean_topic_score_gain"], 5)
        self.assertEqual(result["B_vs_A"]["topic_score_gain_ci95"], [3, 7])
        self.assertEqual(result["C"], {"trials": 0})
        self.assertIsNone(bootstrap_interval([3]))

    async def test_prepare_captures_existing_prompts_from_the_normal_draft_pipeline(self):
        calls = []

        class DraftStub:
            async def complete_json(self, system, prompt, *, stage):
                calls.append(stage)
                if stage in ("research_problem_blueprint", "blueprint_compliance_check"):
                    return {stage: {"check": "retained"}}
                return {stage: "A draft with an explicit comparison."}

        @asynccontextmanager
        async def session(**_):
            yield DraftStub(), None

        with patch("app.review_experiment.model_session", new=session):
            case = await prepare_case({"snapshot_id": "stub", "topic": "Test a comparison", "papers": []})
        self.assertEqual(set(case["prompts"]), set(EXISTING_CHECKS))
        for key in EXISTING_CHECKS:
            self.assertNotIn(key, calls)
            self.assertIn(case["stage_data"]["proposal"], case["prompts"][key])

    async def test_four_variants_share_the_same_revision_and_blind_review(self):
        calls = []
        draft = "Original draft."
        stages = {**fallback_stage_outputs("A fixed research topic"), "proposal": draft}
        case = {
            "topic": "A fixed research topic", "stage_data": stages,
            "prompts": {key: f"Frozen input for {key}" for key in EXISTING_CHECKS},
            "evidence": "P1: Verbatim excerpt.", "context": "Frozen context.",
            "abstracts": ["P1: Identical evidence for all reviews."],
        }

        class Stub:
            def __init__(self):
                self.calls = []

            async def complete_json(self, system, prompt, *, stage):
                calls.append((stage, prompt))
                await asyncio.sleep(0)
                self.calls.append(LLMCallMetrics(
                    stage=stage, operation="completion", model="stub", prompt_tokens=10,
                    completion_tokens=5, total_tokens=15,
                ))
                if stage in EXISTING_CHECKS:
                    return {stage: "Retain the strongest feasible comparison."}
                if stage in SPECIALTY_CHECKS:
                    return {"edits": [{"location": draft, "basis": "Available data", "change": "Clarify the comparison"}]}
                if stage == "proposal_revision":
                    return {"revised_proposal": "An improved draft."}
                if stage == "proposal_revision_verification":
                    return {"required_content_preserved": True, "changed_claims_supported": True}
                return {"criterion_scores": [
                    {"criterion": criterion.name, "score": criterion.weight} for criterion in RUBRIC_CRITERIA
                ]}

        @asynccontextmanager
        async def session(**_):
            yield Stub(), SimpleNamespace(used_tokens=0)

        trials = []
        inputs = []
        with patch("app.review_experiment.model_session", new=session):
            for variant, expected in zip("ABCD", (1, 2, 1, 2), strict=True):
                calls.clear()
                trial = await run_trial(case, variant, "stub")
                self.assertNotIn("error", trial)
                self.assertEqual(trial["peak_review_concurrency"], expected)
                self.assertEqual(trial["review"]["weighted_total"], 100)
                self.assertEqual(trial["prompt_tokens"], 50)
                self.assertEqual(trial["proposal"], "An improved draft.")
                inputs.append(calls[:2])
                trials.append({**trial, "variant": variant, "repeat": 1, "snapshot_id": "frozen"})
        self.assertEqual(inputs[0], inputs[1])
        self.assertEqual(inputs[2], inputs[3])
        self.assertEqual(summarize(trials)["B_vs_A"]["mean_topic_score_gain"], 0)

    async def test_parallel_failure_preserves_budget_error_and_waits_for_sibling(self):
        finished = []

        async def review(key):
            if key == EXISTING_CHECKS[0]:
                raise JobAborted("model_budget_exhausted")
            await asyncio.sleep(0)
            finished.append(key)
            return "review"

        with self.assertRaisesRegex(JobAborted, "model_budget_exhausted"):
            await schedule_reviews("B", review)
        self.assertEqual(finished, [EXISTING_CHECKS[1]])
