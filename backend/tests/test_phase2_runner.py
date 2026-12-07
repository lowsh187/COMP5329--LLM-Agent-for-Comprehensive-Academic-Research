import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from app.phase2_runner import read_config, run
from app.review_experiment import EXISTING_CHECKS


CONFIG = Path(__file__).resolve().parent.parent / "experiments" / "phase2.json"


class Phase2RunnerTest(unittest.IsolatedAsyncioTestCase):
    async def test_full_64_trial_run_exports_results_and_resume_makes_no_calls(self):
        config = read_config(CONFIG)

        async def prepare(snapshot, **_):
            return {
                "snapshot_id": snapshot["snapshot_id"], "topic": snapshot["topic"],
                "stage_data": {"proposal": "Frozen draft"},
                "prompts": {key: "Frozen input" for key in EXISTING_CHECKS},
                "abstracts": [], "preparation_calls": [],
            }

        async def trial(case, variant, reviewer_model):
            return {
                "proposal": "Final draft", "latency_ms": 100, "review_ms": 40,
                "peak_review_concurrency": 2 if variant in "BD" else 1,
                "prompt_tokens": 10, "completion_tokens": 5,
                "review": {"weighted_total": 80 + (variant != "A")},
            }

        with (
            TemporaryDirectory() as temp,
            patch("app.model_options.resolve_options"),
            patch("app.model_options.connection_for", return_value={"base_url": "https://test.invalid", "api_key": "test-only"}),
            patch("app.review_experiment.prepare_case", new_callable=AsyncMock, side_effect=prepare) as preparation,
            patch("app.review_experiment.run_trial", new_callable=AsyncMock, side_effect=trial) as trials,
            patch("builtins.print"),
        ):
            output = Path(temp) / "experiment"
            args = SimpleNamespace(output=output, live=False, resume=False)
            self.assertEqual(await run(args, config), 0)
            self.assertFalse(output.exists())
            preparation.assert_not_awaited()
            trials.assert_not_awaited()
            args.live = True
            self.assertEqual(await run(args, config), 0)
            self.assertEqual(preparation.await_count, 8)
            self.assertEqual(trials.await_count, 64)
            completion = json.loads((output / "completion.json").read_bytes())
            self.assertEqual(completion["scored_trials"], 64)
            self.assertTrue((output / "trials.csv").exists())
            self.assertTrue((output / "report.md").exists())
            self.assertTrue((output / "results" / "human_review.csv").exists())
            (output / "preparation" / "01.steps.json").write_text("[]", encoding="utf-8")
            args.resume = True
            self.assertEqual(await run(args, config), 0)
            self.assertEqual(preparation.await_count, 8)
            self.assertEqual(trials.await_count, 64)
            with self.assertRaisesRegex(ValueError, "changed"):
                await run(args, {**config, "temperature": 0.6})

    async def test_interrupted_preparation_is_not_repeated_on_resume(self):
        config = read_config(CONFIG)
        with (
            TemporaryDirectory() as temp,
            patch("app.model_options.resolve_options"),
            patch("app.model_options.connection_for", return_value={"base_url": "https://test.invalid", "api_key": "test-only"}),
            patch("app.review_experiment.prepare_case", new_callable=AsyncMock, side_effect=TimeoutError) as prepare,
            patch("builtins.print"),
        ):
            args = SimpleNamespace(output=Path(temp), live=True, resume=False)
            with self.assertRaises(TimeoutError):
                await run(args, config)
            args.resume = True
            with self.assertRaisesRegex(ValueError, "unknown/failed"):
                await run(args, config)
            self.assertEqual(prepare.await_count, 1)

    def test_config_rejects_mistyped_and_secret_fields(self):
        config = read_config(CONFIG)
        with TemporaryDirectory() as temp:
            path = Path(temp) / "config.json"
            for bad in ({**config, "temperature": float("nan")}, {**config, "token_budget": -1}, {**config, "api_key": "secret"}):
                path.write_text(json.dumps(bad), encoding="utf-8")
                with self.assertRaises(ValueError):
                    read_config(path)
