"""One-command development experiment. No model calls unless --live is supplied."""

import argparse
import asyncio
import csv
import json
import math
import os
import sys
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace


def read_config(path):
    config = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    required = {
        "generation_model", "embedding_model", "evaluation_model", "temperature", "token_budget",
        "preparation_call_budget", "output_tokens", "trial_timeout_seconds", "request_timeout_seconds",
    }
    if not isinstance(config, dict) or set(config) != required:
        raise ValueError("Configuration must contain exactly the fields in experiments/phase2.json")
    for name in ("generation_model", "embedding_model", "evaluation_model"):
        if not isinstance(config[name], str) or not config[name].strip():
            raise ValueError(f"Invalid {name}")
    for name in required - {"generation_model", "embedding_model", "evaluation_model", "temperature"}:
        if type(config[name]) is not int or config[name] <= 0:
            raise ValueError(f"{name} must be a positive integer")
    if type(config["temperature"]) not in (int, float) or not math.isfinite(config["temperature"]) or not 0 <= config["temperature"] <= 2:
        raise ValueError("Temperature must be between 0 and 2")
    if config["token_budget"] < 4 * config["output_tokens"]:
        raise ValueError("Token budget is too small for review, revision, verification and evaluation")
    return config


def apply_config(config):
    # Apply before importing app modules: Settings is immutable and initialized on import.
    from dotenv import load_dotenv

    load_dotenv(Path(__file__).resolve().parent.parent / ".env", encoding="utf-8-sig")
    os.environ.update({
        "LLM_MODEL": config["generation_model"],
        "EMBEDDING_MODEL": config["embedding_model"],
        "RESEARCH_DEFAULT_GENERATION_MODEL": config["generation_model"],
        "RESEARCH_DEFAULT_REVIEWER_MODEL": config["generation_model"],
        "RESEARCH_DEFAULT_EMBEDDING_MODEL": config["embedding_model"],
        "LLM_TEMPERATURE": str(config["temperature"]),
        "RESEARCH_JOB_TOKEN_BUDGET": str(config["token_budget"]),
        "RESEARCH_JOB_CALL_BUDGET": str(config["preparation_call_budget"]),
        "RESEARCH_JOB_OUTPUT_TOKENS": str(config["output_tokens"]),
        "RESEARCH_JOB_TIMEOUT_SECONDS": str(config["trial_timeout_seconds"]),
        "LLM_TIMEOUT_SECONDS": str(config["request_timeout_seconds"]),
    })


@contextmanager
def output_lock(directory):
    # OS locks are released even if the process/container dies. The file may remain.
    with (directory / ".runner.lock").open("a+b") as stream:
        stream.seek(0)
        stream.write(b"0")
        stream.flush()
        stream.seek(0)
        try:
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise ValueError("Another runner is using this output directory") from exc
        try:
            yield
        finally:
            if os.name == "nt":
                stream.seek(0)
                msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(stream.fileno(), fcntl.LOCK_UN)


async def prepare_inputs(directory, snapshots, version):
    from app.review_experiment import EXISTING_CHECKS, prepare_case
    from app.research_store import content_hash
    from app.storage import write_json

    cases = []
    for index, snapshot in enumerate(snapshots, 1):
        path = directory / "preparation" / f"{index:02d}.json"
        if path.exists():
            record = json.loads(path.read_bytes())
            if record.get("snapshot_hash") != content_hash(snapshot):
                raise ValueError("Preparation snapshot changed")
            if record.get("status") != "completed":
                raise ValueError(f"Preparation {index} has an unknown/failed outcome; inspect {path} before starting a new experiment")
            case = record["case"]
            if record.get("case_hash") != content_hash(case):
                raise ValueError("Saved preparation was modified")
            print(f"Preparation {index}/8: reused", flush=True)
        else:
            record = {"snapshot_hash": content_hash(snapshot), "status": "interrupted_outcome_unknown"}
            write_json(path, record)
            print(f"Preparation {index}/8: generating frozen draft", flush=True)
            try:
                case = await prepare_case(snapshot, checkpoint_path=path.with_suffix(".steps.json"))
                if (not case["stage_data"]["proposal"].strip()
                    or set(case["prompts"]) != set(EXISTING_CHECKS)
                    or any(call.get("error_type") for call in case["preparation_calls"])):
                    raise ValueError("Incomplete preparation or a provider failure during preparation")
            except (Exception, asyncio.CancelledError) as exc:
                # Do not save provider exception messages, which can contain request details.
                write_json(path, {**record, "error_type": type(exc).__name__,
                                  "calls": getattr(exc, "model_calls", [])})
                raise
            write_json(path, {**record, "status": "completed", "case": case, "case_hash": content_hash(case)})
        cases.append(case)
    bundle = {"config_version": version, "cases": cases, "cases_hash": content_hash(cases), "split": "development"}
    if len(cases) == 8:
        write_json(directory / "frozen.json", bundle)


def export_report(directory, plan):
    from app.storage import write_json

    result_dir = directory / "results"
    rows = [json.loads(path.read_bytes()) for path in sorted(result_dir.glob("??-?-?.json"))]
    fields = ["snapshot_id", "repeat", "variant", "score", "error", "latency_ms", "review_ms", "prompt_tokens", "completion_tokens", "revision_applied"]
    with (directory / "trials.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({**{name: row.get(name, "") for name in fields}, "score": row.get("review", {}).get("weighted_total", "")})
    summary = json.loads((result_dir / "summary.json").read_bytes())
    totals = {
        "expected_trials": 64, "recorded_trials": len(rows),
        "scored_trials": sum("review" in row for row in rows),
        "failed_trials": sum("error" in row for row in rows),
        "unknown_trials": sum(row.get("error") == "interrupted_outcome_unknown" for row in rows),
        "preparation_calls": sum(len(json.loads(path.read_bytes()).get("case", {}).get("preparation_calls", []))
                                 for path in (directory / "preparation").glob("??.json")),
    }
    write_json(directory / "completion.json", totals)
    lines = ["# Phase 2 development experiment", "", "Model configuration:", "", "```json", json.dumps(plan["settings"], indent=2), "```", "",
             f"Scored: {totals['scored_trials']}/64; failed: {totals['failed_trials']}; unknown: {totals['unknown_trials']}.", "",
             "| Variant | Trials | Mean score | p50 ms | p95 ms | Failure rate |", "|---|---:|---:|---:|---:|---:|"]
    for variant in "ABCD":
        item = summary[variant]
        lines.append(f"| {variant} | {item.get('trials', 0)} | {item.get('mean_score')} | {item.get('p50_ms')} | {item.get('p95_ms')} | {item.get('failure_rate')} |")
    lines += ["", "Paired comparisons (averaged within topic):", "", "```json", json.dumps({key: value for key, value in summary.items() if "_vs_" in key}, indent=2), "```", "",
              "Review results/human_review.csv manually. Keep human_review_key.json away from reviewers.",
              "Token limits are not a currency spending cap. Check provider billing for actual charges.",
              "These 8 development topics do not establish held-out quality gains."]
    (directory / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Completed: {totals['scored_trials']}/64 scored, {totals['failed_trials']} failed, {totals['unknown_trials']} unknown", flush=True)
    return totals


async def run(args, config):
    from app.benchmark import load_cases
    from app.job_execution import config_version
    from app.model_options import connection_for, resolve_options
    from app.models import ResearchRequest
    from app.research_store import content_hash
    from app.review_experiment import main as compare
    from app.storage import write_json

    snapshots = [case for case in load_cases() if case["snapshot_id"] != "controlled-conflicting-feedback-5"][:8]
    resolve_options(ResearchRequest(topic="Preflight model configuration", generation_model=config["generation_model"],
                                   reviewer_model=config["evaluation_model"], embedding_model=config["embedding_model"],
                                   temperature=config["temperature"]))
    for model, kind in ((config["generation_model"], "chat"), (config["evaluation_model"], "chat"), (config["embedding_model"], "embedding")):
        route = connection_for(model, kind)
        if not route["base_url"] or not route["api_key"]:
            raise ValueError(f"Provider is not configured for {model}")
    plan = {
        "config_version": config_version(), "settings": config, "split": "development",
        "cases": [{"snapshot_id": case["snapshot_id"], "topic": case["topic"], "snapshot_hash": content_hash(case)} for case in snapshots],
        "variants": "ABCD", "repeats": 2, "trial_count": 64,
        "nominal_token_ceiling_including_preparation": 72 * config["token_budget"],
    }
    print(json.dumps(plan, ensure_ascii=False, indent=2), flush=True)
    if not args.live:
        print("CHECK ONLY: no model requests made. Add -Live (PowerShell) or --live (Python) to execute.", flush=True)
        return 0
    args.output.mkdir(parents=True, exist_ok=True)
    with output_lock(args.output):
        manifest_path = args.output / "plan.json"
        if manifest_path.exists():
            if not args.resume:
                raise ValueError("Output already contains an experiment; use --resume or a new directory")
            if json.loads(manifest_path.read_bytes()) != plan:
                raise ValueError("Experiment models, code, snapshots or budgets changed; use a new output directory")
        else:
            if args.resume:
                raise ValueError("No saved experiment to resume")
            if any(path.name != ".runner.lock" for path in args.output.iterdir()):
                raise ValueError("Choose an empty output directory")
            write_json(manifest_path, plan)
        frozen = args.output / "frozen.json"
        if getattr(args, "prepare_one", False):
            await prepare_inputs(args.output, snapshots[:1], plan["config_version"])
            print("First case prepared and saved. Continue with --live --resume to reuse it and prepare the remaining cases.", flush=True)
            return 0
        if not frozen.exists():
            await prepare_inputs(args.output, snapshots, plan["config_version"])
        results = args.output / "results"
        if results.exists() and not (results / "experiment.json").exists():
            raise ValueError("Results directory is incomplete; inspect it before continuing")
        await compare(SimpleNamespace(prepare=False, input=frozen, output=results, review_model=config["evaluation_model"], resume=results.exists()))
        totals = export_report(args.output, plan)
        return 0 if totals["scored_trials"] == 64 and totals["failed_trials"] == 0 else 2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--live", action="store_true", help="Make paid model calls")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--prepare-one", action="store_true", help="Prepare and save only the first development draft; do not run A-D trials")
    args = parser.parse_args()
    try:
        config = read_config(args.config)
        apply_config(config)
        with asyncio.Runner(loop_factory=asyncio.SelectorEventLoop if sys.platform == "win32" else None) as runner:
            return runner.run(run(args, config))
    except (Exception, asyncio.CancelledError) as exc:
        print(f"Experiment stopped: {type(exc).__name__}. "
              + (str(exc) if isinstance(exc, ValueError) else "Inspect saved records; provider errors are not printed to protect credentials."), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
