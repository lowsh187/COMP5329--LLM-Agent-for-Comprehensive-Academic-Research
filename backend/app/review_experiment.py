import argparse
import asyncio
import csv
import json
import math
import random
import sys
from contextlib import asynccontextmanager
from pathlib import Path
from statistics import mean, median
from time import perf_counter
from uuid import uuid4

from app.benchmark import load_cases, review_final
from app.config import settings
from app.job_execution import JobAborted, JobExecution, config_version, current_execution
from app.literature_clustering import cluster_literature, format_literature_themes
from app.llm_client import LLMClient
from app.models import Paper
from app.pipeline import (
    SYSTEM_PROMPT, apply_proposal_revision, extract_stage_value, format_evidence_notes,
    generate_evidence_notes, run_llm_stages,
)
from app.prompts import load_prompt
from app.research_store import content_hash
from app.storage import write_json

EXISTING_CHECKS = ("bad_proposal_pattern_detector", "evidence_claim_alignment")
SPECIALTY_CHECKS = ("experiment_design_review", "evidence_and_contribution_review")
VARIANTS = "ABCD"


@asynccontextmanager
async def model_session(*, token_budget=None, call_budget=None, model=None, progress=None, save=None):
    async def retain(_progress):
        pass

    execution = JobExecution(uuid4(), progress or [], save or retain, token_budget=token_budget, call_budget=call_budget,
                             strict_model_responses=True)
    token = current_execution.set(execution)
    client = LLMClient(model=model)
    try:
        yield client, execution
    except (Exception, asyncio.CancelledError) as exc:
        exc.model_calls = [call.model_dump(mode="json") for call in client.calls]
        raise
    finally:
        current_execution.reset(token)
        if client.client:
            await client.close()


async def schedule_reviews(variant, review):
    if variant not in tuple(VARIANTS):
        raise ValueError("unknown_review_variant")
    checks = EXISTING_CHECKS if variant in "AB" else SPECIALTY_CHECKS
    if variant in "BD":
        # Wait for both calls on failure, so the next trial starts without leftover requests.
        async def collect(key):
            try:
                return await review(key)
            except (JobAborted, Exception) as exc:
                return exc

        outcomes = await asyncio.gather(*(collect(key) for key in checks))
        for item in outcomes:
            if isinstance(item, BaseException):
                raise item
    else:
        outcomes = [await review(key) for key in checks]
    return dict(zip(checks, outcomes, strict=True))


def validate_edits(data: dict, proposal: str) -> list[dict]:
    edits = data.get("edits")
    if not isinstance(edits, list) or len(edits) > 2:
        raise ValueError("invalid_specialty_review")
    for edit in edits:
        if not isinstance(edit, dict):
            raise ValueError("invalid_specialty_review")
        for field in ("location", "basis", "change"):
            if not isinstance(edit.get(field), str) or not edit[field].strip():
                raise ValueError("invalid_specialty_review")
        if edit["location"] not in proposal:
            raise ValueError("review_location_missing_from_draft")
    return edits


async def prepare_case(snapshot: dict, *, checkpoint_path=None) -> dict:
    papers = [Paper.model_validate(item) for item in snapshot["papers"]]
    prompts = {}

    async def capture(key: str, prompt: str) -> str:
        prompts[key] = prompt
        return ""

    progress = json.loads(checkpoint_path.read_bytes()) if checkpoint_path and checkpoint_path.exists() else []

    async def checkpoint(steps):
        if checkpoint_path:
            write_json(checkpoint_path, steps)

    async with asyncio.timeout(settings.job_timeout_seconds), model_session(progress=progress, save=checkpoint) as (client, _):
        notes = await generate_evidence_notes(client, snapshot["topic"], papers)
        themes = await cluster_literature(client, papers)
        evidence = format_evidence_notes(notes)
        context = "\n\n".join(filter(None, [format_literature_themes(themes), evidence]))
        context += ("\nLimit factual claims about published work to available evidence. "
                    "Treat gaps outside the retrieved evidence as hypotheses to verify.")
        stage_data, _ = await run_llm_stages(
            client, snapshot["topic"], context, papers, capture_review=capture,
        )
        preparation_calls = [call.model_dump(mode="json") for call in getattr(client, "calls", [])]
    return {
        "snapshot_id": snapshot["snapshot_id"], "snapshot_hash": content_hash(snapshot),
        "topic": snapshot["topic"], "stage_data": stage_data, "prompts": prompts,
        "context": context, "evidence": evidence,
        "preparation_calls": preparation_calls,
        "abstracts": [f"P{i}: {paper.abstract}" for i, paper in enumerate(papers, 1) if paper.evidence_scope == "abstract"],
    }


async def run_trial(case: dict, variant: str, reviewer_model: str) -> dict:
    start = perf_counter()
    active = peak = 0
    traces: list[dict] = []
    review_budget = settings.job_token_budget // 4
    final_budget = settings.job_token_budget - 2 * review_budget
    original = case["stage_data"]["proposal"]

    def log(client):
        traces.extend(call.model_dump(mode="json") for call in client.calls)

    async def review(key):
        nonlocal active, peak
        active += 1
        peak = max(peak, active)
        try:
            async with model_session(token_budget=review_budget, call_budget=1) as (client, _):
                try:
                    if key in EXISTING_CHECKS:
                        raw = await client.complete_json(SYSTEM_PROMPT, case["prompts"][key], stage=key)
                        value = extract_stage_value(raw, key)
                        if not value:
                            raise ValueError("missing_review")
                        return value
                    scope = (
                        "Check strongest feasible comparison, data access, confounds and discriminating metrics. "
                        + str(case["stage_data"].get("technical_feasibility", ""))
                        if key == SPECIALTY_CHECKS[0]
                        else "Check factual grounding and the contribution against the closest work. Evidence:\n" + case["evidence"]
                    )
                    prompt = load_prompt("specialty_review.txt").format(
                        topic=case["topic"], draft=original, scope=scope,
                    )
                    raw = await client.complete_json(SYSTEM_PROMPT, prompt, stage=key)
                    return validate_edits(raw, original)
                finally:
                    log(client)
        finally:
            active -= 1

    outcome: dict = {}
    try:
        async with asyncio.timeout(settings.job_timeout_seconds):
            review_start = perf_counter()
            reviews = await schedule_reviews(variant, review)
            outcome["review_ms"] = round((perf_counter() - review_start) * 1000)
            outcome["review_feedback"] = reviews
            stages = dict(case["stage_data"])
            # Give every arm the same revision template and the same two review slots.
            for slot, feedback in zip(EXISTING_CHECKS, reviews.values(), strict=True):
                stages[slot] = feedback if isinstance(feedback, str) else json.dumps(feedback, ensure_ascii=False)
            async with model_session(token_budget=final_budget, call_budget=2) as (client, revision_execution):
                try:
                    revised = await apply_proposal_revision(
                        client, case["topic"], case["context"], stages, case["evidence"],
                        "proposal_revision", critique={"revision_plan": "Use the two review slots and address at most two blocking defects."},
                    )
                finally:
                    log(client)
            outcome["proposal"] = revised["proposal"]
            outcome["revision_applied"] = outcome["proposal"] != original
            if any(call["error_type"] for call in traces):
                outcome["revision_provider_failure"] = True
            remaining = final_budget - revision_execution.used_tokens
            async with model_session(token_budget=remaining, call_budget=1, model=reviewer_model) as (reviewer, _):
                try:
                    evaluation = await review_final(reviewer, case["topic"], outcome["proposal"], case["abstracts"])
                    outcome["review"] = evaluation.model_dump(mode="json")
                finally:
                    log(reviewer)
    except JobAborted as exc:
        outcome["error"] = str(exc)
    except (ValueError, RuntimeError, TimeoutError) as exc:
        outcome["error"] = str(exc) or type(exc).__name__
    outcome.update(
        latency_ms=round((perf_counter() - start) * 1000), peak_review_concurrency=peak, calls=traces,
        prompt_tokens=sum(call["prompt_tokens"] or 0 for call in traces),
        completion_tokens=sum(call["completion_tokens"] or 0 for call in traces),
        missing_usage_calls=sum(call["total_tokens"] is None for call in traces),
        rate_limited=any(call["error_type"] == "RateLimitError" for call in traces),
    )
    return outcome


def summarize(trials: list[dict]) -> dict:
    summary = {}
    for variant in VARIANTS:
        rows = [row for row in trials if row["variant"] == variant]
        if not rows:
            summary[variant] = {"trials": 0}
            continue
        durations = sorted(row["latency_ms"] for row in rows)
        summary[variant] = {
            "trials": len(rows), "failures": sum("error" in row for row in rows),
            "revision_provider_failures": sum(bool(row.get("revision_provider_failure")) for row in rows),
            "p50_ms": median(durations), "p95_ms": durations[math.ceil(.95 * len(durations)) - 1],
            "peak_review_concurrency": max(row["peak_review_concurrency"] for row in rows),
            "mean_prompt_tokens": mean(row["prompt_tokens"] for row in rows),
            "mean_completion_tokens": mean(row["completion_tokens"] for row in rows),
            "failure_rate": sum("error" in row for row in rows) / len(rows),
            "rate_limit_count": sum(bool(row.get("rate_limited")) for row in rows),
            "mean_score": mean(row["review"]["weighted_total"] for row in rows if "review" in row)
                if any("review" in row for row in rows) else None,
        }
    for before, after in ("AB", "AC", "CD", "AD"):
        grouped = {}
        for row in trials:
            key = (row["snapshot_id"], row["repeat"])
            if row["variant"] in (before, after) and "review" in row:
                grouped.setdefault(key, {})[row["variant"]] = row["review"]["weighted_total"]
        by_topic = {}
        for (snapshot_id, _), values in grouped.items():
            if len(values) == 2:
                by_topic.setdefault(snapshot_id, []).append(values[after] - values[before])
        differences = [mean(values) for values in by_topic.values()]
        summary[f"{after}_vs_{before}"] = {
            "paired_topics": len(differences), "complete_pairs": sum(map(len, by_topic.values())),
            "mean_topic_score_gain": mean(differences) if differences else None,
            "median_topic_score_gain": median(differences) if differences else None,
            "topic_score_gain_ci95": bootstrap_interval(differences),
            "topic_differences": {key: mean(values) for key, values in by_topic.items()},
        }
    return summary


def bootstrap_interval(values: list[float]) -> list[float] | None:
    if len(values) < 2:
        return None
    generator = random.Random(5329)
    samples = sorted(mean(generator.choices(values, k=len(values))) for _ in range(2000))
    return [samples[49], samples[1949]]


def validate_bundle(bundle: dict) -> list[dict]:
    cases = bundle["cases"]
    if bundle["config_version"] != config_version() or bundle["cases_hash"] != content_hash(cases):
        raise ValueError("Prepared inputs or execution configuration changed")
    expected = 8 if bundle.get("split", "development") == "development" else 20
    if len(cases) != expected or len({item["snapshot_id"] for item in cases}) != expected:
        raise ValueError(f"Expected {expected} distinct cases")
    for case in cases:
        if set(case["prompts"]) != set(EXISTING_CHECKS) or not case["stage_data"]["proposal"].strip():
            raise ValueError("Incomplete frozen review input")
    return cases


def export_human_review(directory: Path, cases: list[dict], trials: list[dict]) -> None:
    generator = random.Random(5329)
    ordered = list(trials)
    generator.shuffle(ordered)
    lookup = {case["snapshot_id"]: case for case in cases}
    mapping = {}
    with (directory / "human_review.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow([
            "blind_id", "topic", "proposal", "source_abstracts", "task_coverage_0_to_2",
            "unsupported_claim_count", "incorrect_citation_count", "comparison_design_0_to_2",
            "contribution_difference_0_to_2", "reviewer_notes",
        ])
        for index, trial in enumerate(ordered, 1):
            if "proposal" not in trial:
                continue
            blind_id = f"review-{index:03d}"
            case = lookup[trial["snapshot_id"]]
            writer.writerow([blind_id, case["topic"], trial["proposal"], "\n".join(case["abstracts"]), "", "", "", "", "", ""])
            mapping[blind_id] = {
                key: trial[key] for key in ("snapshot_id", "repeat", "variant")
            }
    write_json(directory / "human_review_key.json", mapping)


async def main(args):
    if args.prepare:
        development = [item for item in load_cases() if item["snapshot_id"] != "controlled-conflicting-feedback-5"][:8]
        if args.snapshots:
            selected = json.loads(args.snapshots.read_bytes())
            excluded = {content_hash(item) for item in development}
            excluded_topics = {item["topic"].strip().casefold() for item in development}
            if (
                len(selected) != 20 or len({item["snapshot_id"] for item in selected}) != 20
                or len({item["topic"].strip().casefold() for item in selected}) != 20
                or any(content_hash(item) in excluded or item["topic"].strip().casefold() in excluded_topics for item in selected)
            ):
                raise ValueError("Supply 20 distinct held-out topics and snapshots outside the development set")
        else:
            selected = development
        cases = [await prepare_case(case) for case in selected]
        write_json(args.output, {
            "config_version": config_version(), "cases": cases, "cases_hash": content_hash(cases),
            "split": "holdout" if args.snapshots else "development",
        })
        return
    bundle = json.loads(args.input.read_bytes())
    cases = validate_bundle(bundle)
    manifest = {
        "config_version": config_version(), "cases_hash": bundle["cases_hash"],
        "review_model": args.review_model, "split": bundle.get("split", "development"),
        "repeats": 2, "variants": VARIANTS,
    }
    if args.resume:
        if json.loads((args.output / "experiment.json").read_bytes()) != manifest:
            raise ValueError("Resume configuration differs from the original experiment")
    else:
        args.output.mkdir(parents=True, exist_ok=False)
        write_json(args.output / "experiment.json", manifest)
    trials = []
    for index, case in enumerate(cases):
        for repeat in (1, 2):
            offset = (index + repeat - 1) % len(VARIANTS)
            for variant in VARIANTS[offset:] + VARIANTS[:offset]:
                path = args.output / f"{index + 1:02d}-{repeat}-{variant}.json"
                if path.exists():
                    trial = json.loads(path.read_bytes())
                    if (trial["variant"], trial["repeat"], trial["snapshot_id"]) != (variant, repeat, case["snapshot_id"]):
                        raise ValueError("Saved trial identity mismatch")
                    trials.append(trial)
                    print(f"Trial {index + 1}/{len(cases)}, repeat {repeat}, {variant}: reused", flush=True)
                    continue
                # Persist the intent before any paid call. Interrupted trials require operator review.
                write_json(path, {
                    "variant": variant, "repeat": repeat, "snapshot_id": case["snapshot_id"],
                    "error": "interrupted_outcome_unknown", "latency_ms": 0, "peak_review_concurrency": 0,
                    "prompt_tokens": 0, "completion_tokens": 0,
                })
                print(f"Trial {index + 1}/{len(cases)}, repeat {repeat}, {variant}: running", flush=True)
                trial = await run_trial(case, variant, args.review_model)
                trial.update(variant=variant, repeat=repeat, snapshot_id=case["snapshot_id"])
                trials.append(trial)
                write_json(path, trial)
    write_json(args.output / "summary.json", summarize(trials))
    export_human_review(args.output, cases, trials)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Prepare or run the phase 2 offline A-D review comparison.")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--prepare", action="store_true")
    mode.add_argument("--input", type=Path)
    parser.add_argument("--snapshots", type=Path, help="A JSON array of 20 held-out retrieval snapshots, used with --prepare")
    parser.add_argument("--resume", action="store_true", help="Continue an interrupted comparison without repeating saved trials")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--review-model")
    args = parser.parse_args()
    if not settings.llm_api_key or (args.input and not args.review_model):
        parser.error("Set the model API key and supply --review-model for comparisons")
    if args.output.exists() and not args.resume:
        parser.error("Choose a new output path")
    if args.resume and (not args.input or not args.output.is_dir()):
        parser.error("--resume requires --input and an existing results directory")
    if args.snapshots and not args.prepare:
        parser.error("--snapshots requires --prepare")
    if settings.job_call_budget < 5:
        parser.error("The comparison requires a budget of at least five calls per trial")
    with asyncio.Runner(loop_factory=asyncio.SelectorEventLoop if sys.platform == "win32" else None) as runner:
        runner.run(main(args))
