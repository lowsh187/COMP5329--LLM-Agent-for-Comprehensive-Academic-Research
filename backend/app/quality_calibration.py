"""Blind, paired scoring of frozen proposals with optional human reference scores."""

import argparse
import asyncio
import json
from hashlib import sha256
from pathlib import Path
from statistics import mean

from app.benchmark import review_final
from app.model_options import connection_for
from app.review_experiment import model_session
from app.rubric import RUBRIC_CRITERIA, STRICT_PHD_RUBRIC

WEIGHTS = {criterion.name: criterion.weight for criterion in RUBRIC_CRITERIA}
RUBRIC_VERSION = sha256(json.dumps([STRICT_PHD_RUBRIC, WEIGHTS]).encode()).hexdigest()


def validate_panel(panel):
    case_ids = set()
    pair_evidence = {}
    for case in panel:
        case_id = case["id"]
        if not isinstance(case_id, str) or not case_id or case_id in case_ids:
            raise ValueError("Calibration cases need unique nonempty IDs.")
        case_ids.add(case_id)
        if any(not isinstance(case[field], str) or not case[field].strip() for field in ("topic", "proposal")):
            raise ValueError("Each case needs a topic and frozen proposal text.")
        evidence = case["evidence"]
        if not isinstance(evidence, list) or not evidence or not all(isinstance(item, str) and item.strip() for item in evidence):
            raise ValueError("Each case needs a frozen evidence packet.")
        if case.get("pair"):
            shared = (case["topic"], evidence)
            if pair_evidence.setdefault(case["pair"], shared) != shared:
                raise ValueError("Paired drafts need an identical topic and evidence packet.")


def score_summary(rows, human):
    summaries = []
    for row in rows:
        first, second = row["reviews"]
        scores = [{item["criterion"]: item["score"] for item in review["rubric_scores"]} for review in (first, second)]
        if not all(set(score) == set(WEIGHTS) for score in scores):
            raise ValueError("Rubric is incomplete in calibration result.")
        actual = human.get(row["id"])
        if actual is not None and (set(actual["scores"]) != set(WEIGHTS) or any(
            type(actual["scores"][key]) not in (float, int) or not 0 <= actual["scores"][key] <= weight
            for key, weight in WEIGHTS.items()
        )):
            raise ValueError("Human rubric must give every criterion a valid score.")
        summaries.append({
            "id": row["id"], "reviewer_difference": first["weighted_total"] - second["weighted_total"],
            "criterion_differences": {criterion: scores[0][criterion] - scores[1][criterion] for criterion in WEIGHTS},
            "human_differences": ([review["weighted_total"] - sum(actual["scores"].values())
                                   for review in (first, second)] if actual is not None else None),
            "missed_defects": ([sorted(set(actual["expected_defects"]) - set(found))
                                for found in actual["reviewer_detected_defects"]]
                               if actual and "expected_defects" in actual and "reviewer_detected_defects" in actual else None),
        })
    matched = [row["human_differences"] for row in summaries if row["human_differences"] is not None]
    return {
        "human_scored_cases": len(matched),
        "mean_absolute_reviewer_difference": mean(abs(row["reviewer_difference"]) for row in summaries) if summaries else None,
        "mean_absolute_error_vs_human": [mean(abs(delta[i]) for delta in matched) for i in range(2)] if matched else None,
        "cases": summaries,
    }


async def run(panel, models, human):
    validate_panel(panel)
    routes = [connection_for(model, "chat") for model in models]
    if any(not route["base_url"] or not route["api_key"] for route in routes):
        raise ValueError("Configure both reviewer models before running paid calibration.")
    if len({route["api_model"].casefold() for route in routes}) != 2:
        raise ValueError("Select two distinct reviewer models.")
    rows = []
    for case in panel:
        resume_data = [case["topic"], case["proposal"], case["evidence"]]
        reviews = []
        for model in models:
            async with model_session(model=model) as (client, _):
                review = await review_final(client, *resume_data)
                trace = client.calls[-1]
                reviews.append({**review.model_dump(mode="json"), "requested_model": model,
                                "reported_model": trace.model, "provider": trace.provider})
        rows.append({
            "id": case["id"], "proposal_sha256": sha256(case["proposal"].encode()).hexdigest(),
            "evidence_sha256": sha256(json.dumps(case["evidence"], ensure_ascii=False).encode()).hexdigest(),
            "reviews": reviews,
        })
    return {"rubric_version": RUBRIC_VERSION, "results": rows, "metrics": score_summary(rows, human)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("panel", type=Path)
    parser.add_argument("--reviewer", action="append", required=True)
    parser.add_argument("--human", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if len(set(args.reviewer)) != 2 or len(args.reviewer) != 2:
        parser.error("Supply exactly two distinct --reviewer values.")
    if args.output.exists():
        parser.error("Choose a fresh output path to preserve earlier reviews.")
    panel = json.loads(args.panel.read_text(encoding="utf-8-sig"))
    human = json.loads(args.human.read_text(encoding="utf-8-sig")) if args.human else {}
    result = asyncio.run(run(panel, args.reviewer, human))
    with args.output.open("x", encoding="utf-8") as output:
        json.dump(result, output, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
