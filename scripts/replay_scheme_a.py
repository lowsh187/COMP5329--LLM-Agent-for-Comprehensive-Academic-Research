"""Replay the ten frozen Scheme A cases and archive the tested inputs."""

import argparse
import hashlib
import json
import os
import platform
import sys
import unittest
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from freeze_p0_baseline import ROOT, run, sha256, source_input


FIXTURES = ROOT / "backend/tests/fixtures/d2-fixed-evidence.json"
SYNC = "test_d2_fixed_evidence.FixedEvidenceTest"
ASYNC = "test_d2_fixed_evidence.FixedEvidenceReadTest"
AUTONOMOUS = "test_autonomous.AutonomousTest"
CASE_TESTS = {
    "offensive-vs-defensive": [f"{SYNC}.test_offensive_vs_defensive"],
    "conflicting-feedback": [f"{ASYNC}.test_conflicting_feedback"],
    "dataset-attribution": [f"{ASYNC}.test_scheme_a_dataset_attribution"],
    "absence-unknown": [f"{ASYNC}.test_scheme_a_absence_unknown"],
    "review-width-error": [f"{SYNC}.test_review_width_error",
                           f"{AUTONOMOUS}.test_revision_gate_keeps_readable_reports_and_rejects_invalid_reviews"],
    "noninferiority-rule": [f"{SYNC}.test_noninferiority_rule"],
    "truncated-reading": [f"{ASYNC}.test_truncated_reading",
                          f"{AUTONOMOUS}.test_coordinator_resumes_reads_and_reports_the_oversized_id_as_unread"],
    "missing-abstract": [f"{SYNC}.test_missing_abstract"],
    "no-downloadable-body": [f"{ASYNC}.test_scheme_a_no_downloadable_body"],
    "resource-unknown": [f"{SYNC}.test_resource_unknown"],
}


def archive_inputs(destination: Path, cases: dict) -> dict:
    changed = run("git", "ls-files", "-z", "--cached", "--others", "--exclude-standard")
    paths = {ROOT / name for name in changed.split("\0") if name and source_input(name)}
    paths |= {ROOT / "backend" / case["source"] for case in cases.values() if "source" in case}
    paths.add(FIXTURES)
    records = []
    with ZipFile(destination, "x") as archive:
        for path in sorted(paths):
            if not path.is_file():
                continue
            name = path.relative_to(ROOT).as_posix()
            data = path.read_bytes()
            archive.writestr(ZipInfo(name), data, compress_type=ZIP_DEFLATED)
            records.append({"path": name, "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()})
    return {"file": destination.name, "sha256": sha256(destination), "members": records}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="New directory for the report and input archive")
    args = parser.parse_args()
    output = args.output.resolve()
    if not output.is_relative_to(ROOT):
        parser.error("--output must be inside the repository")
    if output.exists():
        parser.error("--output must be a new directory")

    cases = json.loads(FIXTURES.read_text(encoding="utf-8"))["cases"]
    if cases.keys() != CASE_TESTS.keys() or sum(case["critical"] for case in cases.values()) != 6:
        parser.error("Replay cases and the six critical checks must match the D2 fixture")

    os.environ["RESEARCH_DELIVERY_QUALITY_V4"] = "true"
    sys.path[:0] = [str(ROOT / "backend"), str(ROOT / "backend/tests")]
    results = []
    runner = unittest.TextTestRunner(verbosity=2, buffer=True)
    for case_id, definition in cases.items():
        tests = CASE_TESTS[case_id]
        suite = unittest.defaultTestLoader.loadTestsFromNames(tests)
        result = runner.run(suite)
        passed = (result.wasSuccessful() and result.testsRun == len(tests)
                  and not result.skipped and not result.expectedFailures)
        results.append({"id": case_id, "critical": definition["critical"], "tests": tests,
                        "tests_run": result.testsRun, "passed": passed})

    passed = all(case["passed"] for case in results)
    output.mkdir(parents=True)
    report = {
        "schema": "research-agent-scheme-a-replay-v1",
        "profile": {"RESEARCH_DELIVERY_QUALITY_V4": True, "evidence": "fixed",
                    "retrieval": "offline", "model_responses": "test doubles"},
        "git_head": run("git", "rev-parse", "HEAD").strip(),
        "python": platform.python_version(),
        "cases": results,
        "passed": passed,
    }
    if passed:
        report["inputs"] = archive_inputs(output / "scheme-a-inputs.zip", cases)
    (output / "replay-report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
