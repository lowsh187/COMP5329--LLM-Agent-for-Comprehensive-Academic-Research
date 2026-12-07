"""Create a secret-free, offline P0 baseline manifest and reproducibility records."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import shutil
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile


ROOT = Path(__file__).resolve().parents[1]
HISTORICAL = ROOT / "backend" / "baselines" / "20261123-p0"
SOURCE_DIRS = (
    "backend/app/", "backend/prompts/", "backend/rubrics/", "backend/skills/",
    "backend/tests/", "backend/experiments/", "frontend/src/", "scripts/",
)
SOURCE_FILES = {
    ".dockerignore", ".gitattributes", ".gitignore", "README.md",
    "compose.yaml", "compose.local.yaml", "backend/Dockerfile",
    "backend/.env.example", "backend/.env.rag.sample", "backend/model_catalog.json",
    "backend/requirements.txt", "backend/requirements-reranker.txt",
    "backend/data/agent_policy.json", "backend/data/agent_training_topics.json",
    "frontend/index.html", "frontend/package.json", "frontend/package-lock.json",
    "frontend/tsconfig.json", "frontend/vite.config.ts", "deploy/.env.example",
    "deploy/Dockerfile", "deploy/Caddyfile", "deploy/Caddyfile.local", "deploy/init-db.sh",
}


def run(*args: str) -> str:
    return subprocess.run(args, cwd=ROOT, check=True, capture_output=True, text=True, encoding="utf-8").stdout


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def record(path: Path) -> dict:
    return {"path": path.relative_to(ROOT).as_posix(), "bytes": path.stat().st_size, "sha256": sha256(path)}


def source_input(name: str) -> bool:
    return name in SOURCE_FILES or (
        name.startswith(SOURCE_DIRS)
        and Path(name).suffix in {".py", ".sql", ".txt", ".md", ".json", ".tsx", ".ts", ".css", ".ps1"}
        and not any(part.startswith(".") for part in Path(name).parts)
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="New directory for the baseline")
    args = parser.parse_args()
    output = args.output.resolve()
    if not output.is_relative_to(ROOT):
        parser.error("--output must be inside the repository")
    output.mkdir(parents=True, exist_ok=False)
    tracked = run("git", "ls-files", "-z").rstrip("\0").split("\0")
    untracked = run("git", "ls-files", "--others", "--exclude-standard", "-z").rstrip("\0").split("\0")
    source = {ROOT / item for item in tracked + untracked if source_input(item)}
    snapshots = set((ROOT / "backend/data/retrieval_snapshots").glob("*.json"))
    replay = HISTORICAL / "replay-cases.json"
    archive = output / "baseline-inputs.zip"
    files = []
    with ZipFile(archive, "x", compression=ZIP_DEFLATED) as bundle:
        for path in sorted(source | snapshots | {replay}):
            if not path.is_file() or not path.resolve().is_relative_to(ROOT):
                continue
            name = path.relative_to(ROOT).as_posix()
            content = path.read_bytes()
            bundle.writestr(name, content)
            files.append({"path": name, "bytes": len(content), "sha256": hashlib.sha256(content).hexdigest()})

    env_names = sorted(name for name in os.environ if any(token in name for token in ("RESEARCH_", "LLM_", "EMBEDDING_", "DATABASE_")))
    usage = shutil.disk_usage(ROOT)
    manifest = {
        "schema": "research-agent-p0-baseline-v2",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "git": {
            "branch": run("git", "branch", "--show-current").strip(),
            "head": run("git", "rev-parse", "HEAD").strip(),
            "status_porcelain": run("git", "-c", "core.quotePath=false", "status", "--short").splitlines(),
        },
        "evaluation_scope": {
            "fixed_evidence": "Replay saved snapshots without external retrieval or paid model calls.",
            "end_to_end": "May refresh or expand evidence; disabled until explicit budget and provider approval.",
        },
        "runtime": {
            "platform": platform.platform(),
            "python": platform.python_version(),
            "cpu": platform.processor() or "unavailable",
            "gpu": "unverified",
            "memory": "unverified",
            "disk_total_bytes": usage.total,
            "disk_free_bytes": usage.free,
            "acceptable_latency": "not_yet_confirmed",
        },
        "configuration": {
            "token_limits_defaults": {"app_without_env": True, "production_compose": False},
            "token_limits_mapping": ["backend/.env.example", "compose.local.yaml", "compose.yaml"],
            "environment_variable_names_only": env_names,
            "secrets_recorded": False,
        },
        "archive": record(archive),
        "files": files,
    }
    (output / "baseline-manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
