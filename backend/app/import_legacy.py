import argparse
import asyncio
import json
import sys
from collections import Counter
from pathlib import Path
from uuid import UUID

from pydantic import ValidationError
from psycopg.types.json import Jsonb

from app.job_store import transaction
from app.models import Paper, ResearchResult
from app.research_store import content_hash, object_id, store_run, store_snapshot
from app.storage import DATA_DIR


def legacy_paths(root: Path) -> list[Path]:
    return [
        *sorted((root / "retrieval_snapshots").glob("*.json")),
        *sorted((root / "runs").glob("*.json")),
        *sorted((root / "cache").rglob("*.json")),
        *[path for path in (root / "agent_policy.json", root / "agent_training_topics.json") if path.is_file()],
    ]


def valid_papers(values: object) -> list[Paper] | None:
    if not isinstance(values, list):
        return None
    try:
        return [Paper.model_validate(item) for item in values]
    except ValidationError:
        return None


async def import_files(root: Path, check_only: bool) -> None:
    counts: Counter = Counter()
    for path in legacy_paths(root):
        key = path.relative_to(root).as_posix()
        kind = key.split("/", 1)[0]
        try:
            data = json.loads(path.read_text(encoding="utf-8-sig"))
        except (UnicodeError, json.JSONDecodeError):
            print(f"Invalid JSON: {key}", file=sys.stderr)
            counts["invalid_json"] += 1
            continue

        snapshot_id = None
        papers = None
        snapshot = None
        run = None
        run_id = None
        if kind == "retrieval_snapshots" and isinstance(data, dict):
            snapshot_id = str(data.get("snapshot_id") or path.stem)
            papers = valid_papers(data.get("papers"))
            snapshot = data
        elif kind == "cache":
            papers = valid_papers(data)
            if papers is not None:
                snapshot_id = str(object_id("legacy-cache", key))
                snapshot = {"snapshot_id": snapshot_id, "legacy_cache": key, "papers": data}
        elif kind == "runs":
            try:
                run = ResearchResult.model_validate(data)
            except ValidationError:
                pass
            if run is not None:
                try:
                    run_id = UUID(run.run_id) if run.run_id else object_id("legacy-run", key)
                except ValueError:
                    run_id = object_id("legacy-run", key)
                run.run_id = str(run_id)

        normalized = run_id is not None or (snapshot_id is not None and papers is not None)
        counts[f"{kind}:{'normalized' if normalized else 'archive_only'}"] += 1
        if check_only:
            continue

        async with transaction() as connection:
            await connection.execute("SELECT pg_advisory_xact_lock(7053203)")
            digest = content_hash(data)
            existing = await (await connection.execute(
                "SELECT content_hash FROM legacy_imports WHERE legacy_id = %s", (key,),
            )).fetchone()
            if existing:
                if existing["content_hash"] != digest:
                    raise ValueError(f"Previously imported source has changed: {key}")
                counts["already_imported"] += 1
                continue
            if run_id and run:
                await store_run(connection, run_id, run)
            if snapshot_id and snapshot is not None and papers is not None:
                await store_snapshot(connection, snapshot_id, snapshot, papers)
            mapped_id = str(run_id or snapshot_id) if normalized else None
            await connection.execute(
                "INSERT INTO legacy_imports (legacy_id, content_hash, object_id, payload) VALUES (%s, %s, %s, %s)",
                (key, digest, mapped_id, Jsonb(data)),
            )
    for kind, count in sorted(counts.items()):
        print(f"{kind}: {count}")
    if counts["invalid_json"]:
        raise SystemExit(1)


def main() -> None:
    parser = argparse.ArgumentParser(description="Import archived Research Agent JSON into PostgreSQL.")
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--check", action="store_true", help="Validate files without connecting to PostgreSQL")
    args = parser.parse_args()
    with asyncio.Runner(loop_factory=asyncio.SelectorEventLoop if sys.platform == "win32" else None) as runner:
        runner.run(import_files(args.data_dir, args.check))


if __name__ == "__main__":
    main()
