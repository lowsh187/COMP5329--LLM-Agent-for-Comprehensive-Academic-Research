"""Library maintenance. Embedding generation requires an explicit --live."""

import argparse
import asyncio
import json
from datetime import datetime, timezone
from pathlib import Path

from app import rag_store
from app.embedding_store import input_hash, profile_for
from app.job_store import transaction
from app.literature_clustering import paper_text
from app.llm_client import LLMClient
from app.models import Paper
from app.retrieval_metrics import evaluate


async def main(args):
    if args.command == "evaluate":
        data = json.loads(args.input.read_text(encoding="utf-8-sig"))
        print(json.dumps([{"query": row["query"], **evaluate(row["retrieved"], row["grades"], args.k)} for row in data], indent=2))
        return
    if args.command == "status":
        async with transaction() as connection:
            counts = {}
            for name in ("rag_documents", "rag_document_heads", "rag_embeddings", "rag_candidate_pools", "rag_rankings"):
                counts[name] = (await (await connection.execute(f"SELECT count(*) AS n FROM {name}")).fetchone())["n"]
            counts["pgvector"] = await rag_store.vector_enabled(connection)
        print(json.dumps(counts, indent=2))
    elif args.command == "import":
        count = skipped = 0
        for path in sorted(args.directory.rglob("*.json")):
            try:
                data = json.loads(path.read_text(encoding="utf-8-sig"))
                items = data.get("papers", []) if isinstance(data, dict) else []
                papers = [paper for item in items if (paper := Paper.model_validate(item)).source != "Local fallback"]
            except (ValueError, TypeError):
                skipped += 1
                continue
            if papers:
                try:
                    fetched_at = datetime.strptime(path.name[:16], "%Y%m%dT%H%M%SZ").replace(tzinfo=timezone.utc)
                except ValueError:
                    fetched_at = datetime.fromtimestamp(path.stat().st_mtime, timezone.utc)
                await rag_store.ingest(papers, fetched_at=fetched_at)
                count += len(papers)
        print(json.dumps({"paper_records_processed": count, "invalid_files": skipped}))
    elif args.command == "embed":
        if not 1 <= args.limit <= 10000:
            raise ValueError("Limit must be between 1 and 10000")
        profile, _ = profile_for(args.model)
        async with transaction() as connection:
            rows = await (await connection.execute(
                """SELECT d.version_id,p.payload FROM rag_document_heads h JOIN rag_documents d ON d.version_id=h.version_id
                   JOIN paper_versions p ON p.id=d.version_id
                   WHERE d.evidence_scope='abstract' AND NOT EXISTS(
                     SELECT 1 FROM rag_document_embeddings e WHERE e.version_id=d.version_id AND e.profile_id=%s)
                   ORDER BY d.version_id LIMIT %s""", (profile, args.limit),
            )).fetchall()
        print(f"Missing vectors for this profile (up to limit): {len(rows)}")
        if not args.live:
            print("Check only. Add --live to call the embedding provider.")
            return
        client = LLMClient(embedding_model=args.model)
        client.cache_embeddings = True
        try:
            for start in range(0, len(rows), 20):
                batch = rows[start:start+20]
                texts = [paper_text(Paper.model_validate(row["payload"])) for row in batch]
                await client.embed_texts(texts, stage="library_backfill")
                await rag_store.link_vectors([row["version_id"] for row in batch], profile, [input_hash(text) for text in texts])
                print(f"Saved {min(start+20,len(rows))}/{len(rows)}")
        finally:
            await client.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("status")
    command = commands.add_parser("import")
    command.add_argument("--directory", type=Path, required=True)
    command = commands.add_parser("embed")
    command.add_argument("--model", required=True)
    command.add_argument("--limit", type=int, default=100)
    command.add_argument("--live", action="store_true")
    command = commands.add_parser("evaluate")
    command.add_argument("--input", type=Path, required=True)
    command.add_argument("--k", type=int, default=5)
    asyncio.run(main(parser.parse_args()))
