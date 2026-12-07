import hashlib
import json
from datetime import datetime, timezone
from typing import Any
from uuid import NAMESPACE_URL, UUID, uuid5

from app.models import Paper, ResearchResult


def object_id(kind: str, key: str) -> UUID:
    return uuid5(NAMESPACE_URL, f"comp5329/{kind}/{key}")


def content_hash(payload: Any) -> str:
    return hashlib.sha256(json.dumps(payload, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


async def store_snapshot(connection: Any, snapshot_id: str, payload: dict, papers: list[Paper]) -> list[UUID]:
    from psycopg.types.json import Jsonb

    inserted = await connection.execute(
        "INSERT INTO retrieval_snapshots (id, payload) VALUES (%s, %s) ON CONFLICT DO NOTHING",
        (snapshot_id, Jsonb(payload)),
    )
    if inserted.rowcount == 0:
        old = await (await connection.execute(
            "SELECT payload FROM retrieval_snapshots WHERE id = %s", (snapshot_id,),
        )).fetchone()
        if old["payload"] != payload:
            raise ValueError(f"Snapshot contents changed for {snapshot_id}")
        rows = await (await connection.execute(
            "SELECT paper_version_id FROM retrieval_snapshot_papers WHERE snapshot_id = %s ORDER BY position",
            (snapshot_id,),
        )).fetchall()
        return [row["paper_version_id"] for row in rows]
    fetched_at = payload.get("retrieved_at")
    if fetched_at:
        try:
            fetched_at = datetime.fromisoformat(fetched_at)
        except ValueError:
            fetched_at = datetime.strptime(fetched_at, "%Y%m%dT%H%M%SZ").replace(tzinfo=timezone.utc)
    else:
        fetched_at = datetime.now(timezone.utc)
    await connection.execute("SELECT pg_advisory_xact_lock(7053202)")
    versions = []
    for position, paper in enumerate(papers, start=1):
        version = await store_paper(connection, paper, fetched_at)
        versions.append(version)
        await connection.execute(
            """INSERT INTO retrieval_snapshot_papers (snapshot_id, position, paper_version_id)
               VALUES (%s, %s, %s)""", (snapshot_id, position, version),
        )
    return versions


async def store_paper(connection: Any, paper: Paper, fetched_at: datetime) -> UUID:
    from psycopg.types.json import Jsonb

    keys = []
    if paper.doi:
        keys.append(f"doi:{paper.doi}")
    if paper.arxiv_id:
        keys.append(f"arxiv:{paper.arxiv_id}")
    if not keys:
        keys.append(f"source:{paper.source}:{paper.url}:{paper.title.casefold()}")
    aliases = await (await connection.execute(
        "SELECT DISTINCT paper_id FROM paper_aliases WHERE identifier = ANY(%s) ORDER BY paper_id", (keys,),
    )).fetchall()
    paper_id = aliases[0]["paper_id"] if aliases else object_id("paper", keys[0])
    await connection.execute("INSERT INTO papers VALUES (%s) ON CONFLICT DO NOTHING", (paper_id,))
    for alias in aliases[1:]:
        previous_id = alias["paper_id"]
        await connection.execute("DELETE FROM rag_document_heads WHERE paper_id=%s", (previous_id,))
        await connection.execute("UPDATE paper_versions SET paper_id = %s WHERE paper_id = %s", (paper_id, previous_id))
        await connection.execute("UPDATE paper_aliases SET paper_id = %s WHERE paper_id = %s", (paper_id, previous_id))
    for key in keys:
        await connection.execute("INSERT INTO paper_aliases VALUES (%s, %s) ON CONFLICT DO NOTHING", (key, paper_id))
    payload = paper.model_dump(mode="json")
    digest = content_hash(payload)
    version = object_id("version", digest)
    await connection.execute(
        """INSERT INTO paper_versions (id, paper_id, content_hash, payload)
           VALUES (%s, %s, %s, %s) ON CONFLICT DO NOTHING""", (version, paper_id, digest, Jsonb(payload)),
    )
    await connection.execute(
        "INSERT INTO paper_sources VALUES (%s, %s, %s, %s) ON CONFLICT DO NOTHING",
        (version, paper.source, paper.url, fetched_at),
    )
    await connection.execute(
        """INSERT INTO rag_documents(version_id,title,abstract,evidence_scope,created_at) VALUES (%s,%s,%s,%s,%s)
           ON CONFLICT DO NOTHING""", (version, paper.title, paper.abstract or "", paper.evidence_scope, fetched_at),
    )
    await connection.execute(
        """INSERT INTO rag_document_heads VALUES (%s,%s) ON CONFLICT(paper_id) DO UPDATE SET version_id=excluded.version_id
           WHERE (SELECT (created_at,version_id) FROM rag_documents WHERE version_id=excluded.version_id) >
                 (SELECT (created_at,version_id) FROM rag_documents WHERE version_id=rag_document_heads.version_id)""",
        (paper_id, version),
    )
    return version


async def store_run(
    connection: Any, run_id: UUID, result: ResearchResult, *, job_id: UUID | None = None,
) -> None:
    from psycopg.types.json import Jsonb

    payload = result.model_dump(mode="json")
    versions = []
    if result.retrieval_snapshot_id:
        if job_id:
            existing = await (await connection.execute(
                "SELECT payload FROM retrieval_snapshots WHERE id=%s", (result.retrieval_snapshot_id,),
            )).fetchone()
            if existing:
                normalized = [Paper.model_validate(paper).model_dump(mode="json") for paper in existing["payload"].get("papers", [])]
                if normalized != payload["papers"]:
                    raise ValueError("Run changed immutable retrieval papers")
                rows = await (await connection.execute(
                    "SELECT paper_version_id FROM retrieval_snapshot_papers WHERE snapshot_id=%s ORDER BY position",
                    (result.retrieval_snapshot_id,),
                )).fetchall()
                versions = [row["paper_version_id"] for row in rows]
            else:
                versions = await store_snapshot(connection, result.retrieval_snapshot_id, {
                "snapshot_id": result.retrieval_snapshot_id,
                "topic": result.topic,
                "retrieval_query": result.retrieval_query,
                "retrieval_details": {
                    key: value for key, value in (result.embedding_analysis or {}).items() if key.startswith("retrieval_")
                },
                "papers": payload["papers"],
                }, result.papers)
        else:
            rows = await (await connection.execute(
                "SELECT paper_version_id FROM retrieval_snapshot_papers WHERE snapshot_id = %s ORDER BY position",
                (result.retrieval_snapshot_id,),
            )).fetchall()
            versions = [row["paper_version_id"] for row in rows]
    snapshot = result.retrieval_snapshot_id
    if not versions and snapshot and not job_id:
        row = await (await connection.execute(
            "SELECT id FROM retrieval_snapshots WHERE id = %s", (snapshot,),
        )).fetchone()
        snapshot = row["id"] if row else None
    await connection.execute(
        "INSERT INTO runs VALUES (%s, %s, %s, %s) ON CONFLICT (id) DO NOTHING",
        (run_id, job_id, snapshot, Jsonb(payload)),
    )
    for index, claim in enumerate(result.claim_evidence, start=1):
        chunk_id = None
        if claim.paper_id and claim.abstract_start is not None and claim.abstract_end is not None and claim.excerpt:
            paper_index = int(claim.paper_id[1:]) - 1
            if job_id and 0 <= paper_index < len(versions):
                version = versions[paper_index]
                chunk_id = object_id("chunk", f"{version}/{claim.abstract_start}/{claim.abstract_end}")
                await connection.execute(
                    "INSERT INTO evidence_chunks VALUES (%s, %s, %s, %s, %s, 'abstract-v1') ON CONFLICT DO NOTHING",
                    (chunk_id, version, claim.abstract_start, claim.abstract_end, claim.excerpt),
                )
        await connection.execute(
            "INSERT INTO claim_evidence VALUES (%s, %s, %s, %s) ON CONFLICT DO NOTHING",
            (run_id, index, chunk_id, Jsonb(claim.model_dump(mode="json"))),
        )
        if claim.evidence_scope == "fulltext" and claim.fulltext_chunk_id and claim.paper_id and job_id:
            paper_index = int(claim.paper_id[1:]) - 1
            fulltext = (result.embedding_analysis or {}).get("retrieval_database", {}).get("fulltext", {})
            selected = fulltext.get("selected_chunks", [])
            autonomous = result.agent_execution is not None
            read_ids = (result.agent_execution or {}).get("report_quality", {}).get("read_body_ids", [])
            allowed = claim.fulltext_chunk_id in read_ids if autonomous else any(
                c["id"] == claim.fulltext_chunk_id and c["paper_id"] == claim.paper_id for c in selected
            )
            if not allowed:
                raise ValueError("Full-text citation is outside the frozen evidence")
            row = await (await connection.execute(
                "SELECT c.payload,c.document_id,d.paper_version_id FROM fulltext_chunks c "
                "JOIN fulltext_documents d ON d.id=c.document_id WHERE c.id=%s",
                (claim.fulltext_chunk_id,))).fetchone()
            if not row or not 0 <= paper_index < len(versions) or row["paper_version_id"] != versions[paper_index]:
                raise ValueError("Full-text citation paper mismatch")
            if autonomous and not any(
                str(row["document_id"]) == document.get("document_id") and claim.paper_id == document.get("paper_id")
                for document in fulltext.get("documents", [])
            ):
                raise ValueError("Full-text citation document is outside the frozen snapshot")
            chunk = row["payload"]
            start = (claim.source_start if claim.source_start is not None else -1) - chunk["start"]
            end = (claim.source_end if claim.source_end is not None else -1) - chunk["start"]
            if start < 0 or end <= start or chunk["text"][start:end] != claim.excerpt:
                raise ValueError("Full-text citation offsets do not match")
            if chunk.get('coordinate_system') == 'chunk-local-v2':
                from app.evidence_chunks import quote_spans
                expected=quote_spans(chunk,start,end)
                if (not expected or claim.source_spans != expected or claim.page_end != expected[-1]['page']
                    or claim.page != expected[0]['page']):
                    raise ValueError('Full-text multi-page source mapping does not match')
            elif chunk['page'] != claim.page:
                raise ValueError('Full-text citation page does not match')
            await connection.execute("INSERT INTO fulltext_claim_links VALUES (%s,%s,%s,%s,%s) ON CONFLICT DO NOTHING",
                (run_id, index, claim.fulltext_chunk_id, claim.source_start, claim.source_end))
