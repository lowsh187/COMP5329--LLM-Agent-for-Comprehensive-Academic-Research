"""PostgreSQL persistence and bounded searches for reproducible retrieval."""

import asyncio
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from uuid import uuid4

from psycopg.types.json import Jsonb

from app.job_store import transaction
from app.models import Paper
from app.research_store import store_paper, store_snapshot


@asynccontextmanager
async def build_lock(key):
    # A session lock, not an open transaction across network/model calls.
    from psycopg import AsyncConnection
    from app.job_store import settings

    async with await AsyncConnection.connect(settings.database_url, autocommit=True, connect_timeout=5) as connection:
        while True:
            row = await (await connection.execute("SELECT pg_try_advisory_lock(hashtextextended(%s,7053220))", (key,))).fetchone()
            if row[0]:
                break
            await asyncio.sleep(.25)
        try:
            yield
        finally:
            await connection.execute("SELECT pg_advisory_unlock(hashtextextended(%s,7053220))", (key,))


async def ingest(papers, fetched_at=None):
    versions = []
    async with transaction() as connection:
        # Keep alias merging consistent. This short lock never encloses remote calls.
        await connection.execute("SELECT pg_advisory_xact_lock(7053202)")
        for paper in papers:
            versions.append(await store_paper(connection, paper, fetched_at or datetime.now(timezone.utc)))
    return versions


async def corpus(query, terms, profile, vector, limit):
    async with transaction() as connection:
        lexical = []
        if terms:
            lexical = await (await connection.execute(
                """SELECT d.version_id,p.payload,ts_rank_cd(d.search,to_tsquery('english',%s)) AS score
                   FROM rag_documents d JOIN rag_document_heads h ON h.version_id=d.version_id JOIN paper_versions p ON p.id=d.version_id
                   WHERE d.search @@ to_tsquery('english',%s)
                   ORDER BY score DESC,d.version_id LIMIT %s""", (" | ".join(terms), " | ".join(terms), limit),
            )).fetchall()
        semantic = []
        if vector is not None:
            has_vector = await vector_enabled(connection)
            dimensions = len(vector)
            order = f"e.embedding::vector({dimensions}) <=> %s::vector({dimensions})" if has_vector else "-rag_cosine(e.vector_values,%s::double precision[])"
            parameter = vector_literal(vector) if has_vector else vector
            semantic = await (await connection.execute(
                f"""SELECT d.version_id,p.payload FROM rag_document_embeddings d
                    JOIN rag_embeddings e ON e.profile_id=d.profile_id AND e.input_hash=d.input_hash
                    JOIN paper_versions p ON p.id=d.version_id
                    JOIN rag_document_heads h ON h.version_id=d.version_id
                    WHERE d.profile_id=%s AND e.dimensions=%s
                    ORDER BY {order},d.version_id LIMIT %s""", (profile, dimensions, parameter, limit),
            )).fetchall()
    return [Paper.model_validate(row["payload"]) for row in merge_candidates(lexical, semantic, limit)]


def merge_candidates(lexical, semantic, limit):
    """Reciprocal-rank fusion prevents a full keyword list from hiding vector hits."""
    rows, scores = {}, {}
    for ranking in (lexical, semantic):
        for rank, row in enumerate(ranking, 1):
            key = row["version_id"]
            rows[key] = row
            scores[key] = scores.get(key, 0) + 1/(60+rank)
    return [rows[key] for key in sorted(rows, key=lambda key: (-scores[key],str(key)))[:limit]]


def vector_literal(values):
    return "[" + ",".join(str(float(value)) for value in values) + "]"


async def vector_enabled(connection):
    row = await (await connection.execute(
        "SELECT EXISTS(SELECT 1 FROM information_schema.columns WHERE table_name='rag_embeddings' AND column_name='embedding') AS enabled",
    )).fetchone()
    return row["enabled"]


async def cached_embeddings(profile, hashes):
    async with transaction() as connection:
        rows = await (await connection.execute(
            "SELECT input_hash,vector_values FROM rag_embeddings WHERE profile_id=%s AND input_hash=ANY(%s)", (profile, hashes),
        )).fetchall()
    return {row["input_hash"]: row["vector_values"] for row in rows}


async def save_embeddings(profile, config, hashes, vectors):
    dimensions = len(vectors[0])
    async with transaction() as connection:
        await connection.execute(
            "INSERT INTO rag_embedding_profiles VALUES (%s,%s,%s) ON CONFLICT DO NOTHING", (profile, Jsonb(config), dimensions),
        )
        old = await (await connection.execute("SELECT dimensions FROM rag_embedding_profiles WHERE id=%s", (profile,))).fetchone()
        if old["dimensions"] != dimensions:
            raise ValueError("Embedding dimensions changed; configure a new embedding revision")
        enabled = await vector_enabled(connection)
        for digest, vector in zip(hashes, vectors, strict=True):
            await connection.execute(
                "INSERT INTO rag_embeddings(profile_id,input_hash,dimensions,vector_values) VALUES (%s,%s,%s,%s) ON CONFLICT DO NOTHING",
                (profile, digest, dimensions, vector),
            )
            if enabled:
                await connection.execute(
                    "UPDATE rag_embeddings SET embedding=%s::vector WHERE profile_id=%s AND input_hash=%s AND embedding IS NULL",
                    (vector_literal(vector), profile, digest),
                )


async def link_vectors(versions, profile, hashes):
    async with transaction() as connection:
        for version, digest in zip(versions, hashes, strict=True):
            await connection.execute(
                "INSERT INTO rag_document_embeddings VALUES (%s,%s,%s) ON CONFLICT DO NOTHING", (version, profile, digest),
            )


async def head(owner, key):
    async with transaction() as connection:
        return await (await connection.execute(
            "SELECT p.* FROM rag_query_heads h JOIN rag_candidate_pools p ON p.id=h.pool_id WHERE h.owner=%s AND h.query_key=%s",
            (owner, key),
        )).fetchone()


async def pool_papers(pool_id):
    async with transaction() as connection:
        rows = await (await connection.execute(
            """SELECT p.payload FROM rag_pool_items i JOIN paper_versions p ON p.id=i.version_id
               WHERE i.pool_id=%s ORDER BY i.position""", (pool_id,),
        )).fetchall()
    return [Paper.model_validate(row["payload"]) for row in rows]


async def save_pool(owner, key, query, papers, metadata):
    pool_id = uuid4()
    versions = await ingest(papers)
    async with transaction() as connection:
        await connection.execute("INSERT INTO rag_candidate_pools(id,owner,query_key,query,payload) VALUES (%s,%s,%s,%s,%s)",
                                 (pool_id, owner, key, query, Jsonb(metadata)))
        for position, version in enumerate(versions):
            await connection.execute("INSERT INTO rag_pool_items VALUES (%s,%s,%s) ON CONFLICT DO NOTHING", (pool_id, version, position))
        # Publication is separate: do not replace a valid head before ranking succeeds.
    return {"id": pool_id, "query": query, "payload": metadata}


async def ranking(owner, pool_id, rank_key):
    async with transaction() as connection:
        row = await (await connection.execute(
            "SELECT payload FROM rag_rankings WHERE owner=%s AND pool_id=%s AND rank_key=%s", (owner, pool_id, rank_key),
        )).fetchone()
    return row["payload"] if row else None


async def publish(owner, key, pool_id, rank_key, payload, papers):
    async with transaction() as connection:
        await store_snapshot(connection, payload["snapshot_id"], {"papers": [p.model_dump(mode="json") for p in papers],
                             "retrieved_at": datetime.now(timezone.utc).isoformat(), "retrieval_details": payload["metadata"]}, papers)
        await connection.execute("INSERT INTO rag_rankings VALUES (%s,%s,%s,%s,%s)",
                                 (payload["snapshot_id"], owner, pool_id, rank_key, Jsonb(payload)))
        await connection.execute(
            "INSERT INTO rag_query_heads VALUES (%s,%s,%s) ON CONFLICT(owner,query_key) DO UPDATE SET pool_id=excluded.pool_id",
            (owner, key, pool_id),
        )


async def frozen(owner, snapshot_id):
    async with transaction() as connection:
        row = await (await connection.execute("SELECT payload FROM rag_rankings WHERE id=%s AND owner=%s", (snapshot_id, owner))).fetchone()
        if row:
            return row["payload"]
        row = await (await connection.execute(
            """SELECT s.payload FROM retrieval_snapshots s JOIN runs r ON r.snapshot_id=s.id
               JOIN jobs j ON j.id=r.job_id WHERE s.id=%s AND j.owner=%s LIMIT 1""", (snapshot_id, owner),
        )).fetchone()
    if row:
        return {"snapshot_id": snapshot_id, "papers": row["payload"]["papers"],
                "metadata": {"mode": "frozen", "legacy_snapshot": True}, "query": row["payload"].get("retrieval_query", "")}
    raise ValueError("Retrieval snapshot not found or not owned by this user")
