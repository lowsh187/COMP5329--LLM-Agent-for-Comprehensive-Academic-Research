"""Immutable full-text versions, paragraphs and model-specific embedding links."""
from psycopg.types.json import Jsonb
from app.job_store import transaction


async def cached(version, policy):
    async with transaction() as connection:
        row = await (await connection.execute(
            "SELECT payload FROM fulltext_documents WHERE paper_version_id=%s AND policy=%s ORDER BY created_at,id LIMIT 1",
            (version, policy))).fetchone()
    return row["payload"] if row else None


async def save(version, policy, payload):
    async with transaction() as connection:
        await connection.execute(
            "INSERT INTO fulltext_documents(id,paper_version_id,policy,payload) VALUES (%s,%s,%s,%s) ON CONFLICT DO NOTHING",
            (payload["id"], version, policy, Jsonb(payload)))
        for chunk in payload["chunks"]:
            await connection.execute(
                "INSERT INTO fulltext_chunks(id,document_id,payload) VALUES (%s,%s,%s) ON CONFLICT DO NOTHING",
                (chunk["id"], payload["id"], Jsonb(chunk)))


async def previous(version):
    async with transaction() as connection:
        row = await (await connection.execute(
            "SELECT payload FROM fulltext_documents WHERE paper_version_id=%s ORDER BY created_at DESC,id LIMIT 1",
            (version,))).fetchone()
    return row['payload'] if row else None


async def by_id(document_id):
    async with transaction() as connection:
        row = await (await connection.execute('SELECT payload FROM fulltext_documents WHERE id=%s',(document_id,))).fetchone()
    if not row: raise ValueError('Document version not found')
    return row['payload']


async def link_vectors(chunks, profile, hashes):
    async with transaction() as connection:
        for chunk, digest in zip(chunks, hashes, strict=True):
            await connection.execute(
                "INSERT INTO fulltext_chunk_embeddings VALUES (%s,%s,%s) ON CONFLICT DO NOTHING",
                (chunk["id"], profile, digest))
