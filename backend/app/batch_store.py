from uuid import UUID, uuid4

from psycopg.types.json import Jsonb

from app.config import settings
from app.job_store import JobConflict, JobQuotaExceeded, transaction
from app.models import BatchExperimentRequest, ResearchRequest
from app.model_options import resolve_options


async def submit(owner: str, key: str, request: BatchExperimentRequest, version: str) -> UUID:
    request = resolve_options(request)
    payload = request.model_dump(mode="json")
    async with transaction() as connection:
        await connection.execute("SELECT pg_advisory_xact_lock(hashtextextended(%s, 7053209))", (owner,))
        existing = await (await connection.execute(
            "SELECT id, request FROM experiment_batches WHERE owner = %s AND idempotency_key = %s", (owner, key),
        )).fetchone()
        if existing:
            if existing["request"] != payload:
                raise JobConflict
            return existing["id"]
        counts = await (await connection.execute(
            """SELECT
                (SELECT count(*) FROM jobs WHERE owner = %s AND status IN ('queued', 'running')) AS active,
                (SELECT count(*) FROM experiment_batches WHERE owner = %s
                 AND created_at > now() - interval '1 minute') AS recent""", (owner, owner),
        )).fetchone()
        if counts["active"] >= settings.jobs_per_user or counts["recent"] >= settings.jobs_per_minute:
            raise JobQuotaExceeded
        batch_id = uuid4()
        await connection.execute(
            "INSERT INTO experiment_batches (id, owner, idempotency_key, request) VALUES (%s, %s, %s, %s)",
            (batch_id, owner, key, Jsonb(payload)),
        )
        position = 0
        for topic in request.topics:
            for condition in request.conditions:
                for repeat in range(1, request.repeats + 1):
                    job_id = uuid4()
                    item = ResearchRequest(
                        topic=topic, condition=condition, max_papers=request.max_papers,
                        experiment_id=str(batch_id), run_index=repeat,
                        generation_model=request.generation_model, embedding_model=request.embedding_model,
                        reviewer_model=request.reviewer_model, temperature=request.temperature,
                        output_language=request.output_language,
                        fulltext_mode=request.fulltext_mode,
                        retrieval_mode="reuse" if request.retrieval_mode == "refresh" else request.retrieval_mode,
                        retrieval_snapshot_id=request.retrieval_snapshot_id,
                        retrieval_pool_group=str(batch_id) if request.retrieval_mode == "refresh" else None,
                    )
                    await connection.execute(
                        """INSERT INTO jobs (id, owner, idempotency_key, request, config_version)
                           VALUES (%s, %s, %s, %s, %s)""",
                        (job_id, owner, f"batch:{batch_id}:{position}", Jsonb(item.model_dump(mode="json")), version),
                    )
                    await connection.execute(
                        "INSERT INTO experiment_batch_jobs VALUES (%s, %s, %s)", (batch_id, job_id, position),
                    )
                    position += 1
        return batch_id


async def read(owner: str, batch_id: UUID) -> dict | None:
    async with transaction() as connection:
        batch = await (await connection.execute(
            "SELECT id, created_at FROM experiment_batches WHERE owner = %s AND id = %s", (owner, batch_id),
        )).fetchone()
        if not batch:
            return None
        rows = await (await connection.execute(
            """SELECT j.id, j.status, j.error,
                      j.request->>'topic' AS topic, j.request->>'condition' AS condition,
                      (j.request->>'run_index')::int AS repeat,
                      r.payload->'evaluation'->'weighted_total' AS score
               FROM experiment_batch_jobs b JOIN jobs j ON j.id = b.job_id
               LEFT JOIN runs r ON r.job_id = j.id
               WHERE b.batch_id = %s AND j.owner = %s ORDER BY b.position""", (batch_id, owner),
        )).fetchall()
        return {**batch, "tasks": rows}


async def cancel(owner: str, batch_id: UUID) -> bool:
    async with transaction() as connection:
        found = await (await connection.execute(
            "SELECT id FROM experiment_batches WHERE id = %s AND owner = %s", (batch_id, owner),
        )).fetchone()
        if not found:
            return False
        await connection.execute(
            """UPDATE jobs SET status = 'cancelled', lease_token = NULL, lease_until = NULL, updated_at = now()
               WHERE owner = %s AND status IN ('queued', 'running')
               AND id IN (SELECT job_id FROM experiment_batch_jobs WHERE batch_id = %s)""", (owner, batch_id),
        )
        return True
