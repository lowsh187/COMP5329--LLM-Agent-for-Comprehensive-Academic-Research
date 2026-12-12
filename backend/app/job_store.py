from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any
from uuid import UUID, uuid4

from app.config import settings
from app.models import ResearchRequest, ResearchResult
from app.research_store import store_run
from app.model_options import resolve_options


class JobConflict(Exception):
    pass


class JobQuotaExceeded(Exception):
    pass


class LeaseLost(Exception):
    pass


@asynccontextmanager
async def transaction() -> AsyncIterator[Any]:
    from psycopg import AsyncConnection
    from psycopg.rows import dict_row

    if not settings.database_url:
        raise RuntimeError("DATABASE_URL is required")
    async with await AsyncConnection.connect(
        settings.database_url, row_factory=dict_row, connect_timeout=5,
        options="-c statement_timeout=15000 -c lock_timeout=5000",
    ) as connection:
        yield connection


async def migrate() -> None:
    async with transaction() as connection:
        await connection.execute("SELECT pg_advisory_xact_lock(7053201)")
        await connection.execute(Path(__file__).with_name("schema.sql").read_text(encoding="utf-8"))


async def submit(owner: str, key: str, request: ResearchRequest, version: str) -> dict:
    from psycopg.types.json import Jsonb

    payload = resolve_options(request).model_dump(mode="json")
    async with transaction() as connection:
        await connection.execute("SELECT pg_advisory_xact_lock(hashtextextended(%s, 7053209))", (owner,))
        row = await (await connection.execute(
            "SELECT * FROM jobs WHERE owner = %s AND idempotency_key = %s", (owner, key),
        )).fetchone()
        if row:
            previous = ResearchRequest.model_validate(row["request"]).model_dump(mode="json")
            if previous != payload:
                raise JobConflict
            return row
        counts = await (await connection.execute(
            """SELECT count(*) FILTER (WHERE status IN ('queued', 'running')) AS active,
                      count(*) FILTER (WHERE created_at > now() - interval '1 minute') AS recent
               FROM jobs WHERE owner = %s""", (owner,),
        )).fetchone()
        if counts["active"] >= settings.jobs_per_user or counts["recent"] >= settings.jobs_per_minute:
            raise JobQuotaExceeded
        return await (await connection.execute(
            """INSERT INTO jobs (id, owner, idempotency_key, request, config_version)
               VALUES (%s, %s, %s, %s, %s) RETURNING *""",
            (uuid4(), owner, key, Jsonb(payload), version),
        )).fetchone()


async def read(owner: str, job_id: UUID) -> dict | None:
    async with transaction() as connection:
        return await (await connection.execute(
            "SELECT * FROM jobs WHERE owner = %s AND id = %s", (owner, job_id),
        )).fetchone()


async def recent_jobs(owner: str, limit: int) -> list[dict]:
    async with transaction() as connection:
        return await (await connection.execute(
            """SELECT id, status, created_at, updated_at, request->>'topic' AS topic
               FROM jobs WHERE owner = %s ORDER BY created_at DESC LIMIT %s""", (owner, limit),
        )).fetchall()


async def result(owner: str, job_id: UUID) -> dict | None:
    async with transaction() as connection:
        row = await (await connection.execute(
            """SELECT runs.payload,
                      CASE WHEN jsonb_typeof(runs.payload->'agent_execution') = 'object'
                                 AND NOT (runs.payload ? 'report_references')
                           THEN jobs.progress END AS legacy_progress
               FROM runs JOIN jobs ON jobs.id = runs.job_id
               WHERE jobs.owner = %s AND jobs.id = %s AND jobs.status = 'succeeded'""",
            (owner, job_id),
        )).fetchone()
        if not row:
            return None
        payload = row["payload"]
        if row["legacy_progress"] is not None:
            from app.report_references import saved_report_references

            return {**payload, "report_references": saved_report_references(payload, row["legacy_progress"])}
        return payload


async def cancel(owner: str, job_id: UUID) -> dict | None:
    async with transaction() as connection:
        row = await (await connection.execute(
            """UPDATE jobs SET status = 'cancelled', updated_at = now(), lease_token = NULL, lease_until = NULL
               WHERE owner = %s AND id = %s AND status IN ('queued', 'running') RETURNING *""",
            (owner, job_id),
        )).fetchone()
        if row:
            return row
    return await read(owner, job_id)


async def claim() -> dict | None:
    async with transaction() as connection:
        await connection.execute(
            """UPDATE jobs SET status = 'failed', error = 'recovery_limit', updated_at = now(),
                      lease_token = NULL, lease_until = NULL
               WHERE status = 'running' AND lease_until <= now() AND attempts >= %s""",
            (settings.job_max_attempts,),
        )
        return await (await connection.execute(
            """WITH next_job AS (
                   SELECT id FROM jobs
                   WHERE status = 'queued' OR (status = 'running' AND lease_until <= now())
                   ORDER BY created_at, id LIMIT 1 FOR UPDATE SKIP LOCKED
               )
               UPDATE jobs SET status = 'running', updated_at = now(), started_at = coalesce(started_at, now()),
                   attempts = attempts + 1, lease_token = %s, lease_until = now() + interval '30 seconds'
               FROM next_job WHERE jobs.id = next_job.id RETURNING jobs.*""",
            (uuid4(),),
        )).fetchone()


async def heartbeat(job_id: UUID, lease: UUID) -> bool:
    async with transaction() as connection:
        updated = await connection.execute(
            """UPDATE jobs SET lease_until = now() + interval '30 seconds'
               WHERE id = %s AND lease_token = %s AND status = 'running' AND lease_until > now()""",
            (job_id, lease),
        )
        return updated.rowcount == 1


async def checkpoint(job_id: UUID, lease: UUID, progress: list[dict]) -> None:
    from psycopg.types.json import Jsonb

    async with transaction() as connection:
        updated = await connection.execute(
            """UPDATE jobs SET progress = %s, updated_at = now()
               WHERE id = %s AND lease_token = %s AND status = 'running' AND lease_until > now()""",
            (Jsonb(progress), job_id, lease),
        )
        if updated.rowcount != 1:
            raise LeaseLost


async def finish(
    job_id: UUID, lease: UUID, output: ResearchResult | None = None, error: str | None = None,
) -> None:
    async with transaction() as connection:
        updated = await connection.execute(
            """UPDATE jobs SET status = %s, error = %s, updated_at = now(), lease_until = NULL, lease_token = NULL
               WHERE id = %s AND lease_token = %s AND status = 'running' AND lease_until > now()""",
            ("succeeded" if output else "failed", error, job_id, lease),
        )
        if updated.rowcount != 1:
            raise LeaseLost
        if output:
            await store_run(connection, job_id, output, job_id=job_id)
