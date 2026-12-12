import asyncio
import logging
import sys
from datetime import datetime, timezone
from uuid import UUID

from app import job_store
from app.config import settings
from app.job_execution import JobAborted, JobExecution, config_version, current_execution
from app.models import ResearchRequest
from app.pipeline import run_research_pipeline
from app.query_translation import QueryTranslationError
from app.model_options import connection_for, resolve_options
from app.llm_client import ModelResponseFormatError

logger = logging.getLogger(__name__)


async def keep_lease(job_id: UUID, lease: UUID) -> None:
    while True:
        await asyncio.sleep(3)
        if not await job_store.heartbeat(job_id, lease):
            return


async def execute_job(job: dict) -> None:
    job_id, lease = job["id"], job["lease_token"]
    if job["config_version"] != config_version():
        await job_store.finish(job_id, lease, error="configuration_changed")
        return
    try:
        request = resolve_options(ResearchRequest.model_validate(job["request"]))
        connection = connection_for(request.generation_model, "chat")
    except ValueError:
        await job_store.finish(job_id, lease, error="model_unavailable")
        return
    if not connection["api_key"] or not connection["base_url"]:
        await job_store.finish(job_id, lease, error="model_unavailable")
        return

    async def save(progress: list[dict]) -> None:
        await job_store.checkpoint(job_id, lease, progress)

    execution = JobExecution(job_id, job["progress"], save, compact_outputs=not request.experiment_id)
    execution.staged_proposal = settings.staged_proposal
    execution.rag_owner = job.get("owner", "local")
    token = current_execution.set(execution)
    try:
        research = asyncio.create_task(run_research_pipeline(request))
        heartbeat = asyncio.create_task(keep_lease(job_id, lease))
    finally:
        current_execution.reset(token)

    try:
        remaining = settings.job_timeout_seconds - (datetime.now(timezone.utc) - job["started_at"]).total_seconds()
        async with asyncio.timeout(max(remaining, 0)):
            done, _ = await asyncio.wait({research, heartbeat}, return_when=asyncio.FIRST_COMPLETED)
            if heartbeat in done:
                heartbeat.result()
                return
            try:
                output = research.result()
            except QueryTranslationError:
                await job_store.finish(job_id, lease, error="query_translation_failed")
                return
            except ModelResponseFormatError as exc:
                await job_store.finish(job_id, lease, error=str(exc))
                return
            except Exception:
                logger.exception("Research workflow failed for job %s", job_id)
                await job_store.finish(job_id, lease, error="workflow_failed")
                return
            if execution.position != len(execution.progress):
                raise JobAborted("checkpoint_mismatch")
            if output.metrics and output.metrics.fallback_reason:
                await job_store.finish(job_id, lease, error="workflow_failed")
            else:
                await job_store.finish(job_id, lease, output=output)
    except JobAborted as exc:
        # Leave the lease to expire when the database could not confirm the last checkpoint.
        if str(exc) != "checkpoint_unavailable":
            await job_store.finish(job_id, lease, error=str(exc))
    except TimeoutError:
        await job_store.finish(job_id, lease, error="job_timeout")
    finally:
        for task in (research, heartbeat):
            if not task.done():
                task.cancel()
        await asyncio.gather(research, heartbeat, return_exceptions=True)


async def run_worker() -> None:
    while True:
        try:
            job = await job_store.claim()
            if job:
                await execute_job(job)
                continue
        except job_store.LeaseLost:
            logger.info("Research lease expired or the job was cancelled")
        except Exception:
            logger.exception("Research worker operation failed")
        await asyncio.sleep(2)


async def main() -> None:
    if sys.argv[1:] == ["migrate"]:
        await job_store.migrate()
    elif not sys.argv[1:]:
        if not settings.database_url:
            raise SystemExit("Set DATABASE_URL before starting the worker")
        await run_worker()
    else:
        raise SystemExit("Usage: python -m app.worker [migrate]")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    with asyncio.Runner(loop_factory=asyncio.SelectorEventLoop if sys.platform == "win32" else None) as runner:
        runner.run(main())
