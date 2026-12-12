import re
from hmac import compare_digest
from uuid import UUID

from fastapi import Depends, FastAPI, Header, HTTPException, Query, Response
from fastapi.middleware.cors import CORSMiddleware

from app.agent_rl import load_policy
from app.agent_training import run_agent_training
from app import batch_store, job_store
from app.config import settings
from app.experiment import run_single_topic_experiment
from app.models import (
    AgentPolicyState,
    AgentTrainingRequest,
    AgentTrainingResult,
    ExperimentRequest,
    ExperimentResult,
    ResearchRequest,
    ResearchResult,
    BatchExperimentRequest,
)
from app.pipeline import run_research_pipeline
from app.job_execution import config_version
from app.management import management_log
from app.model_options import public_options, resolve_options

app = FastAPI(title="Academic Research Agent API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_allowed_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["Content-Type", "Idempotency-Key"],
)


@app.get("/health")
async def health() -> dict[str, str]:
    if settings.database_url:
        try:
            async with job_store.transaction() as connection:
                await connection.execute("SELECT 1 FROM jobs LIMIT 1")
        except Exception as exc:
            raise HTTPException(status_code=503, detail="Research storage is unavailable") from exc
    return {"status": "ok"}


def local_experiments_only() -> None:
    if settings.research_proxy_token:
        raise HTTPException(status_code=404, detail="This endpoint is available in local mode only")


def research_owner(
    proxy_token: str = Header(default="", alias="X-Research-Proxy-Token"),
    user: str = Header(default="", alias="X-Research-User"),
) -> str:
    if not settings.database_url:
        raise HTTPException(status_code=404, detail="Research queue is disabled")
    if not settings.research_proxy_token:
        # For a loopback-only development instance. Production supplies a proxy token.
        return "local"
    if not compare_digest(proxy_token.encode(), settings.research_proxy_token.encode()):
        raise HTTPException(status_code=401, detail="Research sign-in required")
    if not re.fullmatch(r"[A-Za-z0-9_.@-]{1,128}", user):
        raise HTTPException(status_code=401, detail="Research sign-in required")
    return user


def job_view(job: dict) -> dict:
    return {key: job[key] for key in ("id", "status", "created_at", "updated_at", "error")}


@app.post("/api/research/jobs", status_code=202)
async def submit_research_job(
    request: ResearchRequest,
    owner: str = Depends(research_owner),
    key: str = Header(alias="Idempotency-Key", min_length=1, max_length=128),
) -> dict:
    try:
        return job_view(await job_store.submit(owner, key, request, config_version()))
    except job_store.JobConflict as exc:
        raise HTTPException(status_code=409, detail="Submission key already used for a different request") from exc
    except job_store.JobQuotaExceeded as exc:
        raise HTTPException(status_code=429, detail="Research task quota reached", headers={"Retry-After": "60"}) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.get("/api/research/jobs/options")
async def research_options(
    proxy_token: str = Header(default="", alias="X-Research-Proxy-Token"),
    user: str = Header(default="", alias="X-Research-User"),
) -> dict:
    if settings.research_proxy_token:
        research_owner(proxy_token, user)
    return public_options()


@app.post("/api/research/jobs/batches", status_code=202)
async def submit_batch(
    request: BatchExperimentRequest,
    owner: str = Depends(research_owner),
    key: str = Header(alias="Idempotency-Key", min_length=1, max_length=128),
) -> dict:
    try:
        batch_id = await batch_store.submit(owner, key, request, config_version())
        return await batch_store.read(owner, batch_id)
    except job_store.JobConflict as exc:
        raise HTTPException(status_code=409, detail="Submission key already used for a different batch") from exc
    except job_store.JobQuotaExceeded as exc:
        raise HTTPException(status_code=429, detail="Research task quota reached") from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.get("/api/research/jobs/batches/{batch_id}")
async def read_batch(batch_id: UUID, response: Response, owner: str = Depends(research_owner)) -> dict:
    batch = await batch_store.read(owner, batch_id)
    if batch is None:
        raise HTTPException(status_code=404, detail="Experiment batch not found")
    response.headers["Cache-Control"] = "no-store"
    return batch


@app.delete("/api/research/jobs/batches/{batch_id}")
async def cancel_batch(batch_id: UUID, owner: str = Depends(research_owner)) -> dict:
    if not await batch_store.cancel(owner, batch_id):
        raise HTTPException(status_code=404, detail="Experiment batch not found")
    return await batch_store.read(owner, batch_id)


@app.get("/api/research/management/jobs")
async def management_jobs(response: Response, owner: str = Depends(research_owner),
                          limit: int = Query(30, ge=1, le=100)) -> dict:
    response.headers["Cache-Control"] = "no-store"
    return {"jobs": await job_store.recent_jobs(owner, limit)}


@app.get("/api/research/management/jobs/{job_id}")
async def management_job(job_id: UUID, response: Response, owner: str = Depends(research_owner)) -> dict:
    job = await job_store.read(owner, job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Research job not found")
    response.headers["Cache-Control"] = "no-store"
    return management_log(job)


@app.get("/api/research/jobs/{job_id}")
async def research_job_status(job_id: UUID, owner: str = Depends(research_owner)) -> dict:
    job = await job_store.read(owner, job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Research task not found")
    return job_view(job)


@app.get("/api/research/jobs/{job_id}/result", response_model=ResearchResult)
async def research_job_result(job_id: UUID, response: Response, owner: str = Depends(research_owner)) -> dict:
    result = await job_store.result(owner, job_id)
    if result is None:
        if await job_store.read(owner, job_id):
            raise HTTPException(status_code=409, detail="Research result is unavailable")
        raise HTTPException(status_code=404, detail="Research task not found")
    response.headers["Cache-Control"] = "no-store"
    return result


@app.delete("/api/research/jobs/{job_id}")
async def cancel_research_job(job_id: UUID, owner: str = Depends(research_owner)) -> dict:
    job = await job_store.cancel(owner, job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Research task not found")
    return job_view(job)


@app.get("/api/research/jobs/{job_id}/artifacts")
async def research_job_artifacts(job_id: UUID, response: Response, owner: str = Depends(research_owner)) -> dict:
    from app.partial_results import partial_result

    job = await job_store.read(owner, job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Research task not found")
    response.headers["Cache-Control"] = "no-store"
    return partial_result(job)


@app.post("/api/research/run", response_model=ResearchResult, dependencies=[Depends(local_experiments_only)])
async def run_research(request: ResearchRequest) -> ResearchResult:
    if request.execution_mode == "autonomous":
        raise HTTPException(status_code=422, detail="Submit autonomous tasks through /api/research/jobs")
    try:
        request = resolve_options(request)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return await run_research_pipeline(request)


@app.post("/api/experiment/run", response_model=ExperimentResult, dependencies=[Depends(local_experiments_only)])
async def run_experiment(request: ExperimentRequest) -> ExperimentResult:
    return await run_single_topic_experiment(request)


@app.get("/api/agent/policy", response_model=AgentPolicyState, dependencies=[Depends(local_experiments_only)])
async def get_agent_policy() -> AgentPolicyState:
    return load_policy()


@app.post("/api/agent/train", response_model=AgentTrainingResult, dependencies=[Depends(local_experiments_only)])
async def train_agent(request: AgentTrainingRequest) -> AgentTrainingResult:
    return await run_agent_training(request)
