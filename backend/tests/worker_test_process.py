"""Run the real worker with a local in-process model stub for the restart test."""
import asyncio
import json
import os
import sys
from pathlib import Path
from unittest.mock import patch

import httpx
from openai import AsyncOpenAI

from app import job_store
from app.rubric import RUBRIC_CRITERIA
from app.worker import run_worker


def provider(request):
    prompt = json.loads(request.content)["messages"][-1]["content"]
    evaluation = '"criterion_scores"' in prompt
    with Path(os.environ["PHASE1_CALL_LOG"]).open("a", encoding="utf-8") as log:
        print("evaluation" if evaluation else "baseline", file=log)
    result = {"proposal": "A final draft."}
    if evaluation:
        result = {"criterion_scores": [{"criterion": item.name, "score": item.weight} for item in RUBRIC_CRITERIA]}
    return httpx.Response(200, json={
        "id": "stub", "object": "chat.completion", "created": 0, "model": "stub",
        "choices": [{"index": 0, "message": {"role": "assistant", "content": json.dumps(result)}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
    })


def sdk(**_):
    return AsyncOpenAI(
        api_key="test-only", base_url="https://model.invalid/v1",
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(provider)), max_retries=0,
    )


async def main(mode):
    original = job_store.checkpoint

    async def checkpoint(job_id, lease, progress):
        await original(job_id, lease, progress)
        if mode == "pause" and len(progress) == 1 and "output" in progress[0]:
            await asyncio.Event().wait()

    with patch("app.llm_client.AsyncOpenAI", side_effect=sdk), patch.object(job_store, "checkpoint", checkpoint):
        await run_worker()


if __name__ == "__main__":
    with asyncio.Runner(loop_factory=asyncio.SelectorEventLoop if sys.platform == "win32" else None) as runner:
        runner.run(main(sys.argv[1]))
