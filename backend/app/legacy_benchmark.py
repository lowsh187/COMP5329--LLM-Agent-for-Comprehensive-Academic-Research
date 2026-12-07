import importlib
import io
import subprocess
import sys
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from zipfile import ZipFile

from app.config import settings
from app.llm_client import LLMClient

BASELINE_COMMIT = "e55ce1b6924ebc11d786fd76a8f9b57561981eee"
PACKAGE = "phase1_legacy_app"


@contextmanager
def load_legacy_pipeline():
    repository = Path(__file__).resolve().parents[2]
    archive = subprocess.check_output(
        ["git", "archive", "--format=zip", BASELINE_COMMIT, "backend/app", "backend/prompts", "backend/rubrics"],
        cwd=repository,
    )
    with TemporaryDirectory(prefix="research-baseline-") as temp:
        root = Path(temp)
        with ZipFile(io.BytesIO(archive)) as source:
            for entry in source.infolist():
                if entry.is_dir():
                    continue
                parts = Path(entry.filename).parts[1:]
                if not parts or ".." in parts:
                    raise ValueError("Invalid legacy source path")
                if parts[0] == "app":
                    target = root / PACKAGE / Path(*parts[1:])
                    content = source.read(entry).decode("utf-8").replace("from app.", f"from {PACKAGE}.").encode("utf-8")
                else:
                    target = root.joinpath(*parts)
                    content = source.read(entry)
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(content)
        sys.path.insert(0, temp)
        try:
            legacy_config = importlib.import_module(f"{PACKAGE}.config")
            legacy_config.settings = settings
            yield importlib.import_module(f"{PACKAGE}.pipeline")
        finally:
            sys.path.remove(temp)
            for name in tuple(sys.modules):
                if name == PACKAGE or name.startswith(f"{PACKAGE}."):
                    del sys.modules[name]


async def run_legacy(pipeline, case: dict, *, c3: bool):
    client = LLMClient()

    async def fixed_ranking(_client, _query, papers):
        return papers, []

    papers = [pipeline.Paper.model_validate(item) for item in case["papers"]]
    request = pipeline.ResearchRequest(
        topic=case["topic"], max_papers=len(papers),
        condition="multi_stage_group_selection" if c3 else "multi_stage_with_retrieval",
        target_revision=False,
    )
    try:
        with (
            patch.object(pipeline, "LLMClient", return_value=client),
            patch.object(pipeline, "rerank_papers_by_query", fixed_ranking),
            patch.object(pipeline, "save_run"),
        ):
            return await pipeline.run_research_pipeline(
                request, papers_override=papers, retrieval_snapshot_id_override=case["snapshot_id"],
            )
    finally:
        if client.client:
            await client.close()
