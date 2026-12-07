import asyncio
import os
import sys
import unittest
from uuid import uuid4

import httpx
from pydantic import ValidationError

from app import batch_store, job_store
from app.job_execution import JobExecution, config_version, current_execution
from app.main import app
from app.models import BatchExperimentRequest


class BatchValidationTest(unittest.TestCase):
    def test_invalid_or_duplicate_inputs_are_rejected(self):
        for payload in (
            {"topics": ["a"]}, {"topics": ["Topic", " Topic "]},
            {"topics": ["Topic"], "conditions": ["main_comparison"]},
            {"topics": [f"Topic {index}" for index in range(20)],
             "conditions": ["baseline_with_retrieval", "multi_stage_with_retrieval"], "repeats": 5},
        ):
            with self.assertRaises(ValidationError):
                BatchExperimentRequest.model_validate(payload)


@unittest.skipUnless(os.getenv("RESEARCH_TEST_DATABASE_URL"), "Requires a disposable PostgreSQL test database")
class BatchDatabaseTest(unittest.TestCase):
    def test_batches_are_atomic_isolated_and_return_scores_only(self):
        with asyncio.Runner(loop_factory=asyncio.SelectorEventLoop if sys.platform == "win32" else None) as runner:
            runner.run(self.exercise())

    async def exercise(self):
        from dataclasses import replace
        from unittest.mock import AsyncMock, patch
        from psycopg.types.json import Jsonb

        import app.main as api

        owner = f"batch-test-{uuid4()}"
        config = replace(
            job_store.settings, database_url=os.environ["RESEARCH_TEST_DATABASE_URL"],
            research_proxy_token="test-only",
        )
        headers = {"X-Research-Proxy-Token": "test-only", "X-Research-User": owner, "Idempotency-Key": "one"}
        payload = {"topics": ["First topic", "Second topic"], "repeats": 2, "temperature": 0.7, "output_language": "zh"}
        path = "/api/research/jobs/batches"
        with patch.object(job_store, "settings", config), patch.object(api, "settings", config):
            await job_store.migrate()
            await job_store.migrate()
            try:
                async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
                    a, b = await asyncio.gather(*(
                        client.post(path, headers=headers, json=payload) for _ in range(2)
                    ))
                    self.assertEqual([a.status_code, b.status_code], [202, 202])
                    self.assertEqual(a.json()["id"], b.json()["id"])
                    batch_id = a.json()["id"]
                    tasks = a.json()["tasks"]
                    self.assertEqual(len(tasks), 4)
                    self.assertEqual(len({task["id"] for task in tasks}), 4)
                    async with job_store.transaction() as connection:
                        rows = await (await connection.execute(
                            "SELECT request FROM jobs WHERE owner=%s", (owner,),
                        )).fetchall()
                    self.assertTrue(all(row["request"]["temperature"] == 0.7 for row in rows))
                    self.assertTrue(all(row["request"]["embedding_model"] == config.embedding_model for row in rows))
                    self.assertTrue(all(row["request"]["reviewer_model"] == config.llm_model for row in rows))
                    conflict = await client.post(path, headers=headers, json={"topics": ["Different topic"]})
                    self.assertEqual(conflict.status_code, 409)
                    forbidden = await client.get(
                        f"{path}/{batch_id}", headers={**headers, "X-Research-User": owner + "-other"},
                    )
                    self.assertEqual(forbidden.status_code, 404)
                    async with job_store.transaction() as connection:
                        await connection.execute(
                            "INSERT INTO runs (id, job_id, payload) VALUES (%s, %s, %s)",
                            (uuid4(), tasks[0]["id"], Jsonb({
                                "evaluation": {"weighted_total": 82.5}, "proposal": "Private full text",
                                "embedding_analysis": {"hidden": "intermediate"},
                            })),
                        )
                        await connection.execute("UPDATE jobs SET status='succeeded' WHERE id=%s", (tasks[0]["id"],))
                    status = await client.get(f"{path}/{batch_id}", headers=headers)
                    self.assertEqual(status.json()["tasks"][0]["score"], 82.5)
                    self.assertNotIn("Private full text", status.text)
                    self.assertNotIn("embedding_analysis", status.text)
                    cancelled = await client.delete(f"{path}/{batch_id}", headers=headers)
                    self.assertEqual([row["status"] for row in cancelled.json()["tasks"]],
                                     ["succeeded", "cancelled", "cancelled", "cancelled"])
                    from app.query_translation import english_query

                    translator = AsyncMock()
                    translator.model = config.llm_model
                    translator.complete_json.return_value = {"query": "English atomic physics query"}
                    async def save(_):
                        pass
                    query = f"原子物理与机器学习 {owner}"
                    for _ in range(2):
                        token = current_execution.set(JobExecution(uuid4(), [], save))
                        try:
                            self.assertEqual(await english_query(translator, query), "English atomic physics query")
                        finally:
                            current_execution.reset(token)
                    translator.complete_json.assert_awaited_once()
            finally:
                async with job_store.transaction() as connection:
                    await connection.execute("DELETE FROM runs WHERE job_id IN (SELECT id FROM jobs WHERE owner=%s)", (owner,))
                    await connection.execute(
                        "DELETE FROM experiment_batch_jobs WHERE batch_id IN (SELECT id FROM experiment_batches WHERE owner=%s)",
                        (owner,),
                    )
                    await connection.execute("DELETE FROM jobs WHERE owner=%s", (owner,))
                    await connection.execute("DELETE FROM experiment_batches WHERE owner=%s", (owner,))


if __name__ == "__main__":
    unittest.main()
