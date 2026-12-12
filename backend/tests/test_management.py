import unittest
from unittest.mock import AsyncMock, patch
from uuid import uuid4

from app.main import app
from fastapi.testclient import TestClient


class ManagementApiTest(unittest.TestCase):
    def test_owner_boundary_and_redacted_failure_log(self):
        job_id = uuid4()
        job = {
            "id": job_id, "status": "succeeded",
            "progress": [
                {"name": "evaluation", "output": {"raw_response": "SENSITIVE",
                 "trace": {"response_error": "expected_top_level_json_object", "http_status": 200,
                           "response_json_type": "list",
                           "response_validation_issues": ["criteria.0: missing", "SENSITIVE"]}}},
                {"name": "artifact:stage_event", "output": {"stage": "evaluation", "severity": "error",
                 "code": "evaluation_incomplete", "action": "preserve_available_output", "outcome": "unavailable",
                 "model_reason": "Required criteria are missing."}},
            ],
        }
        owner = "owner-a"
        from app.main import research_owner

        with patch.dict(app.dependency_overrides, {research_owner: lambda: owner}):
            with patch("app.job_store.recent_jobs", AsyncMock(return_value=[])) as recent:
                listing = TestClient(app).get("/api/research/management/jobs?limit=5")
                self.assertEqual(listing.json(), {"jobs": []})
                recent.assert_awaited_once_with(owner, 5)
            with patch("app.job_store.read", AsyncMock(side_effect=[job, None])) as read:
                url = f"/api/research/management/jobs/{job_id}"
                client = TestClient(app)
                detail = client.get(url)
                self.assertEqual(detail.status_code, 200)
                self.assertEqual(detail.headers["Cache-Control"], "no-store")
                self.assertNotIn("SENSITIVE", detail.text)
                self.assertEqual([event["severity"] for event in detail.json()["events"]], ["error", "error"])
                model_call, stage_event = detail.json()["events"]
                self.assertEqual(model_call["response_json_type"], "list")
                self.assertEqual(model_call["fields"], ["criteria.0: missing"])
                self.assertEqual(stage_event["model_reason"], "Required criteria are missing.")
                self.assertEqual(stage_event["action"], "preserve_available_output")
                owner = "owner-b"
                self.assertEqual(client.get(url).status_code, 404)
                read.assert_awaited_with(owner, job_id)

    def test_legacy_anomalies_include_recorded_reasons(self):
        from app.management import management_log

        job = {"id": uuid4(), "status": "succeeded", "progress": [
            {"name": "tool:expand_literature", "output": {"status": "blocked",
             "warnings": ["Expansion disabled or one-round limit reached."]}},
            {"name": "artifact:agent_manifest", "output": {"delivery_status": "needs_revision",
             "report_quality": {"warnings": ["claims_need_verification", "Private free-form text"]}}},
        ]}
        expansion, delivery = management_log(job)["events"]
        self.assertEqual(expansion["code"], "external_expansion_blocked")
        self.assertEqual(delivery["fields"], ["claims_need_verification"])
