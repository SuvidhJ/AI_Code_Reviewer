"""HTTP API contract tests (offline service injected)."""

import pytest
from fastapi.testclient import TestClient

import argus.api.server as app_module
from argus.schemas.common import RunStatus
from tests.conftest import SAMPLE_PROJECT

pytestmark = pytest.mark.integration


@pytest.fixture
def client(service, monkeypatch):
    monkeypatch.setattr(app_module, "_service", service)
    monkeypatch.setattr(app_module, "_runs", {})
    with TestClient(app_module.app) as test_client:
        yield test_client


def test_healthz(client):
    response = client.get("/healthz")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_index_review_feedback_flow(client):
    # Index
    r = client.post("/index", json={"repo_path": str(SAMPLE_PROJECT), "repo_id": "api-sample"})
    assert r.status_code == 200
    assert r.json()["files"] == 2

    # Review (202 accepted; TestClient runs background tasks before returning)
    r = client.post("/reviews", json={"repo_path": str(SAMPLE_PROJECT), "repo_id": "api-sample"})
    assert r.status_code == 202
    run_id = r.json()["run_id"]

    r = client.get(f"/reviews/{run_id}")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == RunStatus.COMPLETED.value
    findings = body["report"]["findings"]
    assert len(findings) >= 10

    # Feedback on the top finding
    fingerprint = findings[0]["fingerprint"]
    r = client.post(
        f"/findings/{fingerprint}/feedback",
        json={"repo_id": "api-sample", "verdict": "reject", "note": "not relevant here"},
    )
    assert r.status_code == 200
    assert r.json()["verdict"] == "reject"

    # Memory stats reflect it
    r = client.get("/memory/api-sample/stats")
    assert r.status_code == 200
    assert r.json()["feedback_events"] == 1


def test_unknown_run_is_404(client):
    assert client.get("/reviews/nope").status_code == 404
