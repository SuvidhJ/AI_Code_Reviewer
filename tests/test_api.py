"""HTTP API contract tests (offline service injected)."""

import pytest
from fastapi.testclient import TestClient

import argus.api.server as app_module
from argus.rag.embeddings import HashingEmbedder
from argus.rag.store import InMemoryVectorStore
from argus.schemas.common import RunStatus
from argus.service import ArgusService
from tests.conftest import SAMPLE_PROJECT

pytestmark = pytest.mark.integration


@pytest.fixture
def client(service, monkeypatch):
    monkeypatch.setattr(app_module, "_service", service)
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


def test_run_status_is_durable_across_processes(client, service):
    """Status must come from the store, not process memory.

    A second API process (or uvicorn worker) shares only the database, so a run
    registered by one must be visible to the other. Simulating that by reading
    the status through a fresh service on the same DB.
    """
    r = client.post("/reviews", json={"repo_path": str(SAMPLE_PROJECT), "repo_id": "durable"})
    run_id = r.json()["run_id"]

    other_process = ArgusService(
        settings=service.settings,
        vector_store=InMemoryVectorStore(),
        embedder=HashingEmbedder(),
    )
    assert other_process.get_run_status(run_id) is RunStatus.COMPLETED
    assert other_process.get_report(run_id) is not None


def test_pending_run_is_visible_to_another_process(service):
    """The regression: an in-flight run had no report yet, so its status lived
    only in the accepting process and every other worker answered 404."""
    service.create_run("run-pending", "durable", RunStatus.PENDING)

    other_process = ArgusService(
        settings=service.settings,
        vector_store=InMemoryVectorStore(),
        embedder=HashingEmbedder(),
    )
    assert other_process.get_run_status("run-pending") is RunStatus.PENDING
    assert other_process.get_report("run-pending") is None  # empty payload, not a parse error


def test_finishing_a_run_preserves_its_registration(service):
    """create_run must never clobber a report already stored for that run."""
    service.create_run("run-twice", "durable", RunStatus.PENDING)
    service.set_run_status("run-twice", RunStatus.RUNNING)
    service.create_run("run-twice", "durable", RunStatus.PENDING)  # a retry/dupe
    assert service.get_run_status("run-twice") is RunStatus.RUNNING


def test_review_with_bad_diff_base_ends_in_a_terminal_state(client):
    """A run that fails before analysis must not be left stuck at 'running'."""
    r = client.post(
        "/reviews",
        json={"repo_path": str(SAMPLE_PROJECT), "repo_id": "difffail", "diff_base": "no-such-ref"},
    )
    run_id = r.json()["run_id"]
    body = client.get(f"/reviews/{run_id}").json()
    assert body["status"] == RunStatus.FAILED.value
