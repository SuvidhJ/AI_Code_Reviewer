"""API hardening: bearer-token auth, repo-root allowlist, report format endpoints."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

import argus.api.server as app_module
from argus.config import Settings
from tests.conftest import SAMPLE_PROJECT

pytestmark = pytest.mark.integration

TOKEN = "s3kr1t"


@pytest.fixture
def client(service, monkeypatch, tmp_path):
    locked = Settings(
        llm_provider="fake",
        embedder="hash",
        data_dir=tmp_path / "data",
        api_token=TOKEN,
        allowed_repo_roots=str(SAMPLE_PROJECT.parent),
    )
    monkeypatch.setattr(app_module, "_service", service)
    monkeypatch.setattr(app_module, "get_settings", lambda: locked)
    with TestClient(app_module.app) as test_client:
        yield test_client


def auth() -> dict:
    return {"Authorization": f"Bearer {TOKEN}"}


def test_healthz_stays_open(client):
    assert client.get("/healthz").status_code == 200


def test_endpoints_reject_missing_or_wrong_token(client):
    assert client.get("/memory/x/stats").status_code == 401
    assert client.get("/memory/x/stats", headers={"Authorization": "Bearer wrong"}).status_code == 401
    assert client.get("/memory/x/stats", headers=auth()).status_code == 200


def test_repo_path_outside_allowed_roots_is_403(client, tmp_path):
    outside = tmp_path / "elsewhere"
    outside.mkdir()
    r = client.post("/index", json={"repo_path": str(outside)}, headers=auth())
    assert r.status_code == 403
    r = client.post("/reviews", json={"repo_path": str(outside)}, headers=auth())
    assert r.status_code == 403


def test_review_flow_with_sarif_and_markdown_endpoints(client):
    r = client.post(
        "/reviews", json={"repo_path": str(SAMPLE_PROJECT), "repo_id": "hardened"}, headers=auth()
    )
    assert r.status_code == 202
    run_id = r.json()["run_id"]

    sarif = client.get(f"/reviews/{run_id}/sarif", headers=auth())
    assert sarif.status_code == 200
    assert sarif.json()["version"] == "2.1.0"

    md = client.get(f"/reviews/{run_id}/markdown", headers=auth())
    assert md.status_code == 200
    assert md.text.startswith("## Argus review")


def test_unknown_run_formats_are_404(client):
    assert client.get("/reviews/nope/sarif", headers=auth()).status_code == 404
    assert client.get("/reviews/nope/markdown", headers=auth()).status_code == 404
