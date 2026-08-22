"""FastAPI gateway (ADR-0006).

Thin: accept work, dispatch through the shared pipeline, serve results. Reviews
run in a background task so the HTTP call returns immediately with a run_id.

Hardening (both opt-in via settings, on by default for local use = off):

* ``ARGUS_API_TOKEN`` — when set, every endpoint except ``/healthz`` requires
  ``Authorization: Bearer <token>``.
* ``ARGUS_ALLOWED_REPO_ROOTS`` — when set, ``repo_path`` arguments must resolve
  inside one of the listed directories (the API reads arbitrary paths otherwise).
"""

from __future__ import annotations

import json
import logging
import secrets
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import BackgroundTasks, Depends, FastAPI, Header, HTTPException, Response
from pydantic import BaseModel

from ..config import get_settings
from ..reporting import render_markdown
from ..sarif import report_to_sarif
from ..schemas.common import RunStatus, Verdict
from ..schemas.feedback import FeedbackEvent
from ..schemas.review import ReviewRequest
from ..service import ArgusService

log = logging.getLogger(__name__)

_service: ArgusService | None = None


def get_service() -> ArgusService:
    global _service
    if _service is None:
        _service = ArgusService(get_settings())
    return _service


def require_auth(authorization: str | None = Header(default=None)) -> None:
    token = get_settings().api_token
    if not token:
        return
    expected = f"Bearer {token}"
    if authorization is None or not secrets.compare_digest(authorization, expected):
        raise HTTPException(status_code=401, detail="Missing or invalid bearer token")


def check_repo_path(repo_path: str) -> Path:
    resolved = Path(repo_path).resolve()
    roots = get_settings().allowed_repo_root_list()
    if roots and not any(resolved.is_relative_to(root) for root in roots):
        raise HTTPException(status_code=403, detail="repo_path is outside the allowed roots")
    return resolved


@asynccontextmanager
async def lifespan(app: FastAPI):
    get_service()  # eager-build so the first request isn't slow
    yield


app = FastAPI(title="Argus Code Review", version="0.1.0", lifespan=lifespan)
_authed = [Depends(require_auth)]


# -- request/response models -------------------------------------------------
class IndexRequest(BaseModel):
    repo_path: str
    repo_id: str | None = None


class IndexResponse(BaseModel):
    repo_id: str
    files: int
    chunks: int


class ReviewAccepted(BaseModel):
    run_id: str
    status: str


class FeedbackRequest(BaseModel):
    repo_id: str
    verdict: Verdict
    author: str = "reviewer"
    edit_text: str | None = None
    note: str | None = None


# -- endpoints ---------------------------------------------------------------
@app.get("/healthz")
def healthz() -> dict:
    return {"status": "ok", "provider": get_settings().llm_provider}


@app.post("/index", response_model=IndexResponse, dependencies=_authed)
def index(req: IndexRequest) -> IndexResponse:
    # Index the path we validated, not the raw one — otherwise the check and the
    # read can disagree (relative paths, symlinks, trailing separators).
    repo_path = check_repo_path(req.repo_path)
    result = get_service().index(repo_path, req.repo_id)
    return IndexResponse(repo_id=result.repo_id, files=result.files, chunks=result.chunks)


def _run_review(request: ReviewRequest) -> None:
    svc = get_service()
    svc.set_run_status(request.run_id, RunStatus.RUNNING)
    try:
        # review() persists its own report; mirror its status for runs that end
        # before a report is written (bad diff base, nothing to review).
        report = svc.review(request)
        svc.set_run_status(request.run_id, report.status)
    except Exception:
        log.exception("Review %s failed", request.run_id)
        svc.set_run_status(request.run_id, RunStatus.FAILED)


@app.post("/reviews", response_model=ReviewAccepted, status_code=202, dependencies=_authed)
def create_review(request: ReviewRequest, background: BackgroundTasks) -> ReviewAccepted:
    repo_path = check_repo_path(request.repo_path)
    request = request.model_copy(update={"repo_path": str(repo_path)})
    svc = get_service()
    svc.create_run(
        request.run_id, svc.resolve_repo_id(repo_path, request.repo_id), RunStatus.PENDING
    )
    background.add_task(_run_review, request)
    return ReviewAccepted(run_id=request.run_id, status=RunStatus.PENDING.value)


def _load_report(run_id: str):
    report = get_service().get_report(run_id)
    if report is None:
        raise HTTPException(status_code=404, detail="Unknown run_id or review not finished")
    return report


@app.get("/reviews/{run_id}", dependencies=_authed)
def get_review(run_id: str) -> dict:
    svc = get_service()
    report = svc.get_report(run_id)
    if report is not None:
        return {"status": report.status.value, "report": report.model_dump(mode="json")}
    status = svc.get_run_status(run_id)
    if status is None:
        raise HTTPException(status_code=404, detail="Unknown run_id")
    return {"status": status.value, "report": None}


@app.get("/reviews/{run_id}/sarif", dependencies=_authed)
def get_review_sarif(run_id: str) -> Response:
    """The finished report as SARIF 2.1.0 (GitHub code scanning et al.)."""
    report = _load_report(run_id)
    return Response(
        content=json.dumps(report_to_sarif(report), indent=2),
        media_type="application/sarif+json",
    )


@app.get("/reviews/{run_id}/markdown", dependencies=_authed)
def get_review_markdown(run_id: str) -> Response:
    """The finished report as Markdown, pasteable as a PR comment."""
    report = _load_report(run_id)
    return Response(content=render_markdown(report), media_type="text/markdown")


@app.post("/findings/{fingerprint}/feedback", dependencies=_authed)
def submit_feedback(fingerprint: str, req: FeedbackRequest) -> dict:
    svc = get_service()
    event = FeedbackEvent(
        fingerprint=fingerprint,
        verdict=req.verdict,
        author=req.author,
        edit_text=req.edit_text,
        note=req.note,
    )
    matched = svc.feedback(req.repo_id, event)
    return {
        "status": "recorded",
        "fingerprint": fingerprint,
        "verdict": req.verdict.value,
        "matched_finding": matched,
    }


@app.get("/memory/{repo_id}/stats", dependencies=_authed)
def memory_stats(repo_id: str) -> dict:
    return get_service().stats(repo_id)


@app.post("/memory/{repo_id}/distill", dependencies=_authed)
def distill(repo_id: str) -> dict:
    version = get_service().distill(repo_id)
    return {"repo_id": repo_id, "guidelines_version": version}
