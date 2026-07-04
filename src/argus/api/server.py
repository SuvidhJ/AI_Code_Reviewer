"""FastAPI gateway (ADR-0006).

Thin: accept work, dispatch through the shared pipeline, serve results. Reviews
run in a background task so the HTTP call returns immediately with a run_id.
"""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import BackgroundTasks, FastAPI, HTTPException
from pydantic import BaseModel

from ..config import get_settings
from ..schemas.common import RunStatus, Verdict
from ..schemas.feedback import FeedbackEvent
from ..schemas.review import ReviewRequest
from ..service import ArgusService

log = logging.getLogger(__name__)

_service: ArgusService | None = None
_runs: dict[str, RunStatus] = {}


def get_service() -> ArgusService:
    global _service
    if _service is None:
        _service = ArgusService(get_settings())
    return _service


@asynccontextmanager
async def lifespan(app: FastAPI):
    get_service()  # eager-build so the first request isn't slow
    yield


app = FastAPI(title="Argus Code Review", version="0.1.0", lifespan=lifespan)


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


@app.post("/index", response_model=IndexResponse)
def index(req: IndexRequest) -> IndexResponse:
    result = get_service().index(req.repo_path, req.repo_id)
    return IndexResponse(repo_id=result.repo_id, files=result.files, chunks=result.chunks)


def _run_review(run_id: str, request: ReviewRequest) -> None:
    svc = get_service()
    _runs[run_id] = RunStatus.RUNNING
    try:
        svc.review(request)
        _runs[run_id] = RunStatus.COMPLETED
    except Exception:
        log.exception("Review %s failed", run_id)
        _runs[run_id] = RunStatus.FAILED


@app.post("/reviews", response_model=ReviewAccepted, status_code=202)
def create_review(request: ReviewRequest, background: BackgroundTasks) -> ReviewAccepted:
    _runs[request.run_id] = RunStatus.PENDING
    background.add_task(_run_review, request.run_id, request)
    return ReviewAccepted(run_id=request.run_id, status=RunStatus.PENDING.value)


@app.get("/reviews/{run_id}")
def get_review(run_id: str) -> dict:
    svc = get_service()
    report = svc.get_report(run_id)
    if report is not None:
        return {"status": report.status.value, "report": report.model_dump(mode="json")}
    status = _runs.get(run_id)
    if status is None:
        raise HTTPException(status_code=404, detail="Unknown run_id")
    return {"status": status.value, "report": None}


@app.post("/findings/{fingerprint}/feedback")
def submit_feedback(fingerprint: str, req: FeedbackRequest) -> dict:
    svc = get_service()
    event = FeedbackEvent(
        fingerprint=fingerprint,
        verdict=req.verdict,
        author=req.author,
        edit_text=req.edit_text,
        note=req.note,
    )
    svc.feedback(req.repo_id, event)
    return {"status": "recorded", "fingerprint": fingerprint, "verdict": req.verdict.value}


@app.get("/memory/{repo_id}/stats")
def memory_stats(repo_id: str) -> dict:
    return get_service().stats(repo_id)


@app.post("/memory/{repo_id}/distill")
def distill(repo_id: str) -> dict:
    version = get_service().distill(repo_id)
    return {"repo_id": repo_id, "guidelines_version": version}
