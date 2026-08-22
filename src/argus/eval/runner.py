"""Running the corpus through the real pipeline.

Each case gets its own throwaway repository *and* its own data directory, so
learned memory, the RAG index and the response cache never leak between cases —
a case that scored well only because a previous case taught the calibrator
would make the whole measurement meaningless.
"""

from __future__ import annotations

import logging
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from ..config import Settings
from ..rag.embeddings import build_embedder
from ..rag.store import InMemoryVectorStore
from ..schemas.review import ReviewRequest
from ..service import ArgusService
from .corpus import EvalCase
from .score import CaseResult, EvalSummary, score_case

log = logging.getLogger(__name__)


@contextmanager
def _isolated(settings: Settings, case: EvalCase) -> Iterator[tuple[Path, Settings]]:
    # The response cache is deliberately NOT isolated. It is keyed on the entire
    # request, so sharing it across cases can never change an answer — and
    # without it every evaluation run re-buys the same completions, which on a
    # request-budgeted free tier is the difference between iterating on the
    # corpus and running out of quota.
    cache_dir = settings.llm_cache_dir or settings.data_dir
    with tempfile.TemporaryDirectory(prefix=f"argus-eval-{case.id}-") as tmp:
        root = Path(tmp)
        repo = root / "repo"
        repo.mkdir()
        case.materialize(repo)
        yield repo, settings.model_copy(
            update={
                "data_dir": root / "data",
                "db_url": f"sqlite:///{root / 'eval.db'}",
                "llm_cache_dir": cache_dir,
            }
        )


def run_case(settings: Settings, case: EvalCase) -> CaseResult:
    with _isolated(settings, case) as (repo, case_settings):
        service = ArgusService(
            settings=case_settings,
            vector_store=InMemoryVectorStore(),
            embedder=build_embedder(case_settings.embedder),
        )
        try:
            service.index(repo, case.id)
            report = service.review(
                ReviewRequest(repo_path=str(repo), repo_id=case.id, agents=case.agents)
            )
        except Exception as exc:
            log.exception("Case %s raised", case.id)
            return score_case(case, [], error=f"{type(exc).__name__}: {exc}")

        # Any error is surfaced, not just a FAILED status. A review that
        # "completed" with two of three reviewers dead from rate limiting scores
        # as a pile of misses, and reading that as poor model quality would be
        # the single easiest way to draw a wrong conclusion from this harness.
        # Suppressed findings are deliberately excluded: the user never saw them.
        return score_case(case, report.findings, error=report.error)


def run_corpus(settings: Settings, cases: list[EvalCase], on_case=None) -> EvalSummary:
    summary = EvalSummary(provider=settings.llm_provider)
    for case in cases:
        result = run_case(settings, case)
        summary.results.append(result)
        if on_case is not None:
            on_case(result)
    return summary
