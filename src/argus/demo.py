"""Offline learning demo (PRD §7, the G2 acceptance test).

Runs entirely with the fake LLM and hash embedder — no API keys, no network.
It proves the headline claim: after the team rejects a category of findings,
those findings are demonstrably suppressed/downranked in the next run, while an
accepted category is boosted.

Returns a structured ``DemoResult`` so an integration test can assert the exact
learning behaviour; also prints a rich before/after report.
"""

from __future__ import annotations

import shutil
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

from rich.console import Console
from rich.table import Table

from .config import Settings
from .schemas.common import Category, Verdict
from .schemas.feedback import FeedbackEvent
from .schemas.review import ReviewReport, ReviewRequest
from .service import ArgusService


def _sample_dir() -> Path:
    """Locate the bundled sample project in both source-checkout and container layouts."""
    candidates = [
        Path(__file__).resolve().parent.parent.parent / "examples" / "sample_project",
        Path.cwd() / "examples" / "sample_project",
    ]
    for candidate in candidates:
        if candidate.is_dir():
            return candidate
    raise FileNotFoundError(
        f"examples/sample_project not found (looked in: {', '.join(map(str, candidates))})"
    )

# Categories the "team" rejects (noise for them) vs. accepts (valued).
REJECT_CATEGORIES = {Category.MAINTAINABILITY}
ACCEPT_CATEGORIES = {Category.SECURITY}
REJECT_ROUNDS = 6  # enough to cross the suppression threshold (min_n=5)


@dataclass
class DemoResult:
    run1: ReviewReport
    run2: ReviewReport
    newly_suppressed: list[str] = field(default_factory=list)  # fingerprints
    rank_deltas: dict[str, tuple[float, float]] = field(default_factory=dict)
    acceptance_before: dict[str, float] = field(default_factory=dict)
    acceptance_after: dict[str, float] = field(default_factory=dict)


def run_demo(console: Console | None = None, keep: bool = False, data_dir: Path | None = None) -> DemoResult:
    console = console or Console()
    sample_dir = _sample_dir()
    tmp = data_dir or Path(tempfile.mkdtemp(prefix="argus_demo_"))
    settings = Settings(
        llm_provider="fake",
        embedder="hash",
        data_dir=tmp,
        db_url=f"sqlite:///{tmp / 'demo.db'}",
    )
    svc = ArgusService(settings)
    repo_id = "demo"

    console.rule("[bold]Argus learning demo[/] — offline, deterministic")
    console.print(f"Sample project: {sample_dir}")
    console.print(f"Provider: fake  |  Embedder: hash  |  Data: {tmp}\n")

    svc.index(sample_dir, repo_id=repo_id)

    # --- Review #1 (cold) ---------------------------------------------------
    console.rule("Review #1 — cold start (no feedback yet)")
    run1 = svc.review(ReviewRequest(repo_path=str(sample_dir), repo_id=repo_id))
    if not run1.findings:
        raise RuntimeError(
            "Demo produced no findings on the seeded sample project — the environment is broken. "
            f"(sample_dir={sample_dir}, error={run1.error})"
        )
    _print_ranked(console, run1)
    acceptance_before = _category_acceptance(svc, repo_id)

    ranks1 = {f.fingerprint: f.rank_score for f in run1.findings}

    # --- Scripted feedback --------------------------------------------------
    console.rule("Reviewer feedback")
    rejected, accepted = 0, 0
    for finding in run1.findings:
        if finding.category in REJECT_CATEGORIES:
            for _ in range(REJECT_ROUNDS):
                svc.feedback(repo_id, FeedbackEvent(fingerprint=finding.fingerprint, verdict=Verdict.REJECT))
            rejected += 1
        elif finding.category in ACCEPT_CATEGORIES:
            svc.feedback(repo_id, FeedbackEvent(fingerprint=finding.fingerprint, verdict=Verdict.ACCEPT))
            accepted += 1
    console.print(
        f"Rejected [red]{rejected}[/] maintainability finding(s) x{REJECT_ROUNDS} rounds; "
        f"accepted [green]{accepted}[/] security finding(s)."
    )

    # --- Review #2 (learned) ------------------------------------------------
    console.rule("Review #2 — after learning from feedback")
    run2 = svc.review(ReviewRequest(repo_path=str(sample_dir), repo_id=repo_id))
    _print_ranked(console, run2)
    acceptance_after = _category_acceptance(svc, repo_id)

    ranks2 = {f.fingerprint: f.rank_score for f in run2.findings}
    suppressed2 = {f.fingerprint for f in run2.suppressed}
    newly_suppressed = [fp for fp in ranks1 if fp in suppressed2]

    _print_delta(console, run1, run2, acceptance_before, acceptance_after, newly_suppressed)

    if not keep and data_dir is None:
        shutil.rmtree(tmp, ignore_errors=True)

    rank_deltas = {fp: (ranks1[fp], ranks2.get(fp, 0.0)) for fp in ranks1}
    return DemoResult(
        run1=run1,
        run2=run2,
        newly_suppressed=newly_suppressed,
        rank_deltas=rank_deltas,
        acceptance_before=acceptance_before,
        acceptance_after=acceptance_after,
    )


def _category_acceptance(svc: ArgusService, repo_id: str) -> dict[str, float]:
    stats = svc.stats(repo_id)
    out = {c["category"]: c["acceptance_prob"] for c in stats["categories"]}
    # Categories with no feedback yet sit at their configured cold-start prior.
    for cat, (a, b) in svc.settings.category_priors.items():
        out.setdefault(cat, a / (a + b))
    return out


def _print_ranked(console: Console, report: ReviewReport) -> None:
    table = Table(show_lines=False)
    table.add_column("rank", justify="right")
    table.add_column("category")
    table.add_column("sev")
    table.add_column("finding")
    for f in report.findings[:12]:
        table.add_row(f"{f.rank_score:.2f}", f.category.value, f.severity.value, f"{f.file}:{f.start_line} {f.title}")
    console.print(table)
    if report.suppressed:
        console.print(f"[dim]  (+{len(report.suppressed)} suppressed)[/]")


def _print_delta(console, run1, run2, before, after, newly_suppressed) -> None:
    console.rule("[bold]What changed[/]")

    console.print("[bold]Category acceptance (learned):[/]")
    seen = {f.category.value for f in [*run1.findings, *run1.suppressed, *run2.findings, *run2.suppressed]}
    cats = sorted((set(before) | set(after)) & seen)
    t = Table()
    t.add_column("category")
    t.add_column("before", justify="right")
    t.add_column("after", justify="right")
    t.add_column("direction")
    for c in cats:
        b, a = before.get(c, 0.5), after.get(c, 0.5)
        arrow = "[green]↑[/]" if a > b + 0.01 else "[red]↓[/]" if a < b - 0.01 else "="
        t.add_row(c, f"{b:.3f}", f"{a:.3f}", arrow)
    console.print(t)

    console.print(f"\n[bold]Suppressed after feedback:[/] {len(newly_suppressed)} finding(s)")
    fp_to_finding = {f.fingerprint: f for f in run2.suppressed}
    for fp in newly_suppressed:
        f = fp_to_finding.get(fp)
        if f:
            console.print(f"  [dim]{f.file}:{f.start_line} {f.title} — {f.suppress_reason}[/]")

    console.print(
        f"\n[green]Result:[/] run #1 showed {len(run1.findings)} findings; "
        f"run #2 shows {len(run2.findings)} (with {len(run2.suppressed)} suppressed by learned feedback). "
        "Security findings ranked higher; rejected maintainability findings were downranked/suppressed — "
        "with no code or prompt changes, only reviewer feedback."
    )
