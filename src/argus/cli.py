"""Argus command-line interface."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import typer
from rich.console import Console

from .config import Settings, get_settings
from .reporting import render_markdown, render_report
from .schemas.common import RunStatus, Severity, Verdict
from .schemas.feedback import FeedbackEvent
from .schemas.review import ReviewRequest
from .service import ArgusService

app = typer.Typer(add_completion=False, help="Argus — multi-agent AI code review.")
console = Console()

# Severity enum is declared most-severe-first; index = rank.
_SEV_ORDER = list(Severity)


def _service(settings: Settings | None = None) -> ArgusService:
    return ArgusService(settings or get_settings())


def _write(path: str, content: str) -> None:
    if path == "-":
        sys.stdout.write(content)
    else:
        Path(path).write_text(content, encoding="utf-8")
        console.print(f"[dim]Wrote {path}[/]")


@app.command()
def index(
    repo_path: str = typer.Argument(..., help="Path to the repository to index"),
    repo_id: str = typer.Option(None, help="Index namespace (defaults to directory name)"),
) -> None:
    """Build the RAG index for a repository."""
    result = _service().index(repo_path, repo_id)
    console.print(f"[green]Indexed[/] {result.repo_id}: {result.files} files, {result.chunks} chunks")


@app.command()
def review(
    repo_path: str = typer.Argument(..., help="Path to the repository to review"),
    repo_id: str = typer.Option(None, help="Repo namespace (defaults to directory name)"),
    files: list[str] = typer.Option(None, "--file", help="Limit review to these files (repeatable)"),
    agents: list[str] = typer.Option(None, "--agent", help="Override reviewer agents (repeatable)"),
    diff_base: str = typer.Option(
        None, "--diff-base",
        help="Git ref to diff against (e.g. origin/main): review only changed files, "
        "report only findings on changed lines",
    ),
    json_out: bool = typer.Option(False, "--json", help="Emit the report as JSON"),
    markdown_out: str = typer.Option(
        None, "--markdown", help="Write a Markdown report (PR-comment ready); '-' for stdout"
    ),
    sarif_out: str = typer.Option(
        None, "--sarif", help="Write a SARIF 2.1.0 report (GitHub code scanning); '-' for stdout"
    ),
    fail_on: Severity = typer.Option(
        None, "--fail-on",
        help="Exit with code 1 if any finding at or above this severity remains (CI gate)",
    ),
    no_verify: bool = typer.Option(False, "--no-verify", help="Skip the LLM verification pass"),
    no_cache: bool = typer.Option(
        False, "--no-cache", help="Ignore the LLM response cache and re-ask the provider"
    ),
) -> None:
    """Run a full multi-agent review (or a diff-scoped one with --diff-base)."""
    settings = get_settings()
    if no_verify:
        settings = settings.model_copy(update={"verify_findings": False})
    if no_cache:
        settings = settings.model_copy(update={"llm_cache": False})
    svc = _service(settings)
    request = ReviewRequest(
        repo_path=repo_path, repo_id=repo_id, target_files=files or None,
        agents=agents or None, diff_base=diff_base,
    )
    report = svc.review(request)

    if report.status is RunStatus.FAILED:
        console.print(f"[red]Review failed:[/] {report.error}")
        raise typer.Exit(code=2)

    if json_out:
        console.print_json(report.model_dump_json())
    else:
        render_report(report, console)
    if markdown_out:
        _write(markdown_out, render_markdown(report))
    if sarif_out:
        from .sarif import report_to_sarif

        _write(sarif_out, json.dumps(report_to_sarif(report), indent=2))
    if not json_out:
        console.print(f"\n[dim]Give feedback: argus feedback {report.repo_id} <fingerprint> --verdict reject[/]")

    if fail_on is not None:
        gate = _SEV_ORDER.index(fail_on)
        blocking = [f for f in report.findings if _SEV_ORDER.index(f.severity) <= gate]
        if blocking:
            console.print(
                f"[red]{len(blocking)} finding(s) at or above {fail_on.value} — failing the build.[/]"
            )
            raise typer.Exit(code=1)


@app.command()
def feedback(
    repo_id: str = typer.Argument(..., help="Repo namespace"),
    fingerprint: str = typer.Argument(..., help="Finding fingerprint (shown in the review table)"),
    verdict: Verdict = typer.Option(..., "--verdict", help="accept | reject | edit"),
    edit_text: str = typer.Option(None, help="Corrected suggestion (for --verdict edit)"),
    note: str = typer.Option(None, help="Optional rationale"),
) -> None:
    """Record reviewer feedback on a finding (drives learning)."""
    svc = _service()
    event = FeedbackEvent(fingerprint=fingerprint, verdict=verdict, edit_text=edit_text, note=note)
    matched = svc.feedback(repo_id, event)
    console.print(f"[green]Recorded[/] {verdict.value} for {fingerprint} in {repo_id}")
    if not matched:
        console.print(
            "[yellow]Warning:[/] no stored finding matches that fingerprint — the event was "
            "recorded at fingerprint level only (category/rule learning skipped)."
        )


@app.command()
def stats(repo_id: str = typer.Argument(..., help="Repo namespace")) -> None:
    """Show learned calibration stats for a repository."""
    data = _service().stats(repo_id)
    console.print_json(json.dumps(data))


@app.command()
def distill(repo_id: str = typer.Argument(..., help="Repo namespace")) -> None:
    """Distill accumulated feedback into team guidelines (one LLM pass)."""
    version = _service().distill(repo_id)
    if version:
        console.print(f"[green]Distilled[/] guidelines v{version} for {repo_id}")
    else:
        console.print("[yellow]No guidelines produced (no feedback yet?)[/]")


@app.command()
def reset(
    repo_id: str = typer.Argument(..., help="Repo namespace"),
    yes: bool = typer.Option(False, "--yes", "-y", help="Skip the confirmation prompt"),
) -> None:
    """Erase everything learned for a repository (feedback, calibration, RAG index)."""
    if not yes:
        typer.confirm(f"Erase all learned memory and the index for {repo_id!r}?", abort=True)
    _service().reset(repo_id)
    console.print(f"[green]Reset[/] {repo_id}: memory and index erased.")


@app.command()
def eval(  # the CLI command really is called "eval"; shadowing the builtin is local
    corpus: str = typer.Argument("evals/corpus", help="Corpus directory or a single case file"),
    case: list[str] = typer.Option(None, "--case", help="Run only these case ids (repeatable)"),
    json_out: str = typer.Option(None, "--json", help="Write the full result as JSON; '-' for stdout"),
    min_recall: float = typer.Option(
        None, "--min-recall", help="Exit 1 if recall falls below this (CI gate)"
    ),
    max_false_positives: int = typer.Option(
        None, "--max-fp", help="Exit 1 if more than this many traps are tripped"
    ),
    show_extras: bool = typer.Option(
        False, "--extras", help="List findings the corpus does not mention (triage them)"
    ),
) -> None:
    """Measure review quality against the evaluation corpus."""
    from .eval import CorpusError, load_corpus, run_corpus

    settings = get_settings()
    if settings.llm_provider == "fake":
        console.print(
            "[yellow]Provider is 'fake'[/] — only the deterministic AST rules are being "
            "measured. Set ARGUS_LLM_PROVIDER to evaluate real review quality.\n"
        )
    try:
        cases = load_corpus(Path(corpus), only=list(case) if case else None)
    except CorpusError as exc:
        console.print(f"[red]Corpus error:[/] {exc}")
        raise typer.Exit(code=2) from exc

    console.print(f"Running [bold]{len(cases)}[/] case(s) against [bold]{settings.llm_provider}[/]…\n")
    summary = run_corpus(settings, cases, on_case=lambda r: _print_case(r, show_extras))
    _print_eval_summary(summary)

    if json_out:
        _write(json_out, json.dumps(_eval_payload(summary), indent=2))

    failed = (min_recall is not None and summary.recall < min_recall) or (
        max_false_positives is not None and summary.false_positives > max_false_positives
    )
    if failed:
        console.print("[red]Quality gate failed.[/]")
        raise typer.Exit(code=1)


def _print_case(result, show_extras: bool) -> None:
    mark = "[green]PASS[/]" if result.passed else "[red]FAIL[/]"
    console.print(f"{mark} [bold]{result.case_id}[/]  {result.hits}/{result.expected_total} found")
    if result.error:
        console.print(f"       [red]error:[/] {result.error}")
    for exp in result.expectations:
        if not exp.found:
            console.print(f"       [yellow]missed:[/] {exp.note}")
    for v in result.violations:
        console.print(f"       [red]false positive:[/] {v.file}:{v.line} {v.title} — {v.note}")
    if show_extras:
        for e in result.extras:
            console.print(f"       [dim]extra:[/] {e.file}:{e.line} [{e.severity}] {e.title}")


def _print_eval_summary(summary) -> None:
    from rich.table import Table

    table = Table(title="Evaluation summary", show_header=True)
    table.add_column("Metric")
    table.add_column("Value", justify="right")
    table.add_row("Cases passed", f"{summary.cases_passed}/{len(summary.results)}")
    table.add_row("Recall (issues found)", f"{summary.recall:.0%}  ({summary.hits}/{summary.expected_total})")
    table.add_row("False positives (traps tripped)", str(summary.false_positives))
    table.add_row("Precision (of scored findings)", f"{summary.precision:.0%}")
    table.add_row("F1", f"{summary.f1:.2f}")
    table.add_row("Unlisted extras (triage)", str(summary.extras))
    if summary.errors:
        table.add_row("[red]Cases that errored[/]", f"[red]{summary.errors}[/]")
    console.print()
    console.print(table)
    if summary.errors:
        console.print(
            f"[yellow]Warning:[/] {summary.errors} case(s) errored — an agent that never "
            "ran contributes misses it did not earn, so recall here is a floor, not a "
            "measurement. Fix the errors (usually rate limiting: lower ARGUS_LLM_RPM) "
            "and re-run; cached answers make the retry nearly free."
        )


def _eval_payload(summary) -> dict:
    return {
        "provider": summary.provider,
        "recall": summary.recall,
        "precision": summary.precision,
        "f1": summary.f1,
        "hits": summary.hits,
        "expected_total": summary.expected_total,
        "false_positives": summary.false_positives,
        "extras": summary.extras,
        "cases_passed": summary.cases_passed,
        "cases": [r.model_dump() for r in summary.results],
    }


@app.command()
def cache(
    clear: bool = typer.Option(False, "--clear", help="Delete every cached response"),
) -> None:
    """Inspect or clear the LLM response cache."""
    from .llm.cache import SqliteResponseCache

    settings = get_settings()
    store = SqliteResponseCache(settings.llm_cache_path(), settings.llm_cache_ttl_hours)
    if clear:
        console.print(f"[green]Cleared[/] {store.clear()} cached response(s)")
        return
    console.print_json(json.dumps(store.stats()))


@app.command()
def demo(
    keep: bool = typer.Option(False, help="Keep the demo data directory afterwards"),
) -> None:
    """Run the offline learning demo (index → review → feedback → re-review)."""
    from .demo import run_demo

    run_demo(console=console, keep=keep)


if __name__ == "__main__":
    app()
