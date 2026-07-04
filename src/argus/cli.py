"""Argus command-line interface."""

from __future__ import annotations

import json

import typer
from rich.console import Console

from .config import get_settings
from .reporting import render_report
from .schemas.common import Verdict
from .schemas.feedback import FeedbackEvent
from .schemas.review import ReviewRequest
from .service import ArgusService

app = typer.Typer(add_completion=False, help="Argus — multi-agent AI code review.")
console = Console()


def _service() -> ArgusService:
    return ArgusService(get_settings())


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
    json_out: bool = typer.Option(False, "--json", help="Emit the report as JSON"),
) -> None:
    """Run a full multi-agent review."""
    svc = _service()
    request = ReviewRequest(
        repo_path=repo_path, repo_id=repo_id, target_files=files or None, agents=agents or None
    )
    report = svc.review(request)
    if json_out:
        console.print_json(report.model_dump_json())
    else:
        render_report(report, console)
    console.print(f"\n[dim]Give feedback: argus feedback {report.repo_id} <fingerprint> --verdict reject[/]")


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
    svc.feedback(repo_id, event)
    console.print(f"[green]Recorded[/] {verdict.value} for {fingerprint} in {repo_id}")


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
def demo(
    keep: bool = typer.Option(False, help="Keep the demo data directory afterwards"),
) -> None:
    """Run the offline learning demo (index → review → feedback → re-review)."""
    from .demo import run_demo

    run_demo(console=console, keep=keep)


if __name__ == "__main__":
    app()
