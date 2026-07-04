"""Render review reports to the terminal (shared by CLI and demo)."""

from __future__ import annotations

from rich.console import Console
from rich.table import Table

from .schemas.common import Severity
from .schemas.review import ReviewReport

_SEV_STYLE = {
    Severity.CRITICAL: "bold red",
    Severity.HIGH: "red",
    Severity.MEDIUM: "yellow",
    Severity.LOW: "cyan",
    Severity.INFO: "dim",
}


def render_report(report: ReviewReport, console: Console | None = None, show_suppressed: bool = True) -> None:
    console = console or Console()
    console.rule(f"[bold]Argus review — {report.repo_id}[/] (run {report.run_id[:8]})")

    s = report.stats
    console.print(
        f"Files: {s.files_reviewed}  |  Findings: {s.findings_total}  |  "
        f"Suppressed: {s.findings_suppressed}  |  "
        f"Tokens: {s.usage.input_tokens}in/{s.usage.output_tokens}out  |  "
        f"{s.duration_seconds}s"
    )
    if report.error:
        console.print(f"[yellow]Note:[/] {report.error}")

    if report.findings:
        table = Table(show_lines=False, expand=True)
        table.add_column("Rank", justify="right", width=6)
        table.add_column("Sev", width=8)
        table.add_column("Cat", width=14)
        table.add_column("Src", width=6)
        table.add_column("Location", width=22)
        table.add_column("Finding")
        table.add_column("Fingerprint", width=16, style="dim")
        for f in report.findings:
            table.add_row(
                f"{f.rank_score:.2f}",
                f"[{_SEV_STYLE[f.severity]}]{f.severity.value}[/]",
                f.category.value,
                f.source.value,
                f"{f.file}:{f.start_line}",
                f.title,
                f.fingerprint,
            )
        console.print(table)
    else:
        console.print("[green]No findings.[/]")

    if show_suppressed and report.suppressed:
        console.print(f"\n[dim]Suppressed by learned feedback ({len(report.suppressed)}):[/]")
        for f in report.suppressed:
            console.print(f"  [dim]{f.file}:{f.start_line} {f.title} — {f.suppress_reason}[/]")

    if report.agent_summaries:
        console.print("\n[bold]Agent summaries:[/]")
        for role, summary in report.agent_summaries.items():
            console.print(f"  [cyan]{role}[/]: {summary}")
