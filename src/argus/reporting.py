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
    verify_note = (
        f"  |  Verify-rejected: {s.findings_verify_rejected}" if s.findings_verify_rejected else ""
    )
    cache_note = f" ({s.usage.cached_calls} cached)" if s.usage.cached_calls else ""
    console.print(
        f"Files: {s.files_reviewed}  |  Findings: {s.findings_total}  |  "
        f"Suppressed: {s.findings_suppressed}{verify_note}  |  "
        f"Tokens: {s.usage.input_tokens}in/{s.usage.output_tokens}out  |  "
        f"Calls: {s.usage.calls}{cache_note}  |  "
        f"{s.duration_seconds}s"
    )
    if report.error:
        console.print(f"[yellow]Note:[/] {report.error}")

    if report.findings:
        # No fixed widths: Rich shares space so the Finding column survives
        # narrow (80-col CI) terminals instead of collapsing to zero.
        table = Table(show_lines=False, expand=True)
        table.add_column("Rank", justify="right", no_wrap=True)
        table.add_column("Sev", no_wrap=True)
        table.add_column("Cat")
        table.add_column("Src", no_wrap=True)
        table.add_column("Location", overflow="fold")
        table.add_column("Finding", ratio=1)
        table.add_column("Fingerprint", style="dim", no_wrap=True)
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
        console.print(f"\n[dim]Suppressed (verification + learned feedback, {len(report.suppressed)}):[/]")
        for f in report.suppressed:
            console.print(f"  [dim]{f.file}:{f.start_line} {f.title} — {f.suppress_reason}[/]")

    if report.agent_summaries:
        console.print("\n[bold]Agent summaries:[/]")
        for role, summary in report.agent_summaries.items():
            console.print(f"  [cyan]{role}[/]: {summary}")


def render_markdown(report: ReviewReport) -> str:
    """Markdown rendering of a report — pasteable as a PR comment."""
    s = report.stats
    lines = [
        f"## Argus review — `{report.repo_id}` (run `{report.run_id[:8]}`)",
        "",
        f"**{s.findings_total}** finding(s) across **{s.files_reviewed}** file(s)"
        + (f", {s.findings_suppressed} suppressed" if s.findings_suppressed else "")
        + (f" ({s.findings_verify_rejected} rejected by verification)" if s.findings_verify_rejected else "")
        + (f", {s.findings_out_of_scope} outside the diff" if s.findings_out_of_scope else "")
        + ".",
        "",
    ]
    if report.error:
        lines += [f"> **Note:** {report.error}", ""]
    if report.findings:
        lines += [
            "| Rank | Severity | Category | Location | Finding | Fingerprint |",
            "|---:|---|---|---|---|---|",
        ]
        for f in report.findings:
            title = f.title.replace("|", "\\|")
            lines.append(
                f"| {f.rank_score:.2f} | {f.severity.value} | {f.category.value} "
                f"| `{f.file}:{f.start_line}` | {title} | `{f.fingerprint}` |"
            )
        lines.append("")
        for f in report.findings:
            if f.suggestion:
                lines += [f"- **{f.file}:{f.start_line} {f.title}** — {f.suggestion}"]
        lines.append("")
    else:
        lines += ["No findings.", ""]
    if report.suppressed:
        lines += ["<details><summary>Suppressed (verification + learned feedback, "
                  f"{len(report.suppressed)})</summary>", ""]
        for f in report.suppressed:
            lines.append(f"- `{f.file}:{f.start_line}` {f.title} — {f.suppress_reason}")
        lines += ["", "</details>", ""]
    return "\n".join(lines)
