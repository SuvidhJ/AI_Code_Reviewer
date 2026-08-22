"""Verification pass: an adversarial second look that kills false positives.

LLM reviewers optimise for coverage; this stage optimises for precision. Each
LLM finding is re-examined against the *full* file it cites — does the issue
actually manifest, or is it already guarded, misread, unreachable, or a nitpick?
This mirrors the design of the highest-precision production reviewers
(independent confidence scoring + a threshold gate), which is what keeps
false-positive rates low enough that people keep reading the reports.

AST findings never enter verification — they are deterministic. Rejected and
below-threshold findings are not deleted: they move to the report's suppressed
appendix with the verifier's reason, consistent with the never-silently-drop
principle used everywhere else in Argus.

The pass fails open: if the verifier call errors, findings pass through
unverified rather than being lost.
"""

from __future__ import annotations

import logging
from concurrent.futures import ThreadPoolExecutor

from ..llm.base import BaseLLMClient, LLMError
from ..schemas.common import VerifyVerdict
from ..schemas.findings import Finding, VerificationOutput
from ..schemas.llm import LLMRequest
from ..schemas.review import LLMUsage
from .agentic import render_tools_section, run_investigation
from .toolbox import ReviewToolbox

log = logging.getLogger(__name__)


def render_verify_prompt(
    file_path: str,
    file_content: str,
    findings: list[Finding],
    tools_section: str = "",
) -> str:
    """One file, all its candidate findings, refs the model must echo back."""
    numbered = "\n".join(f"{i}| {line}" for i, line in enumerate(file_content.splitlines(), start=1))
    lines = [f'## File under verification\n<file path="{file_path}">\n{numbered}\n</file>', "", "## Candidate findings"]
    for i, f in enumerate(findings, start=1):
        lines.append(
            f'<candidate ref="F{i}" category="{f.category.value}" severity="{f.severity.value}" '
            f'confidence={f.confidence:.2f} lines="{f.start_line}-{f.end_line}">\n'
            f"{f.title}: {f.message}\n"
            + (f"Flagged code:\n{f.snippet}\n" if f.snippet else "")
            + "</candidate>"
        )
    if tools_section:
        lines.append("\n" + tools_section)
    lines.append(
        "\n## Task\nVerify each candidate against the full file. "
        "Return one item per candidate ref as structured output."
    )
    return "\n".join(lines)


class VerificationResult:
    def __init__(self) -> None:
        self.confirmed: list[Finding] = []
        self.rejected: list[Finding] = []
        self.usage = LLMUsage()


class FindingVerifier:
    """Runs the verification pass over LLM findings, one call per cited file."""

    def __init__(
        self,
        client: BaseLLMClient,
        system_prompt: str,
        threshold: float = 0.5,
        max_output_tokens: int = 4096,
        max_workers: int = 4,
        max_rounds: int = 2,
        max_requests_per_round: int = 4,
    ) -> None:
        self.client = client
        self.system_prompt = system_prompt
        self.threshold = threshold
        self.max_output_tokens = max_output_tokens
        self.max_workers = max_workers
        self.max_rounds = max_rounds
        self.max_requests_per_round = max_requests_per_round

    def verify(
        self,
        findings: list[Finding],
        file_contents: dict[str, str],
        toolbox: ReviewToolbox | None = None,
    ) -> VerificationResult:
        result = VerificationResult()
        by_file: dict[str, list[Finding]] = {}
        for f in findings:
            by_file.setdefault(f.file, []).append(f)

        groups = list(by_file.items())
        with ThreadPoolExecutor(max_workers=min(self.max_workers, max(1, len(groups)))) as pool:
            outcomes = list(
                pool.map(
                    lambda g: self._verify_file(g[0], g[1], file_contents.get(g[0], ""), toolbox),
                    groups,
                )
            )
        for confirmed, rejected, usage in outcomes:
            result.confirmed.extend(confirmed)
            result.rejected.extend(rejected)
            result.usage = result.usage.add(usage)
        return result

    def _verify_file(
        self, file_path: str, findings: list[Finding], content: str, toolbox: ReviewToolbox | None
    ) -> tuple[list[Finding], list[Finding], LLMUsage]:
        tools_section = (
            render_tools_section(self.max_rounds, self.max_requests_per_round) if toolbox else ""
        )
        request = LLMRequest(
            system=self.system_prompt,
            user=render_verify_prompt(file_path, content, findings, tools_section),
            response_model=VerificationOutput,
            max_output_tokens=self.max_output_tokens,
        )
        try:
            response, usage = run_investigation(
                self.client, request, toolbox,
                max_rounds=self.max_rounds if toolbox else 0,
                max_requests_per_round=self.max_requests_per_round,
            )
        except LLMError as exc:
            # Fail open: an unverifiable finding is still a finding.
            log.warning("Verification failed for %s (%s); passing findings through unverified", file_path, exc)
            return findings, [], LLMUsage()

        output: VerificationOutput = response.parsed  # type: ignore[assignment]
        by_ref = {item.finding_ref: item for item in output.items}
        confirmed: list[Finding] = []
        rejected: list[Finding] = []
        for i, finding in enumerate(findings, start=1):
            item = by_ref.get(f"F{i}")
            if item is None:
                # Model skipped it — fail open, keep it unverified.
                log.warning("Verifier returned no item for F%d in %s; keeping finding", i, file_path)
                confirmed.append(finding)
                continue
            if item.verdict is VerifyVerdict.REJECT:
                finding.verify_reason = item.reason
                finding.suppress_reason = f"verification: {item.reason}"
                rejected.append(finding)
            elif item.confidence < self.threshold:
                finding.verify_reason = item.reason
                finding.suppress_reason = (
                    f"verification: confidence {item.confidence:.2f} < threshold {self.threshold:.2f}"
                    + (f" — {item.reason}" if item.reason else "")
                )
                rejected.append(finding)
            else:
                finding.verified = True
                finding.verify_reason = item.reason
                # The verifier saw the whole file; its calibrated confidence
                # supersedes the reviewer's first impression in ranking.
                finding.confidence = item.confidence
                confirmed.append(finding)
        return confirmed, rejected, usage
