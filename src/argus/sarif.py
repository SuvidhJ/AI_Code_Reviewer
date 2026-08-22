"""SARIF 2.1.0 export.

SARIF is the interchange format CI systems understand — GitHub code scanning,
Azure DevOps, VS Code SARIF viewers. Suppressed findings are emitted with a
``suppressions`` entry (kind=external) so downstream UIs hide them while the
data — and the learned reason — is preserved.
"""

from __future__ import annotations

from .schemas.common import Severity
from .schemas.findings import Finding
from .schemas.review import ReviewReport

_SARIF_SCHEMA = "https://raw.githubusercontent.com/oasis-tcs/sarif-spec/master/Schemata/sarif-schema-2.1.0.json"

_LEVEL = {
    Severity.CRITICAL: "error",
    Severity.HIGH: "error",
    Severity.MEDIUM: "warning",
    Severity.LOW: "note",
    Severity.INFO: "note",
}


def _rule_id(finding: Finding) -> str:
    return finding.rule_id or f"argus.{finding.agent_role}.{finding.category.value}"


def _result(finding: Finding) -> dict:
    result = {
        "ruleId": _rule_id(finding),
        "level": _LEVEL[finding.severity],
        "message": {"text": f"{finding.title}. {finding.message}"},
        "locations": [
            {
                "physicalLocation": {
                    "artifactLocation": {"uri": finding.file, "uriBaseId": "SRCROOT"},
                    "region": {"startLine": finding.start_line, "endLine": finding.end_line},
                }
            }
        ],
        "partialFingerprints": {"argus/fingerprint": finding.fingerprint},
        "properties": {
            "category": finding.category.value,
            "source": finding.source.value,
            "agent_role": finding.agent_role,
            "confidence": finding.confidence,
            "acceptance_prob": finding.acceptance_prob,
            "rank_score": finding.rank_score,
        },
    }
    if finding.suggestion:
        result["message"]["text"] += f" Suggestion: {finding.suggestion}"
    if finding.suppressed:
        result["suppressions"] = [
            {"kind": "external", "justification": finding.suppress_reason or "learned suppression"}
        ]
    return result


def report_to_sarif(report: ReviewReport) -> dict:
    findings = [*report.findings, *report.suppressed]
    rules: dict[str, dict] = {}
    for f in findings:
        rid = _rule_id(f)
        rules.setdefault(
            rid,
            {
                "id": rid,
                "shortDescription": {"text": f.title},
                "properties": {"category": f.category.value},
            },
        )
    return {
        "$schema": _SARIF_SCHEMA,
        "version": "2.1.0",
        "runs": [
            {
                "tool": {
                    "driver": {
                        "name": "Argus",
                        "informationUri": "https://github.com/argus-review/argus",
                        "version": "0.1.0",
                        "rules": sorted(rules.values(), key=lambda r: r["id"]),
                    }
                },
                "automationDetails": {"id": f"argus/{report.repo_id}/{report.run_id}"},
                "results": [_result(f) for f in findings],
            }
        ],
    }
