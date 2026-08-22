"""SARIF 2.1.0 export: structure, level mapping, suppressions."""

from __future__ import annotations

from argus.sarif import report_to_sarif
from argus.schemas.common import Category, FindingSource, Severity
from argus.schemas.findings import Finding, compute_fingerprint
from argus.schemas.review import ReviewReport


def finding(severity: Severity, *, rule_id: str | None = None, suppressed: bool = False) -> Finding:
    snippet = f"code-{severity.value}"
    return Finding(
        fingerprint=compute_fingerprint(FindingSource.AST, Category.SECURITY, rule_id, "a.py", None, snippet),
        source=FindingSource.AST if rule_id else FindingSource.LLM,
        agent_role="security",
        rule_id=rule_id,
        category=Category.SECURITY,
        severity=severity,
        title=f"issue {severity.value}",
        message="msg",
        file="a.py",
        start_line=3,
        end_line=4,
        suppressed=suppressed,
        suppress_reason="verification: already guarded" if suppressed else None,
    )


def test_sarif_structure_and_level_mapping():
    report = ReviewReport(
        run_id="r1", repo_id="repo",
        findings=[finding(Severity.CRITICAL, rule_id="ARG-SEC-001"), finding(Severity.MEDIUM), finding(Severity.INFO)],
    )
    sarif = report_to_sarif(report)
    assert sarif["version"] == "2.1.0"
    run = sarif["runs"][0]
    assert run["tool"]["driver"]["name"] == "Argus"
    levels = [r["level"] for r in run["results"]]
    assert levels == ["error", "warning", "note"]
    region = run["results"][0]["locations"][0]["physicalLocation"]["region"]
    assert (region["startLine"], region["endLine"]) == (3, 4)
    assert run["results"][0]["ruleId"] == "ARG-SEC-001"
    assert run["results"][1]["ruleId"] == "argus.security.security"  # LLM finding, synthesised rule


def test_suppressed_findings_carry_suppressions_with_reason():
    report = ReviewReport(
        run_id="r2", repo_id="repo",
        findings=[finding(Severity.HIGH, rule_id="ARG-SEC-002")],
        suppressed=[finding(Severity.LOW, suppressed=True)],
    )
    results = report_to_sarif(report)["runs"][0]["results"]
    assert len(results) == 2  # suppressed findings are exported, not dropped
    suppressed = [r for r in results if "suppressions" in r]
    assert len(suppressed) == 1
    assert suppressed[0]["suppressions"][0]["justification"] == "verification: already guarded"


def test_rules_are_deduplicated():
    report = ReviewReport(
        run_id="r3", repo_id="repo",
        findings=[finding(Severity.HIGH, rule_id="ARG-SEC-002"), finding(Severity.HIGH, rule_id="ARG-SEC-002")],
    )
    rules = report_to_sarif(report)["runs"][0]["tool"]["driver"]["rules"]
    assert [r["id"] for r in rules] == ["ARG-SEC-002"]
