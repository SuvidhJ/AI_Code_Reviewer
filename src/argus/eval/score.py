"""Scoring a review against a case's claims.

Recall and false positives are kept separate on purpose. They fail differently:
a miss means the reviewer is not worth trusting as a safety net, a false
positive means nobody will read it at all. A single blended number would let
one hide behind the other.
"""

from __future__ import annotations

from pydantic import BaseModel, Field

from ..schemas.common import SEVERITY_WEIGHTS
from ..schemas.findings import Finding
from .corpus import EvalCase, ExpectedFinding, ForbiddenFinding


class MatchedExpectation(BaseModel):
    note: str
    file: str
    found: bool
    matched_by: str = ""  # title of the finding that satisfied it


class Violation(BaseModel):
    note: str
    file: str
    line: int
    title: str


class ExtraFinding(BaseModel):
    file: str
    line: int
    category: str
    severity: str
    title: str


class CaseResult(BaseModel):
    case_id: str
    expectations: list[MatchedExpectation] = Field(default_factory=list)
    violations: list[Violation] = Field(default_factory=list)
    extras: list[ExtraFinding] = Field(default_factory=list)
    error: str | None = None

    @property
    def expected_total(self) -> int:
        return len(self.expectations)

    @property
    def hits(self) -> int:
        return sum(1 for e in self.expectations if e.found)

    @property
    def passed(self) -> bool:
        return self.error is None and self.hits == self.expected_total and not self.violations


class EvalSummary(BaseModel):
    results: list[CaseResult] = Field(default_factory=list)
    provider: str = ""
    model: str = ""

    @property
    def expected_total(self) -> int:
        return sum(r.expected_total for r in self.results)

    @property
    def hits(self) -> int:
        return sum(r.hits for r in self.results)

    @property
    def false_positives(self) -> int:
        return sum(len(r.violations) for r in self.results)

    @property
    def extras(self) -> int:
        return sum(len(r.extras) for r in self.results)

    @property
    def errors(self) -> int:
        return sum(1 for r in self.results if r.error)

    @property
    def recall(self) -> float:
        return self.hits / self.expected_total if self.expected_total else 1.0

    @property
    def precision(self) -> float:
        """Against *scored* findings only — hits plus planted traps tripped.

        Extras are excluded: the corpus cannot know whether an unlisted finding
        is a real issue or noise, and guessing would make the number a lie.
        """
        scored = self.hits + self.false_positives
        return self.hits / scored if scored else 1.0

    @property
    def f1(self) -> float:
        p, r = self.precision, self.recall
        return 2 * p * r / (p + r) if (p + r) else 0.0

    @property
    def cases_passed(self) -> int:
        return sum(1 for r in self.results if r.passed)


def _matches(expected: ExpectedFinding, finding: Finding) -> bool:
    if finding.file != expected.file:
        return False
    if not expected.lines.overlaps(finding.start_line, finding.end_line):
        return False
    if expected.category is not None and finding.category is not expected.category:
        return False
    return not (
        expected.min_severity is not None
        and SEVERITY_WEIGHTS[finding.severity] < SEVERITY_WEIGHTS[expected.min_severity]
    )


def _trips(forbidden: ForbiddenFinding, finding: Finding) -> bool:
    return finding.file == forbidden.file and forbidden.lines.overlaps(
        finding.start_line, finding.end_line
    )


def score_case(case: EvalCase, findings: list[Finding], error: str | None = None) -> CaseResult:
    """Classify every reported finding against the case's claims.

    Only *visible* findings are scored. Something Argus suppressed was, from the
    user's point of view, not reported — that is the whole point of suppression,
    and it must count as a miss rather than a quiet pass.
    """
    result = CaseResult(case_id=case.id, error=error)
    consumed: set[int] = set()

    for expected in case.expect:
        hit = next(
            (f for f in findings if id(f) not in consumed and _matches(expected, f)), None
        )
        if hit is not None:
            consumed.add(id(hit))
        result.expectations.append(
            MatchedExpectation(
                note=expected.note or f"{expected.file}:{expected.lines.start}",
                file=expected.file,
                found=hit is not None,
                matched_by=hit.title if hit else "",
            )
        )

    for forbidden in case.must_not_flag:
        for finding in findings:
            if id(finding) in consumed or not _trips(forbidden, finding):
                continue
            consumed.add(id(finding))
            result.violations.append(
                Violation(
                    note=forbidden.note or f"{forbidden.file}:{forbidden.lines.start}",
                    file=finding.file,
                    line=finding.start_line,
                    title=finding.title,
                )
            )

    for finding in findings:
        if id(finding) in consumed:
            continue
        result.extras.append(
            ExtraFinding(
                file=finding.file,
                line=finding.start_line,
                category=finding.category.value,
                severity=finding.severity.value,
                title=finding.title,
            )
        )
    return result
