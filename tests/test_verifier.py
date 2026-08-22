"""Verification pass (ADR-0007): confirm/reject/threshold/fail-open behaviour."""

from __future__ import annotations

import pytest

from argus.agents.verifier import FindingVerifier, render_verify_prompt
from argus.llm.base import BaseLLMClient, LLMError
from argus.llm.fake import FakeLLMClient
from argus.schemas.common import Category, FindingSource, Severity
from argus.schemas.findings import Finding, VerificationOutput, compute_fingerprint
from argus.schemas.llm import LLMRequest
from argus.schemas.review import LLMUsage, ReviewRequest
from tests.conftest import SAMPLE_PROJECT

VERIFIER_PROMPT = "verifier — you double-check findings."


def make_finding(file: str = "a.py", snippet: str = "x = 1", confidence: float = 0.8, line: int = 1) -> Finding:
    return Finding(
        fingerprint=compute_fingerprint(FindingSource.LLM, Category.CORRECTNESS, None, file, None, snippet),
        source=FindingSource.LLM,
        agent_role="correctness",
        category=Category.CORRECTNESS,
        severity=Severity.MEDIUM,
        confidence=confidence,
        title="Something looks off",
        message="Explanation.",
        file=file,
        start_line=line,
        end_line=line,
        snippet=snippet,
    )


class CannedClient(BaseLLMClient):
    """Returns a fixed VerificationOutput regardless of the prompt."""

    provider = "canned"

    def __init__(self, output: VerificationOutput) -> None:
        super().__init__(retries=0)
        self.output = output

    def _complete_text(self, request: LLMRequest, user_override: str | None = None):
        return self.output.model_dump_json(), LLMUsage(provider=self.provider, calls=1)


class ExplodingClient(BaseLLMClient):
    provider = "exploding"

    def _complete_text(self, request: LLMRequest, user_override: str | None = None):
        raise LLMError("boom")


def test_fake_verifier_confirms_and_preserves_confidence():
    verifier = FindingVerifier(FakeLLMClient(), VERIFIER_PROMPT)
    finding = make_finding(confidence=0.77)
    result = verifier.verify([finding], {"a.py": "x = 1\n"})
    assert result.rejected == []
    assert result.confirmed == [finding]
    assert finding.verified is True
    assert finding.confidence == pytest.approx(0.77)
    assert result.usage.calls == 1


def test_fake_verifier_rejects_marked_false_positives():
    verifier = FindingVerifier(FakeLLMClient(), VERIFIER_PROMPT)
    good = make_finding(snippet="y = 2", line=1)
    marked = make_finding(snippet="x == None  # argus: fp", line=2)
    result = verifier.verify([good, marked], {"a.py": "y = 2\nx == None  # argus: fp\n"})
    assert result.confirmed == [good]
    assert result.rejected == [marked]
    assert "argus: fp" in marked.suppress_reason


def test_low_confidence_confirm_is_suppressed_by_threshold():
    finding = make_finding()
    canned = CannedClient(
        VerificationOutput.model_validate(
            {"items": [{"finding_ref": "F1", "verdict": "confirm", "confidence": 0.2, "reason": "weak"}]}
        )
    )
    verifier = FindingVerifier(canned, VERIFIER_PROMPT, threshold=0.5)
    result = verifier.verify([finding], {"a.py": ""})
    assert result.confirmed == []
    assert result.rejected == [finding]
    assert "0.20" in finding.suppress_reason and "threshold" in finding.suppress_reason


def test_verifier_fails_open_on_llm_error():
    finding = make_finding()
    verifier = FindingVerifier(ExplodingClient(retries=0), VERIFIER_PROMPT)
    result = verifier.verify([finding], {"a.py": ""})
    assert result.confirmed == [finding]
    assert finding.verified is False  # passed through, not endorsed


def test_verifier_fails_open_when_model_skips_an_item():
    finding = make_finding()
    verifier = FindingVerifier(CannedClient(VerificationOutput(items=[])), VERIFIER_PROMPT)
    result = verifier.verify([finding], {"a.py": ""})
    assert result.confirmed == [finding]
    assert finding.verified is False


def test_prompt_contains_file_and_refs():
    prompt = render_verify_prompt("a.py", "line one\nline two", [make_finding()])
    assert '<file path="a.py">' in prompt
    assert "1| line one" in prompt
    assert '<candidate ref="F1"' in prompt


@pytest.mark.integration
def test_pipeline_suppresses_verify_rejected_findings(service, tmp_path):
    """End to end: a finding whose code is marked `argus: fp` lands in the appendix."""
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "flagged.py").write_text(
        "def check(x):\n"
        "    if x == None:  # argus: fp\n"
        "        return False\n"
        "    return True\n"
    )
    report = service.review(ReviewRequest(repo_path=str(repo), repo_id="verify-e2e"))
    visible = {f.title for f in report.findings}
    rejected = [f for f in report.suppressed if f.suppress_reason and "verification:" in f.suppress_reason]
    assert "Equality comparison with None" not in visible
    assert any(f.title == "Equality comparison with None" for f in rejected)
    assert report.stats.findings_verify_rejected == len(rejected) >= 1


@pytest.mark.integration
def test_pipeline_unchanged_when_verification_disabled(offline_settings, tmp_path):
    from argus.rag.embeddings import HashingEmbedder
    from argus.rag.store import InMemoryVectorStore
    from argus.service import ArgusService

    settings = offline_settings.model_copy(update={"verify_findings": False})
    svc = ArgusService(settings=settings, vector_store=InMemoryVectorStore(), embedder=HashingEmbedder())
    report = svc.review(ReviewRequest(repo_path=str(SAMPLE_PROJECT), repo_id="no-verify"))
    assert report.stats.findings_verify_rejected == 0
    assert all(not f.verified for f in report.findings)
