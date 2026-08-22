"""CLI contract tests: review output modes, CI gating, reset, feedback warnings."""

from __future__ import annotations

import json

import pytest
from typer.testing import CliRunner

import argus.service as service_module
from argus.cli import app
from argus.config import reset_settings_cache
from argus.rag.store import InMemoryVectorStore
from tests.conftest import SAMPLE_PROJECT

pytestmark = pytest.mark.integration

runner = CliRunner()


@pytest.fixture(autouse=True)
def cli_env(tmp_path, monkeypatch):
    monkeypatch.setenv("ARGUS_LLM_PROVIDER", "fake")
    monkeypatch.setenv("ARGUS_EMBEDDER", "hash")
    monkeypatch.setenv("ARGUS_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("ARGUS_DB_URL", f"sqlite:///{tmp_path / 'cli.db'}")
    monkeypatch.setattr(service_module, "build_vector_store", lambda **_: InMemoryVectorStore())
    reset_settings_cache()
    yield
    reset_settings_cache()


def test_review_renders_table_and_exits_zero():
    result = runner.invoke(app, ["review", str(SAMPLE_PROJECT)])
    assert result.exit_code == 0, result.output
    assert "Argus review" in result.output
    assert "Files: 2" in result.output  # long titles wrap in the table; assert on stats


def test_review_markdown_to_stdout():
    result = runner.invoke(app, ["review", str(SAMPLE_PROJECT), "--markdown", "-"])
    assert result.exit_code == 0, result.output
    assert "## Argus review" in result.output
    assert "| Rank | Severity |" in result.output


def test_review_sarif_file_is_valid_json(tmp_path):
    out = tmp_path / "report.sarif"
    result = runner.invoke(app, ["review", str(SAMPLE_PROJECT), "--sarif", str(out)])
    assert result.exit_code == 0, result.output
    sarif = json.loads(out.read_text())
    assert sarif["version"] == "2.1.0"
    assert sarif["runs"][0]["results"]


def test_fail_on_gates_the_exit_code():
    # The sample project seeds HIGH findings but no CRITICAL ones.
    failing = runner.invoke(app, ["review", str(SAMPLE_PROJECT), "--fail-on", "high"])
    assert failing.exit_code == 1
    assert "failing the build" in failing.output
    passing = runner.invoke(app, ["review", str(SAMPLE_PROJECT), "--fail-on", "critical"])
    assert passing.exit_code == 0, passing.output


def test_no_verify_flag_skips_verification():
    result = runner.invoke(app, ["review", str(SAMPLE_PROJECT), "--no-verify", "--json"])
    assert result.exit_code == 0, result.output


def test_reset_requires_confirmation_and_yes_bypasses_it():
    aborted = runner.invoke(app, ["reset", "some-repo"], input="n\n")
    assert aborted.exit_code != 0
    result = runner.invoke(app, ["reset", "some-repo", "--yes"])
    assert result.exit_code == 0, result.output
    assert "Reset" in result.output


def test_feedback_on_unknown_fingerprint_warns():
    result = runner.invoke(
        app, ["feedback", "some-repo", "deadbeefdeadbeef", "--verdict", "reject"]
    )
    assert result.exit_code == 0, result.output
    assert "Warning" in result.output


def test_diff_base_on_non_git_dir_fails_cleanly(tmp_path):
    plain = tmp_path / "plain"
    plain.mkdir()
    (plain / "a.py").write_text("x = 1\n")
    result = runner.invoke(app, ["review", str(plain), "--diff-base", "main"])
    assert result.exit_code == 2
    assert "Review failed" in result.output
