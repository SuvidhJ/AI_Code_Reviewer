"""The language registry and the polyglot seam it feeds.

Argus was Python-only in every stage that touched the filesystem. These tests
pin the contract that replaced that: discovery, diff scoping, chunking and the
investigation toolbox all consult one registry, and a language without a
deterministic analyzer is still a fully reviewed language.
"""

from __future__ import annotations

import subprocess

import pytest

from argus.analysis import analyzed_languages, analyzer_for
from argus.config import Settings
from argus.diff import changed_source_lines
from argus.languages import (
    LANGUAGES,
    UnknownLanguageError,
    detect_language,
    extensions_for,
    matches,
    resolve_languages,
)
from argus.rag.chunker import chunk_source
from argus.rag.embeddings import HashingEmbedder
from argus.rag.indexer import iter_source_files
from argus.rag.store import InMemoryVectorStore
from argus.schemas.review import ReviewRequest
from argus.service import ArgusService

POLYGLOT_FILES = {
    "src/app.py": "import hashlib\nh = hashlib.md5(b'x')\n",
    "src/auth.ts": "export function login(u: string) {\n  return db.exec(u);\n}\n",
    "src/handler.go": "package main\n\nfunc Handle() {}\n",
    "web/index.jsx": "export const App = () => <div/>;\n",
    "infra/Dockerfile": "FROM ubuntu:latest\nUSER root\n",
    "infra/main.tf": 'resource "aws_s3_bucket" "d" {\n  acl = "public-read"\n}\n',
    "deploy/values.yaml": "replicas: 1\n",
}


@pytest.fixture
def polyrepo(tmp_path):
    for rel, content in POLYGLOT_FILES.items():
        path = tmp_path / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content)
    # Noise that discovery must never descend into.
    for junk in ("node_modules/pkg/index.js", "target/debug/build.rs", ".git/config"):
        p = tmp_path / junk
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("junk")
    return tmp_path


# -- registry -----------------------------------------------------------------
@pytest.mark.parametrize(
    ("path", "expected"),
    [
        ("a/b/mod.py", "python"),
        ("a/b/mod.PY", "python"),  # extensions match case-insensitively
        ("app.ts", "typescript"),
        ("app.tsx", "typescript"),
        ("app.mjs", "javascript"),
        ("main.go", "go"),
        ("Main.java", "java"),
        ("lib.rs", "rust"),
        ("infra/Dockerfile", "docker"),  # by filename, not extension
        ("infra/Containerfile", "docker"),
        ("main.tf", "terraform"),
        ("k8s/deploy.yml", "yaml"),
    ],
)
def test_detect_language(path: str, expected: str):
    lang = detect_language(path)
    assert lang is not None and lang.id == expected


@pytest.mark.parametrize("path", ["README.md", "logo.png", "notes.txt", "data.csv"])
def test_non_source_files_are_not_reviewable(path: str):
    assert detect_language(path) is None


def test_extensions_are_unique_across_languages():
    """A duplicated extension would make detection order-dependent."""
    seen: dict[str, str] = {}
    for lang in LANGUAGES:
        for ext in lang.extensions:
            assert ext not in seen, f"{ext} claimed by both {seen.get(ext)} and {lang.id}"
            seen[ext] = lang.id


def test_resolve_languages_defaults_to_everything():
    assert resolve_languages(None) == LANGUAGES
    assert resolve_languages([]) == LANGUAGES


def test_resolve_languages_rejects_typos():
    """Silently reviewing nothing because of a typo is the worst failure mode."""
    with pytest.raises(UnknownLanguageError, match="pyhton"):
        resolve_languages(["pyhton"])


def test_settings_expose_the_selection():
    assert {lang.id for lang in Settings(languages=["python", "go"]).review_languages()} == {
        "python",
        "go",
    }


# -- discovery ----------------------------------------------------------------
def test_discovery_finds_every_language(polyrepo):
    found = {str(p.relative_to(polyrepo)) for p in iter_source_files(polyrepo)}
    assert found == set(POLYGLOT_FILES)


def test_discovery_prunes_vendor_and_build_trees(polyrepo):
    found = {str(p.relative_to(polyrepo)) for p in iter_source_files(polyrepo)}
    assert not any(part in f for f in found for part in ("node_modules", "target", ".git"))


def test_discovery_honours_the_language_selection(polyrepo):
    only_python = resolve_languages(["python"])
    found = {str(p.relative_to(polyrepo)) for p in iter_source_files(polyrepo, languages=only_python)}
    assert found == {"src/app.py"}


def test_discovery_skips_oversized_files(polyrepo):
    (polyrepo / "src" / "huge.py").write_text("x = 1\n" * 200_000)
    found = {p.name for p in iter_source_files(polyrepo, max_file_kb=1)}
    assert "huge.py" not in found


def test_matches_respects_the_selection():
    go_only = resolve_languages(["go"])
    assert matches("main.go", go_only)
    assert not matches("main.py", go_only)


def test_extensions_for_is_sorted_and_deduplicated():
    exts = extensions_for(resolve_languages(["python", "go"]))
    assert exts == tuple(sorted(set(exts)))
    assert ".py" in exts and ".go" in exts


# -- analyzers ----------------------------------------------------------------
def test_python_has_a_deterministic_analyzer():
    analyzer = analyzer_for("src/app.py")
    assert analyzer is not None and analyzer.language == "python"


@pytest.mark.parametrize("path", ["app.ts", "main.go", "Dockerfile", "main.tf"])
def test_languages_without_an_analyzer_return_none(path: str):
    """Not an error — those files are reviewed by the LLM agents instead."""
    assert analyzer_for(path) is None


def test_analyzed_languages_is_the_registry_subset():
    assert set(analyzed_languages()) <= {lang.id for lang in LANGUAGES}
    assert "python" in analyzed_languages()


# -- chunking -----------------------------------------------------------------
def test_python_chunks_by_symbol():
    source = "def alpha():\n    return 1\n\n\ndef beta():\n    return 2\n"
    symbols = {c.symbol for c in chunk_source("m.py", source)}
    assert {"alpha", "beta"} <= symbols


def test_other_languages_chunk_into_windows_with_a_header():
    source = "func Handle() {\n\treturn\n}\n"
    chunks = chunk_source("h.go", source)
    assert chunks, "a non-Python file must still produce retrievable chunks"
    assert all("# file: h.go" in c.embed_text() for c in chunks)


def test_chunking_covers_every_language_in_the_registry():
    """A new registry entry must not silently become un-indexable."""
    for lang in LANGUAGES:
        name = lang.filenames[0] if lang.filenames else f"sample{lang.extensions[0]}"
        assert chunk_source(name, "alpha\nbeta\ngamma\n"), f"{lang.id} produced no chunks"


# -- end to end ---------------------------------------------------------------
def test_review_covers_every_language_not_just_python(service, polyrepo):
    """The regression: only .py files reached the reviewers, so a TypeScript or
    Terraform change was invisible no matter what the agents were capable of."""
    report = service.review(ReviewRequest(repo_path=str(polyrepo), repo_id="poly"))
    assert report.stats.files_reviewed == len(POLYGLOT_FILES)


def test_indexing_covers_every_language(service, polyrepo):
    result = service.index(str(polyrepo), "poly")
    assert result.files == len(POLYGLOT_FILES)
    assert result.chunks >= len(POLYGLOT_FILES)


def test_review_can_be_narrowed_to_one_language(offline_settings, polyrepo):
    narrowed = offline_settings.model_copy(update={"languages": ["typescript"]})
    svc = ArgusService(
        settings=narrowed, vector_store=InMemoryVectorStore(), embedder=HashingEmbedder()
    )
    report = svc.review(ReviewRequest(repo_path=str(polyrepo), repo_id="poly-ts"))
    assert report.stats.files_reviewed == 1


def test_diff_scoping_is_polyglot(tmp_path):
    """--diff-base used a hardcoded *.py pathspec, so a PR touching only Go or
    TypeScript reported 'no changes'."""
    repo = tmp_path / "repo"
    repo.mkdir()
    run = lambda *a: subprocess.run(["git", "-C", str(repo), *a], check=True, capture_output=True)  # noqa: E731
    run("init", "-q", "-b", "main")
    run("config", "user.email", "t@example.com")
    run("config", "user.name", "t")
    (repo / "a.py").write_text("x = 1\n")
    (repo / "b.ts").write_text("const x = 1;\n")
    (repo / "c.go").write_text("package main\n")
    (repo / "notes.md").write_text("hello\n")
    run("add", "-A")
    run("commit", "-qm", "base")

    (repo / "b.ts").write_text("const x = 1;\nconst y = 2;\n")
    (repo / "c.go").write_text("package main\n\nfunc F() {}\n")
    (repo / "notes.md").write_text("hello\nworld\n")

    changed = changed_source_lines(repo, "main")
    assert set(changed) == {"b.ts", "c.go"}  # markdown is not reviewable
    assert changed["b.ts"] == {2}

    only_go = changed_source_lines(repo, "main", resolve_languages(["go"]))
    assert set(only_go) == {"c.go"}
