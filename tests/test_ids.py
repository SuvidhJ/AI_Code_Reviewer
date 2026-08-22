"""repo_id normalization: safe for DB keys and vector-store collection names."""

from __future__ import annotations

import re

from argus.ids import normalize_repo_id


def test_spaces_and_case_become_hyphenated_slug():
    assert normalize_repo_id("AI CODE REVIEWER") == "ai-code-reviewer"


def test_already_clean_ids_pass_through():
    assert normalize_repo_id("my-repo_1.2") == "my-repo_1.2"


def test_normalization_is_idempotent():
    once = normalize_repo_id("My Répo!!")
    assert normalize_repo_id(once) == once


def test_edge_punctuation_is_stripped():
    assert normalize_repo_id("...weird--name___") == "weird-name"


def test_all_symbol_names_get_stable_hash_slug():
    a, b = normalize_repo_id("!!!"), normalize_repo_id("!!!")
    assert a == b
    assert re.fullmatch(r"repo-[0-9a-f]{8}", a)
    assert normalize_repo_id("???") != a  # different input, different slug


def test_long_names_are_truncated_to_valid_length():
    slug = normalize_repo_id("x" * 200)
    assert len(slug) <= 64
    assert slug == "x" * 64


def test_chroma_collection_charset():
    for raw in ("AI CODE REVIEWER", "über/project", "a b c", "x" * 200, "..."):
        slug = normalize_repo_id(raw)
        assert re.fullmatch(r"[a-z0-9][a-z0-9._-]*[a-z0-9]", slug), slug
