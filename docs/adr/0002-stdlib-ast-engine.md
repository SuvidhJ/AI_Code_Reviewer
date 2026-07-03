# ADR-0002: stdlib `ast` engine with in-house metrics

**Status:** Accepted · 2026-07-03

## Context
The static analysis layer needs deterministic facts and findings for Python code.
Candidates: stdlib `ast`, libcst, tree-sitter, or wrapping existing linters.

## Decision
Use stdlib `ast` (+ `tokenize` where comments matter) with an in-house visitor/rule
registry and our own cyclomatic-complexity visitor. Ship ~15 v1 rules (dangerous
patterns, error-handling smells, complexity/size metrics, hardcoded-secret heuristics).
Facts and findings are language-neutral schemas behind a `LanguageAnalyzer` protocol.

## Consequences
- Zero native dependencies, fast, fully deterministic, auditable numbers.
- Python-only in v1; adding a language later means a tree-sitter-backed implementation
  of the same protocol, without touching agents or schemas.
- Own rules demonstrate AST competence rather than delegating to flake8 plugins;
  existing linters can still be integrated later as additional fact sources.
