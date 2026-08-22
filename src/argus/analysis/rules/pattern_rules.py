"""Pattern-based AST rules: dangerous calls, error-handling smells, secrets."""

from __future__ import annotations

import ast
import re
from collections.abc import Iterable

from ...schemas.common import Category, Severity
from . import Rule, RuleContext, RuleHit, enclosing_symbol, register


@register
class DangerousExecRule(Rule):
    id = "ARG-SEC-001"
    category = Category.SECURITY
    severity = Severity.CRITICAL
    title = "Use of eval/exec"

    def check(self, ctx: RuleContext) -> Iterable[RuleHit]:
        for node in ast.walk(ctx.tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in {"eval", "exec"}:
                yield RuleHit(
                    self.id, self.category, self.severity, self.title,
                    f"`{node.func.id}()` executes arbitrary code and is a code-injection risk.",
                    node.lineno, node.end_lineno or node.lineno,
                    enclosing_symbol(ctx, node.lineno),
                    "Avoid dynamic execution; parse or dispatch explicitly.",
                )


@register
class SubprocessShellRule(Rule):
    id = "ARG-SEC-002"
    category = Category.SECURITY
    severity = Severity.HIGH
    title = "subprocess call with shell=True"

    def check(self, ctx: RuleContext) -> Iterable[RuleHit]:
        for node in ast.walk(ctx.tree):
            if isinstance(node, ast.Call) and any(
                isinstance(kw.value, ast.Constant) and kw.arg == "shell" and kw.value.value is True
                for kw in node.keywords
            ):
                func = node.func
                is_subprocess = (isinstance(func, ast.Attribute) and getattr(func.value, "id", "") == "subprocess") or (
                    isinstance(func, ast.Name) and func.id in {"call", "run", "Popen", "check_output"}
                )
                if is_subprocess:
                    yield RuleHit(
                        self.id, self.category, self.severity, self.title,
                        "shell=True passes the command through a shell, enabling shell injection.",
                        node.lineno, node.end_lineno or node.lineno,
                        enclosing_symbol(ctx, node.lineno),
                        "Pass an argument list and shell=False (the default).",
                    )


@register
class WeakHashRule(Rule):
    id = "ARG-SEC-003"
    category = Category.SECURITY
    severity = Severity.MEDIUM
    title = "Weak hash algorithm"

    def check(self, ctx: RuleContext) -> Iterable[RuleHit]:
        for node in ast.walk(ctx.tree):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and getattr(node.func.value, "id", "") == "hashlib"
                and node.func.attr in {"md5", "sha1"}
            ):
                # `usedforsecurity=False` is the language's own way of saying
                # "this is a checksum, not a security control" (PEP 644 / FIPS
                # builds). Flagging it anyway is a false positive on code that
                # already did the right thing.
                if any(
                    kw.arg == "usedforsecurity"
                    and isinstance(kw.value, ast.Constant)
                    and kw.value.value is False
                    for kw in node.keywords
                ):
                    continue
                yield RuleHit(
                    self.id, self.category, self.severity, self.title,
                    f"hashlib.{node.func.attr} is cryptographically weak.",
                    node.lineno, node.end_lineno or node.lineno,
                    enclosing_symbol(ctx, node.lineno),
                    "Use SHA-256+ (or bcrypt/argon2 for passwords).",
                )


@register
class InsecureDeserializationRule(Rule):
    id = "ARG-SEC-004"
    category = Category.SECURITY
    severity = Severity.HIGH
    title = "Insecure deserialization"

    def check(self, ctx: RuleContext) -> Iterable[RuleHit]:
        for node in ast.walk(ctx.tree):
            if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Attribute):
                continue
            mod = getattr(node.func.value, "id", "")
            attr = node.func.attr
            if mod == "pickle" and attr in {"load", "loads"}:
                yield RuleHit(
                    self.id, self.category, self.severity, self.title,
                    "pickle.load on untrusted data executes arbitrary code.",
                    node.lineno, node.end_lineno or node.lineno,
                    enclosing_symbol(ctx, node.lineno),
                    "Use a safe format (JSON) or verify provenance.",
                )
            elif mod == "yaml" and attr == "load" and not any(kw.arg == "Loader" for kw in node.keywords):
                yield RuleHit(
                    self.id, self.category, self.severity, self.title,
                    "yaml.load without a safe Loader can construct arbitrary objects.",
                    node.lineno, node.end_lineno or node.lineno,
                    enclosing_symbol(ctx, node.lineno),
                    "Use yaml.safe_load().",
                )


@register
class TlsVerifyDisabledRule(Rule):
    id = "ARG-SEC-005"
    category = Category.SECURITY
    severity = Severity.HIGH
    title = "TLS verification disabled"

    def check(self, ctx: RuleContext) -> Iterable[RuleHit]:
        for node in ast.walk(ctx.tree):
            if isinstance(node, ast.Call):
                for kw in node.keywords:
                    if kw.arg == "verify" and isinstance(kw.value, ast.Constant) and kw.value.value is False:
                        yield RuleHit(
                            self.id, self.category, self.severity, self.title,
                            "verify=False disables TLS certificate validation (MITM risk).",
                            node.lineno, node.end_lineno or node.lineno,
                            enclosing_symbol(ctx, node.lineno),
                            "Remove verify=False; supply a CA bundle if needed.",
                        )


_SECRET_NAMES = re.compile(r"(password|passwd|secret|api[_-]?key|token|access[_-]?key)", re.IGNORECASE)
_PLACEHOLDER = re.compile(r"^(|x+|\.{3}|\*+|changeme|your[_-].*|<.*>|\$\{.*\})$", re.IGNORECASE)


@register
class HardcodedSecretRule(Rule):
    id = "ARG-SEC-006"
    category = Category.SECURITY
    severity = Severity.HIGH
    title = "Possible hardcoded secret"

    def check(self, ctx: RuleContext) -> Iterable[RuleHit]:
        for node in ast.walk(ctx.tree):
            if not isinstance(node, ast.Assign):
                continue
            target = node.targets[0]
            name = getattr(target, "id", None) or getattr(target, "attr", None)
            if (
                name
                and _SECRET_NAMES.search(name)
                and isinstance(node.value, ast.Constant)
                and isinstance(node.value.value, str)
                and len(node.value.value) >= 4
                and not _PLACEHOLDER.match(node.value.value)
            ):
                yield RuleHit(
                    self.id, self.category, self.severity, self.title,
                    f"`{name}` is assigned a literal string that looks like a secret.",
                    node.lineno, node.end_lineno or node.lineno,
                    enclosing_symbol(ctx, node.lineno),
                    "Read the value from the environment or a secrets manager.",
                )


@register
class BareExceptRule(Rule):
    id = "ARG-ERR-001"
    category = Category.CORRECTNESS
    severity = Severity.MEDIUM
    title = "Bare or overly broad except"

    def check(self, ctx: RuleContext) -> Iterable[RuleHit]:
        for node in ast.walk(ctx.tree):
            if isinstance(node, ast.ExceptHandler):
                if node.type is None:
                    yield RuleHit(
                        self.id, self.category, self.severity, "Bare except",
                        "A bare `except:` catches everything including KeyboardInterrupt/SystemExit.",
                        node.lineno, node.lineno, enclosing_symbol(ctx, node.lineno),
                        "Catch a specific exception type.",
                    )
                elif isinstance(node.type, ast.Name) and node.type.id in {"Exception", "BaseException"}:
                    yield RuleHit(
                        self.id, self.category, Severity.LOW, "Broad except",
                        f"Catching `{node.type.id}` is very broad and can hide bugs.",
                        node.lineno, node.lineno, enclosing_symbol(ctx, node.lineno),
                        "Catch the specific exceptions you expect.",
                    )


def _is_ellipsis(stmt: ast.stmt) -> bool:
    return (
        isinstance(stmt, ast.Expr)
        and isinstance(stmt.value, ast.Constant)
        and stmt.value.value is ...
    )


@register
class SwallowedExceptionRule(Rule):
    id = "ARG-ERR-002"
    category = Category.CORRECTNESS
    severity = Severity.MEDIUM
    title = "Swallowed exception"

    def check(self, ctx: RuleContext) -> Iterable[RuleHit]:
        for node in ast.walk(ctx.tree):
            if not isinstance(node, ast.ExceptHandler):
                continue
            # A handler whose entire body is `pass` / `...` discards the error.
            if all(isinstance(s, ast.Pass) or _is_ellipsis(s) for s in node.body):
                yield RuleHit(
                    self.id, self.category, self.severity, self.title,
                    "This except block silently swallows the exception.",
                    node.lineno, node.lineno, enclosing_symbol(ctx, node.lineno),
                    "Log it, handle it, or re-raise; don't pass silently.",
                )


@register
class MutableDefaultArgRule(Rule):
    id = "ARG-BUG-001"
    category = Category.CORRECTNESS
    severity = Severity.MEDIUM
    title = "Mutable default argument"

    def check(self, ctx: RuleContext) -> Iterable[RuleHit]:
        for node in ast.walk(ctx.tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                for default in node.args.defaults + node.args.kw_defaults:
                    if isinstance(default, (ast.List, ast.Dict, ast.Set)):
                        yield RuleHit(
                            self.id, self.category, self.severity, self.title,
                            "A mutable default is shared across calls and accumulates state.",
                            node.lineno, node.lineno, enclosing_symbol(ctx, node.lineno),
                            "Default to None and create the container inside the function.",
                        )
                        break


# Test code asserts by design — flagging it is pure noise, and it is the single
# largest false-positive source for ARG-BUG-002 on a real repository.
_TEST_FILE = re.compile(
    r"(^|/)(tests?|testing)/"          # anything under a tests/ directory
    r"|(^|/)conftest\.py$"
    r"|(^|/)(test_[^/]+|[^/]+_test)\.py$",
    re.IGNORECASE,
)


def _is_test_symbol(symbol: str | None) -> bool:
    """A test_* function or Test* class — catches tests colocated with the code."""
    parts = symbol.split(".") if symbol else []
    return any(p.startswith("test_") or p.startswith("Test") for p in parts)


@register
class AssertForValidationRule(Rule):
    id = "ARG-BUG-002"
    category = Category.CORRECTNESS
    severity = Severity.LOW
    title = "assert used for validation"

    def check(self, ctx: RuleContext) -> Iterable[RuleHit]:
        if _TEST_FILE.search(ctx.file.replace("\\", "/")):
            return  # whole file is test code; skip without walking it
        for node in ast.walk(ctx.tree):
            if isinstance(node, ast.Assert):
                symbol = enclosing_symbol(ctx, node.lineno)
                if _is_test_symbol(symbol):
                    continue
                yield RuleHit(
                    self.id, self.category, self.severity, self.title,
                    "assert statements are stripped under `python -O`; unsafe for runtime validation.",
                    node.lineno, node.lineno, symbol,
                    "Raise an explicit exception instead.",
                )
