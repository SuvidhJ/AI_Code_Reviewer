"""Positive/negative fixtures for every AST rule."""

import pytest

from argus.analysis import ASTAnalyzer


def _rule_ids(source: str, file: str = "t.py") -> set[str]:
    return {f.rule_id for f in ASTAnalyzer().analyze(file, source).findings}


POSITIVE_CASES = [
    ("ARG-SEC-001", "def f(x):\n    return eval(x)\n"),
    ("ARG-SEC-001", "def f(x):\n    exec(x)\n"),
    ("ARG-SEC-002", "import subprocess\nsubprocess.run('ls', shell=True)\n"),
    ("ARG-SEC-003", "import hashlib\nh = hashlib.md5(b'x')\n"),
    ("ARG-SEC-003", "import hashlib\nh = hashlib.sha1(b'x')\n"),
    ("ARG-SEC-004", "import pickle\nd = pickle.loads(blob)\n"),
    ("ARG-SEC-004", "import yaml\nd = yaml.load(s)\n"),
    ("ARG-SEC-005", "import requests\nrequests.get(url, verify=False)\n"),
    ("ARG-SEC-006", "password = 'hunter2-real'\n"),
    ("ARG-SEC-006", "API_KEY = 'sk-live-abcdef123456'\n"),
    ("ARG-ERR-001", "try:\n    x()\nexcept:\n    raise ValueError\n"),
    ("ARG-ERR-001", "try:\n    x()\nexcept Exception:\n    raise ValueError\n"),
    ("ARG-ERR-002", "try:\n    x()\nexcept ValueError:\n    pass\n"),
    ("ARG-BUG-001", "def f(items=[]):\n    return items\n"),
    ("ARG-BUG-001", "def f(cfg={}):\n    return cfg\n"),
    ("ARG-BUG-002", "def f(x):\n    assert x > 0\n    return x\n"),
]

NEGATIVE_CASES = [
    ("ARG-SEC-001", "def f(x):\n    return evaluate(x)\n"),  # not builtin eval
    ("ARG-SEC-002", "import subprocess\nsubprocess.run(['ls'])\n"),
    ("ARG-SEC-003", "import hashlib\nh = hashlib.sha256(b'x')\n"),
    ("ARG-SEC-004", "import yaml\nd = yaml.load(s, Loader=yaml.SafeLoader)\n"),
    ("ARG-SEC-005", "import requests\nrequests.get(url, verify=True)\n"),
    ("ARG-SEC-006", "password = ''\n"),  # placeholder-ish, too short
    ("ARG-SEC-006", "password = load_password()\n"),  # not a literal
    ("ARG-ERR-002", "try:\n    x()\nexcept ValueError:\n    log.warning('failed')\n"),
    ("ARG-BUG-001", "def f(items=None):\n    return items or []\n"),
]


@pytest.mark.parametrize(("rule_id", "source"), POSITIVE_CASES)
def test_rule_fires(rule_id: str, source: str):
    assert rule_id in _rule_ids(source)


@pytest.mark.parametrize(("rule_id", "source"), NEGATIVE_CASES)
def test_rule_stays_quiet(rule_id: str, source: str):
    assert rule_id not in _rule_ids(source)


def test_high_complexity_rule():
    branches = "\n".join(f"    if x == {i}:\n        y += {i}" for i in range(12))
    source = f"def f(x):\n    y = 0\n{branches}\n    return y\n"
    assert "ARG-CX-001" in _rule_ids(source)
    assert "ARG-CX-001" not in _rule_ids("def f(x):\n    return x\n")


def test_long_function_rule():
    body = "\n".join(f"    x{i} = {i}" for i in range(65))
    assert "ARG-CX-002" in _rule_ids(f"def f():\n{body}\n")


def test_too_many_arguments_rule():
    assert "ARG-CX-003" in _rule_ids("def f(a, b, c, d, e, g, h):\n    return a\n")
    assert "ARG-CX-003" not in _rule_ids("def f(a, b):\n    return a\n")


def test_deep_nesting_rule():
    source = (
        "def f(x):\n"
        "    if a:\n"
        "        if b:\n"
        "            if c:\n"
        "                if d:\n"
        "                    if e:\n"
        "                        return 1\n"
    )
    assert "ARG-CX-004" in _rule_ids(source)


def test_god_class_rule():
    methods = "\n".join(f"    def m{i}(self):\n        return {i}" for i in range(16))
    assert "ARG-CX-005" in _rule_ids(f"class Big:\n{methods}\n")


ASSERT_SOURCE = "def f(x):\n    assert x > 0\n    return x\n"

TEST_FILE_PATHS = [
    "tests/test_orders.py",
    "test_orders.py",
    "orders_test.py",
    "conftest.py",
    "src/pkg/tests/helpers.py",
    "Tests/Test_Orders.py",  # case-insensitive
]


@pytest.mark.parametrize("path", TEST_FILE_PATHS)
def test_assert_rule_ignores_test_files(path: str):
    """Test code asserts by design — ARG-BUG-002 there is pure noise."""
    assert "ARG-BUG-002" not in _rule_ids(ASSERT_SOURCE, file=path)


@pytest.mark.parametrize(
    "source",
    [
        "def test_orders_are_valid():\n    assert total() > 0\n",
        "class TestOrders:\n    def check(self):\n        assert total() > 0\n",
    ],
)
def test_assert_rule_ignores_test_symbols_in_ordinary_files(source: str):
    """Tests colocated with production code are still tests."""
    assert "ARG-BUG-002" not in _rule_ids(source, file="src/pkg/orders.py")


def test_assert_rule_still_fires_in_production_code():
    assert "ARG-BUG-002" in _rule_ids(ASSERT_SOURCE, file="src/pkg/orders.py")
    # A path that merely contains the substring "test" is not a test file.
    assert "ARG-BUG-002" in _rule_ids(ASSERT_SOURCE, file="src/latest/orders.py")


@pytest.mark.parametrize(
    "handler_body",
    ["    pass\n", "    ...\n", "    pass\n    pass\n"],
)
def test_swallowed_exception_fires_for_wholly_discarding_handlers(handler_body: str):
    assert "ARG-ERR-002" in _rule_ids(f"try:\n    x()\nexcept ValueError:\n{handler_body}")


def test_swallowed_exception_quiet_when_handler_does_something():
    source = "try:\n    x()\nexcept ValueError:\n    pass\n    log.warning('x')\n"
    assert "ARG-ERR-002" not in _rule_ids(source)


def test_syntax_error_produces_finding():
    findings = ASTAnalyzer().analyze("bad.py", "def broken(:\n").findings
    assert any(f.rule_id == "ARG-SYN-001" for f in findings)


def test_clean_code_has_no_findings():
    clean = (
        '"""A clean module."""\n'
        "import logging\n\n"
        "log = logging.getLogger(__name__)\n\n\n"
        "def add(a: int, b: int) -> int:\n"
        '    """Add two integers."""\n'
        "    return a + b\n"
    )
    assert _rule_ids(clean) == set()
