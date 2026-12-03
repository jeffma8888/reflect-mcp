"""Black-box behavioral tests for iter-138: pathological JSON (a >4300-digit int,
stack-deep nesting) is a parse failure everywhere, never a raw crash
(roadmap #134 model half, #146 CLI RecursionError half).

  EB1  parse_json_object: bigint / deep-array / deep-object -> ParseError only
  EB2  parse_json_object unchanged on ordinary input
  EB3  Generator: bad reply buys the normal retry; max_retries=0 -> GeneratorError
  EB4  Critic: same; max_retries=0 -> CriticError
  EB5  extract with a pathological Critic reply keeps the paid Generator data
  EB6  CLI ``validate --data -`` deep JSON -> exit 2, one ``Error:`` line
  EB7  CLI ``validate --batch`` deep line -> one ``invalid JSON`` row, exit 3
  EB8  AST guard: every json.loads in cli.py / parsing.py sits in a try that
       catches both ValueError and RecursionError (or a superclass)

Offline: ScriptedLLMClient and ``--heuristics-only`` only; no keys, no network,
no wall-clock bound, no commit sha, no line-number pins.

Isolation contract: written from the spec (pm.md), README, existing tests and
the product's own runtime behaviour only. No implementation source, engineer or
reviewer notes, or diff was read.
"""

from __future__ import annotations

import ast
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from reflect_mcp import ReflectivePipeline
from reflect_mcp.critic import Critic, CriticError
from reflect_mcp.generator import Generator, GeneratorError
from reflect_mcp.parsing import ParseError, parse_json_object
from reflect_mcp.pipeline import salvage
from reflect_mcp.schema import CritiqueResult, InvoiceData
from reflect_mcp.scripted import ScriptedLLMClient
from tests.conftest import CORRECT_EXTRACTION, SOURCE, critique_all

REPO = Path(__file__).resolve().parent.parent
SRC_PKG = REPO / "src" / "reflect_mcp"

DEPTH = 100000
BIGINT = '{"total": ' + "9" * 5000 + "}"
DEEP_ARRAY = "[" * DEPTH
DEEP_OBJECT = '{"a":' * DEPTH
DEEP_OBJECT_BALANCED = '{"a":' * DEPTH + "1" + "}" * DEPTH

HAS_INT_LIMIT = hasattr(sys, "get_int_max_str_digits")
needs_int_limit = pytest.mark.skipif(
    not HAS_INT_LIMIT, reason="interpreter has no int-to-str digit limit"
)

BAD_REPLIES = [
    pytest.param(BIGINT, id="bigint", marks=needs_int_limit),
    pytest.param(DEEP_ARRAY, id="deep-array"),
    pytest.param(DEEP_OBJECT, id="deep-object"),
    pytest.param(DEEP_OBJECT_BALANCED, id="deep-object-balanced"),
]

VALID_INV = json.dumps(CORRECT_EXTRACTION)
VALID_CRIT = critique_all(0.95, 0.9, summary="all good")
REJECTED = "Your previous reply was rejected:"


def _raises_only(exc_type, fn, *args):
    """Call ``fn`` and return the exception; fail readably on any other type."""
    try:
        fn(*args)
    except exc_type as exc:  # the contract
        return exc
    except BaseException as exc:  # noqa: BLE001 - name the wrong type
        pytest.fail(f"expected {exc_type.__name__}, got {type(exc).__name__}: {str(exc)[:200]}")
    pytest.fail(f"expected {exc_type.__name__}, nothing raised")


# --------------------------------------------------------------------- EB1


@pytest.mark.parametrize("reply", BAD_REPLIES)
def test_eb1_pathological_reply_is_parse_error(reply: str):
    exc = _raises_only(ParseError, parse_json_object, reply)
    assert isinstance(exc, ParseError)
    assert not isinstance(exc, RecursionError)


@needs_int_limit
def test_eb1_bigint_message_names_digit_limit():
    exc = _raises_only(ParseError, parse_json_object, BIGINT)
    assert "4300" in str(exc), str(exc)[:300]


def test_eb1_bigint_without_limit_still_parses_or_parse_error():
    """Control: on any interpreter the bigint reply never escapes as a non-ParseError."""
    try:
        out = parse_json_object(BIGINT)
    except ParseError:
        return
    except BaseException as exc:  # noqa: BLE001
        pytest.fail(type(exc).__name__)
    assert not HAS_INT_LIMIT, "parsed a >4300-digit int despite the interpreter limit"
    assert isinstance(out, dict)


# --------------------------------------------------------------------- EB2


def test_eb2_plain_object():
    assert parse_json_object('{"a": 1}') == {"a": 1}


def test_eb2_fenced_object():
    assert parse_json_object('```json\n{"a": 2}\n```') == {"a": 2}


def test_eb2_skips_bad_candidate():
    assert parse_json_object('x {bad} y {"a": 3}') == {"a": 3}


def test_eb2_not_json_message():
    exc = _raises_only(ParseError, parse_json_object, "not json")
    assert str(exc).startswith("No JSON object found in model output:"), str(exc)


def test_eb2_list_message():
    exc = _raises_only(ParseError, parse_json_object, "[1, 2]")
    assert "Expected a JSON object, got list" in str(exc), str(exc)


def test_eb2_moderate_nesting_still_parses():
    """Control: ordinary nesting depth is not treated as pathological."""
    doc = '{"a":' * 50 + "1" + "}" * 50
    out = parse_json_object(doc)
    for _ in range(50):
        assert isinstance(out, dict)
        out = out["a"]
    assert out == 1


# --------------------------------------------------------------------- EB3


@pytest.mark.parametrize("reply", BAD_REPLIES)
def test_eb3_generator_retries_pathological_reply(reply: str):
    client = ScriptedLLMClient([reply, VALID_INV])
    gen = Generator(client, max_retries=1)
    try:
        data = gen.generate(SOURCE)
    except BaseException as exc:  # noqa: BLE001
        pytest.fail(f"{type(exc).__name__}: {str(exc)[:200]}")
    assert isinstance(data, InvoiceData)
    assert data.model_dump() == InvoiceData.model_validate(CORRECT_EXTRACTION).model_dump()
    assert len(client.calls) == 2
    assert REJECTED not in client.calls[0]["user"]
    assert REJECTED in client.calls[1]["user"]


@pytest.mark.parametrize("reply", BAD_REPLIES)
def test_eb3_generator_no_retry_raises_generator_error(reply: str):
    client = ScriptedLLMClient([reply, VALID_INV])
    gen = Generator(client, max_retries=0)
    exc = _raises_only(GeneratorError, gen.generate, SOURCE)
    assert not isinstance(exc, RecursionError)
    assert len(client.calls) == 1


# --------------------------------------------------------------------- EB4


@pytest.mark.parametrize("reply", BAD_REPLIES)
def test_eb4_critic_retries_pathological_reply(reply: str):
    client = ScriptedLLMClient([reply, VALID_CRIT])
    crit = Critic(client, max_retries=1)
    data = InvoiceData.model_validate(CORRECT_EXTRACTION)
    try:
        result = crit.critique(SOURCE, data)
    except BaseException as exc:  # noqa: BLE001
        pytest.fail(f"{type(exc).__name__}: {str(exc)[:200]}")
    assert isinstance(result, CritiqueResult)
    assert result.summary == "all good"
    assert len(client.calls) == 2
    assert REJECTED in client.calls[1]["user"]


@pytest.mark.parametrize("reply", BAD_REPLIES)
def test_eb4_critic_no_retry_raises_critic_error(reply: str):
    client = ScriptedLLMClient([reply, VALID_CRIT])
    crit = Critic(client, max_retries=0)
    data = InvoiceData.model_validate(CORRECT_EXTRACTION)
    _raises_only(CriticError, crit.critique, SOURCE, data)
    assert len(client.calls) == 1


# --------------------------------------------------------------------- EB5


@pytest.mark.parametrize("reply", BAD_REPLIES)
def test_eb5_extract_keeps_paid_generator_data(reply: str):
    gclient = ScriptedLLMClient([VALID_INV])
    cclient = ScriptedLLMClient([reply])
    pipe = ReflectivePipeline(Generator(gclient), Critic(cclient, max_retries=0))
    exc = _raises_only(CriticError, pipe.extract, SOURCE)
    env = salvage(exc)
    assert isinstance(env, dict)
    expected = InvoiceData.model_validate(CORRECT_EXTRACTION).model_dump()
    assert env.get("data") == expected, env
    assert isinstance(env.get("trace_id"), str) and env["trace_id"]
    assert len(gclient.calls) == 1
    assert len(cclient.calls) == 1


def test_eb5_control_ordinary_critic_failure_also_keeps_data():
    """Control: the salvage path the pathological replies must join (iter 111)."""
    gclient = ScriptedLLMClient([VALID_INV])
    pipe = ReflectivePipeline(Generator(gclient), Critic(ScriptedLLMClient(["not json"]), max_retries=0))
    exc = _raises_only(CriticError, pipe.extract, SOURCE)
    assert salvage(exc).get("data") == InvoiceData.model_validate(CORRECT_EXTRACTION).model_dump()


# --------------------------------------------------------------------- EB6 / EB7 (CLI)


def _env() -> dict[str, str]:
    env = {
        k: v
        for k, v in os.environ.items()
        if not (
            k.startswith("REFLECT_")
            or k.endswith("_API_KEY")
            or k.startswith("AWS_")
            or k.endswith("_BASE_URL")
            or k in ("LC_ALL", "LC_CTYPE", "PYTHONIOENCODING", "PYTHONUTF8")
        )
    }
    env["PYTHONIOENCODING"] = "utf-8"
    return env


def _run(args: list[str], stdin: bytes = b""):
    proc = subprocess.run(
        [sys.executable, "-m", "reflect_mcp", *args],
        input=stdin,
        capture_output=True,
        env=_env(),
        timeout=180,
        cwd=str(REPO),
    )
    return (
        proc.returncode,
        proc.stdout.decode("utf-8", "replace"),
        proc.stderr.decode("utf-8", "replace"),
    )


@pytest.fixture()
def invoice_file(tmp_path: Path) -> Path:
    p = tmp_path / "invoice.txt"
    p.write_text(SOURCE, encoding="utf-8")
    return p


def _assert_data_error(rc: int, out: str, err: str):
    assert "Traceback" not in err, err[-2000:]
    assert rc == 2, (rc, out[:300], err[-2000:])
    lines = [ln for ln in err.splitlines() if ln.startswith("Error: ")]
    assert len(lines) == 1, err[-2000:]
    assert lines[0].startswith("Error: --data is not valid JSON:"), lines


@pytest.mark.parametrize(
    "payload", [DEEP_ARRAY, DEEP_OBJECT, DEEP_OBJECT_BALANCED], ids=["array", "object", "balanced"]
)
def test_eb6_deep_data_stdin_exits_2(invoice_file: Path, payload: str):
    rc, out, err = _run(
        ["validate", "--file", str(invoice_file), "--data", "-", "--heuristics-only"],
        stdin=payload.encode(),
    )
    _assert_data_error(rc, out, err)


@needs_int_limit
def test_eb6_bigint_data_still_exits_2(invoice_file: Path):
    payload = '{"total": ' + "9" * 5000 + "}"
    rc, out, err = _run(
        ["validate", "--file", str(invoice_file), "--data", "-", "--heuristics-only"],
        stdin=payload.encode(),
    )
    _assert_data_error(rc, out, err)


def test_eb6_control_valid_data_stdin_not_error(invoice_file: Path):
    rc, out, err = _run(
        ["validate", "--file", str(invoice_file), "--data", "-", "--heuristics-only"],
        stdin=VALID_INV.encode(),
    )
    assert "Traceback" not in err, err[-2000:]
    assert rc in (0, 1), (rc, err[-2000:])
    doc = json.loads(out)
    assert doc["status"] in ("ok", "needs_review"), doc


def _rows(out: str) -> list[dict]:
    return [json.loads(ln) for ln in out.splitlines() if ln.strip()]


def _record(i: int) -> str:
    return json.dumps({"id": i, "text": SOURCE, "data": CORRECT_EXTRACTION})


@pytest.mark.parametrize("source", ["file", "stdin"])
@pytest.mark.parametrize("bad", [DEEP_ARRAY, DEEP_OBJECT_BALANCED], ids=["array", "balanced"])
def test_eb7_deep_batch_line_is_one_error_row(tmp_path: Path, source: str, bad: str):
    payload = (_record(1) + "\n" + bad + "\n" + _record(3) + "\n").encode()
    args = ["validate", "--heuristics-only", "--batch"]
    stdin = b""
    if source == "file":
        p = tmp_path / "batch.jsonl"
        p.write_bytes(payload)
        args += ["--file", str(p)]
    else:
        stdin = payload
    rc, out, err = _run(args, stdin=stdin)
    assert "Traceback" not in err, err[-2000:]
    rows = _rows(out)
    assert len(rows) == 3, out[:1000]
    assert rows[0].get("id") == 1 and rows[0]["status"] in ("ok", "needs_review"), rows[0]
    assert rows[0]["data"]["total"] == 108.5
    assert rows[1]["status"] == "error", rows[1]
    assert "invalid JSON" in rows[1].get("error_message", ""), rows[1]
    assert rows[2].get("id") == 3 and rows[2]["status"] in ("ok", "needs_review"), rows[2]
    assert rows[2]["data"]["total"] == 108.5
    assert rc == 3, (rc, err[-2000:])


def test_eb7_control_all_valid_batch_not_exit_3(tmp_path: Path):
    p = tmp_path / "batch.jsonl"
    p.write_text(_record(1) + "\n" + _record(2) + "\n", encoding="utf-8")
    rc, out, err = _run(["validate", "--heuristics-only", "--batch", "--file", str(p)])
    assert "Traceback" not in err, err[-2000:]
    rows = _rows(out)
    assert [r.get("id") for r in rows] == [1, 2]
    assert rc in (0, 1), (rc, err[-2000:])


# --------------------------------------------------------------------- EB8 (AST guard)

GUARDED_MODULES = ("cli.py", "parsing.py")
_SUPER = {"Exception", "BaseException"}


def _names(node: ast.expr | None) -> set[str]:
    if node is None:  # bare ``except:``
        return {"BaseException"}
    elts = node.elts if isinstance(node, ast.Tuple) else [node]
    out: set[str] = set()
    for e in elts:
        if isinstance(e, ast.Name):
            out.add(e.id)
        elif isinstance(e, ast.Attribute):
            out.add(e.attr)
    return out


def _try_covers(t: ast.Try) -> bool:
    caught: set[str] = set()
    for h in t.handlers:
        caught |= _names(h.type)
    if caught & _SUPER:
        return True
    return "ValueError" in caught and "RecursionError" in caught


def _is_json_loads(node: ast.AST) -> bool:
    return (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "loads"
        and isinstance(node.func.value, ast.Name)
        and node.func.value.id == "json"
    )


def _sites(tree: ast.AST) -> list[tuple[int, bool]]:
    """(lineno, guarded) for every json.loads call; guarded = inside a covering try body."""
    found: list[tuple[int, bool]] = []

    def walk(node: ast.AST, guarded: bool) -> None:
        if isinstance(node, ast.Try):
            inner = guarded or _try_covers(node)
            for child in node.body:
                walk(child, inner)
            for child in [*node.handlers, *node.orelse, *node.finalbody]:
                walk(child, guarded)
            return
        if _is_json_loads(node):
            found.append((node.lineno, guarded))
        for child in ast.iter_child_nodes(node):
            walk(child, guarded)

    walk(tree, False)
    return found


def _module_sites(name: str) -> list[tuple[int, bool]]:
    path = SRC_PKG / name
    return _sites(ast.parse(path.read_text(encoding="utf-8"), filename=str(path)))


def test_eb8_helper_rejects_json_decode_error_only():
    """Control: a JSONDecodeError-only or ValueError-only handler does not count."""
    for handler in ("json.JSONDecodeError", "ValueError", "RecursionError"):
        tree = ast.parse(f"import json\ntry:\n    json.loads(s)\nexcept {handler}:\n    pass\n")
        assert _sites(tree) == [(3, False)], handler
    tree = ast.parse("import json\njson.loads(s)\n")
    assert _sites(tree) == [(2, False)]


def test_eb8_helper_accepts_covering_handlers():
    for handler in ("(ValueError, RecursionError)", "Exception", "BaseException"):
        tree = ast.parse(f"import json\ntry:\n    json.loads(s)\nexcept {handler}:\n    pass\n")
        assert _sites(tree) == [(3, True)], handler
    split = "import json\ntry:\n    json.loads(s)\nexcept ValueError:\n    pass\nexcept RecursionError:\n    pass\n"
    assert _sites(ast.parse(split)) == [(3, True)]
    # a loads inside the handler is NOT protected by its own try
    nested = "import json\ntry:\n    pass\nexcept Exception:\n    json.loads(s)\n"
    assert _sites(ast.parse(nested)) == [(5, False)]


def test_eb8_every_json_loads_site_is_guarded():
    total = 0
    unguarded: list[str] = []
    for name in GUARDED_MODULES:
        sites = _module_sites(name)
        assert sites, f"no json.loads found in {name}"
        total += len(sites)
        unguarded += [f"{name}:{ln}" for ln, ok in sites if not ok]
    assert total >= 4, total
    assert not unguarded, unguarded
