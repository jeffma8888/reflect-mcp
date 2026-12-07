"""Black-box behavioral tests for iter-145: a ``--batch`` line whose ``"text"`` is
empty, whitespace-only or not a string gets an error row (exit 3) with 0 model
calls (roadmap #223, the empty-text half of #25).

  EB1  extract --batch {"text": ""} -> exactly {status, error_message: input is empty}, 0 calls, exit 3
  EB2  any str.strip()-empty text -> same row, 0 calls
  EB3  id echoed first, verbatim, for any JSON id value
  EB4  non-string text -> '"text" must be a string', 0 calls, never a len() leak
  EB5  validate --batch (Critic and --heuristics-only subprocess) -> same rows, 0 Critic calls
  EB6  structural-error order unchanged; text check runs before data schema check
  EB7  mixed batch: other rows equal the rows without the blank line, order, exit 3, c=2
  EB8  unchanged: blank physical lines, " x " text pays calls, single verbs and MCP
  EB9  README Batch-mode paragraph documents it
  AC   message literal equals tools.EMPTY_INPUT_MESSAGE

"0 model calls" = each role's ScriptedLLMClient keeps its full ``.remaining``.
Offline: ScriptedLLMClient and ``--heuristics-only`` only; no keys, no network,
no wall-clock bound, no commit sha, no line-number pins, no optional extras.

Isolation contract: written from the spec (pm.md), README, existing tests and
the product's own runtime behaviour only. No implementation source, engineer or
reviewer notes, or diff was read.
"""

from __future__ import annotations

import contextlib
import importlib
import io
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

import reflect_mcp.pipeline as pipeline_mod
from reflect_mcp import cli, tools
from reflect_mcp.critic import Critic
from reflect_mcp.generator import Generator
from reflect_mcp.pipeline import ReflectivePipeline
from reflect_mcp.scripted import ScriptedLLMClient
from tests.conftest import CORRECT_EXTRACTION, SOURCE, critique_all

REPO = Path(__file__).resolve().parent.parent
README = REPO / "README.md"

EMPTY = "input is empty"
NOT_STR = '"text" must be a string'
CRIT = critique_all(0.95, 0.9, summary="all good")
N = 6  # scripted replies per role

BLANK_TEXTS = ["", "   ", " \n\t ", "\u3000", "\u00a0", "\r\n", "\t\t"]
NON_STR_TEXTS = [5, None, True, [], {}, ["a"], 1.5, {"a": ""}, [""]]
IDS = ["x-1", 7, None, {"k": [1, 2]}, 0, "", [1, "a"], False]


def _pipe(n: int = N):
    g = ScriptedLLMClient([json.dumps(CORRECT_EXTRACTION)] * n)
    c = ScriptedLLMClient([CRIT] * n)
    return ReflectivePipeline(Generator(g), Critic(c)), g, c


def _line(obj) -> str:
    return json.dumps(obj)


def _one(line: str, validate: bool = False):
    p, g, c = _pipe()
    out, code = cli._process_one_line(p, line, validate=validate)
    return json.loads(out), out, code, g, c


def _assert_zero_calls(g, c):
    assert g.remaining == N, f"Generator consumed {N - g.remaining} replies"
    assert c.remaining == N, f"Critic consumed {N - c.remaining} replies"


# ------------------------------------------------------------- CLI entry point
def _factory(fn):
    """Patch ``build_default_pipeline`` wherever it is bound (iter121 pattern)."""
    real = pipeline_mod.build_default_pipeline
    patched = [(pipeline_mod, "build_default_pipeline", real)]
    pipeline_mod.build_default_pipeline = fn
    for name in ("reflect_mcp", "reflect_mcp.tools", "reflect_mcp.cli", "reflect_mcp.__main__"):
        try:
            mod = importlib.import_module(name)
        except Exception:
            continue
        if getattr(mod, "build_default_pipeline", None) is real:
            patched.append((mod, "build_default_pipeline", real))
            mod.build_default_pipeline = fn

    @contextlib.contextmanager
    def _cm():
        try:
            yield
        finally:
            for mod, attr, val in patched:
                setattr(mod, attr, val)

    return _cm()


def _main(pipe, argv: list[str], stdin: str = "") -> tuple[int, str, str]:
    from reflect_mcp.__main__ import main

    out, err = io.StringIO(), io.StringIO()
    old = sys.argv, sys.stdin
    sys.argv, sys.stdin = ["reflect-mcp", *argv], io.StringIO(stdin)
    try:
        with _factory(lambda *a, **k: pipe):
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                try:
                    rc = main()
                except SystemExit as e:
                    rc = e.code
    finally:
        sys.argv, sys.stdin = old
    return (0 if rc is None else rc), out.getvalue(), err.getvalue()


def _rows(stdout: str) -> list[dict]:
    return [json.loads(x) for x in stdout.splitlines() if x.strip()]


def _sub(args: list[str], stdin: str) -> subprocess.CompletedProcess:
    env = {k: v for k, v in os.environ.items() if not k.endswith("_API_KEY")}
    env["PYTHONPATH"] = str(REPO / "src") + os.pathsep + env.get("PYTHONPATH", "")
    return subprocess.run(
        [sys.executable, "-m", "reflect_mcp", *args],
        input=stdin, capture_output=True, text=True, env=env, cwd=str(REPO), timeout=120,
    )


def _strip_trace(row: dict) -> dict:
    return {k: v for k, v in row.items() if k != "trace_id"}


# --------------------------------------------------------------------- AC
def test_ac_message_literal_equals_tools_constant():
    assert tools.EMPTY_INPUT_MESSAGE == EMPTY
    row, *_ = _one(_line({"text": ""}))
    assert row["error_message"] == tools.EMPTY_INPUT_MESSAGE


def test_control_valid_text_pays_calls():
    """Control: the zero-call measure is not vacuous -- a real document pays calls."""
    row, _, code, g, c = _one(_line({"text": SOURCE}))
    assert row["status"] == "ok" and code == 0, row
    assert g.remaining == N - 1 and c.remaining == N - 1


# --------------------------------------------------------------------- EB1
def test_eb1_empty_text_row_exact():
    row, raw, code, g, c = _one(_line({"text": ""}))
    assert row == {"status": "error", "error_message": EMPTY}
    assert list(row) == ["status", "error_message"]
    assert "data" not in row and "trace_id" not in row
    assert code == 3
    _assert_zero_calls(g, c)


def test_eb1_extract_batch_cli_entry_point():
    p, g, c = _pipe()
    rc, out, _err = _main(p, ["extract", "--batch"], '{"text": ""}\n')
    assert rc == 3
    assert _rows(out) == [{"status": "error", "error_message": EMPTY}]
    _assert_zero_calls(g, c)


# --------------------------------------------------------------------- EB2
@pytest.mark.parametrize("text", BLANK_TEXTS, ids=[repr(t) for t in BLANK_TEXTS])
def test_eb2_whitespace_only_text(text):
    assert text.strip() == ""
    row, _, code, g, c = _one(_line({"text": text}))
    assert row == {"status": "error", "error_message": EMPTY}
    assert code == 3
    _assert_zero_calls(g, c)


def test_eb2_cli_entry_point_all_blank_texts():
    p, g, c = _pipe()
    body = "".join(_line({"text": t}) + "\n" for t in BLANK_TEXTS)
    rc, out, _ = _main(p, ["extract", "--batch"], body)
    assert rc == 3
    assert _rows(out) == [{"status": "error", "error_message": EMPTY}] * len(BLANK_TEXTS)
    _assert_zero_calls(g, c)


# --------------------------------------------------------------------- EB3
@pytest.mark.parametrize("ident", IDS, ids=[repr(i) for i in IDS])
def test_eb3_id_echoed_first(ident):
    row, _, code, g, c = _one(_line({"id": ident, "text": ""}))
    assert row == {"id": ident, "status": "error", "error_message": EMPTY}
    assert list(row)[0] == "id"
    assert code == 3
    _assert_zero_calls(g, c)


def test_eb3_id_first_even_when_text_key_precedes_it():
    row, *_ = _one('{"text": "  ", "id": 7}')
    assert list(row.items()) == [("id", 7), ("status", "error"), ("error_message", EMPTY)]


# --------------------------------------------------------------------- EB4
@pytest.mark.parametrize("text", NON_STR_TEXTS, ids=[repr(t) for t in NON_STR_TEXTS])
def test_eb4_non_string_text(text):
    row, raw, code, g, c = _one(_line({"text": text}))
    assert row == {"status": "error", "error_message": NOT_STR}
    assert "has no len()" not in raw
    assert code == 3
    _assert_zero_calls(g, c)


@pytest.mark.parametrize("text", NON_STR_TEXTS, ids=[repr(t) for t in NON_STR_TEXTS])
def test_eb4_non_string_text_with_id(text):
    row, raw, code, g, c = _one(_line({"id": "n1", "text": text}))
    assert row == {"id": "n1", "status": "error", "error_message": NOT_STR}
    assert list(row)[0] == "id"
    assert "has no len()" not in raw
    _assert_zero_calls(g, c)


def test_eb4_cli_entry_point_non_string():
    p, g, c = _pipe()
    body = "".join(_line({"id": i, "text": t}) + "\n" for i, t in enumerate(NON_STR_TEXTS))
    rc, out, _ = _main(p, ["extract", "--batch"], body)
    assert rc == 3
    assert "has no len()" not in out
    assert _rows(out) == [
        {"id": i, "status": "error", "error_message": NOT_STR} for i in range(len(NON_STR_TEXTS))
    ]
    _assert_zero_calls(g, c)


# --------------------------------------------------------------------- EB5
@pytest.mark.parametrize(
    "obj,msg",
    [
        ({"text": "", "data": {}}, EMPTY),
        ({"text": "  ", "data": {"total": 5}}, EMPTY),
        ({"text": "\u3000", "data": dict(CORRECT_EXTRACTION)}, EMPTY),
        ({"text": 5, "data": {}}, NOT_STR),
        ({"text": None, "data": {"total": 5}}, NOT_STR),
    ],
)
def test_eb5_validate_batch_with_critic(obj, msg):
    row, raw, code, g, c = _one(_line(obj), validate=True)
    assert row == {"status": "error", "error_message": msg}
    assert code == 3
    assert "has no len()" not in raw
    _assert_zero_calls(g, c)


def test_eb5_validate_batch_cli_entry_point_with_critic():
    p, g, c = _pipe()
    body = "\n".join(
        [
            _line({"id": 1, "text": "", "data": {}}),
            _line({"id": 2, "text": "  ", "data": {"total": 5}}),
            _line({"id": 3, "text": 5, "data": {}}),
        ]
    ) + "\n"
    rc, out, _ = _main(p, ["validate", "--batch"], body)
    assert rc == 3
    assert _rows(out) == [
        {"id": 1, "status": "error", "error_message": EMPTY},
        {"id": 2, "status": "error", "error_message": EMPTY},
        {"id": 3, "status": "error", "error_message": NOT_STR},
    ]
    _assert_zero_calls(g, c)


@pytest.mark.parametrize(
    "obj,msg",
    [
        ({"text": "", "data": {}}, EMPTY),
        ({"text": "  ", "data": {"total": 5}}, EMPTY),
        ({"text": 5, "data": {}}, NOT_STR),
    ],
)
def test_eb5_validate_batch_heuristics_only_subprocess(obj, msg):
    proc = _sub(["validate", "--batch", "--heuristics-only"], _line(obj) + "\n")
    assert proc.returncode == 3, proc.stdout + proc.stderr[-2000:]
    assert _rows(proc.stdout) == [{"status": "error", "error_message": msg}]
    assert "Traceback" not in proc.stderr


def test_eb5_heuristics_only_subprocess_mixed_exit_and_order():
    good = {"id": "g", "text": SOURCE, "data": dict(CORRECT_EXTRACTION)}
    body = "\n".join([_line(good), _line({"id": "e", "text": "", "data": {}}), _line(good)]) + "\n"
    proc = _sub(["validate", "--batch", "--heuristics-only"], body)
    rows = _rows(proc.stdout)
    assert proc.returncode == 3, proc.stdout + proc.stderr[-2000:]
    assert [r.get("id") for r in rows] == ["g", "e", "g"]
    assert rows[1] == {"id": "e", "status": "error", "error_message": EMPTY}
    assert rows[0]["status"] == rows[2]["status"] == "ok"


# --------------------------------------------------------------------- EB6
def test_eb6_invalid_json_still_invalid_json():
    row, _, code, g, c = _one('{"text": ""')
    assert row["status"] == "error" and row["error_message"].startswith("invalid JSON")
    assert code == 3
    _assert_zero_calls(g, c)


@pytest.mark.parametrize("line", ['[""]', '""', "5", "null", '{"id": 1}', '{"txt": ""}'])
def test_eb6_non_object_or_missing_text_unchanged(line):
    row, _, code, g, c = _one(line)
    assert row["status"] == "error"
    assert 'missing "text" key' in row["error_message"], row
    assert EMPTY not in row["error_message"] and NOT_STR not in row["error_message"]
    _assert_zero_calls(g, c)


@pytest.mark.parametrize("text", ["", "  ", 5])
def test_eb6_validate_missing_data_still_missing_data(text):
    row, _, code, g, c = _one(_line({"text": text}), validate=True)
    assert row["status"] == "error"
    assert 'missing "data" key' in row["error_message"], row
    assert code == 3
    _assert_zero_calls(g, c)


def test_eb6_text_check_before_data_schema_check():
    row, _, code, g, c = _one(_line({"text": "", "data": {"vendr_name": 1}}), validate=True)
    assert row == {"status": "error", "error_message": EMPTY}
    assert code == 3
    _assert_zero_calls(g, c)


def test_eb6_control_bad_data_with_real_text_is_schema_error():
    row, *_ = _one(_line({"text": SOURCE, "data": {"vendr_name": 1}}), validate=True)
    assert row["status"] == "error"
    assert "vendr_name" in row["error_message"] and row["error_message"] != EMPTY


# --------------------------------------------------------------------- EB7
MIXED = [
    {"id": "a", "text": SOURCE},
    {"id": "b", "text": ""},
    {"id": "c", "text": SOURCE},
    {"id": "d", "text": 5},
    {"id": "e", "text": SOURCE},
]


@pytest.mark.parametrize("conc", [None, "2"])
def test_eb7_mixed_batch(conc):
    extra = [] if conc is None else ["--batch-concurrency", conc]
    body = "".join(_line(o) + "\n" for o in MIXED)
    p, g, c = _pipe()
    rc, out, _ = _main(p, ["extract", "--batch", *extra], body)
    rows = _rows(out)
    assert rc == 3
    assert [r["id"] for r in rows] == ["a", "b", "c", "d", "e"]
    assert rows[1] == {"id": "b", "status": "error", "error_message": EMPTY}
    assert rows[3] == {"id": "d", "status": "error", "error_message": NOT_STR}
    # Only the 3 real documents paid calls.
    assert g.remaining == N - 3 and c.remaining == N - 3

    # The valid rows equal the rows of the same lines run without the bad ones.
    clean = [o for o in MIXED if isinstance(o["text"], str) and o["text"].strip()]
    p2, _, _ = _pipe()
    rc2, out2, _ = _main(p2, ["extract", "--batch", *extra], "".join(_line(o) + "\n" for o in clean))
    assert rc2 == 0
    ref = [_strip_trace(r) for r in _rows(out2)]
    got = [_strip_trace(r) for r in rows if r["id"] in {"a", "c", "e"}]
    assert got == ref
    assert all(r["status"] == "ok" for r in ref)


def test_eb7_concurrency_parity():
    body = "".join(_line(o) + "\n" for o in MIXED)
    p1, _, _ = _pipe()
    p2, _, _ = _pipe()
    rc1, out1, _ = _main(p1, ["extract", "--batch"], body)
    rc2, out2, _ = _main(p2, ["extract", "--batch", "--batch-concurrency", "2"], body)
    assert rc1 == rc2 == 3
    assert [_strip_trace(r) for r in _rows(out1)] == [_strip_trace(r) for r in _rows(out2)]


# --------------------------------------------------------------------- EB8
def test_eb8_blank_physical_lines_emit_no_row():
    p, g, c = _pipe()
    body = "\n   \n" + _line({"id": 1, "text": ""}) + "\n\t\n\n"
    rc, out, _ = _main(p, ["extract", "--batch"], body)
    assert rc == 3
    assert _rows(out) == [{"id": 1, "status": "error", "error_message": EMPTY}]
    _assert_zero_calls(g, c)


def test_eb8_only_blank_physical_lines_exit_0_no_rows():
    p, g, c = _pipe()
    rc, out, _ = _main(p, ["extract", "--batch"], "\n  \n\t\n")
    assert rc == 0 and out.strip() == ""
    _assert_zero_calls(g, c)


@pytest.mark.parametrize("text", [" x ", "\u3000x", "\nINV\n"])
def test_eb8_non_blank_text_still_pays_calls(text):
    row, _, _code, g, c = _one(_line({"text": text}))
    assert row.get("error_message") not in (EMPTY, NOT_STR)
    # The Critic may legitimately be skipped (every field doomed by heuristics),
    # so the paid Generator call is the proof the line reached the pipeline.
    assert g.remaining == N - 1, "a non-blank text must reach the Generator"
    assert row["status"] in ("ok", "needs_review", "error")


def test_eb8_validate_non_blank_text_pays_critic_call():
    row, _, _code, g, c = _one(_line({"text": " x ", "data": {}}), validate=True)
    assert row.get("error_message") not in (EMPTY, NOT_STR)
    assert g.remaining == N  # validate never calls the Generator
    assert c.remaining < N


def test_eb8_single_validate_empty_still_exit_2():
    proc = _sub(["validate", "--heuristics-only", "--data", "{}"], "")
    assert proc.returncode == 2, proc.stdout + proc.stderr[-2000:]
    assert "Traceback" not in proc.stderr


def test_eb8_single_extract_empty_still_exit_2():
    p, g, c = _pipe()
    rc, _out, _err = _main(p, ["extract"], "   \n")
    assert rc == 2
    _assert_zero_calls(g, c)


def test_eb8_mcp_tools_unchanged():
    v = dict(tools.validate_tool("", {}, heuristics_only=True))
    assert v["status"] == "error" and v["error_message"] == EMPTY
    v2 = dict(tools.validate_tool("   ", {}, heuristics_only=True))
    assert v2["status"] == "error" and v2["error_message"] == EMPTY


# --------------------------------------------------------------------- EB9
def _batch_paragraph() -> str:
    text = README.read_text(encoding="utf-8")
    for para in text.split("\n\n"):
        if para.lstrip().startswith("**Batch mode**"):
            return para
    raise AssertionError("README has no **Batch mode** paragraph")


def test_eb9_readme_batch_paragraph():
    para = _batch_paragraph()
    assert EMPTY in para
    assert NOT_STR in para
    low = para.lower()
    assert "whitespace-only" in low and "not a string" in low
    assert "without any model call" in low
