"""Black-box behavioral tests for iter-146: ``extract --file a.txt b.txt ...``
runs each file as one batch row whose ``"id"`` is the path (roadmap #224).

  EB1  one path unchanged: single object (no id), args.file a plain str
  EB2  several paths -> one compact row per file, argv order, "id" first,
       row == the --batch row for {"id": path, "text": contents} (trace_id aside)
  EB3  repeated --file flags accumulate in order (last no longer wins)
  EB4  exit = worst row severity (0 / 1 / 3)
  EB5  missing / unreadable / non-UTF-8 / empty file -> that file's error row
  EB6  refusals: exit 2, one Error: line, empty stdout, 0 model calls
  EB7  pipeline built once: one envelope rc 3 on build failure; one client per role
  EB8  help shows --file FILE [FILE ...]; in-process help == console help
  EB9  README example + sentence

"0 model calls" = each role's ScriptedLLMClient keeps its full ``.remaining``.
Offline: ScriptedLLMClient, a fake ``anthropic`` module and key-free
subprocesses only; no network, no wall-clock bound, no commit sha, no line pins.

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
import re
import subprocess
import sys
import types
from pathlib import Path

import pytest

import reflect_mcp.pipeline as pipeline_mod
from reflect_mcp import cli
from reflect_mcp.critic import Critic
from reflect_mcp.generator import Generator
from reflect_mcp.pipeline import ReflectivePipeline
from reflect_mcp.scripted import ScriptedLLMClient
from tests.conftest import CORRECT_EXTRACTION, SOURCE, critique_all

REPO = Path(__file__).resolve().parent.parent
README = REPO / "README.md"

EMPTY = "input is empty"
CRIT = critique_all(0.95, 0.9, summary="all good")
LOW = critique_all(0.2, 0.2, summary="doubtful")
N = 8  # scripted replies per role

SOURCE_B = SOURCE.replace("INV-1001", "INV-2002")
EXTRACTION_B = dict(CORRECT_EXTRACTION, invoice_number="INV-2002")


def _pipe(n: int = N, gen=None, crit=None):
    g = ScriptedLLMClient(gen if gen is not None else [json.dumps(CORRECT_EXTRACTION)] * n)
    c = ScriptedLLMClient(crit if crit is not None else [CRIT] * n)
    return ReflectivePipeline(Generator(g), Critic(c)), g, c


def _pipe_for(paths: list[str]):
    """Scripted pipeline whose Generator replies match each file's contents."""
    gen = [json.dumps(EXTRACTION_B if pth.endswith("b.txt") else CORRECT_EXTRACTION) for pth in paths]
    return _pipe(gen=gen + [json.dumps(CORRECT_EXTRACTION)] * (N - len(gen)), crit=[CRIT] * N)


def _assert_zero_calls(g, c, n: int = N):
    assert g.remaining == n, f"Generator consumed {n - g.remaining} replies"
    assert c.remaining == n, f"Critic consumed {n - c.remaining} replies"


class _Factory:
    """Patch ``build_default_pipeline`` wherever it is bound; count builds."""

    def __init__(self, pipe):
        self.pipe = pipe
        self.calls = 0

    def __call__(self, *a, **k):
        self.calls += 1
        return self.pipe


@contextlib.contextmanager
def _patched(fn):
    real = pipeline_mod.build_default_pipeline
    patched = [(pipeline_mod, real)]
    pipeline_mod.build_default_pipeline = fn
    for name in ("reflect_mcp", "reflect_mcp.tools", "reflect_mcp.cli", "reflect_mcp.__main__"):
        try:
            mod = importlib.import_module(name)
        except Exception:
            continue
        if getattr(mod, "build_default_pipeline", None) is real:
            patched.append((mod, real))
            mod.build_default_pipeline = fn
    try:
        yield
    finally:
        for mod, val in patched:
            mod.build_default_pipeline = val


def _run(argv: list[str], stdin: str = "", factory=None) -> tuple[int, str, str]:
    from reflect_mcp.__main__ import main

    out, err = io.StringIO(), io.StringIO()
    old = sys.argv, sys.stdin
    sys.argv, sys.stdin = ["reflect-mcp", *argv], io.StringIO(stdin)
    ctx = _patched(factory) if factory is not None else contextlib.nullcontext()
    try:
        with ctx:
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                try:
                    rc = main()
                except SystemExit as e:
                    rc = e.code
    finally:
        sys.argv, sys.stdin = old
    return (0 if rc is None else rc), out.getvalue(), err.getvalue()


def _main(pipe, argv: list[str], stdin: str = "") -> tuple[int, str, str]:
    return _run(argv, stdin, _Factory(pipe))


def _rows(stdout: str) -> list[dict]:
    return [json.loads(x) for x in stdout.splitlines() if x.strip()]


def _strip(row: dict, *keys: str) -> dict:
    drop = set(keys) | {"trace_id"}
    return {k: v for k, v in row.items() if k not in drop}


def _sub(args: list[str], stdin: str = "", cwd: Path | None = None) -> subprocess.CompletedProcess:
    env = {k: v for k, v in os.environ.items() if not k.endswith("_API_KEY")}
    for k in ("REFLECT_FIELD_THRESHOLD", "REFLECT_OVERALL_THRESHOLD", "REFLECT_PROVIDER"):
        env.pop(k, None)
    env["PYTHONPATH"] = str(REPO / "src") + os.pathsep + env.get("PYTHONPATH", "")
    env["COLUMNS"] = "80"
    return subprocess.run(
        [sys.executable, "-m", "reflect_mcp", *args],
        input=stdin, capture_output=True, text=True, env=env,
        cwd=str(cwd or REPO), timeout=120,
    )


@pytest.fixture
def files(tmp_path, monkeypatch):
    """cwd = tmp_path holding a.txt, dir/b.txt, c.txt (relative paths as on argv)."""
    monkeypatch.chdir(tmp_path)
    (tmp_path / "a.txt").write_text(SOURCE, encoding="utf-8")
    (tmp_path / "dir").mkdir()
    (tmp_path / "dir" / "b.txt").write_text(SOURCE_B, encoding="utf-8")
    (tmp_path / "c.txt").write_text(SOURCE, encoding="utf-8")
    return tmp_path


def _parse(argv: list[str]):
    main_mod = importlib.import_module("reflect_mcp.__main__")
    return main_mod._build_top_parser().parse_args(argv)


# --------------------------------------------------------------------- EB1
@pytest.mark.parametrize(
    "argv,expected",
    [
        (["extract", "--file", "a.txt"], "a.txt"),
        (["extract", "--file", "-"], "-"),
        (["extract"], None),
        (["validate", "--file", "a.txt", "--data", "{}"], "a.txt"),
        (["validate", "--data", "{}"], None),
    ],
)
def test_eb1_single_path_parses_to_plain_str(argv, expected):
    ns = _parse(argv)
    assert ns.file == expected
    assert ns.file is None or type(ns.file) is str


def test_eb1_two_paths_parse_to_list_control():
    ns = _parse(["extract", "--file", "a.txt", "b.txt"])
    assert list(ns.file) == ["a.txt", "b.txt"]


def test_eb1_single_extract_file_is_one_object_without_id(files):
    p, g, c = _pipe()
    rc, out, _ = _main(p, ["extract", "--file", "a.txt"])
    assert rc == 0
    obj = json.loads(out)  # one (pretty) JSON document, not JSONL rows
    assert "id" not in obj
    assert obj["status"] == "ok" and obj["data"] == CORRECT_EXTRACTION
    assert g.remaining == N - 1


def test_eb1_single_extract_file_equals_stdin_run(files):
    p1, _, _ = _pipe()
    p2, _, _ = _pipe()
    rc1, out1, _ = _main(p1, ["extract", "--file", "a.txt"])
    rc2, out2, _ = _main(p2, ["extract"], SOURCE)
    assert rc1 == rc2 == 0
    o1, o2 = json.loads(out1), json.loads(out2)
    assert _strip(o1) == _strip(o2)
    # Same pretty layout as the stdin run (only the trace id differs).
    assert out1.replace(o1["trace_id"], "T") == out2.replace(o2["trace_id"], "T")


def test_eb1_single_extract_file_dash_reads_stdin(files):
    p, g, _ = _pipe()
    rc, out, _ = _main(p, ["extract", "--file", "-"], SOURCE)
    assert rc == 0
    obj = json.loads(out)
    assert "id" not in obj and obj["data"] == CORRECT_EXTRACTION
    assert g.remaining == N - 1


def test_eb1_single_missing_file_still_usage_error(files):
    p, g, c = _pipe()
    rc, out, err = _main(p, ["extract", "--file", "nope.txt"])
    assert rc == 2
    assert out == ""
    assert "Traceback" not in err
    _assert_zero_calls(g, c)


def test_eb1_single_validate_file_subprocess_unchanged(files):
    data = json.dumps(CORRECT_EXTRACTION)
    r1 = _sub(["validate", "--heuristics-only", "--file", "a.txt", "--data", data], cwd=files)
    r2 = _sub(["validate", "--heuristics-only", "--data", data], stdin=SOURCE, cwd=files)
    assert r1.returncode == r2.returncode == 0, r1.stdout + r1.stderr[-2000:]
    o1, o2 = json.loads(r1.stdout), json.loads(r2.stdout)
    assert "id" not in o1
    assert _strip(o1) == _strip(o2)


# --------------------------------------------------------------------- EB2
def test_eb2_two_paths_two_rows_head_red_arm(files):
    """HEAD: last --file wins -> one object for dir/b.txt. Now: 2 rows."""
    p, g, c = _pipe_for(["a.txt", "dir/b.txt"])
    rc, out, _ = _main(p, ["extract", "--file", "a.txt", "dir/b.txt"])
    lines = out.splitlines()
    assert len(lines) == 2, out
    rows = [json.loads(x) for x in lines]
    assert [r["id"] for r in rows] == ["a.txt", "dir/b.txt"]
    assert rc == 0
    assert g.remaining == N - 2


def test_eb2_rows_are_compact_id_first(files):
    p, _, _ = _pipe()
    _rc, out, _ = _main(p, ["extract", "--file", "a.txt", "dir/b.txt", "c.txt"])
    lines = out.splitlines()
    assert len(lines) == 3
    for line, path in zip(lines, ["a.txt", "dir/b.txt", "c.txt"]):
        assert line.strip() == line and line.startswith("{")
        row = json.loads(line)
        assert isinstance(row, dict)
        assert list(row)[0] == "id"
        assert row["id"] == path


def test_eb2_row_equals_batch_row_for_same_contents(files):
    paths = ["a.txt", "dir/b.txt", "c.txt"]
    gen = [json.dumps(CORRECT_EXTRACTION), json.dumps(EXTRACTION_B), json.dumps(CORRECT_EXTRACTION)]
    p1, _, _ = _pipe(gen=list(gen), crit=[CRIT] * 3)
    rc1, out1, _ = _main(p1, ["extract", "--file", *paths])

    body = "".join(
        json.dumps({"id": pth, "text": (files / pth).read_text(encoding="utf-8")}) + "\n"
        for pth in paths
    )
    p2, _, _ = _pipe(gen=list(gen), crit=[CRIT] * 3)
    rc2, out2, _ = _main(p2, ["extract", "--batch"], body)

    assert rc1 == rc2 == 0
    l1, l2 = out1.splitlines(), out2.splitlines()
    assert len(l1) == len(l2) == 3
    for a, b in zip(l1, l2):
        ra, rb = json.loads(a), json.loads(b)
        assert ra == {**rb, "trace_id": ra["trace_id"]}
        assert list(ra) == list(rb)  # same key order
        # Same compact serialisation, byte for byte, once the trace id is masked.
        assert a.replace(ra["trace_id"], "T") == b.replace(rb["trace_id"], "T")
    assert json.loads(l1[1])["data"] == EXTRACTION_B


def test_eb2_row_matches_single_file_run(files):
    p1, _, _ = _pipe(gen=[json.dumps(CORRECT_EXTRACTION), json.dumps(EXTRACTION_B)], crit=[CRIT, CRIT])
    _rc, out, _ = _main(p1, ["extract", "--file", "a.txt", "dir/b.txt"])
    rows = _rows(out)
    for row, path, ext in zip(rows, ["a.txt", "dir/b.txt"], [CORRECT_EXTRACTION, EXTRACTION_B]):
        p2, _, _ = _pipe(gen=[json.dumps(ext)], crit=[CRIT])
        rc2, out2, _ = _main(p2, ["extract", "--file", path])
        single = json.loads(out2)
        assert rc2 == 0
        for key in ("data", "status", "field_confidence", "overall_confidence", "flagged_fields"):
            assert row[key] == single[key], key
        assert _strip(row, "id") == _strip(single)


def test_eb2_absolute_paths_echoed_verbatim(files):
    a, b = str(files / "a.txt"), str(files / "dir" / "b.txt")
    p, _, _ = _pipe_for([a, b])
    rc, out, _ = _main(p, ["extract", "--file", a, b])
    assert rc == 0
    assert [r["id"] for r in _rows(out)] == [a, b]


# --------------------------------------------------------------------- EB3
def test_eb3_repeated_flags_accumulate(files):
    p, g, _ = _pipe_for(["a.txt", "dir/b.txt", "c.txt"])
    rc, out, _ = _main(p, ["extract", "--file", "a.txt", "--file", "dir/b.txt", "c.txt"])
    rows = _rows(out)
    assert [r["id"] for r in rows] == ["a.txt", "dir/b.txt", "c.txt"]
    assert rc == 0
    assert g.remaining == N - 3


def test_eb3_two_repeated_flags_last_no_longer_wins(files):
    p, _, _ = _pipe(gen=[json.dumps(CORRECT_EXTRACTION), json.dumps(EXTRACTION_B)], crit=[CRIT, CRIT])
    _rc, out, _ = _main(p, ["extract", "--file", "a.txt", "--file", "dir/b.txt"])
    rows = _rows(out)
    assert [r["id"] for r in rows] == ["a.txt", "dir/b.txt"]
    assert rows[0]["data"]["invoice_number"] == "INV-1001"
    assert rows[1]["data"]["invoice_number"] == "INV-2002"


def test_eb3_parsed_repeated_flags_order():
    ns = _parse(["extract", "--file", "x", "--file", "y", "z"])
    assert list(ns.file) == ["x", "y", "z"]


def test_eb3_duplicate_path_gives_two_rows(files):
    p, g, _ = _pipe()
    rc, out, _ = _main(p, ["extract", "--file", "a.txt", "a.txt"])
    assert [r["id"] for r in _rows(out)] == ["a.txt", "a.txt"]
    assert rc == 0 and g.remaining == N - 2


# --------------------------------------------------------------------- EB4
def test_eb4_all_ok_exit_0(files):
    p, _, _ = _pipe()
    rc, out, _ = _main(p, ["extract", "--file", "a.txt", "c.txt"])
    assert rc == 0
    assert [r["status"] for r in _rows(out)] == ["ok", "ok"]


def test_eb4_needs_review_exit_1(files):
    p, _, _ = _pipe(gen=[json.dumps(CORRECT_EXTRACTION)] * 2, crit=[CRIT, LOW])
    rc, out, _ = _main(p, ["extract", "--file", "a.txt", "c.txt"])
    assert [r["status"] for r in _rows(out)] == ["ok", "needs_review"]
    assert rc == 1


def test_eb4_error_row_beats_needs_review_exit_3(files):
    p, _, _ = _pipe(gen=[json.dumps(CORRECT_EXTRACTION)] * 2, crit=[LOW, CRIT])
    rc, out, _ = _main(p, ["extract", "--file", "a.txt", "nope.txt", "c.txt"])
    assert [r["status"] for r in _rows(out)] == ["needs_review", "error", "ok"]
    assert rc == 3


def test_eb4_exit_matches_batch_exit(files):
    paths = ["a.txt", "c.txt"]
    p1, _, _ = _pipe(gen=[json.dumps(CORRECT_EXTRACTION)] * 2, crit=[LOW, LOW])
    rc1, _, _ = _main(p1, ["extract", "--file", *paths])
    body = "".join(json.dumps({"id": x, "text": SOURCE}) + "\n" for x in paths)
    p2, _, _ = _pipe(gen=[json.dumps(CORRECT_EXTRACTION)] * 2, crit=[LOW, LOW])
    rc2, _, _ = _main(p2, ["extract", "--batch"], body)
    assert rc1 == rc2 == 1


# --------------------------------------------------------------------- EB5
def test_eb5_missing_file_row_exact_and_run_continues(files):
    p, g, _ = _pipe()
    rc, out, _ = _main(p, ["extract", "--file", "nope.txt", "a.txt", "gone/x.txt", "c.txt"])
    rows = _rows(out)
    assert len(rows) == 4
    assert rows[0] == {"id": "nope.txt", "status": "error", "error_message": "file not found: nope.txt"}
    assert rows[2] == {
        "id": "gone/x.txt", "status": "error", "error_message": "file not found: gone/x.txt",
    }
    assert list(rows[0]) == ["id", "status", "error_message"]
    assert rows[1]["id"] == "a.txt" and rows[1]["status"] == "ok"
    assert rows[3]["id"] == "c.txt" and rows[3]["status"] == "ok"
    assert rc == 3
    assert g.remaining == N - 2  # only the two real files paid


def _assert_error_row(row: dict, path: str, msg: str):
    assert list(row)[0] == "id", row
    assert row["id"] == path
    assert row["status"] == "error"
    assert row["error_message"] == msg
    assert "data" not in row


def test_eb5_directory_is_cannot_read(files):
    p, g, _ = _pipe()
    rc, out, _ = _main(p, ["extract", "--file", "dir", "a.txt"])
    rows = _rows(out)
    assert len(rows) == 2
    _assert_error_row(rows[0], "dir", "cannot read file: dir")
    assert rows[1]["status"] == "ok"
    assert rc == 3 and g.remaining == N - 1


def test_eb5_non_utf8_is_cannot_read(files):
    (files / "bad.txt").write_bytes(b"Invoice \xff\xfe \x80 total 5\n")
    p, g, _ = _pipe()
    rc, out, err = _main(p, ["extract", "--file", "bad.txt", "a.txt"])
    rows = _rows(out)
    assert len(rows) == 2
    _assert_error_row(rows[0], "bad.txt", "cannot read file: bad.txt")
    assert rows[1]["status"] == "ok"
    assert rc == 3 and g.remaining == N - 1
    assert "Traceback" not in err


@pytest.mark.skipif(not hasattr(os, "geteuid") or os.geteuid() == 0, reason="root reads any file")
def test_eb5_no_permission_is_cannot_read(files):
    locked = files / "locked.txt"
    locked.write_text(SOURCE, encoding="utf-8")
    locked.chmod(0)
    try:
        p, g, _ = _pipe()
        rc, out, _ = _main(p, ["extract", "--file", "a.txt", "locked.txt"])
    finally:
        locked.chmod(0o644)
    rows = _rows(out)
    assert len(rows) == 2
    assert rows[0]["status"] == "ok"
    _assert_error_row(rows[1], "locked.txt", "cannot read file: locked.txt")
    assert rc == 3 and g.remaining == N - 1


@pytest.mark.parametrize("content", ["", "   ", "\n\n\t \n", "\u3000\r\n"])
def test_eb5_empty_file_is_input_is_empty_zero_calls(files, content):
    (files / "empty.txt").write_text(content, encoding="utf-8")
    p, g, c = _pipe()
    rc, out, _ = _main(p, ["extract", "--file", "empty.txt", "empty.txt"])
    rows = _rows(out)
    assert rows == [{"id": "empty.txt", "status": "error", "error_message": EMPTY}] * 2
    assert rc == 3
    _assert_zero_calls(g, c)


def test_eb5_empty_file_mixed_only_real_files_pay(files):
    (files / "empty.txt").write_text("  \n", encoding="utf-8")
    p, g, c = _pipe()
    rc, out, _ = _main(p, ["extract", "--file", "a.txt", "empty.txt", "c.txt"])
    rows = _rows(out)
    assert [r["id"] for r in rows] == ["a.txt", "empty.txt", "c.txt"]
    _assert_error_row(rows[1], "empty.txt", EMPTY)
    assert rc == 3
    assert g.remaining == N - 2 and c.remaining == N - 2


# --------------------------------------------------------------------- EB6
def _assert_refusal(rc, out, err, g, c, factory=None):
    assert rc == 2, (rc, out, err)
    assert out == ""
    lines = err.strip().splitlines()
    assert len(lines) == 1 and lines[0].startswith("Error:"), err
    assert "Traceback" not in err
    _assert_zero_calls(g, c)
    if factory is not None:
        # Refused before any pipeline build or row output.
        assert factory.calls <= 1
    return lines[0]


@pytest.mark.parametrize(
    "argv",
    [
        ["extract", "--file", "a.txt", "c.txt", "--batch"],
        ["extract", "--batch", "--file", "a.txt", "--file", "c.txt"],
        ["extract", "--file", "a.txt", "-"],
        ["extract", "--file", "-", "a.txt"],
        ["extract", "--file", "a.txt", "   "],
        ["extract", "--file", "a.txt", ""],
        ["extract", "--file", "a.txt", "--file", "\t"],
    ],
)
def test_eb6_extract_refusals_name_file(files, argv):
    p, g, c = _pipe()
    rc, out, err = _main(p, argv, SOURCE)
    line = _assert_refusal(rc, out, err, g, c)
    assert "--file" in line


# iter 155 #238: several validate paths now join --data JSONL rows by "id", so an
# id-less --data row and --batch are the refusals these arms still hit (exit 2).
_ID_MSG = 'Error: --data line 1 needs a JSON object with a string "id".'
_SEVERAL_MSG = "Error: several --file paths take no --batch, no '-' and no blank path."


@pytest.mark.parametrize(
    ("argv", "expected"),
    [
        (["validate", "--file", "a.txt", "c.txt", "--data", "{}"], _ID_MSG),
        (["validate", "--file", "a.txt", "--file", "c.txt", "--data", json.dumps(CORRECT_EXTRACTION)], _ID_MSG),
        (["validate", "--file", "a.txt", "c.txt", "--batch"], _SEVERAL_MSG),
        (["validate", "--heuristics-only", "--file", "a.txt", "c.txt", "--data", "{}"], _ID_MSG),
    ],
)
def test_eb6_validate_refuses_several_paths(files, argv, expected):
    p, g, c = _pipe()
    rc, out, err = _main(p, argv)
    line = _assert_refusal(rc, out, err, g, c)
    assert line == expected


@pytest.mark.parametrize("n", ["2", "1"])
def test_eb6_batch_concurrency_without_batch_message_kept(files, n):
    # iter 151: several --file paths now run on the batch pool (#228), no refusal.
    p, g, c = _pipe()
    rc, out, err = _main(p, ["extract", "--file", "a.txt", "c.txt", "--batch-concurrency", n])
    assert rc == 0 and "Error:" not in err, err
    assert [r["id"] for r in _rows(out)] == ["a.txt", "c.txt"]


def test_eb6_refusals_via_subprocess_argv(files):
    cases = [
        (["extract", "--file", "a.txt", "c.txt", "--batch"], None),
        (["extract", "--file", "a.txt", "-"], None),
        (["validate", "--heuristics-only", "--file", "a.txt", "c.txt", "--batch"],
         _SEVERAL_MSG),  # iter 155 #238: inline --data now joins by "id"; --batch is still refused
    ]
    for argv, exact in cases:
        r = _sub(argv, stdin=SOURCE, cwd=files)
        assert r.returncode == 2, (argv, r.stdout, r.stderr[-2000:])
        assert r.stdout == ""
        errs = [ln for ln in r.stderr.splitlines() if ln.startswith("Error:")]
        assert len(errs) == 1, r.stderr
        assert "--file" in errs[0]
        if exact is not None:
            assert errs[0] == exact
        assert "Traceback" not in r.stderr


# --------------------------------------------------------------------- EB7
def test_eb7_pipeline_built_once_for_many_files(files):
    p, g, _ = _pipe_for(["a.txt", "dir/b.txt", "c.txt", "a.txt"])
    fac = _Factory(p)
    rc, out, _ = _run(["extract", "--file", "a.txt", "dir/b.txt", "c.txt", "a.txt"], factory=fac)
    assert rc == 0 and len(_rows(out)) == 4
    assert fac.calls == 1
    assert g.remaining == N - 4


def test_eb7_build_failure_single_envelope_exit_3(files):
    def _boom(*a, **k):
        raise RuntimeError("no provider SDK installed")

    rc, out, err = _run(["extract", "--file", "a.txt", "dir/b.txt", "c.txt"], factory=_boom)
    lines = out.splitlines()
    assert rc == 3, (out, err)
    assert len(lines) == 1, out
    env = json.loads(lines[0])
    assert env["status"] == "error"
    assert "Traceback" not in err


def test_eb7_keyless_subprocess_single_envelope_exit_3(files):
    r = _sub(["extract", "--file", "a.txt", "dir/b.txt", "c.txt"], cwd=files)
    lines = [ln for ln in r.stdout.splitlines() if ln.strip()]
    assert r.returncode == 3, r.stdout + r.stderr[-2000:]
    assert len(lines) == 1, r.stdout
    assert json.loads(lines[0])["status"] == "error"
    assert "Traceback" not in r.stderr


GEN_MODEL = "gen-model-146"
CRIT_MODEL = "crit-model-146"


@pytest.fixture
def fake_sdk(monkeypatch):
    monkeypatch.setenv("REFLECT_GENERATOR_MODEL", GEN_MODEL)
    monkeypatch.setenv("REFLECT_CRITIC_MODEL", CRIT_MODEL)
    monkeypatch.delenv("REFLECT_PROVIDER", raising=False)
    rec = types.SimpleNamespace(ctors=0, models=[])
    mod = types.ModuleType("anthropic")

    class _Messages:
        def create(self, **kwargs):
            model = kwargs.get("model")
            rec.models.append(model)
            text = json.dumps(CORRECT_EXTRACTION) if model == GEN_MODEL else CRIT
            block = types.SimpleNamespace(text=text, type="text")
            return types.SimpleNamespace(content=[block], stop_reason="end_turn")

    class Anthropic:
        def __init__(self, *args, **kwargs) -> None:
            rec.ctors += 1
            self.messages = _Messages()

    mod.Anthropic = Anthropic
    monkeypatch.setitem(sys.modules, "anthropic", mod)
    return rec


def test_eb7_one_client_per_role_for_many_files(files, fake_sdk):
    rc, out, err = _run(["extract", "--file", "a.txt", "c.txt", "a.txt", "c.txt", "a.txt"])
    rows = _rows(out)
    assert len(rows) == 5, (out, err[-2000:])
    assert all(r["status"] == "ok" for r in rows), rows[0]
    assert rc == 0
    assert fake_sdk.ctors == 2  # one Generator client + one Critic client
    assert fake_sdk.models.count(GEN_MODEL) == 5
    assert fake_sdk.models.count(CRIT_MODEL) == 5


# --------------------------------------------------------------------- EB8
@pytest.mark.parametrize("verb", ["extract", "validate"])
def test_eb8_help_shows_nargs_usage(verb):
    r = _sub([verb, "--help"])
    assert r.returncode == 0
    assert "--file FILE [FILE ...]" in r.stdout
    flat = " ".join(r.stdout.split())
    m = re.search(r"--file FILE \[FILE \.\.\.\] (.*?)(?= --field-threshold)", flat)
    assert m, flat
    help_text = m.group(1).lower()
    assert "several" in help_text or "multiple" in help_text
    assert "one jsonl row each" in help_text or "one jsonl row per" in help_text
    assert "extract" in help_text


def test_eb8_inproc_help_equals_console(capsys, monkeypatch):
    monkeypatch.setenv("COLUMNS", "80")
    capsys.readouterr()
    with pytest.raises(SystemExit) as ei:
        cli.run_extract(["--help"])
    out, _ = capsys.readouterr()
    assert ei.value.code in (0, None)
    r = _sub(["extract", "--help"])
    assert r.returncode == 0
    assert "--file FILE [FILE ...]" in out
    # The prog name may differ in-process; everything after usage's prog must match.
    def _norm(s: str) -> str:
        return re.sub(r"^usage: \S+( extract)?", "usage: P", s)
    assert _norm(out) == _norm(r.stdout)


# --------------------------------------------------------------------- EB9
def _readme() -> str:
    return README.read_text(encoding="utf-8")


def test_eb9_readme_glob_example():
    lines = [ln.strip() for ln in _readme().splitlines()]
    assert any(ln.startswith("reflect-mcp extract --file invoices/*.txt") for ln in lines)


def _multi_file_sentence() -> str:
    paras = [p for p in _readme().split("\n\n") if "several paths" in p and "--file" in p]
    assert len(paras) == 1, "README needs exactly one paragraph about several --file paths"
    return " ".join(paras[0].replace("`", "").split())


def test_eb9_readme_sentence_covers_contract():
    s = _multi_file_sentence()
    low = s.lower()
    assert "--file" in s
    assert "row per file" in low
    assert '"id"' in s or " id " in s
    assert "path" in low
    assert "order" in low
    assert "worst" in low and "severity" in low
    assert "error row" in low
    assert "cannot be read" in low or "unreadable" in low
    assert "validate" in low and "--batch" in s
    assert "one path" in low or "single path" in low or "one --file path" in low
