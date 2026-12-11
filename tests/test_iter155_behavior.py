"""Black-box behavioral tests for iter-155: ``validate --file a b --data -``
joins each ``--file`` path to the stdin JSONL row whose ``"id"`` equals it and
re-verifies that row's ``data`` against that file (roadmap #238).

  EB1  happy path: one compact row per path, --file order, "id" first, ok, rc 0,
       row == the ``validate --batch`` row for {"id","text","data"} (trace_id aside)
  EB2  join by id, not by order (reversed stdin -> same rows, --file order)
  EB3  rows printed by ``extract --file a b`` pipe straight in; extra keys ignored;
       an extract error row that still carries ``data`` is re-verified
  EB4  a bad value is caught per file (needs_review, rc 1)
  EB5  a path with no row -> ``no --data row with id: P`` error row, rc 3
  EB6  a row without ``data`` / with invalid ``data`` -> error row, rc 3, no traceback
  EB7  orphan rows print after the path rows, in stdin order, rc 3
  EB8  an unreadable path -> ``file not found: P`` row; other paths still print
  EB9  refusals: rc 2, one ``Error:`` line, empty stdout, no traceback
  EB10 --batch-concurrency 3 == -c 1 (parsed rows, trace_id dropped); single-path
       ``-c`` refusal now uses the shared extract text
  EB11 single-path validate unchanged (fixed expectations, not a HEAD diff)
  EB12 help: validate --file help names several paths; extract --help unchanged
  EB13 README paragraph about several --file paths states the join

Offline: ``--heuristics-only`` subprocesses (no provider client), plus one
in-process ``extract --file a b`` driven by ScriptedLLMClient. No network, no
keys, no wall-clock bound, no commit sha, no line-number pins.

Isolation contract: written from the spec (pm.md), README, existing tests and
the product's own runtime behaviour only. No implementation source, engineer or
reviewer notes, or diff was read.
"""

from __future__ import annotations

import contextlib
import hashlib
import importlib
import io
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

import reflect_mcp.pipeline as pipeline_mod
from reflect_mcp.critic import Critic
from reflect_mcp.generator import Generator
from reflect_mcp.pipeline import ReflectivePipeline
from reflect_mcp.scripted import ScriptedLLMClient
from tests.conftest import CORRECT_EXTRACTION, SOURCE, critique_all

REPO = Path(__file__).resolve().parent.parent
README = REPO / "README.md"

SOURCE_B = SOURCE.replace("INV-1001", "INV-2002")
DATA_A = dict(CORRECT_EXTRACTION)
DATA_B = dict(CORRECT_EXTRACTION, invoice_number="INV-2002")
SOURCE_C = SOURCE.replace("INV-1001", "INV-3003")
DATA_C = dict(CORRECT_EXTRACTION, invoice_number="INV-3003")

# extract --help as measured on the pre-change tree (COLUMNS=80, 3.10 title
# normalised) -- the same fixed literal test_iter110 pins; EB12 says it must not move.
EXTRACT_HELP_SHA256 = "6b82e240478f528f7703f95824957cc3f4cc900283aae9be95e6d20a78b28fd1"
EXCLUSIVE = "Error: validate needs exactly one of --data or --batch."
CONC_REFUSAL = "Error: --batch-concurrency requires --batch or several --file paths."


# --------------------------------------------------------------------- helpers
def _sub(args: list[str], stdin: str = "", cwd: Path | None = None) -> subprocess.CompletedProcess:
    env = {k: v for k, v in os.environ.items() if not (k.endswith("_API_KEY") or k.startswith("REFLECT_"))}
    env["PYTHONPATH"] = str(REPO / "src") + os.pathsep + env.get("PYTHONPATH", "")
    env["COLUMNS"] = "80"
    env["PYTHONIOENCODING"] = "utf-8"
    return subprocess.run(
        [sys.executable, "-m", "reflect_mcp", *args],
        input=stdin, capture_output=True, text=True, encoding="utf-8", env=env,
        cwd=str(cwd or REPO), timeout=120,
    )


def _v(paths: list[str], stdin: str, cwd: Path, *extra: str) -> subprocess.CompletedProcess:
    return _sub(["validate", "--file", *paths, "--data", "-", "--heuristics-only", *extra], stdin, cwd)


def _jsonl(*rows: dict) -> str:
    return "".join(json.dumps(r) + "\n" for r in rows)


def _rows(stdout: str) -> list[dict]:
    return [json.loads(x) for x in stdout.splitlines() if x.strip()]


def _strip(row: dict) -> dict:
    return {k: v for k, v in row.items() if k != "trace_id"}


def _no_tb(proc: subprocess.CompletedProcess) -> None:
    assert "Traceback" not in proc.stderr, proc.stderr
    assert "Traceback" not in proc.stdout, proc.stdout


@pytest.fixture
def files(tmp_path):
    (tmp_path / "a.txt").write_text(SOURCE, encoding="utf-8")
    (tmp_path / "b.txt").write_text(SOURCE_B, encoding="utf-8")
    (tmp_path / "c.txt").write_text(SOURCE_C, encoding="utf-8")
    return tmp_path


def _assert_compact(stdout: str, n: int) -> None:
    lines = [x for x in stdout.splitlines() if x.strip()]
    assert len(lines) == n, stdout
    for line in lines:
        assert isinstance(json.loads(line), dict)


# --------------------------------------------------------------------- EB1
def test_eb1_happy_path_two_ok_rows_in_file_order(files):
    proc = _v(["a.txt", "b.txt"], _jsonl({"id": "a.txt", "data": DATA_A}, {"id": "b.txt", "data": DATA_B}), files)
    _no_tb(proc)
    assert proc.returncode == 0, (proc.stdout, proc.stderr)
    _assert_compact(proc.stdout, 2)
    rows = _rows(proc.stdout)
    assert [r["id"] for r in rows] == ["a.txt", "b.txt"]
    assert [next(iter(r)) for r in rows] == ["id", "id"]
    assert [r["status"] for r in rows] == ["ok", "ok"]
    assert rows[0]["data"]["invoice_number"] == "INV-1001"
    assert rows[1]["data"]["invoice_number"] == "INV-2002"


def test_eb1_rows_equal_validate_batch_rows(files):
    proc = _v(["a.txt", "b.txt"], _jsonl({"id": "a.txt", "data": DATA_A}, {"id": "b.txt", "data": DATA_B}), files)
    batch_in = _jsonl(
        {"id": "a.txt", "text": SOURCE, "data": DATA_A},
        {"id": "b.txt", "text": SOURCE_B, "data": DATA_B},
    )
    ref = _sub(["validate", "--batch", "--heuristics-only"], batch_in, files)
    assert ref.returncode == proc.returncode == 0
    assert [_strip(r) for r in _rows(proc.stdout)] == [_strip(r) for r in _rows(ref.stdout)]


def test_eb1_path_kept_exactly_as_given(files):
    (files / "sub").mkdir()
    (files / "sub" / "b.txt").write_text(SOURCE_B, encoding="utf-8")
    proc = _v(["./a.txt", "sub/b.txt"], _jsonl({"id": "./a.txt", "data": DATA_A}, {"id": "sub/b.txt", "data": DATA_B}), files)
    assert proc.returncode == 0, (proc.stdout, proc.stderr)
    assert [r["id"] for r in _rows(proc.stdout)] == ["./a.txt", "sub/b.txt"]


# --------------------------------------------------------------------- EB2
def test_eb2_join_by_id_not_order(files):
    fwd = _v(["a.txt", "b.txt"], _jsonl({"id": "a.txt", "data": DATA_A}, {"id": "b.txt", "data": DATA_B}), files)
    rev = _v(["a.txt", "b.txt"], _jsonl({"id": "b.txt", "data": DATA_B}, {"id": "a.txt", "data": DATA_A}), files)
    assert rev.returncode == fwd.returncode == 0
    rows = _rows(rev.stdout)
    assert [r["id"] for r in rows] == ["a.txt", "b.txt"]
    assert [_strip(r) for r in rows] == [_strip(r) for r in _rows(fwd.stdout)]


def test_eb2_swapped_data_is_caught(files):
    """Control: joining by id means a's data really meets a's text."""
    proc = _v(["a.txt", "b.txt"], _jsonl({"id": "a.txt", "data": DATA_B}, {"id": "b.txt", "data": DATA_A}), files)
    rows = {r["id"]: r for r in _rows(proc.stdout)}
    assert rows["a.txt"]["status"] == "needs_review"
    assert rows["b.txt"]["status"] == "needs_review"
    assert proc.returncode == 1


# --------------------------------------------------------------------- EB3
class _Factory:
    def __init__(self, pipe):
        self.pipe = pipe

    def __call__(self, *a, **k):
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


def _extract_rows(cwd: Path, monkeypatch, paths: tuple[str, ...] = ("a.txt", "b.txt")) -> tuple[int, str]:
    """In-process ``extract --file a.txt b.txt`` with scripted model replies."""
    from reflect_mcp.__main__ import main

    crit = critique_all(0.95, 0.9, summary="all good")
    gen = ScriptedLLMClient([json.dumps(DATA_A), json.dumps(DATA_B)] + [json.dumps(DATA_A)] * 6)
    pipe = ReflectivePipeline(Generator(gen), Critic(ScriptedLLMClient([crit] * 8)))
    monkeypatch.chdir(cwd)
    out, err = io.StringIO(), io.StringIO()
    monkeypatch.setattr(sys, "argv", ["reflect-mcp", "extract", "--file", *paths])
    monkeypatch.setattr(sys, "stdin", io.StringIO(""))
    with _patched(_Factory(pipe)), contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        try:
            rc = main()
        except SystemExit as e:
            rc = e.code
    return (0 if rc is None else rc), out.getvalue()


def test_eb3_extract_output_pipes_straight_in(files, monkeypatch):
    rc, out = _extract_rows(files, monkeypatch)
    assert rc == 0, out
    ext = _rows(out)
    assert [r["id"] for r in ext] == ["a.txt", "b.txt"]
    assert {"status", "data", "flagged_fields"} <= set(ext[0])  # extra keys present
    proc = _v(["a.txt", "b.txt"], out, files)
    _no_tb(proc)
    assert proc.returncode == 0, (proc.stdout, proc.stderr)
    rows = _rows(proc.stdout)
    assert [r["id"] for r in rows] == ["a.txt", "b.txt"]
    assert [r["status"] for r in rows] == ["ok", "ok"]
    assert [r["data"] for r in rows] == [e["data"] for e in ext]


def test_eb3_extra_keys_ignored(files):
    noisy = {"id": "a.txt", "status": "needs_review", "data": DATA_A, "flagged_fields": [{"field": "total"}],
             "field_confidence": {"total": 0.1}, "overall_confidence": 0.1, "trace_id": "trace-x", "notes": "x",
             "text": "SOMETHING ELSE ENTIRELY 999.99"}
    plain = {"id": "a.txt", "data": DATA_A}
    p1 = _v(["a.txt", "b.txt"], _jsonl(noisy, {"id": "b.txt", "data": DATA_B}), files)
    p2 = _v(["a.txt", "b.txt"], _jsonl(plain, {"id": "b.txt", "data": DATA_B}), files)
    assert p1.returncode == p2.returncode == 0, (p1.stdout, p1.stderr)
    assert [_strip(r) for r in _rows(p1.stdout)] == [_strip(r) for r in _rows(p2.stdout)]


def test_eb3_error_row_with_data_is_reverified(files):
    err_row = {"id": "b.txt", "status": "error", "error_message": "critic failed", "data": DATA_B,
               "trace_id": "trace-old"}
    proc = _v(["a.txt", "b.txt"], _jsonl({"id": "a.txt", "data": DATA_A}, err_row), files)
    _no_tb(proc)
    assert proc.returncode == 0, (proc.stdout, proc.stderr)
    rows = _rows(proc.stdout)
    assert rows[1]["id"] == "b.txt" and rows[1]["status"] == "ok"
    assert rows[1]["data"] == DATA_B


# --------------------------------------------------------------------- EB4
def test_eb4_bad_value_caught_per_file(files):
    bad = dict(DATA_B, total=999.0)
    proc = _v(["a.txt", "b.txt"], _jsonl({"id": "a.txt", "data": DATA_A}, {"id": "b.txt", "data": bad}), files)
    _no_tb(proc)
    assert proc.returncode == 1, (proc.stdout, proc.stderr)
    rows = _rows(proc.stdout)
    assert [r["id"] for r in rows] == ["a.txt", "b.txt"]
    assert rows[0]["status"] == "ok"
    assert rows[1]["status"] == "needs_review"
    assert "total" in [f["field"] for f in rows[1]["flagged_fields"]]


# --------------------------------------------------------------------- EB5
def test_eb5_path_with_no_row(files):
    proc = _v(["a.txt", "b.txt"], _jsonl({"id": "a.txt", "data": DATA_A}), files)
    _no_tb(proc)
    assert proc.returncode == 3, (proc.stdout, proc.stderr)
    _assert_compact(proc.stdout, 2)
    rows = _rows(proc.stdout)
    assert rows[0]["id"] == "a.txt" and rows[0]["status"] == "ok"
    assert rows[1] == {"id": "b.txt", "status": "error", "error_message": "no --data row with id: b.txt"}


def test_eb5_empty_stdin_every_path_missing(files):
    proc = _v(["a.txt", "b.txt"], "", files)
    _no_tb(proc)
    assert proc.returncode == 3, (proc.stdout, proc.stderr)
    assert _rows(proc.stdout) == [
        {"id": "a.txt", "status": "error", "error_message": "no --data row with id: a.txt"},
        {"id": "b.txt", "status": "error", "error_message": "no --data row with id: b.txt"},
    ]


# --------------------------------------------------------------------- EB6
def test_eb6_row_without_data_key(files):
    proc = _v(["a.txt", "b.txt"], _jsonl({"id": "a.txt", "data": DATA_A},
                                         {"id": "b.txt", "status": "error", "error_message": "provider down"}), files)
    _no_tb(proc)
    assert proc.returncode == 3, (proc.stdout, proc.stderr)
    rows = _rows(proc.stdout)
    assert rows[0]["status"] == "ok"
    assert rows[1]["id"] == "b.txt" and rows[1]["status"] == "error"
    assert rows[1]["error_message"] == 'missing "data" key'


@pytest.mark.parametrize("bad", [None, {"total": True}, {"vendr_name": "x"}, [1, 2], "str"])
def test_eb6_invalid_data_is_error_row(files, bad):
    proc = _v(["a.txt", "b.txt"], _jsonl({"id": "a.txt", "data": DATA_A}, {"id": "b.txt", "data": bad}), files)
    _no_tb(proc)
    assert proc.returncode == 3, (proc.stdout, proc.stderr)
    rows = _rows(proc.stdout)
    assert [r["id"] for r in rows] == ["a.txt", "b.txt"]
    assert rows[0]["status"] == "ok"
    assert rows[1]["status"] == "error" and rows[1].get("error_message")


# --------------------------------------------------------------------- EB7
def test_eb7_orphans_after_path_rows_in_stdin_order(files):
    stdin = _jsonl({"id": "z.txt", "data": DATA_A}, {"id": "a.txt", "data": DATA_A},
                   {"id": "c.txt", "data": DATA_A}, {"id": "b.txt", "data": DATA_B})
    proc = _v(["a.txt", "b.txt"], stdin, files)
    _no_tb(proc)
    assert proc.returncode == 3, (proc.stdout, proc.stderr)
    rows = _rows(proc.stdout)
    assert [r["id"] for r in rows] == ["a.txt", "b.txt", "z.txt", "c.txt"]
    assert [r["status"] for r in rows[:2]] == ["ok", "ok"]
    assert rows[2] == {"id": "z.txt", "status": "error", "error_message": "no --file path for id: z.txt"}
    assert rows[3] == {"id": "c.txt", "status": "error", "error_message": "no --file path for id: c.txt"}


def test_eb7_no_orphan_control(files):
    proc = _v(["a.txt", "b.txt"], _jsonl({"id": "a.txt", "data": DATA_A}, {"id": "b.txt", "data": DATA_B}), files)
    assert "no --file path" not in proc.stdout
    assert len(_rows(proc.stdout)) == 2


# --------------------------------------------------------------------- EB8
def test_eb8_missing_file_is_its_error_row(files):
    stdin = _jsonl({"id": "a.txt", "data": DATA_A}, {"id": "gone.txt", "data": DATA_A}, {"id": "b.txt", "data": DATA_B})
    proc = _v(["a.txt", "gone.txt", "b.txt"], stdin, files)
    _no_tb(proc)
    assert proc.returncode == 3, (proc.stdout, proc.stderr)
    rows = _rows(proc.stdout)
    assert [r["id"] for r in rows] == ["a.txt", "gone.txt", "b.txt"]
    assert rows[1] == {"id": "gone.txt", "status": "error", "error_message": "file not found: gone.txt"}
    assert rows[0]["status"] == rows[2]["status"] == "ok"


def test_eb8_wording_matches_multi_file_extract(files, monkeypatch):
    """Same missing-file wording as multi-file extract (in-process, scripted model)."""
    rc, out = _extract_rows(files, monkeypatch, ("gone.txt", "gone2.txt"))
    ext_msgs = [r.get("error_message") for r in _rows(out)]
    proc = _v(["gone.txt", "gone2.txt"], _jsonl({"id": "gone.txt", "data": DATA_A}, {"id": "gone2.txt", "data": DATA_A}), files)
    msgs = [r.get("error_message") for r in _rows(proc.stdout)]
    assert msgs == ["file not found: gone.txt", "file not found: gone2.txt"]
    assert ext_msgs == msgs


# --------------------------------------------------------------------- EB9
def _refused(proc: subprocess.CompletedProcess) -> list[str]:
    _no_tb(proc)
    assert proc.returncode == 2, (proc.stdout, proc.stderr)
    assert proc.stdout == "", proc.stdout
    lines = [x for x in proc.stderr.splitlines() if x.startswith("Error:")]
    assert len(lines) == 1, proc.stderr
    return lines


def test_eb9a_duplicate_id(files):
    stdin = _jsonl({"id": "a.txt", "data": DATA_A}, {"id": "b.txt", "data": DATA_B}, {"id": "a.txt", "data": DATA_A})
    assert _refused(_v(["a.txt", "b.txt"], stdin, files)) == ["Error: --data has two rows with id: a.txt"]


def test_eb9a_duplicate_orphan_id_also_refused(files):
    stdin = _jsonl({"id": "a.txt", "data": DATA_A}, {"id": "q.txt", "data": DATA_A}, {"id": "q.txt", "data": DATA_A})
    assert _refused(_v(["a.txt", "b.txt"], stdin, files)) == ["Error: --data has two rows with id: q.txt"]


@pytest.mark.parametrize(
    "bad_line",
    ["not json", "[1, 2]", '{"data": {}}', '{"id": 7, "data": {}}', '{"id": null}', '"a.txt"', "{"],
)
def test_eb9b_bad_line_names_line_number_counting_blanks(files, bad_line):
    stdin = json.dumps({"id": "a.txt", "data": DATA_A}) + "\n\n   \n" + bad_line + "\n"
    assert _refused(_v(["a.txt", "b.txt"], stdin, files)) == [
        'Error: --data line 4 needs a JSON object with a string "id".'
    ]


def test_eb9b_blank_lines_skipped_control(files):
    stdin = "\n" + json.dumps({"id": "a.txt", "data": DATA_A}) + "\n  \n\n" + json.dumps({"id": "b.txt", "data": DATA_B}) + "\n\n"
    proc = _v(["a.txt", "b.txt"], stdin, files)
    assert proc.returncode == 0, (proc.stdout, proc.stderr)
    assert [r["status"] for r in _rows(proc.stdout)] == ["ok", "ok"]


def test_eb9c_several_paths_with_batch(files):
    _refused(_sub(["validate", "--file", "a.txt", "b.txt", "--batch", "--heuristics-only"], "", files))


@pytest.mark.parametrize("paths", [["a.txt", "-"], ["-", "a.txt"], ["a.txt", ""], ["a.txt", "   "]])
def test_eb9d_dash_or_blank_among_several(files, paths):
    _refused(_v(paths, _jsonl({"id": "a.txt", "data": DATA_A}), files))


def test_eb9e_several_paths_without_data(files):
    assert _refused(_sub(["validate", "--file", "a.txt", "b.txt", "--heuristics-only"], "", files)) == [EXCLUSIVE]


# --------------------------------------------------------------------- EB10
def test_eb10_concurrency_same_rows_as_serial(files):
    bad = dict(DATA_C, total=999.0)
    stdin = _jsonl({"id": "c.txt", "data": bad}, {"id": "a.txt", "data": DATA_A}, {"id": "b.txt", "data": DATA_B},
                   {"id": "o.txt", "data": DATA_A})
    one = _v(["a.txt", "b.txt", "c.txt"], stdin, files, "--batch-concurrency", "1")
    three = _v(["a.txt", "b.txt", "c.txt"], stdin, files, "--batch-concurrency", "3")
    _no_tb(three)
    assert one.returncode == three.returncode == 3, (three.stdout, three.stderr)
    r1, r3 = _rows(one.stdout), _rows(three.stdout)
    assert [r["id"] for r in r3] == ["a.txt", "b.txt", "c.txt", "o.txt"]
    assert [r["status"] for r in r3] == ["ok", "ok", "needs_review", "error"]
    assert [_strip(r) for r in r3] == [_strip(r) for r in r1]


def test_eb10_concurrency_accepted_with_several_paths(files):
    proc = _v(["a.txt", "b.txt"], _jsonl({"id": "a.txt", "data": DATA_A}, {"id": "b.txt", "data": DATA_B}), files,
              "--batch-concurrency", "2")
    assert proc.returncode == 0, (proc.stdout, proc.stderr)
    assert "Error:" not in proc.stderr


def test_eb10_single_path_concurrency_refusal_text(files):
    proc = _sub(["validate", "--file", "a.txt", "--data", json.dumps(DATA_A), "--batch-concurrency", "2",
                 "--heuristics-only"], "", files)
    assert _refused(proc) == [CONC_REFUSAL]


def test_eb10_refusal_text_shared_with_extract(files):
    ext = _sub(["extract", "--file", "a.txt", "--batch-concurrency", "2"], "", files)
    assert ext.returncode == 2
    assert CONC_REFUSAL in ext.stderr


# --------------------------------------------------------------------- EB11
def test_eb11_single_path_inline_data_unchanged(files):
    proc = _sub(["validate", "--file", "a.txt", "--data", json.dumps(DATA_A), "--heuristics-only"], "", files)
    assert proc.returncode == 0, (proc.stdout, proc.stderr)
    assert "Error:" not in proc.stderr
    obj = json.loads(proc.stdout)  # one JSON document, not JSONL rows
    assert "id" not in obj
    assert obj["status"] == "ok" and obj["data"] == DATA_A


def test_eb11_single_path_stdin_equals_inline(files):
    inline = _sub(["validate", "--file", "a.txt", "--data", json.dumps(DATA_A), "--heuristics-only"], "", files)
    piped = _sub(["validate", "--file", "a.txt", "--data", "-", "--heuristics-only"], json.dumps(DATA_A), files)
    assert piped.returncode == inline.returncode == 0
    assert _strip(json.loads(piped.stdout)) == _strip(json.loads(inline.stdout))


def test_eb11_single_path_stdin_still_takes_a_stored_envelope(files):
    env = {"status": "ok", "data": DATA_B, "flagged_fields": []}
    proc = _sub(["validate", "--file", "b.txt", "--data", "-", "--heuristics-only"], json.dumps(env), files)
    assert proc.returncode == 0, (proc.stdout, proc.stderr)
    obj = json.loads(proc.stdout)
    assert "id" not in obj and obj["data"] == DATA_B


def test_eb11_single_path_bad_data_still_exit_2(files):
    proc = _sub(["validate", "--file", "a.txt", "--data", '{"total": true}', "--heuristics-only"], "", files)
    _no_tb(proc)
    assert proc.returncode == 2
    assert proc.stderr.startswith("Error:") or "Error:" in proc.stderr


def test_eb11_batch_unchanged(files):
    stdin = _jsonl({"id": 1, "text": SOURCE, "data": DATA_A}, {"text": SOURCE_B, "data": dict(DATA_B, total=999.0)},
                   {"id": "x", "text": SOURCE})
    proc = _sub(["validate", "--batch", "--heuristics-only"], stdin, files)
    assert proc.returncode == 3, (proc.stdout, proc.stderr)
    rows = _rows(proc.stdout)
    assert rows[0]["id"] == 1 and rows[0]["status"] == "ok"
    assert "id" not in rows[1] and rows[1]["status"] == "needs_review"
    assert rows[2]["id"] == "x" and rows[2]["status"] == "error"


# --------------------------------------------------------------------- EB12
def _file_help(text: str) -> str:
    lines = text.splitlines()
    start = next(i for i, x in enumerate(lines) if x.strip().startswith("--file"))
    out = [lines[start]]
    for x in lines[start + 1:]:
        if x.strip().startswith("-") or not x.startswith(" " * 6):
            break
        out.append(x)
    return " ".join(" ".join(out).split())


def test_eb12_validate_file_help_names_several_paths():
    proc = _sub(["validate", "--help"])
    assert proc.returncode == 0
    fh = _file_help(proc.stdout)
    assert "several" in fh, fh
    assert "one JSONL row each" in fh, fh
    assert "--data -" in fh, fh


def test_eb12_extract_help_byte_identical():
    proc = _sub(["extract", "--help"])
    assert proc.returncode == 0
    text = proc.stdout.replace("\noptional arguments:\n", "\noptions:\n")
    assert hashlib.sha256(text.encode("utf-8")).hexdigest() == EXTRACT_HELP_SHA256, text


# --------------------------------------------------------------------- EB13
def _paragraphs() -> list[str]:
    return [p for p in README.read_text(encoding="utf-8").split("\n\n") if p.strip()]


def test_eb13_readme_single_paragraph_states_join():
    hits = [p for p in _paragraphs() if "several paths" in p and "--file" in p]
    assert len(hits) == 1, hits
    para = hits[0]
    assert "validate --file" in para and "--data -" in para
    assert '"id"' in para
    assert "no --data row with id" in para
    assert "no --file path for id" in para
    low = para.lower()
    assert "validate takes one" not in low
    assert "`validate` takes one `--file`" not in para
    assert "validate takes one --file" not in low
