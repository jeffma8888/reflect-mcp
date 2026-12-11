"""Black-box behavioral tests for iter-151: ``extract --file a b ...
--batch-concurrency N`` runs the several files on the batch pool instead of
being refused (roadmap #228).

  EB1  3 files at -c 2 -> exit 0, 3 rows, "id" first, argument order
  EB2  rows byte-identical for N in {1, 2, 4} vs no flag (content-keyed stub)
  EB3  exit = worst row (needs_review 1, missing file 3, error row in place)
  EB4  really concurrent (STRUCTURAL: peak in-flight extracts, not wall-clock)
  EB5  pipeline built once at -c 3
  EB6  -c 1 / -c 0 run serially, all rows in order, no refusal
  EB7  --batch / '-' / blank path refusals unchanged at -c 4
  EB8  single path / stdin: new refusal text naming both ways in
  EB9  validate untouched (refusal text, help still "Requires --batch.")
  EB10 extract --help wording for --batch-concurrency
  EB11 README multi-file sentence: claim read and executed
  EB12 real console subprocess (fake SDK on PYTHONPATH, worktree src)

Spec EB4 asks for a wall-clock ratio (<= 0.5x serial). That is ship hazard H2,
so concurrency is measured deterministically instead: a ``threading.Barrier``
inside the stub's extract that only releases when 4 extracts are in flight at
once (a serial run could never pass it), plus a peak in-flight gauge.

"0 model calls" = the content-keyed clients record no call.
Offline: in-process stub clients, a fake ``anthropic`` package and key-free
subprocesses only; no network, no secrets, no commit sha, no line pins.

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
import threading
from pathlib import Path

import pytest

import reflect_mcp.pipeline as pipeline_mod
from reflect_mcp.critic import Critic
from reflect_mcp.generator import Generator
from reflect_mcp.pipeline import ReflectivePipeline
from tests.conftest import CORRECT_EXTRACTION, SOURCE, critique_all

REPO = Path(__file__).resolve().parent.parent
README = REPO / "README.md"

CRIT = critique_all(0.95, 0.9, summary="all good")
NEW_MSG = "Error: --batch-concurrency requires --batch or several --file paths."
OLD_MSG = "Error: --batch-concurrency requires --batch."
SEVERAL_MSG = "Error: several --file paths take no --batch, no '-' and no blank path."
HELP_SENTENCE = (
    "Number of concurrent workers for batch mode (default: 1). "
    "Requires --batch or several --file paths."
)


def _src(num: int) -> str:
    return SOURCE.replace("INV-1001", f"INV-{num:04d}")


def _ext(num: int) -> dict:
    return dict(CORRECT_EXTRACTION, invoice_number=f"INV-{num:04d}")


# Files whose text carries this marker get a deliberately WRONG extraction
# (an invoice number the source never shows) -> heuristics -> needs_review.
REVIEW_MARK = "INV-9999"


class _KeyedClient:
    """Thread-safe LLM client whose reply depends only on the prompt content."""

    def __init__(self, role: str) -> None:
        self.role = role
        self.calls = 0
        self._lk = threading.Lock()

    def complete(self, *, system: str, user: str) -> str:
        with self._lk:
            self.calls += 1
        if self.role == "critic":
            return CRIT
        if REVIEW_MARK in user:
            return json.dumps(_ext(1234))  # not in the source: flagged
        m = re.search(r"INV-(\d{4})", user)
        num = int(m.group(1)) if m else 1001
        return json.dumps(_ext(num))


class _GaugePipe(ReflectivePipeline):
    """Real pipeline that records peak concurrent ``extract`` calls."""

    def __init__(self, gen, crit, barrier: threading.Barrier | None = None) -> None:
        super().__init__(Generator(gen), Critic(crit))
        self._barrier = barrier
        self._glk = threading.Lock()
        self.inflight = 0
        self.peak = 0

    def extract(self, text, *a, **k):
        with self._glk:
            self.inflight += 1
            self.peak = max(self.peak, self.inflight)
        try:
            if self._barrier is not None:
                self._barrier.wait(timeout=20)
            return super().extract(text, *a, **k)
        finally:
            with self._glk:
                self.inflight -= 1


def _pipe(barrier=None):
    g, c = _KeyedClient("generator"), _KeyedClient("critic")
    return _GaugePipe(g, c, barrier), g, c


class _Factory:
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


def _strip_tid(stdout: str) -> list[dict]:
    return [{k: v for k, v in r.items() if k != "trace_id"} for r in _rows(stdout)]


@pytest.fixture
def files(tmp_path, monkeypatch):
    """cwd = tmp_path with a.txt b.txt c.txt d.txt (distinct invoices) + review.txt."""
    monkeypatch.chdir(tmp_path)
    for i, name in enumerate(["a.txt", "b.txt", "c.txt", "d.txt"]):
        (tmp_path / name).write_text(_src(2000 + i), encoding="utf-8")
    (tmp_path / "review.txt").write_text(
        SOURCE.replace("INV-1001", REVIEW_MARK), encoding="utf-8"
    )
    return tmp_path


ABC = ["a.txt", "b.txt", "c.txt"]


# --------------------------------------------------------------------- EB1
def test_eb1_three_files_c2_exit0_rows_in_argument_order(files):
    p, g, c = _pipe()
    rc, out, err = _main(p, ["extract", "--file", *ABC, "--batch-concurrency", "2"])
    assert rc == 0, (out, err)
    assert "Error:" not in err, err
    lines = [ln for ln in out.splitlines() if ln.strip()]
    assert len(lines) == 3, out
    rows = [json.loads(ln) for ln in lines]
    assert [r["id"] for r in rows] == ABC
    assert all(list(r)[0] == "id" for r in rows)
    assert all(r["status"] == "ok" for r in rows), rows
    # Each row really is its own file's extraction (content kept with its id).
    assert [r["data"]["invoice_number"] for r in rows] == ["INV-2000", "INV-2001", "INV-2002"]
    assert g.calls >= 3


def test_eb1_repeated_file_flags_with_c2(files):
    p, _, _ = _pipe()
    rc, out, err = _main(
        p, ["extract", "--file", "a.txt", "--file", "b.txt", "--file", "c.txt", "--batch-concurrency", "2"]
    )
    assert rc == 0, (out, err)
    assert [r["id"] for r in _rows(out)] == ABC


# --------------------------------------------------------------------- EB2
@pytest.fixture
def serial_out(files):
    p, _, _ = _pipe()
    rc, out, err = _main(p, ["extract", "--file", "a.txt", "b.txt", "c.txt", "d.txt", "a.txt"])
    assert rc == 0, (out, err)
    return out


@pytest.mark.parametrize("n", ["1", "2", "4"])
def test_eb2_rows_identical_to_serial(files, serial_out, n):
    p, _, _ = _pipe()
    argv = ["extract", "--file", "a.txt", "b.txt", "c.txt", "d.txt", "a.txt", "--batch-concurrency", n]
    rc, out, err = _main(p, argv)
    assert rc == 0, (out, err)
    # trace_id is a per-run random id, so compare everything else exactly.
    assert _strip_tid(out) == _strip_tid(serial_out)
    if not any("trace_id" in r for r in _rows(out)):
        assert out == serial_out
    else:
        # Byte layout identical once the per-run ids are blanked.
        blank = lambda s: re.sub(r'"trace_id": ?"[^"]*"', '"trace_id":""', s)  # noqa: E731
        assert blank(out) == blank(serial_out)


def test_eb2_serial_rows_are_distinct_non_vacuity(serial_out):
    rows = _rows(serial_out)
    assert [r["id"] for r in rows] == ["a.txt", "b.txt", "c.txt", "d.txt", "a.txt"]
    nums = [r["data"]["invoice_number"] for r in rows]
    assert len(set(nums)) == 4  # rows differ, so an order swap would be visible


# --------------------------------------------------------------------- EB3
def test_eb3_needs_review_row_exit_1(files):
    p, _, _ = _pipe()
    rc, out, err = _main(p, ["extract", "--file", "a.txt", "review.txt", "c.txt", "--batch-concurrency", "2"])
    rows = _rows(out)
    assert [r["id"] for r in rows] == ["a.txt", "review.txt", "c.txt"]
    assert [r["status"] for r in rows] == ["ok", "needs_review", "ok"], rows
    assert rc == 1, err


def test_eb3_needs_review_exit_matches_serial(files):
    argv = ["extract", "--file", "a.txt", "review.txt", "c.txt"]
    p1, _, _ = _pipe()
    rc_serial, out_serial, _ = _main(p1, argv)
    p2, _, _ = _pipe()
    rc_pool, out_pool, _ = _main(p2, [*argv, "--batch-concurrency", "2"])
    assert rc_serial == rc_pool == 1
    assert _strip_tid(out_serial) == _strip_tid(out_pool)


def test_eb3_missing_path_exit_3_error_row_in_place(files):
    p, g, _ = _pipe()
    rc, out, err = _main(
        p, ["extract", "--file", "a.txt", "nope.txt", "review.txt", "c.txt", "--batch-concurrency", "2"]
    )
    rows = _rows(out)
    assert [r["id"] for r in rows] == ["a.txt", "nope.txt", "review.txt", "c.txt"]
    assert rows[1] == {"id": "nope.txt", "status": "error", "error_message": "file not found: nope.txt"}
    assert list(rows[1])[0] == "id"
    assert rows[0]["status"] == "ok" and rows[3]["status"] == "ok"
    assert rows[2]["status"] == "needs_review"
    assert rc == 3, err
    assert "Traceback" not in err


# --------------------------------------------------------------------- EB4
EIGHT = [f"f{i}.txt" for i in range(8)]


@pytest.fixture
def eight(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    for i, name in enumerate(EIGHT):
        (tmp_path / name).write_text(_src(3000 + i), encoding="utf-8")
    return tmp_path


def test_eb4_c4_reaches_four_concurrent_extracts(eight):
    # A 4-party barrier only releases when 4 extracts are in flight at once;
    # a serial run would break it (timeout -> error rows, peak 1).
    barrier = threading.Barrier(4)
    p, _, _ = _pipe(barrier)
    rc, out, err = _main(p, ["extract", "--file", *EIGHT, "--batch-concurrency", "4"])
    assert not barrier.broken, "fewer than 4 extracts ever ran concurrently"
    rows = _rows(out)
    assert [r["id"] for r in rows] == EIGHT
    assert all(r["status"] == "ok" for r in rows), rows
    assert [r["data"]["invoice_number"] for r in rows] == [f"INV-{3000 + i}" for i in range(8)]
    assert rc == 0, err
    assert p.peak == 4  # bounded by N: never more workers than asked for


def test_eb4_serial_control_peak_is_one(eight):
    p, _, _ = _pipe()
    rc, out, _ = _main(p, ["extract", "--file", *EIGHT])
    assert rc == 0
    assert [r["id"] for r in _rows(out)] == EIGHT
    assert p.peak == 1


@pytest.mark.parametrize("n", [2, 3])
def test_eb4_peak_never_exceeds_n(eight, n):
    barrier = threading.Barrier(n)
    p, _, _ = _pipe(barrier)
    rc, out, _ = _main(p, ["extract", "--file", *EIGHT[: 2 * n], "--batch-concurrency", str(n)])
    assert not barrier.broken
    assert rc == 0
    assert [r["id"] for r in _rows(out)] == EIGHT[: 2 * n]
    assert p.peak == n


# --------------------------------------------------------------------- EB5
def test_eb5_pipeline_built_once_at_c3(files):
    p, g, _ = _pipe()
    fac = _Factory(p)
    rc, out, err = _run(
        ["extract", "--file", "a.txt", "b.txt", "c.txt", "d.txt", "--batch-concurrency", "3"],
        factory=fac,
    )
    assert rc == 0, err
    assert len(_rows(out)) == 4
    assert fac.calls == 1


def test_eb5_build_failure_single_envelope_exit_3(files):
    def _boom(*a, **k):
        raise RuntimeError("no provider SDK installed")

    rc, out, err = _run(["extract", "--file", *ABC, "--batch-concurrency", "3"], factory=_boom)
    lines = [ln for ln in out.splitlines() if ln.strip()]
    assert rc == 3, (out, err)
    assert len(lines) == 1, out
    assert json.loads(lines[0])["status"] == "error"
    assert "Traceback" not in err


# --------------------------------------------------------------------- EB6
@pytest.mark.parametrize("n", ["1", "0"])
def test_eb6_c1_c0_run_serially_in_order(files, n):
    p, _, _ = _pipe()
    rc, out, err = _main(p, ["extract", "--file", "a.txt", "b.txt", "c.txt", "d.txt", "--batch-concurrency", n])
    assert rc == 0, err
    assert "Error:" not in err
    assert [r["id"] for r in _rows(out)] == ["a.txt", "b.txt", "c.txt", "d.txt"]
    assert p.peak == 1


# --------------------------------------------------------------------- EB7
def _assert_refusal(rc, out, err, g, c) -> str:
    assert rc == 2, (rc, out, err)
    assert out == ""
    errs = [ln for ln in err.splitlines() if ln.startswith("Error:")]
    assert len(errs) == 1, err
    assert "Traceback" not in err
    assert g.calls == 0 and c.calls == 0, "refusal made a model call"
    return errs[0]


@pytest.mark.parametrize(
    "argv",
    [
        ["extract", "--file", "a.txt", "b.txt", "--batch", "--batch-concurrency", "4"],
        ["extract", "--file", "a.txt", "-", "--batch-concurrency", "4"],
        ["extract", "--file", "a.txt", "", "--batch-concurrency", "4"],
    ],
    ids=["batch", "dash", "blank"],
)
def test_eb7_several_path_refusals_unchanged(files, argv):
    p, g, c = _pipe()
    rc, out, err = _main(p, argv, SOURCE)
    assert _assert_refusal(rc, out, err, g, c) == SEVERAL_MSG


# --------------------------------------------------------------------- EB8
@pytest.mark.parametrize(
    "argv,stdin",
    [
        (["extract", "--file", "a.txt", "--batch-concurrency", "4"], ""),
        (["extract", "--batch-concurrency", "2"], SOURCE),
    ],
    ids=["single-path", "stdin"],
)
def test_eb8_single_path_or_stdin_refused_with_new_text(files, argv, stdin):
    p, g, c = _pipe()
    rc, out, err = _main(p, argv, stdin)
    line = _assert_refusal(rc, out, err, g, c)
    assert line == NEW_MSG


# --------------------------------------------------------------------- EB9
def test_eb9_validate_refusal_text_unchanged(files):
    p, g, c = _pipe()
    rc, out, err = _main(
        p, ["validate", "--file", "a.txt", "--data", "{}", "--batch-concurrency", "2"]
    )
    assert _assert_refusal(rc, out, err, g, c) == NEW_MSG  # iter 155 #238: validate shares extract's -c refusal


def _help(verb: str) -> str:
    r = _sub([verb, "--help"])
    assert r.returncode == 0, r.stderr[-2000:]
    return r.stdout


def _flag_help(text: str, flag: str = "--batch-concurrency") -> str:
    """Flattened help text of one option in the options section."""
    lines = text.splitlines()
    starts = [i for i, ln in enumerate(lines) if ln.lstrip().startswith(flag + " ")
              and not ln.lstrip().startswith("[")]
    assert len(starts) == 1, text
    i = starts[0]
    first = lines[i].strip()[len(flag):].split(None, 1)  # metavar [+ inline help]
    chunk = [first[1]] if len(first) > 1 else []
    for ln in lines[i + 1:]:
        if not ln.strip() or ln.lstrip().startswith("-"):
            break
        chunk.append(ln.strip())
    return " ".join(" ".join(chunk).split())


def test_eb9_validate_help_still_requires_batch_only():
    text = _help("validate")
    desc = _flag_help(text)
    # iter 155 #238: validate --file takes several paths, so its -c gate names them too.
    assert desc.endswith("Requires --batch or several --file paths."), desc


# --------------------------------------------------------------------- EB10
def test_eb10_extract_help_names_both_ways_in():
    text = _help("extract")
    flat = " ".join(text.split())
    assert HELP_SENTENCE in flat, flat
    desc = _flag_help(text)
    assert "several --file paths" in desc, desc
    assert not desc.endswith("Requires --batch."), desc


def test_eb10_extract_help_wording_appears_once():
    flat = " ".join(_help("extract").split())
    assert flat.count("Requires --batch or several --file paths.") == 1
    assert "Requires --batch." not in flat


# --------------------------------------------------------------------- EB11
def _multi_file_sentence() -> str:
    paras = [p for p in README.read_text(encoding="utf-8").split("\n\n")
             if "several paths" in p and "--file" in p]
    assert len(paras) == 1, "README needs exactly one paragraph about several --file paths"
    return " ".join(paras[0].replace("`", "").split())


def test_eb11_readme_sentence_names_concurrency_and_order():
    s = _multi_file_sentence()
    m = re.search(r"--batch-concurrency N[^.;)]*", s)
    assert m, s
    clause = m.group(0).lower()
    assert "concurrent" in clause, clause
    assert "order" in clause, clause


def test_eb11_readme_claim_executed(eight):
    s = _multi_file_sentence()
    assert "--batch-concurrency N" in s
    barrier = threading.Barrier(4)
    p, _, _ = _pipe(barrier)
    rc, out, _ = _main(p, ["extract", "--file", *EIGHT, "--batch-concurrency", "4"])
    assert not barrier.broken  # "runs those files concurrently"
    assert [r["id"] for r in _rows(out)] == EIGHT  # "rows still in argument order"
    assert rc == 0


# --------------------------------------------------------------------- EB12
GEN_MODEL = "gen-model-151"
CRIT_MODEL = "crit-model-151"

FAKE_SDK = f'''
import json, re, types

GEN = {GEN_MODEL!r}
CRIT = {CRIT!r}
BASE = {json.dumps(CORRECT_EXTRACTION)!r}


class _Messages:
    def create(self, **kwargs):
        model = kwargs.get("model")
        if model == GEN:
            blob = json.dumps(kwargs.get("messages", ""), default=str)
            data = json.loads(BASE)
            if {REVIEW_MARK!r} in blob:
                data["invoice_number"] = "INV-1234"
            else:
                m = re.search(r"INV-(\\d{{4}})", blob)
                if m:
                    data["invoice_number"] = "INV-" + m.group(1)
            text = json.dumps(data)
        else:
            text = CRIT
        block = types.SimpleNamespace(text=text, type="text")
        return types.SimpleNamespace(content=[block], stop_reason="end_turn")


class Anthropic:
    def __init__(self, *args, **kwargs):
        self.messages = _Messages()
'''


def _sub(args: list[str], stdin: str = "", cwd: Path | None = None, extra_path: str = "",
         env_extra: dict | None = None) -> subprocess.CompletedProcess:
    env = {k: v for k, v in os.environ.items() if not k.endswith("_API_KEY")}
    for k in ("REFLECT_FIELD_THRESHOLD", "REFLECT_OVERALL_THRESHOLD", "REFLECT_PROVIDER"):
        env.pop(k, None)
    parts = [p for p in (extra_path, str(REPO / "src"), env.get("PYTHONPATH", "")) if p]
    env["PYTHONPATH"] = os.pathsep.join(parts)
    env["COLUMNS"] = "80"
    env.update(env_extra or {})
    return subprocess.run(
        [sys.executable, "-m", "reflect_mcp", *args],
        input=stdin, capture_output=True, text=True, env=env,
        cwd=str(cwd or REPO), timeout=120,
    )


@pytest.fixture
def sdk_dir(tmp_path):
    d = tmp_path / "fakesdk" / "anthropic"
    d.mkdir(parents=True)
    (d / "__init__.py").write_text(FAKE_SDK, encoding="utf-8")
    return str(tmp_path / "fakesdk")


def _console(files, sdk_dir, argv):
    return _sub(
        argv, cwd=files, extra_path=sdk_dir,
        env_extra={
            "REFLECT_GENERATOR_MODEL": GEN_MODEL,
            "REFLECT_CRITIC_MODEL": CRIT_MODEL,
            "ANTHROPIC_API_KEY": "placeholder-not-a-secret",
        },
    )


def test_eb12_console_two_files_c2_ok(files, sdk_dir):
    r = _console(files, sdk_dir, ["extract", "--file", "a.txt", "b.txt", "--batch-concurrency", "2"])
    assert "requires --batch" not in r.stderr, r.stderr[-2000:]
    assert "Traceback" not in r.stderr, r.stderr[-2000:]
    rows = _rows(r.stdout)
    assert [x["id"] for x in rows] == ["a.txt", "b.txt"], (r.stdout, r.stderr[-2000:])
    assert [x["status"] for x in rows] == ["ok", "ok"], rows
    assert r.returncode == 0


def test_eb12_console_worst_row_exit(files, sdk_dir):
    r = _console(files, sdk_dir, ["extract", "--file", "a.txt", "review.txt", "--batch-concurrency", "2"])
    assert "requires --batch" not in r.stderr, r.stderr[-2000:]
    assert "Traceback" not in r.stderr, r.stderr[-2000:]
    rows = _rows(r.stdout)
    assert [x["id"] for x in rows] == ["a.txt", "review.txt"], (r.stdout, r.stderr[-2000:])
    assert [x["status"] for x in rows] == ["ok", "needs_review"], rows
    assert r.returncode == 1


def test_eb12_console_single_path_refusal_text(files, sdk_dir):
    r = _console(files, sdk_dir, ["extract", "--file", "a.txt", "--batch-concurrency", "2"])
    assert r.returncode == 2
    assert r.stdout == ""
    errs = [ln for ln in r.stderr.splitlines() if ln.startswith("Error:")]
    assert errs == [NEW_MSG], r.stderr[-2000:]
