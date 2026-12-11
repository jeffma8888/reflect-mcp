"""Black-box behavioral tests for iter-124: `--batch` workers share one pipeline.

Covers Expected Behaviors 1-10 from the iter-124 spec:
  1  extract --batch -c N (N in 1,2,4,8): build_default_pipeline x1, build_client
     x2 (generator + critic)
  2  validate --batch -c N: build_default_pipeline x1, build_client == the N=1 calls
     (one critic build)
  3  a fake pipeline recording (id(self), thread ident) at -c 4 over 16 lines:
     >= 2 thread idents, exactly 1 pipeline id
  4  stdout bytes + worst-severity exit code identical across N in {1, 4}
  5  a factory that raises "late" on any later call: called once, all rows ok, rc 0
  6  an up-front build failure: one error line, exit 3, N in {1, 4}, both verbs
  7  a per-line failure in the shared pipeline: that row is an error row carrying
     id + trace_id, the other rows are ok, N=4
  8  README batch paragraph: shared pipeline, one client per role; old phrases gone
  9  cli.py: no threading.local / "not shared across threads"; docstring names the
     shared pipeline; fewer than 306 lines
 10  make eval exits 0 (stdout identity vs HEAD was checked out-of-suite)

Offline: `reflect_mcp.providers.build_client` is replaced by a recording stub
that returns canned stub LLM clients, and/or `reflect_mcp.pipeline.
build_default_pipeline` is wrapped by a counting spy or replaced by a fake
factory. No network, no secrets. Counts are asserted through these seams; no
wall-clock bound is asserted (the per-call sleep in EB3 only widens overlap).

Isolation contract: written from the spec, README, existing tests and the
product's own runtime behaviour only. No implementation source was read.
"""

from __future__ import annotations

import io
import json
import re
import subprocess
import threading
import time
from pathlib import Path
from unittest.mock import patch

import pytest

import reflect_mcp.pipeline as pipeline_mod
from reflect_mcp import providers
from reflect_mcp.schema import ExtractionResult

REPO_ROOT = Path(__file__).resolve().parent.parent
CLI_PATH = REPO_ROOT / "src" / "reflect_mcp" / "cli.py"
README = REPO_ROOT / "README.md"

VERBS = ["run_extract", "run_validate"]

TEXT = "Invoice INV-1\nVendor: Acme\nDate: 2024-01-05\nTotal: 10.00 USD\n"
DATA = {
    "invoice_number": "INV-1",
    "vendor_name": "Acme",
    "invoice_date": "2024-01-05",
    "total": 10.0,
    "currency": "USD",
}


def _critique() -> str:
    verdicts = [
        {"field": f, "confidence": 0.99, "grounded": True, "rationale": "matches source"}
        for f in DATA
    ]
    return json.dumps({"field_verdicts": verdicts, "overall_confidence": 0.99, "summary": "ok"})


# ---------------------------------------------------------------------------
# Fakes
# ---------------------------------------------------------------------------

class _StubClient:
    """Thread-safe always-same-reply client; raises when the prompt holds BOOM."""

    def __init__(self, role: str) -> None:
        self.role = role

    def complete(self, *, system: str, user: str) -> str:
        if "BOOM" in user:
            raise RuntimeError(f"stub {self.role} boom")
        return json.dumps(DATA) if self.role == "generator" else _critique()


class _RecordingBuildClient:
    """Stand-in for `providers.build_client(role)` that records every role."""

    def __init__(self) -> None:
        self.roles: list[str] = []
        self._lock = threading.Lock()

    def __call__(self, role, *args, **kwargs):
        with self._lock:
            self.roles.append(role)
        return _StubClient(role)


class _Spy:
    """Counting wrapper around the real `build_default_pipeline`."""

    def __init__(self, real) -> None:
        self.real = real
        self.calls = 0
        self._lock = threading.Lock()

    def __call__(self, *args, **kwargs):
        with self._lock:
            self.calls += 1
        return self.real(*args, **kwargs)


def _result(status: str, text: str) -> ExtractionResult:
    return ExtractionResult(
        status=status,
        data={},
        field_confidence={},
        overall_confidence=0.9 if status == "ok" else 0.3,
        flagged_fields=[],
        critic_summary=f"summary:{text}",
        trace_id=f"trace:{text}",
        notes="",
    )


class _ThreadRecordingPipeline:
    """Fake pipeline recording (id(self), thread ident) on every call."""

    def __init__(self, sleep: float = 0.0) -> None:
        self.sleep = sleep
        self.seen: list[tuple[int, int]] = []
        self._lock = threading.Lock()

    def _go(self, text):
        with self._lock:
            self.seen.append((id(self), threading.get_ident()))
        if self.sleep:
            time.sleep(self.sleep)  # widen overlap; never asserted on
        if "review" in text:
            return _result("needs_review", text)
        return _result("ok", text)

    def extract(self, text, *a, **k):
        return self._go(text)

    def validate(self, text, *a, **k):
        return self._go(text)


def _run(func_name: str, args: list[str], stdin: str = "", factory=None, build_client=None):
    """Run a cli entry point in-process; return (code, stdout, stderr)."""
    import reflect_mcp.cli as cli

    func = getattr(cli, func_name)
    out, err = io.StringIO(), io.StringIO()
    patches = [patch("sys.stdin", io.StringIO(stdin)), patch("sys.stdout", out), patch("sys.stderr", err)]
    if factory is not None:
        patches.append(patch.object(pipeline_mod, "build_default_pipeline", factory))
    if build_client is not None:
        patches.append(patch.object(providers, "build_client", build_client))
    for p in patches:
        p.start()
    try:
        code = func(args)
    finally:
        for p in reversed(patches):
            p.stop()
    return code, out.getvalue(), err.getvalue()


def _lines(stdout: str) -> list[str]:
    return [ln for ln in stdout.split("\n") if ln != ""]


def _jsonl(records) -> str:
    return "".join(json.dumps(r) + "\n" for r in records)


def _records(verb: str, n: int, boom_at: int | None = None) -> list[dict]:
    recs = []
    for i in range(n):
        text = TEXT + f"Ref: R{i}\n" + ("BOOM\n" if i == boom_at else "")
        rec = {"id": i, "text": text}
        if verb == "run_validate":
            rec["data"] = DATA
        recs.append(rec)
    return recs


def _batch_args(n: int, f: Path) -> list[str]:
    return ["--file", str(f), "--batch", "--batch-concurrency", str(n)]


def _write(tmp_path: Path, recs) -> Path:
    f = tmp_path / "in.jsonl"
    f.write_text(_jsonl(recs), encoding="utf-8")
    return f


# ---------------------------------------------------------------------------
# EB-1 / EB-2: one pipeline (and one client per role) per run
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("n", [1, 2, 4, 8])
def test_eb1_extract_builds_one_pipeline_two_clients(n, tmp_path):
    f = _write(tmp_path, _records("run_extract", 32))
    spy = _Spy(pipeline_mod.build_default_pipeline)
    bc = _RecordingBuildClient()
    code, out, _ = _run("run_extract", _batch_args(n, f), factory=spy, build_client=bc)
    rows = [json.loads(x) for x in _lines(out)]
    assert len(rows) == 32, out[:500]
    assert [r["id"] for r in rows] == list(range(32))
    assert all(r["status"] != "error" for r in rows), rows[:2]
    assert spy.calls == 1, f"build_default_pipeline called {spy.calls}x at -c {n}"
    assert len(bc.roles) == 2, bc.roles
    assert sorted(bc.roles) == ["critic", "generator"], bc.roles
    assert code in (0, 1)


@pytest.mark.parametrize("n", [1, 2, 4, 8])
def test_eb2_validate_builds_one_pipeline_same_clients_as_n1(n, tmp_path):
    f = _write(tmp_path, _records("run_validate", 32))
    spy1, bc1 = _Spy(pipeline_mod.build_default_pipeline), _RecordingBuildClient()
    _run("run_validate", _batch_args(1, f), factory=spy1, build_client=bc1)
    spy = _Spy(pipeline_mod.build_default_pipeline)
    bc = _RecordingBuildClient()
    code, out, _ = _run("run_validate", _batch_args(n, f), factory=spy, build_client=bc)
    rows = [json.loads(x) for x in _lines(out)]
    assert len(rows) == 32, out[:500]
    assert [r["id"] for r in rows] == list(range(32))
    assert all(r["status"] != "error" for r in rows), rows[:2]
    assert spy.calls == 1, f"build_default_pipeline called {spy.calls}x at -c {n}"
    assert bc1.roles == ["critic"], bc1.roles
    assert bc.roles == bc1.roles == ["critic"], bc.roles
    assert code in (0, 1)


# ---------------------------------------------------------------------------
# EB-3: shared across threads
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("verb", VERBS)
def test_eb3_one_pipeline_many_threads(verb, tmp_path):
    f = _write(tmp_path, _records(verb, 16))
    built: list[_ThreadRecordingPipeline] = []
    lock = threading.Lock()

    def factory(*a, **k):
        p = _ThreadRecordingPipeline(sleep=0.02)
        with lock:
            built.append(p)
        return p

    code, out, _ = _run(verb, _batch_args(4, f), factory=factory)
    assert len(_lines(out)) == 16, out
    seen = [s for p in built for s in p.seen]
    assert len(seen) == 16, seen
    assert len(built) == 1, f"{len(built)} pipelines built at -c 4"
    assert len({pid for pid, _ in seen}) == 1, seen
    assert len({tid for _, tid in seen}) >= 2, "batch did not run on >=2 worker threads"
    assert code == 0


# ---------------------------------------------------------------------------
# EB-4: output unchanged across N
# ---------------------------------------------------------------------------

def _mixed_records(verb: str, kind: str) -> list[dict]:
    recs = []
    for i in range(32):
        text = f"doc {i}"
        if kind == "review" and i % 7 == 3:
            text = f"please review {i}"
        rec: dict = {"id": i, "text": text}
        if verb == "run_validate":
            rec["data"] = DATA
        recs.append(rec)
    if kind == "error":
        recs[5] = {"id": 5}  # missing text -> error row
    return recs


@pytest.mark.parametrize("kind,expected_code", [("ok", 0), ("review", 1), ("error", 3)])
@pytest.mark.parametrize("verb", VERBS)
def test_eb4_stdout_and_exit_identical_across_n(verb, kind, expected_code, tmp_path):
    f = _write(tmp_path, _mixed_records(verb, kind))
    results = {}
    for n in (1, 4):
        results[n] = _run(verb, _batch_args(n, f), factory=lambda *a, **k: _ThreadRecordingPipeline())
    (c1, o1, _), (c4, o4, _) = results[1], results[4]
    assert o1 == o4, "stdout bytes differ between -c 1 and -c 4"
    assert c1 == c4 == expected_code, (c1, c4)
    rows = _lines(o1)
    assert len(rows) == 32
    for i, line in enumerate(rows):
        obj = json.loads(line)
        assert next(iter(obj)) == "id", line
        assert obj["id"] == i


def test_eb4_real_pipeline_rows_identical_across_n(tmp_path):
    """Real pipeline over stub clients: rows match across N except per-run trace_id."""
    f = _write(tmp_path, _records("run_extract", 32))

    def strip(out):
        rows = [json.loads(x) for x in _lines(out)]
        for r in rows:
            r.pop("trace_id", None)
        return rows

    c1, o1, _ = _run("run_extract", _batch_args(1, f), build_client=_RecordingBuildClient())
    c4, o4, _ = _run("run_extract", _batch_args(4, f), build_client=_RecordingBuildClient())
    assert c1 == c4
    assert strip(o1) == strip(o4)
    assert [r["id"] for r in strip(o4)] == list(range(32))


# ---------------------------------------------------------------------------
# EB-5: late build failure is gone
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("verb", VERBS)
def test_eb5_factory_called_once_late_failure_unreachable(verb, tmp_path):
    f = _write(tmp_path, _records(verb, 6))
    calls = []
    lock = threading.Lock()
    fake = _ThreadRecordingPipeline(sleep=0.01)

    def factory(*a, **k):
        with lock:
            calls.append(1)
            first = len(calls) == 1
        if not first:
            raise RuntimeError("late")
        return fake

    code, out, _ = _run(verb, _batch_args(3, f), factory=factory)
    rows = [json.loads(x) for x in _lines(out)]
    assert len(calls) == 1, f"factory called {len(calls)}x"
    assert [r["id"] for r in rows] == list(range(6))
    assert all(r["status"] == "ok" for r in rows), rows
    assert not any(r.get("error_message") == "late" for r in rows)
    assert code == 0


# ---------------------------------------------------------------------------
# EB-6: up-front build failure unchanged
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("n", [1, 4])
@pytest.mark.parametrize("verb", VERBS)
def test_eb6_upfront_build_failure_single_error_line(verb, n, tmp_path):
    f = _write(tmp_path, _records(verb, 6))

    def factory(*a, **k):
        raise RuntimeError("upfront build failed")

    code, out, _ = _run(verb, _batch_args(n, f), factory=factory)
    rows = _lines(out)
    assert len(rows) == 1, out
    obj = json.loads(rows[0])
    assert obj["status"] == "error"
    assert isinstance(obj.get("error_message"), str) and obj["error_message"]
    assert code == 3


# ---------------------------------------------------------------------------
# EB-7: per-line failure unchanged
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("verb", VERBS)
def test_eb7_per_line_failure_is_its_own_error_row(verb, tmp_path):
    f = _write(tmp_path, _records(verb, 8, boom_at=3))
    spy = _Spy(pipeline_mod.build_default_pipeline)
    code, out, _ = _run(verb, _batch_args(4, f), factory=spy, build_client=_RecordingBuildClient())
    rows = [json.loads(x) for x in _lines(out)]
    assert [r["id"] for r in rows] == list(range(8))
    bad = rows[3]
    assert bad["status"] == "error", bad
    assert next(iter(bad)) == "id"
    assert isinstance(bad.get("trace_id"), str) and bad["trace_id"], bad
    assert isinstance(bad.get("error_message"), str) and bad["error_message"]
    others = [r for r in rows if r["id"] != 3]
    assert all(r["status"] == "ok" for r in others), [r["status"] for r in others]
    assert spy.calls == 1
    assert code == 3


# ---------------------------------------------------------------------------
# EB-8: README
# ---------------------------------------------------------------------------

def _batch_paragraph() -> str:
    text = README.read_text(encoding="utf-8")
    paras = [p for p in text.split("\n\n") if p.lstrip().startswith("**Batch mode**")]
    assert len(paras) == 1, "README batch-mode paragraph not found exactly once"
    return paras[0]


def test_eb8_readme_batch_paragraph_says_shared_pipeline():
    para = _batch_paragraph()
    assert "builds its own pipeline" not in para
    assert "never shared across threads" not in para
    assert re.search(r"all workers share the single pipeline built up front", para), para
    assert re.search(r"one provider client per role", para), para
    # untouched neighbouring sentences
    assert "Output order is always preserved." in para
    assert "Concurrent mode keeps at most 2N lines in flight" in para
    assert "yields a single `status:\"error\"` line and exit 3 at any `--batch-concurrency`" in para


def test_eb8_readme_whole_file_drops_old_claims():
    text = README.read_text(encoding="utf-8")
    assert "builds its own pipeline" not in text
    assert "never shared across threads" not in text


# ---------------------------------------------------------------------------
# EB-9: cli.py docs and footprint
# ---------------------------------------------------------------------------

def test_eb9_cli_drops_thread_local_wording():
    src = CLI_PATH.read_text(encoding="utf-8")
    assert "threading.local" not in src
    assert "not shared across threads" not in src


def test_eb9_cli_fewer_than_306_lines():
    n = len(CLI_PATH.read_text(encoding="utf-8").splitlines())
    assert n < 306, n


def test_eb9_run_jsonl_batch_docstring_names_shared_pipeline():
    import reflect_mcp.cli as cli

    doc = (getattr(cli, "_run_jsonl_batch").__doc__ or "").lower()
    assert "shared" in doc or "share" in doc, doc
    assert "pipeline" in doc and "worker" in doc, doc


def test_eb9_line_count_pins_agree_with_cli():
    n = len(CLI_PATH.read_text(encoding="utf-8").splitlines())
    tests = REPO_ROOT / "tests"
    for name in ("test_iter68_behavior.py", "test_iter96_behavior.py", "test_iter97_behavior.py"):
        m = re.search(r"^HEAD_CLI_LINES = (\d+)", (tests / name).read_text(encoding="utf-8"), re.M)
        assert m and int(m.group(1)) == n, (name, m and m.group(1), n)
    t68 = (tests / "test_iter68_behavior.py").read_text(encoding="utf-8")
    assert "iter 124: 306 -> 279 for sharing one batch pipeline across workers" in t68
    assert "iter 145: 279 -> 281 for the batch" in t68  # iter 146: the chain was extended, not rewritten
    assert "iter 146: 281 -> 304 for multi-file" in t68 and "iter 152: 304 -> 288 for one single" in t68  # iter 152: extended
    assert f"iter 155 #238: 288 -> {n} for the validate several-path join" in t68  # iter 155 #238: chain extended
    assert "iter 81" in t68
    t79 = (tests / "test_iter79_behavior.py").read_text(encoding="utf-8")
    assert f"assert len(lines) == {n}" in t79
    assert "assert len(lines) == 306" not in t79


# ---------------------------------------------------------------------------
# EB-10: make eval still exits 0
# ---------------------------------------------------------------------------

def test_eb10_make_eval_exits_zero():
    proc = subprocess.run(["make", "eval"], cwd=REPO_ROOT, capture_output=True, text=True, timeout=300)
    assert proc.returncode == 0, proc.stdout[-2000:] + proc.stderr[-2000:]
    assert proc.stdout.strip()
