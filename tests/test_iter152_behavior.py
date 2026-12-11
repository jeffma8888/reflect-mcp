"""Black-box behavioral tests for iter-152: one single-document run path in
the CLI (roadmap #226 widened). Behaviour must stay byte-identical; cli.py
shrinks below 291 lines.

  EB1  extract: empty / whitespace-only file / blank stdin -> rc 2, exact
       stderr, empty stdout, 0 pipeline builds (+ one subprocess arm)
  EB2  validate: blank file + valid --data -> rc 2, exact stderr, 0 builds
  EB3  validate check order: blank beats bad JSON; bad JSON; schema error
  EB4  missing file (both verbs), closed fd 0 (subprocess)
  EB5  extract ok -> 0, needs_review -> 1, stdout == indent=2 dump, text intact
  EB6  validate ok -> 0, needs_review -> 1, generator_enabled=False, data parsed
  EB7  build raises / run raises -> rc 3, one error envelope (+ salvage keys)
  EB8  --field-threshold / --overall-threshold / --heuristics-only plumbing
  EB9  structural guard on the deletion (spec-prescribed white-box checks)
  EB10 batch / multi-file paths still produce rows (smoke; full coverage
       lives in the iter 57/124/145/146/151 suites)
  EB11 eval stdout still reports 91.4% and exits 0

Offline: every pipeline build is monkeypatched with a recording stub; the
subprocess arms only exercise refusals that happen before any build. No API
key, no network, no wall-clock bound, no commit sha, no line-number locator.

Isolation contract: written from the spec (pm.md), README, existing tests and
the product's own runtime behaviour only. No implementation source, engineer
or reviewer notes, or diff was read. EB9 reads cli.py by path only for the
structural counts the spec itself prescribes.
"""

from __future__ import annotations

import inspect
import io
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

import reflect_mcp.cli as cli
import reflect_mcp.pipeline as pipeline_mod
from reflect_mcp.critic import CriticError
from reflect_mcp.gate import GateConfig
from reflect_mcp.schema import ExtractionResult, InvoiceData

REPO = Path(__file__).resolve().parent.parent
CLI_PY = REPO / "src" / "reflect_mcp" / "cli.py"
TIMEOUT = 120

EMPTY_MSG = "Error: input is empty.\n"
DOC = "Acme Corp\nInvoice INV-1\nTotal 108.50\n"
GOOD = {"vendor_name": "Acme Corp", "invoice_number": "INV-1", "total": 108.5}
GOOD_DATA = json.dumps(GOOD)
BLANKS = {"empty": "", "whitespace": "  \n\t\n"}


# ---------------------------------------------------------------- helpers
def _result(status: str, tag: str = "x") -> ExtractionResult:
    return ExtractionResult(
        status=status,
        data={"vendor_name": "Acme Corp"},
        field_confidence={"vendor_name": 0.9},
        overall_confidence=0.9 if status == "ok" else 0.3,
        flagged_fields=[],
        critic_summary=f"summary:{tag}",
        trace_id=f"trace:{tag}",
        notes="",
    )


class FakePipe:
    def __init__(self, status: str = "ok", raise_exc: BaseException | None = None):
        self.status = status
        self.raise_exc = raise_exc
        self.extract_calls: list[str] = []
        self.validate_calls: list[tuple[str, object]] = []

    def extract(self, text, *a, **k):
        self.extract_calls.append(text)
        if self.raise_exc is not None:
            raise self.raise_exc
        return _result(self.status, "ext")

    def validate(self, text, data, *a, **k):
        self.validate_calls.append((text, data))
        if self.raise_exc is not None:
            raise self.raise_exc
        return _result(self.status, "val")


class Builder:
    """Recording stand-in for ``build_default_pipeline``."""

    def __init__(self, pipe: FakePipe | None = None, raise_exc: BaseException | None = None):
        self.pipe = pipe or FakePipe()
        self.raise_exc = raise_exc
        self.calls: list[dict] = []

    def __call__(self, *a, **k):
        self.calls.append(dict(k))
        if self.raise_exc is not None:
            raise self.raise_exc
        return self.pipe


@pytest.fixture()
def build(monkeypatch):
    holder = {}

    def _install(b: Builder) -> Builder:
        monkeypatch.setattr(pipeline_mod, "build_default_pipeline", b)
        if hasattr(cli, "build_default_pipeline"):
            monkeypatch.setattr(cli, "build_default_pipeline", b)
        holder["b"] = b
        return b

    _install(Builder())
    holder["install"] = _install
    return holder


def _run(fn: str, argv: list[str], stdin: str = ""):
    out, err = io.StringIO(), io.StringIO()
    old = sys.stdin, sys.stdout, sys.stderr
    sys.stdin, sys.stdout, sys.stderr = io.StringIO(stdin), out, err
    try:
        rc = getattr(cli, fn)(argv)
    finally:
        sys.stdin, sys.stdout, sys.stderr = old
    return rc, out.getvalue(), err.getvalue()


def _write(tmp_path: Path, text: str, name: str = "doc.txt") -> str:
    p = tmp_path / name
    p.write_text(text, encoding="utf-8")
    return str(p)


def _env() -> dict[str, str]:
    env = {
        k: v
        for k, v in os.environ.items()
        if not (k.startswith("REFLECT_") or k.endswith("_API_KEY") or k.endswith("_BASE_URL"))
    }
    src = str(REPO / "src")
    env["PYTHONPATH"] = src + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    return env


def _sub(args: list[str], stdin: bytes | None = b"", preexec=None):
    kw = dict(capture_output=True, env=_env(), timeout=TIMEOUT, cwd=str(REPO))
    if preexec is not None:
        kw["preexec_fn"] = preexec
    else:
        kw["input"] = stdin
    p = subprocess.run([sys.executable, "-m", "reflect_mcp", *args], **kw)
    return p.returncode, p.stdout.decode("utf-8", "replace"), p.stderr.decode("utf-8", "replace")


# ---------------------------------------------------------------- EB1
@pytest.mark.parametrize("kind", sorted(BLANKS))
def test_eb1_extract_blank_file_refused(tmp_path, build, kind):
    rc, out, err = _run("run_extract", ["--file", _write(tmp_path, BLANKS[kind])])
    assert (rc, out, err) == (2, "", EMPTY_MSG)
    assert build["b"].calls == []


@pytest.mark.parametrize("stdin", ["", "  \n", "\t \n\n"])
def test_eb1_extract_blank_stdin_refused(build, stdin):
    rc, out, err = _run("run_extract", [], stdin=stdin)
    assert (rc, out, err) == (2, "", EMPTY_MSG)
    assert build["b"].calls == []


def test_eb1_subprocess_blank_stdin():
    rc, out, err = _sub(["extract"], stdin=b"  \n")
    assert (rc, out, err) == (2, "", EMPTY_MSG)


# ---------------------------------------------------------------- EB2
@pytest.mark.parametrize("kind", sorted(BLANKS))
def test_eb2_validate_blank_file_refused(tmp_path, build, kind):
    path = _write(tmp_path, BLANKS[kind])
    rc, out, err = _run("run_validate", ["--file", path, "--data", GOOD_DATA])
    assert (rc, out, err) == (2, "", EMPTY_MSG)
    assert build["b"].calls == []


# ---------------------------------------------------------------- EB3
def test_eb3_blank_beats_bad_json(tmp_path, build):
    path = _write(tmp_path, BLANKS["whitespace"])
    rc, out, err = _run("run_validate", ["--file", path, "--data", "not json"])
    assert (rc, out, err) == (2, "", EMPTY_MSG)
    assert "--data is not valid JSON" not in err
    assert build["b"].calls == []


def test_eb3_bad_json_on_nonblank(tmp_path, build):
    path = _write(tmp_path, DOC)
    rc, out, err = _run("run_validate", ["--file", path, "--data", "not json"])
    assert rc == 2 and out == ""
    assert err.startswith("Error: --data is not valid JSON:"), err
    assert build["b"].calls == []


def test_eb3_schema_error_on_nonblank(tmp_path, build):
    path = _write(tmp_path, DOC)
    rc, out, err = _run("run_validate", ["--file", path, "--data", '{"totl": 1}'])
    assert rc == 2 and out == ""
    assert err.startswith("Error: --data failed InvoiceData validation:"), err
    assert build["b"].calls == []


# ---------------------------------------------------------------- EB4
@pytest.mark.parametrize(
    "fn,extra",
    [("run_extract", []), ("run_validate", ["--data", GOOD_DATA])],
)
def test_eb4_missing_file(tmp_path, monkeypatch, build, fn, extra):
    monkeypatch.chdir(tmp_path)
    rc, out, err = _run(fn, ["--file", "does-not-exist.txt", *extra])
    assert (rc, out, err) == (2, "", "Error: file not found: does-not-exist.txt\n")
    assert build["b"].calls == []


@pytest.mark.skipif(os.name != "posix", reason="closes fd 0 (POSIX only)")
@pytest.mark.parametrize("verb", [["extract"], ["validate", "--data", GOOD_DATA]])
def test_eb4_closed_stdin(verb):
    rc, out, err = _sub(verb, preexec=lambda: os.close(0))
    assert rc == 2 and out == ""
    lines = [ln for ln in err.splitlines() if ln.strip()]
    assert len(lines) == 1, err
    assert lines[0].startswith("Error: no input provided."), err
    assert "Traceback" not in err


# ---------------------------------------------------------------- EB5
@pytest.mark.parametrize("status,code", [("ok", 0), ("needs_review", 1)])
def test_eb5_extract_exit_and_stdout(tmp_path, build, status, code):
    b = build["install"](Builder(FakePipe(status)))
    rc, out, err = _run("run_extract", ["--file", _write(tmp_path, DOC)])
    assert rc == code, err
    assert out == json.dumps(_result(status, "ext").model_dump(), indent=2) + "\n"
    assert b.pipe.extract_calls == [DOC]
    assert b.pipe.validate_calls == []
    assert len(b.calls) == 1


def test_eb5_extract_stdin_text_unchanged(build):
    b = build["install"](Builder(FakePipe("ok")))
    rc, out, _ = _run("run_extract", [], stdin=DOC)
    assert rc == 0
    assert b.pipe.extract_calls == [DOC]


# ---------------------------------------------------------------- EB6
@pytest.mark.parametrize("status,code", [("ok", 0), ("needs_review", 1)])
def test_eb6_validate_exit_stdout_kwargs(tmp_path, build, status, code):
    b = build["install"](Builder(FakePipe(status)))
    path = _write(tmp_path, DOC)
    rc, out, err = _run("run_validate", ["--file", path, "--data", GOOD_DATA])
    assert rc == code, err
    assert out == json.dumps(_result(status, "val").model_dump(), indent=2) + "\n"
    assert len(b.calls) == 1
    assert b.calls[0].get("generator_enabled") is False
    assert b.pipe.extract_calls == []
    assert len(b.pipe.validate_calls) == 1
    text, data = b.pipe.validate_calls[0]
    assert text == DOC
    assert isinstance(data, InvoiceData)
    assert data == InvoiceData.model_validate(GOOD)


def test_eb6_extract_kwargs_have_no_generator_enabled(tmp_path, build):
    b = build["install"](Builder(FakePipe("ok")))
    rc, _, _ = _run("run_extract", ["--file", _write(tmp_path, DOC)])
    assert rc == 0
    assert len(b.calls) == 1
    assert "generator_enabled" not in b.calls[0], b.calls[0]


# ---------------------------------------------------------------- EB7
def _critic_exc() -> CriticError:
    ce = CriticError("critic exploded")
    ce.data = {"vendor_name": "Acme Corp"}
    ce.trace_id = "t-152"
    return ce


VERBS = [("run_extract", []), ("run_validate", ["--data", GOOD_DATA])]


@pytest.mark.parametrize("fn,extra", VERBS)
@pytest.mark.parametrize("exc_kind", ["value", "critic"])
@pytest.mark.parametrize("where", ["build", "run"])
def test_eb7_failures_exit3_one_envelope(tmp_path, build, fn, extra, exc_kind, where):
    exc = ValueError("boom-152") if exc_kind == "value" else _critic_exc()
    if where == "build":
        build["install"](Builder(raise_exc=exc))
    else:
        build["install"](Builder(FakePipe(raise_exc=exc)))
    rc, out, err = _run(fn, ["--file", _write(tmp_path, DOC), *extra])
    assert rc == 3, (out, err)
    assert "Traceback" not in err and "Traceback" not in out
    env = json.loads(out)  # exactly one JSON object (raises on extra data)
    expected = {"status": "error", "error_message": str(exc), **pipeline_mod.salvage(exc)}
    assert env == expected
    if exc_kind == "critic":
        assert env["trace_id"] == "t-152"
        assert env["data"] == {"vendor_name": "Acme Corp"}


# ---------------------------------------------------------------- EB8
@pytest.mark.parametrize("fn,extra", VERBS)
def test_eb8_thresholds_reach_gate_config(tmp_path, build, fn, extra):
    b = build["install"](Builder(FakePipe("ok")))
    argv = ["--file", _write(tmp_path, DOC), *extra,
            "--field-threshold", "0.9", "--overall-threshold", "0.8"]
    rc, _, err = _run(fn, argv)
    assert rc == 0, err
    gc = b.calls[0].get("gate_config")
    assert isinstance(gc, GateConfig)
    assert gc.field_threshold == pytest.approx(0.9)
    assert gc.overall_threshold == pytest.approx(0.8)


@pytest.mark.parametrize("fn,extra", VERBS)
@pytest.mark.parametrize("ho", [True, False])
def test_eb8_heuristics_only(tmp_path, build, fn, extra, ho):
    b = build["install"](Builder(FakePipe("ok")))
    argv = ["--file", _write(tmp_path, DOC), *extra] + (["--heuristics-only"] if ho else [])
    rc, _, err = _run(fn, argv)
    assert rc == 0, err
    assert b.calls[0].get("critic_enabled", True) is (not ho), b.calls[0]


# ---------------------------------------------------------------- EB9
def _cli_text() -> str:
    return CLI_PY.read_text(encoding="utf-8")


def test_eb9_cli_fewer_than_291_lines():
    n = len(_cli_text().splitlines())
    assert n < 305, n  # iter 155 #238: 288 -> 304 for the validate several-path join (was < 291)


def test_eb9_literal_counts():
    t = _cli_text()
    assert t.count("Error: input is empty.") == 1
    assert t.count("build_default_pipeline(") == 2
    assert t.count("result.model_dump(), indent=2") == 1
    starts = [ln for ln in t.splitlines() if ln.lstrip().startswith("if result.status")]
    assert starts == [], starts


def test_eb9_run_single_shape_and_callers():
    assert callable(getattr(cli, "_run_single", None))
    params = list(inspect.signature(cli._run_single).parameters.values())
    assert [p.name for p in params[:3]] == ["args", "text", "data"]
    assert params[2].default is None
    for name in ("run_extract_from_args", "run_validate_from_args"):
        src = inspect.getsource(getattr(cli, name))
        assert "_run_single(" in src, name
        assert "build_default_pipeline(" not in src, name


def test_eb9_run_single_called_once_per_verb(tmp_path, build, monkeypatch):
    seen: list[object] = []
    real = cli._run_single

    def spy(args, text, data=None, *a, **k):
        seen.append(data)
        return real(args, text, data, *a, **k)

    monkeypatch.setattr(cli, "_run_single", spy)
    path = _write(tmp_path, DOC)
    assert _run("run_extract", ["--file", path])[0] == 0
    assert _run("run_validate", ["--file", path, "--data", GOOD_DATA])[0] == 0
    assert len(seen) == 2
    assert seen[0] is None
    assert isinstance(seen[1], InvoiceData)


def test_eb9_read_text_delegates_without_open():
    src = inspect.getsource(cli._read_text)
    assert "_read_input_stream" in src
    assert "open(" not in src


# ---------------------------------------------------------------- EB10
def test_eb10_extract_batch_rows(build):
    b = build["install"](Builder(FakePipe("ok")))
    stdin = "".join(json.dumps({"text": t}) + "\n" for t in ("doc a", "doc b"))
    rc, out, err = _run("run_extract", ["--batch"], stdin=stdin)
    assert rc == 0, err
    rows = [json.loads(ln) for ln in out.splitlines() if ln.strip()]
    assert [r["status"] for r in rows] == ["ok", "ok"]
    assert b.pipe.extract_calls == ["doc a", "doc b"]


def test_eb10_validate_batch_rows(build):
    b = build["install"](Builder(FakePipe("needs_review")))
    stdin = json.dumps({"text": DOC, "data": GOOD}) + "\n"
    rc, out, err = _run("run_validate", ["--batch"], stdin=stdin)
    assert rc == 1, err
    rows = [json.loads(ln) for ln in out.splitlines() if ln.strip()]
    assert [r["status"] for r in rows] == ["needs_review"]
    assert len(b.pipe.validate_calls) == 1


@pytest.mark.parametrize("conc", [[], ["--batch-concurrency", "2"]])
def test_eb10_multi_file_rows(tmp_path, build, conc):
    b = build["install"](Builder(FakePipe("ok")))
    a = _write(tmp_path, "doc a\n", "a.txt")
    c = _write(tmp_path, "doc c\n", "c.txt")
    rc, out, err = _run("run_extract", ["--file", a, c, *conc])
    assert rc == 0, err
    rows = [json.loads(ln) for ln in out.splitlines() if ln.strip()]
    assert [r["id"] for r in rows] == [a, c]
    assert [r["status"] for r in rows] == ["ok", "ok"]
    assert sorted(b.pipe.extract_calls) == ["doc a\n", "doc c\n"]


# ---------------------------------------------------------------- EB11
def test_eb11_eval_unchanged():
    p = subprocess.run(
        [sys.executable, str(REPO / "eval" / "run_eval.py")],
        capture_output=True, env=_env(), timeout=TIMEOUT, cwd=str(REPO),
    )
    out = p.stdout.decode("utf-8", "replace")
    assert p.returncode == 0, out[-2000:]
    assert "PASS: field accuracy 91.4% >= required 90.0%" in out
    assert "PASS: silent-wrong fields 0 <= allowed 0" in out
