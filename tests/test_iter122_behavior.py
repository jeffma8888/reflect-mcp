"""Black-box behavioral tests for iter-122: salvage() treats a raising trace_id as absent.

OPERATOR pin: an exception whose ``trace_id`` property raises on read must not
escape ``pipeline.salvage``; every error surface (MCP extract/validate tools,
CLI single-doc extract/validate, CLI ``--batch``) returns the normal error
envelope with no ``trace_id`` key, while a foreign *str* ``trace_id`` still joins.

  1  salvage(Weird) == {}
  2  salvage(Foreign) == {"trace_id": "foreign-1"}
  3  CriticError + data + raising trace_id -> {"data": data}
  4  MCP extract_tool + Weird -> error envelope, no trace_id
  5  MCP validate_tool + Weird -> error envelope, no trace_id
  6  CLI extract --file + Weird -> exit 3, envelope, no traceback
  7  CLI validate --file --data + Weird -> exit 3, envelope
  8  CLI extract --batch + Weird -> one error row per line with id, exit 3
  9  two-sided: Foreign joins trace_id "foreign-1" on EB4-EB8 surfaces
 10  iter-121 tagged failures still carry the generate.start trace_id
 11  make eval: threshold exit 0 (byte-identity to HEAD checked by the stage)

"Stubbed" = ``build_default_pipeline`` patched (in ``reflect_mcp.pipeline`` and
``reflect_mcp.tools.pipeline_module`` and wherever else it is bound) to *return*
a fake pipeline whose ``.extract``/``.validate`` raise, so the build succeeds and
the salvage path is actually exercised.

Isolation contract: written from the spec, README, existing tests and the
product's runtime behaviour only. No implementation source was read.
"""

from __future__ import annotations

import contextlib
import importlib
import io
import json
import logging
import subprocess
import sys
import threading
from pathlib import Path

import pytest

import reflect_mcp.pipeline as pipeline_mod
from reflect_mcp import ReflectivePipeline
from reflect_mcp.critic import Critic, CriticError
from reflect_mcp.generator import Generator, GeneratorError
from reflect_mcp.scripted import ScriptedLLMClient  # noqa: F401  (convention import)

REPO = Path(__file__).resolve().parent.parent
MSG = "weird failure"


# --------------------------------------------------------------------------- exceptions


class Weird(Exception):
    """Foreign exception whose ``trace_id`` read raises."""

    @property
    def trace_id(self):  # noqa: D401
        raise RuntimeError("boom")


class Foreign(Exception):
    """Foreign exception with a str class-attribute trace_id."""

    trace_id = "foreign-1"


class WeirdCritic(CriticError):
    """CriticError whose ``trace_id`` read raises."""

    @property
    def trace_id(self):  # noqa: D401
        raise RuntimeError("boom")


class Interrupting(Exception):
    """trace_id read raises a BaseException that is not an Exception."""

    @property
    def trace_id(self):  # noqa: D401
        raise KeyboardInterrupt("stop")


class IntTid(Exception):
    trace_id = 123


# --------------------------------------------------------------------------- stubs


class _FakePipe:
    """Fake pipeline whose extract/validate raise ``exc_type(MSG)``."""

    def __init__(self, exc_type) -> None:
        self.exc_type = exc_type
        self.calls: list[str] = []
        self._lk = threading.Lock()

    def extract(self, text, *a, **k):
        with self._lk:
            self.calls.append("extract")
        raise self.exc_type(MSG)

    def validate(self, text, data, *a, **k):
        with self._lk:
            self.calls.append("validate")
        raise self.exc_type(MSG)


@contextlib.contextmanager
def _stubbed(exc_type):
    fake = _FakePipe(exc_type)

    def factory(*a, **k):
        return fake

    real = pipeline_mod.build_default_pipeline
    patched = []
    mods = [pipeline_mod]
    for name in ("reflect_mcp", "reflect_mcp.tools", "reflect_mcp.cli", "reflect_mcp.__main__"):
        try:
            mods.append(importlib.import_module(name))
        except Exception:
            continue
    try:
        tools = importlib.import_module("reflect_mcp.tools")
        pm = getattr(tools, "pipeline_module", None)
        if pm is not None:
            mods.append(pm)
    except Exception:
        pass
    for mod in mods:
        if getattr(mod, "build_default_pipeline", None) is real:
            patched.append((mod, real))
            mod.build_default_pipeline = factory
    try:
        yield fake
    finally:
        for mod, val in patched:
            mod.build_default_pipeline = val


def _main(argv: list[str], stdin: str = "") -> tuple[int, str, str]:
    from reflect_mcp.__main__ import main

    out, err = io.StringIO(), io.StringIO()
    old = sys.argv, sys.stdin
    sys.argv, sys.stdin = ["reflect-mcp", *argv], io.StringIO(stdin)
    try:
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            try:
                rc = main()
            except SystemExit as e:
                rc = e.code
    finally:
        sys.argv, sys.stdin = old
    return (0 if rc is None else rc), out.getvalue(), err.getvalue()


def _rows(stdout: str) -> list[dict]:
    return [json.loads(line) for line in stdout.splitlines() if line.strip()]


@pytest.fixture()
def doc(tmp_path: Path) -> str:
    p = tmp_path / "doc.txt"
    p.write_text("Invoice 1\n", encoding="utf-8")
    return str(p)


@pytest.fixture()
def batch(tmp_path: Path) -> str:
    p = tmp_path / "batch.jsonl"
    p.write_text(
        json.dumps({"id": "a", "text": "Invoice 1"}) + "\n"
        + json.dumps({"id": "b", "text": "Invoice 2"}) + "\n",
        encoding="utf-8",
    )
    return str(p)


@pytest.fixture()
def vbatch(tmp_path: Path) -> str:
    p = tmp_path / "vbatch.jsonl"
    p.write_text(
        json.dumps({"id": "a", "text": "Invoice 1", "data": {}}) + "\n"
        + json.dumps({"id": "b", "text": "Invoice 2", "data": {}}) + "\n",
        encoding="utf-8",
    )
    return str(p)


def _assert_env(env: dict, tid) -> None:
    assert env["status"] == "error", env
    assert env["error_message"] == MSG, env
    if tid is None:
        assert "trace_id" not in env, env
    else:
        assert env["trace_id"] == tid, env


# --------------------------------------------------------------------------- EB1-EB3


def test_eb1_salvage_weird_is_empty():
    assert pipeline_mod.salvage(Weird("x")) == {}


def test_eb2_salvage_foreign_str_joins():
    assert pipeline_mod.salvage(Foreign("x")) == {"trace_id": "foreign-1"}


def test_eb3_critic_error_raising_tid_keeps_data():
    ce = WeirdCritic("c")
    payload = {"vendor_name": "Acme", "total": 1.0}
    ce.data = payload
    out = pipeline_mod.salvage(ce)
    assert out == {"data": payload}
    assert "trace_id" not in out


def test_eb3_twin_critic_error_str_tid_keeps_both():
    ce = CriticError("c")
    ce.data = {"x": 1}
    ce.trace_id = "t-ok"
    assert pipeline_mod.salvage(ce) == {"data": {"x": 1}, "trace_id": "t-ok"}


def test_eb1_edge_non_str_tid_stays_absent():
    assert pipeline_mod.salvage(IntTid("x")) == {}


def test_eb1_edge_guard_is_not_bare_keyboardinterrupt_propagates():
    # Spec: "whose read raises any Exception" is treated as absent; a
    # BaseException that is not an Exception (KeyboardInterrupt) is not swallowed.
    with pytest.raises(KeyboardInterrupt):
        pipeline_mod.salvage(Interrupting("x"))


# --------------------------------------------------------------------------- EB4/EB5 + EB9 MCP


@pytest.mark.parametrize("exc_type,tid", [(Weird, None), (Foreign, "foreign-1")],
                         ids=["weird", "foreign"])
def test_eb4_eb9_mcp_extract_tool(exc_type, tid):
    from reflect_mcp import tools

    with _stubbed(exc_type) as fake:
        env = dict(tools.extract_tool("Invoice 1"))
    assert fake.calls == ["extract"]
    _assert_env(env, tid)


@pytest.mark.parametrize("exc_type,tid", [(Weird, None), (Foreign, "foreign-1")],
                         ids=["weird", "foreign"])
def test_eb5_eb9_mcp_validate_tool(exc_type, tid):
    from reflect_mcp import tools

    with _stubbed(exc_type) as fake:
        env = dict(tools.validate_tool("Invoice 1", {}))
    assert fake.calls == ["validate"]
    _assert_env(env, tid)


# --------------------------------------------------------------------------- EB6/EB7 + EB9 CLI single


@pytest.mark.parametrize("exc_type,tid", [(Weird, None), (Foreign, "foreign-1")],
                         ids=["weird", "foreign"])
def test_eb6_eb9_cli_extract_file(doc, exc_type, tid):
    with _stubbed(exc_type) as fake:
        rc, out, err = _main(["extract", "--file", doc])
    assert fake.calls == ["extract"]
    assert rc == 3, (rc, out, err)
    env = json.loads(out)
    assert isinstance(env, dict)
    _assert_env(env, tid)
    assert "Traceback" not in err


@pytest.mark.parametrize("exc_type,tid", [(Weird, None), (Foreign, "foreign-1")],
                         ids=["weird", "foreign"])
def test_eb7_eb9_cli_validate_file_data(doc, exc_type, tid):
    # Ambiguity: the spec writes ``--data DATA.json``; the CLI's ``--data`` takes
    # an inline JSON string (see ``validate --help``), so ``{}`` is passed inline.
    with _stubbed(exc_type) as fake:
        rc, out, err = _main(["validate", "--file", doc, "--data", "{}"])
    assert fake.calls == ["validate"]
    assert rc == 3, (rc, out, err)
    env = json.loads(out)
    assert isinstance(env, dict)
    _assert_env(env, tid)
    assert "Traceback" not in err


# --------------------------------------------------------------------------- EB8 + EB9 batch


@pytest.mark.parametrize("conc", ["1", "2"])
@pytest.mark.parametrize("exc_type,tid", [(Weird, None), (Foreign, "foreign-1")],
                         ids=["weird", "foreign"])
def test_eb8_eb9_cli_extract_batch(batch, exc_type, tid, conc):
    with _stubbed(exc_type) as fake:
        rc, out, err = _main(["extract", "--batch", "--file", batch,
                              "--batch-concurrency", conc])
    assert sorted(fake.calls) == ["extract", "extract"]
    rows = _rows(out)
    assert len(rows) == 2, (out, err)
    assert sorted(r.get("id") for r in rows) == ["a", "b"]
    for r in rows:
        assert r["status"] == "error", r
        if tid is None:
            assert "trace_id" not in r, r
        else:
            assert r["trace_id"] == tid, r
    assert rc == 3, (rc, out, err)
    assert "Traceback" not in err


@pytest.mark.parametrize("exc_type,tid", [(Weird, None), (Foreign, "foreign-1")],
                         ids=["weird", "foreign"])
def test_eb8_extra_cli_validate_batch(vbatch, exc_type, tid):
    # Not named by the spec; the same salvage helper backs validate --batch rows.
    with _stubbed(exc_type):
        rc, out, err = _main(["validate", "--batch", "--file", vbatch])
    rows = _rows(out)
    assert len(rows) == 2, (out, err)
    assert sorted(r.get("id") for r in rows) == ["a", "b"]
    for r in rows:
        assert r["status"] == "error", r
        if tid is None:
            assert "trace_id" not in r, r
        else:
            assert r["trace_id"] == tid, r
    assert rc == 3, (rc, out, err)
    assert "Traceback" not in err


# --------------------------------------------------------------------------- EB10


class _Const:
    def __init__(self, reply: str) -> None:
        self.reply = reply

    def complete(self, *, system: str, user: str) -> str:
        return self.reply


class _Cap(logging.Handler):
    def __init__(self) -> None:
        super().__init__(level=logging.DEBUG)
        self.records: list[logging.LogRecord] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.records.append(record)

    def start_tids(self) -> set:
        out = set()
        for r in self.records:
            f = getattr(r, "fields", None)
            if isinstance(f, dict) and f.get("stage") == "generate.start":
                out.add(f.get("trace_id"))
        return out


def test_eb10_tagged_failure_still_carries_start_trace_id():
    lg = logging.getLogger("reflect_mcp")
    h = _Cap()
    old = lg.level
    lg.addHandler(h)
    if lg.level == logging.NOTSET or lg.level > logging.INFO:
        lg.setLevel(logging.INFO)
    try:
        p = ReflectivePipeline(Generator(_Const("not json")), Critic(_Const("{}")))
        with pytest.raises(GeneratorError) as ei:
            p.extract("Invoice 1")
    finally:
        lg.removeHandler(h)
        lg.setLevel(old)
    tid = ei.value.trace_id
    assert isinstance(tid, str) and tid
    assert h.start_tids() == {tid}
    assert pipeline_mod.salvage(ei.value) == {"trace_id": tid}


def test_eb10_iter121_module_present():
    # The iter-121 regression file still exists (it is run by the full suite).
    text = (REPO / "tests" / "test_iter121_behavior.py").read_text(encoding="utf-8")
    assert "def test_eb9_salvage_rules" in text


# --------------------------------------------------------------------------- EB11


def test_eb11_make_eval_threshold_exit_zero():
    r = subprocess.run(["make", "eval"], cwd=REPO, capture_output=True, text=True,
                       timeout=600)
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
