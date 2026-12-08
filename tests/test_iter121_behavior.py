"""Black-box behavioral tests for iter-121: error envelopes carry the run's trace_id.

A ``status:"error"`` envelope from a pipeline run that *started* (provider,
Generator or Critic failure in extract/validate) carries that run's
``trace_id`` on every surface: CLI single doc, ``--batch`` rows, MCP
``extract_tool``/``validate_tool``, and the library exception (``exc.trace_id``).
Errors rejected before any run starts carry none.

  1  CLI single-doc Generator failure: exit 3, trace_id == log trace_id, no data
  2  CLI single-doc Critic failure: keys {status, error_message, data, trace_id}
  3  extract --batch error rows: trace_id per line, distinct, id first, c=1 and c=4
  4  validate Critic failure (CLI --data - and --batch): trace_id, no data
  5  MCP extract_tool: trace_id on Generator and Critic failure (+data on Critic)
  6  MCP validate_tool: exactly {status, error_message, trace_id}
  7  no run, no trace_id (input / threshold / schema / batch-line / factory / RuntimeError)
  8  provider errors (ConnectionError) unwrapped, still tagged on CLI and MCP
  9  library contract: same types and call counts, exc.trace_id, frozen exc, salvage()
 10  success envelopes unchanged; make eval figures and exit 0
 11  README docs

The trace_id equality is checked against the ``trace_id`` carried on the
``reflect_mcp`` logger's records (``record.fields["trace_id"]``), captured with a
handler on that logger. Offline: ScriptedLLMClient / local stub clients only.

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
from reflect_mcp.schema import InvoiceData
from reflect_mcp.scripted import ScriptedLLMClient

REPO = Path(__file__).resolve().parent.parent

FIELDS = ["vendor_name", "invoice_number", "invoice_date", "subtotal", "tax", "total", "currency"]
G = ('{"vendor_name":"Acme","invoice_number":"INV-1","invoice_date":"2024-01-05",'
     '"currency":"USD","subtotal":100.0,"tax":10.0,"total":110.0}')
T = "Acme\nInvoice INV-1\nDate 2024-01-05\nSubtotal 100.00\nTax 10.00\nTotal 110.00 USD\n"
BAD = "not json"
GDICT = InvoiceData.model_validate_json(G).model_dump()

SUCCESS_KEYS = {
    "status", "data", "field_confidence", "overall_confidence", "flagged_fields",
    "field_provenance", "critic_summary", "trace_id", "notes",
}


def _critique(conf: float) -> str:
    return json.dumps({
        "field_verdicts": [
            {"field": f, "confidence": conf, "grounded": True, "rationale": "ok"} for f in FIELDS
        ],
        "overall_confidence": conf,
        "summary": "ok",
    })


GOODC = _critique(0.95)


# --------------------------------------------------------------------------- stubs


class _Const:
    """Thread-safe client that always replies with the same text (never runs out)."""

    def __init__(self, reply: str) -> None:
        self.reply = reply
        self.calls = 0
        self._lock = threading.Lock()

    def complete(self, *, system: str, user: str) -> str:
        with self._lock:
            self.calls += 1
        return self.reply


class _Raiser:
    def __init__(self, exc: BaseException) -> None:
        self.exc = exc
        self.calls = 0

    def complete(self, *, system: str, user: str) -> str:
        self.calls += 1
        raise self.exc


class _Frozen(Exception):
    """An exception type that refuses attribute assignment."""

    def __setattr__(self, name, value):  # noqa: D401
        raise AttributeError(f"frozen: {name}")


def _pipe(gen=None, critic=None) -> ReflectivePipeline:
    return ReflectivePipeline(
        Generator(gen) if gen is not None else None,
        Critic(critic) if critic is not None else None,
    )


def _gen_fail_pipe():
    return _pipe(_Const(BAD), _Const(GOODC))


def _critic_fail_pipe():
    return _pipe(_Const(G), _Const(BAD))


def _ok_pipe():
    return _pipe(_Const(G), _Const(GOODC))


# --------------------------------------------------------------------------- log capture


class _Cap(logging.Handler):
    def __init__(self) -> None:
        super().__init__(level=logging.DEBUG)
        self.records: list[logging.LogRecord] = []
        self._lk = threading.Lock()

    def emit(self, record: logging.LogRecord) -> None:
        with self._lk:
            self.records.append(record)

    def fields(self) -> list[dict]:
        out = []
        for r in self.records:
            f = getattr(r, "fields", None)
            if isinstance(f, dict):
                out.append(f)
        return out

    def trace_ids(self) -> list[str]:
        seen: list[str] = []
        for f in self.fields():
            t = f.get("trace_id")
            if isinstance(t, str) and t not in seen:
                seen.append(t)
        return seen

    def only_tid(self) -> str:
        tids = self.trace_ids()
        assert len(tids) == 1, tids
        return tids[0]

    def stage_tid(self, stage: str) -> str:
        tids = {f["trace_id"] for f in self.fields() if f.get("stage") == stage}
        assert len(tids) == 1, (stage, tids)
        return tids.pop()


@pytest.fixture()
def cap():
    lg = logging.getLogger("reflect_mcp")
    h = _Cap()
    old = lg.level
    lg.addHandler(h)
    if lg.level == logging.NOTSET or lg.level > logging.INFO:
        lg.setLevel(logging.INFO)
    try:
        yield h
    finally:
        lg.removeHandler(h)
        lg.setLevel(old)


# --------------------------------------------------------------------------- drivers


@contextlib.contextmanager
def _factory(fn):
    """Patch ``build_default_pipeline`` wherever it is bound (iter64/iter111 pattern)."""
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
    try:
        yield
    finally:
        for mod, attr, val in patched:
            setattr(mod, attr, val)


def _fixed(p: ReflectivePipeline):
    return lambda *a, **k: p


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


def _docs(stdout: str) -> list[dict]:
    stdout = stdout.strip()
    if not stdout:
        return []
    try:
        return [json.loads(stdout)]
    except json.JSONDecodeError:
        return [json.loads(line) for line in stdout.splitlines() if line.strip()]


def _cli(factory, argv: list[str], stdin: str = "") -> tuple[int, list[dict]]:
    with _factory(factory):
        rc, out, _err = _main(argv, stdin)
    return rc, _docs(out)


def _tool(name: str, factory, *args, **kwargs) -> dict:
    from reflect_mcp import tools

    with _factory(factory):
        return dict(getattr(tools, name)(*args, **kwargs))


@pytest.fixture()
def doc(tmp_path: Path) -> str:
    p = tmp_path / "invoice.txt"
    p.write_text(T, encoding="utf-8")
    return str(p)


# --------------------------------------------------------------------------- EB1


@pytest.mark.parametrize("mode", ["stdin", "file"])
def test_eb1_cli_generator_failure_envelope_has_trace_id(cap, doc, mode):
    argv = ["extract"] + (["--file", doc] if mode == "file" else [])
    rc, docs = _cli(_fixed(_gen_fail_pipe()), argv, T if mode == "stdin" else "")
    assert rc == 3
    assert len(docs) == 1
    env = docs[0]
    assert env["status"] == "error"
    assert isinstance(env.get("error_message"), str) and env["error_message"]
    assert "data" not in env
    assert set(env) == {"status", "error_message", "trace_id"}
    assert isinstance(env["trace_id"], str)
    assert env["trace_id"] == cap.stage_tid("generate.start")
    assert cap.trace_ids() == [env["trace_id"]]


# --------------------------------------------------------------------------- EB2


def test_eb2_cli_critic_failure_envelope_keyset(cap, doc):
    rc, docs = _cli(_fixed(_critic_fail_pipe()), ["extract", "--file", doc])
    assert rc == 3
    (env,) = docs
    assert set(env) == {"status", "error_message", "data", "trace_id"}
    assert env["status"] == "error"
    assert env["data"] == GDICT
    assert env["trace_id"] == cap.stage_tid("generate.start")
    assert cap.trace_ids() == [env["trace_id"]]


# --------------------------------------------------------------------------- EB3


def _batch_texts(n: int) -> list[str]:
    # distinct lengths so each line's generate.start record (input_chars) identifies it
    return [T + ("x" * (i + 1)) for i in range(n)]


def _chars_to_tid(cap: _Cap) -> dict[int, str]:
    m: dict[int, str] = {}
    for f in cap.fields():
        if f.get("stage") == "generate.start":
            m[f["input_chars"]] = f["trace_id"]
    return m


@pytest.mark.parametrize("conc", ["1", "4"])
@pytest.mark.parametrize("kind", ["generator", "critic"])
def test_eb3_batch_error_rows_carry_own_trace_id(cap, conc, kind):
    texts = _batch_texts(4)
    lines = []
    for i, t in enumerate(texts):
        rec = {"id": f"r{i}", "text": t} if i % 2 == 0 else {"text": t}
        lines.append(json.dumps(rec))
    p = _gen_fail_pipe() if kind == "generator" else _critic_fail_pipe()
    rc, rows = _cli(_fixed(p), ["extract", "--batch", "--batch-concurrency", conc],
                    "\n".join(lines) + "\n")
    assert rc == 3
    assert len(rows) == 4
    by_chars = _chars_to_tid(cap)
    assert len(by_chars) == 4
    seen = []
    for i, row in enumerate(rows):
        assert row["status"] == "error", row
        assert isinstance(row.get("trace_id"), str), row
        if "id" in row:
            assert list(row)[0] == "id", row
        expected = {"status", "error_message", "trace_id"}
        if kind == "critic":
            expected.add("data")
            assert row["data"] == GDICT
        else:
            assert "data" not in row
        assert set(row) - {"id"} == expected, row
        seen.append(row["trace_id"])
    # rows map back onto their own line's log records (by id when present / by order)
    ids = {row["id"]: row["trace_id"] for row in rows if "id" in row}
    for i, t in enumerate(texts):
        if f"r{i}" in ids:
            assert ids[f"r{i}"] == by_chars[len(t)], (i, ids, by_chars)
    assert set(seen) == set(by_chars.values())
    assert len(set(seen)) == 4  # distinct per line


def test_eb3_batch_two_failing_lines_distinct_and_matched_by_order(cap):
    texts = _batch_texts(2)
    stdin = "\n".join(json.dumps({"text": t}) for t in texts) + "\n"
    rc, rows = _cli(_fixed(_gen_fail_pipe()), ["extract", "--batch"], stdin)
    assert rc == 3
    by_chars = _chars_to_tid(cap)
    assert [r["trace_id"] for r in rows] == [by_chars[len(t)] for t in texts]
    assert rows[0]["trace_id"] != rows[1]["trace_id"]


def test_eb3_batch_exit_3_with_one_error_among_bad_lines(cap):
    # a run-time error row next to a pre-run (non-JSON) error row: exit stays 3,
    # only the started run's row carries a trace_id.
    stdin = json.dumps({"id": "a", "text": T}) + "\n" + "not json\n"
    rc, rows = _cli(_fixed(_critic_fail_pipe()), ["extract", "--batch"], stdin)
    assert rc == 3
    assert len(rows) == 2
    assert list(rows[0])[0] == "id"
    assert rows[0]["trace_id"] == cap.only_tid()
    assert "trace_id" not in rows[1]


# --------------------------------------------------------------------------- EB4


def test_eb4_cli_validate_critic_failure_has_trace_id_no_data(cap, doc):
    rc, docs = _cli(_fixed(_critic_fail_pipe()), ["validate", "--file", doc, "--data", "-"], G)
    assert rc == 3
    (env,) = docs
    assert set(env) == {"status", "error_message", "trace_id"}
    assert env["status"] == "error"
    assert env["trace_id"] == cap.stage_tid("validate.start")


def test_eb4_cli_validate_batch_critic_failure_row(cap):
    stdin = json.dumps({"id": "v1", "text": T, "data": GDICT}) + "\n"
    rc, rows = _cli(_fixed(_critic_fail_pipe()), ["validate", "--batch"], stdin)
    assert rc == 3
    (row,) = rows
    assert list(row)[0] == "id"
    assert set(row) == {"id", "status", "error_message", "trace_id"}
    assert row["trace_id"] == cap.stage_tid("validate.start")


# --------------------------------------------------------------------------- EB5


def test_eb5_mcp_extract_generator_failure_trace_id(cap):
    env = _tool("extract_tool", _fixed(_gen_fail_pipe()), T)
    assert set(env) == {"status", "error_message", "trace_id"}
    assert env["status"] == "error"
    assert env["trace_id"] == cap.stage_tid("generate.start")


def test_eb5_mcp_extract_critic_failure_trace_id_and_data(cap):
    env = _tool("extract_tool", _fixed(_critic_fail_pipe()), T)
    assert set(env) == {"status", "error_message", "data", "trace_id"}
    assert env["data"] == GDICT
    assert env["trace_id"] == cap.stage_tid("generate.start")


# --------------------------------------------------------------------------- EB6


def test_eb6_mcp_validate_critic_failure_exact_keys(cap):
    env = _tool("validate_tool", _fixed(_critic_fail_pipe()), T, dict(GDICT))
    assert set(env) == {"status", "error_message", "trace_id"}
    assert env["status"] == "error"
    assert isinstance(env["trace_id"], str)
    assert env["trace_id"] == cap.stage_tid("validate.start")


# --------------------------------------------------------------------------- EB7


def _no_tid(env: dict, keys=frozenset({"status", "error_message"})) -> None:
    assert env.get("status") == "error", env
    assert "trace_id" not in env, env
    assert set(env) - {"id"} == set(keys), env


@pytest.mark.parametrize("text", ["", "   \n\t "])
def test_eb7_mcp_empty_text(text):
    _no_tid(_tool("extract_tool", _fixed(_ok_pipe()), text))
    _no_tid(_tool("validate_tool", _fixed(_ok_pipe()), text, dict(GDICT)))


@pytest.mark.parametrize("bad", [2.0, -0.1, float("nan")])
def test_eb7_mcp_bad_threshold(bad):
    _no_tid(_tool("extract_tool", _fixed(_ok_pipe()), T, field_threshold=bad))
    _no_tid(_tool("validate_tool", _fixed(_ok_pipe()), T, dict(GDICT), overall_threshold=bad))


@pytest.mark.parametrize("verb", ["extract", "validate"])
def test_eb7_cli_bad_threshold(doc, verb):
    argv = [verb, "--file", doc, "--field-threshold", "2"]
    if verb == "validate":
        argv += ["--data", "-"]
    rc, docs = _cli(_fixed(_ok_pipe()), argv, G if verb == "validate" else "")
    assert rc == 3  # measured identical on the pre-change tree: GateConfig error envelope
    (env,) = docs
    _no_tid(env)


def test_eb7_invalid_data_cli_and_mcp(doc):
    bad = {"total": "not-a-number"}
    rc, docs = _cli(_fixed(_ok_pipe()), ["validate", "--file", doc, "--data", "-"], json.dumps(bad))
    assert rc in (2, 3)
    for env in docs:
        _no_tid(env)
    _no_tid(_tool("validate_tool", _fixed(_ok_pipe()), T, dict(bad)))
    rc, rows = _cli(_fixed(_ok_pipe()), ["validate", "--batch"],
                    json.dumps({"id": "b", "text": T, "data": bad}) + "\n")
    assert rc != 0
    (row,) = rows
    _no_tid(row)


@pytest.mark.parametrize("verb,line", [
    ("extract", "this is not json"),
    ("extract", "[1, 2]"),
    ("extract", json.dumps({"id": "m"})),
    ("validate", json.dumps({"id": "n", "text": T})),
    ("validate", "nope"),
], ids=["extract-not-json", "extract-not-object", "extract-no-text",
        "validate-no-data", "validate-not-json"])
def test_eb7_bad_batch_lines_carry_no_trace_id(cap, verb, line):
    rc, rows = _cli(_fixed(_ok_pipe()), [verb, "--batch"], line + "\n")
    assert rc != 0
    (row,) = rows
    _no_tid(row)
    assert cap.trace_ids() == []  # no run started


def test_eb7_factory_failure_single_batch_line():
    def boom(*a, **k):
        raise RuntimeError("provider build failed")

    stdin = json.dumps({"id": "a", "text": T}) + "\n" + json.dumps({"id": "b", "text": T}) + "\n"
    rc, rows = _cli(boom, ["extract", "--batch"], stdin)
    assert rc != 0
    assert len(rows) == 1
    _no_tid(rows[0])
    _no_tid(_tool("extract_tool", boom, T))


def test_eb7_extract_on_validate_only_pipeline_runtime_error():
    p = _pipe(None, _Const(GOODC))
    with pytest.raises(RuntimeError) as ei:
        p.extract(T)
    assert not isinstance(getattr(ei.value, "trace_id", None), str)
    assert pipeline_mod.salvage(ei.value) == {}


# --------------------------------------------------------------------------- EB8


def test_eb8_library_provider_error_unwrapped_and_tagged(cap):
    exc = ConnectionError("network down")
    g = _Raiser(exc)
    c = _Const(GOODC)
    with pytest.raises(ConnectionError) as ei:
        _pipe(g, c).extract(T)
    assert ei.value is exc
    assert g.calls == 1 and c.calls == 0
    assert isinstance(ei.value.trace_id, str)
    assert ei.value.trace_id == cap.stage_tid("generate.start")


def test_eb8_library_critic_provider_error_tagged(cap):
    exc = ConnectionError("critic network down")
    g, c = _Const(G), _Raiser(exc)
    with pytest.raises(ConnectionError) as ei:
        _pipe(g, c).extract(T)
    assert ei.value is exc
    assert g.calls == 1 and c.calls == 1
    assert ei.value.trace_id == cap.stage_tid("generate.start")


def test_eb8_cli_provider_error_envelope_tagged(cap, doc):
    p = _pipe(_Raiser(ConnectionError("down")), _Const(GOODC))
    rc, docs = _cli(_fixed(p), ["extract", "--file", doc])
    assert rc == 3
    (env,) = docs
    assert set(env) == {"status", "error_message", "trace_id"}
    assert env["trace_id"] == cap.stage_tid("generate.start")


def test_eb8_mcp_provider_error_extract_and_validate_tagged(cap):
    env = _tool("extract_tool", _fixed(_pipe(_Raiser(ConnectionError("x")), _Const(GOODC))), T)
    assert set(env) == {"status", "error_message", "trace_id"}
    assert env["trace_id"] == cap.stage_tid("generate.start")
    env2 = _tool("validate_tool", _fixed(_pipe(_Const(G), _Raiser(ConnectionError("y")))),
                 T, dict(GDICT))
    assert set(env2) == {"status", "error_message", "trace_id"}
    assert env2["trace_id"] == cap.stage_tid("validate.start")
    assert env2["trace_id"] != env["trace_id"]


# --------------------------------------------------------------------------- EB9


def test_eb9_generator_error_type_count_and_tag(cap):
    g, c = _Const(BAD), _Const(GOODC)
    with pytest.raises(GeneratorError) as ei:
        _pipe(g, c).extract(T)
    assert g.calls == 2 and c.calls == 0
    assert isinstance(ei.value.trace_id, str)
    assert ei.value.trace_id == cap.only_tid()


def test_eb9_critic_error_in_extract_type_count_tag_data(cap):
    g, c = _Const(G), _Const(BAD)
    with pytest.raises(CriticError) as ei:
        _pipe(g, c).extract(T)
    assert g.calls == 1 and c.calls == 2
    assert ei.value.trace_id == cap.only_tid()
    assert ei.value.data == GDICT
    assert pipeline_mod.salvage(ei.value) == {"data": GDICT, "trace_id": ei.value.trace_id}


def test_eb9_critic_error_in_validate_tag_no_data(cap):
    g, c = _Const(G), _Const(BAD)
    with pytest.raises(CriticError) as ei:
        _pipe(g, c).validate(T, InvoiceData.model_validate_json(G))
    assert g.calls == 0 and c.calls == 2
    assert ei.value.data is None
    assert ei.value.trace_id == cap.stage_tid("validate.start")
    assert pipeline_mod.salvage(ei.value) == {"trace_id": ei.value.trace_id}


def test_eb9_two_runs_two_trace_ids(cap):
    p = _gen_fail_pipe()
    tids = []
    for _ in range(2):
        with pytest.raises(GeneratorError) as ei:
            p.extract(T)
        tids.append(ei.value.trace_id)
    assert tids[0] != tids[1]
    assert cap.trace_ids() == tids


@pytest.mark.parametrize("stage", ["generator", "critic", "validate"])
def test_eb9_frozen_exception_propagates_unchanged(stage):
    exc = _Frozen("frozen boom")
    if stage == "generator":
        p, call = _pipe(_Raiser(exc), _Const(GOODC)), lambda p: p.extract(T)
    elif stage == "critic":
        p, call = _pipe(_Const(G), _Raiser(exc)), lambda p: p.extract(T)
    else:
        p, call = _pipe(_Const(G), _Raiser(exc)), \
            lambda p: p.validate(T, InvoiceData.model_validate_json(G))
    with pytest.raises(_Frozen) as ei:
        call(p)
    assert ei.value is exc
    assert "trace_id" not in vars(ei.value)
    assert pipeline_mod.salvage(ei.value) == {}


def test_eb9_salvage_rules():
    assert pipeline_mod.salvage(ValueError("plain")) == {}
    e = ValueError("int tid")
    e.trace_id = 123
    assert pipeline_mod.salvage(e) == {}
    e2 = ValueError("none tid")
    e2.trace_id = None
    assert pipeline_mod.salvage(e2) == {}
    e3 = ValueError("str tid")
    e3.trace_id = "trace-abc"
    assert pipeline_mod.salvage(e3) == {"trace_id": "trace-abc"}
    # a foreign .data is never salvaged; only CriticError's data is
    e4 = ValueError("data")
    e4.data = {"x": 1}
    e4.trace_id = "t4"
    assert pipeline_mod.salvage(e4) == {"trace_id": "t4"}
    ce = CriticError("c")
    assert "data" not in pipeline_mod.salvage(ce)
    ce.trace_id = "t5"
    assert pipeline_mod.salvage(ce) == {"trace_id": "t5"}


# --------------------------------------------------------------------------- EB10


def test_eb10_cli_success_envelope_unchanged(cap, doc):
    rc, docs = _cli(_fixed(_ok_pipe()), ["extract", "--file", doc])
    assert rc in (0, 1)
    (env,) = docs
    assert set(env) == SUCCESS_KEYS
    assert env["status"] in ("ok", "needs_review")
    assert env["data"] == GDICT
    assert env["trace_id"] == cap.only_tid()


def test_eb10_batch_and_mcp_success_unchanged(cap):
    rc, rows = _cli(_fixed(_ok_pipe()), ["extract", "--batch"],
                    json.dumps({"id": "s", "text": T}) + "\n")
    assert rc in (0, 1)
    (row,) = rows
    assert list(row)[0] == "id"
    assert set(row) - {"id"} == SUCCESS_KEYS
    env = _tool("extract_tool", _fixed(_ok_pipe()), T)
    assert set(env) == SUCCESS_KEYS
    venv = _tool("validate_tool", _fixed(_ok_pipe()), T, dict(GDICT))
    assert set(venv) == SUCCESS_KEYS
    assert venv["status"] == env["status"] == row["status"]
    assert venv["data"] == env["data"] == row["data"] == GDICT


def test_eb10_make_eval_unchanged():
    r = subprocess.run(["make", "-s", "eval"], cwd=REPO, capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, r.stdout[-2000:]
    lines = r.stdout.splitlines()
    for line in (
        "field accuracy    : 91.4%  (96/105)",
        "silent-wrong      : 0",
        "catch rate        : 100.0%  (9/9)",
        "PASS: field accuracy 91.4% >= required 90.0%",
        "PASS: silent-wrong fields 0 <= allowed 0",
    ):
        assert line in lines, line


# --------------------------------------------------------------------------- EB11


def _readme() -> str:
    return (REPO / "README.md").read_text(encoding="utf-8")


def _para(text: str, anchor: str) -> str:
    i = text.index(anchor)
    start = text.rfind("\n\n", 0, i) + 2
    end = text.find("\n\n", i)
    return text[start:end if end != -1 else len(text)]


def test_eb11_readme_mcp_paragraph_mentions_error_trace_id():
    para = _para(_readme(), "The tools never raise")
    assert "trace_id" in para
    assert 'status: "error"' in para or 'status:"error"' in para
    assert "started" in para


def test_eb11_readme_cli_exit_codes_mentions_error_trace_id():
    para = _para(_readme(), "Exit codes (both verbs)")
    assert "trace_id" in para
    assert "--batch" in para


def test_eb11_readme_error_contract_names_exc_trace_id():
    para = _para(_readme(), "**Error contract.**")
    assert "exc.trace_id" in para
    assert "exc.data" in para  # iter-111 text kept
