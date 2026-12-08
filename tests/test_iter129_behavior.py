"""Black-box behavioral tests for iter-129: ``_verify`` picks the Critic-skip reason once.

A pure collapse inside ``ReflectivePipeline._verify``: one "Critic didn't speak"
branch (neutral critique + ``critic.skipped`` + ``critic_ran=False``) and one
Critic branch. Every observable output must stay exactly as on HEAD.
Covers Expected Behaviors 1-8 of pm.md.

Isolation contract: tests drive the public package API (ReflectivePipeline,
Generator, Critic, ScriptedLLMClient), the ``reflect_mcp`` logger, the
``decide`` seam in ``reflect_mcp.pipeline`` and the eval script, asserting on
observable output only. No implementation source was read; EB8's structural
checks only count text in the file at test time. The digests below were
captured by running a ``git archive HEAD`` export (8becc38) of the tree before
this change and are fixed literals (no HEAD diff at test time).
"""

from __future__ import annotations

import ast
import hashlib
import json
import logging
import subprocess
import sys
from pathlib import Path

import pytest

import reflect_mcp.pipeline as pipeline_module
from reflect_mcp.critic import Critic, CriticError
from reflect_mcp.generator import Generator
from reflect_mcp.pipeline import ReflectivePipeline
from reflect_mcp.schema import InvoiceData
from reflect_mcp.scripted import ScriptedLLMClient
from tests.conftest import CORRECT_EXTRACTION, SOURCE, critique_all

REPO = Path(__file__).resolve().parents[1]

DOOMED = dict(
    CORRECT_EXTRACTION,
    vendor_name="GLOBEX INC",
    invoice_number="ZZ-0000",
    invoice_date=None,
    subtotal=999.0,
    tax=99.0,
    total=1098.0,
    currency="EUR",
)
# iter 143: the explicit null invoice_date beside a labelled date is now flagged as an omission.
DOOMED_FLAGGED = ["vendor_name", "invoice_number", "invoice_date", "subtotal", "tax", "total", "currency"]

# sha256 of json.dumps(result.model_dump(mode="json") minus trace_id, sort_keys=True),
# captured on the HEAD export (8becc38). Identical for validate and extract.
HEAD_RESULT_SHA256 = {
    1: "0261b9cd6dff6f4c84c9842a778e576c37b957befb519efac6ae544c7885d58e",
    2: "097f02c02ed4da591768d3c3eb9411763fef117a7f4789f1122e27f17479a916",  # re-pinned iter 143
    3: "097f02c02ed4da591768d3c3eb9411763fef117a7f4789f1122e27f17479a916",  # re-pinned iter 143
    4: "31fae402a52550826892ceb282aad7c7fc687cece47f67add1c6fec50b4cf650",
}
# sha1 of `eval/run_eval.py` stdout on the HEAD export (== `make eval` stdout
# minus make's echoed command line).
HEAD_EVAL_STDOUT_SHA1 = "7c62175d5beb49d9f7bdaf43eda67b3cd4b3e8be"  # re-pinned iter 149 (inv-015)

# case -> (record, critic present?)
CASES = {
    1: (CORRECT_EXTRACTION, False),
    2: (DOOMED, False),
    3: (DOOMED, True),
    4: (CORRECT_EXTRACTION, True),
}
MODES = ("validate", "extract")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

class _Capture(logging.Handler):
    def __init__(self) -> None:
        super().__init__(level=logging.DEBUG)
        self.records: list[logging.LogRecord] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.records.append(record)

    def named(self, name: str) -> list[dict]:
        out = []
        for r in self.records:
            if r.getMessage() != name:
                continue
            fields = dict(getattr(r, "fields", {}) or {})
            fields.setdefault("trace_id", getattr(r, "trace_id", None))
            out.append(fields)
        return out


@pytest.fixture
def logcap():
    lg = logging.getLogger("reflect_mcp")
    h = _Capture()
    old = lg.level
    lg.addHandler(h)
    lg.setLevel(logging.DEBUG)
    try:
        yield h
    finally:
        lg.removeHandler(h)
        lg.setLevel(old)


@pytest.fixture
def decide_spy(monkeypatch):
    calls: list[dict] = []
    real = pipeline_module.decide

    def spy(*args, **kwargs):
        calls.append(dict(kwargs))
        return real(*args, **kwargs)

    monkeypatch.setattr(pipeline_module, "decide", spy)
    return calls


def _run(case: int, mode: str):
    data, critic_on = CASES[case]
    critic_client = ScriptedLLMClient([critique_all(0.95, 0.9, summary="looks good")])
    crit = Critic(critic_client) if critic_on else None
    pipe = ReflectivePipeline(Generator(ScriptedLLMClient([json.dumps(data)])), crit)
    if mode == "validate":
        result = pipe.validate(SOURCE, InvoiceData(**data))
    else:
        result = pipe.extract(SOURCE)
    return result, critic_client


def _sha(result) -> str:
    d = result.model_dump(mode="json")
    d.pop("trace_id", None)
    return hashlib.sha256(json.dumps(d, sort_keys=True).encode()).hexdigest()


def _status(result) -> str:
    return getattr(result.status, "value", result.status)


# ---------------------------------------------------------------------------
# EB1: no Critic, normal record
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("mode", MODES)
def test_eb1_no_critic_normal_logs_heuristics_only_once(logcap, mode):
    result, _ = _run(1, mode)
    skipped = logcap.named("critic.skipped")
    assert [s["reason"] for s in skipped] == ["heuristics_only"]
    assert logcap.named("critique.done") == []
    assert _status(result) == "ok"
    assert result.flagged_fields == []
    assert result.critic_summary == ""


@pytest.mark.parametrize("mode", MODES)
def test_eb1_no_critic_normal_result_equals_head(mode):
    result, _ = _run(1, mode)
    assert _sha(result) == HEAD_RESULT_SHA256[1]


# ---------------------------------------------------------------------------
# EB2: no Critic, doomed record -> heuristics_only wins
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("mode", MODES)
def test_eb2_no_critic_doomed_reason_is_heuristics_only(logcap, mode):
    result, _ = _run(2, mode)
    reasons = [s["reason"] for s in logcap.named("critic.skipped")]
    assert reasons == ["heuristics_only"]
    assert "all_fields_doomed" not in reasons
    assert logcap.named("critique.done") == []
    assert _status(result) == "needs_review"
    assert [f.field for f in result.flagged_fields] == DOOMED_FLAGGED


@pytest.mark.parametrize("mode", MODES)
def test_eb2_no_critic_doomed_result_equals_head(mode):
    result, _ = _run(2, mode)
    assert _sha(result) == HEAD_RESULT_SHA256[2]


# ---------------------------------------------------------------------------
# EB3: Critic present, doomed record -> Critic never called
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("mode", MODES)
def test_eb3_critic_doomed_skips_critic(logcap, mode):
    result, critic_client = _run(3, mode)
    skipped = logcap.named("critic.skipped")
    assert [s["reason"] for s in skipped] == ["all_fields_doomed"]
    assert logcap.named("critique.done") == []
    assert _status(result) == "needs_review"
    assert [f.field for f in result.flagged_fields] == DOOMED_FLAGGED
    assert result.critic_summary == ""
    assert len(critic_client.calls) == 0


@pytest.mark.parametrize("mode", MODES)
def test_eb3_critic_doomed_result_equals_head(mode):
    result, _ = _run(3, mode)
    assert _sha(result) == HEAD_RESULT_SHA256[3]


# ---------------------------------------------------------------------------
# EB4: Critic present, normal record -> Critic called once
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("mode", MODES)
def test_eb4_critic_normal_calls_critic_once(logcap, mode):
    result, critic_client = _run(4, mode)
    done = logcap.named("critique.done")
    assert len(done) == 1
    assert done[0]["overall_confidence"] == 0.9
    assert isinstance(done[0]["field_verdicts"], dict)
    assert set(done[0]["field_verdicts"]) == set(CORRECT_EXTRACTION)
    assert logcap.named("critic.skipped") == []
    assert _status(result) == "ok"
    assert result.critic_summary == "looks good"
    assert len(critic_client.calls) == 1


@pytest.mark.parametrize("mode", MODES)
def test_eb4_critic_normal_result_equals_head(mode):
    result, _ = _run(4, mode)
    assert _sha(result) == HEAD_RESULT_SHA256[4]


def test_eb1_to_eb4_skip_and_critic_paths_differ():
    """Two-sided: the pinned digests must actually distinguish the paths."""
    assert HEAD_RESULT_SHA256[1] != HEAD_RESULT_SHA256[4]
    assert _sha(_run(1, "validate")[0]) != _sha(_run(4, "validate")[0])


# ---------------------------------------------------------------------------
# EB5: extract path - CriticError still propagates with data + trace_id
# ---------------------------------------------------------------------------

def test_eb5_extract_critic_error_carries_data_and_trace_id(logcap):
    critic_client = ScriptedLLMClient(["not json", "not json", "not json", "not json"])
    pipe = ReflectivePipeline(
        Generator(ScriptedLLMClient([json.dumps(CORRECT_EXTRACTION)])), Critic(critic_client)
    )
    with pytest.raises(CriticError) as ei:
        pipe.extract(SOURCE)
    exc = ei.value
    data = exc.data
    if hasattr(data, "model_dump"):
        data = data.model_dump(mode="json")
    assert data == CORRECT_EXTRACTION
    assert isinstance(exc.trace_id, str) and exc.trace_id
    started = logcap.named("generate.start")
    assert [s["trace_id"] for s in started] == [exc.trace_id]
    assert len(critic_client.calls) >= 1
    assert logcap.named("critic.skipped") == []
    assert logcap.named("critique.done") == []


# ---------------------------------------------------------------------------
# EB6: gate input unchanged - decide called once with the right critic_ran
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("case,expected", [(1, False), (2, False), (3, False), (4, True)])
@pytest.mark.parametrize("mode", MODES)
def test_eb6_decide_called_once_with_critic_ran(decide_spy, logcap, case, expected, mode):
    result, _ = _run(case, mode)
    assert len(decide_spy) == 1
    assert decide_spy[0].get("critic_ran", True) is expected
    logged = logcap.named("decide.done")
    assert len(logged) == 1
    assert logged[0]["trace_id"] == result.trace_id
    for name in ("critic.skipped", "critique.done"):
        for rec in logcap.named(name):
            assert rec["trace_id"] == result.trace_id


# ---------------------------------------------------------------------------
# EB7: eval unchanged
# ---------------------------------------------------------------------------

def test_eb7_eval_exits_zero_with_head_identical_stdout():
    proc = subprocess.run(
        [sys.executable, str(REPO / "eval" / "run_eval.py")],
        cwd=str(REPO), capture_output=True, text=True, timeout=300,
    )
    assert proc.returncode == 0, proc.stdout[-2000:] + proc.stderr[-2000:]
    assert "PASS: field accuracy" in proc.stdout
    assert hashlib.sha1(proc.stdout.encode()).hexdigest() == HEAD_EVAL_STDOUT_SHA1


# ---------------------------------------------------------------------------
# EB8: structure of pipeline.py
# ---------------------------------------------------------------------------

def _pipeline_text() -> str:
    return Path(pipeline_module.__file__).read_text(encoding="utf-8")


def _verify_source() -> str:
    text = _pipeline_text()
    tree = ast.parse(text)
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef) and node.name == "ReflectivePipeline":
            for item in node.body:
                if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)) and item.name == "_verify":
                    seg = ast.get_source_segment(text, item)
                    assert seg
                    return seg
    raise AssertionError("ReflectivePipeline._verify not found")


def test_eb8_neutral_critique_once_in_verify():
    assert _verify_source().count("_neutral_critique(data)") == 1


def test_eb8_critic_skipped_literal_once_in_file():
    text = _pipeline_text()
    assert text.count('"critic.skipped"') + text.count("'critic.skipped'") == 1


def test_eb8_pipeline_at_most_222_lines():
    """Re-pinned 220 -> 222 in iter 133: `validate` gained the dict/envelope caller-key coercion (#193)."""
    n = len(_pipeline_text().splitlines())
    assert n <= 222, n
