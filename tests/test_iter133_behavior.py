"""Black-box behavioral tests for iter-133 (#193): library ``validate`` takes a dict / envelope.

``ReflectivePipeline.validate(text, data)`` also accepts a plain dict or a stored
result envelope and schema-checks it with the same caller unknown-key rule the
CLI ``--data`` / MCP ``validate`` apply, so a typo key raises
``pydantic.ValidationError`` before any run starts instead of crashing with
``AttributeError`` or returning a silent ``ok``. Covers Expected Behaviors 1-12
of pm.md.

Isolation contract: tests drive the public package API (``build_default_pipeline``,
``ReflectivePipeline``, ``Critic``, ``ScriptedLLMClient``, ``InvoiceData``), the
``reflect_mcp`` logger, the CLI and ``eval/run_eval.py`` as subprocesses, and
README text. No implementation source was read; EB12 only counts lines at test
time. The digests below were captured on a ``git archive HEAD`` export of the
tree before this change and are fixed literals (no HEAD diff at test time).
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import subprocess
import sys
from pathlib import Path

import pytest
from pydantic import ValidationError

from reflect_mcp.critic import Critic, CriticError
from reflect_mcp.pipeline import ReflectivePipeline, build_default_pipeline
from reflect_mcp.schema import ExtractionResult, InvoiceData
from reflect_mcp.scripted import ScriptedLLMClient

REPO = Path(__file__).resolve().parents[1]

SRC = "ACME Corp\nInvoice #A-99\nTotal: $250.00 USD"
GOOD = {"vendor_name": "ACME Corp", "invoice_number": "A-99", "total": 250.0, "currency": "USD"}
TYPO = {"vendr_name": "ACME Corp", "total": 250.0}
KNOWN = "(known: vendor_name, invoice_number, invoice_date, subtotal, tax, total, currency)"
CLI_PREFIX = "Error: --data failed InvoiceData validation: "

# sha256 of json.dumps(validate(SRC, InvoiceData(**GOOD)).model_dump(mode="json")
# minus trace_id, sort_keys=True), heuristics-only, captured on the HEAD export.
HEAD_EB1_SHA256 = "94c7d30fdc2f61c95454ee54c4c7dc2c156ef11a4c4a8fcd235cfb376b7792a6"
# sha1 of `eval/run_eval.py` stdout on the HEAD export (golden set unchanged).
HEAD_EVAL_STDOUT_SHA1 = "7c62175d5beb49d9f7bdaf43eda67b3cd4b3e8be"  # re-pinned iter 149 (inv-015)

REJECTED = {
    "typo": TYPO,
    "env_typo": {"status": "ok", "data": {"totl": 1}},
    "error_envelope": {"status": "error", "error_message": "x"},
    "bool_amount": {"total": True},
    "list": [1],
    "str": "x",
    "none": None,
}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

class _Capture(logging.Handler):
    def __init__(self) -> None:
        super().__init__(level=logging.DEBUG)
        self.records: list[logging.LogRecord] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.records.append(record)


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


def _pipe():
    return build_default_pipeline(generator_enabled=False, critic_enabled=False)


def _dump(result) -> dict:
    d = result.model_dump(mode="json")
    d.pop("trace_id", None)
    return d


def _sha(result) -> str:
    return hashlib.sha256(json.dumps(_dump(result), sort_keys=True).encode()).hexdigest()


def _status(result) -> str:
    return getattr(result.status, "value", result.status)


def _all_grounded() -> str:
    verdicts = [
        {"field": f, "confidence": 0.95, "grounded": True, "rationale": "matches source"}
        for f in ("vendor_name", "invoice_number", "invoice_date", "subtotal", "tax", "total", "currency")
    ]
    return json.dumps({"field_verdicts": verdicts, "overall_confidence": 0.95, "summary": "fine"})


def _hermetic_env() -> dict[str, str]:
    env = {}
    for k, v in os.environ.items():
        if k.startswith(("REFLECT_", "AWS_")) or k.endswith(("_KEY", "_BASE_URL", "_TOKEN")):
            continue
        env[k] = v
    return env


def _golden_rows() -> list[dict]:
    rows = []
    with open(REPO / "eval" / "golden" / "dataset.jsonl", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                rows.append(json.loads(line))
    return rows


GOLDEN = _golden_rows()


def _readme() -> str:
    return (REPO / "README.md").read_text(encoding="utf-8")


# ---------------------------------------------------------------------------
# EB1: model passthrough unchanged
# ---------------------------------------------------------------------------

def test_eb1_model_passthrough_ok():
    r = _pipe().validate(SRC, InvoiceData(**GOOD))
    assert _status(r) == "ok"


def test_eb1_model_passthrough_equals_head():
    r = _pipe().validate(SRC, InvoiceData(**GOOD))
    assert _sha(r) == HEAD_EB1_SHA256


# ---------------------------------------------------------------------------
# EB2: dict accepted
# ---------------------------------------------------------------------------

def test_eb2_dict_accepted_returns_result():
    r = _pipe().validate(SRC, GOOD)
    assert isinstance(r, ExtractionResult)
    assert isinstance(r.data, InvoiceData)
    assert r.data.vendor_name == "ACME Corp"
    assert r.data.total == 250.0
    assert _status(r) == "ok"


def test_eb2_dict_equals_model_result():
    p = _pipe()
    assert _dump(p.validate(SRC, GOOD)) == _dump(p.validate(SRC, InvoiceData(**GOOD)))
    assert _sha(p.validate(SRC, GOOD)) == HEAD_EB1_SHA256


def test_eb2_dict_input_not_mutated():
    d = dict(GOOD)
    _pipe().validate(SRC, d)
    assert d == GOOD


# ---------------------------------------------------------------------------
# EB3: stored ok-envelope unwrapped
# ---------------------------------------------------------------------------

def test_eb3_envelope_unwrapped():
    p = _pipe()
    r = p.validate(SRC, {"status": "ok", "data": GOOD})
    assert isinstance(r.data, InvoiceData)
    assert r.data.vendor_name == "ACME Corp"
    assert _dump(r) == _dump(p.validate(SRC, GOOD))


def test_eb3_saved_result_row_reverifies():
    """A full saved result (model_dump of an earlier run) is an envelope too."""
    p = _pipe()
    saved = json.loads(p.validate(SRC, InvoiceData(**GOOD)).model_dump_json())
    r = p.validate(SRC, saved)
    assert _dump(r) == _dump(p.validate(SRC, GOOD))


# ---------------------------------------------------------------------------
# EB4: typo key raises
# ---------------------------------------------------------------------------

def test_eb4_typo_key_raises_naming_key_and_known_fields():
    with pytest.raises(ValidationError) as ei:
        _pipe().validate(SRC, TYPO)
    assert f"unknown field(s): vendr_name {KNOWN}" in str(ei.value)


def test_eb4_typo_inside_envelope_raises():
    with pytest.raises(ValidationError) as ei:
        _pipe().validate(SRC, {"status": "ok", "data": {"totl": 1}})
    assert "unknown field(s): totl" in str(ei.value)


def test_eb4_envelope_own_keys_exempt_control():
    """Control: envelope keys (status/notes/...) are not typos; only inner data is checked."""
    r = _pipe().validate(SRC, {"status": "ok", "notes": "n", "flagged_fields": [], "data": GOOD})
    assert _status(r) == "ok"


# ---------------------------------------------------------------------------
# EB5: CLI parity
# ---------------------------------------------------------------------------

def test_eb5_message_matches_cli_stderr(tmp_path):
    with pytest.raises(ValidationError) as ei:
        _pipe().validate(SRC, TYPO)
    f = tmp_path / "invoice.txt"
    f.write_text(SRC, encoding="utf-8")
    proc = subprocess.run(
        [sys.executable, "-m", "reflect_mcp", "validate", "--file", str(f),
         "--data", json.dumps(TYPO), "--heuristics-only"],
        cwd=str(tmp_path), capture_output=True, text=True, timeout=120,
        env=_hermetic_env(),
    )
    assert proc.returncode == 2, proc.stderr
    idx = proc.stderr.find(CLI_PREFIX)
    assert idx >= 0, proc.stderr
    cli_text = proc.stderr[idx + len(CLI_PREFIX):].rstrip()
    assert str(ei.value).rstrip() == cli_text


# ---------------------------------------------------------------------------
# EB6: other bad inputs raise ValidationError, never AttributeError
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("name", sorted(REJECTED))
def test_eb6_bad_input_raises_validation_error(name):
    try:
        _pipe().validate(SRC, REJECTED[name])
    except ValidationError:
        return
    except Exception as exc:  # noqa: BLE001
        pytest.fail(f"{name}: raised {type(exc).__name__}: {exc}")
    pytest.fail(f"{name}: no exception raised")


def test_eb6_error_envelope_message():
    with pytest.raises(ValidationError) as ei:
        _pipe().validate(SRC, REJECTED["error_envelope"])
    assert "has no data object to verify" in str(ei.value)


def test_eb6_bool_amount_message():
    with pytest.raises(ValidationError) as ei:
        _pipe().validate(SRC, REJECTED["bool_amount"])
    assert "not a JSON boolean" in str(ei.value)


def test_eb6_numeric_amount_control():
    """Control: a real number amount in a dict is accepted (the bool rule is not a blanket refusal)."""
    r = _pipe().validate(SRC, {"total": 250.0})
    assert r.data.total == 250.0


# ---------------------------------------------------------------------------
# EB7: rejected input starts no run
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("name", sorted(REJECTED))
def test_eb7_rejected_input_logs_nothing_and_calls_no_critic(logcap, name):
    client = ScriptedLLMClient([_all_grounded()])
    p = ReflectivePipeline(None, Critic(client))
    with pytest.raises(ValidationError) as ei:
        p.validate(SRC, REJECTED[name])
    assert logcap.records == [], [r.getMessage() for r in logcap.records]
    assert not hasattr(ei.value, "trace_id")
    assert len(client.calls) == 0


def test_eb7_accepted_dict_does_log_control(logcap):
    """Control: the capture handler sees a real run's validate.start."""
    _pipe().validate(SRC, GOOD)
    assert "validate.start" in [r.getMessage() for r in logcap.records]


# ---------------------------------------------------------------------------
# EB8: Critic path parity
# ---------------------------------------------------------------------------

def test_eb8_critic_dict_and_model_equal_one_call_each():
    c1 = ScriptedLLMClient([_all_grounded()])
    r1 = ReflectivePipeline(None, Critic(c1)).validate(SRC, GOOD)
    c2 = ScriptedLLMClient([_all_grounded()])
    r2 = ReflectivePipeline(None, Critic(c2)).validate(SRC, InvoiceData(**GOOD))
    assert len(c1.calls) == 1
    assert len(c2.calls) == 1
    assert _dump(r1) == _dump(r2)
    assert r1.critic_summary == "fine"


def test_eb8_critic_envelope_one_call():
    c = ScriptedLLMClient([_all_grounded()])
    r = ReflectivePipeline(None, Critic(c)).validate(SRC, {"status": "ok", "data": GOOD})
    assert len(c.calls) == 1
    assert r.data.vendor_name == "ACME Corp"


# ---------------------------------------------------------------------------
# EB9: golden-derived coverage
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("row", GOLDEN, ids=[r["id"] for r in GOLDEN])
def test_eb9_golden_dict_equals_model(row):
    p = _pipe()
    a = p.validate(row["text"], row["expected"])
    b = p.validate(row["text"], InvoiceData(**row["expected"]))
    assert _status(a) == _status(b)
    assert a.flagged_fields == b.flagged_fields
    assert a.overall_confidence == b.overall_confidence


@pytest.mark.parametrize("row", GOLDEN, ids=[r["id"] for r in GOLDEN])
def test_eb9_golden_every_renamed_key_raises(row):
    p = _pipe()
    keys = list(row["expected"])
    assert keys, row["id"]
    for k in keys:
        bad = {(f"{kk}x" if kk == k else kk): v for kk, v in row["expected"].items()}
        with pytest.raises(ValidationError) as ei:
            p.validate(row["text"], bad)
        assert f"{k}x" in str(ei.value), (row["id"], k)


def test_eb9_golden_has_rows():
    assert len(GOLDEN) >= 13


# ---------------------------------------------------------------------------
# EB10: library error contract intact
# ---------------------------------------------------------------------------

def test_eb10_critic_error_from_dict_validate():
    c = ScriptedLLMClient(["not json", "still not json"])
    p = ReflectivePipeline(None, Critic(c, max_retries=1))
    with pytest.raises(CriticError) as ei:
        p.validate(SRC, GOOD)
    assert ei.value.data is None
    assert isinstance(ei.value.trace_id, str)
    assert ei.value.trace_id
    assert len(c.calls) == 2


# ---------------------------------------------------------------------------
# EB11: docs
# ---------------------------------------------------------------------------

def test_eb11_readme_says_dict_or_envelope_accepted():
    text = _readme()
    assert ".validate(text, data)` accepts an `InvoiceData` or a dict / stored result envelope" in text


def test_eb11_readme_says_same_unknown_key_check_raises_validation_error():
    text = _readme()
    assert "same unknown-key check as CLI `--data`" in text
    assert "pydantic.ValidationError" in text


def test_eb11_readme_recipe_uses_validate_exc_data():
    text = _readme()
    assert "pipeline.validate(text, exc.data)" in text
    assert "InvoiceData.model_validate(exc.data)" not in text


# ---------------------------------------------------------------------------
# EB12: size pins + eval byte-identical
# ---------------------------------------------------------------------------

def test_eb12_pipeline_at_most_222_lines():
    n = len((REPO / "src" / "reflect_mcp" / "pipeline.py").read_text(encoding="utf-8").splitlines())
    assert n <= 222, n


def test_eb12_eval_exits_zero_with_head_identical_stdout():
    proc = subprocess.run(
        [sys.executable, str(REPO / "eval" / "run_eval.py")],
        cwd=str(REPO), capture_output=True, text=True, timeout=300,
        env=_hermetic_env(),
    )
    assert proc.returncode == 0, proc.stdout[-2000:] + proc.stderr[-2000:]
    assert "91.4%" in proc.stdout  # iter 149: inv-015
    assert hashlib.sha1(proc.stdout.encode()).hexdigest() == HEAD_EVAL_STDOUT_SHA1
