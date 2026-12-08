"""Black-box behavioral tests for iter-135 (roadmap #204): the Generator
accepts a near-miss amount whose minus sign comes BEFORE the currency marker
(``"-$108.00"``, ``"-€1,234.50"``, ``"-USD 108.00"``) on its FIRST reply, as a
negative float, instead of paying a second Generator call for it.

Covers EB1-EB9 (+ the file-level part of EB10) from pm.md. EB1/EB2/EB6a/EB7 are
the discriminators (2 calls on the pre-change tree); the rest are preservation
checks, green on both trees.

Cost is counted through the client seam (``len(c.calls)``), never wall-clock
(H2). Eval identity is pinned through fixed literals (frozen golden sha, eval
stdout sha1), never a HEAD commit sha (H1).

Isolation contract: only public interfaces are driven (Generator,
ScriptedLLMClient, InvoiceData, ReflectivePipeline, the ``python -m
reflect_mcp`` CLI and ``eval/run_eval.py``); no network, no secrets.
"""

from __future__ import annotations

import ast
import hashlib
import json
import logging
import os
import subprocess
import sys
from pathlib import Path

import pytest
from pydantic import ValidationError

from reflect_mcp.generator import Generator
from reflect_mcp.pipeline import ReflectivePipeline
from reflect_mcp.schema import InvoiceData
from reflect_mcp.scripted import ScriptedLLMClient
from tests._golden import FROZEN_EVAL_SHA256, frozen_eval_sha256, frozen_rows

REPO = Path(__file__).resolve().parents[1]

# sha1 of `eval/run_eval.py` stdout measured on a HEAD export (same literal as
# the iter-129/131/134 pins; golden set unchanged) -- fixed literal (H1).
HEAD_EVAL_STDOUT_SHA1 = "7c62175d5beb49d9f7bdaf43eda67b3cd4b3e8be"  # re-pinned iter 149 (inv-015)

GOOD = {
    "vendor_name": "Acme Ltd",
    "invoice_number": "INV-1001",
    "invoice_date": "2024-03-15",
    "subtotal": 1143.06,
    "tax": 91.44,
    "total": 1234.50,
    "currency": "USD",
}
# Distinct second reply: a call-2 result can never pass for a call-1 coercion.
SECOND = dict(GOOD, vendor_name="Second Reply Co", total=9999.0)

SRC = (
    "Acme Ltd\n"
    "Invoice No: INV-1001\n"
    "Date: 2024-03-15\n"
    "Subtotal: $1,143.06\n"
    "Tax: $91.44\n"
    "Total: $1,234.50\n"
    "Currency: USD\n"
)

CREDIT_SRC = (
    "Acme Ltd\nCredit Note No: CN-7\nDate: 2024-03-15\n"
    "Subtotal: -$100.00\nTax: -$8.00\nTotal: -$108.00\nCurrency: USD\n"
)
CREDIT_BASE = {
    "vendor_name": "Acme Ltd",
    "invoice_number": "CN-7",
    "invoice_date": "2024-03-15",
    "currency": "USD",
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

    def stage(self, name: str) -> list[dict]:
        return [
            dict(getattr(r, "fields", {}) or {})
            for r in self.records
            if (getattr(r, "fields", {}) or {}).get("stage") == name
        ]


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


def _probe(first: dict, src: str = SRC):
    c = ScriptedLLMClient([json.dumps(first), json.dumps(SECOND)])
    out = Generator(c).generate(src)
    return out, c


def _assert_one_call(out: InvoiceData, c: ScriptedLLMClient, logcap=None) -> None:
    assert len(c.calls) == 1, f"expected 1 paid Generator call, got {len(c.calls)}"
    assert out.vendor_name == GOOD["vendor_name"], "result did not come from reply 1"
    if logcap is not None:
        assert logcap.stage("generate.retry") == []


def _assert_two_calls(out: InvoiceData, c: ScriptedLLMClient) -> None:
    assert len(c.calls) == 2, f"expected a retry (2 calls), got {len(c.calls)}"
    assert out.vendor_name == SECOND["vendor_name"]
    assert out.total == SECOND["total"]


def _cli_env() -> dict[str, str]:
    env = {
        k: v for k, v in os.environ.items()
        if not (k.startswith("REFLECT_") or k.endswith(("_API_KEY", "_KEY", "_TOKEN", "_BASE_URL"))
                or k.startswith("AWS_"))
    }
    env["PYTHONIOENCODING"] = "utf-8"
    return env


# ---------------------------------------------------------------------------
# EB1: sign before marker, total -> 1 call
# ---------------------------------------------------------------------------

SIGN_FIRST = [
    ("-$108.00", -108.0),
    ("-€1,234.50", -1234.5),
    ("-USD 108.00", -108.0),
    ("-£1 234.50", -1234.5),
    ("-¥500", -500.0),
    ("-EUR108.00", -108.0),
    ("-$1,234.50 USD", -1234.5),
]


@pytest.mark.parametrize("value,expected", SIGN_FIRST, ids=lambda v: repr(v))
def test_eb1_sign_before_marker_total_one_call(value, expected, logcap):
    out, c = _probe(dict(GOOD, total=value))
    _assert_one_call(out, c, logcap)
    assert out.total == expected
    assert isinstance(out.total, float)
    # control: the same capture handler does see generate.retry on a retrying reply
    out2, c2 = _probe(dict(GOOD, total="N/A"))
    _assert_two_calls(out2, c2)
    assert len(logcap.stage("generate.retry")) == 1


# ---------------------------------------------------------------------------
# EB2: subtotal and tax too
# ---------------------------------------------------------------------------

def test_eb2_sign_before_marker_all_amount_fields_one_call(logcap):
    out, c = _probe(dict(GOOD, subtotal="-$100.00", tax="-$8.00", total="-$108.00"))
    _assert_one_call(out, c, logcap)
    assert (out.subtotal, out.tax, out.total) == (-100.0, -8.0, -108.0)
    # other fields untouched
    assert out.invoice_number == GOOD["invoice_number"]
    assert str(out.invoice_date) == GOOD["invoice_date"]
    assert out.currency == GOOD["currency"]


@pytest.mark.parametrize("field", ["subtotal", "tax"])
def test_eb2_single_field_sign_first_one_call(field, logcap):
    out, c = _probe(dict(GOOD, **{field: "-€91.44"}))
    _assert_one_call(out, c, logcap)
    assert getattr(out, field) == -91.44


# ---------------------------------------------------------------------------
# EB3: already-accepted forms unchanged
# ---------------------------------------------------------------------------

ALREADY_OK = [
    ("$-108.00", -108.0),
    ("USD -108.00", -108.0),
    ("-108.00 USD", -108.0),
    ("-1,234.50", -1234.5),
    ("$1,234.50", 1234.5),
    ("1,234.50", 1234.5),
]


@pytest.mark.parametrize("value,expected", ALREADY_OK, ids=lambda v: repr(v))
def test_eb3_already_accepted_forms_unchanged(value, expected, logcap):
    out, c = _probe(dict(GOOD, total=value))
    _assert_one_call(out, c, logcap)
    assert out.total == expected


# ---------------------------------------------------------------------------
# EB4: at most one sign, no gap between sign and marker -> still 2 calls
# ---------------------------------------------------------------------------

STILL_RETRY = [
    "-$-108.00",
    "--$108.00",
    "$--108.00",
    "-USD-108.00",
    "- $108.00",
    "-$ 108.00",
    "-$$108.00",
    "-(1,234.50)",
    "-usd 108.00",
    "-US$108.00",
    "-$1,234",
    "$108.00-",
    "-1.234,50 EUR",
]


@pytest.mark.parametrize("value", STILL_RETRY, ids=lambda v: repr(v))
def test_eb4_double_sign_or_gap_still_two_calls(value, logcap):
    out, c = _probe(dict(GOOD, total=value))
    _assert_two_calls(out, c)
    assert len(logcap.stage("generate.retry")) == 1


@pytest.mark.parametrize("field", ["subtotal", "tax"])
def test_eb4_double_sign_in_other_amount_fields_still_two_calls(field):
    out, c = _probe(dict(GOOD, **{field: "-$-8.00"}))
    _assert_two_calls(out, c)


# ---------------------------------------------------------------------------
# EB5: iter-130 out-of-scope forms unchanged; the single intended re-pin
# ---------------------------------------------------------------------------

def _iter130_out_of_scope() -> list[str]:
    tree = ast.parse((REPO / "tests" / "test_iter130_behavior.py").read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == "OUT_OF_SCOPE" for t in node.targets
        ):
            return list(ast.literal_eval(node.value))
    raise AssertionError("OUT_OF_SCOPE not found in tests/test_iter130_behavior.py")


def test_eb5_iter130_out_of_scope_repinned_once():
    oos = _iter130_out_of_scope()
    assert "-$1,234.50" not in oos
    # the rest of the iter-130 list is still there
    for v in ("1,234", "1.234,50", "(1,234.50)", "usd 1,234.50", "US$1,234.50", "$ 1,234.50", "N/A", ""):
        assert v in oos


@pytest.mark.parametrize("value", [
    "1,234", "1 234", "1.234,50", "1,234,50", "(1,234.50)", "usd 1,234.50",
    "US$1,234.50", "$ 1,234.50", "12,34.50", "N/A", "", "1,234.50.00",
    "1\u00a0234.50", "1\u2009234.50", "$$1,234.50", "USDD 1,234.50", "US 1,234.50",
], ids=lambda v: repr(v))
def test_eb5_iter130_forms_still_two_calls(value, logcap):
    out, c = _probe(dict(GOOD, total=value))
    _assert_two_calls(out, c)
    assert len(logcap.stage("generate.retry")) == 1


def test_eb5_iter130_lists_still_two_calls_read_live(logcap):
    for value in _iter130_out_of_scope():
        out, c = _probe(dict(GOOD, total=value))
        _assert_two_calls(out, c)
    assert len(logcap.stage("generate.retry")) == len(_iter130_out_of_scope())


# ---------------------------------------------------------------------------
# EB6: verification still applies end to end
# ---------------------------------------------------------------------------

def _extract(reply: dict):
    c = ScriptedLLMClient([json.dumps(reply), json.dumps(dict(SECOND, invoice_number="CN-7"))])
    res = ReflectivePipeline(Generator(c), None).extract(CREDIT_SRC)
    return res, c


def test_eb6a_sign_first_credit_note_ok_in_one_call():
    res, c = _extract(dict(CREDIT_BASE, subtotal="-$100.00", tax="-$8.00", total="-$108.00"))
    assert len(c.calls) == 1, f"expected 1 paid call, got {len(c.calls)}"
    assert res.status == "ok", res
    assert res.data.vendor_name == "Acme Ltd"
    assert res.data.total == -108.0
    assert res.data.subtotal == -100.0
    assert res.data.tax == -8.0
    assert res.flagged_fields == []


def test_eb6b_dropped_minus_still_flagged():
    res, c = _extract(dict(CREDIT_BASE, subtotal="$100.00", tax="$8.00", total="$108.00"))
    assert len(c.calls) == 1
    assert res.status == "needs_review"
    assert "total" in [f.field for f in res.flagged_fields]


def test_eb6c_coerced_equals_numeric_reply():
    coerced, cc = _extract(dict(CREDIT_BASE, subtotal="-$100.00", tax="-$8.00", total="-$108.00"))
    numeric, nc = _extract(dict(CREDIT_BASE, subtotal=-100.0, tax=-8.0, total=-108.0))
    assert len(nc.calls) == 1
    assert len(cc.calls) == 1
    assert coerced.status == numeric.status == "ok"
    assert coerced.data.model_dump() == numeric.data.model_dump()
    assert [f.model_dump() for f in coerced.flagged_fields] == [
        f.model_dump() for f in numeric.flagged_fields
    ]


# ---------------------------------------------------------------------------
# EB7: golden-derived coverage
# ---------------------------------------------------------------------------

AMOUNTS = ("subtotal", "tax", "total")


def _two_decimals(v: float) -> bool:
    return round(v, 2) == v


GOLDEN_CASES = [
    r for r in frozen_rows()
    if any(r["expected"].get(k) is not None for k in AMOUNTS)
    and all(
        r["expected"].get(k) is None or (_two_decimals(r["expected"][k]) and r["expected"][k] >= 0)
        for k in AMOUNTS
    )
]


def test_eb7_golden_case_set_is_nonempty():
    assert len(GOLDEN_CASES) >= 4, [r["id"] for r in GOLDEN_CASES]


@pytest.mark.parametrize("row", GOLDEN_CASES, ids=lambda r: r["id"])
def test_eb7_golden_sign_first_rewrite_one_call(row):
    exp = dict(row["expected"])
    reply = dict(exp)
    for k in AMOUNTS:
        if exp.get(k) is not None:
            reply[k] = f"-${exp[k]:,.2f}"
    second = dict(exp, vendor_name="Second Reply Co")
    c = ScriptedLLMClient([json.dumps(reply), json.dumps(second)])
    out = Generator(c).generate(row["text"])
    assert len(c.calls) == 1, f"{row['id']}: expected 1 call, got {len(c.calls)}"
    got = out.model_dump(mode="json")
    for k, v in exp.items():
        if k in AMOUNTS and v is not None:
            assert got[k] == -v, (row["id"], k, got[k])
        else:
            assert got[k] == v, (row["id"], k, got[k])


# ---------------------------------------------------------------------------
# EB8: caller paths stay strict
# ---------------------------------------------------------------------------

def test_eb8_schema_rejects_sign_first_string():
    with pytest.raises(ValidationError):
        InvoiceData.model_validate(dict(CREDIT_BASE, total="-$108.00"))
    # control: plain negative float is fine
    assert InvoiceData.model_validate(dict(CREDIT_BASE, total=-108.0)).total == -108.0


def test_eb8_cli_validate_data_stays_strict(tmp_path):
    f = tmp_path / "credit.txt"
    f.write_text(CREDIT_SRC, encoding="utf-8")
    data = dict(CREDIT_BASE, total="-$108.00")
    proc = subprocess.run(
        [sys.executable, "-m", "reflect_mcp", "validate", "--heuristics-only",
         "--file", str(f), "--data", json.dumps(data)],
        capture_output=True, env=_cli_env(), cwd=str(tmp_path), timeout=120,
    )
    err = proc.stderr.decode("utf-8", "replace")
    assert proc.returncode == 2, err
    assert "total" in err
    assert "input_value='-$108.00'" in err


# ---------------------------------------------------------------------------
# EB9: eval unchanged
# ---------------------------------------------------------------------------

def test_eb9_frozen_eval_sha_matches():
    assert frozen_eval_sha256() == FROZEN_EVAL_SHA256


def test_eb9_eval_exits_zero_with_head_identical_stdout():
    proc = subprocess.run(
        [sys.executable, str(REPO / "eval" / "run_eval.py")],
        cwd=str(REPO), capture_output=True, text=True, timeout=300, env=_cli_env(),
    )
    assert proc.returncode == 0, proc.stdout[-2000:] + proc.stderr[-2000:]
    assert hashlib.sha1(proc.stdout.encode()).hexdigest() == HEAD_EVAL_STDOUT_SHA1


# ---------------------------------------------------------------------------
# EB10 (file-level part): the iter-134 pre-commit diff pin is gone
# ---------------------------------------------------------------------------

def test_eb10_iter134_diff_pin_removed_others_kept():
    text = (REPO / "tests" / "test_iter134_behavior.py").read_text(encoding="utf-8")
    names = {n.name for n in ast.parse(text).body if isinstance(n, ast.FunctionDef)}
    assert "test_eb9_diff_confined_to_heuristics" not in names
    assert "test_eb10_eval_exits_zero_with_head_identical_stdout" in names
    assert any(n.startswith("test_eb7") for n in names)
    assert any(n.startswith("test_eb8") for n in names)
