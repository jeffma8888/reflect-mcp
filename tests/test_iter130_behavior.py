"""Black-box behavioral tests for iter-130 (roadmap #161): the Generator
accepts a near-miss amount string (``"$1,234.50"``, ``"USD 1,234.50"``,
``"1 234.50"`` ...) for ``subtotal``/``tax``/``total`` on its FIRST reply,
instead of paying a second Generator call (plus back-off) for it.

Covers EB1-EB9 from pm.md. EB1-EB3 are the discriminators: on the pre-change
tree each in-scope form cost ``len(client.calls) == 2`` and the result came from
the second reply. EB4-EB9 are preservation checks, green on both trees.

Cost is counted through the client seam (``len(c.calls)``, ``c.remaining``),
never wall-clock (H2). Eval identity is pinned through the frozen golden subset
(tests/_golden.py), never a HEAD sha (H1).

Isolation contract: only public interfaces are driven (Generator,
ScriptedLLMClient, InvoiceData, ReflectivePipeline, tools.validate_tool and the
``python -m reflect_mcp`` CLI); no network, no secrets.
"""

from __future__ import annotations

import json
import logging
import os
import subprocess
import sys
from pathlib import Path

import pytest
from pydantic import ValidationError

from reflect_mcp import tools
from reflect_mcp.generator import Generator
from reflect_mcp.pipeline import ReflectivePipeline
from reflect_mcp.schema import InvoiceData
from reflect_mcp.scripted import ScriptedLLMClient
from tests._golden import FROZEN_EVAL_SHA256, frozen_eval_sha256

REPO = Path(__file__).resolve().parents[1]

GOOD = {
    "vendor_name": "Acme Ltd",
    "invoice_number": "INV-1001",
    "invoice_date": "2024-03-15",
    "subtotal": 1143.06,
    "tax": 91.44,
    "total": 1234.50,
    "currency": "USD",
}
# A second reply that is distinguishable from any coerced first reply, so a
# result that came from call 2 can never be mistaken for a call-1 coercion.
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
SRC_WRONG_TOTAL = SRC.replace("Total: $1,234.50", "Total: $1,243.50")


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


def _probe(first: dict, second: dict | None = None):
    """Generate with a two-reply script; return (result, client)."""
    c = ScriptedLLMClient([json.dumps(first), json.dumps(second if second is not None else SECOND)])
    out = Generator(c).generate(SRC)
    return out, c


def _assert_one_call(c: ScriptedLLMClient) -> None:
    assert len(c.calls) == 1, f"expected 1 paid Generator call, got {len(c.calls)}"
    assert c.remaining == 1


def _assert_two_calls(out: InvoiceData, c: ScriptedLLMClient) -> None:
    assert len(c.calls) == 2, f"expected HEAD's 2 calls, got {len(c.calls)}"
    assert c.remaining == 0
    # result came from the second reply
    assert out.vendor_name == SECOND["vendor_name"]
    assert out.total == SECOND["total"]


# ---------------------------------------------------------------------------
# EB1: in-scope forms accepted on call 1
# ---------------------------------------------------------------------------

IN_SCOPE = [
    "1,234.50",
    "$1,234.50",
    "£1,234.50",
    "€1,234.50",
    "¥1,234.50",
    "USD 1,234.50",
    "USD1,234.50",
    "1 234.50",
    "1234.5 USD",
    "$1234.50",
    "$1,234.50 USD",
    " 1,234.50 ",
]


@pytest.mark.parametrize("value", IN_SCOPE)
def test_eb1_in_scope_total_one_call(value, logcap):
    out, c = _probe(dict(GOOD, total=value))
    _assert_one_call(c)
    assert isinstance(out, InvoiceData)
    assert out.total == 1234.5
    assert isinstance(out.total, float)
    assert out.vendor_name == "Acme Ltd"
    assert logcap.stage("generate.retry") == []


# Grammar generalisation (EB1 "more generally"): other values in the grammar.
GRAMMAR_EXTRA = [
    ("1,234,567.89", 1234567.89),
    ("1 234 567.89", 1234567.89),
    ("EUR 12.5", 12.5),
    ("GBP12", 12.0),
    ("12 JPY", 12.0),
    ("12JPY", 12.0),
    ("€0.99", 0.99),
    ("$-5.25", -5.25),
    ("¥1234", 1234.0),
    ("CHF 999.999", 999.999),
]


@pytest.mark.parametrize("value,expected", GRAMMAR_EXTRA)
def test_eb1_grammar_examples_one_call(value, expected, logcap):
    out, c = _probe(dict(GOOD, total=value))
    _assert_one_call(c)
    assert out.total == pytest.approx(expected, abs=1e-9)
    assert logcap.stage("generate.retry") == []


def test_eb1_non_ascii_digits_keep_head_behaviour():
    # ASCII digits only: Arabic-Indic digits are outside the grammar and keep
    # HEAD behaviour (measured on a pre-change export: 2 calls).
    out, c = _probe(dict(GOOD, total="\u0661\u0662\u0663\u0664.\u0665"))
    _assert_two_calls(out, c)


# ---------------------------------------------------------------------------
# EB2: sign kept
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("value", ["-1,234.50", "USD -1,234.50"])
def test_eb2_sign_kept(value, logcap):
    out, c = _probe(dict(GOOD, total=value))
    _assert_one_call(c)
    assert out.total == -1234.5
    assert logcap.stage("generate.retry") == []


# ---------------------------------------------------------------------------
# EB3: all three amount fields; non-amount fields never coerced
# ---------------------------------------------------------------------------

def test_eb3_all_three_amount_fields_one_call(logcap):
    out, c = _probe(dict(GOOD, subtotal="$1,143.06", tax="$91.44", total="$1,234.50"))
    _assert_one_call(c)
    assert (out.subtotal, out.tax, out.total) == (1143.06, 91.44, 1234.5)
    assert logcap.stage("generate.retry") == []


@pytest.mark.parametrize("field,value,expected", [
    ("subtotal", "USD 1,143.06", 1143.06),
    ("subtotal", "1 143.06", 1143.06),
    ("tax", "€91.44", 91.44),
    ("tax", "91.44 USD", 91.44),
])
def test_eb3_each_amount_field_alone(field, value, expected):
    out, c = _probe(dict(GOOD, **{field: value}))
    _assert_one_call(c)
    assert getattr(out, field) == expected
    assert out.total == 1234.5


def test_eb3_int_invoice_number_still_two_calls(logcap):
    out, c = _probe(dict(GOOD, invoice_number=1001))
    _assert_two_calls(out, c)
    assert len(logcap.stage("generate.retry")) == 1


@pytest.mark.parametrize("field,value", [
    ("vendor_name", 1234.5),
    ("invoice_date", 20240315),
    ("currency", 840),
])
def test_eb3_other_non_amount_fields_not_coerced(field, value):
    out, c = _probe(dict(GOOD, **{field: value}))
    _assert_two_calls(out, c)


def test_eb3_currency_string_is_not_rewritten():
    # A currency-looking non-amount field must pass through verbatim.
    out, c = _probe(dict(GOOD, currency="USD", vendor_name="$1,234.50 Holdings"))
    _assert_one_call(c)
    assert out.vendor_name == "$1,234.50 Holdings"
    assert out.currency == "USD"


# ---------------------------------------------------------------------------
# EB4: out-of-scope forms keep HEAD behaviour (2 calls)
# ---------------------------------------------------------------------------

OUT_OF_SCOPE = [
    "1,234",
    "1 234",
    "1.234,50",
    "1,234,50",
    "(1,234.50)",
    "-$1,234.50",
    "usd 1,234.50",
    "US$1,234.50",
    "$ 1,234.50",
    "12,34.50",
    "N/A",
    "",
    "1,234.50.00",
    True,
]


@pytest.mark.parametrize("value", OUT_OF_SCOPE, ids=lambda v: repr(v))
def test_eb4_out_of_scope_total_two_calls(value, logcap):
    out, c = _probe(dict(GOOD, total=value))
    _assert_two_calls(out, c)
    assert len(logcap.stage("generate.retry")) == 1


@pytest.mark.parametrize("value", [
    "1\u00a0234.50",      # NBSP group separator (non-ASCII space)
    "1\u2009234.50",      # thin space
    "$$1,234.50",
    "USDD 1,234.50",
    "US 1,234.50",
    "1,234.50 usd",
    "1,234.50  USD",      # two spaces before suffix
    "USD  1,234.50",      # two spaces after prefix
    "1234,50",
    "1,2345.50",
    "--1,234.50",
], ids=lambda v: repr(v))
def test_eb4_more_out_of_grammar_forms_two_calls(value):
    out, c = _probe(dict(GOOD, total=value))
    _assert_two_calls(out, c)


def test_eb4_out_of_scope_subtotal_and_tax_two_calls():
    out, c = _probe(dict(GOOD, subtotal="1.143,06"))
    _assert_two_calls(out, c)
    out, c = _probe(dict(GOOD, tax="(91.44)"))
    _assert_two_calls(out, c)


def test_eb4_one_bad_amount_among_good_still_retries():
    # One coercible and one out-of-scope amount: the reply is still rejected.
    out, c = _probe(dict(GOOD, subtotal="$1,143.06", total="1.234,50"))
    _assert_two_calls(out, c)


# ---------------------------------------------------------------------------
# EB5: already-valid values untouched
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("value,expected", [
    (1234.5, 1234.5),
    ("1234.50", 1234.5),
    (None, None),
    (1234, 1234.0),
])
def test_eb5_valid_values_untouched(value, expected, logcap):
    out, c = _probe(dict(GOOD, total=value))
    _assert_one_call(c)
    assert out.total == expected
    assert out == InvoiceData.model_validate(dict(GOOD, total=value))
    assert logcap.stage("generate.retry") == []


def test_eb5_good_reply_identical_result():
    out, c = _probe(GOOD)
    _assert_one_call(c)
    assert out == InvoiceData.model_validate(GOOD)
    assert out.model_dump() == InvoiceData.model_validate(GOOD).model_dump()


def test_eb5_coerced_equals_numeric_reply():
    coerced, _ = _probe(dict(GOOD, subtotal="$1,143.06", tax="$91.44", total="USD 1,234.50"))
    numeric, _ = _probe(GOOD)
    assert coerced.model_dump() == numeric.model_dump()


# ---------------------------------------------------------------------------
# EB6: callers stay strict
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("value", ["1,234.50", "$1,234.50", "USD 1,234.50", "1 234.50"])
def test_eb6_model_validate_still_strict(value):
    with pytest.raises(ValidationError):
        InvoiceData.model_validate({"total": value})


def test_eb6_mcp_validate_tool_error_envelope():
    data = {"vendor_name": "Acme Ltd", "total": "$1,234.50"}
    got = tools.validate_tool(SRC, dict(data), None, None, True)
    got.pop("trace_id", None)
    assert set(got) == {"status", "error_message"}
    assert got["status"] == "error"
    msg = got["error_message"]
    assert msg.startswith("data failed InvoiceData validation: 1 validation error for InvoiceData\ntotal\n")
    assert "input_value='$1,234.50'" in msg


def _cli_env() -> dict[str, str]:
    env = {
        k: v
        for k, v in os.environ.items()
        if not (k.startswith("REFLECT_") or k.endswith("_API_KEY") or k.startswith("AWS_"))
    }
    env["PYTHONIOENCODING"] = "utf-8"
    return env


def test_eb6_cli_validate_error_envelope_and_exit_code():
    data = {"vendor_name": "Acme Ltd", "total": "$1,234.50"}
    proc = subprocess.run(
        [sys.executable, "-m", "reflect_mcp", "validate", "--data", json.dumps(data),
         "--heuristics-only"],
        input=SRC.encode("utf-8"),
        capture_output=True,
        env=_cli_env(),
        cwd=str(REPO),
        timeout=120,
    )
    assert proc.returncode == 2
    assert proc.stdout.decode("utf-8") == ""
    err = proc.stderr.decode("utf-8")
    assert err.startswith(
        "Error: --data failed InvoiceData validation: 1 validation error for InvoiceData\ntotal\n"
    )
    assert "input_value='$1,234.50'" in err


# ---------------------------------------------------------------------------
# EB7: verification still applies end-to-end
# ---------------------------------------------------------------------------

def _extract(src: str, reply: dict):
    c = ScriptedLLMClient([json.dumps(reply)])
    res = ReflectivePipeline(Generator(c), None).extract(src)
    return res, c


def test_eb7_coerced_total_grounds_ok():
    res, c = _extract(SRC, dict(GOOD, total="$1,234.50"))
    assert len(c.calls) == 1
    assert res.status == "ok", res
    assert res.data is not None
    assert res.data.total == 1234.5


def test_eb7_coerced_total_flagged_like_numeric():
    coerced, c = _extract(SRC_WRONG_TOTAL, dict(GOOD, total="$1,234.50"))
    numeric, _ = _extract(SRC_WRONG_TOTAL, dict(GOOD, total=1234.5))
    assert len(c.calls) == 1
    assert coerced.status == "needs_review"
    assert "total" in [f.field for f in coerced.flagged_fields]
    assert numeric.status == "needs_review"
    assert [f.model_dump() for f in coerced.flagged_fields] == [
        f.model_dump() for f in numeric.flagged_fields
    ]
    assert coerced.data.total == numeric.data.total == 1234.5


# ---------------------------------------------------------------------------
# EB8: eval unchanged
# ---------------------------------------------------------------------------

def test_eb8_eval_exit_zero():
    proc = subprocess.run(
        [sys.executable, str(REPO / "eval" / "run_eval.py")],
        capture_output=True,
        text=True,
        cwd=str(REPO),
        env=_cli_env(),
        timeout=300,
    )
    assert proc.returncode == 0, proc.stdout[-500:] + proc.stderr[-500:]


def test_eb8_frozen_eval_stdout_byte_identical():
    assert frozen_eval_sha256() == FROZEN_EVAL_SHA256


# ---------------------------------------------------------------------------
# EB9: scope -- the Generator prompt card is byte-unchanged
# ---------------------------------------------------------------------------

# sha256 of prompts/generator.txt, measured on a `git archive` export of the
# pre-change tree (and equal on the iter-130 worktree).
GENERATOR_CARD_SHA256 = "24a54b095e0e95fe4fce953d7b0288d42e0f3a38b30149461af58b4c7af4fe00"


def test_eb9_generator_prompt_card_byte_unchanged():
    import hashlib

    card = REPO / "src" / "reflect_mcp" / "prompts" / "generator.txt"
    assert hashlib.sha256(card.read_bytes()).hexdigest() == GENERATOR_CARD_SHA256


def test_eb9_first_attempt_prompt_unchanged_by_coercion():
    from reflect_mcp import generator as generator_mod

    _, c = _probe(dict(GOOD, total="$1,234.50"))
    _assert_one_call(c)
    assert c.calls[0]["system"] == generator_mod.GENERATOR_SYSTEM
    assert "rejected" not in c.calls[0]["user"]
