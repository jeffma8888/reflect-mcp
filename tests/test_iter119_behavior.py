"""Black-box behavioral tests for iter-119 (roadmap #142): credit notes verify.

An extracted ``subtotal`` / ``tax`` / ``total`` must match the source amount
*including its sign*: a minus (ASCII ``-`` or U+2212), accounting parentheses,
or a currency-adjacent sign touching the digits makes the source amount
negative. A dropped sign is flagged ("not found in source text"); the correct
negative grounds clean. Spaced dashes, label dashes, joiners (``2024-100.00``)
and an unclosed ``(`` are not signs.

Covers EB1-EB12 from pm.md. Isolation contract: only public interfaces are
driven (``build_default_pipeline`` heuristics-only, ``InvoiceData``, the
README text, and ``eval/run_eval.py`` as a subprocess). No network, no secrets.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

from reflect_mcp import build_default_pipeline
from reflect_mcp.schema import InvoiceData

REPO = Path(__file__).resolve().parents[1]
GOLDEN = REPO / "eval" / "golden" / "dataset.jsonl"
REPLAY = REPO / "eval" / "fixtures" / "replay.json"
README = REPO / "README.md"
AMOUNTS = ("subtotal", "tax", "total")

# Fixed literals (not git baselines -> ship-safe, H1). Same golden literal as
# the iter-114 pin: the dataset is untouched by this iteration.
GOLDEN_SHA256 = "a89576375b267f85b2d7bde9bc70cfd910765b789cad15ddfe2eadf109c446fa"
REPLAY_SHA256 = "a6f777afc476e8e4d59403f2af3b1a192b33f57a646bc3ac9e169491f4291404"

BASE = {
    "vendor_name": "ACME CORP",
    "invoice_number": "CN-77",
    "invoice_date": "2026-03-14",
    "currency": "USD",
}

MONEY_RE = re.compile(r"(?<![\d.,])((?:\d{1,3}(?:,\d{3})+|\d+)\.\d{2})(?!\d)")


def D(s: str, t: str, T: str) -> str:
    return (
        "ACME CORP\nCredit Note CN-77\nDate: 2026-03-14\n"
        f"Subtotal: {s}\nTax: {t}\nTotal: {T}\nUSD"
    )


@pytest.fixture(autouse=True)
def _quiet_logs():
    logging.disable(logging.CRITICAL)
    yield
    logging.disable(logging.NOTSET)


def _run(text: str, data: dict):
    p = build_default_pipeline(generator_enabled=False, critic_enabled=False)
    return p.validate(text, InvoiceData(**data))


def _flagged(result) -> set[str]:
    return {f.field for f in result.flagged_fields}


def _reasons(result) -> dict[str, str]:
    out: dict[str, str] = {}
    for f in result.flagged_fields:
        out[f.field] = (out.get(f.field, "") + " | " + f.reason).strip(" |")
    return out


def _amounts(s, t, T) -> dict:
    return {**BASE, "subtotal": s, "tax": t, "total": T}


def _assert_ok(text: str, data: dict) -> None:
    r = _run(text, data)
    assert r.status == "ok", (text, data, r.status, _reasons(r))
    assert _flagged(r) == set(), (text, data, _reasons(r))


def _assert_all_three_flagged(text: str, data: dict, *, not_found: bool = True) -> None:
    r = _run(text, data)
    assert r.status == "needs_review", (text, data, r.status)
    assert _flagged(r) == set(AMOUNTS), (text, data, _reasons(r))
    if not_found:
        reasons = _reasons(r)
        for f in AMOUNTS:
            assert "not found in source text" in reasons[f], (f, reasons)


NEG = _amounts(-100.0, -20.0, -120.0)
POS = _amounts(100.0, 20.0, 120.0)


# ---------------------------------------------------------------------------
# Fixture sanity: the D() template really carries the tokens we think it does
# ---------------------------------------------------------------------------

def test_fixture_sanity_template_tokens():
    text = D("-100.00", "-20.00", "-120.00")
    assert "Subtotal: -100.00\n" in text
    assert "Tax: -20.00\n" in text
    assert "Total: -120.00\n" in text
    assert "\u2212" in D("\u2212100.00", "x", "y")


# ---------------------------------------------------------------------------
# EB1: ASCII minus
# ---------------------------------------------------------------------------

def test_eb1_ascii_minus_correct_negative_ok():
    _assert_ok(D("-100.00", "-20.00", "-120.00"), NEG)


def test_eb1_ascii_minus_dropped_sign_flagged():
    _assert_all_three_flagged(D("-100.00", "-20.00", "-120.00"), POS)


# ---------------------------------------------------------------------------
# EB2: Unicode minus U+2212
# ---------------------------------------------------------------------------

UNI = D("\u2212100.00", "\u221220.00", "\u2212120.00")


def test_eb2_unicode_minus_correct_negative_ok():
    _assert_ok(UNI, NEG)


def test_eb2_unicode_minus_dropped_sign_flagged():
    _assert_all_three_flagged(UNI, POS)


# ---------------------------------------------------------------------------
# EB3: accounting parentheses
# ---------------------------------------------------------------------------

PAREN = D("(100.00)", "(20.00)", "(120.00)")


def test_eb3_parentheses_correct_negative_ok():
    _assert_ok(PAREN, NEG)


def test_eb3_parentheses_dropped_sign_flagged():
    _assert_all_three_flagged(PAREN, POS)


# ---------------------------------------------------------------------------
# EB4: currency-adjacent sign
# ---------------------------------------------------------------------------

CUR = D("-$100.00", "$-20.00", "-$120.00")


def test_eb4_currency_adjacent_correct_negative_ok():
    _assert_ok(CUR, NEG)


def test_eb4_currency_adjacent_dropped_sign_flagged():
    _assert_all_three_flagged(CUR, POS)


def test_eb4_parenthesised_dollar_correct_negative_ok():
    _assert_ok(D("($100.00)", "($20.00)", "($120.00)"), NEG)


# ---------------------------------------------------------------------------
# EB5: EU decimal-comma negative
# ---------------------------------------------------------------------------

EU = D("-1.000,00", "-200,00", "-1.200,00")


def test_eb5_eu_negative_correct_ok():
    _assert_ok(EU, _amounts(-1000.0, -200.0, -1200.0))


def test_eb5_eu_negative_dropped_sign_flagged():
    _assert_all_three_flagged(EU, _amounts(1000.0, 200.0, 1200.0))


# ---------------------------------------------------------------------------
# EB6: total-only refund, provenance span is digits-only
# ---------------------------------------------------------------------------

REFUND = "Fabrikam\nRefund RF-1\nDate: 2026-11-02\nRefund total: -45.00\nCurrency: USD"
REFUND_BASE = {
    "vendor_name": "Fabrikam",
    "invoice_number": "RF-1",
    "invoice_date": "2026-11-02",
    "currency": "USD",
}


def test_eb6_refund_correct_negative_ok_with_digit_span():
    r = _run(REFUND, {**REFUND_BASE, "total": -45.0})
    assert r.status == "ok", (r.status, _reasons(r))
    assert _flagged(r) == set()
    spans = r.field_provenance["total"]
    assert len(spans) == 1, spans
    assert REFUND[spans[0].start:spans[0].end] == "45.00"


def test_eb6_refund_dropped_sign_flagged_total_only():
    r = _run(REFUND, {**REFUND_BASE, "total": 45.0})
    assert r.status == "needs_review"
    assert _flagged(r) == {"total"}, _reasons(r)
    assert "amount 45.0 not found in source text" in _reasons(r)["total"]


# ---------------------------------------------------------------------------
# EB7: positive documents unchanged
# ---------------------------------------------------------------------------

POSDOC = D("100.00", "20.00", "120.00")


def test_eb7_positive_document_positive_extraction_ok():
    _assert_ok(POSDOC, POS)


def test_eb7_positive_document_negative_extraction_flagged():
    _assert_all_three_flagged(POSDOC, NEG, not_found=False)


# ---------------------------------------------------------------------------
# EB8: marks that are not a sign
# ---------------------------------------------------------------------------

def _with_ref_line() -> str:
    text = POSDOC.replace("Subtotal:", "Ref 2024-100.00 x\nSubtotal:", 1)
    assert "Ref 2024-100.00 x\nSubtotal: 100.00" in text
    return text


def _unclosed_paren() -> str:
    text = POSDOC.replace("Subtotal: 100.00", "Subtotal (100.00 net", 1)
    assert "Subtotal (100.00 net\n" in text
    return text


NOT_A_SIGN = {
    "a_spaced_dash": D("- 100.00", "- 20.00", "- 120.00"),
    "b_label_dash": (
        "ACME CORP\nCredit Note CN-77\nDate: 2026-03-14\n"
        "Subtotal - 100.00\nTax - 20.00\nTotal - 120.00\nUSD"
    ),
    "c_joiner": "joiner",
    "d_unclosed_paren": "unclosed",
}


@pytest.mark.parametrize("case", sorted(NOT_A_SIGN))
def test_eb8_not_a_sign_positive_extraction_ok(case):
    text = NOT_A_SIGN[case]
    if text == "joiner":
        text = _with_ref_line()
    elif text == "unclosed":
        text = _unclosed_paren()
    _assert_ok(text, POS)


# ---------------------------------------------------------------------------
# EB9: derived golden coverage (no dataset edit)
# ---------------------------------------------------------------------------

def _golden_rows() -> list[dict]:
    rows = [json.loads(line) for line in GOLDEN.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(rows) == 15, len(rows)  # iter 143 added inv-014; iter 149 inv-015
    return rows


def _negate_text(text: str) -> str:
    return MONEY_RE.sub(lambda m: "-" + m.group(1), text)


def _negate_expected(exp: dict) -> dict:
    out = dict(exp)
    for f in AMOUNTS:
        if out.get(f) is not None:
            out[f] = -out[f]
    return out


def _row_id(row):
    return row["id"]


ROWS = _golden_rows()


def test_eb9_derivation_changes_every_row():
    for row in ROWS:
        assert _negate_text(row["text"]) != row["text"], row["id"]
        neg = _negate_text(row["text"])
        assert neg.count("--") == row["text"].count("--"), row["id"]
        assert len(MONEY_RE.findall(row["text"])) >= 1, row["id"]


def test_eb9_expected_amount_field_sets():
    for row in ROWS:
        nonnull = {f for f in AMOUNTS if row["expected"].get(f) is not None}
        if row["id"] in ("inv-005", "inv-008"):
            assert nonnull == {"total"}, (row["id"], nonnull)
        else:
            assert nonnull == set(AMOUNTS), (row["id"], nonnull)


@pytest.mark.parametrize("row", ROWS, ids=_row_id)
def test_eb9_precondition_original_row_ok(row):
    _assert_ok_raw(row["text"], row["expected"])


def _assert_ok_raw(text: str, data: dict) -> None:
    r = _run(text, data)
    assert r.status == "ok", (text, data, r.status, _reasons(r))
    assert _flagged(r) == set(), _reasons(r)


@pytest.mark.parametrize("row", ROWS, ids=_row_id)
def test_eb9a_credit_variant_negated_expected_ok(row):
    _assert_ok_raw(_negate_text(row["text"]), _negate_expected(row["expected"]))


@pytest.mark.parametrize("row", ROWS, ids=_row_id)
def test_eb9b_credit_variant_dropped_sign_flagged(row):
    r = _run(_negate_text(row["text"]), row["expected"])
    want = {f for f in AMOUNTS if row["expected"].get(f) is not None}
    assert r.status == "needs_review", (row["id"], r.status)
    assert _flagged(r) == want, (row["id"], _reasons(r))


# ---------------------------------------------------------------------------
# EB10: arithmetic and tax-rate checks accept negatives
# ---------------------------------------------------------------------------

TAILSPIN = (
    "Tailspin Toys\nCredit Note CN-3310\nDate: 2026-11-09\n"
    "Subtotal: -100.00\nVAT 20%: -20.00\nTotal: -120.00\nCurrency: EUR"
)
TAILSPIN_BASE = {
    "vendor_name": "Tailspin Toys",
    "invoice_number": "CN-3310",
    "invoice_date": "2026-11-09",
    "currency": "EUR",
}


def test_eb10_negative_credit_note_with_rate_ok():
    _assert_ok(TAILSPIN, {**TAILSPIN_BASE, "subtotal": -100.0, "tax": -20.0, "total": -120.0})


def test_eb10_wrong_sign_tax_and_total_flagged():
    r = _run(TAILSPIN, {**TAILSPIN_BASE, "subtotal": -100.0, "tax": 20.0, "total": -80.0})
    assert r.status == "needs_review"
    assert {"tax", "total"} <= _flagged(r), _reasons(r)


# ---------------------------------------------------------------------------
# EB11: README section 7 heuristics bullet states the rule
# ---------------------------------------------------------------------------

def _heuristics_bullet() -> str:
    lines = [ln for ln in README.read_text(encoding="utf-8").splitlines()
             if ln.startswith("- **Deterministic heuristics**")]
    assert len(lines) == 1, len(lines)
    return lines[0]


def test_eb11_readme_bullet_names_sign_rule():
    b = _heuristics_bullet()
    assert "-120.00" in b
    assert "(120.00)" in b
    assert "credit" in b.lower()
    # the "dropped sign is penalized" statement, in one sentence
    assert re.search(r"dropped sign[^;]{0,60}?penali[sz]ed", b), b


# ---------------------------------------------------------------------------
# EB12: eval readout and golden files unchanged
# ---------------------------------------------------------------------------

def _env() -> dict:
    drop = ("REFLECT_", "AWS_")
    return {k: v for k, v in os.environ.items()
            if not k.startswith(drop) and not k.endswith("_API_KEY")}


def test_eb12_golden_and_replay_bytes_unchanged():
    assert hashlib.sha256(GOLDEN.read_bytes()).hexdigest() == GOLDEN_SHA256
    assert hashlib.sha256(REPLAY.read_bytes()).hexdigest() == REPLAY_SHA256


def test_eb12_eval_readout_unchanged():
    r = subprocess.run([sys.executable, str(REPO / "eval" / "run_eval.py")],
                       capture_output=True, text=True, env=_env(), cwd=str(REPO),
                       timeout=300)
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    lines = r.stdout.splitlines()
    assert "field accuracy    : 91.4%  (96/105)" in lines, r.stdout
    assert "silent-wrong      : 0" in lines, r.stdout
