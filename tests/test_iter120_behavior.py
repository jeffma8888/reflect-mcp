"""Black-box behavioral tests for iter-120 (roadmap #145): the arithmetic
reconciliation heuristic counts labelled adjustment lines.

``subtotal + tax == total`` also accepts ``subtotal + tax + adjustments ==
total``, where shipping / freight / delivery / handling / surcharge / fee lines
add and discount / rebate lines subtract (by magnitude). Labels are whole words
and need a money value on their own line. ``total`` is penalized only when it
matches neither reading, with the unchanged reason string.

Covers EB1-EB13 from pm.md. Isolation contract: only public interfaces are
driven (``build_default_pipeline`` heuristics-only, ``InvoiceData``, the CLI as
a subprocess, the README text, and ``eval/run_eval.py`` as a subprocess).
No network, no secrets.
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

from reflect_mcp import build_default_pipeline
from reflect_mcp.schema import InvoiceData

REPO = Path(__file__).resolve().parents[1]
GOLDEN = REPO / "eval" / "golden" / "dataset.jsonl"
REPLAY = REPO / "eval" / "fixtures" / "replay.json"
README = REPO / "README.md"
AMOUNTS = ("subtotal", "tax", "total")

# Fixed literals (not git baselines -> ship-safe, H1). Same golden/replay
# literals as the iter-114/119 pins: this iteration must not touch them.
GOLDEN_SHA256 = "a89576375b267f85b2d7bde9bc70cfd910765b789cad15ddfe2eadf109c446fa"
REPLAY_SHA256 = "a6f777afc476e8e4d59403f2af3b1a192b33f57a646bc3ac9e169491f4291404"

# EB10 baseline, measured on a `git archive HEAD` export before this change:
# every golden row is heuristics-only `ok` with no flagged field.
HEAD_GOLDEN = {f"inv-{i:03d}": ("ok", frozenset()) for i in range(1, 16)}  # iter 143: + inv-014; iter 149: + inv-015

EB9_IDS = ["inv-001", "inv-002", "inv-003", "inv-004", "inv-006", "inv-007",
           "inv-009", "inv-010", "inv-011", "inv-012", "inv-013", "inv-014",
           "inv-015"]  # iter 143: + inv-014; iter 149: + inv-015


@pytest.fixture(autouse=True)
def _quiet_logs():
    logging.disable(logging.CRITICAL)
    yield
    logging.disable(logging.NOTSET)


# ---------------------------------------------------------------------------
# Shared fixture S(mid, T) / D(total) from the spec
# ---------------------------------------------------------------------------

def S(mid, T: str, *, subtotal: str = "100.00", tax: str = "10.00",
      currency: str = "USD") -> str:
    if isinstance(mid, str):
        mid = [mid] if mid else []
    return "\n".join([
        "Acme Supplies",
        "Invoice No: INV-1001",
        "Invoice date: 2025-03-14",
        f"Subtotal: {subtotal}",
        *mid,
        f"Tax: {tax}",
        f"Total: {T}",
        f"Currency: {currency}",
    ])


def D(total: float, currency: str = "USD") -> dict:
    return {
        "vendor_name": "Acme Supplies",
        "invoice_number": "INV-1001",
        "invoice_date": "2025-03-14",
        "subtotal": 100.0,
        "tax": 10.0,
        "total": total,
        "currency": currency,
    }


def _run(text: str, data: dict):
    p = build_default_pipeline(generator_enabled=False, critic_enabled=False)
    return p.validate(text, InvoiceData(**data))


def _flagged(result) -> set[str]:
    return {f.field for f in result.flagged_fields}


def _reasons(result) -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    for f in result.flagged_fields:
        out.setdefault(f.field, []).append(f.reason)
    return out


def _assert_ok(text: str, data: dict) -> None:
    r = _run(text, data)
    assert r.status == "ok", (text, data, r.status, _reasons(r))
    assert _flagged(r) == set(), (text, data, _reasons(r))


def _assert_total_flagged(text: str, data: dict):
    r = _run(text, data)
    assert r.status == "needs_review", (text, data, r.status)
    assert "total" in _flagged(r), (text, data, _reasons(r))
    return r


# ---------------------------------------------------------------------------
# Fixture sanity
# ---------------------------------------------------------------------------

def test_fixture_sanity_layout():
    t = S("Shipping: 12.50", "122.50")
    assert t.splitlines() == [
        "Acme Supplies", "Invoice No: INV-1001", "Invoice date: 2025-03-14",
        "Subtotal: 100.00", "Shipping: 12.50", "Tax: 10.00", "Total: 122.50",
        "Currency: USD",
    ]
    assert len(S("", "110.00").splitlines()) == 7


# ---------------------------------------------------------------------------
# EB1: charges add
# ---------------------------------------------------------------------------

CHARGES = ["Shipping: 12.50", "Freight: 12.50", "Delivery: 12.50", "Handling: 12.50",
           "Handling fee: 12.50", "Surcharge: 12.50", "Fee: 12.50", "Fees: 12.50"]


@pytest.mark.parametrize("mid", CHARGES)
def test_eb1_charge_adds_ok(mid):
    _assert_ok(S(mid, "122.50"), D(122.5))


# ---------------------------------------------------------------------------
# EB2: discounts subtract by magnitude
# ---------------------------------------------------------------------------

DISCOUNTS = ["Discount: 10.00", "Discount: -10.00", "Discount: \u221210.00", "Rebate: 10.00"]


@pytest.mark.parametrize("mid", DISCOUNTS)
def test_eb2_discount_subtracts_ok(mid):
    _assert_ok(S(mid, "100.00"), D(100.0))


def test_eb2_unicode_minus_literal_present():
    assert "\u2212" in DISCOUNTS[2]


# ---------------------------------------------------------------------------
# EB3: label and money forms
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("mid", ["SHIPPING: $12.50", "Shipping & handling: 12.50"])
def test_eb3_label_forms_ok(mid):
    _assert_ok(S(mid, "122.50"), D(122.5))


def test_eb3_shipping_and_handling_counted_once():
    # counted twice would reconcile only at 135.00; that must stay flagged
    _assert_total_flagged(S("Shipping & handling: 12.50", "135.00"), D(135.0))


def test_eb3_decimal_comma_source_ok():
    text = S("Fee: 5,00", "115,00", subtotal="100,00", tax="10,00", currency="EUR")
    assert "Subtotal: 100,00" in text and "Currency: EUR" in text
    _assert_ok(text, D(115.0, currency="EUR"))


def test_eb3_decimal_comma_wrong_total_flagged():
    text = S("Fee: 5,00", "118,00", subtotal="100,00", tax="10,00", currency="EUR")
    _assert_total_flagged(text, D(118.0, currency="EUR"))


# ---------------------------------------------------------------------------
# EB4: multiple adjustments are summed
# ---------------------------------------------------------------------------

MULTI = ["Shipping: 12.50", "Handling: 2.50", "Discount: 5.00"]


def test_eb4_multiple_adjustments_summed_ok():
    _assert_ok(S(MULTI, "120.00"), D(120.0))


@pytest.mark.parametrize("T", ["122.50", "125.00", "117.50"])
def test_eb4_partial_sums_not_accepted(T):
    # shipping only / shipping+handling / shipping+discount: none is the full sum
    _assert_total_flagged(S(MULTI, T), D(float(T)))


# ---------------------------------------------------------------------------
# EB5: a total matching neither reading is still penalized, same reason
# ---------------------------------------------------------------------------

EXACT_REASON = "subtotal(100.0) + tax(10.0) != total(130.0)"


def test_eb5_neither_reading_flagged_with_exact_reason():
    r = _assert_total_flagged(S("Shipping: 12.50", "130.00"), D(130.0))
    assert EXACT_REASON in _reasons(r)["total"], _reasons(r)


_EB5_ROWS = [(m, 125.5) for m in CHARGES] + [(m, 103.0) for m in DISCOUNTS]


@pytest.mark.parametrize("mid,total", _EB5_ROWS)
def test_eb5_wrong_total_plus3_flagged(mid, total):
    T = "122.50" if total == 125.5 else "100.00"
    _assert_total_flagged(S(mid, T), D(total))


# ---------------------------------------------------------------------------
# EB6: labels are whole words
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("mid,T,total", [
    ("Coffee: 12.50", "122.50", 122.5),
    ("Feeder: 12.50", "122.50", 122.5),
    ("Prediscount: 10.00", "100.00", 100.0),
    ("\u00e9fee: 12.50", "122.50", 122.5),
])
def test_eb6_non_word_labels_add_nothing(mid, T, total):
    _assert_total_flagged(S(mid, T), D(total))


# ---------------------------------------------------------------------------
# EB7: a label needs a money value on its own line
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("mid", [
    ["Delivery date: 2025-03-20"],
    ["Shipping:", "12.50"],
    ["Free shipping"],
])
def test_eb7_label_without_same_line_money_adds_nothing(mid):
    _assert_total_flagged(S(mid, "122.50"), D(122.5))


# ---------------------------------------------------------------------------
# EB8: the plain reading is still accepted
# ---------------------------------------------------------------------------

def test_eb8_no_adjustment_plain_ok():
    _assert_ok(S("", "110.00"), D(110.0))


def test_eb8_shipping_already_in_subtotal_plain_ok():
    _assert_ok(S("Shipping: 5.00", "110.00"), D(110.0))


# ---------------------------------------------------------------------------
# EB9: derived golden coverage (red on HEAD, no dataset edit)
# ---------------------------------------------------------------------------

def _golden_rows() -> list[dict]:
    return [json.loads(ln) for ln in GOLDEN.read_text(encoding="utf-8").splitlines()
            if ln.strip()]


def _qualifies(row: dict) -> bool:
    e = row["expected"]
    return all(e.get(f) is not None for f in AMOUNTS)


QUAL = [r for r in _golden_rows() if _qualifies(r)]


def _derive(row: dict, bump: float) -> tuple[str, dict]:
    text = row["text"]
    total = row["expected"]["total"]
    old = f"{total:.2f}"
    new = f"{total + 5:.2f}"
    i = text.rindex(old)
    start = text.rfind("\n", 0, i) + 1
    ins = "Shipping: 5.00\n"
    text2 = text[:start] + ins + text[start:]
    j = i + len(ins)
    assert text2[j:j + len(old)] == old
    text2 = text2[:j] + new + text2[j + len(old):]
    exp = {**row["expected"], "total": round(total + bump, 2)}
    return text2, exp


def test_eb9_exactly_eleven_rows_qualify():
    assert [r["id"] for r in QUAL] == EB9_IDS


def test_eb9_every_derived_text_differs():
    for row in QUAL:
        t, _ = _derive(row, 5)
        assert t != row["text"], row["id"]
        assert "Shipping: 5.00\n" in t, row["id"]
        assert f"{row['expected']['total'] + 5:.2f}" in t, row["id"]


@pytest.mark.parametrize("row", QUAL, ids=[r["id"] for r in QUAL])
def test_eb9_derived_shipping_variant_ok(row):
    t, exp = _derive(row, 5)
    _assert_ok(t, exp)


@pytest.mark.parametrize("row", QUAL, ids=[r["id"] for r in QUAL])
def test_eb9_derived_wrong_total_flagged(row):
    t, exp = _derive(row, 8)
    _assert_total_flagged(t, exp)


# ---------------------------------------------------------------------------
# EB10: no golden row changes
# ---------------------------------------------------------------------------

def test_eb10_golden_rows_same_status_and_flags_as_head():
    rows = _golden_rows()
    assert [r["id"] for r in rows] == sorted(HEAD_GOLDEN)
    for row in rows:
        r = _run(row["text"], row["expected"])
        got = (r.status, frozenset(_flagged(r)))
        assert got == HEAD_GOLDEN[row["id"]], (row["id"], got, _reasons(r))


# ---------------------------------------------------------------------------
# EB11: CLI end to end
# ---------------------------------------------------------------------------

def _env() -> dict:
    drop = ("REFLECT_", "AWS_")
    return {k: v for k, v in os.environ.items()
            if not k.startswith(drop) and not k.endswith("_API_KEY")}


def _cli(tmp_path: Path, total: float) -> subprocess.CompletedProcess:
    f = tmp_path / "invoice.txt"
    f.write_text(S("Shipping: 12.50", "122.50"), encoding="utf-8")
    return subprocess.run(
        [sys.executable, "-m", "reflect_mcp", "validate", "--heuristics-only",
         "--file", str(f), "--data", json.dumps(D(total))],
        capture_output=True, text=True, env=_env(), cwd=str(tmp_path), timeout=120,
    )


def test_eb11_cli_shipping_invoice_exits_0_ok(tmp_path):
    r = _cli(tmp_path, 122.5)
    assert r.returncode == 0, (r.returncode, r.stdout[-2000:], r.stderr[-2000:])
    assert json.loads(r.stdout)["status"] == "ok", r.stdout


def test_eb11_cli_wrong_total_exits_1_needs_review(tmp_path):
    r = _cli(tmp_path, 130.0)
    assert r.returncode == 1, (r.returncode, r.stdout[-2000:], r.stderr[-2000:])
    assert json.loads(r.stdout)["status"] == "needs_review", r.stdout


# ---------------------------------------------------------------------------
# EB12: README section 7 documents the rule
# ---------------------------------------------------------------------------

def _section7() -> str:
    text = README.read_text(encoding="utf-8")
    start = text.index("\n## 7.")
    end = text.index("\n## 8.", start)
    return text[start:end]


def _arith_bullet() -> str:
    hits = [ln for ln in _section7().splitlines()
            if ln.startswith("- ") and "arithmetic reconciliation" in ln]
    assert len(hits) == 1, len(hits)
    return hits[0]


def test_eb12_readme_bullet_names_adjustments():
    b = _arith_bullet().lower()
    for word in ("shipping", "discount", "freight", "delivery", "handling",
                 "surcharge", "fee", "rebate"):
        assert word in b, word
    assert "whole word" in b, b
    assert "subtotal + tax + adjustments" in b, b
    assert "neither" in b, b


# ---------------------------------------------------------------------------
# EB13: eval and dataset unchanged
# ---------------------------------------------------------------------------

def test_eb13_golden_and_replay_bytes_unchanged():
    assert hashlib.sha256(GOLDEN.read_bytes()).hexdigest() == GOLDEN_SHA256
    assert hashlib.sha256(REPLAY.read_bytes()).hexdigest() == REPLAY_SHA256


def test_eb13_eval_readout_unchanged():
    r = subprocess.run([sys.executable, str(REPO / "eval" / "run_eval.py")],
                       capture_output=True, text=True, env=_env(), cwd=str(REPO),
                       timeout=300)
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    lines = r.stdout.splitlines()
    assert "field accuracy    : 91.4%  (96/105)" in lines, r.stdout
    assert "silent-wrong      : 0" in lines, r.stdout
