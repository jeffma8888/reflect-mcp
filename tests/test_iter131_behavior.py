"""Black-box behavioral tests for iter-131 (roadmap #110): document-level
numeric date order. When the document's own numeric dates prove exactly one
order (day-first or month-first), an ``invoice_date`` that reads an ambiguous
token like ``03/04/2024`` the other way round is penalized (0.3). Undetermined
documents keep the HEAD "ambiguity never penalizes" rule.

Covers EB1-EB9 from pm.md. Isolation contract: only public interfaces are
driven (``run_heuristics``, ``InvoiceData``, the ``validate --heuristics-only``
CLI as a subprocess, and ``eval/run_eval.py`` as a subprocess). Golden-derived
variants are built in memory from ``eval/golden/dataset.jsonl`` (no dataset
edit). No network, no secrets.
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

from reflect_mcp.heuristics import run_heuristics
from reflect_mcp.schema import InvoiceData

REPO = Path(__file__).resolve().parents[1]
GOLDEN = REPO / "eval" / "golden" / "dataset.jsonl"

# sha1 of `eval/run_eval.py` stdout measured on HEAD (== `make -s eval` stdout),
# a fixed literal (ship-safe, H1). Same literal iter-129 pins.
HEAD_EVAL_STDOUT_SHA1 = "7c62175d5beb49d9f7bdaf43eda67b3cd4b3e8be"  # re-pinned iter 149 (inv-015)

S1 = "Shop\nInvoice date: 03/04/2024\nDue date: 03/18/2024\n"  # month-first
S2 = "Shop\nInvoice date: 03/04/2024\nDue date: 18/04/2024\n"  # day-first
S2_DOT = "Shop\nInvoice date: 03.04.2024\nDue date: 18.04.2024\n"


def R(order: str, date: str) -> str:
    return f"source writes numeric dates {order}; date {date!r} reads them the other way"


def D(src: str, date: str):
    return run_heuristics(src, InvoiceData(vendor_name="Shop", invoice_date=date))


@pytest.fixture(autouse=True)
def _quiet_logs():
    logging.disable(logging.CRITICAL)
    yield
    logging.disable(logging.NOTSET)


def _rows() -> dict[str, dict]:
    out = {}
    for line in GOLDEN.read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            out[r["id"]] = r
    return out


ROWS = _rows()


def _hermetic_env() -> dict[str, str]:
    env = {}
    for k, v in os.environ.items():
        if k.startswith(("REFLECT_", "AWS_")) or k.endswith(("_KEY", "_BASE_URL", "_TOKEN")):
            continue
        env[k] = v
    return env


def _cli(tmp_path: Path, src: str, data: dict) -> tuple[int, dict]:
    f = tmp_path / "invoice.txt"
    f.write_text(src, encoding="utf-8")
    proc = subprocess.run(
        [sys.executable, "-m", "reflect_mcp", "validate", "--heuristics-only",
         "--file", str(f), "--data", json.dumps(data)],
        cwd=str(tmp_path), capture_output=True, text=True, timeout=120,
        env=_hermetic_env(),
    )
    out = proc.stdout
    start = out.find("{\n")
    assert start >= 0, out + proc.stderr
    return proc.returncode, json.loads(out[start:])


# ---------------------------------------------------------------------------
# EB1: month-first contradiction flagged
# ---------------------------------------------------------------------------

def test_eb1_month_first_contradiction_flagged():
    rep = D(S1, "2024-04-03")
    assert rep.factor_for("invoice_date") == 0.3
    assert rep.reasons["invoice_date"] == [R("month-first", "2024-04-03")]


def test_eb1_reason_literal_exact():
    rep = D(S1, "2024-04-03")
    assert rep.reasons["invoice_date"] == [
        "source writes numeric dates month-first; date '2024-04-03' reads them the other way"
    ]


def test_eb1_only_invoice_date_touched():
    rep = D(S1, "2024-04-03")
    assert rep.factors == {"invoice_date": 0.3}
    assert set(rep.reasons) == {"invoice_date"}


def test_eb1_cli_needs_review_exit_1(tmp_path):
    rc, out = _cli(tmp_path, S1, {"vendor_name": "Shop", "invoice_date": "2024-04-03"})
    assert rc == 1
    assert out["status"] == "needs_review"
    flagged = [f for f in out["flagged_fields"] if f["field"] == "invoice_date"]
    assert len(flagged) == 1
    assert flagged[0]["confidence"] == 0.3
    assert flagged[0]["reason"] == R("month-first", "2024-04-03")
    assert flagged[0]["value"] == "2024-04-03"


# ---------------------------------------------------------------------------
# EB2: correct month-first reading unchanged
# ---------------------------------------------------------------------------

def test_eb2_correct_month_first_reading_clean():
    rep = D(S1, "2024-03-04")
    assert rep.factor_for("invoice_date") == 1.0
    assert "invoice_date" not in rep.reasons
    assert rep.factors == {}


def test_eb2_cli_ok_exit_0(tmp_path):
    rc, out = _cli(tmp_path, S1, {"vendor_name": "Shop", "invoice_date": "2024-03-04"})
    assert rc == 0
    assert out["status"] == "ok"
    assert out["flagged_fields"] == []
    assert out["field_confidence"]["invoice_date"] == 1.0


# ---------------------------------------------------------------------------
# EB3: day-first mirror (slash and dot forms)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("src", [S2, S2_DOT], ids=["slash", "dot"])
def test_eb3_day_first_contradiction_flagged(src):
    rep = D(src, "2024-03-04")
    assert rep.factor_for("invoice_date") == 0.3
    assert rep.reasons["invoice_date"] == [R("day-first", "2024-03-04")]
    assert rep.factors == {"invoice_date": 0.3}


@pytest.mark.parametrize("src", [S2, S2_DOT], ids=["slash", "dot"])
def test_eb3_day_first_correct_reading_clean(src):
    rep = D(src, "2024-04-03")
    assert rep.factor_for("invoice_date") == 1.0
    assert "invoice_date" not in rep.reasons


# ---------------------------------------------------------------------------
# EB4: undetermined stays unpenalized
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("date", ["2024-03-04", "2024-04-03"])
def test_eb4_no_evidence_both_readings_clean(date):
    rep = D("Shop\nInvoice date: 03/04/2024\n", date)
    assert rep.factor_for("invoice_date") == 1.0
    assert "invoice_date" not in rep.reasons


@pytest.mark.parametrize("date", ["2024-03-04", "2024-04-03"])
def test_eb4_mixed_evidence_both_readings_clean(date):
    rep = D(S1 + "Paid: 18/04/2024\n", date)
    assert rep.factor_for("invoice_date") == 1.0
    assert "invoice_date" not in rep.reasons


@pytest.mark.parametrize("ref", ["45/18/2024", "03/45/2024"])
def test_eb4_non_evidence_tokens_never_prove_order(ref):
    src = f"Shop\nInvoice date: 03/04/2024\nRef: {ref}\n"
    rep = D(src, "2024-04-03")
    assert rep.factor_for("invoice_date") == 1.0
    assert "invoice_date" not in rep.reasons
    rep2 = D(src, "2024-03-04")
    assert rep2.factor_for("invoice_date") == 1.0


# ---------------------------------------------------------------------------
# EB5: same-both-ways token never contradicted
# ---------------------------------------------------------------------------

def test_eb5_symmetric_token_never_contradicted():
    rep = D("Shop\nInvoice date: 04/04/2024\nDue date: 18/04/2024\n", "2024-04-04")
    assert rep.factor_for("invoice_date") == 1.0
    assert "invoice_date" not in rep.reasons


def test_eb5_symmetric_token_under_month_first_too():
    rep = D("Shop\nInvoice date: 04/04/2024\nDue date: 03/18/2024\n", "2024-04-04")
    assert rep.factor_for("invoice_date") == 1.0


# ---------------------------------------------------------------------------
# EB6: an unambiguous token vouches
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("src", [
    "Shop\nInvoice date: 03/04/2024 (2024-04-03)\nDue date: 03/18/2024\n",
    "Shop\nInvoice date: 03/04/2024, April 3, 2024\nDue date: 03/18/2024\n",
], ids=["iso", "month-name"])
def test_eb6_unambiguous_token_vouches(src):
    rep = D(src, "2024-04-03")
    assert rep.factor_for("invoice_date") == 1.0
    assert "invoice_date" not in rep.reasons


def test_eb6_control_without_vouching_token_is_flagged():
    # Same evidence, vouching token removed -> flagged (proves EB6 is not vacuous).
    rep = D("Shop\nInvoice date: 03/04/2024\nDue date: 03/18/2024\n", "2024-04-03")
    assert rep.factor_for("invoice_date") == 0.3


# ---------------------------------------------------------------------------
# EB7: other date checks untouched; no stacked reason
# ---------------------------------------------------------------------------

def test_eb7_not_found_reason_alone():
    rep = D(S1, "2024-05-05")
    assert rep.reasons["invoice_date"] == ["date '2024-05-05' not found in source text"]


def test_eb7_non_iso_reason_alone():
    rep = D(S1, "04/03/2024")
    assert rep.reasons["invoice_date"] == ["date '04/03/2024' is not ISO 8601 (YYYY-MM-DD)"]
    assert rep.factor_for("invoice_date") == 0.2


def test_eb7_due_role_reason_alone():
    rep = D(S1, "2024-03-18")
    assert rep.reasons["invoice_date"] == [
        "date '2024-03-18' appears only as a due/ship/delivery date, not the invoice date"
    ]


def test_eb7_check_never_touches_other_fields():
    rep = run_heuristics(S1, InvoiceData(vendor_name="Shop", invoice_date="2024-04-03",
                                         invoice_number="X-1"))
    assert set(rep.factors) <= {"invoice_date", "invoice_number"}
    assert rep.factor_for("vendor_name") == 1.0


# ---------------------------------------------------------------------------
# EB8: golden-derived coverage (inv-009 US/EU variants)
# ---------------------------------------------------------------------------

def _variant(us: bool) -> tuple[str, dict]:
    row = ROWS["inv-009"]
    text = row["text"]
    assert "2026-07-01" in text and "2026-07-31" in text
    a, b = ("07/01/2026", "07/31/2026") if us else ("01/07/2026", "31/07/2026")
    text = text.replace("2026-07-01", a).replace("2026-07-31", b)
    return text, dict(row["expected"])


@pytest.mark.parametrize("us", [True, False], ids=["us", "eu"])
def test_eb8_golden_variant_expected_clean(us):
    text, expected = _variant(us)
    rep = run_heuristics(text, InvoiceData(**expected))
    assert rep.factors == {}
    assert rep.reasons == {}


@pytest.mark.parametrize("us,order", [(True, "month-first"), (False, "day-first")],
                         ids=["us", "eu"])
def test_eb8_golden_variant_swapped_flagged(us, order):
    text, expected = _variant(us)
    expected["invoice_date"] = "2026-01-07"
    rep = run_heuristics(text, InvoiceData(**expected))
    assert rep.factors == {"invoice_date": 0.3}
    assert rep.reasons["invoice_date"] == [R(order, "2026-01-07")]


# ---------------------------------------------------------------------------
# EB9: eval and golden set unchanged
# ---------------------------------------------------------------------------

def test_eb9_golden_rows_all_clean():
    assert len(ROWS) == 15  # iter 143: inv-014; iter 149: inv-015
    for rid, row in ROWS.items():
        rep = run_heuristics(row["text"], InvoiceData(**row["expected"]))
        assert rep.factors == {}, rid
        assert rep.reasons == {}, rid


def test_eb9_eval_exits_zero_with_head_identical_stdout():
    proc = subprocess.run(
        [sys.executable, str(REPO / "eval" / "run_eval.py")],
        cwd=str(REPO), capture_output=True, text=True, timeout=300,
        env=_hermetic_env(),
    )
    assert proc.returncode == 0, proc.stdout[-2000:] + proc.stderr[-2000:]
    assert "91.4%" in proc.stdout  # iter 149: inv-015
    assert hashlib.sha1(proc.stdout.encode()).hexdigest() == HEAD_EVAL_STDOUT_SHA1
