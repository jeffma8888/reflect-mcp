"""The eval harness runs deterministically offline over the golden set."""

from __future__ import annotations

import sys
from pathlib import Path

# Make eval/run_eval.py importable.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "eval"))

import run_eval  # noqa: E402


def test_offline_eval_produces_expected_metrics():
    m = run_eval.evaluate(live=False)
    # Deliberately LIVE: follows the committed dataset (frozen-subset pins live
    # in tests/_golden.py), so it moves whenever a golden row is added.
    assert m.examples == 15  # iter 77: inv-010 added; iter 83: inv-011; iter 84: inv-012 (clean); iter 89: inv-013; iter 143: inv-014; iter 149: inv-015 (clean)
    assert m.total_fields == 105  # 15 examples x 7 fields
    # inv-004 injects a wrong total, inv-006 an ungrounded date, inv-007 the
    # bill-to customer as vendor, inv-008 a stray item line as total, inv-009 the
    # due date as the invoice date, inv-010 the PO number as the invoice number,
    # inv-011 a written-out currency name, inv-013 a null labelled total, inv-014 a null
    # labelled invoice date -> nine misses.
    assert m.correct_fields == 96  # iter 89: inv-013; iter 143: inv-014; iter 149: inv-015 (7/7)
    assert 0.90 <= m.field_accuracy < 1.0
    assert m.exact_matches == 6  # 6/15 exact (iter 149: inv-015)
    # Every injected-error example must be routed to human review.
    assert m.reviewed == 9  # iter 89: inv-013; iter 143: inv-014
    assert (m.caught, m.silent_wrong, m.false_alarms) == (9, 0, 0)
    assert ("inv-004", "total", 583.2, 683.2) in m.failures
    assert ("inv-006", "invoice_date", "2026-03-14", "2026-04-14") in m.failures
    assert ("inv-007", "vendor_name", "NORTHWIND TRADERS", "Contoso Ltd") in m.failures
    assert ("inv-008", "total", 75.0, 45.0) in m.failures
    assert ("inv-009", "invoice_date", "2026-07-01", "2026-07-31") in m.failures
    assert ("inv-010", "invoice_number", "TH-5120", "PO-88213") in m.failures
    assert ("inv-011", "currency", "USD", "US Dollars") in m.failures
    assert ("inv-013", "total", 583.2, None) in m.failures  # iter 89


def test_eval_run_gate_passes_offline():
    # The CLI gate returns 0 (pass) at the default 0.90 accuracy bar.
    assert run_eval.run(live=False, min_accuracy=0.90) == 0
