"""Regression guard (iter-137 fix-review): #192's prefix/tail refusals apply only
to the newly admitted numeric shapes (dash separator or 2-digit year).

The legacy 4-digit slash/dot form keeps its pre-#192 matching, so unspaced
ranges ("25/03/2024-31/03/2024") and slash-prefixed refs ("INV/15/03/2024")
still read as dates. Every expected value below was measured on the pre-#192
base tree and is unchanged by this iteration.
"""

from __future__ import annotations

import pytest

from reflect_mcp.heuristics import run_heuristics
from reflect_mcp.schema import InvoiceData

DAY_FIRST = "source writes numeric dates day-first; date '2024-03-04' reads them the other way"
ROLE = "date '2024-03-01' appears only as a due/ship/delivery date, not the invoice date"


def _date(text: str, value: str):
    report = run_heuristics(text, InvoiceData(invoice_date=value, total=5.0))
    return report.factors.get("invoice_date"), report.reasons.get("invoice_date")


def test_unspaced_slash_range_still_proves_day_first_order():
    text = "Invoice date: 03/04/2024\nService period: 25/03/2024-31/03/2024\nTotal: 5.00"
    assert _date(text, "2024-03-04") == (0.3, [DAY_FIRST])


@pytest.mark.parametrize(
    "text, value",
    [
        ("Service period: 01.03.2024-31.03.2024\nTotal: 5.00", "2024-03-01"),
        ("Invoice date: 01.03.2024-31.03.2024\nTotal: 5.00", "2024-03-01"),
        ("Ref: INV/15/03/2024\nTotal: 5.00", "2024-03-15"),
        ("Rechnungsdatum-15.03.2024\nTotal: 5.00", "2024-03-15"),
    ],
)
def test_legacy_adjacent_separator_forms_still_ground(text, value):
    assert _date(text, value) == (None, None)


def test_unspaced_delivery_range_keeps_role_reason():
    text = "Delivery date: 01/03/2024-05/03/2024\nTotal: 5.00"
    assert _date(text, "2024-03-01") == (0.3, [ROLE])


@pytest.mark.parametrize(
    "text",
    [
        "Ref INV-15-03-24\nTotal: 5.00",
        "Tel 15-03-24-55\nTotal: 5.00",
        "INV-15-03-2024\nTotal: 5.00",
        "Date 15/03/20245\nTotal: 5.00",
    ],
)
def test_new_shapes_keep_their_refusals(text):
    factor, reasons = _date(text, "2024-03-15")
    assert factor == 0.3
    assert reasons == ["date '2024-03-15' not found in source text"]


@pytest.mark.parametrize("text", ["Invoice date: 15-03-2024", "Invoice date: 15/03/24"])
def test_new_shapes_still_ground(text):
    assert _date(text + "\nTotal: 5.00", "2024-03-15") == (None, None)
