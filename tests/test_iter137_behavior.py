"""Black-box behavioral tests for iter-137 (roadmap #192): numeric dates with a
dash separator or a two-digit year (read as 20YY) ground ``invoice_date`` and
feed the date-role and date-order checks.

Covers EB1-EB10 from pm.md. Isolation contract: only public behavior is driven
(``run_heuristics``, ``InvoiceData``, the module docstring, README section 7,
``eval/run_eval.py`` as a subprocess). HEAD baselines are fixed literals
measured on a ``git archive HEAD`` export with a python probe (ship-safe, H1).
No network, no secrets.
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

import reflect_mcp.heuristics as heuristics
from reflect_mcp.heuristics import run_heuristics
from reflect_mcp.schema import InvoiceData

REPO = Path(__file__).resolve().parents[1]
GOLDEN = REPO / "eval" / "golden" / "dataset.jsonl"
README = REPO / "README.md"

# sha256 of the ordered golden run_heuristics dump (factors, reasons, provenance
# spans; see _golden_dump), measured on a HEAD export -- fixed literal (H1).
HEAD_GOLDEN_DUMP_SHA256 = "520308282697d207ffa87ee0c5b3a3cdbd671fcdd18ce5fa8114cbb39f1b1a09"  # iter 149: + inv-015 (rows 1-14 unchanged)
# sha1 of `eval/run_eval.py` stdout (stderr excluded) on a HEAD export.
HEAD_EVAL_STDOUT_SHA1 = "7c62175d5beb49d9f7bdaf43eda67b3cd4b3e8be"  # re-pinned iter 149 (inv-015)

TAIL = "\nTotal: 5.00"
NOT_FOUND = "date '{v}' not found in source text"
ROLE = "date '{v}' appears only as a due/ship/delivery date, not the invoice date"
DAY_FIRST = "source writes numeric dates day-first; date '{v}' reads them the other way"


@pytest.fixture(autouse=True)
def _quiet_logs():
    logging.disable(logging.CRITICAL)
    yield
    logging.disable(logging.NOTSET)


def _rep(text: str, value: str | None):
    return run_heuristics(text, InvoiceData(invoice_date=value, total=None))


def _date(text: str, value: str):
    rep = _rep(text, value)
    return rep.factors.get("invoice_date"), rep.reasons.get("invoice_date")


def _assert_grounded(text: str, value: str, token: str):
    rep = _rep(text, value)
    assert "invoice_date" not in rep.factors, (rep.factors, rep.reasons)
    spans = rep.provenance.get("invoice_date")
    assert spans is not None and len(spans) == 1, spans
    assert text[spans[0].start:spans[0].end] == token


def _rows() -> list[dict]:
    return [
        json.loads(line)
        for line in GOLDEN.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _golden_dump() -> dict:
    out = {}
    for row in _rows():
        rep = run_heuristics(row["text"], InvoiceData(**row["expected"]))
        out[row["id"]] = {
            "factors": list(rep.factors.items()),
            "reasons": list(rep.reasons.items()),
            "provenance": [(k, [(s.start, s.end) for s in v]) for k, v in rep.provenance.items()],
        }
    return out


def _hermetic_env() -> dict[str, str]:
    env = {}
    for k, v in os.environ.items():
        if k.startswith(("REFLECT_", "AWS_")) or k.endswith(("_KEY", "_BASE_URL", "_TOKEN")):
            continue
        env[k] = v
    return env


def _readme_section7() -> str:
    text = README.read_text(encoding="utf-8")
    m = re.search(r"^## 7\. .*?(?=^## \d+\. )", text, re.S | re.M)
    assert m, "README section 7 not found"
    return m.group(0)


# ---------------------------------------------------------------- EB1


@pytest.mark.parametrize(
    "token",
    ["15/03/24", "03/15/24", "15.03.24", "15-03-2024", "15-03-24", "15/3/24"],
)
def test_eb1_new_forms_ground_clean_with_exact_span(token):
    text = f"Invoice date: {token}{TAIL}"
    _assert_grounded(text, "2024-03-15", token)


# ---------------------------------------------------------------- EB2


def test_eb2_two_digit_year_is_not_19yy():
    assert _date("Invoice date: 15/03/24" + TAIL, "1924-03-15") == (
        0.3, [NOT_FOUND.format(v="1924-03-15")]
    )


def test_eb2_year_00_reads_as_2000():
    _assert_grounded("Invoice date: 15/03/00" + TAIL, "2000-03-15", "15/03/00")


# ---------------------------------------------------------------- EB3


def test_eb3_wrong_date_still_caught():
    assert _date("Invoice date: 15/03/24" + TAIL, "2024-03-16") == (
        0.3, [NOT_FOUND.format(v="2024-03-16")]
    )


# ---------------------------------------------------------------- EB4


@pytest.mark.parametrize("token", ["15/03/24", "15-03-24", "15.03.24"])
def test_eb4_role_check_sees_two_digit_forms(token):
    assert _date(f"Due date: {token}{TAIL}", "2024-03-15") == (
        0.3, [ROLE.format(v="2024-03-15")]
    )


def test_eb4_control_invoice_label_grounds_clean():
    # Same token on an invoice-date line: the role check abstains.
    assert _date("Invoice date: 15-03-24" + TAIL, "2024-03-15") == (None, None)


# ---------------------------------------------------------------- EB5

ORDER_TEXT = "Invoice date: 03/04/24\nDue date: 25/04/24" + TAIL


def test_eb5_order_check_fires_on_wrong_reading():
    assert _date(ORDER_TEXT, "2024-03-04") == (0.3, [DAY_FIRST.format(v="2024-03-04")])


def test_eb5_order_check_right_reading_grounds_clean():
    assert _date(ORDER_TEXT, "2024-04-03") == (None, None)


# ---------------------------------------------------------------- EB6


@pytest.mark.parametrize(
    "text, value",
    [
        ("Ref INV-15-03-24" + TAIL, "2024-03-15"),
        ("Phone 555-03-15-24" + TAIL, "2024-03-15"),
        ("IP 10.1.3.24" + TAIL, "2024-01-03"),
    ],
)
def test_eb6_glued_tokens_are_not_dates(text, value):
    assert _date(text, value) == (0.3, [NOT_FOUND.format(v=value)])


def test_eb6_sentence_final_dot_still_grounds():
    _assert_grounded("Dated 15.03.2024." + TAIL, "2024-03-15", "15.03.2024")


# ---------------------------------------------------------------- EB7


def test_eb7_yy_mm_dd_not_supported():
    assert _date("Invoice date: 24/03/15" + TAIL, "2024-03-15") == (
        0.3, [NOT_FOUND.format(v="2024-03-15")]
    )


@pytest.mark.parametrize("token", ["2024-03-15", "15/03/2024", "March 15, 2024", "15 March 2024"])
def test_eb7_existing_forms_unchanged(token):
    _assert_grounded(f"Invoice date: {token}{TAIL}", "2024-03-15", token)


# ---------------------------------------------------------------- EB8


def _golden_variants():
    cases = []
    for row in _rows():
        exp = row["expected"]
        rep = run_heuristics(row["text"], InvoiceData(**exp))
        span = rep.provenance["invoice_date"][0]
        yyyy, mm, dd = exp["invoice_date"].split("-")
        for sep in ("/", ".", "-"):
            new = f"{dd}{sep}{mm}{sep}{yyyy[2:]}"
            text = row["text"][: span.start] + new + row["text"][span.end:]
            cases.append((row["id"], sep, text, exp, new))
    return cases


def test_eb8_golden_derived_two_digit_variants_ground_clean():
    cases = _golden_variants()
    assert len(cases) == 45  # iter 143: inv-014 adds 3 variants; iter 149: inv-015 3 more
    flagged = []
    for rid, sep, text, exp, new in cases:
        assert new in text
        rep = run_heuristics(text, InvoiceData(**exp))
        if "invoice_date" in rep.factors:
            flagged.append((rid, sep, rep.reasons.get("invoice_date")))
    assert flagged == []


def test_eb8_golden_derived_wrong_day_is_still_flagged():
    # Two-sided control: the same rewrite with the extraction's day shifted
    # must still be caught, so the loop above cannot pass vacuously.
    caught = 0
    for rid, sep, text, exp, new in _golden_variants():
        yyyy, mm, dd = exp["invoice_date"].split("-")
        wrong_dd = "02" if dd == "01" else "01"
        if f"{wrong_dd}{sep}{mm}" in text or f"{mm}{sep}{wrong_dd}" in text:
            continue
        bad = dict(exp, invoice_date=f"{yyyy}-{mm}-{wrong_dd}")
        rep = run_heuristics(text, InvoiceData(**bad))
        assert "invoice_date" in rep.factors, (rid, sep)
        caught += 1
    assert caught >= 30


# ---------------------------------------------------------------- EB9


def test_eb9_golden_dump_identical_to_head():
    dump = _golden_dump()
    assert len(dump) == 15  # iter 143: inv-014; iter 149: inv-015
    blob = json.dumps(dump, sort_keys=True)
    assert hashlib.sha256(blob.encode()).hexdigest() == HEAD_GOLDEN_DUMP_SHA256


def test_eb9_eval_exits_zero_with_head_identical_stdout():
    proc = subprocess.run(
        [sys.executable, str(REPO / "eval" / "run_eval.py")],
        cwd=str(REPO), capture_output=True, text=True, timeout=300,
        env=_hermetic_env(),
    )
    assert proc.returncode == 0, proc.stdout[-2000:] + proc.stderr[-2000:]
    assert hashlib.sha1(proc.stdout.encode()).hexdigest() == HEAD_EVAL_STDOUT_SHA1


# ---------------------------------------------------------------- EB10


def test_eb10_module_docstring_names_new_forms():
    doc = heuristics.__doc__ or ""
    assert "DD-MM-YYYY" in doc
    assert "20YY" in doc
    assert re.search(r"DD[/.-]MM[/.-]YY\b", doc)


def test_eb10_readme_section7_names_new_forms_and_refusal():
    sec = _readme_section7()
    assert "DD-MM-YYYY" in sec
    assert "20YY" in sec
    assert re.search(r"DD[/.-]MM[/.-]YY\b", sec)
    assert re.search(r"`YY/MM/DD` is not read", sec)
