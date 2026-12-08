"""Black-box behavioral tests for iter-148 (roadmap #210): the README null
contract (§10 "Nulls are honest" and the §7 Gate bullet) names every field a
null (or omitted) value can be flagged on, and the set is DERIVED at test time
from live heuristics-only ``validate`` behaviour, never hard-coded for the
README comparison.

Covers EB1-EB7 from pm.md. Isolation contract: only public behaviour is driven
(``build_default_pipeline`` heuristics-only, ``EXTRACTION_FIELDS``, README,
``eval/run_eval.py`` as a subprocess). Zero provider calls, no network, no
secrets, no wall-clock bounds, no sha / line-number pins.
"""

from __future__ import annotations

import json
import logging
import re
import subprocess
import sys
from pathlib import Path

import pytest

from reflect_mcp import build_default_pipeline
from reflect_mcp.schema import EXTRACTION_FIELDS

REPO = Path(__file__).resolve().parents[1]
README = REPO / "README.md"
GOLDEN = REPO / "eval" / "golden" / "dataset.jsonl"

TWO = (
    "Invoice No: A-1\nVendor: Acme\nTotal: 10.00\nDate: 2024-03-01\n\n"
    "Invoice No: B-2\nTotal: 20.00\n"
)
FULL = {
    "invoice_number": "A-1",
    "vendor_name": "Acme",
    "total": 10.0,
    "invoice_date": "2024-03-01",
    "currency": "USD",
}
SINGLE = (
    "Invoice No: A-1\nVendor: Acme\nTotal: 10.00\n"
    "Invoice date: 2024-03-01\nCurrency: USD\n"
)
EXPECTED_SET = {"total", "invoice_date", "invoice_number"}
NULLS_PREFIX = "- **Nulls are honest.**"
GATE_PREFIX = "- **Gate** (`gate.py`)"
DOC_COUNT_REASON = "source labels 2 invoice numbers"


@pytest.fixture(autouse=True)
def _quiet_logs():
    logging.disable(logging.CRITICAL)
    yield
    logging.disable(logging.NOTSET)


def _pipe():
    return build_default_pipeline(generator_enabled=False, critic_enabled=False)


def _variants(base: dict):
    for f in EXTRACTION_FIELDS:
        nulled = dict(base)
        nulled[f] = None
        yield f, "null", nulled
        omitted = {k: v for k, v in base.items() if k != f}
        yield f, "omit", omitted


def _sources():
    rows = [json.loads(line) for line in GOLDEN.read_text(encoding="utf-8").splitlines() if line.strip()]
    srcs = [(r["text"], r["expected"]) for r in rows]
    srcs.append((TWO, FULL))
    return srcs


def _null_flags(src: str, data: dict) -> set[str]:
    res = _pipe().validate(src, data)
    return {ff.field for ff in res.flagged_fields if ff.value is None}


def _derived_null_flag_set() -> set[str]:
    out: set[str] = set()
    for src, base in _sources():
        for _f, _kind, data in _variants(base):
            out |= _null_flags(src, data)
    return out


@pytest.fixture(scope="module")
def derived() -> set[str]:
    logging.disable(logging.CRITICAL)
    try:
        return _derived_null_flag_set()
    finally:
        logging.disable(logging.NOTSET)


def _bullet(prefix: str) -> str:
    lines = [ln for ln in README.read_text(encoding="utf-8").splitlines() if ln.startswith(prefix)]
    assert len(lines) == 1, (prefix, len(lines))
    return lines[0]


def _backtick_fields(line: str) -> set[str]:
    return set(re.findall(r"`([^`]+)`", line)) & set(EXTRACTION_FIELDS)


# ---------------------------------------------------------------- EB1


def test_eb1_derived_null_flag_set_is_exact(derived):
    assert derived == EXPECTED_SET, derived


def test_eb1_golden_alone_gives_total_and_date_only():
    # Proves the TWO source is what contributes invoice_number (non-vacuous pool).
    rows = [json.loads(line) for line in GOLDEN.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert rows, "golden set empty"
    out: set[str] = set()
    for r in rows:
        for _f, _k, data in _variants(r["expected"]):
            out |= _null_flags(r["text"], data)
    assert out == {"total", "invoice_date"}, out


def test_eb1_two_alone_gives_invoice_number():
    out: set[str] = set()
    for _f, _k, data in _variants(FULL):
        out |= _null_flags(TWO, data)
    assert "invoice_number" in out, out


def test_eb1_extraction_fields_has_seven_members():
    assert len(EXTRACTION_FIELDS) == 7
    assert EXPECTED_SET <= set(EXTRACTION_FIELDS)


# ---------------------------------------------------------------- EB2


@pytest.mark.parametrize("kind", ["omit", "null"])
def test_eb2_two_invoice_source_flags_null_invoice_number(kind):
    data = dict(FULL)
    if kind == "omit":
        del data["invoice_number"]
    else:
        data["invoice_number"] = None
    res = _pipe().validate(TWO, data)
    assert res.status == "needs_review", res.status
    hits = [ff for ff in res.flagged_fields if ff.field == "invoice_number"]
    assert len(hits) == 1, res.flagged_fields
    ff = hits[0]
    assert ff.value is None, ff.value
    assert DOC_COUNT_REASON in (ff.reason or ""), ff.reason


# ---------------------------------------------------------------- EB3


def test_eb3_single_invoice_null_number_is_ok():
    data = dict(FULL, invoice_number=None)
    res = _pipe().validate(SINGLE, data)
    assert res.status == "ok", (res.status, res.flagged_fields)
    assert list(res.flagged_fields) == []


def test_eb3_single_invoice_null_currency_is_ok():
    res = _pipe().validate(SINGLE, dict(FULL, currency=None))
    assert res.status == "ok", (res.status, res.flagged_fields)


def test_eb3_single_invoice_omitted_total_is_ok():
    data = {k: v for k, v in FULL.items() if k != "total"}
    res = _pipe().validate(SINGLE, data)
    assert res.status == "ok", (res.status, res.flagged_fields)


def test_eb3_control_single_invoice_full_is_ok():
    res = _pipe().validate(SINGLE, dict(FULL))
    assert res.status == "ok", (res.status, res.flagged_fields)


# ---------------------------------------------------------------- EB4 / EB5


def test_eb4_nulls_bullet_fields_equal_derived_set(derived):
    assert _backtick_fields(_bullet(NULLS_PREFIX)) == derived


def test_eb5_nulls_bullet_names_invoice_number_and_two_or_more():
    b = _bullet(NULLS_PREFIX)
    assert "invoice_number" in b, b
    assert "two or more invoice numbers" in b, b


def test_eb5_nulls_bullet_says_omitted_invoice_number_is_flagged():
    b = _bullet(NULLS_PREFIX)
    i = b.index("`invoice_number`")
    # the clause naming invoice_number: up to the next sentence end
    end = b.find(".", i)
    clause = b[i:] if end == -1 else b[i:end]
    assert "omitted" in clause, clause


def test_eb5_nulls_bullet_keeps_omitted_key_sentence_once():
    b = _bullet(NULLS_PREFIX)
    assert b.count("an omitted `total` or `invoice_date` key is not checked") == 1, b


def test_eb5_nulls_bullet_drops_never_flagged():
    assert "is never flagged" not in _bullet(NULLS_PREFIX)


# ---------------------------------------------------------------- EB6


def test_eb6_gate_bullet_fields_equal_derived_set(derived):
    assert _backtick_fields(_bullet(GATE_PREFIX)) == derived


def test_eb6_gate_bullet_names_invoice_number_in_null_parenthetical():
    b = _bullet(GATE_PREFIX)
    m = re.search(r"\(plus a null[^)]*\)", b)
    assert m, b
    assert "`invoice_number`" in m.group(0), m.group(0)


# ---------------------------------------------------------------- EB7


def test_eb7_heuristics_bullet_omission_sentence_unchanged():
    text = README.read_text(encoding="utf-8")
    assert "`total` and `invoice_date` are the only fields an omission check covers" in text


def test_eb7_iter143_eb10_still_passes():
    r = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "-q",
            "-p",
            "no:cacheprovider",
            "tests/test_iter143_behavior.py::test_eb10_readme_check_lists_and_null_contract",
        ],
        cwd=REPO,
        capture_output=True,
        text=True,
    )
    assert r.returncode == 0, r.stdout + r.stderr


def test_eb7_eval_exits_zero():
    r = subprocess.run(
        [sys.executable, "eval/run_eval.py"],
        cwd=REPO,
        capture_output=True,
        text=True,
    )
    assert r.returncode == 0, r.stdout + r.stderr
    assert r.stdout.strip(), "eval printed nothing"
