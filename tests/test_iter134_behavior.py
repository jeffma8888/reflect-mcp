"""Black-box behavioral tests for iter-134 (roadmap #199): one-scan
``_date_tokens`` replaces ``_find_date_span`` and the duplicate date-token
comprehension in the date-order check, with no observable behavior change.

Covers EB1-EB10 from pm.md. Isolation contract: only public behavior is
driven (``run_heuristics``, ``InvoiceData``, the spec-named helper
``_date_tokens``, ``eval/run_eval.py`` as a subprocess) plus file-level
checks the spec names (substring count, line cap, git diff scope). HEAD
baselines are fixed literals measured on a ``git archive HEAD`` export
(ship-safe, H1). No network, no secrets.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import shutil
import subprocess
import sys
from datetime import date
from pathlib import Path

import pytest

import reflect_mcp.heuristics as heuristics
from reflect_mcp.heuristics import run_heuristics
from reflect_mcp.schema import InvoiceData

REPO = Path(__file__).resolve().parents[1]
GOLDEN = REPO / "eval" / "golden" / "dataset.jsonl"
HEURISTICS_PY = REPO / "src" / "reflect_mcp" / "heuristics.py"

# sha256 of the ordered golden run_heuristics dump (see _golden_dump), measured
# on a HEAD export (PYTHONPATH=<export>/src) -- fixed literal, ship-safe (H1).
HEAD_GOLDEN_DUMP_SHA256 = "ba6427e758b62b34306e5d53fb89e377b7ed8b0fcbc50e2d4811e54465a4566d"
# sha1 of `eval/run_eval.py` stdout measured on a HEAD export (same literal as
# iter-129/131 pins; golden set unchanged).
HEAD_EVAL_STDOUT_SHA1 = "6f99f2128404289d43efd086d9fbbfdc24b5c103"

ONE_SCAN = "p.finditer(text) if target in _date_readings"
ORDER_TEXT = "Invoice date: 03/04/2024\nDue date: 25/04/2024"


@pytest.fixture(autouse=True)
def _quiet_logs():
    logging.disable(logging.CRITICAL)
    yield
    logging.disable(logging.NOTSET)


def _rows() -> list[dict]:
    return [
        json.loads(line)
        for line in GOLDEN.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _dump(rep) -> dict:
    # Ordered lists so key order and span order both count.
    return {
        "factors": list(rep.factors.items()),
        "reasons": list(rep.reasons.items()),
        "provenance": [(k, [(s.start, s.end) for s in v]) for k, v in rep.provenance.items()],
    }


def _golden_dump() -> dict:
    return {
        row["id"]: _dump(run_heuristics(row["text"], InvoiceData(**row["expected"])))
        for row in _rows()
    }


def _spans(rep, field="invoice_date"):
    return [(s.start, s.end) for s in rep.provenance[field]]


def _hermetic_env() -> dict[str, str]:
    env = {}
    for k, v in os.environ.items():
        if k.startswith(("REFLECT_", "AWS_")) or k.endswith(("_KEY", "_BASE_URL", "_TOKEN")):
            continue
        env[k] = v
    return env


# ---------------------------------------------------------------- EB1


def test_eb1_golden_has_13_rows():
    assert len(_rows()) == 13


def test_eb1_golden_dump_matches_head_export():
    dump = _golden_dump()
    assert len(dump) == 13
    blob = json.dumps(dump, sort_keys=True)
    assert hashlib.sha256(blob.encode()).hexdigest() == HEAD_GOLDEN_DUMP_SHA256


def test_eb1_golden_dates_are_grounded_with_one_span():
    # Every golden row carries an ISO invoice_date written in its text; the
    # grounding span must slice to a token of the text (sanity on the dump).
    for row in _rows():
        exp = row["expected"]
        if not exp.get("invoice_date"):
            continue
        rep = run_heuristics(row["text"], InvoiceData(**exp))
        spans = _spans(rep)
        assert len(spans) == 1, row["id"]
        s, e = spans[0]
        assert 0 <= s < e <= len(row["text"]), row["id"]


# ---------------------------------------------------------------- EB2


@pytest.mark.parametrize(
    "text,span",
    [
        ("Paid 3 April 2024; ref 2024-04-03", (5, 17)),
        ("Ref 2024-04-03 and April 3, 2024", (4, 14)),
        ("Ship 04/03/2024, invoice 3 Apr 2024", (5, 15)),
        ("Dated 03.04.2024 / 2024-04-03", (6, 16)),
        ("Total 10.00, issued 2024-04-03", (20, 30)),
    ],
)
def test_eb2_earliest_token_wins(text, span):
    rep = run_heuristics(text, InvoiceData(invoice_date="2024-04-03"))
    assert _spans(rep) == [span]
    assert "invoice_date" not in rep.factors
    assert "invoice_date" not in rep.reasons


# ---------------------------------------------------------------- EB3


def test_eb3_ungrounded_date():
    rep = run_heuristics("Total 10.00, issued 2024-04-04", InvoiceData(invoice_date="2024-04-03"))
    assert rep.provenance["invoice_date"] == []
    assert rep.factors["invoice_date"] == 0.3
    assert rep.reasons["invoice_date"] == ["date '2024-04-03' not found in source text"]


# ---------------------------------------------------------------- EB4


def test_eb4_non_iso_value():
    rep = run_heuristics("x", InvoiceData(invoice_date="03/04/2024"))
    assert rep.provenance["invoice_date"] == []
    assert rep.factors["invoice_date"] == 0.2
    assert rep.reasons["invoice_date"] == ["date '03/04/2024' is not ISO 8601 (YYYY-MM-DD)"]


# ---------------------------------------------------------------- EB5


def test_eb5_order_check_fires_on_wrong_reading():
    rep = run_heuristics(ORDER_TEXT, InvoiceData(invoice_date="2024-03-04"))
    assert _spans(rep) == [(14, 24)]
    assert rep.factors["invoice_date"] == 0.3
    assert rep.reasons["invoice_date"] == [
        "source writes numeric dates day-first; date '2024-03-04' reads them the other way"
    ]


def test_eb5_order_check_control_right_reading():
    rep = run_heuristics(ORDER_TEXT, InvoiceData(invoice_date="2024-04-03"))
    assert _spans(rep) == [(14, 24)]
    assert "invoice_date" not in rep.factors
    assert "invoice_date" not in rep.reasons


# ---------------------------------------------------------------- EB6


@pytest.mark.parametrize("value", ["2024-04-03", "2024-03-04"])
def test_eb6_order_check_abstains_without_proof(value):
    rep = run_heuristics("Invoice date: 03/04/2024", InvoiceData(invoice_date=value))
    assert _spans(rep) == [(14, 24)]
    assert "invoice_date" not in rep.factors
    assert "invoice_date" not in rep.reasons


# ---------------------------------------------------------------- EB7


def test_eb7_helper_returns_text_ordered_matches():
    text = "x 2024-04-03 y 3 April 2024 z 04/03/2024 w 03.04.2024"
    toks = heuristics._date_tokens(date(2024, 4, 3), text)
    assert isinstance(toks, list)
    assert all(isinstance(m, re.Match) for m in toks)
    assert [m.group() for m in toks] == ["2024-04-03", "3 April 2024", "04/03/2024", "03.04.2024"]
    starts = [m.start() for m in toks]
    assert starts == sorted(starts)
    assert all(text[m.start():m.end()] == m.group() for m in toks)


def test_eb7_helper_text_order_beats_pattern_order():
    # Reversed layout order: the result must follow the text, not the patterns.
    text = "w 03.04.2024 z 04/03/2024 y 3 April 2024 x 2024-04-03"
    toks = heuristics._date_tokens(date(2024, 4, 3), text)
    assert [m.group() for m in toks] == ["03.04.2024", "04/03/2024", "3 April 2024", "2024-04-03"]


@pytest.mark.parametrize("text", ["", "no dates here", "issued 2024-04-04 and 5 April 2024"])
def test_eb7_helper_empty_when_no_token(text):
    assert heuristics._date_tokens(date(2024, 4, 3), text) == []


# ---------------------------------------------------------------- EB8


def test_eb8_find_date_span_removed():
    assert not hasattr(heuristics, "_find_date_span")
    assert callable(getattr(heuristics, "_date_tokens", None))


def test_eb8_one_scan_substring_once():
    src = HEURISTICS_PY.read_text(encoding="utf-8")
    assert src.count(ONE_SCAN) == 1


def test_eb8_line_cap():
    n = len(HEURISTICS_PY.read_text(encoding="utf-8").splitlines())
    assert n <= 643, n


# ---------------------------------------------------------------- EB9


def test_eb9_diff_confined_to_heuristics():
    if shutil.which("git") is None or not (REPO / ".git").exists():
        pytest.skip("not a git checkout")
    proc = subprocess.run(
        ["git", "diff", "--name-only", "HEAD", "--", "src", "eval", "README.md"],
        cwd=str(REPO), capture_output=True, text=True, timeout=60,
    )
    if proc.returncode != 0:
        pytest.skip("git diff unavailable: " + proc.stderr[-200:])
    changed = {line.strip() for line in proc.stdout.splitlines() if line.strip()}
    # After the ship commit the diff is empty; before it, only heuristics.py.
    assert changed <= {"src/reflect_mcp/heuristics.py"}, changed


# ---------------------------------------------------------------- EB10


def test_eb10_eval_exits_zero_with_head_identical_stdout():
    proc = subprocess.run(
        [sys.executable, str(REPO / "eval" / "run_eval.py")],
        cwd=str(REPO), capture_output=True, text=True, timeout=300,
        env=_hermetic_env(),
    )
    assert proc.returncode == 0, proc.stdout[-2000:] + proc.stderr[-2000:]
    assert "91.2%" in proc.stdout
    assert hashlib.sha1(proc.stdout.encode()).hexdigest() == HEAD_EVAL_STDOUT_SHA1
