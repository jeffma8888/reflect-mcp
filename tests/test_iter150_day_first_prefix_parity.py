"""Black-box behavioral tests for iter-150 (roadmap #235, OPERATOR pin): the
legacy day-first ``15 March 2024`` shape grounds ``invoice_date`` again after a
glued prefix (``Date-15 March 2024``, ``Invoice date: Fri-15 March 2024``),
while the iter-149 near-misses (``INV-15-Mar-2024``, ``15-Mar/2024``,
``15-Mar-24``) stay unread.

Covers EB1-EB7 and EB9 from pm.md with two-/three-sided rows (correct, wrong,
null). Isolation contract: only public behavior is driven
(``build_default_pipeline`` heuristics-only, ``InvoiceData``, the result's
``flagged_fields``, ``eval/run_eval.py`` as a subprocess); the implementation
source was not read by the tester. EB9 is a structural read of the source file
at test time (substring + line-count/length bounds), never a sha or a
``git show HEAD`` baseline (H1).

EB8 asks for a wall-clock ratio, which ship hazard H2 forbids inside the suite;
it was verified out of suite (see tester.md). No optional extras (H3), no
network, no secrets.

Assertions read ONLY the ``invoice_date`` flag entry: several of these lines
also trip the unrelated document-count flag on ``invoice_number`` (#237), so a
whole-status assertion would red for the wrong reason (pm.md fixture note).
"""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

import pytest

from reflect_mcp import build_default_pipeline
from reflect_mcp.schema import InvoiceData

REPO = Path(__file__).resolve().parents[1]
EVAL_DIR = REPO / "eval"
HEUR = REPO / "src" / "reflect_mcp" / "heuristics.py"

NOT_FOUND = "date '{d}' not found in source text"
OMIT = "source labels the invoice date as '{t}', extraction left it null"


def SRC(line: str) -> str:
    return "Acme Corp\nInvoice No: A-1\n" + line + "\nTotal: 10.00\nCurrency: USD\n"


def DATA(d):
    return {
        "vendor_name": "Acme Corp",
        "invoice_number": "A-1",
        "invoice_date": d,
        "total": 10.0,
        "currency": "USD",
    }


def _date_reasons(line: str, d) -> list[str]:
    pipe = build_default_pipeline(generator_enabled=False, critic_enabled=False)
    r = pipe.validate(SRC(line), InvoiceData(**DATA(d)))
    return [f.reason for f in r.flagged_fields if f.field == "invoice_date"]


GLUED_LEGACY = [
    "Date-15 March 2024",
    "Invoice date-15 March 2024",
    "Invoice Date.15 March 2024",
    "Dated.15 March 2024",
    "Issued on-15 March 2024",
    "Billing date.15 March 2024",
]

FALSE_ALARM_LINES = [
    "Invoice date: Fri-15 March 2024",
    "Invoice date: No.15 March 2024",
    "Period: 1-15 March 2024",
    "Invoice date: 01/03/2024-15 March 2024",
    "Invoice date: 01 March 2024-15 March 2024",
]

NEAR_MISSES = [
    "INV-15-Mar-2024",
    "Invoice date: INV-15-Mar-2024",
    "Invoice date: 15-Mar/2024",
    "Invoice date: 15-Mar-24",
]


# --------------------------------------------------------------------------- EB1


@pytest.mark.parametrize("line", GLUED_LEGACY)
def test_eb1_null_beside_glued_legacy_date_is_flagged(line):
    assert _date_reasons(line, None) == [OMIT.format(t="15 March 2024")], line


# --------------------------------------------------------------------------- EB2


@pytest.mark.parametrize("line", GLUED_LEGACY)
def test_eb2_glued_legacy_correct_date_grounds(line):
    assert _date_reasons(line, "2024-03-15") == [], line


@pytest.mark.parametrize("line", GLUED_LEGACY)
def test_eb2_glued_legacy_wrong_date_is_flagged(line):
    assert _date_reasons(line, "2024-03-16") == [NOT_FOUND.format(d="2024-03-16")], line


# --------------------------------------------------------------------------- EB3


@pytest.mark.parametrize("line", FALSE_ALARM_LINES)
def test_eb3_prefixed_correct_date_is_not_a_false_alarm(line):
    assert _date_reasons(line, "2024-03-15") == [], line


@pytest.mark.parametrize("line", FALSE_ALARM_LINES)
def test_eb3_prefixed_wrong_date_is_flagged(line):
    assert _date_reasons(line, "2024-03-16") == [NOT_FOUND.format(d="2024-03-16")], line


# --------------------------------------------------------------------------- EB4


@pytest.mark.parametrize(
    "line",
    ["Invoice date: Fri-15 March 2024", "Invoice date: No.15 March 2024", "Period: 1-15 March 2024"],
)
def test_eb4_null_arm_unflagged_as_before(line):
    assert _date_reasons(line, None) == [], line


@pytest.mark.parametrize(
    "line,token",
    [
        ("Invoice date: 01/03/2024-15 March 2024", "01/03/2024"),
        ("Invoice date: 01 March 2024-15 March 2024", "01 March 2024"),
    ],
)
def test_eb4_null_arm_quotes_first_labelled_token(line, token):
    assert _date_reasons(line, None) == [OMIT.format(t=token)], line


# --------------------------------------------------------------------------- EB5


@pytest.mark.parametrize("line", NEAR_MISSES)
def test_eb5_near_miss_does_not_ground_date(line):
    assert _date_reasons(line, "2024-03-15") == [NOT_FOUND.format(d="2024-03-15")], line


@pytest.mark.parametrize("line", NEAR_MISSES)
def test_eb5_near_miss_null_is_not_read_as_labelled(line):
    assert _date_reasons(line, None) == [], line


# --------------------------------------------------------------------------- EB6


def test_eb6_iter149_dash_form_correct_grounds():
    assert _date_reasons("Invoice date: 15-Mar-2024", "2024-03-15") == []


def test_eb6_iter149_dash_form_null_flagged():
    assert _date_reasons("Invoice date: 15-Mar-2024", None) == [OMIT.format(t="15-Mar-2024")]


def test_eb6_glued_spaced_abbrev_correct_grounds():
    assert _date_reasons("Date-1 Mar. 2026", "2026-03-01") == []


def test_eb6_glued_spaced_abbrev_null_flagged_fail_closed():
    assert _date_reasons("Date-1 Mar. 2026", None) == [OMIT.format(t="1 Mar. 2026")]


def test_eb6_glued_spaced_abbrev_wrong_flagged():
    # Two-sided control for the broad side effect: reading the token must not
    # make a wrong date pass.
    assert _date_reasons("Date-1 Mar. 2026", "2026-03-02") == [NOT_FOUND.format(d="2026-03-02")]


def test_eb6_no_prefix_spaced_abbrev_correct_grounds():
    assert _date_reasons("Invoice date: No.1 Mar. 2026", "2026-03-01") == []


# --------------------------------------------------------------------------- EB7


@pytest.fixture(scope="module")
def live_eval() -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(EVAL_DIR / "run_eval.py")],
        cwd=REPO, capture_output=True, text=True, timeout=300,
    )


def test_eb7_eval_output_unchanged(live_eval):
    out = live_eval.stdout
    assert live_eval.returncode == 0, out + live_eval.stderr
    assert re.search(r"examples\s*:\s*15\b", out), out
    assert re.search(r"field accuracy\s*:\s*91\.4%", out), out
    assert re.search(r"false alarms\s*:\s*0\b", out), out
    assert re.search(r"silent-wrong\s*:\s*0\b", out), out


# --------------------------------------------------------------------------- EB9

NEW_GUARD = r"(?:(?<!\w[/.-])|(?=\d+[a-z]*\s))"


def test_eb9_day_first_pattern_carries_new_guard_once():
    lines = HEUR.read_text(encoding="utf-8").splitlines()
    hits = [ln for ln in lines if NEW_GUARD in ln]
    assert len(hits) == 1, hits
    # The guard is no longer a bare top-level lookbehind right after (?<!\d).
    assert r"(?<!\d)(?<!\w[/.-])" not in hits[0], hits[0]


def test_eb9_heuristics_file_size_bounds():
    lines = HEUR.read_text(encoding="utf-8").splitlines()
    assert len(lines) <= 690, len(lines)
    # pm.md says "no line exceeds 110 characters", but the file already held
    # longer lines before this iteration; the measurable reading is that the
    # edited pattern line itself stays within 110 characters.
    hits = [ln for ln in lines if NEW_GUARD in ln]
    assert len(hits) == 1, hits
    assert len(hits[0]) <= 110, len(hits[0])
