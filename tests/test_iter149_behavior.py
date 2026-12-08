"""Black-box behavioral tests for iter-149 (roadmap #216): month-name invoice
dates written with a separator, ordinal, ``of``, an abbreviation dot or a comma
before the year now ground ``invoice_date``; an explicit null beside such a
labelled date is no longer a silent ``ok``.

Covers EB1-EB9 from pm.md. Isolation contract: only public behavior is driven
(``build_default_pipeline`` heuristics-only, ``InvoiceData``, the result's
``flagged_fields`` / ``field_provenance``, ``eval/run_eval.py`` as a subprocess,
the committed golden/replay data and README); the implementation source was not
read.

Ship-hazard notes: no commit sha, no line-number locator, no ``git show HEAD``
baseline (H1). The EB8 "HEAD src = 1 false alarm" red control is re-expressed
as a structural control: the same inv-015 row with its date rewritten into a
form the spec says stays unread (``15-MAR-26``) must count as 1 false alarm, so
the row demonstrably guards date-grounding recall. No wall-clock bounds (H2),
no optional extras (H3). No network, no secrets.
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest

from reflect_mcp import build_default_pipeline
from reflect_mcp.schema import InvoiceData

REPO = Path(__file__).resolve().parents[1]
README = REPO / "README.md"
EVAL_DIR = REPO / "eval"
GOLDEN = EVAL_DIR / "golden" / "dataset.jsonl"
REPLAY = EVAL_DIR / "fixtures" / "replay.json"

NEW = [
    "15-Mar-2024",
    "15/Mar/2024",
    "15-March-2024",
    "March 15th, 2024",
    "Mar 15th 2024",
    "Mar. 15, 2024",
    "15th of March, 2024",
    "15th of March 2024",
    "15 March, 2024",
    "15th March 2024",
    "15 Mar. 2024",
]
UPPER = ["15-MAR-2024", "MARCH 15TH, 2024", "15TH OF MARCH 2024", "MAR. 15, 2024", "15/MAR/2024"]
ALL_NEW = NEW + UPPER
LEGACY = ["15 March 2024", "March 15, 2024"]

NOT_FOUND = "not found in source text"
# The iter-143 omission reason (tests/test_iter143_behavior.py, README §7) quotes
# the LABELLED SOURCE TOKEN, not the ISO date. pm.md EB4 says "a reason containing
# 2024-03-15"; that contradicts the shipped contract EB5 says must stay as at HEAD,
# so the reason is asserted against the source token (noted as PM feedback).
OMIT_REASON = "source labels the invoice date as '{t}', extraction left it null"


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


def _pipeline():
    return build_default_pipeline(generator_enabled=False, critic_enabled=False)


def _validate(text: str, data: dict):
    return _pipeline().validate(text, InvoiceData(**data))


def _flags(result) -> list[tuple[str, str]]:
    return [(f.field, f.reason) for f in result.flagged_fields]


def _date_reasons(result) -> list[str]:
    return [f.reason for f in result.flagged_fields if f.field == "invoice_date"]


# --------------------------------------------------------------------------- EB1


@pytest.mark.parametrize("form", ALL_NEW)
def test_eb1_new_form_grounds_correct_date(form):
    r = _validate(SRC("Invoice date: " + form), DATA("2024-03-15"))
    assert r.status == "ok", (form, _flags(r))
    assert list(r.flagged_fields) == [], (form, _flags(r))


# --------------------------------------------------------------------------- EB2


@pytest.mark.parametrize("form", ALL_NEW)
def test_eb2_wrong_day_is_flagged(form):
    r = _validate(SRC("Invoice date: " + form), DATA("2024-03-16"))
    assert r.status == "needs_review", (form, r.status)
    assert "invoice_date" in {f.field for f in r.flagged_fields}, (form, _flags(r))


@pytest.mark.parametrize("form", NEW)
def test_eb2_wrong_month_and_year_are_flagged(form):
    for wrong in ("2024-04-15", "2023-03-15"):
        r = _validate(SRC("Invoice date: " + form), DATA(wrong))
        assert r.status == "needs_review", (form, wrong)
        assert "invoice_date" in {f.field for f in r.flagged_fields}, (form, wrong)


# --------------------------------------------------------------------------- EB3


@pytest.mark.parametrize("form", ALL_NEW)
def test_eb3_due_only_date_is_flagged(form):
    r = _validate(SRC("Due date: " + form), DATA("2024-03-15"))
    assert r.status == "needs_review", (form, r.status)
    assert "invoice_date" in {f.field for f in r.flagged_fields}, (form, _flags(r))


# --------------------------------------------------------------------------- EB4


@pytest.mark.parametrize("form", ALL_NEW)
def test_eb4_null_beside_labelled_new_form_is_flagged(form):
    r = _validate(SRC("Invoice date: " + form), DATA(None))
    assert r.status == "needs_review", (form, r.status)
    entries = [f for f in r.flagged_fields if f.field == "invoice_date"]
    assert entries, (form, _flags(r))
    assert any(f.value is None for f in entries), [(f.value, f.reason) for f in entries]
    assert any(OMIT_REASON.format(t=form) in f.reason for f in entries), [f.reason for f in entries]


def test_eb4_control_null_without_date_line_stays_ok():
    # Two-sided: with no labelled date at all, a null invoice_date is an abstention.
    r = _validate(SRC("Reference: none"), DATA(None))
    assert r.status == "ok", _flags(r)


# --------------------------------------------------------------------------- EB5


@pytest.mark.parametrize("form", LEGACY)
def test_eb5_legacy_forms_still_ground(form):
    r = _validate(SRC("Invoice date: " + form), DATA("2024-03-15"))
    assert r.status == "ok", (form, _flags(r))
    assert list(r.flagged_fields) == []


@pytest.mark.parametrize("form", LEGACY)
def test_eb5_legacy_wrong_day_due_only_null_still_flag(form):
    wrong = _validate(SRC("Invoice date: " + form), DATA("2024-03-16"))
    assert wrong.status == "needs_review"
    assert "invoice_date" in {f.field for f in wrong.flagged_fields}
    due = _validate(SRC("Due date: " + form), DATA("2024-03-15"))
    assert due.status == "needs_review"
    assert "invoice_date" in {f.field for f in due.flagged_fields}
    null = _validate(SRC("Invoice date: " + form), DATA(None))
    assert null.status == "needs_review"
    entries = [f for f in null.flagged_fields if f.field == "invoice_date"]
    assert any(
        f.value is None and OMIT_REASON.format(t=form) in f.reason for f in entries
    ), _flags(null)


@pytest.mark.parametrize("form", ["2024-03-15", "03/15/2024", "15.03.2024"])
def test_eb5_numeric_forms_still_ground(form):
    r = _validate(SRC("Invoice date: " + form), DATA("2024-03-15"))
    assert r.status == "ok", (form, _flags(r))


# --------------------------------------------------------------------------- EB6

NEAR_MISSES = [
    "Ref: INV-15-Mar-2024",
    "Ref: X/15/Mar/2024",
    "Invoice date: 15-Mar/2024",
    "Invoice date: 15 -Mar 2024",
    "Invoice date: 15-MAR-24",
]


@pytest.mark.parametrize("line", NEAR_MISSES)
def test_eb6_near_misses_stay_unread(line):
    r = _validate(SRC(line), DATA("2024-03-15"))
    assert r.status == "needs_review", (line, r.status)
    reasons = _date_reasons(r)
    assert any(NOT_FOUND in x for x in reasons), (line, reasons)


@pytest.mark.parametrize("line", NEAR_MISSES)
def test_eb6_control_appending_a_real_date_grounds(line):
    # Two-sided: the same source plus a readable invoice-date line grounds, so the
    # near-miss red above is the near-miss itself, not some other field.
    r = _validate(SRC(line + "\nInvoice date: 15 March 2024"), DATA("2024-03-15"))
    assert not any(NOT_FOUND in x for x in _date_reasons(r)), (line, _flags(r))


# --------------------------------------------------------------------------- EB7


@pytest.mark.parametrize("form", ["March 15th, 2024", "15-Mar-2024"])
def test_eb7_provenance_span_covers_exact_date_text(form):
    src = SRC("Invoice date: " + form)
    r = _validate(src, DATA("2024-03-15"))
    spans = r.field_provenance["invoice_date"]
    assert len(spans) == 1, spans
    span = spans[0]
    assert type(span).__name__ == "ProvenanceSpan"
    assert src[span.start:span.end] == form


# --------------------------------------------------------------------------- EB8


def _golden_rows() -> list[dict]:
    return [json.loads(ln) for ln in GOLDEN.read_text().splitlines() if ln.strip()]


def test_eb8_golden_has_exactly_one_inv_015_in_a_new_form():
    rows = _golden_rows()
    ids = [r["id"] for r in rows]
    assert ids.count("inv-015") == 1, ids
    assert len(rows) == 15, ids
    row = next(r for r in rows if r["id"] == "inv-015")
    m = re.search(r"^Invoice date: (.+)$", row["text"], re.MULTILINE)
    assert m, row["text"]
    shown = m.group(1).strip()
    assert shown not in [f.replace("2024", "2026") for f in LEGACY], shown
    assert re.fullmatch(r"\d{4}-\d{2}-\d{2}", row["expected"]["invoice_date"]), row["expected"]
    others = {k: v for k, v in row["expected"].items() if k != "invoice_date"}
    assert all(v is not None for v in others.values()), others


def test_eb8_replay_entry_correct_generator_and_critic_at_095():
    replay = json.loads(REPLAY.read_text())
    assert "inv-015" in replay
    entry = replay["inv-015"]
    expected = next(r for r in _golden_rows() if r["id"] == "inv-015")["expected"]
    gen = json.loads(entry["generator_raw"])
    for field, value in expected.items():
        assert gen.get(field) == value, (field, gen.get(field), value)
    critic = json.loads(entry["critic_raw"])
    verdicts = critic["field_verdicts"]
    assert {v["field"] for v in verdicts} >= set(expected)
    assert all(v["grounded"] is True and v["confidence"] == 0.95 for v in verdicts), verdicts


def test_eb8_inv_015_grounds_heuristics_only():
    row = next(r for r in _golden_rows() if r["id"] == "inv-015")
    r = _validate(row["text"], row["expected"])
    assert r.status == "ok", _flags(r)


def _run_eval_over(rows: list[dict]) -> subprocess.CompletedProcess[str]:
    with tempfile.TemporaryDirectory() as tmp:
        dataset = Path(tmp) / "dataset.jsonl"
        dataset.write_text("".join(json.dumps(r) + "\n" for r in rows))
        code = (
            "import sys; sys.path.insert(0, {eval_dir!r}); import run_eval; "
            "run_eval.GOLDEN = run_eval.Path({dataset!r}); "
            "sys.argv = ['run_eval.py']; sys.exit(run_eval.main())"
        ).format(eval_dir=str(EVAL_DIR), dataset=str(dataset))
        return subprocess.run(
            [sys.executable, "-c", code], cwd=REPO, capture_output=True, text=True, timeout=180
        )


def test_eb8_inv_015_alone_has_zero_false_alarms():
    row = next(r for r in _golden_rows() if r["id"] == "inv-015")
    proc = _run_eval_over([row])
    assert re.search(r"false alarms\s*:\s*0\b", proc.stdout), proc.stdout + proc.stderr
    assert re.search(r"needs-review rate\s*:\s*0\.0%", proc.stdout), proc.stdout


def test_eb8_red_control_unread_form_is_one_false_alarm():
    # Structural stand-in for "HEAD src = 1 false alarm": the same row with its
    # date in a form the spec keeps unread escalates a correct date.
    row = dict(next(r for r in _golden_rows() if r["id"] == "inv-015"))
    row["text"] = re.sub(
        r"^Invoice date: .+$", "Invoice date: 15-MAR-26", row["text"], flags=re.MULTILINE
    )
    proc = _run_eval_over([row])
    assert re.search(r"false alarms\s*:\s*1\b", proc.stdout), proc.stdout + proc.stderr


@pytest.fixture(scope="module")
def live_eval() -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(EVAL_DIR / "run_eval.py")],
        cwd=REPO, capture_output=True, text=True, timeout=300,
    )


def test_eb8_live_eval_numbers(live_eval):
    out = live_eval.stdout
    assert live_eval.returncode == 0, out + live_eval.stderr
    assert re.search(r"examples\s*:\s*15\b", out), out
    assert re.search(r"false alarms\s*:\s*0\b", out), out
    assert re.search(r"silent-wrong\s*:\s*0\b", out), out
    assert re.search(r"field accuracy\s*:\s*91\.4%\s*\(96/105\)", out), out


# --------------------------------------------------------------------------- EB9


def test_eb9_threshold_exit_kept():
    proc = subprocess.run(
        [sys.executable, str(EVAL_DIR / "run_eval.py"), "--min-accuracy", "0.95"],
        cwd=REPO, capture_output=True, text=True, timeout=300,
    )
    assert proc.returncode != 0, proc.stdout
    assert "FAIL" in proc.stdout


def test_eb9_readme_eval_block_matches_live(live_eval):
    text = README.read_text()
    for label in ("examples", "field accuracy", "false alarms", "silent-wrong", "needs-review rate"):
        live = re.search(rf"^{re.escape(label)}\s*:.*$", live_eval.stdout, re.MULTILINE)
        assert live, label
        assert live.group(0) in text, (label, live.group(0))


def test_eb9_readme_names_new_shapes_and_two_digit_exclusion():
    text = README.read_text()
    assert re.search(r"\d{1,2}th of March", text), "README lacks the `of` ordinal form"
    assert re.search(r"\d{1,2}-Mar-\d{4}", text), "README lacks the separator form"
    assert re.search(r"2-digit year[^.]*not read|not read[^.]*2-digit year", text) or re.search(
        r"month-name date with a 2-digit year", text
    ), "README lacks the 2-digit-year month-name exclusion"


def test_eb9_frozen_subset_pins_unmoved():
    sys.path.insert(0, str(REPO / "tests"))
    import _golden  # noqa: PLC0415

    assert "inv-015" not in _golden.FROZEN_IDS
    assert _golden.frozen_eval().returncode == 0
