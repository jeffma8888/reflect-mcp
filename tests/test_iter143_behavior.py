"""Black-box behavioral tests for iter-143 (roadmap #215): an explicit null
``invoice_date`` beside a source line labelled as the invoice date is an
omission (factor 0.3, flagged), not an abstention.

Covers EB1-EB10 from pm.md. Isolation contract: only public behavior is driven
(``build_default_pipeline`` heuristics-only, ``run_heuristics``, ``InvoiceData``,
the CLI as a subprocess, ``eval/run_eval.py`` as a subprocess, the module
docstring and README). HEAD baselines (EB5/EB6) are fixed sha256 literals of a
dump built by THIS module, measured on a ``git archive HEAD`` export (ship-safe,
H1). Zero provider calls, no network, no secrets, no wall-clock bounds.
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

import reflect_mcp.heuristics as heuristics
from reflect_mcp import build_default_pipeline
from reflect_mcp.heuristics import run_heuristics
from reflect_mcp.schema import InvoiceData

REPO = Path(__file__).resolve().parents[1]
README = REPO / "README.md"
GOLDEN = REPO / "eval" / "golden" / "dataset.jsonl"
REPLAY = REPO / "eval" / "fixtures" / "replay.json"

REASON = "source labels the invoice date as '{t}', extraction left it null"

BASE = {
    "vendor_name": "ACME Corp",
    "invoice_number": "INV-1",
    "subtotal": 100.0,
    "tax": 8.0,
    "total": 108.0,
    "currency": "USD",
}

# EB1: (date line, labelled token)
FLAGGED = [
    ("Invoice date: 15 March 2024", "15 March 2024"),
    ("Date: 2024-03-15", "2024-03-15"),
    ("Dated: March 15, 2024", "March 15, 2024"),
    ("Issued: 2024-03-15", "2024-03-15"),
    ("Date of issue: 15 Mar 2024", "15 Mar 2024"),
    ("Billing date: 2024-03-15", "2024-03-15"),
    ("Invoice No: INV-1  Date: 2024-03-15", "2024-03-15"),
]

# EB3: date lines whose label is not an invoice-date label ("" = no date at all)
SILENT = [
    "Due date: 2024-03-15",
    "Due Date 2024-03-15",
    "Ship date: 2024-03-15",
    "Shipped: 2024-03-15",
    "Order date: 2024-03-15",
    "Delivery date: 2024-03-15",
    "Delivery: 2024-03-15",
    "Payment due: 2024-03-15",
    "Date range 1 March 2024 to 31 March 2024",
    "",
]

# EB6: committed values (correct ISO, wrong, non-ISO)
COMMITTED = ["2024-03-15", "2025-01-01", "15/03/2024", "March 15, 2024"]

# sha256 of _omitted_dump() / _committed_dump(), measured on a HEAD export with
# this very module (fixed literals, H1). Case counts pinned beside them.
HEAD_OMITTED_SHA256 = "5bf6a7dda9f42fc3ba2a7dd02d5609f841cf8165021f0acda724d48b843c86d2"
HEAD_OMITTED_CASES = 7
HEAD_COMMITTED_SHA256 = "ec49a732b55016cbef872aed24b05d597ef7649400dd5417f314549f73add124"
HEAD_COMMITTED_CASES = 68


@pytest.fixture(autouse=True)
def _quiet_logs():
    logging.disable(logging.CRITICAL)
    yield
    logging.disable(logging.NOTSET)


def _source(date_line: str) -> str:
    lines = ["ACME Corp"]
    if "INV-1" not in date_line:
        lines.append("Invoice No: INV-1")
    if date_line:
        lines.append(date_line)
    lines += ["Subtotal: 100.00", "Tax: 8.00", "Total: 108.00", "Currency: USD"]
    return "\n".join(lines)


def _pipeline():
    return build_default_pipeline(generator_enabled=False, critic_enabled=False)


def _validate(text: str, data: dict):
    return _pipeline().validate(text, InvoiceData(**data))


def _null_date() -> dict:
    return {**BASE, "invoice_date": None}


def _flag_reasons(result, field: str) -> list[str]:
    return [f.reason for f in result.flagged_fields if f.field == field]


# ----------------------------------------------------------------- dumps (EB5/6)


def _omitted_dump() -> list:
    out = []
    for line, _tok in FLAGGED:
        r = _pipeline().validate(_source(line), InvoiceData(**BASE))
        d = r.model_dump(mode="json")
        d.pop("trace_id", None)
        out.append([line, d])
    return out


def _committed_dump() -> list:
    out = []
    lines = [ln for ln, _ in FLAGGED] + SILENT
    for line in lines:
        text = _source(line)
        for value in COMMITTED:
            rep = run_heuristics(text, InvoiceData(**{**BASE, "invoice_date": value}))
            out.append([line, value, rep.factors.get("invoice_date"),
                        rep.reasons.get("invoice_date")])
    return out


def _sha(obj) -> str:
    return hashlib.sha256(
        json.dumps(obj, sort_keys=True, ensure_ascii=False).encode("utf-8")
    ).hexdigest()


# --------------------------------------------------------------------------- EB1


@pytest.mark.parametrize("line,token", FLAGGED)
def test_eb1_null_date_beside_invoice_date_label_is_flagged(line, token):
    r = _validate(_source(line), _null_date())
    assert r.status == "needs_review", (line, r.status)
    assert "invoice_date" in {f.field for f in r.flagged_fields}
    reasons = _flag_reasons(r, "invoice_date")
    assert any(REASON.format(t=token) in x for x in reasons), reasons


@pytest.mark.parametrize("line,token", FLAGGED)
def test_eb1_only_invoice_date_is_flagged(line, token):
    # The other six fields are correct and grounded: the new signal is the only flag.
    r = _validate(_source(line), _null_date())
    assert {f.field for f in r.flagged_fields} == {"invoice_date"}, _flag_reasons(r, "invoice_date")


def test_eb1_reason_exact_text_in_heuristic_report():
    rep = run_heuristics(_source("Date: 2024-03-15"), InvoiceData(**_null_date()))
    assert rep.reasons.get("invoice_date") == [REASON.format(t="2024-03-15")]


# --------------------------------------------------------------------------- EB2


@pytest.mark.parametrize("line,token", FLAGGED)
def test_eb2_factor_is_point_three(line, token):
    rep = run_heuristics(_source(line), InvoiceData(**_null_date()))
    assert rep.factor_for("invoice_date") == 0.3, rep.reasons


# --------------------------------------------------------------------------- EB3


@pytest.mark.parametrize("line", SILENT)
def test_eb3_non_invoice_date_labels_stay_silent(line):
    text = _source(line)
    r = _validate(text, _null_date())
    assert r.status == "ok", (line, [(f.field, f.reason) for f in r.flagged_fields])
    rep = run_heuristics(text, InvoiceData(**_null_date()))
    assert "invoice_date" not in rep.reasons, rep.reasons
    assert rep.factor_for("invoice_date") == 1.0


def test_eb3_control_same_sources_flag_once_labelled():
    # Two-sided: prefixing an invoice-date line onto an EB3 source flags it.
    text = _source("Invoice date: 2024-03-01\nDue date: 2024-03-15")
    r = _validate(text, _null_date())
    assert r.status == "needs_review"
    assert any(REASON.format(t="2024-03-01") in x for x in _flag_reasons(r, "invoice_date"))


# --------------------------------------------------------------------------- EB4


def test_eb4_first_labelled_token_wins_due_ignored():
    text = _source("Invoice date: 15 March 2024   Due date: 14 April 2024")
    r = _validate(text, _null_date())
    assert r.status == "needs_review"
    reasons = _flag_reasons(r, "invoice_date")
    joined = " | ".join(reasons)
    assert REASON.format(t="15 March 2024") in joined, reasons
    assert "14 April 2024" not in joined, reasons


def test_eb4_due_alone_is_ok():
    r = _validate(_source("Due date: 14 April 2024"), _null_date())
    assert r.status == "ok"
    assert _flag_reasons(r, "invoice_date") == []


def test_eb4_first_of_two_invoice_date_lines():
    text = _source("Date: 2024-03-01\nIssued: 2024-03-02")
    rep = run_heuristics(text, InvoiceData(**_null_date()))
    assert rep.reasons.get("invoice_date") == [REASON.format(t="2024-03-01")]


# --------------------------------------------------------------------------- EB5


@pytest.mark.parametrize("line,token", FLAGGED)
def test_eb5_omitted_key_is_unchecked(line, token):
    data = InvoiceData(**BASE)
    assert "invoice_date" not in data.model_fields_set
    r = _pipeline().validate(_source(line), data)
    assert r.status == "ok"
    assert _flag_reasons(r, "invoice_date") == []
    rep = run_heuristics(_source(line), data)
    assert "invoice_date" not in rep.reasons


def test_eb5_omitted_dump_equals_head():
    dump = _omitted_dump()
    assert len(dump) == HEAD_OMITTED_CASES
    assert _sha(dump) == HEAD_OMITTED_SHA256


def test_eb5_dump_encoding_control():
    # The digest is sensitive: dropping one key from one result changes it.
    dump = _omitted_dump()
    dump[0][1].pop("status")
    assert _sha(dump) != HEAD_OMITTED_SHA256


# --------------------------------------------------------------------------- EB6


def test_eb6_committed_dates_equal_head():
    dump = _committed_dump()
    assert len(dump) == HEAD_COMMITTED_CASES
    assert _sha(dump) == HEAD_COMMITTED_SHA256


def test_eb6_committed_never_carries_omission_reason():
    for line, value, _factor, reason in _committed_dump():
        assert "extraction left it null" not in " | ".join(reason or []), (line, value, reason)


def test_eb6_dump_encoding_control():
    dump = _committed_dump()
    dump[-1][2] = 0.123
    assert _sha(dump) != HEAD_COMMITTED_SHA256


# --------------------------------------------------------------------------- EB7

ALL_NULL_TEXT = "Contoso Ltd\nDate: 2026-03-14\nTotal: 120.00"


def _all_null() -> InvoiceData:
    return InvoiceData(**{k: None for k in InvoiceData.model_fields})


def test_eb7_all_null_flags_exactly_total_and_invoice_date():
    data = _all_null()
    assert set(data.model_fields_set) == set(InvoiceData.model_fields)
    r = _pipeline().validate(ALL_NULL_TEXT, data)
    assert r.status == "needs_review"
    assert {f.field for f in r.flagged_fields} == {"total", "invoice_date"}
    assert any(REASON.format(t="2026-03-14") in x for x in _flag_reasons(r, "invoice_date"))


def test_eb7_control_without_date_label_flags_only_total():
    r = _pipeline().validate("Contoso Ltd\nDue date: 2026-03-14\nTotal: 120.00", _all_null())
    assert {f.field for f in r.flagged_fields} == {"total"}


# --------------------------------------------------------------------------- EB8

STORED_TEXT = "ACME CORP\nInvoice INV-1\nDate: 2024-01-05\nTotal 108.50\n"
STORED_FIELDS = '{"vendor_name":"ACME CORP","total":108.5}'


def _env() -> dict[str, str]:
    env = {
        k: v
        for k, v in os.environ.items()
        if not (k.startswith("REFLECT_") or k.endswith("_API_KEY") or k.startswith("AWS_"))
    }
    env["PYTHONIOENCODING"] = "utf-8"
    return env


def _cli(args: list[str], stdin: str = "") -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, "-m", "reflect_mcp", *args],
        input=stdin.encode("utf-8"),
        capture_output=True,
        env=_env(),
        cwd=str(REPO),
        timeout=120,
    )


def _doc(proc) -> dict:
    out = proc.stdout.decode("utf-8")
    assert out.strip(), proc.stderr.decode("utf-8")
    return json.loads(out)


def test_eb8_stored_ok_envelope_with_null_date_now_needs_review(tmp_path):
    p = tmp_path / "inv.txt"
    p.write_text(STORED_TEXT, encoding="utf-8")
    first = _cli(["validate", "--file", str(p), "--data", STORED_FIELDS, "--heuristics-only"])
    assert first.returncode == 0, first.stderr.decode("utf-8")
    envelope = _doc(first)
    assert envelope["status"] == "ok"  # omitted key: unchecked (EB5)
    envelope["data"]["invoice_date"] = None
    piped = _cli(
        ["validate", "--file", str(p), "--data", "-", "--heuristics-only"],
        json.dumps(envelope, indent=2),
    )
    assert piped.returncode == 1, piped.stderr.decode("utf-8")
    doc = _doc(piped)
    assert doc["status"] == "needs_review"
    assert [f["field"] for f in doc["flagged_fields"]] == ["invoice_date"]
    assert REASON.format(t="2024-01-05") in doc["flagged_fields"][0]["reason"]


def test_eb8_control_envelope_without_label_stays_ok(tmp_path):
    p = tmp_path / "inv.txt"
    p.write_text(STORED_TEXT.replace("Date: 2024-01-05\n", ""), encoding="utf-8")
    env = {"status": "ok", "data": {**json.loads(STORED_FIELDS), "invoice_date": None}}
    piped = _cli(["validate", "--file", str(p), "--data", "-", "--heuristics-only"], json.dumps(env))
    assert piped.returncode == 0, piped.stderr.decode("utf-8")
    assert _doc(piped)["status"] == "ok"


# --------------------------------------------------------------------------- EB9


def _rows() -> dict:
    return {
        r["id"]: r
        for r in (json.loads(x) for x in GOLDEN.read_text(encoding="utf-8").splitlines() if x.strip())
    }


def test_eb9_golden_row_and_replay_fixture():
    row = _rows()["inv-014"]
    assert "Invoice date: 12 November 2026" in row["text"]
    assert row["expected"]["invoice_date"] == "2026-11-12"
    assert row["expected"]["total"] is not None
    replay = json.loads(REPLAY.read_text(encoding="utf-8"))["inv-014"]
    gen = json.loads(replay["generator_raw"])
    assert "invoice_date" in gen and gen["invoice_date"] is None
    for k, v in row["expected"].items():
        if k != "invoice_date":
            assert gen[k] == v, k
    critic = json.loads(replay["critic_raw"])
    assert critic["overall_confidence"] >= 0.9
    assert all(v["grounded"] for v in critic["field_verdicts"])


def test_eb9_heuristics_catch_golden_row():
    row = _rows()["inv-014"]
    data = {**row["expected"], "invoice_date": None}
    r = _validate(row["text"], data)
    assert r.status == "needs_review"
    assert any(REASON.format(t="12 November 2026") in x for x in _flag_reasons(r, "invoice_date"))


def test_eb9_eval_catches_inv014_and_keeps_threshold_exit():
    proc = subprocess.run(
        [sys.executable, str(REPO / "eval" / "run_eval.py")],
        capture_output=True, env=_env(), cwd=str(REPO), timeout=300,
    )
    out = proc.stdout.decode("utf-8")
    assert proc.returncode == 0, out + proc.stderr.decode("utf-8")
    assert "[inv-014] invoice_date: expected '2026-11-12' but got None  (flagged)" in out
    assert "(SILENT)" not in out
    assert any(ln.split(":")[0].strip() == "silent-wrong" and ln.split(":")[1].strip() == "0"
               for ln in out.splitlines()), out


# --------------------------------------------------------------------------- EB10


def test_eb10_module_docstring_lists_omitted_invoice_date():
    assert "omitted invoice date" in (heuristics.__doc__ or "").lower()


def test_eb10_readme_check_lists_and_null_contract():
    text = README.read_text(encoding="utf-8")
    low = text.lower()
    assert low.count("omitted invoice date") >= 3, low.count("omitted invoice date")
    assert "inv-014" in text
    i = text.index("Nulls are honest")
    bullet = text[i:text.index("\n", i)]
    assert "invoice_date" in bullet and "total" in bullet, bullet
    assert "`total` is the only field" not in text
