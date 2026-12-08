"""Black-box behavioral tests for iter-125 (roadmap #165): a source that labels
two or more distinct invoice numbers at line start is escalated, not silently
stitched.

When >= 2 distinct (case-insensitive) identifiers appear on line-initial
``Invoice [No|No.|Number|#|ID] [:] [#] <id>`` label lines, ``invoice_number``
gets a heuristic penalty (factor <= 0.3) with the reason
``source labels N invoice numbers (a, b); input may contain more than one
document`` -- whatever value (or null) was extracted.

Covers EB1-EB9 from pm.md. Isolation contract: only public interfaces are
driven (``build_default_pipeline``, ``run_heuristics``, ``InvoiceData``,
``ScriptedLLMClient``, ``make eval`` as a subprocess). Golden-derived variants
are built in memory from ``eval/golden/dataset.jsonl`` (no dataset edit).
No network, no secrets.
"""

from __future__ import annotations

import hashlib
import itertools
import json
import logging
import subprocess
from pathlib import Path

import pytest

from reflect_mcp import build_default_pipeline
from reflect_mcp.heuristics import run_heuristics
from reflect_mcp.schema import InvoiceData
from reflect_mcp.scripted import ScriptedLLMClient

REPO = Path(__file__).resolve().parents[1]
GOLDEN = REPO / "eval" / "golden" / "dataset.jsonl"

# Rows with exactly one line-initial invoice-number label (spec's set G).
G = ["inv-001", "inv-003", "inv-006", "inv-007", "inv-009", "inv-010",
     "inv-011", "inv-012", "inv-013"]
PAIRS = [(a, b) for a, b in itertools.permutations(G, 2)]
MARK = "more than one document"

# Fixed literals measured on a `git archive HEAD` export BEFORE this change
# (ship-safe, H1: no git baseline at test time).
# sha256 of canonical JSON {case: {"f": factors, "r": reasons}} over every EB1
# input (72 pairs x {a, b, stitched, null}) with ``invoice_number`` removed.
HEAD_OTHER_FIELDS_SHA256 = "1aa9a872f6882ede08f084e35a43fdb3da85a7c54e20f4afbc9ffed5aac94289"
# sha256 of `make eval` stdout (stderr carries per-run JSON logs, excluded).
HEAD_EVAL_STDOUT_SHA256 = "9de8541d9bc29a73290cae92d25ce23b8d0a1702b780d54f469543d717047e68"
# On HEAD every EB1 input had invoice_number factor 1.0 and no reason, and
# every golden row had empty factors and reasons (measured, same export).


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


def _concat(a: str, b: str) -> str:
    return ROWS[a]["text"] + "\n\n" + ROWS[b]["text"]


def _num(i: str) -> str:
    return ROWS[i]["expected"]["invoice_number"]


def _records(a: str, b: str) -> dict[str, dict]:
    A, B = ROWS[a]["expected"], ROWS[b]["expected"]
    return {
        "a": dict(A),
        "b": dict(B),
        "st": {**A, "invoice_number": B["invoice_number"]},
        "null": {**A, "invoice_number": None},
    }


def _reason(*ids: str) -> str:
    return (f"source labels {len(ids)} invoice numbers ({', '.join(ids)}); "
            "input may contain more than one document")


def _run(text: str, data: dict, *, critic_client=None):
    if critic_client is None:
        p = build_default_pipeline(generator_enabled=False, critic_enabled=False)
    else:
        p = build_default_pipeline(generator_enabled=False, critic_enabled=True,
                                   client_factory=lambda role: critic_client)
    return p.validate(text, InvoiceData(**data))


def _reasons(result) -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    for f in result.flagged_fields:
        out.setdefault(f.field, []).append(f.reason)
    return out


def _view(result):
    """Observable gate outcome: status, flagged fields with reasons."""
    return result.status, {k: sorted(v) for k, v in _reasons(result).items()}


def _hrep(text: str, data: dict) -> dict:
    r = run_heuristics(text, InvoiceData(**data))
    return {"f": dict(sorted(r.factors.items())),
            "r": {k: list(v) for k, v in sorted(r.reasons.items()) if v}}


def _assert_flagged_with(result, reason: str):
    assert result.status == "needs_review", (result.status, _reasons(result))
    rs = _reasons(result)
    assert "invoice_number" in rs, rs
    assert any(reason in r for r in rs["invoice_number"]), rs["invoice_number"]


# ---------------------------------------------------------------------------
# EB1 / EB2: two golden invoices concatenated -> needs_review, exact reason
# ---------------------------------------------------------------------------

def test_g_set_has_72_ordered_pairs():
    assert len(PAIRS) == 72
    assert all(len({_num(a).casefold(), _num(b).casefold()}) == 2 for a, b in PAIRS)


@pytest.mark.parametrize("a,b", PAIRS, ids=[f"{a}+{b}" for a, b in PAIRS])
def test_eb1_eb2_concatenated_pair_needs_review_both_records(a, b):
    src = _concat(a, b)
    reason = _reason(_num(a), _num(b))
    for kind in ("a", "b"):
        r = _run(src, _records(a, b)[kind])
        _assert_flagged_with(r, reason)


def test_eb2_spec_example_inv001_inv003_verbatim():
    r = _run(_concat("inv-001", "inv-003"), ROWS["inv-001"]["expected"])
    expected = ("source labels 2 invoice numbers (INV-1001, DE-2026-0042); "
                "input may contain more than one document")
    assert r.status == "needs_review"
    assert any(expected in x for x in _reasons(r)["invoice_number"]), _reasons(r)


def test_eb2_order_follows_appearance_not_record():
    # reversed source order -> reversed id order in the reason
    r = _run(_concat("inv-003", "inv-001"), ROWS["inv-001"]["expected"])
    _assert_flagged_with(r, _reason("DE-2026-0042", "INV-1001"))
    assert not any(_reason("INV-1001", "DE-2026-0042") in x
                   for x in _reasons(r)["invoice_number"])


def test_eb2_three_distinct_ids():
    src = _concat("inv-001", "inv-003") + "\n\n" + ROWS["inv-006"]["text"]
    r = _run(src, ROWS["inv-006"]["expected"])
    _assert_flagged_with(r, _reason("INV-1001", "DE-2026-0042", _num("inv-006")))


def test_eb2_ids_shown_as_first_written_case_folded_distinctness():
    # third block repeats inv-001's id in lower case: still 2 distinct ids,
    # displayed as first written
    src = (_concat("inv-001", "inv-003")
           + "\nInvoice No: " + _num("inv-001").lower())
    r = _run(src, ROWS["inv-001"]["expected"])
    _assert_flagged_with(r, _reason("INV-1001", "DE-2026-0042"))
    assert not any("3 invoice numbers" in x for x in _reasons(r)["invoice_number"])


@pytest.mark.parametrize("line,expect_flag", [
    ("Invoice No: ZZ-9999", True),
    ("Invoice No. ZZ-9999", True),
    ("Invoice Number: ZZ-9999", True),
    ("INVOICE #ZZ-9999", True),
    ("invoice id: ZZ-9999", True),
    ("   Invoice: ZZ-9999", True),
    ("Invoice ZZ-9999", True),
    ("Invoice date: 2026-03-14", False),
    ("Invoice total: 55.00", False),
    ("Invoice No: ABC-XYZ", False),   # identifier needs a digit
])
def test_eb2_label_line_forms(line, expect_flag):
    base = ROWS["inv-001"]
    r = _run(base["text"] + "\n" + line, base["expected"])
    if expect_flag:
        _assert_flagged_with(r, _reason("INV-1001", "ZZ-9999"))
    else:
        assert _view(r) == _view(_run(base["text"], base["expected"])), _reasons(r)
        assert r.status == "ok"


# ---------------------------------------------------------------------------
# EB3 / EB4: stitched record and null invoice number
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("a,b", PAIRS, ids=[f"{a}+{b}" for a, b in PAIRS])
def test_eb3_eb4_stitched_and_null_number_flagged(a, b):
    src = _concat(a, b)
    reason = _reason(_num(a), _num(b))
    recs = _records(a, b)
    for kind in ("st", "null"):
        r = _run(src, recs[kind])
        _assert_flagged_with(r, reason)


def test_eb4_null_explicitly_none():
    data = {**ROWS["inv-001"]["expected"], "invoice_number": None}
    assert InvoiceData(**data).invoice_number is None
    r = _run(_concat("inv-001", "inv-003"), data)
    _assert_flagged_with(r, _reason("INV-1001", "DE-2026-0042"))


# ---------------------------------------------------------------------------
# EB5: penalty strength and scope
# ---------------------------------------------------------------------------

def test_eb5_factor_at_most_0_3_and_other_fields_identical_to_head():
    others = {}
    for a, b in PAIRS:
        src = _concat(a, b)
        reason = _reason(_num(a), _num(b))
        for kind, d in _records(a, b).items():
            rep = run_heuristics(src, InvoiceData(**d))
            assert rep.factor_for("invoice_number") <= 0.3, (a, b, kind)
            h = _hrep(src, d)
            # HEAD had no invoice_number reason on these inputs: only ours added
            assert h["r"].get("invoice_number") == [reason], (a, b, kind, h)
            others[f"{a}+{b}:{kind}"] = {
                "f": {k: v for k, v in h["f"].items() if k != "invoice_number"},
                "r": {k: v for k, v in h["r"].items() if k != "invoice_number"},
            }
    digest = hashlib.sha256(json.dumps(others, sort_keys=True).encode()).hexdigest()
    assert digest == HEAD_OTHER_FIELDS_SHA256


def test_eb5_only_lowers_never_raises():
    # with an ungrounded invoice number, an existing penalty stays and the
    # factor does not rise above the single-document reading
    data = {**ROWS["inv-001"]["expected"], "invoice_number": "QQ-0000"}
    single = run_heuristics(ROWS["inv-001"]["text"], InvoiceData(**data))
    double = run_heuristics(_concat("inv-001", "inv-003"), InvoiceData(**data))
    assert double.factor_for("invoice_number") <= single.factor_for("invoice_number")
    s_r = list(single.reasons.get("invoice_number", []))
    d_r = list(double.reasons.get("invoice_number", []))
    for x in s_r:
        assert x in d_r, (s_r, d_r)
    assert any(MARK in x for x in d_r), d_r


# ---------------------------------------------------------------------------
# EB6 / EB7: repeated same id and mid-line references do not count
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("rid", G)
def test_eb6_repeated_same_id_is_not_second_document(rid):
    row = ROWS[rid]
    for suffix in ("\nInvoice No: " + _num(rid).lower(),
                   "\nInvoice No: " + _num(rid)):
        r0 = _run(row["text"], row["expected"])
        r1 = _run(row["text"] + suffix, row["expected"])
        assert _view(r1) == _view(r0), (rid, suffix, _reasons(r1))
        assert _hrep(row["text"] + suffix, row["expected"]) == _hrep(row["text"], row["expected"])


@pytest.mark.parametrize("rid", G)
@pytest.mark.parametrize("line", ["Payment reference: invoice ZZ-9999",
                                  "Credit applies to original invoice: ZZ-9999"])
def test_eb7_mid_line_reference_does_not_count(rid, line):
    row = ROWS[rid]
    src = row["text"] + "\n" + line
    r0 = _run(row["text"], row["expected"])
    r1 = _run(src, row["expected"])
    assert _view(r1) == _view(r0), (rid, line, _reasons(r1))
    assert _hrep(src, row["expected"]) == _hrep(row["text"], row["expected"])
    assert not any(MARK in x for xs in _reasons(r1).values() for x in xs)


# ---------------------------------------------------------------------------
# EB8: golden set unchanged; make eval stdout byte-identical to HEAD
# ---------------------------------------------------------------------------

def test_eb8_golden_rows_heuristics_identical_to_head():
    assert len(ROWS) == 15  # iter 143: inv-014; iter 149: inv-015
    for rid, row in ROWS.items():
        h = _hrep(row["text"], row["expected"])
        assert h == {"f": {}, "r": {}}, (rid, h)
        r = _run(row["text"], row["expected"])
        assert not any(MARK in x for xs in _reasons(r).values() for x in xs), rid


def test_eb8_make_eval_stdout_byte_identical_to_head():
    proc = subprocess.run(["make", "eval"], cwd=REPO, capture_output=True,
                          text=True, timeout=300)
    assert proc.returncode == 0, proc.stdout[-2000:] + proc.stderr[-2000:]
    assert "PASS: field accuracy 91.4% >= required 90.0%" in proc.stdout
    digest = hashlib.sha256(proc.stdout.encode("utf-8")).hexdigest()
    assert digest == HEAD_EVAL_STDOUT_SHA256, proc.stdout[-1500:]


# ---------------------------------------------------------------------------
# EB9: a fully confident Critic cannot clear it
# ---------------------------------------------------------------------------

def _all_confident_critique(data: dict) -> str:
    return json.dumps({
        "field_verdicts": [
            {"field": f, "confidence": 1.0, "grounded": True, "rationale": "matches source"}
            for f in data
        ],
        "overall_confidence": 1.0,
        "summary": "all fields verified",
    })


@pytest.mark.parametrize("a,b", [("inv-001", "inv-003"), ("inv-010", "inv-006")])
def test_eb9_critic_all_ones_cannot_clear(a, b):
    data = ROWS[a]["expected"]
    # control: the same scripted Critic clears the single document
    ctrl = _run(ROWS[a]["text"], data,
                critic_client=ScriptedLLMClient([_all_confident_critique(data)]))
    assert ctrl.status == "ok", _reasons(ctrl)
    client = ScriptedLLMClient([_all_confident_critique(data)])
    r = _run(_concat(a, b), data, critic_client=client)
    assert len(client.calls) == 1  # the Critic really ran
    _assert_flagged_with(r, _reason(_num(a), _num(b)))
