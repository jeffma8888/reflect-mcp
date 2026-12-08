"""Black-box behavioral tests for iter-141 (roadmap #127): every committed
field gets exactly one ``provenance = []`` init in ``run_heuristics``, the dead
``except ValueError`` in ``_find_number_span`` is gone, and reports stay
byte-identical to HEAD.

Covers EB1-EB10 from pm.md. Isolation contract: only public behavior is driven
(``run_heuristics``, ``InvoiceData``, ``eval/run_eval.py`` as a subprocess);
EB10 is the spec's own structural guard, checked through ``ast`` on the module
file. HEAD baselines are fixed literals measured on a ``git archive HEAD``
export before the src edit (ship-safe, H1). No network, no secrets.
"""

from __future__ import annotations

import ast
import hashlib
import json
import logging
import os
import random
import subprocess
import sys
from pathlib import Path

import pytest

from reflect_mcp.heuristics import EXTRACTION_FIELDS, run_heuristics
from reflect_mcp.schema import InvoiceData

REPO = Path(__file__).resolve().parents[1]
GOLDEN = REPO / "eval" / "golden" / "dataset.jsonl"
HEUR = REPO / "src" / "reflect_mcp" / "heuristics.py"

# sha256 of _differential_dump() (factors, reason_for per field, provenance
# spans, provenance key order over golden + extra texts x 40 seeded mixes),
# measured on a HEAD export before the src edit -- fixed literal (H1).
HEAD_DIFF_SHA256 = "84b9d3007e34a1eb9ad9df6653c8dc056c989a2a369dcbbe1d03080ee4ed7a79"  # iter 143: 71 null-date cases gain the omitted invoice date reason; iter 149: inv-015 (only its 41 cases differ from HEAD src)
HEAD_DIFF_CASES = 779  # iter 143: inv-014 adds 41 golden-derived cases; iter 149: inv-015 41 more
# sha1 of `eval/run_eval.py` stdout (stderr excluded) on a HEAD export.
HEAD_EVAL_STDOUT_SHA1 = "7c62175d5beb49d9f7bdaf43eda67b3cd4b3e8be"  # re-pinned iter 149 (inv-015)


@pytest.fixture(autouse=True)
def _quiet_logs():
    logging.disable(logging.CRITICAL)
    yield
    logging.disable(logging.NOTSET)


def _hermetic_env() -> dict[str, str]:
    env = {}
    for k, v in os.environ.items():
        if k.startswith(("REFLECT_", "AWS_")) or k.endswith(("_KEY", "_BASE_URL", "_TOKEN")):
            continue
        env[k] = v
    return env


def _rows() -> list[dict]:
    return [
        json.loads(line)
        for line in GOLDEN.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


# Extra texts beyond the golden set (odd digit runs, non-ISO dates, labelled
# totals, currency names) so the differential covers >= 16 texts.
EXTRA = [
    ("Kappa Ltd\nInvoice K-77\nDate: 15/03/2024\nTotal: \u0661\u0662\u0663\u0664.\u0665 EUR",
     {"vendor_name": "Kappa Ltd", "invoice_number": "K-77", "invoice_date": "2024-03-15",
      "total": 1234.5, "currency": "EUR"}),
    ("Fullwidth Co\nRef \uff11\uff12\uff13\nAmount 108.\nTotal: 1,,,\nyen",
     {"vendor_name": "Fullwidth Co", "invoice_number": "123", "total": 108.0, "currency": "JPY"}),
    ("Big Digits\nNo. " + "9" * 5000 + "\nTotal: 12.00\nSubtotal: 10.00\nTax: 2.00\nGBP",
     {"vendor_name": "Big Digits", "subtotal": 10.0, "tax": 2.0, "total": 12.0, "currency": "GBP"}),
    ("Mixed \u0661\u0662\uff13 4\u0665\nInvoice date: March 3, 2025\nDue: 2025-04-03\nTotal: $45.00",
     {"vendor_name": "Mixed", "invoice_date": "2025-03-03", "total": 45.0, "currency": "USD"}),
]

PERTURB = {
    "vendor_name": ["Nonexistent Vendor", "acme corp", ""],
    "invoice_number": ["ZZ-9999", "5567", "1001"],
    "invoice_date": ["1999-01-01", "15/03/2024", "2024-13-01", "2026-03-14"],
    "subtotal": [0.0, 1.5, 999999.99, -100.0],
    "tax": [0.0, 8.5, 0.81, 12345.0],
    "total": [108.5, 9.81, 0.01, 1234.5, -5.0],
    "currency": ["$", "usd", "EURO", "USD", "EUR", "XYZ"],
}


def _cases() -> list[tuple[str, dict]]:
    texts = [(r["text"], dict(r["expected"])) for r in _rows()] + list(EXTRA)
    rng = random.Random(141)
    cases: list[tuple[str, dict]] = []
    for text, base in texts:
        cases.append((text, dict(base)))
        for _ in range(40):
            mix: dict = {}
            for f in EXTRACTION_FIELDS:
                pick = rng.random()
                if pick < 0.35 and f in base:
                    mix[f] = base[f]
                elif pick < 0.50:
                    mix[f] = None  # explicit null
                elif pick < 0.65:
                    continue  # omitted key
                else:
                    mix[f] = rng.choice(PERTURB[f])
            cases.append((text, mix))
    return cases


def _report_tuple(text: str, fields: dict):
    try:
        data = InvoiceData(**fields)
    except Exception as exc:  # schema refusal is not under test; record it
        return ["refused", type(exc).__name__]
    rep = run_heuristics(text, data)
    return [
        "ok",
        list(rep.factors.items()),
        [rep.reason_for(f) for f in EXTRACTION_FIELDS],
        [[k, [[s.start, s.end] for s in v]] for k, v in rep.provenance.items()],
    ]


def _differential_dump() -> list:
    return [_report_tuple(t, f) for t, f in _cases()]


def _rep(text: str, **fields):
    return run_heuristics(text, InvoiceData(**fields))


# ---------------------------------------------------------------- EB1 / EB2


def test_eb1_eb2_committed_fields_have_list_in_field_order():
    checked = 0
    for text, fields in _cases():
        try:
            data = InvoiceData(**fields)
        except Exception:
            continue
        rep = run_heuristics(text, data)
        expected = [f for f in EXTRACTION_FIELDS if getattr(data, f) is not None]
        assert list(rep.provenance) == expected, (fields, rep.provenance)
        for f in expected:
            assert isinstance(rep.provenance[f], list), (f, rep.provenance)
        checked += 1
    assert checked >= 16 * 40, checked


def test_eb1_null_and_omitted_have_no_key():
    text = "ACME CORP\nTotal: $108.50"
    explicit = _rep(text, vendor_name="ACME CORP", total=None, tax=None)
    omitted = _rep(text, vendor_name="ACME CORP")
    for rep in (explicit, omitted):
        assert list(rep.provenance) == ["vendor_name"], rep.provenance


def test_eb1_null_total_beside_labelled_total_penalized_without_key():
    rep = _rep("Total: 5.00", total=None)
    assert "total" in rep.factors and rep.factors["total"] < 1.0, rep.factors
    assert rep.reason_for("total"), rep.reasons
    assert "total" not in rep.provenance
    assert rep.provenance == {}


def test_eb2_extraction_result_json_key_order():
    from reflect_mcp.schema import ExtractionResult

    fields = {"vendor_name": "ACME CORP", "invoice_date": "2026-03-14",
              "total": 108.5, "currency": "$"}
    text = "ACME CORP\nDate: 2026-03-14\nTotal: $108.50"
    rep = _rep(text, **fields)
    assert list(rep.provenance) == ["vendor_name", "invoice_date", "total", "currency"]
    if "provenance" in getattr(ExtractionResult, "model_fields", {}):
        dumped = json.dumps({k: [s.model_dump() for s in v] for k, v in rep.provenance.items()})
        assert list(json.loads(dumped)) == list(rep.provenance)


# ---------------------------------------------------------------- EB3


@pytest.mark.parametrize("cur", ["$", "usd", "EURO"])
@pytest.mark.parametrize("text", ["ACME\nTotal: $5.00 USD", "nothing here", ""])
def test_eb3_malformed_currency_empty_list_one_reason(cur, text):
    rep = _rep(text, currency=cur)
    assert rep.provenance["currency"] == []
    reasons = rep.reasons.get("currency", [])
    assert len(reasons) == 1, reasons
    assert "is not an ISO 4217 code" in reasons[0]


# ---------------------------------------------------------------- EB4


TEXT = "ACME CORP\nInvoice #INV-1001\nDate: 2026-03-14\nTotal: $108.50\nUSD"


@pytest.mark.parametrize("field,value", [
    ("vendor_name", "Zeta Holdings"),
    ("invoice_number", "QQ-4242"),
])
def test_eb4_text_field_absent(field, value):
    rep = _rep(TEXT, **{field: value})
    assert rep.provenance[field] == []
    assert "not found in source text" in rep.reason_for(field)


@pytest.mark.parametrize("field,value", [("total", 777.77), ("subtotal", 31.4), ("tax", 2.71)])
def test_eb4_numeric_field_absent(field, value):
    rep = _rep(TEXT, **{field: value})
    assert rep.provenance[field] == []
    reason = rep.reason_for(field)
    assert "amount" in reason and "not found in source text" in reason, reason


def test_eb4_iso_date_absent():
    rep = _rep(TEXT, invoice_date="2019-07-04")
    assert rep.provenance["invoice_date"] == []
    assert "not found in source text" in rep.reason_for("invoice_date")


# ---------------------------------------------------------------- EB5


@pytest.mark.parametrize("value", ["15/03/2024", "2024-13-01"])
@pytest.mark.parametrize("text", [TEXT, "Date: 15/03/2024", ""])
def test_eb5_non_iso_date_one_reason_no_not_found(value, text):
    rep = _rep(text, invoice_date=value)
    assert rep.provenance["invoice_date"] == []
    reasons = rep.reasons.get("invoice_date", [])
    assert len(reasons) == 1, reasons
    assert "is not ISO 8601" in reasons[0]
    assert not any("not found" in r for r in reasons)


# ---------------------------------------------------------------- EB6


@pytest.mark.parametrize("field,value,token", [
    ("vendor_name", "ACME CORP", "ACME CORP"),
    ("invoice_number", "INV-1001", "INV-1001"),
    ("invoice_date", "2026-03-14", "2026-03-14"),
    ("total", 108.5, "108.50"),
    ("currency", "USD", "USD"),
])
def test_eb6_grounded_field_single_exact_span(field, value, token):
    rep = _rep(TEXT, **{field: value})
    spans = rep.provenance[field]
    assert len(spans) == 1, spans
    assert TEXT[spans[0].start:spans[0].end] == token
    assert field not in rep.factors, rep.reasons


def test_eb6_control_grounded_vs_ungrounded_differ():
    # Two-sided: same text, value shifted -> must be ungrounded.
    assert _rep(TEXT, total=108.5).provenance["total"] != []
    assert _rep(TEXT, total=108.51).provenance["total"] == []


# ---------------------------------------------------------------- EB7


ODD_TOKENS = [
    "9" * 5000,
    "\u0661\u0662\u0663\u0664.\u0665",
    "\uff11\uff12\uff13",
    "\u0661\u0662\uff13",
    "1\u0662" + "3" + "\u0664",
    "1,,,",
    "108.",
    "\u0661,,,",
    "\uff11\uff10\uff18.",
]


@pytest.mark.parametrize("token", ODD_TOKENS)
@pytest.mark.parametrize("field", ["total", "subtotal", "tax"])
def test_eb7_odd_digit_runs_never_raise(token, field):
    text = f"Vendor X\nTotal: {token}\nAmount {token} due"
    rep = run_heuristics(text, InvoiceData(**{field: 5.0}))
    assert field in rep.provenance and isinstance(rep.provenance[field], list)


def test_eb7_arabic_indic_total_grounds():
    text = "Total: \u0661\u0662\u0663\u0664.\u0665"
    rep = _rep(text, total=1234.5)
    spans = rep.provenance["total"]
    assert len(spans) == 1, (spans, rep.reasons)
    assert text[spans[0].start:spans[0].end] == "\u0661\u0662\u0663\u0664.\u0665"


def test_eb7_huge_run_does_not_ground_finite_total():
    text = "Total: " + "9" * 5000
    rep = _rep(text, total=99.0)
    assert rep.provenance["total"] == []


# ---------------------------------------------------------------- EB8


def test_eb8_differential_dump_identical_to_head():
    dump = _differential_dump()
    assert len(dump) == HEAD_DIFF_CASES
    texts = {t for t, _ in _cases()}
    assert len(texts) >= 16
    blob = json.dumps(dump, ensure_ascii=True)
    assert hashlib.sha256(blob.encode()).hexdigest() == HEAD_DIFF_SHA256


def test_eb8_dump_is_sensitive_to_order_and_spans():
    # Control: the encoding must distinguish key order and span drift, else the
    # digest pin could pass vacuously.
    a = ["ok", [], [None], [["total", [[0, 1]]], ["currency", []]]]
    b = ["ok", [], [None], [["currency", []], ["total", [[0, 1]]]]]
    c = ["ok", [], [None], [["total", [[0, 2]]], ["currency", []]]]
    enc = {json.dumps(x) for x in (a, b, c)}
    assert len(enc) == 3


# ---------------------------------------------------------------- EB9


def test_eb9_eval_exits_zero_with_head_identical_stdout():
    proc = subprocess.run(
        [sys.executable, str(REPO / "eval" / "run_eval.py")],
        cwd=str(REPO), capture_output=True, text=True, timeout=300,
        env=_hermetic_env(),
    )
    assert proc.returncode == 0, proc.stdout[-2000:] + proc.stderr[-2000:]
    assert hashlib.sha1(proc.stdout.encode()).hexdigest() == HEAD_EVAL_STDOUT_SHA1


# ---------------------------------------------------------------- EB10


def _is_prov_target(node: ast.AST) -> bool:
    if not isinstance(node, ast.Subscript):
        return False
    v = node.value
    return (isinstance(v, ast.Attribute) and v.attr == "provenance") or (
        isinstance(v, ast.Name) and v.id == "provenance"
    )


def _prov_assigns(tree: ast.AST) -> list[tuple[ast.AST, bool]]:
    """(assign node, value-is-empty-list) for every ``*.provenance[...] = ...``."""
    out = []
    for node in ast.walk(tree):
        if isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            if any(_is_prov_target(t) for t in targets):
                empty = isinstance(node.value, ast.List) and not node.value.elts
                out.append((node, empty))
    return out


def _func(tree: ast.AST, name: str) -> ast.FunctionDef:
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return node
    raise AssertionError(f"function {name} not found")


def _tree() -> ast.Module:
    return ast.parse(HEUR.read_text(encoding="utf-8"))


def test_eb10_line_cap():
    assert len(HEUR.read_text(encoding="utf-8").splitlines()) <= 690  # re-pinned iter 143 (#215 omitted invoice date)


def test_eb10_find_number_span_has_no_try():
    fn = _func(_tree(), "_find_number_span")
    assert not any(isinstance(n, ast.Try) for n in ast.walk(fn))


def test_eb10_exactly_one_empty_init_inside_run_heuristics():
    tree = _tree()
    empties = [n for n, e in _prov_assigns(tree) if e]
    assert len(empties) == 1, [ast.unparse(n) for n in empties]
    rh = _func(tree, "run_heuristics")
    inside = [n for n, e in _prov_assigns(rh) if e]
    assert inside == empties


def test_eb10_check_date_no_empty_init_but_assigns_span():
    fn = _func(_tree(), "_check_date")
    assigns = _prov_assigns(fn)
    assert not [n for n, e in assigns if e], [ast.unparse(n) for n, _ in assigns]
    assert [n for n, e in assigns if not e], "success path must still assign the span"


def test_eb10_helper_controls():
    snippet = (
        "def f(report, x):\n"
        "    report.provenance['a'] = []\n"
        "    report.provenance['b'] = [x]\n"
        "    provenance['c'] = []\n"
        "    other['d'] = []\n"
    )
    got = [(ast.unparse(n), e) for n, e in _prov_assigns(ast.parse(snippet))]
    assert sorted(got) == sorted([
        ("report.provenance['a'] = []", True),
        ("report.provenance['b'] = [x]", False),
        ("provenance['c'] = []", True),
    ])
    with pytest.raises(AssertionError):
        _func(ast.parse(snippet), "missing")
    tried = ast.parse("def g():\n    try:\n        pass\n    except ValueError:\n        pass\n")
    assert any(isinstance(n, ast.Try) for n in ast.walk(_func(tried, "g")))
