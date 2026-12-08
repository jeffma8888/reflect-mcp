"""Black-box behavioral tests for iter-126 (roadmap #171): French and German
amount labels feed the existing amount-role, tax-rate and omitted-total
checks, and a ``Total HT`` line is never read as the grand total.

Covers EB1-EB10 from pm.md. Isolation contract: only public interfaces are
driven (``build_default_pipeline``, ``run_heuristics``, ``InvoiceData``,
``ScriptedLLMClient``, ``make eval`` as a subprocess, README text).
Golden-derived FR/DE variants are built in memory from
``eval/golden/dataset.jsonl`` (no dataset edit). No network, no secrets.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
import subprocess
from pathlib import Path

import pytest

from reflect_mcp import build_default_pipeline
from reflect_mcp.heuristics import run_heuristics
from reflect_mcp.schema import InvoiceData
from reflect_mcp.scripted import ScriptedLLMClient

REPO = Path(__file__).resolve().parents[1]
GOLDEN = REPO / "eval" / "golden" / "dataset.jsonl"
README = REPO / "README.md"

G8 = ["inv-001", "inv-006", "inv-007", "inv-009", "inv-010", "inv-011",
      "inv-012", "inv-013"]

# Fixed literals measured BEFORE this change on a `git archive HEAD` export
# (ship-safe, H1: no git baseline at test time).
# sha256 of canonical JSON {row_id: {"f": factors, "r": reasons}} of
# run_heuristics(row.text, InvoiceData(**row.expected)) over all 13 golden rows.
HEAD_GOLDEN_HEURISTICS_SHA256 = "d85a70cce3e015d5fd99d3326338d9de8b8b802359a73ff80c8318d89cbbc35d"  # iter 149: + inv-015 (clean; rows 1-14 unchanged)
# sha256 of `make eval` stdout (same literal pinned by iter-125 EB8).
HEAD_EVAL_STDOUT_SHA256 = "9de8541d9bc29a73290cae92d25ce23b8d0a1702b780d54f469543d717047e68"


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


def _localize(text: str, total: str, subtotal: str, tax: str) -> str:
    # Order matters: Total first, then Subtotal, then Tax (spec definition).
    text = re.sub(r"(?m)^Total\b", total, text)
    text = re.sub(r"(?m)^Subtotal\b", subtotal, text)
    text = re.sub(r"(?m)^Tax\b", tax, text)
    return text


def FR(t: str) -> str:
    return _localize(t, "Total TTC", "Total HT", "TVA")


def DE(t: str) -> str:
    return _localize(t, "Gesamtbetrag", "Nettobetrag", "MwSt.")


LOCALES = {"FR": FR, "DE": DE}


def _pipe(critic_client=None):
    if critic_client is None:
        return build_default_pipeline(generator_enabled=False, critic_enabled=False)
    return build_default_pipeline(generator_enabled=False, critic_enabled=True,
                                  client_factory=lambda role: critic_client)


def _run(text: str, data: dict, *, critic_client=None):
    return _pipe(critic_client).validate(text, InvoiceData(**data))


def _reasons(result) -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    for f in result.flagged_fields:
        out.setdefault(f.field, []).append(f.reason)
    return out


def _assert_ok(result):
    assert result.status == "ok", (result.status, _reasons(result))
    assert not result.flagged_fields, _reasons(result)


def _assert_flagged(result, field: str, fragment: str):
    rs = _reasons(result)
    assert result.status == "needs_review", (result.status, rs)
    assert field in rs, rs
    assert any(fragment in r for r in rs[field]), rs[field]


# ---------------------------------------------------------------------------
# Sanity: the golden-derived variants really are localized
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("rid", G8)
def test_variants_are_localized(rid):
    t = ROWS[rid]["text"]
    fr, de = FR(t), DE(t)
    assert re.search(r"(?m)^Total TTC\b", fr) and re.search(r"(?m)^Total HT\b", fr)
    assert re.search(r"(?m)^TVA\b", fr)
    assert "Total TTC HT" not in fr
    assert re.search(r"(?m)^Gesamtbetrag\b", de) and re.search(r"(?m)^Nettobetrag\b", de)
    assert re.search(r"(?m)^MwSt\.", de)
    assert not re.search(r"(?m)^(Total(?! TTC| HT)|Subtotal|Tax)\b", fr)
    assert not re.search(r"(?m)^(Total|Subtotal|Tax)\b", de)


# ---------------------------------------------------------------------------
# EB1: correct records stay ok
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("loc", sorted(LOCALES))
@pytest.mark.parametrize("rid", G8)
def test_eb1_correct_records_stay_ok(rid, loc):
    r = ROWS[rid]
    _assert_ok(_run(LOCALES[loc](r["text"]), r["expected"]))


# ---------------------------------------------------------------------------
# EB2: Total HT (net) extracted as the total is flagged
# ---------------------------------------------------------------------------

def _eb2_record(e: dict) -> dict:
    return {**e, "subtotal": None, "tax": None, "total": e["subtotal"]}


@pytest.mark.parametrize("loc", sorted(LOCALES))
@pytest.mark.parametrize("rid", G8)
def test_eb2_net_as_total_flagged(rid, loc):
    e = ROWS[rid]["expected"]
    res = _run(LOCALES[loc](ROWS[rid]["text"]), _eb2_record(e))
    _assert_flagged(res, "total",
                    f"source labels total as {e['total']:.2f}, extraction says {e['subtotal']}")


# ---------------------------------------------------------------------------
# EB3: German omitted total (FR keeps HEAD behaviour)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("loc", sorted(LOCALES))
@pytest.mark.parametrize("rid", G8)
def test_eb3_omitted_total_flagged(rid, loc):
    e = ROWS[rid]["expected"]
    res = _run(LOCALES[loc](ROWS[rid]["text"]), {**e, "total": None})
    _assert_flagged(res, "total",
                    f"source labels total as {e['total']:.2f}, extraction left it null")


# ---------------------------------------------------------------------------
# EB4: German (and French) tax-rate check
# ---------------------------------------------------------------------------

EB4_SRC = "Muster GmbH\nNettobetrag: 100,00 EUR\nMwSt. 19 %: 19,00 EUR\nGesamtbetrag: 119,00 EUR\n"


@pytest.mark.parametrize("label", ["MwSt.", "USt", "TVA"])
def test_eb4_tax_rate_check(label):
    src = EB4_SRC.replace("MwSt.", label)
    assert f"{label} 19 %" in src
    wrong = {"vendor_name": "Muster GmbH", "tax": 100.0, "total": 119.0, "currency": "EUR"}
    _assert_flagged(_run(src, wrong), "tax",
                    "source states a 19% tax rate; no base it applies to gives tax(100.0)")
    right = {"vendor_name": "Muster GmbH", "subtotal": 100.0, "tax": 19.0,
             "total": 119.0, "currency": "EUR"}
    _assert_ok(_run(src, right))


# ---------------------------------------------------------------------------
# EB5: French layout without false alarms
# ---------------------------------------------------------------------------

EB5_SRC = ("ACME SARL\nSous-total : 100,00 EUR\nTVA 20 % : 20,00 EUR\n"
           "Montant TTC : 120,00 EUR\nNet à payer : 120,00 EUR\n")
EB5_REC = {"vendor_name": "ACME SARL", "subtotal": 100.0, "tax": 20.0,
           "total": 120.0, "currency": "EUR"}


def test_eb5_french_layout_ok():
    _assert_ok(_run(EB5_SRC, EB5_REC))


def test_eb5_french_layout_wrong_total_flagged():
    res = _run(EB5_SRC, {**EB5_REC, "total": 100.0})
    _assert_flagged(res, "total", "source labels total as 120.00, extraction says 100.0")


# ---------------------------------------------------------------------------
# EB6: label variants (original case and upper case)
# ---------------------------------------------------------------------------

EB6 = (
    [("subtotal", l) for l in ["Netto", "Nettobetrag", "Zwischensumme", "Sous-total",
                               "Sous total", "Total HT", "Montant HT"]]
    + [("tax", l) for l in ["TVA", "MwSt", "USt"]]
    + [("total", l) for l in ["Total TTC", "Montant TTC", "Gesamtbetrag",
                              "Rechnungsbetrag", "Endbetrag", "Bruttobetrag"]]
)


def _eb6_src(label: str) -> str:
    return f"Shop\n{label}: 12.34\nRef 99.99\n"


@pytest.mark.parametrize("upper", [False, True], ids=["orig", "upper"])
@pytest.mark.parametrize("role,label", EB6, ids=[f"{r}-{l}" for r, l in EB6])
def test_eb6_label_variant_flags_mismatch(role, label, upper):
    lab = label.upper() if upper else label
    res = _run(_eb6_src(lab), {"vendor_name": "Shop", role: 99.99})
    _assert_flagged(res, role, f"source labels {role} as 12.34")


@pytest.mark.parametrize("role,label", EB6, ids=[f"{r}-{l}" for r, l in EB6])
def test_eb6_label_variant_matching_value_not_role_flagged(role, label):
    # control: the labelled value itself does not trip the amount-role check
    res = _run(_eb6_src(label), {"vendor_name": "Shop", role: 12.34})
    assert not any(f"source labels {role} as" in r
                   for r in _reasons(res).get(role, [])), _reasons(res)


# ---------------------------------------------------------------------------
# EB7: exclusions
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("line", ["Total HT: 12.34", "Total H.T.: 12.34",
                                  "Sous-total: 12.34", "Sous total: 12.34",
                                  "TOTAL HT: 12.34", "SOUS-TOTAL: 12.34"])
def test_eb7_net_lines_are_never_total_labels(line):
    res = _run(f"Shop\n{line}\n", {"vendor_name": "Shop", "total": 12.34})
    assert not any("source labels total" in r
                   for r in _reasons(res).get("total", [])), _reasons(res)
    # and a mismatching total is not "grounded against" them either
    res2 = _run(f"Shop\n{line}\nRef 99.99\n", {"vendor_name": "Shop", "total": 99.99})
    assert not any("source labels total" in r
                   for r in _reasons(res2).get("total", [])), _reasons(res2)


def test_eb7_ust_idnr_labels_no_tax():
    src = EB4_SRC.replace("Muster GmbH\n", "Muster GmbH\nUSt-IdNr.: DE123456789\n")
    right = {"vendor_name": "Muster GmbH", "subtotal": 100.0, "tax": 19.0,
             "total": 119.0, "currency": "EUR"}
    _assert_ok(_run(src, right))


@pytest.mark.parametrize("role,word", [("tax", "Must"), ("total", "Gesamtbetragsliste"),
                                       ("subtotal", "Nettoware")])
def test_eb7_words_containing_labels_label_nothing(role, word):
    res = _run(f"Shop\n{word}: 12.34\nRef 99.99\n", {"vendor_name": "Shop", role: 99.99})
    assert not any("source labels" in r
                   for rs in _reasons(res).values() for r in rs), _reasons(res)


# ---------------------------------------------------------------------------
# EB8: English unchanged
# ---------------------------------------------------------------------------

def test_eb8_net_ht_still_labels_subtotal():
    src = "Shop\nNet HT: 100.00\nTax: 10.00\nTotal: 110.00\n"
    res = _run(src, {"vendor_name": "Shop", "subtotal": 110.0, "tax": 10.0, "total": 110.0})
    _assert_flagged(res, "subtotal", "source labels subtotal as 100.00, extraction says 110.0")


def _golden_heuristics() -> dict:
    out = {}
    for rid, row in sorted(ROWS.items()):
        r = run_heuristics(row["text"], InvoiceData(**row["expected"]))
        out[rid] = {"f": dict(sorted(r.factors.items())),
                    "r": {k: list(v) for k, v in sorted(r.reasons.items()) if v}}
    return out


def test_eb8_golden_heuristics_identical_to_head():
    rep = _golden_heuristics()
    assert len(rep) == 15  # iter 143: inv-014; iter 149: inv-015
    blob = json.dumps(rep, sort_keys=True, separators=(",", ":"))
    assert hashlib.sha256(blob.encode("utf-8")).hexdigest() == HEAD_GOLDEN_HEURISTICS_SHA256, blob[:2000]


def test_eb8_make_eval_stdout_byte_identical_to_head():
    proc = subprocess.run(["make", "eval"], cwd=REPO, capture_output=True,
                          text=True, timeout=300)
    assert proc.returncode == 0, proc.stdout[-2000:] + proc.stderr[-2000:]
    assert "91.4%" in proc.stdout  # iter 149: inv-015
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


@pytest.mark.parametrize("rid", ["inv-001", "inv-010"])
def test_eb9_critic_all_ones_cannot_clear(rid):
    e = ROWS[rid]["expected"]
    src = FR(ROWS[rid]["text"])
    ctrl = _run(src, e, critic_client=ScriptedLLMClient([_all_confident_critique(e)]))
    _assert_ok(ctrl)
    data = _eb2_record(e)
    client = ScriptedLLMClient([_all_confident_critique(data)])
    res = _run(src, data, critic_client=client)
    assert len(client.calls) == 1  # the Critic really ran
    _assert_flagged(res, "total",
                    f"source labels total as {e['total']:.2f}, extraction says {e['subtotal']}")


# ---------------------------------------------------------------------------
# EB10: docs say so
# ---------------------------------------------------------------------------

def _section(num: int) -> str:
    text = README.read_text(encoding="utf-8")
    m = re.search(rf"(?ms)^## {num}\. .*?(?=^## )", text)
    assert m, f"README section {num} missing"
    return m.group(0)


def test_eb10_readme_s5_tax_rate_labels():
    s5 = _section(5)
    assert re.search(r"Tax`?/`?VAT`?/`?GST`?/`?TVA`?/`?MwSt`?/`?USt", s5), s5[-1500:]


def test_eb10_readme_s7_amount_role_labels():
    s7 = _section(7)
    for word in ["Total HT", "TVA", "Total TTC", "Nettobetrag", "MwSt", "Gesamtbetrag"]:
        assert word in s7, word
    assert re.search(r"Total HT[^.]*never[^.]*grand total|never[^.]*grand total[^.]*Total HT",
                     s7, re.I), "s7 must say a Total HT line is never the grand total"
