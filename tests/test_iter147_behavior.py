"""Black-box behavioral tests for iter-147 (roadmap #227): amount grounding
stays linear on decimal-comma documents, with byte-identical results.

Covers EB1-EB8 from pm.md. Isolation contract: only public/module-level
behavior is driven (``run_heuristics``, ``InvoiceData``,
``heuristics._find_number_span`` as named by the spec, ``eval/run_eval.py`` as
a subprocess); the implementation source was not read.

Ship-hazard notes:
- EB5: the "reference copy of the HEAD algorithm" is replaced by a fixed
  sha256 of HEAD's ``_find_number_span`` results over a seeded 12 000-case
  generator, measured on a ``git archive HEAD`` export before shipping (H1-safe
  fixed literal; the tester may not read the source to copy the algorithm).
- EB7: a wall-clock ratio inside the suite is ship hazard H2, so the scaling
  guard counts Python ``line`` events executed in ``heuristics.py`` (a
  deterministic operation count) at N=1000 vs N=250. HEAD measures 15.6x,
  the fix 3.97x; the bound is the spec's 8.0.
No network, no secrets.
"""

from __future__ import annotations

import hashlib
import os
import random
import re
import subprocess
import sys
from pathlib import Path

import pytest

from reflect_mcp import heuristics as h
from reflect_mcp.heuristics import run_heuristics
from reflect_mcp.schema import InvoiceData

REPO = Path(__file__).resolve().parents[1]

# sha256 / None-count of _diff_dump() measured on a HEAD export (fixed literal, H1).
HEAD_DIFF_SHA256 = "ce347a04d57102f04f59bffc8ec09c0406400936a39d752d37994e4df140fa3a"
HEAD_DIFF_NONES = 8096
DIFF_CASES = 12000
# sha1 of `eval/run_eval.py` stdout (stderr excluded) on a HEAD export.
HEAD_EVAL_STDOUT_SHA1 = "7c62175d5beb49d9f7bdaf43eda67b3cd4b3e8be"  # re-pinned iter 149 (inv-015)


def _span_texts(text, rep, field):
    return [text[p.start:p.end] for p in rep.provenance.get(field) or []]


def _reasons(rep, field):
    return " | ".join(rep.reasons.get(field) or [])


# ---------------------------------------------------------------- EB1


def test_eb1_eu_token_grounds():
    text = "Gesamt: 1.234,03"
    rep = run_heuristics(text, InvoiceData(total=1234.03))
    assert _span_texts(text, rep, "total") == ["1.234,03"]
    assert "not found" not in _reasons(rep, "total")


def test_eb1_find_number_span_direct():
    text = "Gesamt: 1.234,03"
    sp = h._find_number_span(1234.03, text)
    assert sp is not None and text[sp.start:sp.end] == "1.234,03"


# ---------------------------------------------------------------- EB2


@pytest.mark.parametrize("value", [1.234, 3.0])
def test_eb2_pieces_of_eu_token_never_ground(value):
    text = "Gesamt: 1.234,03"
    rep = run_heuristics(text, InvoiceData(total=value))
    assert _span_texts(text, rep, "total") == []
    assert f"amount {value} not found in source text" in (rep.reasons.get("total") or [])
    assert h._find_number_span(value, text) is None


def test_eb2_fragments_234_and_03_do_not_ground_either():
    text = "Gesamt: 1.234,03"
    for value in (234.03, 234.0, 1.0):
        assert h._find_number_span(value, text) is None, value


# ---------------------------------------------------------------- EB3


@pytest.mark.parametrize(
    "text,field,value,expected",
    [
        ("Rabatt 12,50\nTotal 99.95", "total", 99.95, "99.95"),
        ("Menge 1.234,50 und 7.5 kg", "subtotal", 7.5, "7.5"),
    ],
)
def test_eb3_dot_token_outside_comma_tokens_grounds(text, field, value, expected):
    rep = run_heuristics(text, InvoiceData(**{field: value}))
    assert _span_texts(text, rep, field) == [expected]
    assert "not found" not in _reasons(rep, field)


def test_eb3_comma_token_still_grounds_alongside_dot_token():
    text = "Menge 1.234,50 und 7.5 kg"
    sp = h._find_number_span(1234.5, text)
    assert sp is not None and text[sp.start:sp.end] == "1.234,50"


# ---------------------------------------------------------------- EB4


@pytest.mark.parametrize(
    "text,value,expected",
    [
        ("Gutschrift: -1.234,03", -1234.03, "1.234,03"),
        ("Refund -45.10", -45.1, "45.10"),
    ],
)
def test_eb4_sign_handling_unchanged(text, value, expected):
    rep = run_heuristics(text, InvoiceData(total=value))
    assert _span_texts(text, rep, "total") == [expected]
    assert "not found" not in _reasons(rep, "total")


# ---------------------------------------------------------------- EB5

_WORDS = ["Total", "Gesamt", "MwSt", "Pos", "x", "EUR", "kg", "Rabatt", ":", "\n", "Refund"]


def _tok(rng):
    k = rng.randrange(9)
    a = rng.randrange(0, 100000) / 100
    ip, fp = f"{a:.2f}".split(".")
    grp = f"{int(ip):,}"
    if k == 0:
        return grp.replace(",", ".") + "," + fp, a  # EU grouped
    if k == 1:
        return ip + "," + fp, a  # EU ungrouped
    if k == 2:
        return grp + "." + fp, a  # US grouped
    if k == 3:
        return ip + "." + fp, a  # plain dot
    if k == 4:
        return "(" + grp + "." + fp + ")", -a  # accounting negative
    if k == 5:
        return "-" + grp.replace(",", ".") + "," + fp, -a  # signed EU
    if k == 6:
        return f"{rng.randrange(1, 29):02d}.{rng.randrange(1, 13):02d}.20{rng.randrange(10, 30)}", None
    if k == 7:
        return f"20{rng.randrange(10, 30)}-{rng.randrange(1, 13):02d}-{rng.randrange(1, 29):02d}", None
    return str(rng.randrange(0, 5000)), 0.0  # bare integer


def _diff_cases(seed=147, n=DIFF_CASES):
    rng = random.Random(seed)
    for _ in range(n):
        parts, vals = [], []
        for _ in range(rng.randrange(1, 7)):
            t, v = _tok(rng)
            parts.append(rng.choice(_WORDS))
            parts.append(t)
            if v is not None:
                vals.append(v)
        text = " ".join(parts)
        m = rng.randrange(5)
        if vals and m < 2:  # a value from the document (sign-flipped for m == 1)
            val = rng.choice(vals) * (-1 if m == 1 else 1)
        elif m == 2:  # a fragment of some token
            nums = re.findall(r"\d+(?:[.,]\d+)?", text)
            val = float(rng.choice(nums).replace(",", ".")) if nums else 1.0
        elif m == 3:  # a bare-integer miss/hit
            val = float(rng.randrange(0, 1000))
        else:  # a random (mostly missing) amount
            val = rng.randrange(0, 100000) / 100
        yield val, text


def _diff_dump():
    out, nones = [], 0
    for val, text in _diff_cases():
        sp = h._find_number_span(val, text)
        if sp is None:
            nones += 1
            out.append("N")
        else:
            out.append(f"{sp.start}:{sp.end}")
    return hashlib.sha256("|".join(out).encode()).hexdigest(), nones, len(out)


def test_eb5_differential_matches_head_over_seeded_cases():
    digest, nones, total = _diff_dump()
    assert total == DIFF_CASES >= 10000
    # the mix exercises both outcomes, so the digest is not vacuous
    assert 0 < nones < total
    assert nones == HEAD_DIFF_NONES
    assert digest == HEAD_DIFF_SHA256


def test_eb5_returned_spans_are_real_numeric_tokens():
    # Sanity on a slice of the same generator: every hit is a numeric substring
    # not glued to further digits on either side.
    for i, (val, text) in enumerate(_diff_cases()):
        if i >= 2000:
            break
        sp = h._find_number_span(val, text)
        if sp is None:
            continue
        frag = text[sp.start:sp.end]
        assert frag and frag[0].isdigit() and frag[-1].isdigit(), (val, text, frag)
        assert not (sp.start > 0 and text[sp.start - 1].isdigit()), (val, text, frag)
        assert not (sp.end < len(text) and text[sp.end].isdigit()), (val, text, frag)


# ---------------------------------------------------------------- EB6


def _eu_doc(n):
    lines = [f"Position {i}: Artikel {i}  1.234,50  12,50" for i in range(1, n + 1)]
    lines += ["Zwischensumme: 1.000,00", "MwSt: 190,00", "Gesamt: 1.190,00"]
    return "\n".join(lines)


@pytest.mark.parametrize("n", [250, 1000])
def test_eb6_wrong_amount_same_verdict(n):
    text = _eu_doc(n)
    rep = run_heuristics(text, InvoiceData(total=9999.99))
    assert rep.factors["total"] <= 0.35
    assert "amount 9999.99 not found in source text" in (rep.reasons.get("total") or [])
    assert _span_texts(text, rep, "total") == []


def test_eb6_correct_total_on_same_doc_still_grounds():
    text = _eu_doc(250)
    rep = run_heuristics(text, InvoiceData(total=1190.0))
    assert _span_texts(text, rep, "total") == ["1.190,00"]
    assert "not found" not in _reasons(rep, "total")


# ---------------------------------------------------------------- EB7


def _line_events(n):
    """Count Python 'line' events executed inside heuristics.py (deterministic)."""
    text, data = _eu_doc(n), InvoiceData(total=9999.99)
    target = h.__file__
    count = [0]

    def local(frame, event, arg):
        if event == "line":
            count[0] += 1
        return local

    def glob(frame, event, arg):
        return local if frame.f_code.co_filename == target else None

    sys.settrace(glob)
    try:
        run_heuristics(text, data)
    finally:
        sys.settrace(None)
    return count[0]


def test_eb7_failure_path_scales_linearly():
    if sys.gettrace() is not None:
        pytest.skip("another tracer (coverage/debugger) is active")
    small, large = _line_events(250), _line_events(1000)
    assert small > 0
    ratio = large / small
    assert ratio <= 8.0, f"op-count ratio N=1000/N=250 is {ratio:.2f} (HEAD was ~15.6)"


# ---------------------------------------------------------------- EB8


def _hermetic_env():
    env = {
        k: v for k, v in os.environ.items()
        if not (k.startswith(("REFLECT_", "AWS_")) or k.endswith(("_KEY", "_BASE_URL", "_TOKEN")))
    }
    env["PYTHONPATH"] = str(REPO / "src")
    return env


def test_eb8_eval_exits_zero_with_head_identical_stdout():
    proc = subprocess.run(
        [sys.executable, str(REPO / "eval" / "run_eval.py")],
        cwd=str(REPO), capture_output=True, text=True, timeout=300,
        env=_hermetic_env(),
    )
    assert proc.returncode == 0, proc.stdout[-2000:] + proc.stderr[-2000:]
    assert hashlib.sha1(proc.stdout.encode()).hexdigest() == HEAD_EVAL_STDOUT_SHA1
