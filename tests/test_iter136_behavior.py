"""Black-box behavioral tests for iter-136 (roadmap #188, widened): the
heuristics catalogue names the date-order and document-count checks, and a
runtime census guard ties every module-level ``_check_*`` function in
``reflect_mcp.heuristics`` to a docstring label.

Covers EB1-EB9 from pm.md (EB10, no behavior change, and EB11, history
re-pins, are report-only -- see tester.md).

Isolation contract: this module reads README.md and the runtime ``__doc__``
and ``dir()`` of the public heuristics module; it never reads implementation
source. It spawns no processes and reads no VCS revision (no sha, no line
locator), so it is safe in a committed or shallow clone (ship hazard H1).
"""

from __future__ import annotations

import inspect
import re
import types
from pathlib import Path

import pytest

import reflect_mcp.heuristics as heuristics

REPO = Path(__file__).resolve().parents[1]
README = REPO / "README.md"

_BULLET = re.compile(r"^  - ([^:\n]+):", re.MULTILINE)

EXISTING_LABELS = {
    "grounding",
    "arithmetic",
    "date format",
    "date grounding",
    "amount-role grounding",
    "party-role grounding",
    "date-role grounding",
    "identifier-role grounding",
    "currency-code shape",
    "omitted total",
    "tax rate",
}
NEW_LABELS = {"date order", "document count"}
LATER_LABELS = {"omitted invoice date"}  # iter 143

# Existing README phrases (iter-94 map) plus the two new ones.
LABEL_TO_PHRASE: dict[str, str] = {
    "grounding": "grounding",
    "arithmetic": "arithmetic reconciliation",
    "date format": "date valid",
    "date grounding": "date grounding",
    "amount-role grounding": "amount-role grounding",
    "party-role grounding": "party-role grounding",
    "date-role grounding": "date-role grounding",
    "identifier-role grounding": "identifier-role grounding",
    "currency-code shape": "currency-code shape",
    "omitted total": "omitted total",
    "tax rate": "tax rate",
    "date order": "date order",
    "document count": "document count",
    "omitted invoice date": "omitted invoice date",  # iter 143
}

CHECK_TO_LABEL: dict[str, str] = {
    "_check_party_role": "party-role grounding",
    "_check_identifier_role": "identifier-role grounding",
    "_check_document_count": "document count",
    "_check_amount_role": "amount-role grounding",
    "_check_tax_rate": "tax rate",
    "_check_date_role": "date-role grounding",
    "_check_date_order": "date order",
    "_check_date": "date grounding",
}

ANCHORS: dict[str, tuple[str, str]] = {
    "§2": ("**programmatic pass criterion**", "substring"),
    "§5": ("**Heuristics-only mode**", "prefix"),
    "§7": ("- **Deterministic heuristics**", "prefix"),
}


# ---------------------------------------------------------------- helpers
def parse_labels(doc: str | None) -> list[str]:
    return [m.group(1).strip() for m in _BULLET.finditer(doc or "")]


def bullet_text(doc: str, label: str) -> str:
    """Bullet line for ``label`` plus its deeper-indented continuation lines."""
    lines = doc.splitlines()
    for i, line in enumerate(lines):
        m = re.match(r"^  - ([^:\n]+):", line)
        if m and m.group(1).strip() == label:
            out = [line]
            for nxt in lines[i + 1 :]:
                if nxt.startswith("    ") and not nxt.startswith("  - "):
                    out.append(nxt)
                else:
                    break
            return " ".join(s.strip() for s in out)
    raise AssertionError(f"no docstring bullet for {label!r}")


def norm(s: str) -> str:
    return s.lower().replace("-", " ")


def sections() -> dict[str, str]:
    lines = README.read_text(encoding="utf-8").splitlines()
    out: dict[str, str] = {}
    for name, (anchor, mode) in ANCHORS.items():
        if mode == "prefix":
            hits = [ln for ln in lines if ln.startswith(anchor)]
        else:
            hits = [ln for ln in lines if anchor in ln]
        assert len(hits) == 1, f"{name}: anchor {anchor!r} matched {len(hits)} lines"
        out[name] = hits[0]
    return out


def census(module: types.ModuleType = heuristics) -> set[str]:
    names = set()
    for n in dir(module):
        if not n.startswith("_check_"):
            continue
        obj = getattr(module, n)
        if inspect.isfunction(obj) and obj.__module__ == module.__name__:
            names.add(n)
    return names


# ---------------------------------------------------------------- EB1
def test_eb1_docstring_has_exactly_13_labels():
    labels = parse_labels(heuristics.__doc__)
    assert len(labels) == 14, labels  # iter 143 added omitted invoice date
    assert set(labels) == EXISTING_LABELS | NEW_LABELS | LATER_LABELS


def test_eb1_no_duplicate_labels():
    labels = parse_labels(heuristics.__doc__)
    assert len(labels) == len(set(labels))


def test_eb1_all_existing_labels_still_present():
    labels = set(parse_labels(heuristics.__doc__))
    assert EXISTING_LABELS <= labels, EXISTING_LABELS - labels


# ---------------------------------------------------------------- EB2
def test_eb2_date_order_bullet_explains_rule():
    text = bullet_text(heuristics.__doc__, "date order")
    low = text.lower()
    assert ("day-first" in low and "month-first" in low) or "day/month" in low, text
    assert "penaliz" in low or "penalis" in low, text
    assert "other way" in low or "opposite" in low or "against" in low, text


def test_eb2_document_count_bullet_explains_rule():
    text = bullet_text(heuristics.__doc__, "document count")
    low = text.lower()
    assert "invoice_number" in text, text
    assert "more than one document" in low or "two or more" in low, text
    assert "penaliz" in low or "penalis" in low, text


def test_eb2_bullet_text_helper_is_scoped_to_one_bullet():
    # control: the date-order bullet must not swallow the next bullet's text
    text = bullet_text(heuristics.__doc__, "date order")
    assert "  - " not in text
    assert text.count(":") >= 1
    with pytest.raises(AssertionError):
        bullet_text(heuristics.__doc__, "no such label")


# ---------------------------------------------------------------- EB3-EB5
@pytest.mark.parametrize("section", ["§2", "§5", "§7"])
@pytest.mark.parametrize("phrase", ["date order", "document count"])
def test_eb3_to_eb5_sections_name_new_checks(section, phrase):
    line = sections()[section]
    assert norm(phrase) in norm(line), f"{section} lacks {phrase!r}"


def test_eb3_to_eb5_folding_rule_is_hyphen_and_case_insensitive():
    assert norm("Date-Order") == norm("date order")
    assert norm("DOCUMENT COUNT") in norm("x document-count y")
    assert norm("date order") not in norm("date ordinal")


# ---------------------------------------------------------------- EB6
@pytest.mark.parametrize("section", ["§2", "§5", "§7"])
def test_eb6_each_line_explains_both_checks(section):
    line = sections()[section].lower()
    assert "day-first" in line or "month-first" in line, section
    assert "more than one document" in line or "two or more invoice" in line, section


# ---------------------------------------------------------------- EB7
def test_eb7_map_keys_equal_docstring_labels():
    assert set(LABEL_TO_PHRASE) == set(parse_labels(heuristics.__doc__))


def test_eb7_all_39_pairs_hold():
    secs = sections()
    pairs = [(s, p) for s in secs for p in LABEL_TO_PHRASE.values()]
    assert len(pairs) == 42  # iter 143: 14 labels x 3 lists
    missing = [(s, p) for s, p in pairs if norm(p) not in norm(secs[s])]
    assert missing == []


def test_eb7_each_anchor_matches_exactly_one_line():
    lines = README.read_text(encoding="utf-8").splitlines()
    for name, (anchor, mode) in ANCHORS.items():
        if mode == "prefix":
            n = sum(ln.startswith(anchor) for ln in lines)
        else:
            n = sum(anchor in ln for ln in lines)
        assert n == 1, (name, n)


def test_eb7_removing_new_phrase_from_a_section_is_detected():
    # non-vacuous control: strip "date order" from §5 and the pair goes missing
    secs = sections()
    stripped = re.sub("date[- ]order", "XX", secs["§5"], flags=re.IGNORECASE)
    assert norm("date order") in norm(secs["§5"])
    assert norm("date order") not in norm(stripped)


# ---------------------------------------------------------------- EB8
def test_eb8_census_equals_check_map():
    found = census()
    assert found == set(CHECK_TO_LABEL), {
        "unmapped": found - set(CHECK_TO_LABEL),
        "stale": set(CHECK_TO_LABEL) - found,
    }


def test_eb8_census_has_8_names_including_transitive_checks():
    found = census()
    assert len(found) == 8
    # called from _check_date, not run_heuristics: the census must still see them
    assert {"_check_date_order", "_check_date_role"} <= found


def test_eb8_every_map_value_is_a_docstring_label():
    labels = set(parse_labels(heuristics.__doc__))
    assert set(CHECK_TO_LABEL.values()) <= labels, set(CHECK_TO_LABEL.values()) - labels


def test_eb8_census_ignores_foreign_and_non_function_attrs(monkeypatch):
    def foreign():  # __module__ is this test module
        return None

    monkeypatch.setattr(heuristics, "_check_foreign", foreign, raising=False)
    monkeypatch.setattr(heuristics, "_check_constant", 42, raising=False)
    assert census() == set(CHECK_TO_LABEL)


# ---------------------------------------------------------------- EB9
def test_eb9_new_check_function_is_caught(monkeypatch):
    def _check_brand_new():
        return None

    _check_brand_new.__module__ = "reflect_mcp.heuristics"
    monkeypatch.setattr(heuristics, "_check_brand_new", _check_brand_new, raising=False)
    assert census() ^ set(CHECK_TO_LABEL) == {"_check_brand_new"}


def test_eb9_removed_date_order_bullet_is_caught(monkeypatch):
    doc = heuristics.__doc__
    assert "  - date order:" in doc
    cut = re.sub(r"^  - date order:.*\n(?:    .*\n)*", "", doc, flags=re.MULTILINE)
    assert cut != doc
    monkeypatch.setattr(heuristics, "__doc__", cut)
    labels = set(parse_labels(heuristics.__doc__))
    assert CHECK_TO_LABEL["_check_date_order"] not in labels
    assert len(labels) == 13  # iter 143: 14 labels minus the cut one
    # every other mapped check still resolves
    others = {v for k, v in CHECK_TO_LABEL.items() if k != "_check_date_order"}
    assert others <= labels


def test_eb9_removed_document_count_bullet_is_caught(monkeypatch):
    doc = heuristics.__doc__
    cut = re.sub(r"^  - document count:.*\n(?:    .*\n)*", "", doc, flags=re.MULTILINE)
    assert cut != doc
    monkeypatch.setattr(heuristics, "__doc__", cut)
    assert CHECK_TO_LABEL["_check_document_count"] not in set(parse_labels(heuristics.__doc__))


# ---------------------------------------------------------------- module hygiene
def test_module_has_no_subprocess_or_vcs_access():
    src = Path(__file__).read_text(encoding="utf-8")
    banned = ["import " + "subprocess", "git " + "show", "git " + "archive", "git " + "diff"]
    for b in banned:
        assert b not in src, b
