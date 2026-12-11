"""Black-box behavioral tests for iter-154 (roadmap #241 + OPERATOR pin #242).

#241: README section 7's Generator and Critic bullets state which reply shapes
each stage reads on call 1 and which still cost a second paid call; this module
is the executable guard that keeps those sentences true.
#242: the trailing-comma repair stays correct (and linear) on an unterminated
string of escaped quotes.

  EB1  Generator call-1 shapes -> 1 call, valid result
  EB2  Generator retried shapes -> 2 calls, the second reply's result
  EB3  Critic call-1 shapes -> 1 call
  EB4  Critic retried shapes (one-key wrapper, two-item array, truncated) -> 2 calls
  EB5  README Generator bullet names the shapes and says the two-item array is retried
  EB6  README Critic bullet names the call-1 shapes and the retried ones
  EB7  two-way guard: the README's own classification of each shape == measured calls
  EB8  160 KB unterminated escaped-quote string -> ParseError (CPU measured out of band)
  EB9  the string branch keeps commas / escaped quotes inside strings verbatim
  EB10 unterminated string then ", }" -> ParseError; '[{"a": 1,}]' -> {"a": 1}

Isolation contract: written from the spec (pm.md), README, existing tests and
the product's runtime behaviour only. No implementation source, engineer or
reviewer notes, or diff was read.

Ship hazards: no commit sha, no line-number pin, no ``git show HEAD`` baseline
(README bullets are located by their ``- **Generator**`` / ``- **Critic**``
prefix at test time), no wall-clock bound, no optional extra imported.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from reflect_mcp.critic import Critic
from reflect_mcp.generator import Generator
from reflect_mcp.schema import InvoiceData
from reflect_mcp.parsing import ParseError, parse_json_object
from reflect_mcp.scripted import ScriptedLLMClient
from tests.conftest import CORRECT_EXTRACTION, SOURCE

README = Path(__file__).resolve().parent.parent / "README.md"

# ------------------------------------------------------------------ canonical replies

GEN_V = json.dumps(CORRECT_EXTRACTION)
GEN_SECOND = dict(CORRECT_EXTRACTION, vendor_name="SECOND REPLY CO")
GEN_SECOND_V = json.dumps(GEN_SECOND)


def _crit(overall: float) -> str:
    verdicts = [
        {"field": f, "confidence": 0.9, "grounded": True, "rationale": "matches source"}
        for f in CORRECT_EXTRACTION
    ]
    return json.dumps(
        {"field_verdicts": verdicts, "overall_confidence": overall, "summary": "ok"}
    )


CRIT_V = _crit(0.81)
CRIT_SECOND_V = _crit(0.42)


def _shapes(v: str, wrapper_key: str) -> dict[str, str]:
    """Every reply shape the spec names, built from one canonical reply ``v``."""
    cut = v.index('"', v.index(":") + 3)  # inside the first string value
    return {
        "plain": v,
        "fence": "```json\n" + v + "\n```",
        "prose_before": "Here is the JSON you asked for:\n" + v,
        "prose_after": v + "\nLet me know if you need anything else.",
        "preamble": "I used the {field: value} format you asked for:\n" + v,
        "wrapper": "{" + json.dumps(wrapper_key) + ": " + v + "}",
        "one_item": "[" + v + "]",
        "trailing": v[:-1] + ", }",
        "two_item": "[" + v + "," + v + "]",
        "truncated": v[:cut],
    }


GEN_SHAPES = _shapes(GEN_V, "invoice")
CRIT_SHAPES = _shapes(CRIT_V, "critique")

# Spec EB1-EB4, as fixed literals: shape -> calls.
GEN_EXPECTED = {
    "plain": 1, "fence": 1, "prose_before": 1, "prose_after": 1, "preamble": 1,
    "wrapper": 1, "one_item": 1, "trailing": 1, "two_item": 2, "truncated": 2,
}
CRIT_EXPECTED = dict(GEN_EXPECTED, wrapper=2)


def _data() -> InvoiceData:
    return InvoiceData(**CORRECT_EXTRACTION)


def GEN(reply: str):
    client = ScriptedLLMClient([reply, GEN_SECOND_V])
    out = Generator(client, max_retries=1).generate(SOURCE)
    return out, len(client.calls)


def CRIT(reply: str):
    client = ScriptedLLMClient([reply, CRIT_SECOND_V])
    out = Critic(client, max_retries=1).critique(SOURCE, _data())
    return out, len(client.calls)


def test_shape_builders_are_what_they_claim() -> None:
    # Self-check of the fixtures so a malformed builder cannot fake a result.
    for shapes in (GEN_SHAPES, CRIT_SHAPES):
        assert isinstance(json.loads(shapes["one_item"]), list)
        assert len(json.loads(shapes["one_item"])) == 1
        assert len(json.loads(shapes["two_item"])) == 2
        assert len(json.loads(shapes["wrapper"])) == 1
        assert shapes["trailing"].endswith(", }")
        with pytest.raises(json.JSONDecodeError):
            json.loads(shapes["trailing"])
        with pytest.raises(json.JSONDecodeError):
            json.loads(shapes["truncated"])
    assert GEN_SHAPES["truncated"].endswith('"ACME CORP')


# ------------------------------------------------------------------ EB1 / EB2

_GEN_CALL1 = [k for k, n in GEN_EXPECTED.items() if n == 1]
_GEN_RETRY = [k for k, n in GEN_EXPECTED.items() if n == 2]


@pytest.mark.parametrize("shape", _GEN_CALL1)
def test_eb1_generator_call1_shape(shape: str) -> None:
    out, calls = GEN(GEN_SHAPES[shape])
    assert calls == 1
    assert out.model_dump(mode="json") == CORRECT_EXTRACTION


@pytest.mark.parametrize("shape", _GEN_RETRY)
def test_eb2_generator_retried_shape(shape: str) -> None:
    out, calls = GEN(GEN_SHAPES[shape])
    assert calls == 2
    assert out.model_dump(mode="json") == GEN_SECOND


def test_eb1_eb2_shape_lists_match_spec() -> None:
    assert sorted(_GEN_CALL1) == sorted(
        ["plain", "fence", "prose_before", "prose_after", "preamble",
         "wrapper", "one_item", "trailing"]
    )
    assert sorted(_GEN_RETRY) == ["truncated", "two_item"]


# ------------------------------------------------------------------ EB3 / EB4

_CRIT_CALL1 = [k for k, n in CRIT_EXPECTED.items() if n == 1]
_CRIT_RETRY = [k for k, n in CRIT_EXPECTED.items() if n == 2]


@pytest.mark.parametrize("shape", _CRIT_CALL1)
def test_eb3_critic_call1_shape(shape: str) -> None:
    out, calls = CRIT(CRIT_SHAPES[shape])
    assert calls == 1
    assert out.overall_confidence == pytest.approx(0.81)


@pytest.mark.parametrize("shape", _CRIT_RETRY)
def test_eb4_critic_retried_shape(shape: str) -> None:
    out, calls = CRIT(CRIT_SHAPES[shape])
    assert calls == 2
    assert out.overall_confidence == pytest.approx(0.42)


def test_eb3_eb4_shape_lists_match_spec() -> None:
    assert "wrapper" not in _CRIT_CALL1
    assert sorted(_CRIT_RETRY) == ["truncated", "two_item", "wrapper"]
    assert len(_CRIT_CALL1) == 7


# ------------------------------------------------------------------ README parsing


def _bullet(prefix: str, text: str | None = None) -> str:
    text = README.read_text(encoding="utf-8") if text is None else text
    lines = [ln for ln in text.splitlines() if ln.startswith(prefix)]
    assert len(lines) == 1, f"expected exactly one README line starting {prefix!r}"
    return lines[0]


GEN_PREFIX = "- **Generator**"
CRIT_PREFIX = "- **Critic**"

_CODE_SPAN = re.compile(r"(`+)(.+?)\1", re.S)


def _clauses(bullet: str) -> list[tuple[str, list[str]]]:
    """Split a bullet into clauses (on '. ' / ': ' / '; ' outside code spans).

    Returns (clause prose with code spans blanked, [code-span contents]).
    """
    spans: list[str] = []

    def _hold(m: re.Match) -> str:
        spans.append(m.group(2).strip())
        return f"\x00{len(spans) - 1}\x00"

    held = _CODE_SPAN.sub(_hold, bullet)
    out = []
    for part in re.split(r"[.:;]\s+", held):
        idx = [int(i) for i in re.findall(r"\x00(\d+)\x00", part)]
        prose = re.sub(r"\x00\d+\x00", " ", part)
        out.append((prose, [spans[i] for i in idx]))
    return out


def _is_retry_clause(prose: str) -> bool:
    return re.search(r"\bretr(?:y|ied|ies)\b", prose, re.I) is not None


# README marker per shape: ("token", s) matches a code span exactly,
# ("word", s) matches a prose word.
def _markers(wrapper_token: str) -> dict[str, tuple[str, str]]:
    return {
        "fence": ("word", "fence"),
        "prose_before": ("word", "prose"),
        "prose_after": ("word", "prose"),
        "preamble": ("word", "preamble"),
        "wrapper": ("token", wrapper_token),
        "one_item": ("token", "[{...}]"),
        "trailing": ("token", "{...,}"),
        "two_item": ("token", "[{...},{...}]"),
        "truncated": ("word", "truncated"),
    }


GEN_MARKERS = _markers('{"invoice": {...}}')
CRIT_MARKERS = _markers('{"critique": {...}}')


def readme_calls(bullet: str, markers: dict[str, tuple[str, str]]) -> dict[str, int]:
    """The README's own claim: shape -> 1 (read on call 1) or 2 (retried)."""
    clauses = _clauses(bullet)
    claims: dict[str, int] = {}
    for shape, (kind, needle) in markers.items():
        hits = [
            prose
            for prose, spans in clauses
            if (needle in spans if kind == "token"
                else re.search(rf"\b{re.escape(needle)}\b", prose, re.I))
        ]
        assert hits, f"README bullet does not name shape {shape!r} ({needle!r})"
        verdicts = {2 if _is_retry_clause(p) else 1 for p in hits}
        assert len(verdicts) == 1, f"README is ambiguous about {shape!r}"
        claims[shape] = verdicts.pop()
    return claims


# ------------------------------------------------------------------ EB5


@pytest.mark.parametrize(
    "token", ["`[{...}]`", "`{...,}`", '`{"invoice": {...}}`', "`[{...},{...}]`"]
)
def test_eb5_generator_bullet_tokens(token: str) -> None:
    assert token in _bullet(GEN_PREFIX)


def test_eb5_generator_bullet_words() -> None:
    b = _bullet(GEN_PREFIX)
    assert "fence" in b
    assert ("retried" in b) or ("retry" in b)


def test_eb5_two_item_sentence_says_retried() -> None:
    b = _bullet(GEN_PREFIX)
    sentences = [s for s in re.split(r"(?<=[a-z)`])\.\s+", b) if "`[{...},{...}]`" in s]
    assert len(sentences) == 1
    assert "retried" in sentences[0]


# ------------------------------------------------------------------ EB6


def test_eb6_critic_bullet_names_call1_shapes() -> None:
    b = _bullet(CRIT_PREFIX)
    same_as_gen = re.search(r"same .*shapes as the Generator", b) is not None
    assert ("`[{...}]`" in b and "`{...,}`" in b) or same_as_gen


def test_eb6_critic_bullet_wrapper_is_retried() -> None:
    b = _bullet(CRIT_PREFIX)
    claims = readme_calls(b, CRIT_MARKERS)
    assert '{"critique": {...}}' in b
    assert claims["wrapper"] == 2


def test_eb6_critic_bullet_two_item_and_truncated_retried() -> None:
    claims = readme_calls(_bullet(CRIT_PREFIX), CRIT_MARKERS)
    assert claims["two_item"] == 2
    assert claims["truncated"] == 2


# ------------------------------------------------------------------ EB7 (two-way guard)


@pytest.mark.parametrize("shape", sorted(GEN_MARKERS))
def test_eb7_generator_readme_matches_code(shape: str) -> None:
    claim = readme_calls(_bullet(GEN_PREFIX), GEN_MARKERS)[shape]
    _, calls = GEN(GEN_SHAPES[shape])
    assert claim == calls, f"README says {claim} call(s) for {shape}, code makes {calls}"


@pytest.mark.parametrize("shape", sorted(CRIT_MARKERS))
def test_eb7_critic_readme_matches_code(shape: str) -> None:
    claim = readme_calls(_bullet(CRIT_PREFIX), CRIT_MARKERS)[shape]
    _, calls = CRIT(CRIT_SHAPES[shape])
    assert claim == calls, f"README says {claim} call(s) for {shape}, code makes {calls}"


def test_eb7_readme_classification_equals_spec_table() -> None:
    gen = readme_calls(_bullet(GEN_PREFIX), GEN_MARKERS)
    crit = readme_calls(_bullet(CRIT_PREFIX), CRIT_MARKERS)
    assert gen == {k: v for k, v in GEN_EXPECTED.items() if k != "plain"}
    assert crit == {k: v for k, v in CRIT_EXPECTED.items() if k != "plain"}


def test_eb7_guard_detects_a_flipped_readme() -> None:
    # The classifier must be sensitive: a README that claimed the Critic reads
    # the wrapper on call 1 disagrees with the measured 2 calls.
    flipped = (
        "- **Critic** (`critic.py`) — reads a fence, prose, a preamble, a one-item "
        'array `[{...}]`, a trailing comma `{...,}` and a one-key wrapper `{"critique": {...}}` '
        "on call 1. A two-item array `[{...},{...}]` or a truncated reply is retried."
    )
    claims = readme_calls(_bullet(CRIT_PREFIX, flipped), CRIT_MARKERS)
    _, calls = CRIT(CRIT_SHAPES["wrapper"])
    assert claims["wrapper"] == 1
    assert claims["wrapper"] != calls
    assert claims["two_item"] == 2 and claims["fence"] == 1


def test_eb7_guard_fails_on_unnamed_shape() -> None:
    bare = "- **Critic** (`critic.py`) — retried on parse failure."
    with pytest.raises(AssertionError):
        readme_calls(_bullet(CRIT_PREFIX, bare), CRIT_MARKERS)


# ------------------------------------------------------------------ EB8-EB10 (pin)


def test_eb8_long_unterminated_escaped_quotes_raise_parse_error() -> None:
    raw = '{"a": "' + '\\"' * 80000
    assert len(raw) > 160_000
    with pytest.raises(ParseError):
        parse_json_object(raw)


def test_eb9_comma_inside_string_kept_trailing_stripped() -> None:
    assert parse_json_object('{"a": "x,}", "b": 1,}') == {"a": "x,}", "b": 1}


def test_eb9_escaped_quote_string_intact() -> None:
    raw = '{"a": "say \\"hi\\",}", }'
    assert raw == r'{"a": "say \"hi\",}", }'
    assert parse_json_object(raw) == {"a": 'say "hi",}'}


def test_eb10_unterminated_string_then_comma_raises() -> None:
    with pytest.raises(ParseError):
        parse_json_object('{"a": "abc, }')


def test_eb10_one_item_array_inner_trailing_comma() -> None:
    assert parse_json_object('[{"a": 1,}]') == {"a": 1}
