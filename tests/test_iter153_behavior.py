"""Black-box behavioral tests for iter-153 (roadmap #239): a one-item JSON array
reply (``[{...}]``, bare or fenced) and an object with trailing commas
(``{...,}``) parse on call 1, so neither the Generator nor the Critic buys a
second paid call for them.

  EB1  one-item array -> its object
  EB2  trailing commas (object, nested, inside a one-item array) are dropped
  EB3  commas / brackets inside string values are never rewritten
  EB4  still-refused shapes keep their exact HEAD ParseError message
  EB5  seeded structured differential (>= 5,000 inputs) against a spec oracle
  EB6  extract: Generator called once on the two shapes, data == clean run
  EB7  extract: Critic called once, status / overall / flagged == clean run
  EB8  no retry log record and no time.sleep call on those shapes
  EB9  a two-item array still retries and the retry prompt names the reason
  EB10 eval exits 0 and the frozen-subset stdout sha is unchanged

Isolation contract: written from the spec (pm.md), README, existing tests and
the product's own runtime behaviour only. No implementation source, engineer
or reviewer notes, or diff was read.

Ship hazards: no commit sha, no line-number pin, no ``git show HEAD`` baseline
(EB4 messages are fixed literals captured from a HEAD export at test-writing
time; EB5 compares to a stdlib-``json`` oracle, not to a HEAD copy), no
wall-clock bound, no optional extra imported.
"""

from __future__ import annotations

import json
import logging
import random
import subprocess
import sys
import time

import pytest

from reflect_mcp import ReflectivePipeline
from reflect_mcp.critic import Critic
from reflect_mcp.generator import Generator
from reflect_mcp.parsing import ParseError, parse_json_object
from reflect_mcp.scripted import ScriptedLLMClient
from tests._golden import EVAL_DIR, FROZEN_EVAL_SHA256, frozen_eval_sha256
from tests.conftest import CORRECT_EXTRACTION, SOURCE

VALID_INV = json.dumps(CORRECT_EXTRACTION)
INV_TRAILING = VALID_INV[:-1] + ",}"

_VERDICTS = [
    {
        "field": f,
        "confidence": 0.3 if f == "total" else 0.95,
        "grounded": f != "total",
        "rationale": "checked against source",
    }
    for f in CORRECT_EXTRACTION
]
VALID_CRIT = json.dumps(
    {"field_verdicts": _VERDICTS, "overall_confidence": 0.8, "summary": "total looks off"}
)
CRIT_TRAILING = VALID_CRIT[:-1] + ",}"


def _json_err(text: str) -> str:
    with pytest.raises(json.JSONDecodeError) as ei:
        json.loads(text)
    return str(ei.value)


def _parse_err(raw: str) -> str:
    with pytest.raises(ParseError) as ei:
        parse_json_object(raw)
    return str(ei.value)


# ------------------------------------------------------------------ fixtures


class _Capture(logging.Handler):
    def __init__(self) -> None:
        super().__init__(level=logging.DEBUG)
        self.records: list[logging.LogRecord] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.records.append(record)

    def stages(self) -> list[str]:
        return [
            str((getattr(r, "fields", {}) or {}).get("stage", "")) for r in self.records
        ]


@pytest.fixture
def logcap():
    lg = logging.getLogger("reflect_mcp")
    h = _Capture()
    old = lg.level
    lg.addHandler(h)
    lg.setLevel(logging.DEBUG)
    try:
        yield h
    finally:
        lg.removeHandler(h)
        lg.setLevel(old)


@pytest.fixture
def sleep_spy(monkeypatch: pytest.MonkeyPatch) -> list:
    rec: list = []
    monkeypatch.setattr(time, "sleep", lambda *a, **_k: rec.append(a[0] if a else None))
    return rec


def _extract(gen_replies: list[str], crit_replies: list[str]):
    g = ScriptedLLMClient(list(gen_replies))
    c = ScriptedLLMClient(list(crit_replies))
    result = ReflectivePipeline(Generator(g), Critic(c)).extract(SOURCE)
    return result, g, c


def _summary(result) -> tuple:
    return (result.status, result.overall_confidence, _flagged(result))


def _flagged(result) -> list[str]:
    return sorted(f.field for f in result.flagged_fields)


# ------------------------------------------------------------------ EB1


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ('[{"total": 1.0}]', {"total": 1.0}),
        ('```json\n[{"total": 1.0}]\n```', {"total": 1.0}),
        ('[ {"a": 1} ]', {"a": 1}),
    ],
    ids=["bare", "fenced", "spaced"],
)
def test_eb1_one_item_array_returns_object(raw: str, expected: dict) -> None:
    assert parse_json_object(raw) == expected


# ------------------------------------------------------------------ EB2


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ('{"total": 120.0,}', {"total": 120.0}),
        ('{"a": [1, 2,], "b": {"c": 2,},}', {"a": [1, 2], "b": {"c": 2}}),
        ('[{"a": 1,},]', {"a": 1}),
    ],
    ids=["object", "nested", "in_array"],
)
def test_eb2_trailing_commas_dropped(raw: str, expected: dict) -> None:
    assert parse_json_object(raw) == expected


# ------------------------------------------------------------------ EB3


def test_eb3_string_contents_kept_byte_for_byte() -> None:
    out = parse_json_object('{"a": "x,}", "b": "y, ]",}')
    assert out == {"a": "x,}", "b": "y, ]"}


def test_eb3_escaped_quote_inside_string() -> None:
    raw = '{"a": "q\\",}",}'
    assert raw == r'{"a": "q\",}",}'
    assert parse_json_object(raw) == {"a": 'q",}'}


def test_eb3_string_with_comma_bracket_sequences_untouched() -> None:
    # Every ",}" / ",]" here sits inside a string; nothing outside needs repair
    # except the one real trailing comma at the end.
    value = ",} ,] , } [,] {,}"
    raw = json.dumps({"s": value, "t": [value]})[:-1] + ",}"
    assert parse_json_object(raw) == {"s": value, "t": [value]}


# ------------------------------------------------------------------ EB4

_GOT_LIST = "Expected a JSON object, got list"


@pytest.mark.parametrize(
    ("raw", "message"),
    [
        ('[{"a": 1}, {"b": 2}]', _GOT_LIST),
        ("[1, 2]", _GOT_LIST),
        ("[1]", _GOT_LIST),
        ("[]", _GOT_LIST),
        ('[[{"a": 1}]]', _GOT_LIST),
        ("null", "Expected a JSON object, got NoneType"),
        ('"str"', "Expected a JSON object, got str"),
        ("[1,2,]", "No JSON object found in model output: '[1,2,]'"),
    ],
    ids=["two_items", "ints", "one_int", "empty", "nested", "null", "str", "int_trailing"],
)
def test_eb4_refused_shapes_keep_exact_message(raw: str, message: str) -> None:
    assert _parse_err(raw) == message


@pytest.mark.parametrize(
    ("raw", "segment"),
    [("{,}", "{,}"), ('Here: {"a": 1,} ok', '{"a": 1,}')],
    ids=["empty_comma", "prose_wrapped_trailing"],
)
def test_eb4_malformed_message_unchanged(raw: str, segment: str) -> None:
    # The decoder detail is interpreter-version dependent, so it is derived from
    # stdlib json on the same segment rather than pinned as text.
    assert _parse_err(raw) == "Malformed JSON in model output: " + _json_err(segment)


# ------------------------------------------------------------------ EB5

_KEY_CHARS = "abcxyz_"
_STR_CHARS = "abc ,]}[{:\"\\\n\t\u00e9"
_PROSE_SAFE_STR = "abc ,]:-"


def _rand_str(rng: random.Random, alphabet: str) -> str:
    return "".join(rng.choice(alphabet) for _ in range(rng.randint(0, 6)))


def _rand_value(rng: random.Random, depth: int, alphabet: str):
    kinds = ["int", "float", "str", "bool", "null"]
    if depth < 3:
        kinds += ["list", "dict", "dict"]
    k = rng.choice(kinds)
    if k == "int":
        return rng.randint(-1000, 1000)
    if k == "float":
        return round(rng.uniform(-1e4, 1e4), 2)
    if k == "str":
        return _rand_str(rng, alphabet)
    if k == "bool":
        return rng.random() < 0.5
    if k == "null":
        return None
    if k == "list":
        return [_rand_value(rng, depth + 1, alphabet) for _ in range(rng.randint(0, 3))]
    return _rand_dict(rng, depth + 1, alphabet)


def _rand_dict(rng: random.Random, depth: int, alphabet: str) -> dict:
    return {
        _rand_str(rng, _KEY_CHARS) + str(i): _rand_value(rng, depth, alphabet)
        for i in range(rng.randint(1 if depth == 0 else 0, 4))
    }


def _dump(value, rng: random.Random, p_trail: float, sep: str) -> tuple[str, bool]:
    """Serialize like json.dumps, optionally adding trailing commas to non-empty
    containers. Returns (text, any_trailing_comma_added)."""
    if isinstance(value, dict):
        if not value:
            return "{}", False
        parts, any_t = [], False
        for k, v in value.items():
            t, a = _dump(v, rng, p_trail, sep)
            parts.append(json.dumps(k) + ":" + sep + t)
            any_t |= a
        trail = rng.random() < p_trail
        return "{" + ("," + sep).join(parts) + ("," if trail else "") + "}", any_t or trail
    if isinstance(value, list):
        if not value:
            return "[]", False
        parts, any_t = [], False
        for v in value:
            t, a = _dump(v, rng, p_trail, sep)
            parts.append(t)
            any_t |= a
        trail = rng.random() < p_trail
        return "[" + ("," + sep).join(parts) + ("," if trail else "") + "]", any_t or trail
    return json.dumps(value), False


def _fence(text: str) -> str:
    return "```json\n" + text + "\n```"


def _case(rng: random.Random) -> tuple[str, str, object]:
    """One generated input: (kind, raw, expected) where expected is a dict or
    ParseError. Kinds HEAD accepted must be identical; kinds HEAD refused that
    are not EB1/EB2 shapes must still be refused."""
    shape = rng.choice(
        ["clean", "clean", "fenced", "prose", "one_item", "one_item_fenced",
         "trailing", "trailing_fenced", "one_item_trailing", "multi_item",
         "prose_trailing", "prose_one_item", "scalar_array"]
    )
    sep = rng.choice(["", " ", "\n  "])
    if shape in ("prose", "prose_trailing", "prose_one_item"):
        obj = _rand_dict(rng, 0, _PROSE_SAFE_STR)
    else:
        obj = _rand_dict(rng, 0, _STR_CHARS)
    clean = json.dumps(obj, separators=("," + sep, ":" + sep))
    if shape == "clean":
        return shape, clean, obj
    if shape == "fenced":
        return shape, _fence(clean), obj
    if shape == "prose":
        return shape, "Here is the JSON: " + clean + " hope that helps", obj
    if shape == "prose_one_item":
        return shape, "Result: [" + clean + "] done", obj
    if shape == "one_item":
        return shape, "[" + sep + clean + sep + "]", obj
    if shape == "one_item_fenced":
        return shape, _fence("[" + clean + "]"), obj
    if shape == "multi_item":
        other = _rand_dict(rng, 0, _STR_CHARS)
        return shape, "[" + clean + "," + sep + json.dumps(other) + "]", ParseError
    if shape == "scalar_array":
        return shape, json.dumps([rng.randint(0, 9) for _ in range(rng.randint(0, 3))]), ParseError
    # Trailing-comma shapes: force at least one trailing comma in the object.
    for _ in range(50):
        text, added = _dump(obj, rng, 0.5, sep)
        if added:
            break
    else:  # pragma: no cover - defensive; a non-empty top dict always can trail
        text = clean[:-1] + ",}"
    if shape == "trailing":
        return shape, text, obj
    if shape == "trailing_fenced":
        return shape, _fence(text), obj
    if shape == "one_item_trailing":
        return shape, "[" + text + rng.choice(["", ","]) + "]", obj
    # prose_trailing: out of scope, never repaired.
    return shape, "Here: " + text + " ok", ParseError


N_DIFF = 6000


@pytest.fixture(scope="module")
def corpus() -> list[tuple[str, str, object]]:
    rng = random.Random(153)
    return [_case(rng) for _ in range(N_DIFF)]


def test_eb5_corpus_is_not_vacuous(corpus) -> None:
    kinds = {k for k, _, _ in corpus}
    assert len(corpus) >= 5000
    assert kinds >= {"clean", "fenced", "prose", "one_item", "trailing", "multi_item",
                     "prose_trailing", "one_item_trailing", "scalar_array"}
    # Oracle sanity: stdlib json rejects every trailing-comma input and returns
    # a list for every one-item input, so those really are HEAD-refused shapes.
    for kind, raw, _ in corpus:
        if kind == "trailing":
            with pytest.raises(json.JSONDecodeError):
                json.loads(raw)
        elif kind == "one_item":
            assert isinstance(json.loads(raw), list)


def test_eb5_seeded_differential(corpus) -> None:
    mismatches: list[tuple[str, str, object, object]] = []
    for kind, raw, expected in corpus:
        try:
            got: object = parse_json_object(raw)
        except ParseError:
            got = ParseError
        if got != expected:
            mismatches.append((kind, raw, expected, got))
    assert not mismatches, f"{len(mismatches)} mismatches, first 3: {mismatches[:3]}"


def test_eb5_head_accepted_inputs_identical(corpus) -> None:
    # Any input whose fence-stripped text json.loads to a dict returns that dict.
    seen = 0
    for _kind, raw, _ in corpus:
        body = raw
        if body.startswith("```json\n") and body.endswith("\n```"):
            body = body[len("```json\n"):-len("\n```")]
        try:
            ref = json.loads(body)
        except json.JSONDecodeError:
            continue
        if isinstance(ref, dict):
            seen += 1
            assert parse_json_object(raw) == ref, raw
    assert seen >= 500


# ------------------------------------------------------------------ EB6


def test_eb6_control_clean_generator_reply() -> None:
    result, g, c = _extract([VALID_INV], [VALID_CRIT])
    assert len(g.calls) == 1 and len(c.calls) == 1
    assert result.data is not None
    assert result.data.model_dump() == {**result.data.model_dump(), **CORRECT_EXTRACTION}


@pytest.mark.parametrize(
    "first",
    ["[" + VALID_INV + "]", _fence("[" + VALID_INV + "]"), INV_TRAILING],
    ids=["one_item", "one_item_fenced", "trailing_comma"],
)
def test_eb6_generator_called_once(first: str) -> None:
    clean, _, _ = _extract([VALID_INV], [VALID_CRIT])
    result, g, _c = _extract([first, VALID_INV], [VALID_CRIT])
    assert len(g.calls) == 1
    assert g.remaining == 1
    assert result.data.model_dump() == clean.data.model_dump()


# ------------------------------------------------------------------ EB7


def test_eb7_control_clean_critic_is_not_trivial() -> None:
    clean, _, c = _extract([VALID_INV], [VALID_CRIT])
    assert len(c.calls) == 1
    assert _flagged(clean) == ["total"]
    assert clean.status != "ok"


@pytest.mark.parametrize(
    "first", ["[" + VALID_CRIT + "]", CRIT_TRAILING], ids=["one_item", "trailing_comma"]
)
def test_eb7_critic_called_once(first: str) -> None:
    clean, _, _ = _extract([VALID_INV], [VALID_CRIT])
    result, g, c = _extract([VALID_INV], [first, VALID_CRIT])
    assert len(c.calls) == 1
    assert c.remaining == 1
    assert len(g.calls) == 1
    assert _summary(result) == _summary(clean)


# ------------------------------------------------------------------ EB8


@pytest.mark.parametrize(
    ("gen", "crit"),
    [
        (["[" + VALID_INV + "]", VALID_INV], ["[" + VALID_CRIT + "]", VALID_CRIT]),
        ([INV_TRAILING, VALID_INV], [CRIT_TRAILING, VALID_CRIT]),
    ],
    ids=["one_item", "trailing_comma"],
)
def test_eb8_no_retry_log_and_no_sleep(gen, crit, logcap, sleep_spy) -> None:
    _extract(gen, crit)
    stages = logcap.stages()
    assert "generate.done" in stages and "critique.done" in stages
    assert not [s for s in stages if s.endswith(".retry")], stages
    assert sleep_spy == []


def test_eb8_control_retry_is_observable(logcap) -> None:
    # A real refusal produces a retry record, so the EB8 log check can fail.
    _extract(["not json", VALID_INV], ["not json", VALID_CRIT])
    stages = logcap.stages()
    assert "generate.retry" in stages
    assert "critique.retry" in stages


# ------------------------------------------------------------------ EB9


def test_eb9_two_item_array_still_retries() -> None:
    first = "[" + VALID_INV + ", " + VALID_INV + "]"
    result, g, _c = _extract([first, VALID_INV], [VALID_CRIT])
    assert len(g.calls) == 2
    assert g.remaining == 0
    assert _GOT_LIST in g.calls[1]["user"]
    assert _GOT_LIST not in g.calls[0]["user"]
    assert result.data is not None


# ------------------------------------------------------------------ EB10


def test_eb10_eval_exits_zero() -> None:
    proc = subprocess.run(
        [sys.executable, str(EVAL_DIR / "run_eval.py")],
        capture_output=True,
        text=True,
        timeout=300,
        cwd=str(EVAL_DIR.parent),
    )
    assert proc.returncode == 0, proc.stdout[-2000:] + proc.stderr[-2000:]
    assert "PASS: field accuracy" in proc.stdout
    assert "PASS: silent-wrong fields 0 <= allowed 0" in proc.stdout


def test_eb10_frozen_eval_stdout_unchanged() -> None:
    assert frozen_eval_sha256() == FROZEN_EVAL_SHA256
