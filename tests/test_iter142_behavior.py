"""Black-box behavioral tests for iter-142: a Generator reply wrapped in a single
non-field key (``{"invoice": {...}}``) is read as its inner object (roadmap #213).

  EB1  Generator.generate on {W: D} == InvoiceData.model_validate(D), 1 call
  EB2  golden-derived: extract with {W: D} == extract with bare D (data, status),
       Generator calls 1 / Critic calls 1 in both runs (13 rows x 3 wrappers)
  EB3  amounts inside the wrapper are still coerced ("$1,234.50" -> 1234.5)
  EB4  a top-level schema key means no unwrap (inner object not read)
  EB5  a wrapped value with no schema keys means no unwrap (all-null)
  EB6  a two-key wrapper means no unwrap
  EB7  a non-object wrapped value (str / list) means no unwrap
  EB8  only one level is unwrapped
  EB9  caller validate path unchanged: library raises ValidationError naming
       ``invoice``; CLI ``validate --data`` exits 2
  EB10 a bad inner value still buys the normal retry; two bad -> GeneratorError

Offline: ScriptedLLMClient and ``--heuristics-only`` only; no keys, no network,
no wall-clock bound, no commit sha, no line-number pins, no optional extras.

Isolation contract: written from the spec (pm.md), README, existing tests and
the product's own runtime behaviour only. No implementation source, engineer or
reviewer notes, or diff was read.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pydantic
import pytest

from reflect_mcp import ReflectivePipeline
from reflect_mcp.critic import Critic
from reflect_mcp.generator import Generator, GeneratorError
from reflect_mcp.schema import InvoiceData
from reflect_mcp.scripted import ScriptedLLMClient
from tests.conftest import CORRECT_EXTRACTION, SOURCE, critique_all

REPO = Path(__file__).resolve().parent.parent
GOLDEN = REPO / "eval" / "golden" / "dataset.jsonl"

WRAPPERS = ("invoice", "data", "result")
FIELDS = tuple(InvoiceData.model_fields)
ALL_NULL = {f: None for f in FIELDS}
CRIT = critique_all(0.95, 0.9, summary="all good")


def _rows() -> list[dict]:
    return [
        json.loads(line)
        for line in GOLDEN.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


ROWS = _rows()


def _gen(replies: list[str]):
    client = ScriptedLLMClient(replies)
    return Generator(client), client


def _generate(reply: dict, text: str = SOURCE):
    gen, client = _gen([json.dumps(reply)])
    out = gen.generate(text)
    return out, client


def _dump(inv: InvoiceData) -> dict:
    return inv.model_dump()


def _extract(text: str, gen_reply: dict, crit_reply: str = CRIT):
    gclient = ScriptedLLMClient([json.dumps(gen_reply)])
    cclient = ScriptedLLMClient([crit_reply])
    pipe = ReflectivePipeline(Generator(gclient), Critic(cclient))
    result = pipe.extract(text)
    return result, gclient, cclient


def _as_dict(result) -> dict:
    if hasattr(result, "model_dump"):
        return result.model_dump()
    return dict(result)


def _data_of(result) -> dict | None:
    d = _as_dict(result)["data"]
    if d is None:
        return None
    return d if isinstance(d, dict) else _dump(d)


# --------------------------------------------------------------------- helpers
def test_helpers_are_not_vacuous():
    """Control: the golden set is non-empty and the bare reply is not all-null."""
    assert len(ROWS) >= 10
    out, client = _generate(CORRECT_EXTRACTION)
    assert _dump(out) == InvoiceData.model_validate(CORRECT_EXTRACTION).model_dump()
    assert _dump(out) != ALL_NULL
    assert len(client.calls) == 1


# --------------------------------------------------------------------- EB1
@pytest.mark.parametrize("wrapper", WRAPPERS)
def test_eb1_basic_unwrap(wrapper):
    out, client = _generate({wrapper: CORRECT_EXTRACTION})
    assert _dump(out) == InvoiceData.model_validate(CORRECT_EXTRACTION).model_dump()
    assert len(client.calls) == 1


@pytest.mark.parametrize("row", ROWS, ids=[r["id"] for r in ROWS])
def test_eb1_golden_unwrap_each_row(row):
    for wrapper in WRAPPERS:
        out, client = _generate({wrapper: row["expected"]}, row["text"])
        assert _dump(out) == InvoiceData.model_validate(row["expected"]).model_dump(), wrapper
        assert len(client.calls) == 1


# --------------------------------------------------------------------- EB2
@pytest.mark.parametrize("wrapper", WRAPPERS)
@pytest.mark.parametrize("row", ROWS, ids=[r["id"] for r in ROWS])
def test_eb2_golden_wrapped_extract_equals_bare(row, wrapper):
    bare, bg, bc = _extract(row["text"], row["expected"])
    wrapped, wg, wc = _extract(row["text"], {wrapper: row["expected"]})
    bd, wd = _as_dict(bare), _as_dict(wrapped)
    assert _data_of(wrapped) == _data_of(bare)
    assert wd["status"] == bd["status"]
    # everything except trace_id matches the unwrapped run
    strip = lambda d: {k: v for k, v in d.items() if k != "trace_id"}  # noqa: E731
    assert strip(wd) == strip(bd)
    assert len(bg.calls) == len(wg.calls) == 1
    assert len(bc.calls) == len(wc.calls) == 1


def test_eb2_wrapped_is_not_all_null_ok():
    """The HEAD failure shape: wrapped reply came back ``ok`` with 7 null fields."""
    nonnull = 0
    for row in ROWS:
        for wrapper in WRAPPERS:
            res, _, _ = _extract(row["text"], {wrapper: row["expected"]})
            data = _data_of(res)
            if data is not None and data != ALL_NULL:
                nonnull += 1
    assert nonnull == len(ROWS) * len(WRAPPERS)


def test_eb2_control_value_shift_still_detected():
    """Two-sided control: a wrapped reply carrying a WRONG total is still graded,
    not passed through as the bare golden result."""
    row = ROWS[0]
    bad = dict(row["expected"], total=(row["expected"]["total"] or 0) + 777.0)
    wrapped, _, _ = _extract(row["text"], {"invoice": bad})
    good, _, _ = _extract(row["text"], row["expected"])
    assert _data_of(wrapped)["total"] == bad["total"]
    assert _as_dict(wrapped) != _as_dict(good)
    assert _as_dict(wrapped)["status"] != "ok"


# --------------------------------------------------------------------- EB3
def test_eb3_amounts_inside_wrapper_coerced():
    reply = {
        "invoice": {
            "vendor_name": "ACME CORP",
            "subtotal": "$1,200.00",
            "tax": "$34.50",
            "total": "$1,234.50",
        }
    }
    out, client = _generate(reply)
    assert out.total == 1234.5
    assert out.subtotal == 1200.0
    assert out.tax == 34.5
    assert out.vendor_name == "ACME CORP"
    assert len(client.calls) == 1


def test_eb3_control_bare_string_amount_coerced_same():
    out, _ = _generate({"total": "$1,234.50"})
    wrapped, _ = _generate({"data": {"total": "$1,234.50"}})
    assert out.total == wrapped.total == 1234.5


# --------------------------------------------------------------------- EB4
def test_eb4_top_level_schema_key_means_no_unwrap():
    reply = {"vendor_name": "ACME", "invoice": dict(CORRECT_EXTRACTION, vendor_name="OTHER")}
    out, client = _generate(reply)
    assert _dump(out) == dict(ALL_NULL, vendor_name="ACME")
    assert len(client.calls) == 1


def test_eb4_single_schema_key_with_object_value_is_not_unwrapped():
    """A single key that IS a field name is never a wrapper (value fails or is
    validated as that field; the inner object is never read as the extraction)."""
    gen, client = _gen([json.dumps({"vendor_name": {"total": 5.0}}), json.dumps(CORRECT_EXTRACTION)])
    try:
        out = gen.generate(SOURCE)
    except GeneratorError:
        return
    assert out.total != 5.0


# --------------------------------------------------------------------- EB5
def test_eb5_wrapped_value_without_schema_keys_not_unwrapped():
    out, client = _generate({"vendor": {"name": "ACME"}})
    assert _dump(out) == ALL_NULL
    assert len(client.calls) == 1


# --------------------------------------------------------------------- EB6
def test_eb6_two_key_wrapper_not_unwrapped():
    out, client = _generate({"invoice": CORRECT_EXTRACTION, "meta": {}})
    assert _dump(out) == ALL_NULL
    assert len(client.calls) == 1


# --------------------------------------------------------------------- EB7
@pytest.mark.parametrize(
    "reply",
    [{"invoice": "INV-1"}, {"invoice": [CORRECT_EXTRACTION]}],
    ids=["str", "list"],
)
def test_eb7_non_object_wrapped_value_not_unwrapped(reply):
    out, client = _generate(reply)
    assert _dump(out) == ALL_NULL
    assert len(client.calls) == 1


# --------------------------------------------------------------------- EB8
def test_eb8_only_one_level_unwrapped():
    out, client = _generate({"result": {"invoice": CORRECT_EXTRACTION}})
    assert _dump(out) == ALL_NULL
    assert len(client.calls) == 1


# --------------------------------------------------------------------- EB9
def test_eb9_library_validate_still_rejects_wrapper_key():
    gclient = ScriptedLLMClient([])
    cclient = ScriptedLLMClient([])
    pipe = ReflectivePipeline(Generator(gclient), Critic(cclient))
    with pytest.raises(pydantic.ValidationError) as ei:
        pipe.validate(SOURCE, {"invoice": CORRECT_EXTRACTION})
    assert "invoice" in str(ei.value)
    assert len(gclient.calls) == 0
    assert len(cclient.calls) == 0


def _env() -> dict[str, str]:
    env = {
        k: v
        for k, v in os.environ.items()
        if not (
            k.startswith("REFLECT_")
            or k.endswith("_API_KEY")
            or k.startswith("AWS_")
            or k.endswith("_BASE_URL")
            or k in ("LC_ALL", "LC_CTYPE", "PYTHONIOENCODING", "PYTHONUTF8")
        )
    }
    env["PYTHONIOENCODING"] = "utf-8"
    return env


def _cli(args: list[str], tmp_path: Path):
    doc = tmp_path / "doc.txt"
    doc.write_text(SOURCE, encoding="utf-8")
    proc = subprocess.run(
        [sys.executable, "-m", "reflect_mcp", *args[:1], "--file", str(doc), *args[1:]],
        capture_output=True,
        env=_env(),
        timeout=180,
        cwd=str(REPO),
    )
    return proc.returncode, proc.stdout.decode("utf-8", "replace"), proc.stderr.decode(
        "utf-8", "replace"
    )


def test_eb9_cli_validate_wrapper_data_exits_2(tmp_path):
    rc, out, err = _cli(
        ["validate", "--heuristics-only", "--data", json.dumps({"invoice": CORRECT_EXTRACTION})],
        tmp_path,
    )
    assert rc == 2, (rc, out, err[-500:])
    assert "invoice" in err
    assert "Traceback" not in err


def test_eb9_control_cli_validate_bare_data_exits_0(tmp_path):
    rc, out, err = _cli(
        ["validate", "--heuristics-only", "--data", json.dumps(CORRECT_EXTRACTION)],
        tmp_path,
    )
    assert rc == 0, (rc, out[-500:], err[-500:])


# --------------------------------------------------------------------- EB10
def test_eb10_bad_inner_value_retries_then_succeeds():
    gen, client = _gen([json.dumps({"invoice": {"total": "abc"}}), json.dumps(CORRECT_EXTRACTION)])
    out = gen.generate(SOURCE)
    assert len(client.calls) == 2
    assert _dump(out) == InvoiceData.model_validate(CORRECT_EXTRACTION).model_dump()


def test_eb10_two_bad_inner_values_raise():
    bad = json.dumps({"invoice": {"total": "abc"}})
    gen, client = _gen([bad, bad])
    with pytest.raises(GeneratorError):
        gen.generate(SOURCE)
    assert len(client.calls) == 2
