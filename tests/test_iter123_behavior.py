"""Black-box behavioral tests for iter-123: explicit 120 s provider request timeout.

Covers the Expected Behaviors from the iter-123 spec:
  1   `providers._REQUEST_TIMEOUT_SECONDS` is a float equal to 120.0
  2   AnthropicClient builds `anthropic.Anthropic(timeout=120.0)` once, no args
  3   OpenAIClient builds `openai.OpenAI(timeout=120.0)` once, no args
  4   the value is read from the module constant at construction time
  5   two-sided: EB2/EB3 fail on the pre-change tree (kwargs == {}); proven by the
      tester's HEAD-export run, recorded in the stage report (no sha pinned here)
  6   build_client(role) per provider passes timeout=120.0, models resolve as before
  7   Bedrock unchanged: boto3.client("bedrock-runtime", region_name=...) only
  8   complete() kwargs unchanged, no per-request timeout
  9   MCP client memo still builds one client per role, each with timeout=120.0
  10  make eval figures unchanged, exit 0
  11  README "Provider switching" bullet documents the timeout

Offline: every SDK is a fake module injected through `sys.modules`; no network,
no secrets, no wall-clock assertions.

Isolation contract: written from the spec, README, existing tests and the
product's own runtime behaviour only. No implementation source was read.
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
import types
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from reflect_mcp import providers as P
from reflect_mcp import tools

REPO = Path(__file__).resolve().parent.parent

SDKS = ("anthropic", "openai", "boto3")
ENV_VARS = (
    "REFLECT_PROVIDER",
    "REFLECT_GENERATOR_MODEL",
    "REFLECT_CRITIC_MODEL",
    "AWS_REGION",
    "AWS_DEFAULT_REGION",
    "ANTHROPIC_API_KEY",
    "OPENAI_API_KEY",
    "REFLECT_FIELD_THRESHOLD",
    "REFLECT_OVERALL_THRESHOLD",
)

# Model ids the product resolved before this change (observed at runtime on the
# pre-change tree; fixed literals so the check survives the ship commit).
HEAD_DEFAULTS = {
    "anthropic": {"generator": "claude-3-5-sonnet-latest", "critic": "claude-3-5-haiku-latest"},
    "openai": {"generator": "gpt-4o", "critic": "gpt-4o-mini"},
}


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    for name in ENV_VARS:
        monkeypatch.delenv(name, raising=False)
    memo = getattr(tools, "_CLIENT_MEMO", None)
    if memo is not None:
        memo.clear()
    return monkeypatch


def _fake_sdks():
    return {name: MagicMock(name=f"fake_{name}") for name in SDKS}


def _ctor(fakes, provider):
    return fakes["anthropic"].Anthropic if provider == "anthropic" else fakes["openai"].OpenAI


CLS = {"anthropic": "AnthropicClient", "openai": "OpenAIClient"}


# ---------------------------------------------------------------------------
# EB1: the constant
# ---------------------------------------------------------------------------

def test_eb1_constant_exists_is_float_120():
    assert hasattr(P, "_REQUEST_TIMEOUT_SECONDS"), "providers._REQUEST_TIMEOUT_SECONDS missing"
    value = P._REQUEST_TIMEOUT_SECONDS
    assert type(value) is float, type(value)
    assert value == 120.0


def test_eb1_constant_below_sdk_default():
    """Sanity: the bound is strictly tighter than the SDKs' 600 s default."""
    assert 0 < P._REQUEST_TIMEOUT_SECONDS < 600.0


# ---------------------------------------------------------------------------
# EB2 / EB3: constructor kwargs
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("provider", ["anthropic", "openai"])
def test_eb2_eb3_constructed_once_with_timeout(provider):
    fakes = _fake_sdks()
    with patch.dict("sys.modules", fakes):
        client = getattr(P, CLS[provider])(model="m")
    ctor = _ctor(fakes, provider)
    assert ctor.call_count == 1
    assert ctor.call_args.args == ()
    assert ctor.call_args.kwargs == {"timeout": 120.0}
    assert client._client is ctor.return_value
    assert client.model == "m"


@pytest.mark.parametrize("provider", ["anthropic", "openai"])
def test_eb2_eb3_timeout_value_is_float(provider):
    fakes = _fake_sdks()
    with patch.dict("sys.modules", fakes):
        getattr(P, CLS[provider])(model="m")
    t = _ctor(fakes, provider).call_args.kwargs.get("timeout")
    assert type(t) is float and t == 120.0, t


@pytest.mark.parametrize("provider", ["anthropic", "openai"])
def test_eb2_eb3_other_sdks_untouched(provider):
    fakes = _fake_sdks()
    with patch.dict("sys.modules", fakes):
        getattr(P, CLS[provider])(model="m")
    other = "openai" if provider == "anthropic" else "anthropic"
    assert _ctor(fakes, other).call_count == 0
    assert fakes["boto3"].client.call_count == 0


# ---------------------------------------------------------------------------
# EB4: read from the module constant at construction time
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("provider", ["anthropic", "openai"])
def test_eb4_monkeypatched_constant_reaches_constructor(monkeypatch, provider):
    monkeypatch.setattr(P, "_REQUEST_TIMEOUT_SECONDS", 7.5)
    fakes = _fake_sdks()
    with patch.dict("sys.modules", fakes):
        getattr(P, CLS[provider])(model="m")
    ctor = _ctor(fakes, provider)
    assert ctor.call_count == 1
    assert ctor.call_args.kwargs == {"timeout": 7.5}


def test_eb4_constant_change_between_builds_is_picked_up(monkeypatch):
    fakes = _fake_sdks()
    with patch.dict("sys.modules", fakes):
        P.AnthropicClient(model="m")
        monkeypatch.setattr(P, "_REQUEST_TIMEOUT_SECONDS", 33.0)
        P.AnthropicClient(model="m")
    seen = [c.kwargs.get("timeout") for c in fakes["anthropic"].Anthropic.call_args_list]
    assert seen == [120.0, 33.0]


# ---------------------------------------------------------------------------
# EB6: build_client per provider and role
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("provider", ["anthropic", "openai"])
@pytest.mark.parametrize("role", ["generator", "critic"])
def test_eb6_build_client_defaults_pass_timeout(monkeypatch, provider, role):
    monkeypatch.setenv("REFLECT_PROVIDER", provider)
    fakes = _fake_sdks()
    with patch.dict("sys.modules", fakes):
        client = P.build_client(role)
    ctor = _ctor(fakes, provider)
    assert type(client) is getattr(P, CLS[provider])
    assert ctor.call_count == 1
    assert ctor.call_args.kwargs == {"timeout": 120.0}
    assert client.model == HEAD_DEFAULTS[provider][role]


@pytest.mark.parametrize("provider", ["anthropic", "openai"])
@pytest.mark.parametrize("role, env_name", [("generator", "REFLECT_GENERATOR_MODEL"), ("critic", "REFLECT_CRITIC_MODEL")])
def test_eb6_build_client_env_model_pass_timeout(monkeypatch, provider, role, env_name):
    monkeypatch.setenv("REFLECT_PROVIDER", provider)
    monkeypatch.setenv(env_name, f"custom-{role}-model")
    fakes = _fake_sdks()
    with patch.dict("sys.modules", fakes):
        client = P.build_client(role)
    assert client.model == f"custom-{role}-model"
    assert _ctor(fakes, provider).call_args.kwargs == {"timeout": 120.0}


def test_eb6_default_provider_is_anthropic_with_timeout():
    fakes = _fake_sdks()
    with patch.dict("sys.modules", fakes):
        client = P.build_client("generator")
    assert type(client) is P.AnthropicClient
    assert fakes["anthropic"].Anthropic.call_args.kwargs == {"timeout": 120.0}


# ---------------------------------------------------------------------------
# EB7: Bedrock unchanged
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("region, expected", [(None, "us-east-1"), ("eu-west-3", "eu-west-3")])
def test_eb7_bedrock_client_args_unchanged(monkeypatch, region, expected):
    if region:
        monkeypatch.setenv("AWS_REGION", region)
    fakes = _fake_sdks()
    with patch.dict("sys.modules", fakes):
        P.BedrockClient(model="m")
    ctor = fakes["boto3"].client
    assert ctor.call_count == 1
    assert ctor.call_args.args == ("bedrock-runtime",)
    assert ctor.call_args.kwargs == {"region_name": expected}
    assert "config" not in ctor.call_args.kwargs
    assert "timeout" not in ctor.call_args.kwargs
    assert fakes["anthropic"].Anthropic.call_count == 0
    assert fakes["openai"].OpenAI.call_count == 0


def test_eb7_bedrock_via_build_client_no_timeout(monkeypatch):
    monkeypatch.setenv("REFLECT_PROVIDER", "bedrock")
    fakes = _fake_sdks()
    with patch.dict("sys.modules", fakes):
        P.build_client("critic")
    ctor = fakes["boto3"].client
    assert ctor.call_args.args == ("bedrock-runtime",)
    assert ctor.call_args.kwargs == {"region_name": "us-east-1"}


def test_eb7_iter92_bedrock_tests_unmodified():
    """The iter-92 EB4 Bedrock tests keep their pre-change exact-kwargs assertions."""
    text = (REPO / "tests" / "test_iter92_behavior.py").read_text(encoding="utf-8")
    assert 'assert ctor.call_args.kwargs == {"region_name": "eu-west-3"}' in text
    assert 'assert ctor.call_args.kwargs == {"region_name": "us-east-1"}' in text


# ---------------------------------------------------------------------------
# EB8: complete() kwargs unchanged
# ---------------------------------------------------------------------------

def test_eb8_anthropic_complete_kwargs_unchanged():
    fakes = _fake_sdks()
    with patch.dict("sys.modules", fakes):
        client = P.AnthropicClient(model="m")
        client._client.messages.create.return_value.content = [MagicMock(text="x", type="text")]
        out = client.complete(system="S", user="U")
    create = client._client.messages.create
    assert out == "x"
    assert create.call_count == 1
    assert create.call_args.args == ()
    assert create.call_args.kwargs == {
        "model": "m",
        "max_tokens": 1024,
        "system": "S",
        "messages": [{"role": "user", "content": "U"}],
    }
    assert "timeout" not in create.call_args.kwargs


def test_eb8_openai_complete_kwargs_unchanged():
    fakes = _fake_sdks()
    with patch.dict("sys.modules", fakes):
        client = P.OpenAIClient(model="m")
        resp = client._client.chat.completions.create.return_value
        choice = MagicMock()
        choice.message.content = "y"
        resp.choices = [choice]
        out = client.complete(system="S", user="U")
    create = client._client.chat.completions.create
    assert out == "y"
    assert create.call_count == 1
    assert create.call_args.args == ()
    assert create.call_args.kwargs == {
        "model": "m",
        "max_tokens": 1024,
        "response_format": {"type": "json_object"},
        "messages": [{"role": "system", "content": "S"}, {"role": "user", "content": "U"}],
    }
    assert "timeout" not in create.call_args.kwargs


def test_eb8_complete_does_not_rebuild_sdk_client():
    fakes = _fake_sdks()
    with patch.dict("sys.modules", fakes):
        client = P.AnthropicClient(model="m")
        client._client.messages.create.return_value.content = [MagicMock(text="x", type="text")]
        client.complete(system="S", user="U")
        client.complete(system="S", user="U")
    assert fakes["anthropic"].Anthropic.call_count == 1


# ---------------------------------------------------------------------------
# EB9: MCP client memo unchanged, each build passes the timeout
# ---------------------------------------------------------------------------

TEXT = "Invoice INV-1\nVendor: Acme\nDate: 2024-01-05\nTotal: 10.00 USD\n"
DATA = {
    "invoice_number": "INV-1",
    "vendor_name": "Acme",
    "invoice_date": "2024-01-05",
    "total": 10.0,
    "currency": "USD",
}
GEN_MODEL = "gen-model-123"
CRIT_MODEL = "crit-model-123"


def _critique() -> str:
    verdicts = [
        {"field": f, "confidence": 0.99, "grounded": True, "rationale": "matches source"}
        for f in DATA
    ]
    return json.dumps({"field_verdicts": verdicts, "overall_confidence": 0.99, "summary": "ok"})


class _Recorder:
    def __init__(self) -> None:
        self.ctor_kwargs: list[dict] = []
        self.ctor_args: list[tuple] = []
        self.models: list[str | None] = []


def _fake_anthropic(rec: _Recorder) -> types.ModuleType:
    mod = types.ModuleType("anthropic")

    class _Messages:
        def create(self, **kwargs):
            model = kwargs.get("model")
            rec.models.append(model)
            text = json.dumps(DATA) if model == GEN_MODEL else _critique()
            block = types.SimpleNamespace(text=text, type="text")
            return types.SimpleNamespace(content=[block], stop_reason="end_turn")

    class Anthropic:
        def __init__(self, *args, **kwargs) -> None:
            rec.ctor_args.append(args)
            rec.ctor_kwargs.append(dict(kwargs))
            self.messages = _Messages()

    mod.Anthropic = Anthropic
    return mod


@pytest.fixture
def fake_sdk(monkeypatch):
    monkeypatch.setenv("REFLECT_GENERATOR_MODEL", GEN_MODEL)
    monkeypatch.setenv("REFLECT_CRITIC_MODEL", CRIT_MODEL)
    rec = _Recorder()
    monkeypatch.setitem(sys.modules, "anthropic", _fake_anthropic(rec))
    return rec


def test_eb9_repeated_extracts_build_one_client_per_role_with_timeout(fake_sdk):
    outs = [tools.extract_tool(TEXT) for _ in range(5)]
    assert all(o["status"] != "error" for o in outs), outs[0]
    assert len(fake_sdk.ctor_kwargs) == 2
    assert fake_sdk.ctor_kwargs == [{"timeout": 120.0}, {"timeout": 120.0}]
    assert fake_sdk.ctor_args == [(), ()]
    assert fake_sdk.models.count(GEN_MODEL) == 5
    assert fake_sdk.models.count(CRIT_MODEL) == 5


def test_eb9_validate_builds_one_critic_with_timeout(fake_sdk):
    for _ in range(3):
        tools.validate_tool(TEXT, DATA)
    assert fake_sdk.ctor_kwargs == [{"timeout": 120.0}]
    assert fake_sdk.models == [CRIT_MODEL] * 3


def test_eb9_iter118_module_still_present():
    assert (REPO / "tests" / "test_iter118_behavior.py").is_file()


# ---------------------------------------------------------------------------
# EB10: make eval unchanged
# ---------------------------------------------------------------------------

def test_eb10_make_eval_unchanged():
    r = subprocess.run(["make", "-s", "eval"], cwd=REPO, capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, r.stdout[-2000:]
    lines = r.stdout.splitlines()
    for line in (
        "field accuracy    : 91.4%  (96/105)",
        "silent-wrong      : 0",
        "false alarms      : 0",
        "catch rate        : 100.0%  (9/9)",
        "PASS: field accuracy 91.4% >= required 90.0%",
        "PASS: silent-wrong fields 0 <= allowed 0",
    ):
        assert line in lines, line


# ---------------------------------------------------------------------------
# EB11: README "Provider switching" bullet
# ---------------------------------------------------------------------------

def _provider_bullet() -> str:
    text = (REPO / "README.md").read_text(encoding="utf-8")
    bullets = [ln for ln in text.splitlines() if ln.startswith("- **Provider switching")]
    assert len(bullets) == 1, f"expected one Provider switching bullet, found {len(bullets)}"
    return bullets[0]


def test_eb11_bullet_states_120s_per_attempt_for_anthropic_openai():
    b = _provider_bullet()
    assert re.search(r"Anthropic/OpenAI[^;]{0,80}?120\s?s per-attempt request timeout", b), b
    assert "600 s" in b


def test_eb11_bullet_notes_retries_and_six_minute_bound():
    b = _provider_bullet()
    assert re.search(r"retries still apply", b), b
    assert re.search(r"(about|~)\s?6 min", b), b


def test_eb11_bullet_notes_bedrock_keeps_botocore_60s():
    b = _provider_bullet()
    assert re.search(r"Bedrock[^;]{0,40}?botocore[^;]{0,20}?60\s?s read timeout", b), b


def test_eb11_bullet_keeps_existing_content():
    b = _provider_bullet()
    assert "`REFLECT_PROVIDER`" in b
    assert "pip install 'reflect-mcp[anthropic]'" in b
    assert "imported lazily" in b
