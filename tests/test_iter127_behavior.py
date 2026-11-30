"""Black-box behavioral tests for iter-127: ``reflect-mcp --mcp-config`` copies
the active provider's endpoint variables into the pasted host block
(roadmap #175).

  EB1  openai + OPENAI_BASE_URL echoed, exact env
  EB2  default anthropic + ANTHROPIC_BASE_URL echoed, exact env
  EB3  bedrock + AWS_REGION / AWS_PROFILE echoed (both, and region only)
  EB4  unset / empty endpoint vars are absent; with none set stdout is
       byte-identical to the pre-change block (fixed literal, per provider)
  EB5  another provider's endpoint vars never leak into env
  EB6  key order: provider, REFLECT_* echoes, endpoint vars, key placeholder
  EB7  a base URL with user info or a query string -> exit 2, empty stdout,
       one stderr line naming the var + "credentials", no secret anywhere
  EB8  refusal applies only to the echoed var; unknown provider still exits 2
  EB9  placeholder rule unchanged; a real key never surfaces
  EB10 README section 4 and .env.example document the vars
  EB11 frozen eval keeps rc 0

Offline, fake values only, no git at test time, no wall-clock bound.
Every subprocess gets a hermetic env that strips REFLECT_*, *_API_KEY, AWS_*
and *_BASE_URL from the inherited environment.

Isolation contract: written from the spec, README, existing tests and the
product's own runtime behaviour only. No implementation source was read.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

from tests._golden import frozen_eval

REPO_ROOT = Path(__file__).resolve().parent.parent
PLACEHOLDER = "<your-api-key>"
SECRET = "s3cr3tTOKEN"
ENDPOINT_VARS = ("ANTHROPIC_BASE_URL", "OPENAI_BASE_URL", "AWS_REGION", "AWS_PROFILE")
OLLAMA = "http://localhost:11434/v1"
GATEWAY = "https://llm-gateway.example.com"
USERINFO_URL = f"https://user:{SECRET}@gw.example.com/v1"
QUERY_URL = f"https://gw.example.com/v1?api_key={SECRET}"


def _hermetic_env(*pairs: tuple[str, str]) -> dict[str, str]:
    env = {
        k: v
        for k, v in os.environ.items()
        if not (
            k.startswith("REFLECT_")
            or k.endswith("_API_KEY")
            or k.startswith("AWS_")
            or k.endswith("_BASE_URL")
        )
    }
    for k, v in pairs:
        env[k] = v
    return env


def _run(*pairs: tuple[str, str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", "reflect_mcp", "--mcp-config"],
        env=_hermetic_env(*pairs),
        capture_output=True,
        text=True,
        stdin=subprocess.DEVNULL,
        timeout=60,
        cwd=str(REPO_ROOT),
    )


def _env_block(proc: subprocess.CompletedProcess[str]) -> dict[str, str]:
    assert proc.returncode == 0, proc.stderr
    doc = json.loads(proc.stdout)
    return doc["mcpServers"]["reflect-mcp"]["env"]


# Pre-change (HEAD before iter 127) stdout, captured by running a HEAD export
# with no endpoint var set; only the interpreter path varies per install.
_HEAD_TEMPLATE = (
    '{{\n  "mcpServers": {{\n    "reflect-mcp": {{\n      "command": {cmd},\n'
    '      "args": [\n        "-m",\n        "reflect_mcp.server"\n      ],\n'
    '      "env": {{\n{env}\n      }}\n    }}\n  }}\n}}\n'
)
_HEAD_ENV = {
    "anthropic": '        "REFLECT_PROVIDER": "anthropic",\n        "ANTHROPIC_API_KEY": "<your-api-key>"',
    "openai": '        "REFLECT_PROVIDER": "openai",\n        "OPENAI_API_KEY": "<your-api-key>"',
    "bedrock": '        "REFLECT_PROVIDER": "bedrock"',
}


# ---------------------------------------------------------------- EB1-EB3


def test_eb1_openai_base_url_echoed_exactly():
    proc = _run(("REFLECT_PROVIDER", "openai"), ("OPENAI_BASE_URL", OLLAMA))
    env = _env_block(proc)
    assert env == {
        "REFLECT_PROVIDER": "openai",
        "OPENAI_BASE_URL": OLLAMA,
        "OPENAI_API_KEY": PLACEHOLDER,
    }
    assert list(env) == ["REFLECT_PROVIDER", "OPENAI_BASE_URL", "OPENAI_API_KEY"]


def test_eb2_default_anthropic_base_url_echoed_exactly():
    proc = _run(("ANTHROPIC_BASE_URL", GATEWAY))
    env = _env_block(proc)
    assert env == {
        "REFLECT_PROVIDER": "anthropic",
        "ANTHROPIC_BASE_URL": GATEWAY,
        "ANTHROPIC_API_KEY": PLACEHOLDER,
    }
    assert list(env) == ["REFLECT_PROVIDER", "ANTHROPIC_BASE_URL", "ANTHROPIC_API_KEY"]


def test_eb2_explicit_anthropic_matches_default():
    default = _run(("ANTHROPIC_BASE_URL", GATEWAY))
    explicit = _run(("REFLECT_PROVIDER", "anthropic"), ("ANTHROPIC_BASE_URL", GATEWAY))
    assert explicit.returncode == 0 == default.returncode
    assert explicit.stdout == default.stdout


def test_eb3_bedrock_region_and_profile_echoed():
    proc = _run(
        ("REFLECT_PROVIDER", "bedrock"),
        ("AWS_REGION", "eu-west-1"),
        ("AWS_PROFILE", "finance"),
    )
    env = _env_block(proc)
    assert env == {
        "REFLECT_PROVIDER": "bedrock",
        "AWS_REGION": "eu-west-1",
        "AWS_PROFILE": "finance",
    }
    assert list(env) == ["REFLECT_PROVIDER", "AWS_REGION", "AWS_PROFILE"]


def test_eb3_bedrock_region_only():
    env = _env_block(_run(("REFLECT_PROVIDER", "bedrock"), ("AWS_REGION", "eu-west-1")))
    assert env == {"REFLECT_PROVIDER": "bedrock", "AWS_REGION": "eu-west-1"}


def test_eb3_bedrock_profile_only():
    env = _env_block(_run(("REFLECT_PROVIDER", "bedrock"), ("AWS_PROFILE", "finance")))
    assert env == {"REFLECT_PROVIDER": "bedrock", "AWS_PROFILE": "finance"}


def test_eb3_region_before_profile_regardless_of_insertion_order():
    env = _env_block(
        _run(
            ("AWS_PROFILE", "finance"),
            ("AWS_REGION", "eu-west-1"),
            ("REFLECT_PROVIDER", "bedrock"),
        )
    )
    assert list(env) == ["REFLECT_PROVIDER", "AWS_REGION", "AWS_PROFILE"]


def test_eb3_bedrock_stays_keyless():
    env = _env_block(_run(("REFLECT_PROVIDER", "bedrock"), ("AWS_REGION", "eu-west-1")))
    assert not any(k.endswith("_API_KEY") for k in env)
    assert PLACEHOLDER not in env.values()


# ---------------------------------------------------------------- EB4


@pytest.mark.parametrize("provider", ["anthropic", "openai", "bedrock"])
def test_eb4_none_set_is_byte_identical_to_pre_change(provider):
    proc = _run(("REFLECT_PROVIDER", provider))
    assert proc.returncode == 0, proc.stderr
    expected = _HEAD_TEMPLATE.format(cmd=json.dumps(sys.executable), env=_HEAD_ENV[provider])
    # sanity: the literal itself is a valid block for this provider
    assert json.loads(expected)["mcpServers"]["reflect-mcp"]["env"]["REFLECT_PROVIDER"] == provider
    assert proc.stdout == expected


@pytest.mark.parametrize("provider", ["anthropic", "openai", "bedrock"])
def test_eb4_empty_endpoint_vars_are_absent_and_byte_identical(provider):
    proc = _run(("REFLECT_PROVIDER", provider), *[(v, "") for v in ENDPOINT_VARS])
    assert proc.returncode == 0, proc.stderr
    env = _env_block(proc)
    for var in ENDPOINT_VARS:
        assert var not in env
    expected = _HEAD_TEMPLATE.format(cmd=json.dumps(sys.executable), env=_HEAD_ENV[provider])
    assert proc.stdout == expected


def test_eb4_empty_base_url_absent_while_other_vars_kept():
    env = _env_block(
        _run(
            ("REFLECT_PROVIDER", "openai"),
            ("OPENAI_BASE_URL", ""),
            ("REFLECT_CRITIC_MODEL", "m-critic"),
        )
    )
    assert env == {
        "REFLECT_PROVIDER": "openai",
        "REFLECT_CRITIC_MODEL": "m-critic",
        "OPENAI_API_KEY": PLACEHOLDER,
    }


def test_eb4_bedrock_empty_region_absent_profile_kept():
    env = _env_block(
        _run(("REFLECT_PROVIDER", "bedrock"), ("AWS_REGION", ""), ("AWS_PROFILE", "finance"))
    )
    assert env == {"REFLECT_PROVIDER": "bedrock", "AWS_PROFILE": "finance"}


# ---------------------------------------------------------------- EB5

_ALL_SET = (
    ("ANTHROPIC_BASE_URL", GATEWAY),
    ("OPENAI_BASE_URL", OLLAMA),
    ("AWS_REGION", "eu-west-1"),
    ("AWS_PROFILE", "finance"),
)


@pytest.mark.parametrize(
    "provider, own, foreign",
    [
        ("anthropic", ["ANTHROPIC_BASE_URL"], ["OPENAI_BASE_URL", "AWS_REGION", "AWS_PROFILE"]),
        ("openai", ["OPENAI_BASE_URL"], ["ANTHROPIC_BASE_URL", "AWS_REGION", "AWS_PROFILE"]),
        ("bedrock", ["AWS_REGION", "AWS_PROFILE"], ["ANTHROPIC_BASE_URL", "OPENAI_BASE_URL"]),
    ],
)
def test_eb5_foreign_endpoint_vars_never_leak(provider, own, foreign):
    proc = _run(("REFLECT_PROVIDER", provider), *_ALL_SET)
    env = _env_block(proc)
    values = dict(_ALL_SET)
    for var in own:
        assert env.get(var) == values[var]
    for var in foreign:
        assert var not in env
        assert var not in proc.stdout


def test_eb5_anthropic_foreign_only_is_byte_identical_to_pre_change():
    proc = _run(
        ("REFLECT_PROVIDER", "anthropic"),
        ("OPENAI_BASE_URL", OLLAMA),
        ("AWS_REGION", "eu-west-1"),
        ("AWS_PROFILE", "finance"),
    )
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout == _HEAD_TEMPLATE.format(
        cmd=json.dumps(sys.executable), env=_HEAD_ENV["anthropic"]
    )


# ---------------------------------------------------------------- EB6


def test_eb6_spec_example_key_order():
    env = _env_block(
        _run(
            ("REFLECT_PROVIDER", "openai"),
            ("REFLECT_GENERATOR_MODEL", "llama3.1"),
            ("OPENAI_BASE_URL", OLLAMA),
        )
    )
    assert list(env) == [
        "REFLECT_PROVIDER",
        "REFLECT_GENERATOR_MODEL",
        "OPENAI_BASE_URL",
        "OPENAI_API_KEY",
    ]
    assert env["REFLECT_GENERATOR_MODEL"] == "llama3.1"


def test_eb6_full_order_with_every_echo_var_inserted_reversed():
    pairs = [
        ("OPENAI_BASE_URL", OLLAMA),
        ("REFLECT_LOG_LEVEL", "DEBUG"),
        ("REFLECT_OVERALL_THRESHOLD", "0.8"),
        ("REFLECT_FIELD_THRESHOLD", "0.7"),
        ("REFLECT_CRITIC_MODEL", "m-critic"),
        ("REFLECT_GENERATOR_MODEL", "m-gen"),
        ("REFLECT_PROVIDER", "openai"),
    ]
    env = _env_block(_run(*pairs))
    assert list(env) == [
        "REFLECT_PROVIDER",
        "REFLECT_GENERATOR_MODEL",
        "REFLECT_CRITIC_MODEL",
        "REFLECT_FIELD_THRESHOLD",
        "REFLECT_OVERALL_THRESHOLD",
        "REFLECT_LOG_LEVEL",
        "OPENAI_BASE_URL",
        "OPENAI_API_KEY",
    ]


def test_eb6_bedrock_endpoint_after_reflect_echo():
    env = _env_block(
        _run(
            ("AWS_PROFILE", "finance"),
            ("AWS_REGION", "eu-west-1"),
            ("REFLECT_CRITIC_MODEL", "m-critic"),
            ("REFLECT_PROVIDER", "bedrock"),
        )
    )
    assert list(env) == ["REFLECT_PROVIDER", "REFLECT_CRITIC_MODEL", "AWS_REGION", "AWS_PROFILE"]


# ---------------------------------------------------------------- EB7


@pytest.mark.parametrize(
    "provider, var",
    [("openai", "OPENAI_BASE_URL"), ("anthropic", "ANTHROPIC_BASE_URL")],
)
@pytest.mark.parametrize("url", [USERINFO_URL, QUERY_URL], ids=["userinfo", "query"])
def test_eb7_credentialed_base_url_refused(provider, var, url):
    proc = _run(("REFLECT_PROVIDER", provider), (var, url))
    assert proc.returncode == 2
    assert proc.stdout == ""
    lines = proc.stderr.splitlines()
    assert len(lines) == 1, proc.stderr
    line = lines[0]
    assert line.startswith("reflect-mcp: error:")
    assert var in line
    assert "credentials" in line
    assert SECRET not in proc.stdout
    assert SECRET not in proc.stderr


def test_eb7_default_provider_refuses_credentialed_anthropic_url():
    proc = _run(("ANTHROPIC_BASE_URL", USERINFO_URL))
    assert proc.returncode == 2
    assert proc.stdout == ""
    assert "ANTHROPIC_BASE_URL" in proc.stderr
    assert SECRET not in proc.stderr


def test_eb7_user_only_userinfo_also_refused():
    proc = _run(("REFLECT_PROVIDER", "openai"), ("OPENAI_BASE_URL", f"https://{SECRET}@gw.example.com/v1"))
    assert proc.returncode == 2
    assert proc.stdout == ""
    assert SECRET not in proc.stderr


def test_eb7_plain_url_with_port_and_path_is_not_refused():
    url = "https://gw.example.com:8443/openai/v1"
    env = _env_block(_run(("REFLECT_PROVIDER", "openai"), ("OPENAI_BASE_URL", url)))
    assert env["OPENAI_BASE_URL"] == url


# ---------------------------------------------------------------- EB8


def test_eb8_foreign_credentialed_url_is_ignored_not_refused():
    proc = _run(("REFLECT_PROVIDER", "anthropic"), ("OPENAI_BASE_URL", USERINFO_URL))
    env = _env_block(proc)
    assert "OPENAI_BASE_URL" not in env
    assert SECRET not in proc.stdout
    assert SECRET not in proc.stderr


def test_eb8_bedrock_ignores_credentialed_base_urls():
    proc = _run(
        ("REFLECT_PROVIDER", "bedrock"),
        ("ANTHROPIC_BASE_URL", QUERY_URL),
        ("OPENAI_BASE_URL", USERINFO_URL),
        ("AWS_REGION", "eu-west-1"),
    )
    env = _env_block(proc)
    assert env == {"REFLECT_PROVIDER": "bedrock", "AWS_REGION": "eu-west-1"}
    assert SECRET not in proc.stdout + proc.stderr


def test_eb8_unknown_provider_still_exits_2_with_existing_message():
    proc = _run(
        ("REFLECT_PROVIDER", "nope"),
        ("ANTHROPIC_BASE_URL", USERINFO_URL),
        ("OPENAI_BASE_URL", QUERY_URL),
    )
    assert proc.returncode == 2
    assert proc.stdout == ""
    assert proc.stderr.strip() == (
        "reflect-mcp: error: unknown REFLECT_PROVIDER='nope'; "
        "choose one of: anthropic, openai, bedrock."
    )
    assert SECRET not in proc.stderr


# ---------------------------------------------------------------- EB9


def test_eb9_real_key_never_printed_placeholder_kept():
    proc = _run(
        ("REFLECT_PROVIDER", "openai"),
        ("OPENAI_API_KEY", "sk-realKEY123"),
        ("OPENAI_BASE_URL", OLLAMA),
    )
    env = _env_block(proc)
    assert env["OPENAI_API_KEY"] == PLACEHOLDER
    assert env["OPENAI_BASE_URL"] == OLLAMA
    assert "sk-realKEY123" not in proc.stdout
    assert "sk-realKEY123" not in proc.stderr


def test_eb9_anthropic_real_key_never_printed():
    proc = _run(("ANTHROPIC_API_KEY", ("sk-" + "ant-realKEY456")), ("ANTHROPIC_BASE_URL", GATEWAY))
    env = _env_block(proc)
    assert env["ANTHROPIC_API_KEY"] == PLACEHOLDER
    assert ("sk-" + "ant-realKEY456") not in proc.stdout + proc.stderr


# ---------------------------------------------------------------- EB10


def _readme_section4() -> str:
    text = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    m = re.search(r"^## 4\..*?(?=^## 5\.)", text, re.S | re.M)
    assert m, "README section 4 not found"
    return m.group(0)


def test_eb10_readme_section4_names_endpoint_vars_and_refusal():
    sec = _readme_section4()
    for var in ENDPOINT_VARS:
        assert var in sec, var
    flat = " ".join(sec.split())
    assert "credentials" in flat
    assert "exits 2" in flat or "exit 2" in flat
    assert re.search(r"base URL[^.]*credentials[^.]*exits? 2", flat, re.I)


def test_eb10_env_example_has_commented_generic_base_url_lines():
    text = (REPO_ROOT / ".env.example").read_text(encoding="utf-8")
    for var in ("ANTHROPIC_BASE_URL", "OPENAI_BASE_URL"):
        lines = [ln for ln in text.splitlines() if var in ln]
        assert lines, var
        for ln in lines:
            assert ln.lstrip().startswith("#"), ln
            m = re.search(var + r"=(\S+)", ln)
            assert m, ln
            host = re.sub(r"^https?://", "", m.group(1)).split("/")[0].split(":")[0]
            assert host == "localhost" or host == "example.com" or host.endswith(".example.com"), host
    for frag in ("/" + "Users" + "/", "/" + "home" + "/"):  # assembled: repo path guard
        assert frag not in text


# ---------------------------------------------------------------- EB11


def test_eb11_frozen_eval_still_green():
    proc = frozen_eval()
    assert proc.returncode == 0, proc.stderr[-2000:]
    assert proc.stdout.strip()
