"""Black-box behavioral tests for iter-128: ``reflect-mcp --mcp-config`` also
refuses an active-provider base URL carrying a ``#fragment`` or ``;params``
(roadmap #180, OPERATOR pin).

  EB1  fragment -> exit 2, empty stdout, one stderr line naming the var +
       "credentials", the token in neither stream (openai and anthropic)
  EB2  ``;params`` (``;key=...`` and ``;token/chat``) -> the EB1 outcome
  EB3  empty delimiters (``...v1#`` / ``...v1;``) are refused too
  EB4  every refusal message names user info, query, fragment and ``;``,
       is one line and never contains the URL
  EB5  iter-127 user-info / query refusals unchanged
  EB6  clean URLs still echoed exactly (incl. ``@`` in the path)
  EB7  no path heuristics: a token-like path segment is echoed verbatim
  EB8  only the echoed var is checked (foreign var, bedrock)
  EB9  no base URL set -> stdout byte-identical to the pre-change block
  EB10 README section 4 documents the four slots and the as-is rule
  EB11 make eval stdout byte-identical (fixed sha) with its threshold exit 0

Offline, fake values only (tokens assembled by concatenation), no git at
test time, no wall-clock bound. Every subprocess gets a hermetic env that
strips REFLECT_*, *_API_KEY, AWS_* and *_BASE_URL from the inherited env.

Isolation contract: written from the spec, README, existing tests and the
product's own runtime behaviour only. No implementation source was read.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

from tests._golden import FROZEN_EVAL_SHA256, frozen_eval

REPO_ROOT = Path(__file__).resolve().parent.parent
PLACEHOLDER = "<your-api-key>"
SECRET = "s3cr3t" + "TOKEN"  # assembled: keeps secret scanners quiet
GW = "https://gw.example.com/v1"

FRAGMENT_URL = GW + "#" + SECRET
PARAM_KEY_URL = GW + ";key=" + SECRET
PARAM_PATH_URL = GW + ";" + SECRET + "/chat"
USERINFO_URL = "https://user:" + SECRET + "@gw.example.com/v1"
QUERY_URL = GW + "?api_key=" + SECRET

PROVIDERS = (
    pytest.param(("REFLECT_PROVIDER", "openai"), "OPENAI_BASE_URL", id="openai"),
    pytest.param(None, "ANTHROPIC_BASE_URL", id="anthropic-default"),
    pytest.param(("REFLECT_PROVIDER", "anthropic"), "ANTHROPIC_BASE_URL", id="anthropic"),
)

# sha256 of `make eval` stdout on the pre-change tree (golden set unchanged
# since iter 125, which pinned the same fingerprint; 91.2% field accuracy).
HEAD_EVAL_STDOUT_SHA256 = "9de8541d9bc29a73290cae92d25ce23b8d0a1702b780d54f469543d717047e68"


def _hermetic_env(*pairs: tuple[str, str] | None) -> dict[str, str]:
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
    for pair in pairs:
        if pair is not None:
            env[pair[0]] = pair[1]
    return env


def _run(*pairs: tuple[str, str] | None) -> subprocess.CompletedProcess[str]:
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


def _assert_refused(proc: subprocess.CompletedProcess[str], var: str, url: str) -> str:
    """EB1 outcome shape; returns the single stderr line."""
    assert proc.returncode == 2, (proc.returncode, proc.stdout, proc.stderr)
    assert proc.stdout == ""
    lines = proc.stderr.splitlines()
    assert len(lines) == 1, proc.stderr
    line = lines[0]
    assert line.startswith("reflect-mcp: error:"), line
    assert var in line, line
    assert "credentials" in line, line
    assert url not in proc.stderr
    assert url not in proc.stdout
    return line


def _assert_no_secret(proc: subprocess.CompletedProcess[str]) -> None:
    assert SECRET not in proc.stdout
    assert SECRET not in proc.stderr


# ---------------------------------------------------------------- EB1


@pytest.mark.parametrize("provider,var", PROVIDERS)
def test_eb1_fragment_refused(provider, var):
    proc = _run(provider, (var, FRAGMENT_URL))
    _assert_refused(proc, var, FRAGMENT_URL)
    _assert_no_secret(proc)


# ---------------------------------------------------------------- EB2


@pytest.mark.parametrize("url", [PARAM_KEY_URL, PARAM_PATH_URL], ids=["key=", "path-token"])
@pytest.mark.parametrize("provider,var", PROVIDERS)
def test_eb2_params_refused(provider, var, url):
    proc = _run(provider, (var, url))
    _assert_refused(proc, var, url)
    _assert_no_secret(proc)


# ---------------------------------------------------------------- EB3


@pytest.mark.parametrize("url", [GW + "#", GW + ";"], ids=["empty-fragment", "empty-params"])
@pytest.mark.parametrize("provider,var", PROVIDERS)
def test_eb3_empty_delimiters_refused(provider, var, url):
    proc = _run(provider, (var, url))
    _assert_refused(proc, var, url)
    assert GW not in proc.stderr


# ---------------------------------------------------------------- EB4

ALL_REFUSED = {
    "fragment": FRAGMENT_URL,
    "params-key": PARAM_KEY_URL,
    "params-path": PARAM_PATH_URL,
    "empty-fragment": GW + "#",
    "empty-params": GW + ";",
    "userinfo": USERINFO_URL,
    "query": QUERY_URL,
}


@pytest.mark.parametrize("url", list(ALL_REFUSED.values()), ids=list(ALL_REFUSED))
@pytest.mark.parametrize("provider,var", PROVIDERS[:2])
def test_eb4_message_names_all_four_slots(provider, var, url):
    proc = _run(provider, (var, url))
    line = _assert_refused(proc, var, url)
    for slot in ("user info", "query", "fragment", ";"):
        assert slot in line, (slot, line)
    assert "gw.example.com" not in line
    _assert_no_secret(proc)


def test_eb4_message_is_identical_across_slots():
    """One message shape per var: the slot that tripped is not echoed."""
    lines = {
        name: _run(("REFLECT_PROVIDER", "openai"), ("OPENAI_BASE_URL", url)).stderr
        for name, url in ALL_REFUSED.items()
    }
    assert len(set(lines.values())) == 1, lines


# ---------------------------------------------------------------- EB5


@pytest.mark.parametrize("url", [USERINFO_URL, QUERY_URL], ids=["userinfo", "query"])
@pytest.mark.parametrize("provider,var", PROVIDERS)
def test_eb5_iter127_refusals_unchanged(provider, var, url):
    proc = _run(provider, (var, url))
    assert proc.returncode == 2
    assert proc.stdout == ""
    _assert_no_secret(proc)


# ---------------------------------------------------------------- EB6

CLEAN_URLS = ("http://localhost:11434/v1", "https://llm-gateway.example.com", GW + "/@team")


@pytest.mark.parametrize("url", CLEAN_URLS)
def test_eb6_clean_url_echoed_openai(url):
    env = _env_block(_run(("REFLECT_PROVIDER", "openai"), ("OPENAI_BASE_URL", url)))
    assert env == {
        "REFLECT_PROVIDER": "openai",
        "OPENAI_BASE_URL": url,
        "OPENAI_API_KEY": PLACEHOLDER,
    }


@pytest.mark.parametrize("url", CLEAN_URLS)
def test_eb6_clean_url_echoed_anthropic(url):
    env = _env_block(_run(("ANTHROPIC_BASE_URL", url)))
    assert env == {
        "REFLECT_PROVIDER": "anthropic",
        "ANTHROPIC_BASE_URL": url,
        "ANTHROPIC_API_KEY": PLACEHOLDER,
    }


# ---------------------------------------------------------------- EB7


def test_eb7_no_path_heuristics_token_like_segment_echoed():
    url = "https://gw.example.com/key/" + "abc" + "123/v1"
    proc = _run(("REFLECT_PROVIDER", "openai"), ("OPENAI_BASE_URL", url))
    env = _env_block(proc)
    assert env["OPENAI_BASE_URL"] == url
    assert proc.stderr == ""


# ---------------------------------------------------------------- EB8


@pytest.mark.parametrize("url", [FRAGMENT_URL, PARAM_KEY_URL], ids=["fragment", "params"])
def test_eb8_foreign_var_ignored_under_anthropic(url):
    proc = _run(("REFLECT_PROVIDER", "anthropic"), ("OPENAI_BASE_URL", url))
    env = _env_block(proc)
    assert "OPENAI_BASE_URL" not in env
    assert env["REFLECT_PROVIDER"] == "anthropic"
    _assert_no_secret(proc)


@pytest.mark.parametrize("url", [FRAGMENT_URL, PARAM_KEY_URL], ids=["fragment", "params"])
def test_eb8_foreign_var_ignored_under_openai(url):
    proc = _run(("REFLECT_PROVIDER", "openai"), ("ANTHROPIC_BASE_URL", url))
    env = _env_block(proc)
    assert "ANTHROPIC_BASE_URL" not in env
    _assert_no_secret(proc)


@pytest.mark.parametrize("url", [FRAGMENT_URL, PARAM_KEY_URL, GW + "#", GW + ";"])
def test_eb8_bedrock_ignores_both_base_urls(url):
    proc = _run(
        ("REFLECT_PROVIDER", "bedrock"),
        ("ANTHROPIC_BASE_URL", url),
        ("OPENAI_BASE_URL", url),
    )
    env = _env_block(proc)
    assert env == {"REFLECT_PROVIDER": "bedrock"}
    _assert_no_secret(proc)


# ---------------------------------------------------------------- EB9

# Pre-change stdout with no endpoint var set (same template iter 127 pinned);
# only the interpreter path varies per install.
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


@pytest.mark.parametrize("provider", ["anthropic", "openai", "bedrock"])
def test_eb9_no_base_url_byte_identical(provider):
    proc = _run(("REFLECT_PROVIDER", provider))
    assert proc.returncode == 0, proc.stderr
    assert proc.stderr == ""
    assert proc.stdout == _HEAD_TEMPLATE.format(
        cmd=json.dumps(sys.executable), env=_HEAD_ENV[provider]
    )


# ---------------------------------------------------------------- EB10


def _readme_section4_flat() -> str:
    text = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    m = re.search(r"^## 4\..*?(?=^## 5\.)", text, re.S | re.M)
    assert m, "README section 4 not found"
    return " ".join(m.group(0).split())


def test_eb10_readme_credentials_clause_lists_four_slots():
    flat = _readme_section4_flat()
    m = re.search(r"base URL[^.]*credentials[^.]*exits? 2", flat, re.I)
    assert m, "credentials clause missing"
    clause = m.group(0)
    for slot in ("user info", "query", "fragment", ";"):
        assert slot in clause, (slot, clause)


def test_eb10_readme_states_other_urls_printed_as_is():
    flat = _readme_section4_flat()
    assert re.search(r"base URL[^.]*printed as-is", flat, re.I), flat
    assert re.search(r"never put (a|your) key in (its|the) path", flat, re.I), flat


def test_eb10_readme_no_longer_promises_never_prints_a_secret():
    flat = _readme_section4_flat()
    assert "never prints a secret" not in flat
    assert re.search(r"never prints your API key", flat), flat


# ---------------------------------------------------------------- EB11


def test_eb11_make_eval_stdout_identical_and_threshold_exit():
    proc = subprocess.run(
        ["make", "eval"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        stdin=subprocess.DEVNULL,
        timeout=300,
    )
    assert proc.returncode == 0, proc.stdout[-2000:] + proc.stderr[-2000:]
    assert "PASS: field accuracy 91.4% >= required 90.0%" in proc.stdout
    assert hashlib.sha256(proc.stdout.encode()).hexdigest() == HEAD_EVAL_STDOUT_SHA256


def test_eb11_frozen_eval_fingerprint_unchanged():
    proc = frozen_eval()
    assert proc.returncode == 0, proc.stderr[-2000:]
    assert hashlib.sha256(proc.stdout.encode()).hexdigest() == FROZEN_EVAL_SHA256
