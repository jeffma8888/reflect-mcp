"""Black-box behavioral tests for iter-139: CLI stdin is decoded as strict
UTF-8 whatever the locale (roadmap #194, locale half of #135).

  EB1  bad bytes in a stdin source (validate) -> exit 2, UTF-8 error line
  EB2  bad byte in ``--batch`` stdin -> exit 2, no lone surrogate in any row
  EB3  bad byte in ``--data -`` stdin -> exit 2 (also under utf-8:strict)
  EB4  ``extract`` stdin source with bad bytes -> exit 2, no provider needed
  EB5  valid UTF-8 stdin unchanged: ok, ``total`` provenance 31-37 everywhere
  EB6  a UTF-8 BOM at the start of ``--batch`` stdin is still ignored
  EB7  in-process ``main()`` with an ``io.StringIO`` stdin runs normally
  EB8  bare ``main()`` (MCP server path) never reconfigures ``sys.stdin``
  EB9  README §CLI exit-code sentence names ``--data -`` and "regardless of locale"
  EB10 ``make eval`` unchanged -- verified out of suite (HEAD byte-compare is a
       ship-moving baseline, H1), see tester.md.

Every CLI command is a real subprocess (``python -m reflect_mcp``) with
``--heuristics-only`` under each of LC_ALL=C.UTF-8, LC_ALL=C, PYTHONUTF8=1 and
PYTHONIOENCODING=latin-1 -- none needs an installed locale, so nothing here
skips on locale availability. The env is hermetic: REFLECT_*, *_API_KEY,
AWS_*, *_BASE_URL and inherited locale/IO-encoding overrides are stripped.
No wall-clock bound, no git at test time, no commit sha, no line numbers.

Isolation contract: written from the spec, README, existing tests and the
product's own runtime behaviour only. No implementation source was read.
"""

from __future__ import annotations

import io
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
README = REPO_ROOT / "README.md"

BAD_BYTES = b"Acme Corp\nTotal \xff 108.50\n"
UTF8_ERR = "Error: input is not valid UTF-8 ("

ENVS = {
    "C.UTF-8": {"LC_ALL": "C.UTF-8"},
    "C": {"LC_ALL": "C"},
    "PYTHONUTF8=1": {"PYTHONUTF8": "1"},
    "PYTHONIOENCODING=latin-1": {"PYTHONIOENCODING": "latin-1"},
}
ENV_IDS = list(ENVS)

GOOD_TEXT = "Acme Corp\nInvoice INV-1\nTotal \u20ac108.50\n"
GOOD_DATA = '{"vendor_name":"Acme Corp","invoice_number":"INV-1","total":108.5}'


def _env(**extra: str) -> dict[str, str]:
    env = {
        k: v
        for k, v in os.environ.items()
        if not (
            k.startswith("REFLECT_")
            or k.endswith("_API_KEY")
            or k.startswith("AWS_")
            or k.endswith("_BASE_URL")
            or k in ("LC_ALL", "LC_CTYPE", "LANG", "PYTHONIOENCODING", "PYTHONUTF8")
        )
    }
    env.update(extra)
    return env


def _run(args: list[str], stdin: bytes, env: dict[str, str]):
    proc = subprocess.run(
        [sys.executable, "-m", "reflect_mcp", *args],
        input=stdin,
        capture_output=True,
        env=env,
        timeout=120,
        cwd=str(REPO_ROOT),
    )
    # Raw bytes kept for the surrogate check; text views for assertions.
    return (
        proc.returncode,
        proc.stdout,
        proc.stdout.decode("utf-8", "replace"),
        proc.stderr.decode("utf-8", "replace"),
    )


def _assert_utf8_error(rc: int, out: str, err: str, *, stdout_empty: bool = True) -> None:
    assert rc == 2, (rc, out[:500], err[-2000:])
    assert "Traceback" not in err, err[-2000:]
    assert UTF8_ERR in err, err[-2000:]
    err_lines = [ln for ln in err.splitlines() if ln.startswith("Error: ")]
    assert len(err_lines) == 1, err[-2000:]
    if stdout_empty:
        assert out == "", out[:500]


# --------------------------------------------------------------------- EB1


@pytest.mark.parametrize("env_id", ENV_IDS)
def test_eb1_validate_bad_stdin_source_exits_2(env_id: str):
    rc, _raw, out, err = _run(
        ["validate", "--heuristics-only", "--data", '{"total":108.5}'],
        BAD_BYTES,
        _env(**ENVS[env_id]),
    )
    _assert_utf8_error(rc, out, err)


def test_eb1_control_clean_source_same_args_is_not_2():
    # Two-sided: the same argv with a decodable source must not be refused.
    rc, _raw, out, err = _run(
        ["validate", "--heuristics-only", "--data", '{"total":108.5}'],
        b"Acme Corp\nTotal 108.50\n",
        _env(LC_ALL="C.UTF-8"),
    )
    assert rc == 0, (rc, out[:500], err[-2000:])
    assert UTF8_ERR not in err
    assert json.loads(out)["status"] == "ok"


# --------------------------------------------------------------------- EB2

BAD_BATCH = b'{"text":"ok 108.50","data":{"total":108.5}}\n{"text":"T \xff","data":{}}\n'


@pytest.mark.parametrize("env_id", ENV_IDS)
def test_eb2_batch_bad_byte_exits_2_no_surrogate(env_id: str):
    rc, raw, out, err = _run(
        ["validate", "--batch", "--heuristics-only"], BAD_BATCH, _env(**ENVS[env_id])
    )
    _assert_utf8_error(rc, out, err, stdout_empty=False)
    assert b"\\udcff" not in raw, raw[:500]
    assert "\\udcff" not in out
    # A lone surrogate written raw cannot be valid UTF-8 on stdout.
    raw.decode("utf-8")  # strict: raises if a surrogate leaked
    for line in out.splitlines():
        if line.strip():
            json.loads(line)  # every printed row is complete JSON


# --------------------------------------------------------------------- EB3

BAD_DATA = b'{"vendor_name":"Ac\xffme","total":108.5}'


@pytest.fixture()
def good_file(tmp_path: Path) -> Path:
    p = tmp_path / "invoice.txt"
    p.write_text("Acme Corp\nTotal 108.50\n", encoding="utf-8")
    return p


@pytest.mark.parametrize(
    "env_extra",
    [*ENVS.values(), {"PYTHONIOENCODING": "utf-8:strict"}],
    ids=[*ENV_IDS, "PYTHONIOENCODING=utf-8:strict"],
)
def test_eb3_data_dash_bad_byte_exits_2(good_file: Path, env_extra: dict[str, str]):
    rc, raw, out, err = _run(
        ["validate", "--heuristics-only", "--file", str(good_file), "--data", "-"],
        BAD_DATA,
        _env(**env_extra),
    )
    _assert_utf8_error(rc, out, err)
    assert b"udcff" not in raw


def test_eb3_control_valid_data_dash_still_works(good_file: Path):
    rc, _raw, out, err = _run(
        ["validate", "--heuristics-only", "--file", str(good_file), "--data", "-"],
        b'{"vendor_name":"Acme Corp","total":108.5}',
        _env(LC_ALL="C.UTF-8"),
    )
    assert rc in (0, 1), (rc, out[:500], err[-2000:])
    assert UTF8_ERR not in err
    assert json.loads(out)["data"]["vendor_name"] == "Acme Corp"


# --------------------------------------------------------------------- EB4


@pytest.mark.parametrize("env_id", ENV_IDS)
def test_eb4_extract_bad_stdin_exits_2_without_provider(env_id: str):
    rc, _raw, out, err = _run(["extract", "--heuristics-only"], BAD_BYTES, _env(**ENVS[env_id]))
    _assert_utf8_error(rc, out, err)


# --------------------------------------------------------------------- EB5


@pytest.mark.parametrize("env_id", ENV_IDS)
def test_eb5_valid_utf8_stdin_unchanged(env_id: str):
    rc, _raw, out, err = _run(
        ["validate", "--heuristics-only", "--data", GOOD_DATA],
        GOOD_TEXT.encode("utf-8"),
        _env(**ENVS[env_id]),
    )
    assert rc == 0, (rc, out[:500], err[-2000:])
    doc = json.loads(out)
    assert doc["status"] == "ok"
    assert doc["field_provenance"]["total"] == [{"start": 31, "end": 37}]
    # Sanity on the fixture itself: char offsets 31-37 are the amount.
    assert GOOD_TEXT[31:37] == "108.50"


# --------------------------------------------------------------------- EB6


@pytest.mark.parametrize("env_id", ENV_IDS)
def test_eb6_batch_bom_still_ignored(env_id: str):
    row = '{"text":"Acme Corp\\nTotal 108.50","data":{"total":108.5}}\n'
    rc, _raw, out, err = _run(
        ["validate", "--batch", "--heuristics-only"],
        ("\ufeff" + row).encode("utf-8"),
        _env(**ENVS[env_id]),
    )
    rows = [json.loads(ln) for ln in out.splitlines() if ln.strip()]
    assert len(rows) == 1, out[:1000]
    assert rows[0]["status"] == "ok", rows
    assert rc == 0, (rc, err[-2000:])
    assert UTF8_ERR not in err


# --------------------------------------------------------------------- EB7


def _call_main(monkeypatch, argv: list[str], stdin_obj) -> int:
    from reflect_mcp.__main__ import main

    monkeypatch.setattr(sys, "argv", ["reflect-mcp", *argv])
    monkeypatch.setattr(sys, "stdin", stdin_obj)
    try:
        rc = main()
    except SystemExit as e:
        rc = e.code
    return 0 if rc is None else rc


def test_eb7_in_process_stringio_stdin_runs(monkeypatch, capsys):
    stdin = io.StringIO("Total 108.50")
    assert not hasattr(stdin, "reconfigure")
    for k in [k for k in os.environ if k.startswith("REFLECT_") or k.endswith("_API_KEY")]:
        monkeypatch.delenv(k, raising=False)
    rc = _call_main(
        monkeypatch, ["validate", "--heuristics-only", "--data", '{"total":108.5}'], stdin
    )
    cap = capsys.readouterr()
    assert rc == 0, (rc, cap.out[:500], cap.err[-2000:])
    assert json.loads(cap.out)["status"] == "ok"


# --------------------------------------------------------------------- EB8


class _RecordingStdin(io.StringIO):
    def __init__(self, text: str = "") -> None:
        super().__init__(text)
        self.reconfigure_calls: list[dict] = []

    def reconfigure(self, **kwargs):  # noqa: D401 - mimics TextIOWrapper
        self.reconfigure_calls.append(kwargs)


@pytest.fixture()
def stub_server(monkeypatch):
    # H3: the real ``reflect_mcp.server`` needs the optional ``mcp`` extra,
    # which a plain ``uv sync`` clone lacks -- so never import it here; put a
    # stand-in module carrying a stub ``main`` in its place instead.
    import types

    import reflect_mcp
    import reflect_mcp.__main__ as main_mod

    calls: list[int] = []

    def _stub(*_a, **_k):
        calls.append(1)
        return None

    fake = types.ModuleType("reflect_mcp.server")
    fake.main = _stub
    monkeypatch.setitem(sys.modules, "reflect_mcp.server", fake)
    monkeypatch.setattr(reflect_mcp, "server", fake, raising=False)
    # Patch any direct binding of a server entry already held by __main__.
    for name in dir(main_mod):
        obj = getattr(main_mod, name, None)
        if callable(obj) and getattr(obj, "__module__", "") == "reflect_mcp.server":
            monkeypatch.setattr(main_mod, name, _stub)
    return calls


def test_eb8_bare_main_does_not_reconfigure_stdin(monkeypatch, stub_server):
    stdin = _RecordingStdin()
    rc = _call_main(monkeypatch, [], stdin)
    assert stub_server, "bare main() did not reach the (stubbed) server entry"
    assert stdin.reconfigure_calls == [], stdin.reconfigure_calls
    assert rc in (0, None)


def test_eb8_control_subcommand_path_does_reconfigure(monkeypatch, capsys):
    # Two-sided: the recorder must be able to see a reconfigure, else EB8 is vacuous.
    stdin = _RecordingStdin("Total 108.50")
    rc = _call_main(
        monkeypatch, ["validate", "--heuristics-only", "--data", '{"total":108.5}'], stdin
    )
    capsys.readouterr()
    assert rc == 0
    assert len(stdin.reconfigure_calls) >= 1
    kw = stdin.reconfigure_calls[0]
    assert str(kw.get("encoding", "")).lower().replace("-", "").replace("_", "") == "utf8", kw
    assert kw.get("errors") == "strict", kw


# --------------------------------------------------------------------- EB9


def _exit_code_paragraph() -> str:
    for para in README.read_text(encoding="utf-8").split("\n\n"):
        if para.startswith("Exit codes (both verbs):"):
            return para
    raise AssertionError("README exit-code paragraph not found")


def test_eb9_readme_exit_code_sentence():
    para = _exit_code_paragraph()
    assert "not yet covered" not in para
    undecodable = para.split("Undecodable", 1)[1].split("exits 2", 1)[0]
    assert "--data -" in undecodable, undecodable
    assert "regardless of locale" in undecodable, undecodable


def test_eb9_readme_no_not_yet_covered_anywhere_near_utf8():
    text = README.read_text(encoding="utf-8")
    for para in text.split("\n\n"):
        if "UTF-8" in para and "stdin" in para:
            assert "not yet covered" not in para, para[:300]
