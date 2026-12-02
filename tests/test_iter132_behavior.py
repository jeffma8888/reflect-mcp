"""Black-box behavioral tests for iter-132: the ``extract``/``validate`` CLI
never turns an input problem into a traceback with exit 1 (roadmap #146 input
half, #112, #134 CLI half).

  EB1  non-UTF-8 ``--file`` (validate) -> exit 2, ``Error: input is not valid UTF-8``
  EB2  same for ``extract``, before any provider is built (2, not 3)
  EB3  non-UTF-8 stdin under a strict-decoding locale -> exit 2
  EB4  a directory as ``--file`` -> exit 2, ``Error: cannot read file: <path>``
  EB5  an unreadable (mode 000) ``--file`` -> exit 2 (skipped as root)
  EB6  a missing ``--file`` keeps ``Error: file not found: <path>`` exactly
  EB7  a 5000-digit int in ``--data`` -> exit 2, ``Error: --data is not valid JSON: ``
  EB8  a 5000-digit int on one ``--batch`` line -> that line's ``invalid JSON`` row
  EB9  a bad byte in ``--batch`` input -> whole run exit 2, printed lines complete
  EB10 unchanged paths: clean file (incl. BOM), valid / malformed ``--data``,
       malformed batch line, BrokenPipe through ``| head -1``

Every command is a real subprocess (``python -m reflect_mcp``) with
``--heuristics-only``: offline, no keys. Each subprocess gets a hermetic env
stripping REFLECT_*, *_API_KEY, AWS_*, *_BASE_URL and the locale/IO-encoding
overrides. No wall-clock bound, no git at test time, no commit sha.

Isolation contract: written from the spec, README, existing tests and the
product's own runtime behaviour only. No implementation source was read.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent

BAD_BYTES = b"Invoice\nTotal: 10\xff\n"
HUGE_INT = "9" * 5000
UTF8_ERR = "Error: input is not valid UTF-8"
READ_ERR = "Error: cannot read file: "
JSON_ERR = "Error: --data is not valid JSON: "


def _env(**extra: str) -> dict[str, str]:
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
    env.update(extra)
    return env


def _run(args: list[str], stdin: bytes = b"", env: dict[str, str] | None = None):
    proc = subprocess.run(
        [sys.executable, "-m", "reflect_mcp", *args],
        input=stdin,
        capture_output=True,
        env=env if env is not None else _env(),
        timeout=120,
        cwd=str(REPO_ROOT),
    )
    out = proc.stdout.decode("utf-8", "replace")
    err = proc.stderr.decode("utf-8", "replace")
    return proc.returncode, out, err


def _error_lines(err: str) -> list[str]:
    return [ln for ln in err.splitlines() if ln.startswith("Error: ")]


def _assert_input_error(rc: int, out: str, err: str, prefix: str, *, stdout_empty: bool = True):
    assert rc == 2, (rc, out[:500], err[-2000:])
    assert "Traceback" not in err, err[-2000:]
    lines = _error_lines(err)
    assert len(lines) == 1, err[-2000:]
    assert lines[0].startswith(prefix), lines
    if stdout_empty:
        assert out == "", out[:500]
    return lines[0]


@pytest.fixture()
def bad_file(tmp_path: Path) -> Path:
    p = tmp_path / "bad-invoice.txt"
    p.write_bytes(BAD_BYTES)
    return p


@pytest.fixture()
def good_file(tmp_path: Path) -> Path:
    p = tmp_path / "invoice.txt"
    p.write_text("Invoice\nTotal: 110.00 USD\n", encoding="utf-8")
    return p


def _strict_locale_env() -> dict[str, str] | None:
    """LC_ALL=en_US.UTF-8 env, or None when that locale does not give strict stdin."""
    env = _env(LC_ALL="en_US.UTF-8")
    probe = subprocess.run(
        [sys.executable, "-c", "import sys; print(sys.stdin.encoding, sys.stdin.errors)"],
        capture_output=True,
        text=True,
        env=env,
        stdin=subprocess.DEVNULL,
        timeout=60,
    )
    enc, _, errors = probe.stdout.strip().partition(" ")
    if enc.lower().replace("-", "") != "utf8" or errors != "strict":
        return None
    return env


# --------------------------------------------------------------------- EB1


def test_eb1_validate_non_utf8_file_exits_2(bad_file: Path):
    rc, out, err = _run(["validate", "--heuristics-only", "--file", str(bad_file), "--data", "{}"])
    _assert_input_error(rc, out, err, UTF8_ERR)


def test_eb1_not_needs_review_exit(bad_file: Path):
    rc, _, err = _run(["validate", "--heuristics-only", "--file", str(bad_file), "--data", "{}"])
    assert rc != 1, err[-2000:]


# --------------------------------------------------------------------- EB2


def test_eb2_extract_non_utf8_file_exits_2_without_provider(bad_file: Path):
    rc, out, err = _run(["extract", "--heuristics-only", "--file", str(bad_file)])
    assert rc != 3, ("provider built before input was read", err[-2000:])
    _assert_input_error(rc, out, err, UTF8_ERR)


def test_eb2_same_message_as_validate(bad_file: Path):
    _, _, err_v = _run(["validate", "--heuristics-only", "--file", str(bad_file), "--data", "{}"])
    _, _, err_x = _run(["extract", "--heuristics-only", "--file", str(bad_file)])
    assert _error_lines(err_v) == _error_lines(err_x)


# --------------------------------------------------------------------- EB3


def test_eb3_non_utf8_stdin_strict_locale_exits_2():
    env = _strict_locale_env()
    if env is None:
        pytest.skip("en_US.UTF-8 locale does not yield strict stdin decoding here")
    rc, out, err = _run(["validate", "--heuristics-only", "--data", "{}"], stdin=BAD_BYTES, env=env)
    _assert_input_error(rc, out, err, UTF8_ERR)


def test_eb3_non_utf8_stdin_strict_ioencoding_exits_2():
    # Locale-independent form of EB3: force strict UTF-8 stdin decoding.
    env = _env(PYTHONIOENCODING="utf-8:strict")
    rc, out, err = _run(["validate", "--heuristics-only", "--data", "{}"], stdin=BAD_BYTES, env=env)
    _assert_input_error(rc, out, err, UTF8_ERR)


# --------------------------------------------------------------------- EB4


@pytest.mark.parametrize("verb", ["validate", "extract"])
def test_eb4_directory_as_file_exits_2(verb: str, tmp_path: Path):
    d = tmp_path / "a-directory"
    d.mkdir()
    args = [verb, "--heuristics-only", "--file", str(d)]
    if verb == "validate":
        args += ["--data", "{}"]
    rc, out, err = _run(args)
    line = _assert_input_error(rc, out, err, READ_ERR)
    assert str(d) in line, line


# --------------------------------------------------------------------- EB5


@pytest.mark.skipif(not hasattr(os, "geteuid") or os.geteuid() == 0, reason="root can read mode 000")
def test_eb5_unreadable_file_exits_2(tmp_path: Path):
    p = tmp_path / "locked.txt"
    p.write_text("Invoice\nTotal: 10\n", encoding="utf-8")
    p.chmod(0)
    try:
        rc, out, err = _run(["validate", "--heuristics-only", "--file", str(p), "--data", "{}"])
    finally:
        p.chmod(0o644)
    line = _assert_input_error(rc, out, err, READ_ERR)
    assert str(p) in line, line


# --------------------------------------------------------------------- EB6


def test_eb6_missing_file_message_byte_identical(tmp_path: Path):
    p = tmp_path / "does-not-exist.txt"
    rc, out, err = _run(["validate", "--heuristics-only", "--file", str(p), "--data", "{}"])
    assert rc == 2
    assert out == ""
    assert "Traceback" not in err
    assert _error_lines(err) == [f"Error: file not found: {p}"]


# --------------------------------------------------------------------- EB7


def test_eb7_huge_data_int_exits_2(good_file: Path):
    rc, out, err = _run(
        ["validate", "--heuristics-only", "--file", str(good_file), "--data", '{"total": ' + HUGE_INT + "}"]
    )
    _assert_input_error(rc, out, err, JSON_ERR)


def test_eb7_error_line_does_not_echo_the_digits(good_file: Path):
    _, _, err = _run(
        ["validate", "--heuristics-only", "--file", str(good_file), "--data", '{"total": ' + HUGE_INT + "}"]
    )
    lines = _error_lines(err)
    assert lines and HUGE_INT not in lines[0]


# --------------------------------------------------------------------- EB8


def _huge_batch() -> bytes:
    line1 = '{"id": 1, "text": "Total: 1", "data": {"total": ' + HUGE_INT + "}}"
    line2 = '{"id": 2, "text": "Total: 110.00 USD", "data": {"total": 110.0}}'
    return (line1 + "\n" + line2 + "\n").encode("utf-8")


def _rows(out: str) -> list[dict]:
    return [json.loads(ln) for ln in out.splitlines() if ln.strip()]


@pytest.mark.parametrize("source", ["stdin", "file"])
def test_eb8_huge_int_batch_line_is_error_row(source: str, tmp_path: Path):
    payload = _huge_batch()
    args = ["validate", "--heuristics-only", "--batch"]
    stdin = b""
    if source == "file":
        p = tmp_path / "batch.jsonl"
        p.write_bytes(payload)
        args += ["--file", str(p)]
    else:
        stdin = payload
    rc, out, err = _run(args, stdin=stdin)
    assert "Traceback" not in err, err[-2000:]
    rows = _rows(out)
    assert len(rows) == 2, out[:1000]
    assert rows[0]["status"] == "error"
    assert rows[0]["error_message"].startswith("invalid JSON: "), rows[0]
    assert "id" not in rows[0]
    assert rows[1]["id"] == 2
    assert rows[1]["status"] in ("ok", "needs_review")
    assert rows[1]["data"]["total"] == 110.0
    assert rc == 3, (rc, err[-2000:])


# --------------------------------------------------------------------- EB9


def _bad_batch() -> bytes:
    line1 = b'{"id": 1, "text": "Total: 110.00 USD", "data": {"total": 110.0}}\n'
    line2 = b'{"id": 2, "text": "Total: 10\xff", "data": {"total": 10.0}}\n'
    return line1 + line2


def _assert_complete_json_lines(out: str):
    for ln in out.splitlines():
        if ln.strip():
            assert isinstance(json.loads(ln), dict), ln


def test_eb9_bad_byte_in_batch_file_exits_2(tmp_path: Path):
    p = tmp_path / "batch.jsonl"
    p.write_bytes(_bad_batch())
    rc, out, err = _run(["validate", "--heuristics-only", "--batch", "--file", str(p)])
    _assert_input_error(rc, out, err, UTF8_ERR, stdout_empty=False)
    _assert_complete_json_lines(out)


def test_eb9_bad_byte_late_in_large_batch_file_exits_2(tmp_path: Path):
    # The bad byte sits well past the first decode chunk.
    good = b'{"id": 0, "text": "Total: 110.00 USD", "data": {"total": 110.0}}\n'
    payload = good * 400 + b'{"id": 999, "text": "Total: 1\xff"}\n'
    p = tmp_path / "big.jsonl"
    p.write_bytes(payload)
    rc, out, err = _run(["validate", "--heuristics-only", "--batch", "--file", str(p)])
    _assert_input_error(rc, out, err, UTF8_ERR, stdout_empty=False)
    _assert_complete_json_lines(out)


def test_eb9_bad_byte_in_batch_stdin_strict_exits_2():
    env = _strict_locale_env()
    if env is None:
        env = _env(PYTHONIOENCODING="utf-8:strict")
    rc, out, err = _run(["validate", "--heuristics-only", "--batch"], stdin=_bad_batch(), env=env)
    _assert_input_error(rc, out, err, UTF8_ERR, stdout_empty=False)
    _assert_complete_json_lines(out)


def test_eb9_bad_byte_in_batch_stdin_en_us_locale_exits_2():
    env = _strict_locale_env()
    if env is None:
        pytest.skip("en_US.UTF-8 locale does not yield strict stdin decoding here")
    rc, out, err = _run(["validate", "--heuristics-only", "--batch"], stdin=_bad_batch(), env=env)
    _assert_input_error(rc, out, err, UTF8_ERR, stdout_empty=False)


# --------------------------------------------------------------------- EB10


def test_eb10_clean_file_valid_data_unchanged(good_file: Path):
    rc, out, err = _run(["validate", "--heuristics-only", "--file", str(good_file), "--data", '{"total": 110.0}'])
    assert rc == 0, err[-2000:]
    assert "Traceback" not in err
    assert _error_lines(err) == []
    doc = json.loads(out)
    assert doc["status"] == "ok"
    assert doc["data"]["total"] == 110.0
    assert doc["flagged_fields"] == []
    assert doc["field_provenance"]["total"] == [{"start": 15, "end": 21}]


def test_eb10_bom_file_unchanged(tmp_path: Path):
    p = tmp_path / "bom.txt"
    p.write_bytes(b"\xef\xbb\xbfInvoice\nTotal: 110.00 USD\n")
    rc, out, err = _run(["validate", "--heuristics-only", "--file", str(p), "--data", '{"total": 110.0}'])
    assert rc == 0, err[-2000:]
    assert "Traceback" not in err
    doc = json.loads(out)
    assert doc["status"] == "ok"
    assert doc["data"]["total"] == 110.0
    # Pinned from the pre-change tree: the BOM survives as one leading char.
    assert doc["field_provenance"]["total"] == [{"start": 16, "end": 22}]


def test_eb10_malformed_data_unchanged(good_file: Path):
    rc, out, err = _run(["validate", "--heuristics-only", "--file", str(good_file), "--data", "{bad"])
    assert rc == 2
    assert out == ""
    assert "Traceback" not in err
    assert _error_lines(err) == [
        "Error: --data is not valid JSON: Expecting property name enclosed in double quotes: line 1 column 2 (char 1)"
    ]


def test_eb10_malformed_batch_line_unchanged():
    payload = (
        b'{"id": 1, "text": "Total: 1"\n'
        b'{"id": 2, "text": "Total: 110.00 USD", "data": {"total": 110.0}}\n'
    )
    rc, out, err = _run(["validate", "--heuristics-only", "--batch"], stdin=payload)
    assert rc == 3
    assert "Traceback" not in err
    rows = _rows(out)
    assert len(rows) == 2
    assert rows[0] == {
        "status": "error",
        "error_message": "invalid JSON: Expecting ',' delimiter: line 1 column 29 (char 28)",
    }
    assert rows[1]["id"] == 2 and rows[1]["status"] == "ok"


def test_eb10_broken_pipe_head_1(tmp_path: Path):
    good = b'{"id": 0, "text": "Total: 110.00 USD", "data": {"total": 110.0}}\n'
    p = tmp_path / "many.jsonl"
    p.write_bytes(good * 300)
    errf = tmp_path / "stderr.txt"
    cmd = (
        f'"{sys.executable}" -m reflect_mcp validate --heuristics-only --batch --file "{p}" '
        f'2>"{errf}" | head -1'
    )
    proc = subprocess.run(
        ["/bin/sh", "-c", cmd], capture_output=True, env=_env(), timeout=120, cwd=str(REPO_ROOT)
    )
    out = proc.stdout.decode("utf-8", "replace")
    err = errf.read_text(encoding="utf-8", errors="replace")
    lines = out.splitlines()
    assert len(lines) == 1
    assert json.loads(lines[0])["id"] == 0
    assert "Traceback" not in err, err[-2000:]
    assert "BrokenPipeError" not in err
