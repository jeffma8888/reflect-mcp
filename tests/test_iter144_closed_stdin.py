"""Black-box behavioral tests for iter-144: a closed stdin (fd 0) exits 2 with
one ``Error:`` line, never a traceback / rc 1 (roadmap #218, OPERATOR pin).

  EB1  ``extract`` with fd 0 closed -> rc 2, one ``Error:`` line, empty stdout
  EB2  ``validate --heuristics-only --data '{}'`` closed -> same as EB1
  EB3  ``extract --batch`` / ``validate --heuristics-only --batch`` closed -> same
  EB4  ``extract --file -`` closed -> same
  EB5  ``validate --heuristics-only --file DOC --data -`` closed -> rc 2, the
       ``Error:`` line names ``--data -`` / stdin
  EB6  the closed arms never reach a provider (hermetic env, no API key)
  EB7  no-regression controls (piped ``--data -``, piped source, ``--file`` +
       literal ``--data`` with fd 0 closed, piped ``--batch``) keep their
       behaviour; the byte-identical-to-8b520fc compare is done out of suite
       (a HEAD baseline moves at ship time, H1) and recorded in tester.md
  EB8  in-process ``main()`` with an ``io.StringIO`` stdin still reads it, and a
       real TTY stdin still prints the existing "no input provided" error, rc 2
  EB9  README ``Exit codes (both verbs):`` line states the closed-stdin exit 2
  EB10 red control vs an 8b520fc export -- out of suite, see tester.md; every
       subprocess here passes ``timeout=``

"Closed stdin" means fd 0 is really closed in the child: ``preexec_fn`` closes
it, or ``sh -c '... 0<&-'``. ``stdin=subprocess.DEVNULL`` is NOT closed; a probe
control proves the child sees ``sys.stdin is None``.

Isolation contract: written from the spec, README, existing tests and the
product's own runtime behaviour only. No implementation source was read.
No wall-clock bound, no git at test time, no commit sha, no line numbers.
"""

from __future__ import annotations

import io
import json
import os
import shlex
import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.skipif(os.name != "posix", reason="closes fd 0 (POSIX only)")

REPO_ROOT = Path(__file__).resolve().parent.parent
README = REPO_ROOT / "README.md"
TIMEOUT = 120

DOC_TEXT = "Acme Corp\nInvoice INV-1\nTotal 108.50\n"
GOOD_DATA = '{"vendor_name":"Acme Corp","invoice_number":"INV-1","total":108.5}'
TTY_ERROR = "Error: no input provided. Pipe text to stdin or use --file."


def _env(**extra: str) -> dict[str, str]:
    env = {
        k: v
        for k, v in os.environ.items()
        if not (
            k.startswith("REFLECT_")
            or k.endswith("_API_KEY")
            or k.startswith("AWS_")
            or k.endswith("_BASE_URL")
            or k in ("PYTHONIOENCODING",)
        )
    }
    env.update(extra)
    return env


def _bare_env() -> dict[str, str]:
    """`env -i`-like: no API key, no provider config at all."""
    env = {"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "HOME": "/tmp"}
    if "PYTHONPATH" in os.environ:
        env["PYTHONPATH"] = os.environ["PYTHONPATH"]
    return env


def _close_fd0() -> None:
    os.close(0)


@pytest.fixture()
def doc(tmp_path: Path) -> Path:
    p = tmp_path / "doc.txt"
    p.write_text(DOC_TEXT, encoding="utf-8")
    return p


def _run_closed(args: list[str], env: dict[str, str] | None = None, cwd: Path | None = None):
    proc = subprocess.run(
        [sys.executable, "-m", "reflect_mcp", *args],
        preexec_fn=_close_fd0,
        capture_output=True,
        env=_env() if env is None else env,
        timeout=TIMEOUT,
        cwd=str(cwd or REPO_ROOT),
    )
    return proc.returncode, proc.stdout.decode("utf-8", "replace"), proc.stderr.decode(
        "utf-8", "replace"
    )


def _run_closed_sh(args: list[str], env: dict[str, str] | None = None):
    cmd = " ".join(shlex.quote(a) for a in [sys.executable, "-m", "reflect_mcp", *args])
    proc = subprocess.run(
        ["sh", "-c", cmd + " 0<&-"],
        capture_output=True,
        env=_env() if env is None else env,
        timeout=TIMEOUT,
        cwd=str(REPO_ROOT),
    )
    return proc.returncode, proc.stdout.decode("utf-8", "replace"), proc.stderr.decode(
        "utf-8", "replace"
    )


def _run_piped(args: list[str], stdin: str, env: dict[str, str] | None = None):
    proc = subprocess.run(
        [sys.executable, "-m", "reflect_mcp", *args],
        input=stdin.encode("utf-8"),
        capture_output=True,
        env=_env() if env is None else env,
        timeout=TIMEOUT,
        cwd=str(REPO_ROOT),
    )
    return proc.returncode, proc.stdout.decode("utf-8", "replace"), proc.stderr.decode(
        "utf-8", "replace"
    )


def _error_lines(err: str) -> list[str]:
    return [ln for ln in err.splitlines() if ln.startswith("Error: ")]


def _assert_refusal(rc: int, out: str, err: str, *, must_mention: tuple[str, ...]) -> str:
    assert rc == 2, (rc, out[:500], err[-2000:])
    for bad in ("Traceback", "AttributeError", "NoneType"):
        assert bad not in err, err[-2000:]
    lines = _error_lines(err)
    assert len(lines) == 1, err[-2000:]
    low = lines[0].lower()
    assert any(m in low for m in must_mention), lines[0]
    assert out == "", out[:500]
    return lines[0]


NO_INPUT = ("no input", "stdin")


# ------------------------------------------------------------ fd-0 probe control


def test_probe_preexec_really_closes_fd0():
    # Meta-control: the child really starts with sys.stdin None (not DEVNULL).
    proc = subprocess.run(
        [sys.executable, "-c", "import sys; print(sys.stdin is None)"],
        preexec_fn=_close_fd0,
        capture_output=True,
        timeout=TIMEOUT,
    )
    assert proc.stdout.decode().strip() == "True", proc.stderr.decode()[-1000:]


def test_probe_sh_wrapper_really_closes_fd0():
    cmd = shlex.quote(sys.executable) + ' -c "import sys; print(sys.stdin is None)" 0<&-'
    proc = subprocess.run(["sh", "-c", cmd], capture_output=True, timeout=TIMEOUT)
    assert proc.stdout.decode().strip() == "True", proc.stderr.decode()[-1000:]


def test_probe_devnull_is_not_closed():
    proc = subprocess.run(
        [sys.executable, "-c", "import sys; print(sys.stdin is None)"],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        timeout=TIMEOUT,
    )
    assert proc.stdout.decode().strip() == "False"


def test_helper_control_rejects_a_traceback_crash():
    # The refusal helper must fail on the 8b520fc shape (rc 1 + traceback).
    crash = (
        "Traceback (most recent call last):\n"
        "AttributeError: 'NoneType' object has no attribute 'isatty'\n"
    )
    with pytest.raises(AssertionError):
        _assert_refusal(1, "", crash, must_mention=NO_INPUT)
    with pytest.raises(AssertionError):
        _assert_refusal(2, "", "Error: a\nError: b\n", must_mention=NO_INPUT)
    with pytest.raises(AssertionError):
        _assert_refusal(2, "{}", "Error: no input\n", must_mention=NO_INPUT)


# --------------------------------------------------------------------- EB1


def test_eb1_extract_closed_stdin_exits_2():
    rc, out, err = _run_closed(["extract"])
    _assert_refusal(rc, out, err, must_mention=NO_INPUT)


def test_eb1_extract_closed_stdin_sh_wrapper_exits_2():
    rc, out, err = _run_closed_sh(["extract"])
    _assert_refusal(rc, out, err, must_mention=NO_INPUT)


# --------------------------------------------------------------------- EB2


def test_eb2_validate_closed_stdin_exits_2():
    rc, out, err = _run_closed(["validate", "--heuristics-only", "--data", "{}"])
    _assert_refusal(rc, out, err, must_mention=NO_INPUT)


def test_eb2_validate_closed_stdin_sh_wrapper_exits_2():
    rc, out, err = _run_closed_sh(["validate", "--heuristics-only", "--data", GOOD_DATA])
    _assert_refusal(rc, out, err, must_mention=NO_INPUT)


# --------------------------------------------------------------------- EB3


@pytest.mark.parametrize(
    "args",
    [["extract", "--batch"], ["validate", "--heuristics-only", "--batch"]],
    ids=["extract-batch", "validate-batch"],
)
def test_eb3_batch_closed_stdin_exits_2(args):
    rc, out, err = _run_closed(args)
    _assert_refusal(rc, out, err, must_mention=NO_INPUT)


@pytest.mark.parametrize(
    "args",
    [["extract", "--batch", "--batch-concurrency", "4"],
     ["validate", "--heuristics-only", "--batch", "--batch-concurrency", "4"]],
    ids=["extract-batch-c4", "validate-batch-c4"],
)
def test_eb3_concurrent_batch_closed_stdin_exits_2(args):
    rc, out, err = _run_closed(args)
    _assert_refusal(rc, out, err, must_mention=NO_INPUT)


# --------------------------------------------------------------------- EB4


@pytest.mark.parametrize(
    "args",
    [["extract", "--file", "-"], ["validate", "--heuristics-only", "--file", "-", "--data", "{}"]],
    ids=["extract", "validate"],
)
def test_eb4_file_dash_closed_stdin_exits_2(args):
    rc, out, err = _run_closed(args)
    _assert_refusal(rc, out, err, must_mention=NO_INPUT)


# --------------------------------------------------------------------- EB5


def test_eb5_data_dash_closed_stdin_exits_2(doc: Path):
    rc, out, err = _run_closed(["validate", "--heuristics-only", "--file", str(doc), "--data", "-"])
    line = _assert_refusal(rc, out, err, must_mention=("stdin",))
    assert "--data -" in line, line


def test_eb5_data_dash_closed_stdin_sh_wrapper_exits_2(doc: Path):
    rc, out, err = _run_closed_sh(
        ["validate", "--heuristics-only", "--file", str(doc), "--data", "-"]
    )
    line = _assert_refusal(rc, out, err, must_mention=("stdin",))
    assert "--data -" in line, line


# --------------------------------------------------------------------- EB6

ALL_CLOSED_ARMS = [
    ["extract"],
    ["extract", "--batch"],
    ["extract", "--file", "-"],
    ["validate", "--heuristics-only", "--data", "{}"],
    ["validate", "--heuristics-only", "--batch"],
]


@pytest.mark.parametrize("args", ALL_CLOSED_ARMS, ids=lambda a: "-".join(a))
def test_eb6_closed_arms_never_reach_provider(args, tmp_path: Path):
    # env -i style: no key, no provider config. A provider build would fail
    # with a key/provider message (or exit 3); the input refusal must win.
    rc, out, err = _run_closed(args, env=_bare_env(), cwd=tmp_path)
    line = _assert_refusal(rc, out, err, must_mention=NO_INPUT)
    low = err.lower()
    assert "api key" not in low and "api_key" not in low, err[-2000:]
    assert "provider" not in line.lower(), line
    assert "status" not in out


def test_eb6_extract_closed_stdin_with_provider_set_but_no_key(tmp_path: Path):
    env = _bare_env()
    env["REFLECT_PROVIDER"] = "anthropic"
    rc, out, err = _run_closed(["extract"], env=env, cwd=tmp_path)
    _assert_refusal(rc, out, err, must_mention=NO_INPUT)
    assert "api key" not in err.lower(), err[-2000:]


def test_eb6_data_dash_closed_never_reaches_provider(doc: Path, tmp_path: Path):
    rc, out, err = _run_closed(
        ["validate", "--heuristics-only", "--file", str(doc), "--data", "-"],
        env=_bare_env(),
        cwd=tmp_path,
    )
    _assert_refusal(rc, out, err, must_mention=("stdin",))


# --------------------------------------------------------------------- EB7


def _payload(out: str) -> dict:
    return json.loads(out)


def test_eb7a_piped_data_dash_still_reads_stdin(doc: Path):
    rc, out, err = _run_piped(
        ["validate", "--heuristics-only", "--file", str(doc), "--data", "-"], "{}"
    )
    assert rc == 0, (rc, out[:500], err[-2000:])
    assert _error_lines(err) == [], err[-2000:]
    assert _payload(out)["status"] == "ok"


def test_eb7a_piped_data_dash_good_fields_verified(doc: Path):
    rc, out, err = _run_piped(
        ["validate", "--heuristics-only", "--file", str(doc), "--data", "-"], GOOD_DATA
    )
    assert rc == 0, (rc, out[:500], err[-2000:])
    body = _payload(out)
    assert body["status"] == "ok"
    assert body["data"]["total"] == 108.5
    assert body["data"]["vendor_name"] == "Acme Corp"


def test_eb7b_piped_source_still_read():
    rc, out, err = _run_piped(["validate", "--heuristics-only", "--data", GOOD_DATA], DOC_TEXT)
    assert rc == 0, (rc, out[:500], err[-2000:])
    assert _error_lines(err) == []
    body = _payload(out)
    assert body["status"] == "ok"
    assert body["data"]["invoice_number"] == "INV-1"


def test_eb7c_file_and_literal_data_ignore_closed_stdin(doc: Path):
    # Never reads stdin, so a closed fd 0 must not change anything.
    rc_c, out_c, err_c = _run_closed(
        ["validate", "--heuristics-only", "--file", str(doc), "--data", GOOD_DATA]
    )
    rc_p, out_p, err_p = _run_piped(
        ["validate", "--heuristics-only", "--file", str(doc), "--data", GOOD_DATA], ""
    )
    assert rc_c == rc_p == 0, (rc_c, rc_p, err_c[-2000:])
    assert _error_lines(err_c) == [] and "Traceback" not in err_c
    a, b = _payload(out_c), _payload(out_p)
    a.pop("trace_id", None)
    b.pop("trace_id", None)
    assert a == b


def test_eb7c_file_and_empty_data_closed_stdin_rc0(doc: Path):
    rc, out, err = _run_closed(["validate", "--heuristics-only", "--file", str(doc), "--data", "{}"])
    assert rc == 0, (rc, out[:500], err[-2000:])
    assert _payload(out)["status"] == "ok"
    assert "Traceback" not in err


def test_eb7d_piped_batch_one_valid_line():
    line = json.dumps({"id": 7, "text": DOC_TEXT, "data": json.loads(GOOD_DATA)})
    rc, out, err = _run_piped(["validate", "--heuristics-only", "--batch"], line + "\n")
    assert rc == 0, (rc, out[:500], err[-2000:])
    rows = [json.loads(r) for r in out.splitlines() if r.strip()]
    assert len(rows) == 1
    assert list(rows[0])[0] == "id" and rows[0]["id"] == 7
    assert rows[0]["status"] == "ok"
    assert _error_lines(err) == []


def test_eb7_extract_file_closed_stdin_not_refused_as_no_input(doc: Path, tmp_path: Path):
    # `extract --file DOC` never reads stdin: with no key it must fail for a
    # provider reason, if at all, never for "no input"/closed stdin.
    rc, out, err = _run_closed(["extract", "--file", str(doc)], env=_bare_env(), cwd=tmp_path)
    assert "Traceback" not in err, err[-2000:]
    assert "no input provided" not in err
    assert "stdin is closed" not in err


# --------------------------------------------------------------------- EB8


def _call_main(monkeypatch, argv: list[str], stdin_obj) -> int:
    from reflect_mcp.__main__ import main

    monkeypatch.setattr(sys, "argv", ["reflect-mcp", *argv])
    monkeypatch.setattr(sys, "stdin", stdin_obj)
    try:
        rc = main()
    except SystemExit as e:
        rc = e.code
    return 0 if rc is None else rc


def _strip_keys(monkeypatch):
    for k in [k for k in os.environ if k.startswith("REFLECT_") or k.endswith("_API_KEY")]:
        monkeypatch.delenv(k, raising=False)


def test_eb8_in_process_stringio_source(monkeypatch, capsys):
    _strip_keys(monkeypatch)
    stdin = io.StringIO(DOC_TEXT)
    assert not hasattr(stdin, "reconfigure")
    rc = _call_main(monkeypatch, ["validate", "--heuristics-only", "--data", GOOD_DATA], stdin)
    cap = capsys.readouterr()
    assert rc == 0, (rc, cap.out[:500], cap.err[-2000:])
    body = json.loads(cap.out)
    assert body["status"] == "ok" and body["data"]["invoice_number"] == "INV-1"


def test_eb8_in_process_stringio_data_dash(monkeypatch, capsys, doc: Path):
    _strip_keys(monkeypatch)
    rc = _call_main(
        monkeypatch,
        ["validate", "--heuristics-only", "--file", str(doc), "--data", "-"],
        io.StringIO(GOOD_DATA),
    )
    cap = capsys.readouterr()
    assert rc == 0, (rc, cap.out[:500], cap.err[-2000:])
    assert json.loads(cap.out)["data"]["total"] == 108.5


def test_eb8_in_process_stringio_batch(monkeypatch, capsys):
    _strip_keys(monkeypatch)
    line = json.dumps({"id": "a", "text": DOC_TEXT, "data": json.loads(GOOD_DATA)})
    rc = _call_main(monkeypatch, ["validate", "--heuristics-only", "--batch"], io.StringIO(line + "\n"))
    cap = capsys.readouterr()
    assert rc == 0, (rc, cap.out[:500], cap.err[-2000:])
    rows = [json.loads(r) for r in cap.out.splitlines() if r.strip()]
    assert [r["id"] for r in rows] == ["a"]


def test_eb8_in_process_none_stdin_exits_2(monkeypatch, capsys):
    # Same contract in-process: sys.stdin None -> rc 2, one Error: line.
    _strip_keys(monkeypatch)
    rc = _call_main(monkeypatch, ["validate", "--heuristics-only", "--data", "{}"], None)
    cap = capsys.readouterr()
    _assert_refusal(rc, cap.out, cap.err, must_mention=NO_INPUT)


def test_eb8_tty_stdin_keeps_existing_error():
    pty = pytest.importorskip("pty")
    master, slave = pty.openpty()
    try:
        proc = subprocess.run(
            [sys.executable, "-m", "reflect_mcp", "validate", "--heuristics-only", "--data", "{}"],
            stdin=slave,
            capture_output=True,
            env=_env(),
            timeout=TIMEOUT,
            cwd=str(REPO_ROOT),
        )
    finally:
        os.close(slave)
        os.close(master)
    err = proc.stderr.decode("utf-8", "replace")
    assert proc.returncode == 2, err[-2000:]
    assert _error_lines(err) == [TTY_ERROR], err[-2000:]
    assert "Traceback" not in err
    assert proc.stdout == b""


# --------------------------------------------------------------------- EB9


def _exit_code_line() -> str:
    lines = [ln for ln in README.read_text(encoding="utf-8").splitlines()
             if ln.startswith("Exit codes (both verbs):")]
    assert len(lines) == 1, lines
    return lines[0]


def test_eb9_readme_exit_line_names_closed_stdin():
    line = _exit_code_line()
    assert "closed stdin" in line, line[:400]
    assert "fd 0" in line
    idx = line.index("closed stdin")
    # The clause sits inside the exits-2-with-one-Error:-line sentence.
    sentence_start = line.rfind(". ", 0, idx)
    sentence_end = line.find(". ", idx)
    sentence = line[sentence_start + 2 : sentence_end if sentence_end != -1 else None]
    assert "exits 2" in sentence, sentence
    assert "`Error:`" in sentence, sentence


def test_eb9_readme_exit_ladder_kept():
    line = _exit_code_line()
    for rung in ("**0** = `ok`", "**1** = `needs_review`", "**2** = usage/input error",
                 "**3** = pipeline error"):
        assert rung in line, rung
