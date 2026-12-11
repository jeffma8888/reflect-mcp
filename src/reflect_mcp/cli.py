"""CLI entry points: `reflect-mcp extract` and `reflect-mcp validate`."""

from __future__ import annotations

import argparse
import collections
import json
import sys
import typing
from concurrent.futures import Future, ThreadPoolExecutor


def _read_text(args: argparse.Namespace) -> str | None:
    """Read the whole input via ``_read_input_stream`` so every path shares one set of
    input-error messages; blank input is refused here, before any verb check. None on error."""
    stream = _read_input_stream(args)
    if stream is None:
        return None
    try:
        text = stream.read()
    finally:
        _close_input(stream)
    if not text.strip():
        print("Error: input is empty.", file=sys.stderr)
        return None
    return text


def _build_gate_config(args: argparse.Namespace) -> "GateConfig | None":
    from reflect_mcp.gate import GateConfig  # noqa: PLC0415

    gate_kwargs = {k: v for k in ("field_threshold", "overall_threshold") if (v := getattr(args, k)) is not None}
    return GateConfig(**gate_kwargs) if gate_kwargs else None


def _build_pipeline_kwargs(args: argparse.Namespace) -> dict[str, typing.Any]:
    """Build kwargs for ``build_default_pipeline`` from parsed CLI args."""
    kwargs: dict[str, typing.Any] = {}
    gate_config = _build_gate_config(args)
    if gate_config is not None:
        kwargs["gate_config"] = gate_config
    if getattr(args, "heuristics_only", False):
        kwargs["critic_enabled"] = False
    return kwargs


def _read_input_stream(args: argparse.Namespace) -> "typing.TextIO | None":
    """Open the input source as a text stream. Returns None on error (already printed)."""
    if args.file is not None:
        try:
            return open(args.file, encoding="utf-8")  # noqa: SIM115
        except OSError as exc:  # a directory or no permission is an input error (2), never a crash (1)
            print(f"Error: {'file not found' if isinstance(exc, FileNotFoundError) else 'cannot read file'}: {args.file}", file=sys.stderr)
            return None
    if sys.stdin is None or sys.stdin.isatty():  # None: fd 0 closed (cron/daemon) -> exit 2, not a crash
        print("Error: no input provided. Pipe text to stdin or use --file.", file=sys.stderr)
        return None
    return sys.stdin


def _close_input(stream: "typing.TextIO") -> None:
    """Close a file we opened; never close the process-wide stdin."""
    if stream is not sys.stdin:
        stream.close()


def _error_json(message: str, echo: dict[str, typing.Any] | None = None) -> str:
    """The one failure envelope every CLI path prints; *echo* (a batch id) leads so rows join."""
    return json.dumps({**(echo or {}), "status": "error", "error_message": message})


def _process_one_line(pipeline: "ReflectivePipeline", raw_line: str, validate: bool = False) -> tuple[str, int]:
    """Extract (or *validate* the ``data`` of) one JSONL line -> (json_output, exit_code)."""
    line = raw_line.rstrip("\n\r")
    try:
        record = json.loads(line)
    except (ValueError, RecursionError) as exc:  # JSONDecodeError, a >4300-digit int, or nesting past the stack
        return _error_json(f"invalid JSON: {exc}"), 3
    # Echo the caller's id verbatim as the first key so each row joins to its record.
    echo = {"id": record["id"]} if isinstance(record, dict) and "id" in record else {}
    if not isinstance(record, dict) or "text" not in record:
        return _error_json('missing "text" key', echo), 3
    if validate and "data" not in record:
        return _error_json('missing "data" key', echo), 3
    if not isinstance(text := record["text"], str) or not text.strip():  # refused before any paid call, like the single verb
        return _error_json("input is empty" if isinstance(text, str) else '"text" must be a string', echo), 3

    try:  # ``data`` is schema-checked in here, so a bad record is that line's envelope
        if validate:
            from reflect_mcp.schema import InvoiceData  # noqa: PLC0415
            result = pipeline.validate(text, InvoiceData.model_validate(record["data"], context={"caller": True}))
        else:
            result = pipeline.extract(text)
    except Exception as exc:  # noqa: BLE001 - a Critic failure keeps its unverified ``data``
        from reflect_mcp.pipeline import salvage  # noqa: PLC0415
        return _error_json(str(exc), {**echo, **salvage(exc)}), 3

    code = 1 if result.status == "needs_review" else 0
    return json.dumps({**echo, **result.model_dump()}), code


def _file_row(pipeline: "ReflectivePipeline", path: str, rows: "dict[str, dict[str, typing.Any]] | None" = None,
              known: frozenset[str] = frozenset()) -> tuple[str, int]:
    """One multi-file row: the file runs as the batch line ``{"id": path, "text": ...}``; validate
    (*rows* given) adds the ``data`` of the ``--data`` row with that id, so it matches ``validate --batch``.

    A file that cannot be read is that file's error row (exit 3), not an abort,
    so one bad path in ``invoices/*.txt`` never hides the rows of the others.
    """
    if rows is not None and (path not in rows or path not in known):  # a path with no row, or an orphan row
        return _error_json(f"no --data row with id: {path}" if path not in rows else f"no --file path for id: {path}", {"id": path}), 3
    try:
        with open(path, encoding="utf-8") as handle:
            text = handle.read()
    except (OSError, UnicodeDecodeError) as exc:
        reason = "file not found" if isinstance(exc, FileNotFoundError) else "cannot read file"
        return _error_json(f"{reason}: {path}", {"id": path}), 3
    data = {k: v for k, v in rows[path].items() if k == "data"} if rows is not None else {}
    return _process_one_line(pipeline, json.dumps({"id": path, "text": text, **data}), validate=rows is not None)


def _data_rows(text: str) -> dict[str, dict[str, typing.Any]] | None:
    """Index ``--data`` JSONL rows by ``"id"``; None (printed) refuses the run: a bad or repeated id joins no one file."""
    rows: dict[str, dict[str, typing.Any]] = {}
    for n, line in enumerate(text.removeprefix("\ufeff").split("\n"), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except (ValueError, RecursionError):  # JSONDecodeError, a >4300-digit int, or nesting past the stack
            row = None
        if not isinstance(key := row.get("id") if isinstance(row, dict) else None, str) or key in rows:
            bad = f"has two rows with id: {key}" if isinstance(key, str) else f'line {n} needs a JSON object with a string "id".'
            print(f"Error: --data {bad}", file=sys.stderr)
            return None
        rows[key] = row
    return rows


def _windowed(pool: ThreadPoolExecutor, process: typing.Callable[[str], tuple[str, int]],
              lines: typing.Iterable[str], size: int) -> typing.Iterator[tuple[str, int]]:
    """Yield results in input order, <= *size* in flight (``executor.map`` reads all input first)."""
    window: collections.deque[Future[tuple[str, int]]] = collections.deque()
    for raw in lines:
        window.append(pool.submit(process, raw))
        while window and (window[0].done() or len(window) >= size):
            yield window.popleft().result()
    while window:
        yield window.popleft().result()


def _run_batch(stream: typing.Iterable[str], process: typing.Callable[[str], tuple[str, int]],
               concurrency: int) -> int:
    """The one batch driver: print one result per non-blank line in input order.

    Serial uses builtin ``map`` so the stream is consumed lazily (line N is
    printed before line N+1 is read); concurrent keeps at most ``2 * concurrency``
    lines pending; each row is flushed as printed, since a piped stdout would buffer
    it from streaming readers. Exit codes: ok 0 < needs_review 1 < error 3, worst = max.
    """
    lines = (raw for raw in (r.removeprefix("\ufeff") if n == 0 else r for n, r in enumerate(stream)) if raw.strip())
    pool = ThreadPoolExecutor(max_workers=concurrency) if concurrency > 1 else None
    worst = 0
    try:
        results = _windowed(pool, process, lines, 2 * concurrency) if pool else map(process, lines)
        for output_json, code in results:
            worst = max(worst, code)  # before print: a row whose write fails still counts
            print(output_json, flush=True)
    except BrokenPipeError:  # reader closed early (`| head`): stop pulling input
        pass
    finally:
        if pool is not None:
            pool.shutdown()
    return worst


def _parse(verb: str, argv: list[str] | None) -> argparse.Namespace:
    """Parse ``[verb, *argv]`` with the console's own parser, so in-process callers
    (and the tests) exercise exactly the flags, help and errors users run. Imported
    at call time so ``import cli`` never loads the console entry point."""
    from reflect_mcp.__main__ import _build_top_parser  # noqa: PLC0415

    return _build_top_parser().parse_args([verb, *(sys.argv[1:] if argv is None else argv)])


def run_extract(argv: list[str] | None = None) -> int:
    """Parse args, run the pipeline, print JSON to stdout, return exit code."""
    return run_extract_from_args(_parse("extract", argv))


def run_extract_from_args(args: argparse.Namespace) -> int:
    """Run extract from a pre-parsed *args* namespace, return exit code."""
    if args.batch_concurrency is not None and not (args.batch or isinstance(args.file, list)):
        print("Error: --batch-concurrency requires --batch or several --file paths.", file=sys.stderr)
        return 2
    if isinstance(args.file, list) and (args.batch or any(p == "-" or not p.strip() for p in args.file)):
        print("Error: several --file paths take no --batch, no '-' and no blank path.", file=sys.stderr)
        return 2
    if args.batch or isinstance(args.file, list):  # several files: one batch row per file
        return _run_jsonl_batch(args)

    text = _read_text(args)
    if text is None:
        return 2
    return _run_single(args, text)


def _run_single(args: argparse.Namespace, text: str, data: "InvoiceData | None" = None) -> int:
    """Extract, or validate *data* when given: one exit contract for both verbs (0 ok, 1 review, 3 error)."""
    from reflect_mcp.pipeline import build_default_pipeline, salvage  # noqa: PLC0415

    try:
        pipeline_kwargs = _build_pipeline_kwargs(args)
        if data is not None:  # validate builds no Generator; extract kwargs stay as before
            pipeline_kwargs["generator_enabled"] = False
        pipeline = build_default_pipeline(**pipeline_kwargs)
        result = pipeline.extract(text) if data is None else pipeline.validate(text, data)
    except Exception as exc:  # noqa: BLE001 - a started run's error carries its ``trace_id``, a Critic one its ``data``
        print(_error_json(str(exc), salvage(exc)))
        return 3
    print(json.dumps(result.model_dump(), indent=2))
    return 0 if result.status == "ok" else 1


def _run_jsonl_batch(args: argparse.Namespace, validate: bool = False) -> int:
    """Batch mode for either verb at any concurrency, return the worst exit code.

    The pipeline is built eagerly in the main thread, before any line is read,
    so a provider/config failure yields one error envelope and exit 3 at every
    ``--batch-concurrency`` (and on empty input), never a traceback or exit 1.
    That one pipeline is shared by every worker, as the MCP server shares its
    per-role clients: the roles keep no per-call state, so ``-c N`` builds one
    provider client per role for the whole run instead of one per thread.
    """
    from reflect_mcp.pipeline import build_default_pipeline  # noqa: PLC0415

    paths = args.file if isinstance(args.file, list) else None  # several files: no stream to open
    rows = _data_rows(args.data) if paths and validate else None  # validate joins each path to its row
    if paths and validate and rows is None:
        return 2
    known = frozenset(paths or ())  # orphan row ids follow the paths, run as indices: a blank id is no blank line
    keys = [*(paths or ()), *(i for i in rows or {} if i not in known)]
    stream = [str(n) for n in range(len(keys))] or _read_input_stream(args)
    if stream is None:
        return 2

    try:
        try:
            pipeline_kwargs = _build_pipeline_kwargs(args)
            if validate:  # only validate adds the key, so extract kwargs stay as before
                pipeline_kwargs["generator_enabled"] = False
            pipeline = build_default_pipeline(**pipeline_kwargs)
        except Exception as exc:  # noqa: BLE001
            print(_error_json(str(exc)))
            return 3

        def process(raw_line: str) -> tuple[str, int]:
            return _file_row(pipeline, keys[int(raw_line)], rows, known) if paths else _process_one_line(pipeline, raw_line, validate)

        concurrency = args.batch_concurrency if args.batch_concurrency is not None else 1
        return _run_batch(stream, process, concurrency)
    finally:
        if paths is None:
            _close_input(stream)


def run_validate(argv: list[str] | None = None) -> int:
    """Parse args, validate pre-extracted data, print JSON to stdout, return exit code."""
    return run_validate_from_args(_parse("validate", argv))


def run_validate_from_args(args: argparse.Namespace) -> int:
    """Run validate from a pre-parsed *args* namespace, return exit code."""
    if args.batch_concurrency is not None and not (args.batch or isinstance(args.file, list)):
        print("Error: --batch-concurrency requires --batch or several --file paths.", file=sys.stderr)
        return 2
    if isinstance(args.file, list) and (args.batch or any(p == "-" or not p.strip() for p in args.file)):
        print("Error: several --file paths take no --batch, no '-' and no blank path.", file=sys.stderr)
        return 2
    if args.batch != (args.data is None):
        print("Error: validate needs exactly one of --data or --batch.", file=sys.stderr)
        return 2
    if args.batch or isinstance(args.file, list):  # several files: --data rows joined by "id"
        return _run_jsonl_batch(args, validate=True)
    text = _read_text(args)
    if text is None:
        return 2

    try:
        data_dict = json.loads(args.data)
    except (ValueError, RecursionError) as exc:  # JSONDecodeError, a >4300-digit int, or nesting past the stack
        print(f"Error: --data is not valid JSON: {exc}", file=sys.stderr)
        return 2

    from pydantic import ValidationError  # noqa: PLC0415

    from reflect_mcp.schema import InvoiceData  # noqa: PLC0415

    try:
        data = InvoiceData.model_validate(data_dict, context={"caller": True})
    except ValidationError as exc:
        print(f"Error: --data failed InvoiceData validation: {exc}", file=sys.stderr)
        return 2
    return _run_single(args, text, data)
