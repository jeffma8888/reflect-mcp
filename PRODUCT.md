# reflect-mcp — Product Roadmap

An MCP server for LLM tasks that check their own work before surfacing it.
Generator extracts typed data, a second-model Critic + deterministic heuristics
score every field, and a confidence-thresholded gate returns the result or
escalates a `needs_review` payload. Never a silent wrong answer.

**Target user:** Engineers wiring LLM extraction into real systems who need
verification as a first-class step, not a demo-time afterthought.

**Quality bar:** Offline-testable (no network/secrets in tests or `make eval`);
model calls behind one stubbable provider seam; Critic stays decorrelated;
heuristics only lower scores; every verification/gate change ships golden-set
coverage; `make eval` keeps its threshold exit. Python >=3.10, MCP-compliant
tool surface, small deps, MIT, publication-safe.

## Roadmap

| # | Feature | Value | Risk | Status |
|---|---------|-------|------|--------|
| 1 | CLI extract verb: pipe-friendly `reflect-mcp extract` (stdin/file → JSON stdout, exit codes) | High | Low | DONE (iter 01) |
| 2 | Structured error result (`status="error"`) instead of raw exceptions on pipeline failure | High | Low | DONE (iter 02) |
| 3 | Generator/Critic retry (configurable `max_retries`, fixed 0.5s delay) on JSON parse/schema failure | Med | Low | DONE (iter 19) |
| 4 | `make typecheck` target with mypy/pyright in strict mode over `src/` | Med | Low | QUEUED |
| 5 | Eval as a CLI verb: `reflect-mcp eval [--live] [--min-accuracy N]` | Med | Low | QUEUED |
| 6 | Configurable confidence thresholds via env vars / CLI flags | Med | Low | DONE (iter 17: CLI flags; iter 61: MCP env floor) |
| 7 | Schema extensibility: user-defined Pydantic models beyond InvoiceData | High | Med | QUEUED |
| 8 | Batch extraction: process multiple inputs in one invocation | Med | Med | DONE (iter 29) |
| 10 | Concurrent batch processing: `--batch-concurrency N` thread pool | Med | Low | DONE (iter 34) |
| 11 | Field-level provenance spans in ExtractionResult | High | Low | DONE (iter 35) |
| 12 | Export ProvenanceSpan + PEP 561 py.typed marker | Med | Low | DONE (iter 36) |
| 9 | Reuse SDK clients across calls within one pipeline instance (construction in `__init__`) | Med | Low | DONE (iter 03) |
| 13 | Top-level `--help` subcommand listing and `--version` flag | Med | Low | DONE (iter 37) |
| 14 | Collapse `_run_batch` serial path into `_process_one_line` | Low | Low | DONE (iter 38) |
| 15 | README "Use as a Python library" section + API-completeness drift test | Med | Low | DONE (iter 40) |
| 16 | Heuristic-only verification mode (`--heuristics-only` flag) | Med | Low | DONE (iter 41) |
| 17 | Short-circuit Critic when heuristics already doom all fields (iter-93 B2 `any`-doomed skip declined: drops secondary-field Critic flags) | Med | Low | DONE (iter 52) |
| 18 | Date-grounding heuristic: penalize an ISO-valid `invoice_date` absent from the source | High | Low | DONE (iter 53) |
| 19 | Gate honors Critic contract: `grounded:false` / missing verdict caps at 0.5; duplicates use min | High | Low | DONE (iter 54) |
| 20 | All-null extraction is `needs_review`; dropped unknown Generator keys surfaced in notes | Med | Low | QUEUED |
| 21 | trace_id unique per call and present on retry log events | Med | Low | DONE (iter 70) |
| 22 | MCP tools reach CLI parity: `heuristics_only` arg + `status:"error"` envelope, offline-tested | High | Low | DONE (iter 55) |
| 23 | One batch driver: build/threshold failure is a JSON envelope + exit 3 at any `--batch-concurrency` | High | Low | DONE (iter 57) |
| 24 | `validate` rejects unknown / empty `data` keys instead of verifying nothing and returning `ok` (iter-74 A2: `{"totl":999}` → `ok`, all-null; MCP `data` schema names no fields) | High | Low | DONE (iter 68: own envelope unwrapped; iter 79: unknown keys rejected, naming them; `{}` still QUEUED) |
| 25 | Batch output joinable: echo caller `id` + 1-based `line`; per-line empty-text pre-check | Med | Low | PARTIAL (iter 67: id echo; 1-based line QUEUED) |
| 26 | Drop the fixed 0.5s sleep before a parse/schema retry (pure latency; transport retries live in SDKs) | Med | Low | QUEUED |
| 27 | Locked per-role client memo on the MCP path (20 extracts 40 → 2 builds; closes iter-69 unlocked boto3 build race) | High | Low | DONE (iter 118) |
| 28 | Delete the `heuristics_enabled` knob (Critic-less + heuristics-off returns `ok` on fabricated data) | High | Low | DONE (iter 62) |
| 29 | README §3 demo is the real inv-004 replay output, pinned by a test that re-runs it | Med | Low | DONE (iter 58) |
| 30 | Retry carries the parse/schema error to the model instead of a byte-identical re-request | Med | Low | DONE (iter 106) |
| 31 | `make eval` measures the trust contract: catch rate, silent-wrong, false alarms; `--max-silent-wrong` exit | High | Low | DONE (iter 59) |
| 32 | Amount-role grounding: an amount found in the source but not the number it labels for that role is penalized | High | Low | DONE (iter 60) |
| 33 | Amount-role labels attributed per line (first label wins, skip `N%` rates): "Total tax"/"Net total" stop vouching for a wrong total | High | Low | QUEUED |
| 34 | MCP gate floor: `REFLECT_FIELD_THRESHOLD`/`REFLECT_OVERALL_THRESHOLD`; a tool arg can only raise the threshold | High | Low | DONE (iter 61) |
| 35 | MCP `heuristics_only` needs operator opt-in (`REFLECT_ALLOW_HEURISTICS_ONLY`) (its inv-007 motivation closed by #41) | Med | Low | QUEUED |
| 36 | One CLI argparse tree: `cli.run_extract`/`run_validate` parse via `__main__._build_top_parser`; cli.py's duplicate parser builders deleted (375→306; iter-81 A1 flipped #36's direction) | Med | Low | DONE (iter 81) |
| 37 | `validate --batch`: verify a `{text, data}` JSONL corpus in one process (≈129 ms/doc → <1 ms/doc heuristics-only) | High | Low | DONE (iter 64) |
| 38 | Heuristics-only `ok` says no Critic ran (notes) and logs `critic.skipped` (reason), not a fabricated `critique.done` | High | Low | DONE (iter 65) |
| 40 | `needs_review` flagged fields carry deterministic `suggestions` (source-labelled value + span; iter-107 B1 proto with omit-None serializer: 17 red, golden digest pins + base-heuristics swaps) | Med | Med | QUEUED |
| 41 | Party-role grounding: a `vendor_name` found only on "Bill to"/"Ship to"/"Sold to"/"Deliver to" lines is penalized (0.3) | High | Low | DONE (iter 66) |
| 42 | Date-role grounding: an `invoice_date` the source shows only on a "Due"/"Ship date" line is penalized | Med | Low | DONE (iter 71) |
| 43 | `make eval` adds a heuristics-only (Critic-off) trust readout line: catch / silent-wrong / false alarms | Med | Low | QUEUED |
| 44 | Party-role check runs on normalized grounding too: NBSP/tab/double-space/CR "Bill to" buyer is no silent `ok` (iter-85 A2: 10/10 bypass over 5 whitespace kinds × 2 role checks; ~8 lines, 0 test edits; needs golden row) | High | Low | NEXT |
| 45 | `--batch \| head -1` keeps the 0/1/2/3 contract: worst code of rows produced, no traceback, input stops (was exit 120) | Med | Low | DONE (iter 78) |
| 46 | `--batch` tolerates a UTF-8 BOM and skips whitespace-only lines (today error rows + exit 3; iter-96 B3: 1 src line, cli.py stays 306, 4 reds = one iter67 tuple) | Med | Low | DONE (iter 96) |
| 47 | `--batch --summary PATH` writes `{lines, ok, needs_review, error, flagged_fields, exit}` for CI gates | Med | Low | QUEUED |
| 48 | Result carries `critic_ran: bool` so a consumer can require a Critic-verified `ok` (2 src lines, 30-pin digest migration) | Med | Med | QUEUED |
| 49 | MCP tools run on a worker thread (`async` + `asyncio.to_thread`): parallel agent calls overlap (4 calls 1.67s → 0.42s) | High | Low | DONE (iter 69) |
| 50 | Pin `mcp>=1.x,<2` and raise the floor to a version that imports on Python 3.13 (mcp 2.x / 1.10.1 break server.py) | Med | Low | PARTIAL (iter 73: `mcp>=1.28,<2`; lower measured floor QUEUED) |
| 51 | `validate` verb: verify-only mode on caller-supplied data (record backfilled iter 70) | High | Low | DONE (iter 18) |
| 52 | Golden row inv-009 (due date as invoice date; pre-iter-71 heuristics silent-wrong 1) + pin paydown: HEAD-identity pins read a frozen inv-001..008 subset (`tests/_golden.py`) | High | Low | DONE (iter 72) |
| 53 | Identifier-role grounding: an `invoice_number` seen only on a PO/order/customer/account line is penalized (0.3) when an invoice-number label exists; golden row inv-010 | Med | Low | DONE (iter 77) |
| 54 | Token-boundary grounding for `invoice_number`/`currency`: "INV-100" in "INV-1001", "US" in "USD" stop grounding (iter-72 B2: 4/4 silent ok; ~15 lines) | High | Low | QUEUED |
| 55 | Date-role label is colon-scoped: "Ship to: … Invoice date: X" stops false-alarming (iter-72 B3: 4/4 fixed, 6/6 catches kept; REV iter71 digit-split loses 2) | Med | Low | QUEUED |
| 56 | Currency grounded by unambiguous symbol on a labelled amount ("€"→EUR, "£"→GBP; never "$") (iter-72 A2: removes a measured false alarm) | Med | Low | QUEUED |
| 57 | MCP tools publish a typed outputSchema (`status` enum required) + `structuredContent`; `status:"error"` sets `isError` (iter-73 B1) | High | Low | DONE (iter 73) |
| 58 | MCP threshold args default to `null`: inputSchema stops advertising 0.7/0.75; an omitted arg never gets a "raised from" note (iter-74 A1) | High | Low | DONE (iter 74) |
| 59 | One autouse conftest floor reset: suite green with `REFLECT_*_THRESHOLD` exported (HEAD: 10 fail; tests only; iter-102 B3; proto 2268 passed) | Med | Low | DONE (iter 102) |
| 60 | `validate --batch` grades rows carrying `expected` (caught/silent-wrong/false alarms) + `--max-silent-wrong` exit; grader moves to `grading.py` (iter-74 A3) | High | Med | QUEUED |
| 61 | One single-document CLI tail: `run_extract/validate_from_args` share `_run_verb` (−18 cli.py lines, 18-probe byte-identical; iter-75 A1; repays #62's budget) | Med | Low | QUEUED |
| 62 | Concurrent `--batch` streams via a bounded 2N window (row 1 after 2N pulls, not EOF; 88.9→0.2 MB on 50k lines; iter-75 B1) | High | Low | DONE (iter 75) |
| 63 | `--batch` flushes each row so a piped consumer sees it immediately (stdout is block-buffered on pipes; iter 87 reverted at PRESHIP by iter-86's open-ended diff pin, re-landed with the fixed-range defuse) | Med | Low | DONE (iter 88) |
| 64 | Critic emits `rationale` only for doubted fields (30% of critic_raw bytes are discarded on `ok`; iter-75 B3; needs live evidence) | Low | Med | QUEUED |
| 65 | `ok` notes name heuristic-penalized fields that cleared a lowered threshold; all-null `ok` says nothing was verified (iter-76 B1) | High | Low | DONE (iter 76) |
| 66 | CI: `.github/workflows/ci.yml` runs `uv run pytest` + `make eval` on Python 3.10 (floor) and 3.13; iter73 import sweep stops leaking package attrs (3.10: 47 red → 0) | High | Low | DONE (iter 80) |
| 67 | Month/amount-label regexes get first-letter lookaheads + unique 3-letter month prefixes: `_MONTH_FIRST_RE` 3.9× faster, `run_heuristics` −36% on 297 KB, reports byte-identical (iter-82 A1) | Med | Low | DONE (iter 82) |
| 68 | Currency-code shape check: a `currency` not matching `[A-Z]{3}` (`$`, `US Dollars`, `usd`) gets factor 0.2, not a silent grounded ok; golden inv-011 (iter-83 B1) | High | Low | DONE (iter 83) |
| 69 | `.env.example` lists every `REFLECT_*` var src reads (missing both iter-61 floor vars) + two-way src↔template test (iter-83 A1) | Med | Low | QUEUED |
| 72 | MCP `initialize` reports reflect-mcp's own `serverInfo.version` (was the mcp SDK's 1.28.1); `__version__`↔pyproject pin (iter-85 B1) | Med | Low | DONE (iter 85) |
| 73 | One parse-and-retry loop: Generator + Critic share `parsing.complete_parsed` and one `_RETRY_DELAY_SECONDS`; retries/logs/errors identical, eval byte-identical (iter-86 B1; makes #26/#30 one-place) | Med | Low | DONE (iter 86) |
| 74 | MCP hosts see tool `title` + `annotations` (readOnly, non-destructive, idempotent, openWorld) and a server `instructions` naming the `needs_review`/`flagged_fields` contract (iter-86 A1, iter-91 B1) | High | Low | DONE (iter 91) |
| 75 | One role-penalty rule: party/identifier/date checks share `_penalize_if_only`; `_contains_ci` folds into `_find_text_span` (iter-87 A1; 2236-row differential byte-identical) | Med | Low | QUEUED |
| 76 | One source-size budget test (`cli.py <= 306`, `gate.py <= 185`) replaces 9 scattered line-count pins + 4 test-about-test pins (iter-87 A2) | Low | Low | QUEUED |
| 77 | No-Critic results stop calling the placeholder `overall_confidence: 1.0` "the critic's": heuristics-only and `all_fields_doomed` docs say it is a placeholder and `--overall-threshold` is inert there (iter-88 B1; re-hash the iter-69 extract-docstring sha pin; #48 is the behavior fix) | High | Low | QUEUED |
| 78 | Omission detection for `subtotal`/`tax`: an explicit null the source labels is flagged (#39 follow-up; measured 29 red for all amounts vs 13 total-only) | Med | Med | QUEUED |
| 79 | Suite-wide AST guard: no test passes `HEAD`/`@` as a git archive/diff/show rev or runs a single-rev `git diff` (iter-90 B2: red on both iter-87/89 bombs, 0 hits on 65 modules; iter 90 shipped it over a frozen 12-module list -- remainder: glob `tests/test_*.py`, iter-91 A3 red on both bombs) | Med | Low | QUEUED |
| 80 | One provider-SDK import guard: `_require(module, provider, extra)` replaces 3 copied try-import blocks; `build_client` dispatches via a `_CLIENTS` dict keyed like `_DEFAULTS` (iter-92 B3; 0 red, providers.py 140→131) | Med | Low | DONE (iter 92) |
| 81 | MCP `validate.data` inputSchema names the 7 InvoiceData fields (stored-envelope `oneOf` branch left out of scope) instead of `additionalProperties: true` (iter-92 A1; 1 iter-85 digest re-hash) | High | Low | DONE (iter 115) |
| 82 | MCP tool arguments publish `description`s; thresholds advertise `minimum 0`/`maximum 1` via `json_schema_extra` (not `ge`/`le`) (iter-92 A3; pairs with #81) | Med | Low | QUEUED |
| 83 | One single-document CLI tail: `extract`/`validate` share `_run_verb` (cli.py 306→279; 2 pin literals: iter68 `HEAD_CLI_LINES`, iter79 `== N`) (iter-92 B1) | Med | Med | QUEUED |
| 84 | One "Critic didn't speak" branch in `_verify`: one `_neutral_critique` site, `skip_reason` picked once (iter-92 B2; 0 red) | Low | Low | DONE (iter 129) |
| 85 | Heuristics stop re-scanning: first-match date span, date-role pass skips lines without the target year, lazy whitespace fold (iter-93 B1 narrowed; byte-identical, same-year doc −8%, other-year −42%) | Med | Low | DONE (iter 93) |
| 86 | One MCP tool tail: `extract_tool`/`validate_tool` share `_run_tool`; `_build_pipeline` deleted (iter-93 A1; 0 red) | Med | Low | QUEUED |
| 87 | One wrong-role-lines predicate `_only_on` shared by party- and identifier-role checks (iter-93 A3; 0 red, heuristics −3 lines) | Low | Low | QUEUED |
| 88 | `--batch` default concurrency 4 when a model is configured (heuristics-only stays 1) (iter-93 B3 variant; 8 serial pins; 429 risk) | Med | Med | QUEUED |
| 89 | README §2/§5 name the omitted-total check; one test pins every `heuristics.__doc__` check to all three README lists (iter-94 B1) | Med | Low | DONE (iter 94) |
| 90 | Rationale only for doubted fields: Critic output −28% on replay, gate decisions unchanged (iter-94 A1; = #64; live effect unprovable offline) | Med | Med | QUEUED |
| 91 | Role checks compile each value's pattern once (`_lines_containing`): golden −19..28%, byte-identical (iter-94 A2; 0 red) | Low | Low | QUEUED |
| 92 | Coverage badge enforced: `fail_under = 90`, stale server/providers `omit` retired (iter-94 B2; 97% either way) | Low | Low | QUEUED |
| 93 | README layout + §7 name `tools.py` and `py.typed`, two-way pinned to `src/reflect_mcp/` (iter-94 B3; 0 red) | Low | Low | QUEUED |
| 94 | README §10 says logs go to stderr and lists all 10 `stage` events, AST-pinned two-way to src (iter-95 A2; 8/10 undocumented) | Med | Low | QUEUED |
| 95 | Prompt key lists pinned to `EXTRACTION_FIELDS` / `CritiqueResult`+`FieldVerdict`; "versioned" prose made true (iter-95 A3; green on HEAD) | Med | Low | QUEUED |
| 96 | Literal currency grounding is a case-insensitive substring: `Euro Parts` grounds EUR, `USDollars` grounds USD; word-bound it (iter-95 PM probe) | Med | Low | QUEUED |
| 98 | `extract`/`validate --help` epilog states exit codes 0/1/2/3 and the batch line rules, pinned to README §5 (iter-97 B3; not prototyped) | Med | Low | QUEUED |
| 99 | Quality command prints its pass count: drop `-q` from pytest `addopts` (`uv run pytest -q` runs at `-qq` today) (iter-97 A3) | Low | Low | QUEUED |
| 100 | `InvoiceData` keeps one `wrap` model validator: envelope unwrap + unknown-key check merged (iter-98 B1; 0 red, schema.py −11, 12k-row differential identical) | Low | Low | QUEUED |
| 101 | Delete `heuristics._contains_ci`; role checks ground via `_find_text_span` so #54/#96 edit one rule (iter-98 B3; 0 red) | Low | Low | QUEUED |
| 102 | `import reflect_mcp` is lazy (PEP 562 `__getattr__` + `TYPE_CHECKING` imports): `--version`/`--help`/`--mcp-config` skip pydantic, ~84→24 ms (iter-100 A3; 0 red) | Med | Low | DONE (iter 100) |
| 103 | `REFLECT_*` census pin: `.env.example`, README and `_ECHO_VARS` cover every var src reads; README §5 names `--mcp-config` (iter-100 B1+B2; proto 0 red) | Med | Low | QUEUED |
| 104 | Heuristics-only rows log 3 records, not 4: `validate.start` folds into `heuristics.done` (stderr −21%/row; 2 iter-65 pins) (iter-100 A1 narrow) | Low | Low | QUEUED |
| 105 | Tax-rate reconciliation: one stated `Tax/VAT/GST N%` must explain the extracted tax (subtotal, total−tax or tax-inclusive base), else tax ×0.3; golden-derived coverage, eval byte-identical (iter-101 B3) | High | Low | DONE (iter 101) |
| 106 | Contributor on-ramp: README §9 leads with CI's `uv sync`/`uv run pytest`; Makefile header matches recipes (`make install` exits 127 on a uv venv) (iter-101 A1; 0 red) | Med | Low | QUEUED |
| 107 | Decimal-comma amounts: `1.234,03` grounds 1234.03 and a wrong `1.234` stops being a silent ok; ambiguous `1,234` keeps both readings (iter-102 A1) | High | Med | DONE (iter 113) |
| 108 | Tax-rate bridge hardening: same-line non-tax `%` (`disc 10%`, `5% off`) stops false-alarming; plural `Taxes` caught (iter-102 B1; proto 0 red) | Med | Low | QUEUED |
| 109 | Currency-role grounding: one ISO code on the labelled total line must match `currency` (iter-102 A3) | Med | Low | QUEUED |
| 110 | Document-level date order: a numeric date read in the order another date rules out is penalized (iter-102 A2) | Med | Med | DONE (iter 131) |
| 111 | A JSON boolean is not an amount: `subtotal`/`tax`/`total` reject `true`/`false` (was silently 1.0/0.0 → `ok` 1.0); golden-derived coverage, eval identical (iter-103 A1; 0 red) | High | Low | DONE (iter 103) |
| 112 | Unreadable `--file` (dir / no perm / non-UTF-8) exits 2 with one `Error:` line, not a traceback rc 1 (= needs_review); 0-net-line cli.py shape (iter-103 A2; proto 0 red) | Med | Low | DONE (iter 132) |
| 113 | `--batch` row with non-string `text` gets `"text" must be a string`, not a Python `len()` message; fold into existing guard (iter-103 A3) | Low | Low | QUEUED |
| 114 | `--mcp-config` warns on stderr when `[server]` or the provider SDK is missing in this interpreter (iter-103 B1; 3 stderr pins) | Med | Low | QUEUED |
| 115 | `reflect-mcp --output-schema` prints the result-row JSON Schema for CLI/CI consumers, aligned to MCP outputSchema (iter-103 B2; 2 help pins) | Med | Low | QUEUED |
| 116 | Critic reply boundary: a JSON boolean `confidence`/`overall_confidence` is rejected (was 1.0 → silent `ok`), retried with feedback; numbers/numeric strings unchanged; golden-derived coverage (iter-109 A1; proto 0 red) | High | Low | DONE (iter 109) |
| 117 | `--file -` reads stdin (POSIX convention) for extract/validate/--batch; literal `-` file via `./-`; help text byte-stable (iter-104 A2; proto 0 red) | Med | Low | DONE (iter 104) |
| 118 | README §6 library on-ramp: offline `build_default_pipeline(generator_enabled=False, critic_enabled=False).validate(...)` snippet, exec'd by a test (iter-104 A1; proto 0 red) | Med | Low | QUEUED |
| 119 | Amount fields reject non-finite JSON (`NaN`/`Infinity`/`1e400`) at the schema boundary so no output prints non-RFC JSON (iter-103 review follow-up) | Med | Low | DONE (iter 114) |
| 120 | Brace-preamble reply recovery: a stray `{field: value}` before valid JSON parses on call 1 via a top-level segment walk (no nested fragment on truncation); saves 2 paid calls + row (iter-105 B1) | High | Low | DONE (iter 105) |
| 121 | MCP tool description: `overall_confidence` is a synthetic 1.0 (not a judgement) when no Critic ran; drift test vs payload (iter-106 B1) | Med | Low | DONE (iter 112) |
| 122 | README §6 library error contract: `max_retries` default, GeneratorError/CriticError after N+1 calls, provider errors propagate unwrapped + unretried; executed by a test (iter-107 A1; proto 0 red) | High | Low | DONE (iter 107) |
| 123 | README §7 model-call budget per verb (extract 2-4, validate 1-2, heuristics-only 1-2/0; 0.5 s per retry), recomputed by a call-counting test (iter-107 A2; proto 0 red) | Med | Low | QUEUED |
| 124 | MCP `validate` description names the 7 `data` fields + unknown-key/bool-amount rejection; AST drift test (iter-107 A3; 1 sha pin) | Med | Low | QUEUED |
| 125 | `validate --data -` reads the fields/stored envelope from stdin so `extract \| validate --file DOC --data -` pipes; `--batch` never reads it; help byte-stable (iter-110 A1; 0 red) | Med | Low | DONE (iter 110) |
| 126 | schema.py: one `_not_bool` BeforeValidator on `Annotated` amount/grade aliases replaces 4 bool-reject hooks; shas unchanged (iter-110 B1; net −17, 0 red) | Low | Low | QUEUED |
| 127 | heuristics.py: drop unreachable `except ValueError`; init `provenance[field] = []` once per committed field (iter-110 B2; net −6, 0 red) | Low | Low | DONE (iter 141) |
| 128 | A Critic failure keeps the paid extraction: `CriticError.data` + error-envelope `data` (MCP/CLI/batch), re-verify via `validate --data -` with 0 Generator calls (iter-111 B2; proto 0 red) | High | Low | DONE (iter 111) |
| 129 | Critic reply `null` for `rationale`/`summary`/`field_verdicts` (+ maybe `grounded`) maps to the conservative default instead of a paid retry + lost row (iter-111 B1; proto 0 red; iter-136 A1 narrowed to the two prose fields, 0 red) | Med | Low | QUEUED |
| 130 | gate.decide composes a flagged `reason` from one ordered tuple of sources; gate.py off its 185-line wall (iter-111 A3; net −6, 0 red) | Low | Low | QUEUED |
| 131 | Retry reason names every rejected field via `errors(include_url=False)` one-liners under the 300-char cap (iter-111 B3; 3 iter-106 pins re-spec) | Med | Low | QUEUED |
| 132 | MCP `instructions` + `extract` description stop saying error = nothing extracted: error `data` is unverified, pass it to `validate`; payload-tied drift test (iter-112 B1; 3 pins) | High | Low | DONE (iter 112) |
| 133 | README §5 exit-code line: out-of-range `--field-threshold` is exit 3 (built at pipeline build), executed by a test (iter-112 B2; 0 red) | Low | Low | QUEUED |
| 134 | A >4300-digit JSON int is `invalid JSON` (exit 2 / error row / paid retry), not a bare ValueError killing `--batch` with exit 1: `except ValueError` ×4 (iter-115 A1; 0 red) | Med | Low | DONE (CLI iter 132; model retry + RecursionError iter 138) |
| 135 | Undecodable input bytes no longer lose a whole `--batch` or depend on locale: UTF-8 `errors="replace"` on `--file` + stdin (iter-115 A2; policy: replace vs error-row) | Med | Low | DONE (iter 139; policy: strict exit 2) |
| 136 | Test suite carries no machine paths: iter-37/41 CLI subprocess tests drop the hard-coded `cwd`/`env`; a guard scans every `src`/`tests` `.py` (iter-116 B3; 0 red, no src diff) | High | Low | DONE (iter 116) |
| 138 | Delete the fixed-SHA "red at base" history tests (70 tests, 13 files, ~20 s/run) and CI `fetch-depth: 0`; convert preservation checks (iter79) to golden pins first (iter-117 A2) | Med | Med | QUEUED |
| 139 | Retire the machine-path guard's `EXEMPT`: concatenate test_iter80's fragments, drop its hard-coded owner token (remote-derived check generalises it) (iter-117 A1; 2 exemption pins) | Med | Low | QUEUED |
| 140 | tools/list drops 40 auto pydantic schema `title`s (7454→6486 B per session; property named `title` survives) (iter-117 B2; 6 digest pins) | Low | Low | QUEUED |
| 141 | README §9 names the suite-wide autouse conftest fixtures + `real_retry_delay` opt-out, AST-pinned to conftest (iter-118 B1; 0 red) | Low | Low | QUEUED |
| 142 | Credit notes verify: an amount's sign must match the source (`-120.00`, `−`, `(120.00)`, `-$`), so a dropped minus is flagged and a correct negative passes; derived golden coverage (iter-119 B1; 0 red, eval unchanged) | High | Low | DONE (iter 119) |
| 143 | README §5/§10 + `cli._line_processor` docstring state the real client-lifetime rule (CLI per-thread vs MCP locked per-role memo) after iter 118; drift test (iter-119 A1; 0 pins) | Med | Low | DONE (iter 124, folded into #160) |
| 144 | PRODUCT.md status hygiene: #44 NEXT is already closed on HEAD (3/3 caught); ledger iters 15/16/63/79 lack a DONE row (iter-119 A3) | Low | Low | QUEUED |
| 145 | Invoices with shipping/freight/fee/discount lines verify: arithmetic also accepts subtotal+tax+labelled adjustments (whole-word labels; either reading); derived golden coverage (iter-120 A1; 0 red, eval unchanged) | High | Low | DONE (iter 120) |
| 146 | CLI exit contract: a crash never exits 1 (= needs_review): >4300-digit int is invalid JSON (#134), unreadable `--file` exits 2 (#112), `_exit_with_verb` backstop exits 3 (iter-120 B1-B3; src +10/−5, 0 red) | Med | Low | input half DONE (iter 132; deep-JSON RecursionError iter 138); backstop-3 QUEUED |
| 147 | Residual credit-note sign forms: trailing `-`, ` CR`, U+2013/U+2012/fullwidth dashes, `-USD 120.00`; fold in `_sign` `(?<!\w)` NIT (iter-120 A2; 9 forms, 18 wrong outcomes) | Med | Med | QUEUED |
| 148 | `Amount due: 0.00` stops vouching for a paid invoice's grand total when a `Total` label exists (iter-120 A3; 2/2 silent ok) | Med | Med | QUEUED |
| 150 | Adjustment reader hardening: line-scoped, skips subtotal/total role lines, last money token after label, so `Discount 15%: -18.00`, `Freight 12 kg`, `Total incl. shipping` stop false-alarming (iter-121 A1; 8/10 layouts, proto 0 red) | High | Low | QUEUED |
| 151 | Golden-row pin paydown: test_iter119 module-level `== 13` collection abort + live-count/91.2% literal pins → `tests/_golden.py` derived constants; ship a real adjustment row inv-014 (iter-121 A2/A3; 47 reds today) | Med | Med | QUEUED |
| 152 | `--mcp-config` under bedrock echoes `AWS_REGION`/`AWS_PROFILE` when set (never key/secret/token); bundle with #114 (iter-121 B2; 2 src lines, 0 red) | Low | Low | QUEUED |
| 154 | Terminal `pipeline.error` log record (trace_id, error_type, failed_stage; never `str(exc)`) so a log consumer sees how every failed run ended (iter-122 A2; 3 src lines, 0 red) | Med | Low | QUEUED |
| 155 | `pipeline.extract`: merge the two back-to-back `try/except: _tag; raise` blocks into one (net −4 lines; tags a `generate.done` log failure too); land before/with #154 (iter-122 B2; 0 red) | Low | Low | QUEUED |
| 156 | Re-verify lineage: `validate` of a stored envelope logs its str `trace_id` as `source_trace_id` on `validate.start` (CLI single/batch, MCP); keep cli.py at 306 lines (iter-122 A3) | Med | Low | QUEUED |
| 158 | Opt-in `--fast-review`: skip the paid Critic once one committed field is already heuristics-doomed (7/13 golden rows; 26 → 19 calls); needs a golden row where only the Critic flags a 2nd wrong field (iter-123 B2; trust-sensitive) | Med | Med | QUEUED |
| 159 | Critic prompt's candidate-extraction block as compact JSON (`separators=(",", ":")`, −0.9% Critic input bytes; 2 prompt-rebuild test helpers change) (iter-123 B3) | Low | Low | QUEUED |
| 161 | Generator near-miss amount `"1,234.50"`/`"$1,234.50"` coerced on call 1 instead of a paid retry + 0.5 s (amount half only; int `invoice_number` waits for #54 token grounding) (iter-124 A1) | Med | Low | DONE (iter 130) |
| 162 | `--batch` reuses the verification of an exact-duplicate line (64 → 2 calls for 32 copies); errors never memoised, fresh trace_id + reuse note, opt-out flag (iter-124 A3) | Med | Med | QUEUED |
| 163 | Flag `reason`s stop saying "not found in source text" for a sign/decimal-comma miss whose digits are present, and the arithmetic reason names tried adjustments; module docstring catalogue updated (iter-124 B1; append-only) | Med | Low | QUEUED |
| 164 | MCP tool descriptions + `ToolResult.__doc__` name the `trace_id` key on errors from a started run (iter-121 drift; iter-124 B2; ~0 red) | Low | Low | QUEUED |
| 166 | Critic/Generator prompts match shipped rules: arithmetic counts labelled shipping/fee/discount, credit notes keep the minus; drift test ties `_ADJUSTMENT_LABELS` to critic.txt (iter-125 A1; 0 red, paid-behaviour change) | Med | Low | QUEUED |
| 167 | Conflicting labels: the same role label (e.g. `Total` twice, a CORRECTED block) with ≥2 distinct values flags that field; abstain on 0.00/amount-due/excl-incl (iter-125 B1; 2/2 silent ok) | Med | Med | QUEUED |
| 168 | MCP `review_extraction` prompt renders a needs_review payload as a human checklist, ending in a `validate` call; `hasattr(mcp, "prompt")` guard for 6 stub modules (iter-125 B3) | Med | Low | QUEUED |
| 169 | `ReflectivePipeline`/`LLMClient` docstrings + README §6 state the shared-across-threads contract; concurrent-run test asserts no instance writes (iter-125 A3; 0 red) | Low | Low | QUEUED |
| 170 | Makefile header stops claiming uv use (no recipe calls uv; `make install` fails in a uv venv); README §9 names `uv sync`/`uv run pytest -q` (iter-125 A2; re-pitch of iter-119 A2) | Low | Low | QUEUED |
| 171 | French/German amount labels (`Total HT`/`Sous-total`/`TVA`/`Total TTC`, `Nettobetrag`/`MwSt`/`USt`/`Gesamtbetrag`) feed amount-role, tax-rate + omitted-total checks; `Total HT` never vouches for the total (iter-126 A1) | High | Low | DONE (iter 126) |
| 172 | Injection-only evidence: a field grounded only on a line addressed to the model ("ignore previous instructions", "note to the AI") is penalized; abstains if the value appears elsewhere (iter-126 A2; unprototyped) | Med | Med | QUEUED |
| 173 | Explicit null `invoice_number` beside exactly one line-initial invoice-number label is an omission (reuses iter-125 reader; land after #174) (iter-126 A3) | Med | Low | QUEUED |
| 174 | Doc-count regex hardening: `Invoice 1 of 2`/`INVOICE 1/2`, dated `Invoice 2024-03-15`, `Invoice2go`/`Invoice note5` stop counting as 2nd invoice (iter-126 B1; 8/8 false needs_review) | Med | Low | QUEUED |
| 176 | Decimal tax rate (`Sales Tax 8.25%: 16.50`) stops being read as the tax amount; rate-annotated tax lines abstain (iter-127 A1; 1/1 false needs_review with false reason) | Med | Low | QUEUED |
| 177 | Net-total veto widens to `Total (HT)`/`Total HTVA`/`Total hors taxes`/`Total net(to)` (iter-127 A2; 5/5 silent ok on partial extraction); sibling: `Net à payer` read as subtotal | Med | Low | QUEUED |
| 178 | CLI defaults to `REFLECT_FIELD/OVERALL_THRESHOLD` floor so CI pre-screen matches the MCP server; flags stay authoritative; reverses README §7 note (iter-127 B3) | Med | Low | QUEUED |
| 179 | `--file` opens with the stdin error policy so a non-UTF-8 line is one error row, not a traceback losing the batch (iter-127 A3, re-pitch of iter-126 B3; cli.py pins: edit in place) | Low | Low | QUEUED |
| 181 | `--mcp-config` exits 2 on a `REFLECT_FIELD/OVERALL_THRESHOLD` outside [0, 1] / nan / non-number (pasted server errors every call); parity test vs `tools._env_floor` (iter-128 A2; 0 red stacked) | Med | Low | QUEUED |
| 182 | `--mcp-config --mcp-host vscode` prints the `.vscode/mcp.json` `servers` shape; README names hosts the default block fits (iter-128 A3; 4 `--help` byte pins; host schema unverified offline) | Med | Med | QUEUED |
| 183 | One eval-contract test replaces the 16 `make eval` subprocess + 7 README-block re-pins, so a golden row stops costing 53 reds (iter-128 B2; golden set frozen since iter 90) | Med | Med | QUEUED |
| 184 | cli.py `extract`/`validate` share `_read_source` + `_run_single` (one 0/1/3 exit mapping), cli.py 279→272 (iter-129 A2; 8 reds = one line-count literal in 7 files) | Low | Low | QUEUED |
| 185 | `--mcp-config` refuses any `?` by the same substring rule as `#`/`;`, closing the iter-128 empty-`?` NIT (iter-129 A3; 2 of 16 edges move) | Low | Low | QUEUED |
| 186 | Read-only nested-clone tests share one session-scoped committed clone/export; mutators keep private copies (iter-129 B1; ~96→~85 s target, unprototyped) | Med | Med | QUEUED |
| 187 | Live `--batch` default concurrency min(4, rows) when a model runs; heuristics-only stays 1 (iter-129 B2; moves an operator rate-limit default) | Med | Med | QUEUED |
| 188 | `heuristics.__doc__` + README §2/§5/§7 name the document-count (iter 125) and date-order (iter 131) checks; `_check_*` census guard (iter-136 B1; 5 intended reds) | Med | Low | DONE (iter 136) |
| 189 | MCP `_INSTRUCTIONS` says a 'more than one document' reason means split and re-extract each invoice (iter-130 B3; 587/600 chars, 1 sha re-pin) | Low | Low | QUEUED |
| 190 | README §6/§7 list the amount forms the Generator coerces on call 1 vs those that still retry (`$-1,234.50` vs `-$1,234.50`); a test executes the README lists (iter-131 A1; 0 src) | Low | Low | QUEUED |
| 191 | `--batch` notes a row whose (vendor_name, normalised invoice_number) repeats an earlier row: possible double payment (iter-131 B2; vision fit unsettled, cli.py line pins) | Med | Med | QUEUED |
| 192 | Two-digit-year and dash numeric dates (`15/03/24`, `15-03-2024`) ground `invoice_date` + feed role/order checks; was a false 'not found' (iter-137 B2) | Med | Low | DONE (iter 137) |
| 193 | Library `pipeline.validate(text, data)` takes a dict / stored envelope under the CLI/MCP unknown-key rule: typo raises, no AttributeError (iter-133 B1; 1 pin re-pin, eval identical) | High | Low | DONE (iter 133) |
| 194 | `validate --data -` with a non-UTF-8 stdin byte exits 2 + one `Error:` line under a strict locale, dropping the README caveat (iter-133 A1; tail of #146) | Low | Low | DONE (iter 139) |
| 195 | `--mcp-config` refuses (exit 2) a `REFLECT_*_THRESHOLD` env value the printed server rejects on every call; reuse `tools._env_floor` (iter-133 A2) | Med | Low | QUEUED |
| 196 | Critic reply grading unknown field names / wrong top-level key is retried with the error, not 1-call "no verdict" for all (iter-133 A3; retry-vs-error trade-off) | Med | Med | QUEUED |
| 197 | Public provider seam: `LLMClient` + `ScriptedLLMClient` in `reflect_mcp.__all__`, README "bring your own client" snippet exec'd by a test (iter-133 B2; 4 `__all__` pins) | Med | Low | QUEUED |
| 198 | README §6 Logging: attach a handler to the `reflect_mcp` logger before the first run to receive trace-joined records; test executes it (iter-133 B3; 0 src) | Low | Low | QUEUED |
| 199 | One `_date_tokens` scan replaces `_find_date_span` + the order check's copy (iter-134 B2; −5 lines) | Low | Low | DONE (iter 134) |
| 200 | `pipeline.validate(text, result)` takes an in-memory `ExtractionResult` (iter-134 A1) | Med | Low | QUEUED |
| 201 | Host root logging gets pipeline records, not stray stderr JSON (iter-134 A2) | Med | Med | QUEUED |
| 202 | Unknown-key refusal covers any `Mapping`, e.g. `MappingProxyType` (iter-134 A3) | Med | Low | QUEUED |
| 203 | `--batch` validate delegates the caller-key check to `pipeline.validate` (iter-134 B1) | Low | Low | QUEUED |
| 204 | Generator reads sign-first amounts `-$108.00`/`-€1,234.50`/`-USD 108.00` on call 1, no paid retry (iter-135 B1; #161 tail) | Med | Low | DONE (iter 135) |
| 205 | schema.py: one bool-refusing `_Grade` type replaces 2 Critic validators (iter-135 A1; −8) | Low | Low | QUEUED |
| 206 | `_check_date` scans the doc once for role+order (iter-135 B2; −20% heuristics CPU) | Low | Low | QUEUED |
| 207 | Generator amount placeholder `""`/`N/A`/`null`/`-` read as null on call 1; needs a subtotal/tax omission check first (silent ok) (iter-136 A2) | Low | Med | QUEUED |
| 208 | README §5/§7 list which amount strings `extract` coerces on call 1 vs retries; `validate` stays strict; test executes each form (iter-136 B2; after #207) | Med | Low | QUEUED |
| 209 | README §6 offline-testing snippet: `reflect_mcp.scripted.ScriptedLLMClient` + manual pipeline, exec'd by a test (iter-136 B3; 0 red) | Low | Low | QUEUED |
| 210 | README §7/§10 null contract names both null-flag exceptions (`total`, `invoice_number`); census guard (iter-137 A1) | Med | Low | QUEUED |
| 211 | Critic provider error (timeout/429/5xx) keeps the paid Generator extraction as envelope `data` (iter-139 A1) | Med | Med | QUEUED |
| 212 | Malformed Bedrock response body raises one clear provider error, not `AttributeError`/`TypeError` (iter-139 A3) | Low | Low | QUEUED |
| 213 | Generator reply wrapped in one non-field key (`{"invoice": {...}}`) is read as its inner object, not an all-null `ok` after 2 paid calls (iter-142 A2; 13/13 golden) | High | Low | DONE (iter 142) |
| 214 | Critic `field_verdicts` keyed by field name read on call 1; non-empty, keys from field list only (iter-142 A1; −1 paid call) | Med | Low | QUEUED |
| 215 | Explicit null `invoice_date` beside an invoice-date label (`Invoice date:`/`Date:`/`Dated`/`Issued`) is flagged as an omission, like `total` (iter-143 B2; 6/6 silent `ok` on HEAD) | High | Low | DONE (iter 143) |
| 216 | Month-name dates with separator/ordinal/abbrev dot (`15-Mar-2024`, `March 15th, 2024`) ground `invoice_date`; keep `(?<!\w[/.-])` guard (iter-143 B1) | Med | Low | QUEUED |
| 217 | MCP tool descriptions + `ToolResult` docstring say a started run's error carries `trace_id`; live-envelope key guard (iter-143 A1; 6 byte re-pins) | Low | Low | QUEUED |
| 218 | OPERATOR pin: closed stdin (fd 0) exits 2 + one `Error:` line in extract/validate/`--batch`/`--file -`/`--data -`, not traceback rc 1 (iter-144 A1/B0) | High | Low | DONE (iter 144) |
| 219 | fd 0 open but unreadable (`0>FILE`, EBADF mid-read) exits 2, via a stdin-scoped `OSError` catch (iter-144 B0 sibling; rc 1 on HEAD) | Med | Low | QUEUED |
| 220 | Closed/unwritable stdout (`1>&-`, EBADF/ENOSPC) gets one `Error:` line, never rc 1/120; `1>&-` refused before paid calls (iter-144 B1) | Med | Low | QUEUED |
| 221 | Tests: one `_golden_pins.py` holds eval-stdout sha1/dataset sha256/row count; 13 sha-literal modules import it (iter-144 B2; 0 src) | Med | Low | QUEUED |
| 222 | Explicit null `invoice_number` beside a line-start invoice-number label is flagged; refuse date/`N of M` captures (iter-144 A2) | High | Low | QUEUED |

## Done ledger

_Spent DONE roadmap rows are archived verbatim in `PRODUCT_ARCHIVE.md`._

- iter 01 — CLI extract verb: pipe-friendly `reflect-mcp extract` (stdin/file → JSON stdout, exit 0/1/2)
- iter 02 — Structured error envelope on CLI pipeline failure (exit 3, JSON on stdout)
- iter 03 — Reuse SDK clients across calls: move client construction to provider `__init__`
- iter 15 — GateConfig from dataclass to Pydantic BaseModel with boundary validation
- iter 16 — critic_summary in README tool-return table + schema-docs drift-detection test
- iter 17 — CLI `--field-threshold` / `--overall-threshold` flags for confidence-gate control
- iter 18 — `validate` verb: verify-only mode (Critic + heuristics + gate on caller-supplied data)
- iter 19 — Generator/Critic retry (configurable `max_retries`, fixed 0.5s delay) on JSON parse failure
- iter 29 — Batch extraction: `--batch` JSONL mode for multi-document processing
- iter 34 — Concurrent batch processing: `--batch-concurrency N` thread pool for overlapping LLM calls
- iter 35 — Field-level provenance spans: character-offset evidence linking extracted values to source text
- iter 36 — Export ProvenanceSpan from public API + PEP 561 py.typed marker for typed package consumers
- iter 37 — Top-level `--help` subcommand listing and `--version` flag via argparse dispatch
- iter 38 — Collapse `_run_batch` serial path into `_process_one_line` (single-source per-line contract)
- iter 40 — README "Use as a Python library" section with full-pipeline and gate-only examples + API-completeness drift test
- iter 41 — Heuristic-only verification mode: `--heuristics-only` flag skips Critic LLM call for zero-cost structural checks
- iter 52 — Short-circuit Critic when heuristics already doom all fields: skip provably redundant LLM call when gate outcome is predetermined
- iter 53 — Date-grounding heuristic: made-up ISO `invoice_date` now penalized (0.3) + `invoice_date` provenance span; golden row inv-006
- iter 54 — Gate honors the Critic contract: `grounded:false` or missing verdict caps a committed field at 0.5, duplicate verdicts resolve to min; golden row inv-007
- iter 55 — MCP tools at CLI parity: `heuristics_only` + `status:"error"` envelope; bodies in mcp-free `tools.py`
- iter 57 — One batch driver + one build-error rule: build/threshold failure is an envelope + exit 3 at any concurrency
- iter 58 — README §3 demo = real inv-004 replay output (583.20 source, 683.2 model), pinned by a re-running test
- iter 59 — `make eval` counts silent-wrong (wrong, unflagged) fields + catch rate; exits 1 above `--max-silent-wrong`
- iter 60 — Amount-role grounding: a found amount unequal to its role's labelled number is penalized; golden inv-008
- iter 61 — MCP gate floor from env (default 0.70/0.75): agent args can only raise thresholds; golden 0/0 pass
- iter 62 — Delete `heuristics_enabled` knob + dead `_number_in_text`: every pipeline runs heuristics (0/4 → 3/1)
- iter 63 — validate builds no Generator client; heuristics-only validate builds 0 clients, works with no SDK
- iter 64 — `validate --batch`: one process verifies a {text,data} JSONL corpus (200 docs 0.13s)
- iter 65 — Heuristics-only ok notes say no Critic ran; log critic.skipped(reason), no fake critique.done
- iter 66 — Party-role grounding: vendor_name only on a bill-to/ship-to line is penalized; heuristics-only 3/1 → 4/0
- iter 67 — Batch rows echo the input record's `id` as first key (error rows too), so output joins to input
- iter 68 — validate verifies a stored result envelope's `data` (error envelope rejected), not an all-null `ok`
- iter 69 — MCP tools are async on a worker thread: 4 parallel calls overlap (0.84s → 0.21s stub)
- iter 70 — trace_id unique per call (50 parallel MCP calls: 8 → 50 ids); retry events carry it
- iter 71 — Date-role grounding: invoice_date seen only as a due/ship/delivery date is penalized (0.3)
- iter 72 — Golden row inv-009 + frozen-subset pins: a new golden row no longer breaks ~79 HEAD-identity tests
- iter 73 — MCP outputSchema requires a `status` enum; results carry structuredContent; error sets isError
- iter 74 — MCP threshold args default to null: no fake 0.7/0.75 in inputSchema, no raise note unless asked
- iter 75 — Concurrent `--batch` streams through a bounded 2N window: row 1 after ≤2N pulls, not stdin EOF
- iter 76 — `ok` notes name heuristic-penalized fields that still cleared; all-null `ok` says nothing verified
- iter 77 — Identifier-role grounding: invoice_number seen only on a PO/order/customer line is penalized; golden inv-010
- iter 78 — `| head -1` keeps the exit contract: worst produced row's code, no traceback, input stops (was 120)
- iter 79 — validate rejects unknown data keys (typo'd vendr_name was a silent ok); envelope keys exempt
- iter 80 — CI runs the offline suite + `make eval` on 3.10 and 3.13; iter73 sweep restores package attrs
- iter 81 — CLI test entry points parse via the console's argparse tree; cli.py's duplicate parsers deleted
- iter 82 — Month/label regexes get first-letter lookaheads: heuristics −36% on 297 KB, reports byte-identical
- iter 83 — currency must be a 3-letter ISO 4217 code shape: `$`/`US Dollars` stop passing as ok; golden inv-011
- iter 84 — `APRİL`/`ſep` month tokens stop crashing; provenance spans exact after `İ`; golden inv-012
- iter 85 — MCP `initialize` reports `serverInfo.version` = `reflect-mcp --version`, not the mcp SDK's
- iter 86 — Generator and Critic share one parse-and-retry loop + delay constant; retry behavior byte-identical
- iter 87 — REVERTED at PRESHIP: iter-86 `git diff BASE..worktree` scope pin went red once a new test was committed
- iter 88 — `--batch` flushes each row (pipe sees row 1 in 0.12 s, was never pre-EOF); iter-86 pins diff a fixed range
- iter 89 — REVERTED at PRESHIP: new test's `git archive HEAD src` baseline became the ship once committed
- iter 90 — Explicit `"total": null` on a labelled total is needs_review, not a silent ok; golden inv-013
- iter 91 — MCP `initialize` gives `instructions` (needs_review contract); tools get title + read-only annotations
- iter 92 — Provider SDK guard is one `_require` helper + `_CLIENTS` dict; same clients, same install hints
- iter 93 — Heuristics skip redundant date scans + lazy fold: same reports, 200 KB doc −8% (same-year) / −42%
- iter 94 — README §2/§5 name the omitted-total check; docstring-driven pin covers all three check lists
- iter 95 — Currency written by name (`US Dollars`, `pounds sterling`) grounds its ISO code; golden expected all clean
- iter 96 — `--batch` ignores a line-1 UTF-8 BOM and skips whitespace-only lines: valid corpus exits 0, not 3
- iter 97 — REVERTED at PRESHIP: `--mcp-config` test imported the server module, which needs the `[server]` extra
- iter 98 — `reflect-mcp --mcp-config` prints a paste-ready MCP client config for this install; no secret echoed
- iter 100 — `import reflect_mcp` is lazy: `--version`/`--help`/`--mcp-config` skip pydantic (~84→24 ms CPU)
- iter 101 — A single stated tax rate must explain the extracted tax: rate-read-as-tax is needs_review, not ok
- iter 102 — Suite is hermetic to exported `REFLECT_*_THRESHOLD` gate floors: `uv run pytest -q` stays green
- iter 103 — A JSON boolean amount (`"total": true`) is a validation error, never a silent `ok` at 1.0
- iter 104 — `--file -` reads stdin like omitting `--file` (extract, validate, --batch); a file named `-` is `./-`
- iter 105 — Reply with a stray `{field: value}` preamble parses on call 1 (Generator+Critic); truncation still errors
- iter 106 — A retry tells the model why its last reply was rejected (Generator+Critic); attempt 1 unchanged
- iter 107 — README §6 states the library error contract (raises after N+1 calls; provider errors unwrapped)
- iter 109 — A Critic reply grading a field `true`/`false` is rejected and retried, never a silent `ok` at 1.0
- iter 110 — `validate --data -` reads the fields from stdin, so `extract | validate --file DOC --data -` pipes
- iter 111 — A Critic failure keeps the paid extraction as error-row `data`; re-verify with `validate --data -`
- iter 112 — MCP instructions/extract description: error `data` is unverified, pass it to `validate`
- iter 113 — EU decimal-comma amounts (`1.234,03`) ground; the `1.234` fragment misread is no longer a silent ok
- iter 114 — Amounts reject `NaN`/`Infinity`/`1e400` at the schema, so every CLI/MCP/batch row is strict JSON
- iter 115 — MCP `validate.data` inputSchema publishes the 7 InvoiceData fields; host stops guessing keys
- iter 116 — Tests drop hard-coded checkout `cwd`/`env`, so the suite passes on any clone/CI; a guard keeps paths out
- iter 117 — Suite no longer sleeps the real 0.5 s retry back-off in-process (~110→75 s); product delay unchanged
- iter 118 — MCP tools reuse one locked provider client per role (20 extracts: 40 → 2 builds); no build race
- iter 119 — Credit notes verify: amount sign must match the source; dropped minus flagged, correct negative ok
- iter 120 — Shipping/fee/discount lines reconcile in the arithmetic check; correct invoices with them verify ok
- iter 121 — Error rows/MCP error envelopes carry the failed run's `trace_id`, joining them to stderr logs
- iter 122 — A foreign exception with a raising `trace_id` property is enveloped again (MCP + CLI never crash)
- iter 123 — Anthropic/OpenAI calls time out at 120 s per attempt (was SDK 600 s): a stalled endpoint costs ≤ ~6 min
- iter 124 — `--batch -c N` shares one pipeline across workers: 2 SDK clients per run, not 2·N
- iter 125 — Two invoices in one input escalate to needs_review ("more than one document"), not a silent ok
- iter 126 — French/German labels (`Total HT`, `TVA`, `MwSt`, `Gesamtbetrag`…) feed the amount checks: no silent ok
- iter 127 — `--mcp-config` block carries the provider's base URL / AWS region+profile; credentialed URLs exit 2
- iter 128 — `--mcp-config` also refuses a base URL with a `#fragment` or `;params`; README: others print as-is
- iter 129 — `_verify` has one Critic-skip branch: `skip_reason` picked once, no behavior change (#84)
- iter 130 — Generator reads `"$1,234.50"`-style amounts on call 1: no paid retry + 0.5 s; callers stay strict (#161)
- iter 131 — Ambiguous numeric invoice_date read against the order the document's own dates prove is flagged (#110)
- iter 132 — Unreadable/non-UTF-8 input or a >4300-digit `--data` int exits 2 + one `Error:` line, not rc 1 (#146)
- iter 133 — Library `pipeline.validate` accepts a dict or stored envelope; a typo key raises like CLI `--data` (#193)
- iter 134 — One date-token scan feeds invoice_date provenance and the order check; no behavior change (#199)
- iter 135 — Generator reads `-$108.00`-style credit amounts on call 1; callers stay strict (#204)
- iter 136 — Heuristics docstring + README name the date-order and document-count checks; `_check_*` guard (#188)
- iter 137 — Dash and 2-digit-year numeric dates (`15-03-24`) ground `invoice_date`; role/order checks see them (#192)
- iter 138 — >4300-digit or over-deep JSON model reply is retried, Critic keeps `data`; CLI exits 2, not 1 (#134)
- iter 139 — Non-UTF-8 stdin (source, `--batch`, `--data -`) exits 2 under any locale, not `ok` (#194, #135)
- iter 141 — One `provenance = []` init per committed field; dead `except` gone; reports byte-identical (#127)
- iter 142 — Generator reply wrapped in one key (`{"invoice": {...}}`) is read, not an all-null `ok` (#213)
- iter 143 — Explicit null `invoice_date` beside an invoice-date label is flagged, not silent `ok` (#215)
- iter 144 — Closed stdin (fd 0) exits 2 with one `Error:` line in both verbs, not a traceback rc 1 (#218)
