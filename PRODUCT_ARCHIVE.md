# reflect-mcp roadmap archive

Spent DONE rows moved verbatim out of the `PRODUCT.md` roadmap table (iter 135, 145 and 151 paydowns) to keep the index small.

| # | Feature | Value | Effort | Status |
|---|---|---|---|---|
| 39 | Omission detection: an explicit `"total": null` the source labels is flagged needs_review (`model_fields_set` guard: omitted key unchanged; 13-pin migration + golden inv-013; iter 89 reverted at PRESHIP by a `git archive HEAD` fixture, re-landed pinned to a fixed base) | High | Med | DONE (iter 90) |
| 70 | Non-ASCII hardening: `APRİL 3, 2026`/`ſep` month tokens read by the matching regex rule (KeyError → validate exit 3 / `make eval` crash), provenance spans index the original text (`İ` shifted every later span); seeded property test; golden inv-012 (iter-84 B2) | High | Low | DONE (iter 84) |
| 71 | Currency grounded by its written name, word-bounded (`US Dollars`→USD, `Pounds Sterling`→GBP; not `AUS Dollars`, not bare `dollars`); golden coverage = every golden `expected` passes heuristics clean (iter-95 B2; new row priced at 22 count-pin reds) | Med | Low | DONE (iter 95) |
| 97 | `reflect-mcp --mcp-config` prints a paste-ready `mcpServers` block for this install (`sys.executable`, `-m reflect_mcp.server`, key as placeholder, never a secret) (iter-97 B1, preship-reverted: a test needed the `[server]` extra; re-landed iter-98 A1) | High | Low | DONE (iter 98) |
| 137 | Quality command stops paying real retry back-off: an autouse conftest fixture zeroes `parsing._RETRY_DELAY_SECONDS` in-process, opting out for `sleeps` recorders / `real_retry_delay` (iter-117 B1; 0 red, ~110→75 s, src untouched; product 0.5 s stays, unlike #26) | Med | Low | DONE (iter 117) |
| 149 | Error envelopes from a started run carry its `trace_id` (CLI, batch rows, MCP extract/validate, `exc.trace_id`), joining failures to their stderr logs; pre-run errors carry none; follow-up: terminal `pipeline.error` log event (iter-121 B1) | High | Low | DONE (iter 121) |
| 153 | Tools never raise again: `salvage()` treats a raising `trace_id` property as absent, so MCP extract/validate, CLI single and `--batch` envelope a foreign exception (exit 3) and a str `trace_id` still joins (iter-122 A1, OPERATOR pin) | High | Low | DONE (iter 122) |
| 157 | Provider calls get an explicit 120 s per-attempt request timeout (`Anthropic`/`OpenAI` built with `timeout=`; SDK default 600 s), so a stalled endpoint holds one call ≤ ~6 min, not ~30 (iter-123 B1; 3 pin reds re-specced, eval unchanged) | High | Low | DONE (iter 123) |
| 160 | `--batch` workers share one pipeline (one SDK client per role per run; -c N built N pipelines/2N clients), deleting `_line_processor`'s per-thread machinery; README §5 + docstring match MCP (iter-124 A2; 4 line-pin literals) | High | Low | DONE (iter 124) |
| 165 | Two-invoice input escalates: ≥2 distinct line-initial invoice-number labels flag `invoice_number` ("more than one document"), so a stitched record is never silent `ok`; derived golden pairs (iter-125 B2; 0 golden FA, eval unchanged) | High | Low | DONE (iter 125) |
| 175 | `--mcp-config` copies the active provider's endpoint vars (`ANTHROPIC_BASE_URL`/`OPENAI_BASE_URL`; bedrock `AWS_REGION`/`AWS_PROFILE`) into the block; a base URL with userinfo/query exits 2 (iter-127 B1; HEAD drops `AWS_REGION` → us-east-1) | High | Low | DONE (iter 127) |
| 180 | OPERATOR pin: `--mcp-config` refuses a base URL containing `#` (fragment) or `;` (params) with exit 2, value never printed; README says other base URLs print as-is (iter-128 A1; HEAD leaked `#sk-…`/`;key=sk-…` at rc 0) | High | Low | DONE (iter 128) |
| 24 | `validate` rejects unknown / empty `data` keys instead of verifying nothing and returning `ok` (iter-74 A2: `{"totl":999}` → `ok`, all-null; MCP `data` schema names no fields) | High | Low | DONE (iter 68: own envelope unwrapped; iter 79: unknown keys rejected, naming them; `{}` still QUEUED) |
| 63 | `--batch` flushes each row so a piped consumer sees it immediately (stdout is block-buffered on pipes; iter 87 reverted at PRESHIP by iter-86's open-ended diff pin, re-landed with the fixed-range defuse) | Med | Low | DONE (iter 88) |
| 73 | One parse-and-retry loop: Generator + Critic share `parsing.complete_parsed` and one `_RETRY_DELAY_SECONDS`; retries/logs/errors identical, eval byte-identical (iter-86 B1; makes #26/#30 one-place) | Med | Low | DONE (iter 86) |
| 74 | MCP hosts see tool `title` + `annotations` (readOnly, non-destructive, idempotent, openWorld) and a server `instructions` naming the `needs_review`/`flagged_fields` contract (iter-86 A1, iter-91 B1) | High | Low | DONE (iter 91) |
| 80 | One provider-SDK import guard: `_require(module, provider, extra)` replaces 3 copied try-import blocks; `build_client` dispatches via a `_CLIENTS` dict keyed like `_DEFAULTS` (iter-92 B3; 0 red, providers.py 140→131) | Med | Low | DONE (iter 92) |
| 85 | Heuristics stop re-scanning: first-match date span, date-role pass skips lines without the target year, lazy whitespace fold (iter-93 B1 narrowed; byte-identical, same-year doc −8%, other-year −42%) | Med | Low | DONE (iter 93) |
| 105 | Tax-rate reconciliation: one stated `Tax/VAT/GST N%` must explain the extracted tax (subtotal, total−tax or tax-inclusive base), else tax ×0.3; golden-derived coverage, eval byte-identical (iter-101 B3) | High | Low | DONE (iter 101) |
| 116 | Critic reply boundary: a JSON boolean `confidence`/`overall_confidence` is rejected (was 1.0 → silent `ok`), retried with feedback; numbers/numeric strings unchanged; golden-derived coverage (iter-109 A1; proto 0 red) | High | Low | DONE (iter 109) |
| 120 | Brace-preamble reply recovery: a stray `{field: value}` before valid JSON parses on call 1 via a top-level segment walk (no nested fragment on truncation); saves 2 paid calls + row (iter-105 B1) | High | Low | DONE (iter 105) |
| 122 | README §6 library error contract: `max_retries` default, GeneratorError/CriticError after N+1 calls, provider errors propagate unwrapped + unretried; executed by a test (iter-107 A1; proto 0 red) | High | Low | DONE (iter 107) |
| 142 | Credit notes verify: an amount's sign must match the source (`-120.00`, `−`, `(120.00)`, `-$`), so a dropped minus is flagged and a correct negative passes; derived golden coverage (iter-119 B1; 0 red, eval unchanged) | High | Low | DONE (iter 119) |
| 143 | README §5/§10 + `cli._line_processor` docstring state the real client-lifetime rule (CLI per-thread vs MCP locked per-role memo) after iter 118; drift test (iter-119 A1; 0 pins) | Med | Low | DONE (iter 124, folded into #160) |
| 145 | Invoices with shipping/freight/fee/discount lines verify: arithmetic also accepts subtotal+tax+labelled adjustments (whole-word labels; either reading); derived golden coverage (iter-120 A1; 0 red, eval unchanged) | High | Low | DONE (iter 120) |
| 146 | CLI exit contract: a crash never exits 1 (= needs_review): >4300-digit int is invalid JSON (#134), unreadable `--file` exits 2 (#112), `_exit_with_verb` backstop exits 3 (iter-120 B1-B3; src +10/−5, 0 red) | Med | Low | input half DONE (iter 132; deep-JSON RecursionError iter 138); backstop-3 QUEUED |
| 171 | French/German amount labels (`Total HT`/`Sous-total`/`TVA`/`Total TTC`, `Nettobetrag`/`MwSt`/`USt`/`Gesamtbetrag`) feed amount-role, tax-rate + omitted-total checks; `Total HT` never vouches for the total (iter-126 A1) | High | Low | DONE (iter 126) |
| 1 | CLI extract verb: pipe-friendly `reflect-mcp extract` (stdin/file → JSON stdout, exit codes) | High | Low | DONE (iter 01) |
| 2 | Structured error result (`status="error"`) instead of raw exceptions on pipeline failure | High | Low | DONE (iter 02) |
| 3 | Generator/Critic retry (configurable `max_retries`, fixed 0.5s delay) on JSON parse/schema failure | Med | Low | DONE (iter 19) |
| 6 | Configurable confidence thresholds via env vars / CLI flags | Med | Low | DONE (iter 17: CLI flags; iter 61: MCP env floor) |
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
| 21 | trace_id unique per call and present on retry log events | Med | Low | DONE (iter 70) |
| 22 | MCP tools reach CLI parity: `heuristics_only` arg + `status:"error"` envelope, offline-tested | High | Low | DONE (iter 55) |
| 23 | One batch driver: build/threshold failure is a JSON envelope + exit 3 at any `--batch-concurrency` | High | Low | DONE (iter 57) |
| 27 | Locked per-role client memo on the MCP path (20 extracts 40 → 2 builds; closes iter-69 unlocked boto3 build race) | High | Low | DONE (iter 118) |
| 28 | Delete the `heuristics_enabled` knob (Critic-less + heuristics-off returns `ok` on fabricated data) | High | Low | DONE (iter 62) |
| 29 | README §3 demo is the real inv-004 replay output, pinned by a test that re-runs it | Med | Low | DONE (iter 58) |
| 30 | Retry carries the parse/schema error to the model instead of a byte-identical re-request | Med | Low | DONE (iter 106) |
| 31 | `make eval` measures the trust contract: catch rate, silent-wrong, false alarms; `--max-silent-wrong` exit | High | Low | DONE (iter 59) |
| 32 | Amount-role grounding: an amount found in the source but not the number it labels for that role is penalized | High | Low | DONE (iter 60) |
| 34 | MCP gate floor: `REFLECT_FIELD_THRESHOLD`/`REFLECT_OVERALL_THRESHOLD`; a tool arg can only raise the threshold | High | Low | DONE (iter 61) |
| 36 | One CLI argparse tree: `cli.run_extract`/`run_validate` parse via `__main__._build_top_parser`; cli.py's duplicate parser builders deleted (375→306; iter-81 A1 flipped #36's direction) | Med | Low | DONE (iter 81) |
| 37 | `validate --batch`: verify a `{text, data}` JSONL corpus in one process (≈129 ms/doc → <1 ms/doc heuristics-only) | High | Low | DONE (iter 64) |
| 38 | Heuristics-only `ok` says no Critic ran (notes) and logs `critic.skipped` (reason), not a fabricated `critique.done` | High | Low | DONE (iter 65) |
| 41 | Party-role grounding: a `vendor_name` found only on "Bill to"/"Ship to"/"Sold to"/"Deliver to" lines is penalized (0.3) | High | Low | DONE (iter 66) |
| 42 | Date-role grounding: an `invoice_date` the source shows only on a "Due"/"Ship date" line is penalized | Med | Low | DONE (iter 71) |
| 46 | `--batch` tolerates a UTF-8 BOM and skips whitespace-only lines (today error rows + exit 3; iter-96 B3: 1 src line, cli.py stays 306, 4 reds = one iter67 tuple) | Med | Low | DONE (iter 96) |
| 49 | MCP tools run on a worker thread (`async` + `asyncio.to_thread`): parallel agent calls overlap (4 calls 1.67s → 0.42s) | High | Low | DONE (iter 69) |
| 51 | `validate` verb: verify-only mode on caller-supplied data (record backfilled iter 70) | High | Low | DONE (iter 18) |
| 52 | Golden row inv-009 (due date as invoice date; pre-iter-71 heuristics silent-wrong 1) + pin paydown: HEAD-identity pins read a frozen inv-001..008 subset (`tests/_golden.py`) | High | Low | DONE (iter 72) |
| 57 | MCP tools publish a typed outputSchema (`status` enum required) + `structuredContent`; `status:"error"` sets `isError` (iter-73 B1) | High | Low | DONE (iter 73) |
| 58 | MCP threshold args default to `null`: inputSchema stops advertising 0.7/0.75; an omitted arg never gets a "raised from" note (iter-74 A1) | High | Low | DONE (iter 74) |
| 59 | One autouse conftest floor reset: suite green with `REFLECT_*_THRESHOLD` exported (HEAD: 10 fail; tests only; iter-102 B3; proto 2268 passed) | Med | Low | DONE (iter 102) |
| 62 | Concurrent `--batch` streams via a bounded 2N window (row 1 after 2N pulls, not EOF; 88.9→0.2 MB on 50k lines; iter-75 B1) | High | Low | DONE (iter 75) |
| 66 | CI: `.github/workflows/ci.yml` runs `uv run pytest` + `make eval` on Python 3.10 (floor) and 3.13; iter73 import sweep stops leaking package attrs (3.10: 47 red → 0) | High | Low | DONE (iter 80) |
| 67 | Month/amount-label regexes get first-letter lookaheads + unique 3-letter month prefixes: `_MONTH_FIRST_RE` 3.9× faster, `run_heuristics` −36% on 297 KB, reports byte-identical (iter-82 A1) | Med | Low | DONE (iter 82) |
| 68 | Currency-code shape check: a `currency` not matching `[A-Z]{3}` (`$`, `US Dollars`, `usd`) gets factor 0.2, not a silent grounded ok; golden inv-011 (iter-83 B1) | High | Low | DONE (iter 83) |
| 72 | MCP `initialize` reports reflect-mcp's own `serverInfo.version` (was the mcp SDK's 1.28.1); `__version__`↔pyproject pin (iter-85 B1) | Med | Low | DONE (iter 85) |
| 81 | MCP `validate.data` inputSchema names the 7 InvoiceData fields (stored-envelope `oneOf` branch left out of scope) instead of `additionalProperties: true` (iter-92 A1; 1 iter-85 digest re-hash) | High | Low | DONE (iter 115) |
| 84 | One "Critic didn't speak" branch in `_verify`: one `_neutral_critique` site, `skip_reason` picked once (iter-92 B2; 0 red) | Low | Low | DONE (iter 129) |
| 89 | README §2/§5 name the omitted-total check; one test pins every `heuristics.__doc__` check to all three README lists (iter-94 B1) | Med | Low | DONE (iter 94) |
| 102 | `import reflect_mcp` is lazy (PEP 562 `__getattr__` + `TYPE_CHECKING` imports): `--version`/`--help`/`--mcp-config` skip pydantic, ~84→24 ms (iter-100 A3; 0 red) | Med | Low | DONE (iter 100) |
| 107 | Decimal-comma amounts: `1.234,03` grounds 1234.03 and a wrong `1.234` stops being a silent ok; ambiguous `1,234` keeps both readings (iter-102 A1) | High | Med | DONE (iter 113) |
| 110 | Document-level date order: a numeric date read in the order another date rules out is penalized (iter-102 A2) | Med | Med | DONE (iter 131) |
| 111 | A JSON boolean is not an amount: `subtotal`/`tax`/`total` reject `true`/`false` (was silently 1.0/0.0 → `ok` 1.0); golden-derived coverage, eval identical (iter-103 A1; 0 red) | High | Low | DONE (iter 103) |
| 112 | Unreadable `--file` (dir / no perm / non-UTF-8) exits 2 with one `Error:` line, not a traceback rc 1 (= needs_review); 0-net-line cli.py shape (iter-103 A2; proto 0 red) | Med | Low | DONE (iter 132) |
| 117 | `--file -` reads stdin (POSIX convention) for extract/validate/--batch; literal `-` file via `./-`; help text byte-stable (iter-104 A2; proto 0 red) | Med | Low | DONE (iter 104) |
| 119 | Amount fields reject non-finite JSON (`NaN`/`Infinity`/`1e400`) at the schema boundary so no output prints non-RFC JSON (iter-103 review follow-up) | Med | Low | DONE (iter 114) |
| 121 | MCP tool description: `overall_confidence` is a synthetic 1.0 (not a judgement) when no Critic ran; drift test vs payload (iter-106 B1) | Med | Low | DONE (iter 112) |
| 127 | heuristics.py: drop unreachable `except ValueError`; init `provenance[field] = []` once per committed field (iter-110 B2; net −6, 0 red) | Low | Low | DONE (iter 141) |
| 128 | A Critic failure keeps the paid extraction: `CriticError.data` + error-envelope `data` (MCP/CLI/batch), re-verify via `validate --data -` with 0 Generator calls (iter-111 B2; proto 0 red) | High | Low | DONE (iter 111) |
| 132 | MCP `instructions` + `extract` description stop saying error = nothing extracted: error `data` is unverified, pass it to `validate`; payload-tied drift test (iter-112 B1; 3 pins) | High | Low | DONE (iter 112) |
| 134 | A >4300-digit JSON int is `invalid JSON` (exit 2 / error row / paid retry), not a bare ValueError killing `--batch` with exit 1: `except ValueError` ×4 (iter-115 A1; 0 red) | Med | Low | DONE (CLI iter 132; model retry + RecursionError iter 138) |
| 135 | Undecodable input bytes no longer lose a whole `--batch` or depend on locale: UTF-8 `errors="replace"` on `--file` + stdin (iter-115 A2; policy: replace vs error-row) | Med | Low | DONE (iter 139; policy: strict exit 2) |
| 161 | Generator near-miss amount `"1,234.50"`/`"$1,234.50"` coerced on call 1 instead of a paid retry + 0.5 s (amount half only; int `invoice_number` waits for #54 token grounding) (iter-124 A1) | Med | Low | DONE (iter 130) |
| 188 | `heuristics.__doc__` + README §2/§5/§7 name the document-count (iter 125) and date-order (iter 131) checks; `_check_*` census guard (iter-136 B1; 5 intended reds) | Med | Low | DONE (iter 136) |
| 192 | Two-digit-year and dash numeric dates (`15/03/24`, `15-03-2024`) ground `invoice_date` + feed role/order checks; was a false 'not found' (iter-137 B2) | Med | Low | DONE (iter 137) |
| 193 | Library `pipeline.validate(text, data)` takes a dict / stored envelope under the CLI/MCP unknown-key rule: typo raises, no AttributeError (iter-133 B1; 1 pin re-pin, eval identical) | High | Low | DONE (iter 133) |
| 194 | `validate --data -` with a non-UTF-8 stdin byte exits 2 + one `Error:` line under a strict locale, dropping the README caveat (iter-133 A1; tail of #146) | Low | Low | DONE (iter 139) |
| 199 | One `_date_tokens` scan replaces `_find_date_span` + the order check's copy (iter-134 B2; −5 lines) | Low | Low | DONE (iter 134) |
| 204 | Generator reads sign-first amounts `-$108.00`/`-€1,234.50`/`-USD 108.00` on call 1, no paid retry (iter-135 B1; #161 tail) | Med | Low | DONE (iter 135) |
| 210 | README §7/§10 null contract names all null-flag fields (`total`, `invoice_date`, `invoice_number` null or omitted); behaviour-derived census guard (iter-148 B1) | Med | Low | DONE (iter 148) |
| 213 | Generator reply wrapped in one non-field key (`{"invoice": {...}}`) is read as its inner object, not an all-null `ok` after 2 paid calls (iter-142 A2; 13/13 golden) | High | Low | DONE (iter 142) |
| 215 | Explicit null `invoice_date` beside an invoice-date label (`Invoice date:`/`Date:`/`Dated`/`Issued`) is flagged as an omission, like `total` (iter-143 B2; 6/6 silent `ok` on HEAD) | High | Low | DONE (iter 143) |
| 216 | Month-name dates with separator/ordinal/abbrev dot (`15-Mar-2024`, `March 15th, 2024`) ground `invoice_date`; keep `(?<!\w[/.-])` guard (iter-143 B1) | Med | Low | DONE (iter 149) |
| 218 | OPERATOR pin: closed stdin (fd 0) exits 2 + one `Error:` line in extract/validate/`--batch`/`--file -`/`--data -`, not traceback rc 1 (iter-144 A1/B0) | High | Low | DONE (iter 144) |
| 223 | `--batch` line whose `text` is empty/whitespace/non-string gets an error row (exit 3), 0 model calls, not a paid all-null `ok` (iter-145 B1) | High | Low | DONE (iter 145) |
| 224 | `extract --file a.txt b.txt` (glob/repeated `--file`) runs one batch row per file, `"id"` = path; validate/`--batch` + several paths exit 2, not last-wins (iter-146 A1) | High | Low | DONE (iter 146) |
| 227 | `_find_number_span` skips EU-token fragments via a precomputed position set: a wrong amount on a decimal-comma doc is linear, not quadratic (iter-147 B1) | Med | Low | DONE (iter 147) |
| 235 | OPERATOR pin: legacy `15 March 2024` reads after a glued prefix (`Date-15 March 2024`, `Fri-15 March 2024`); guard binds only before `-`/`/` (iter-150 A1) | High | Low | DONE (iter 150) |
