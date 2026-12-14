# Progress

## Phase 0 - Setup
- [x] CLAUDE.md created
- [x] docs/SPEC.md, docs/PROGRESS.md, docs/DECISIONS.md created
- [x] docs/SPEC.md: no spec document; instruction cards are the spec (D057)

## P0 - Inspect + Plan (no code) - BLOCKED (partial)

### Repo inspection (2026-10-13)
- Contents: `CLAUDE.md`, `docs/SPEC.md` (placeholder), `docs/PROGRESS.md`, `docs/DECISIONS.md`.
- Not a git repository. No `pyproject.toml`, no `src/`, no tests.
- Code worth keeping: none (no code exists).
- Conflicts with SPEC: none detectable (SPEC not yet transcribed).

### Structure
- SPEC section 4 structure: NOT confirmed (SPEC missing).
- Additions recorded in DECISIONS.md (D001-D009):
  - `llm/fake.py`, `llm/structured.py`, `llm/json_utils.py`
  - `references/integrity.py`, `references/snapshot.py`
  - `nodes/clarification_evaluator.py`, `core/loaders.py`, `models/run.py`
  - `data/fixtures/product_responses/sample_responses.json`

### Pinned versions
- `aiohttp==3.13.1`
- `safechain==1.5.0` (NOT 2.x)
- Others: not yet provided.

### Phase plan P1A..P9
- Not written: files / tests / done criteria per phase must come from SPEC, which is not yet transcribed.

### Blocking missing info
1. `docs/SPEC.md` content (sections 0-21), especially section 4 (structure) and the phase definitions.
2. Remaining pinned versions ("others: I will type them below this image" - not received).

### Deferred (not blockers)
- SafeChain source.
- Real product API.

## P1A - Poetry, config, core - DONE (2026-10-13)

### Files
- `pyproject.toml`, `poetry.toml`, `poetry.lock`, `.gitignore`, `.env.example`, `.vscode/settings.json`, `.vscode/launch.json`
- `config/app.yaml`, `artifacts/.gitkeep`
- `src/synthetic_user/__init__.py`, `cli.py`
- `src/synthetic_user/{core,llm,models,nodes,prompts,references}/__init__.py`
- `src/synthetic_user/core/{config,exceptions,logging,identifiers}.py`
- `tests/core/{test_config,test_identifiers,test_exceptions_and_logging}.py`

### Quality gate
- ruff check: pass; ruff format --check: pass; mypy src (strict): pass (12 files); pytest -q: 46 passed.
- CLI smoke: `synthetic-user run` loads config, logs with run id, exits 1 (pipeline not implemented); missing `--config` file exits 2.

### NOT verified
- Python 3.11 interpreter (only 3.12 installed locally).
- `gemini` dependency group not installed/tested; safechain not installed.
- Package tree vs SPEC section 4 (SPEC still not transcribed).

## P1B - Models + sample data - DONE (2026-10-13)

### Files
- `src/synthetic_user/models/{base,persona,product,reference,scenario,question,execution,evaluation,run}.py`
- `src/synthetic_user/core/loaders.py` (load_persona / load_product / load_catalog -> InputAssetError with details)
- `core/config.py` (GEMINI_MODEL override, inputs persona/product paths, effective_config), `core/exceptions.py` (format_validation_error)
- `data/personas/finance_controller.yaml`, `data/products/sample_product.yaml`, `data/references/sample_catalog.yaml`
- `.env.example` (+GEMINI_MODEL), `.env` (blank placeholders, git-ignored), `config/app.yaml` (inputs)
- `tests/core/test_loaders.py`, `tests/models/test_execution_models.py`, `tests/models/test_domain_models.py`

### Quality gate
- ruff check: pass; ruff format --check: pass; mypy src (strict, 22 files): pass; pytest -q: 104 passed.

### NOT verified
- Field-for-field match with SPEC sections 5-11 (SPEC not transcribed); provisional fields listed in D029/D040.
- Persona/product YAML content vs SPEC 5.
- Real Gemini key/model in `.env` (still blank).

## P1C - LLM abstraction - DONE (2026-10-13)

### Files
- `src/synthetic_user/llm/{base,json_utils,structured,fake,gemini_adapter,safechain_adapter,factory}.py`
- `src/synthetic_user/prompts/structured.py`
- `pyproject.toml` (mypy override for optional SDKs)
- `tests/llm/{test_json_utils,test_structured,test_fake,test_factory_and_adapters}.py`

### Quality gate
- ruff check: pass; ruff format --check: pass; mypy src (30 files): pass; pytest -q: 148 passed, 1 deselected (live). Also clean with `-W error`.
- `pytest -m live`: 1 skipped (GOOGLE_API_KEY / GEMINI_MODEL blank in .env).

### NOT verified
- Real Gemini call (langchain-google-genai not installed; key not set). Adapter tested against an in-memory fake SDK module.
- SafeChain (stub only; source deferred).
- LLMClient signature vs SPEC section 12 (SPEC not transcribed).

## P1D - Storage + CLI + smoke - DONE (2026-10-13)

### Files
- `src/synthetic_user/storage/{__init__,json_store}.py`
- `src/synthetic_user/cli.py` (rewritten), `src/synthetic_user/prompts/smoke.py`
- `core/config.py` + `llm/factory.py` (GEMINI_API_KEY alias), `.env.example`
- `README.md`
- `tests/storage/test_json_store.py`, `tests/cli/test_cli.py`; updated `tests/core/test_config.py`, `tests/llm/test_factory_and_adapters.py`

### Quality gate
- ruff check / format --check: pass; mypy src (33 files): pass; pytest -q: 184 passed, 1 deselected.
- Live: `pytest -m live` 1 passed. `smoke-llm` with provider gemini: `provider=gemini model=gemini-3.5-flash-lite status=ok` (exit 0).

### NOT verified
- SafeChain (stub). Python 3.11 interpreter (3.12 used). SPEC field-for-field (not transcribed).

## PHASE 1 - DONE (P1A-P1D); ruff + mypy + pytest all pass.

## P2 - Node 1 reference index - DONE (2026-10-13)

### Files
- `src/synthetic_user/references/{integrity,reuse}.py`, `src/synthetic_user/prompts/reference_index.py`, `src/synthetic_user/nodes/reference_index.py`
- `models/reference.py` (+ReferenceIndexDraft), `core/config.py` + `config/app.yaml` (+reference_index.max_tables_per_call), `core/identifiers.py` (+new_index_id), `cli.py` (build-index)
- `docs/SPEC.md` (cards are the spec)
- `tests/conftest.py`, `tests/fixtures/sample_reference_index.json`, `tests/references/{test_integrity,test_reuse}.py`, `tests/nodes/test_reference_index_node.py`, `tests/cli/test_cli_build_index.py`

### Quality gate
- ruff check / format --check: pass; mypy src (37 files): pass; pytest -q -W error: 221 passed, 1 deselected.
- Real Gemini `build-index` on the sample catalog: 1st attempt failed cleanly (Gemini 503/504 overload, exit 1); 2nd attempt OK - 4 tables, verified + unknown relationships preserved, 2 uncertainties, ~90 s.

## P3 - Node 2 scenario + cheat sheet - DONE (2026-10-13)

### Files
- `src/synthetic_user/nodes/scenario_generator.py`, `src/synthetic_user/prompts/scenario.py`, `src/synthetic_user/references/cheat_sheet.py`, `src/synthetic_user/storage/runs.py`
- `models/scenario.py` (ScenarioDraft, ScenarioBatchDraft, ScenarioGenerationResult, parent ids), `core/config.py` + `config/app.yaml` (max_topup_rounds), `__init__.py` (__version__), `cli.py` (generate-scenarios)
- `docs/SPEC.md`, `CLAUDE.md` (clarification card)
- `tests/conftest.py` (persona/product/scenario drafts), `tests/nodes/test_scenario_generator.py`, `tests/cli/test_cli_generate_scenarios.py`, `tests/models/test_domain_models.py`

### Quality gate
- ruff check / format --check: pass; mypy src (41 files): pass; pytest -q -W error: 245 passed, 1 deselected.
- Real Gemini: build-index + generate-scenarios --count 3 -> 3 accepted, 0 rejected (ranking/supported single-table; aggregation/supported 3-table with verified + unknown joins; comparison/unsupported multi-currency).

## P4 - Snapshot + Node 3 questions - DONE (2026-10-13)

### Files
- `src/synthetic_user/references/{snapshot,schema_leak}.py`, `src/synthetic_user/prompts/question.py`, `src/synthetic_user/nodes/question_generator.py`
- `models/question.py` (QuestionStyle, QuestionDraft, QuestionBatchDraft, RejectedQuestion, QuestionGenerationResult), `cli.py` (generate-questions)
- `tests/conftest.py` (sample_scenarios), `tests/references/test_snapshot_and_leaks.py`, `tests/nodes/test_question_generator.py`, `tests/cli/test_cli_generate_questions.py`

### Quality gate
- ruff check / format --check: pass; mypy src (45 files): pass; pytest -q -W error: 273 passed, 1 deselected.
- Real Gemini end-to-end (build-index -> generate-scenarios --count 2 -> generate-questions --count 2): 4 questions, 0 rejected, 0 leak warnings.

## P6B - Node 5 evaluator - DONE (2026-10-13)
(P6A SQL analysis skipped by the user - D085. P5 product executor card not received.)

### Files
- `src/synthetic_user/nodes/{sql_evaluator,clarification_evaluator,sql_rules}.py`
- `src/synthetic_user/prompts/{sql_evaluation,clarification,evaluation_context}.py`
- `src/synthetic_user/benchmark.py`; `cli.py` (evaluate, benchmark-evaluator)
- `models/evaluation.py` (FindingDraft, SqlEvaluationDraft, notes, reasonable necessity, asks_for_given_info)
- `tests/fixtures/evaluation/*.json` (20 cases), `tests/fixtures/benchmark/{labeled_cases.jsonl,scenarios.json}`
- `tests/nodes/test_sql_evaluator.py`, `tests/test_benchmark.py`, `tests/cli/test_cli_evaluate.py`

### Quality gate
- ruff check / format --check: pass; mypy src (52 files): pass; pytest -q -W error: 312 passed, 1 deselected.
- Live `benchmark-evaluator` (Gemini): agreement 0.87 (13/15). DIFF B09 (label inconclusive, got fail: unknown table) and B11 (label fail, got pass: missing monthly grouping).

## Notebook - pipeline walkthrough (2026-10-13)
- `notebooks/pipeline_walkthrough.ipynb`: per-node inputs, prompts, raw LLM output, code decisions, outputs; saved executed in `fake` mode (offline). Set PROVIDER = "gemini" and Run All for a real run.
- Real Gemini run reached Nodes 1-3 (index, 2 scenarios, 4 questions) but the Node 4 stand-in cell exceeded 900 s during a Gemini 503/overload period - NOT verified end-to-end on Gemini.
- Gate after adding notebook tooling: ruff/format/mypy pass; pytest 312 passed.
- Notebook re-run on Gemini (2026-10-14, RUN_20261014_102436_05b4): all 28 cells OK end-to-end; outputs saved in the notebook (PROVIDER now "gemini").

## Sanity check (2026-10-14)
- Rules: no bare except, no sleep, no globals, no keys/URLs/model names in src, no SQL execution, secrets never unwrapped/logged, provider SDKs only in llm/*_adapter.py, all LLM calls via llm/structured.py, nodes import no adapters/storage, all models extra="forbid", all enums StrEnum.
- Hardcodes removed (D103): benchmark paths -> config; benchmark product_id/date -> configured product + real time. Only path literal left: DEFAULT_CONFIG_PATH (card 05).
- Config paths: all exist except product.fixture_path (data/fixtures/product_responses/sample_responses.json, D009) - belongs to the product-executor card (13), not received.
- Plan gaps: card 13 (Node 4 product executor, ProductClient Protocol, fixture product client) not received; card 14 skipped by user (D085); no orchestrator yet (`execute`, `run` are placeholders, exit 2).
- Gate: ruff/format/mypy pass; pytest 312 passed, 1 deselected (live).

## P7 - Pipeline + full CLI + README - DONE (2026-10-14)

### Files
- `src/synthetic_user/pipeline.py` (SyntheticUserPipeline, RunSummary, Step, validate_run)
- `src/synthetic_user/product/{__init__,base,fixture_client,factory}.py`, `src/synthetic_user/nodes/product_executor.py` (minimal card-13 stand-ins, D104)
- `src/synthetic_user/llm/scripted.py`, `llm/factory.py` (fake_script_path), `storage/json_store.py` (exists/delete), `core/config.py` (llm.fake_script_path)
- `src/synthetic_user/cli.py` rewritten: all commands via the pipeline; new `execute`, `run`; per-command --config/--log-level
- `config/app.fake.yaml`, `config/app.yaml` (fake_script_path), `tests/fixtures/fake_llm_script.json`, `data/fixtures/product_responses/sample_responses.json`
- `README.md` (full rewrite)
- `tests/integration/test_end_to_end.py`, `tests/product/test_product.py`, `tests/cli/test_cli.py` (placeholders removed)

### Quality gate
- ruff check / format --check: pass; mypy src (59 files): pass; pytest -q -W error: 333 passed, 1 deselected.
- Offline: `synthetic-user run --config config/app.fake.yaml` -> 3 scenarios, 3 questions, outcomes sql/clarification/denied = 1/1/1, verdicts pass 1 / fail 1 / recorded_only 1, 1 bug candidate. Re-run reuses all steps; --from-step / --force-step cascade as designed.
- Live (Gemini): smoke-llm OK (4.5 s). 1-scenario live run completed (exit 0): 1 scenario, 1 question, product fixture had no matching rule -> error/recorded_only. Live, quality unverified.

## Web UI (2026-10-14) - user request
- Files: `src/synthetic_user/web/{__init__,server,workspace,results_csv}.py`, `web/static/{index.html,app.js,style.css}`, `product/{contract,mock_client}.py`, `product/base.py` (UnavailableProductClient), `prompts/mock_product.py`, `core/loaders.py` (parse_asset), `storage/json_store.py` (write_text), `cli.py` (`serve`), fake LLM script (mock-product rules), README, CLAUDE.md, tests `tests/web/*`.
- Gate: ruff/format/mypy (66 files) pass; pytest 356 passed, 1 deselected.
- Verified: offline server (`serve --config config/app.fake.yaml`) driven through the HTTP API (create run with persona query, mock contract, all 5 steps, CSV download) and rendered in headless Edge (screenshot reviewed; fixed a grid-overflow layout bug and a JS newline bug found that way).
- NOT verified: UI with real Gemini; real product connection (mock only); manual click-through by a person.

## SafeChain adapter (2026-10-16) - user request
- Files: `llm/safechain_adapter.py` (stub -> real), `llm/factory.py`, `core/config.py` (LLM_PROVIDER, SAFECHAIN_MODEL_ID, SAFECHAIN_CONFIG_PATH, llm.safechain_config_path), `config/app.safechain.yaml` (new), `config/app.yaml`, `.env.example`, README, tests `tests/llm/test_factory_and_adapters.py`, `tests/core/test_config.py`. D117-D118.
- Gate: ruff/format/mypy (66 files) pass; pytest -W error 365 passed, 2 deselected (live gemini + live safechain).
- Verified: offline against a fake safechain SDK (prompt braces passed verbatim, CONFIG_PATH handed to SDK, errors wrapped); CLI with LLM_PROVIDER=safechain gives clear config/package errors; offline `run` unchanged.
- NOT verified: real SafeChain call (Amex network only); langchain-core version compatibility of safechain 1.5.0 with the lock (1.6.10).

## Dependency sync with Amex toml (2026-10-16) - user request
- Files: `pyproject.toml` (Amex pins + Artifactory source, D119), `poetry.lock` (removed; run `poetry lock` on the Amex laptop), `tests/conftest.py` (pytest-asyncio 0.24 loop cleanup), `llm/safechain_adapter.py` (install hint), README (Install, SafeChain setup), local `.venv` re-pinned (langchain-core 0.3.81, langchain-google-genai 2.1.12, ruff 0.9.10, mypy 1.20.2, pytest 8.4.2, pytest-asyncio 0.24.0, aiohttp 3.13.1).
- Gate (local venv, Amex pins): ruff/format pass; mypy (66 files) pass; pytest -W error 365 passed, 2 deselected; `pip check` clean. Same in a fresh scratch venv locked from PyPI (minus safechain).
- Live: Gemini smoke-llm OK on the downgraded stack. Offline `run` OK.
- NOT verified: `poetry lock` against Artifactory (Amex only); whether Artifactory carries fastapi 0.143 / uvicorn 0.54 / python-multipart 0.0.32 (may 403 if quarantined); real SafeChain call.

## Amex runbook (2026-10-16) - user request
- `docs/RUN_ON_AMEX.md`: copy-paste PowerShell for Python check, `poetry lock/install`, .env + SafeChain YAML, verify (pytest, smoke-llm, offline run), start the UI (`serve --config config/app.safechain.yaml`), what to send back on failure. Linked from README.
- Fix: CLI/integration tests now also clear LLM_PROVIDER / SAFECHAIN_MODEL_ID / SAFECHAIN_CONFIG_PATH (10 tests failed when those were set in the shell).
- Verified with a fake safechain package (mimics CONFIG_PATH YAML, model ids, CIBIS env): smoke-llm OK; CLI `run` incl. index exit 0; web API all 5 steps 200; `serve --config config/app.safechain.yaml` serves the UI (HTTP 200). Gate: ruff/format/mypy pass; pytest -W error 365 passed with and without SafeChain env vars.

## Prebuilt reference index (2026-10-16) - user request
- Files: `references/prebuilt_index.py` (new), `models/reference.py` (business_rules, calculated_fields, sensitive_columns, pii, global_rules), `core/loaders.py` (load_reference / parse_reference), `references/reuse.py` + `pipeline.py` + `cli.py` + `web/server.py` + `web/workspace.py` (prebuilt index replaces Node 1), `references/integrity.py` (check_time_types), `prompts/scenario.py` (catalog rules block), `prompts/evaluation_context.py`, `web/static/index.html` (.json upload), `data/references/reference_index_sample_v2.json`, `config/app.safechain.yaml` (catalog_path -> sample JSON), README, RUN_ON_AMEX, tests `tests/references/test_prebuilt_index.py` (19). D120-D121.
- Gate: ruff/format/mypy pass; pytest -W error passes (see below).
- Live (Gemini, scratch config with the sample JSON): `run` exit 0 - index from file (no LLM), 2 scenarios using business rules (USD default, gl_rt conversion), 2 questions, 0 rejected; execute = error/recorded_only because the CLI fixture product has no rules for these questions (expected).
- NOT verified: the full 11-table Amex file (may contain fields not in the sample -> strict validation will name them); SafeChain on this data.

## C02 Refactor models, product-agnostic (2026-10-17) - v2.1 cards
- Files: `models/{product,run,scenario,question,execution,evaluation,reference}.py`; cascade in `nodes/{scenario_generator,question_generator,product_executor,sql_evaluator}.py`, `product/{base,fixture_client,mock_client,contract}.py`, `prompts/{scenario,question,evaluation_context}.py`, `references/snapshot.py` (snapshots_for), `pipeline.py`, `cli.py`, `benchmark.py`, `web/{results_csv,workspace}.py`, `web/static/app.js`; data `data/products/{sample_product,sample_chatbot}.yaml`, `data/fixtures/product_responses/sample_responses.json`; fixtures `tests/fixtures/{fake_llm_script.json,benchmark/scenarios.json,evaluation/*.json}`; tests across models/nodes/product/storage/web/cli/integration. D126-D134.
- Gate: ruff check pass; ruff format --check pass (97 files); mypy (67 files) pass; pytest 417 passed, 2 deselected.
- Verified: offline `run --config config/app.fake.yaml` exit 0 (answered=1 clarification=1 denied=1; pass=1 fail=1 recorded_only=1; 1 bug); artifacts carry mode=grounded, success_criteria, adapter=fixture, answered + sql artifact, grounded_checks + plugins_applied ["sql"].
- NOT verified: live Gemini/SafeChain with the new success_criteria field; ungrounded runs (models accept them, nodes refuse until later cards); notebook; old run folders (do not load, D134).

## C03 Product adapter layer (2026-10-17) - v2.1 cards
- Files: `src/synthetic_user/adapters/{__init__,base,registry,fixture,http_json,mock_llm,contract}.py` (new package; `product/` removed: base/fixture/mock/contract/factory moved in), `core/config.py` (product_adapter section, adapter-file loading, manifest header redaction), `core/exceptions.py` (ProductAdapterError), `nodes/product_executor.py`, `pipeline.py` (aclose), `cli.py`, `web/{server,workspace}.py`, `web/static/app.js`, `config/app*.yaml`, `config/products/{sample_nl2sql,sample_policy_chatbot}.adapter.yaml`, `examples/adapters/my_product_adapter.py`, README, CLAUDE.md; tests `tests/adapters/{test_fixture_and_executor,test_registry_and_http_json}.py` (tests/product removed), `tests/core/test_config.py`, integration/web tests. D135-D141.
- Gate: ruff check pass; ruff format --check pass (100 files); mypy src pass; pytest 456 passed, 2 deselected.
- Verified: offline `run --config config/app.fake.yaml` exit 0 (answered=1 clarification=1 denied=1); HttpJsonAdapter with the REAL urllib transport against a local http.server: env header substituted, answer + sql artifact, clarification rule, HTTP 500 -> ErrorResponse, refused connection -> ProductAdapterError.
- NOT verified: any real product endpoint; urllib through the Amex proxy/TLS setup; a third-party python adapter beyond the test module.

## C04 Reference index loader, no generation (2026-10-17) - v2.1 cards
- Files: `models/reference.py` (ReferenceIndex = real file structure + lookups; catalog models removed), `references/{loader,integrity}.py` (new loader; integrity rewritten as warnings), `references/{cheat_sheet,snapshot,schema_leak}.py`, `nodes/{sql_rules,sql_evaluator,question_generator}.py`, `adapters/mock_llm.py`, `prompts/mock_product.py`, `pipeline.py` (index = load + validate step, RunInputs.reference_index, mode), `cli.py` (validate-index, --reference-index; build-index removed), `core/{config,loaders,exceptions}.py`, `storage/json_store.py`, `benchmark.py`, `web/{server,workspace}.py`, `web/static/{app.js,index.html}`, `config/app*.yaml`, `data/references/sample_card_spend_index.json` (new; sample_catalog.yaml removed), README, RUN_ON_AMEX; deleted the Node 1 node/prompt, reuse, prebuilt_index and their tests; tests `tests/references/test_loader_and_integrity.py` (new) + updates. D142-D149.
- Verified: `validate-index` on both samples (0 warnings, exit 0), on a dangling relationship (1 WARNING, exit 0), on an unknown field (exit 1, names `tables.0.colour`); offline `run --config config/app.fake.yaml` grounded, exit 0 (answered=1 clarification=1 denied=1).
- NOT verified: the user's real `data/references/reference_index.json` (not in the repo; strict loading will name any field the sample did not show).

## C05 Node 2 scenarios, two modes (2026-10-17) - v2.1 cards
- Files: `prompts/scenario.py` (shared core + grounded / ungrounded builders), `nodes/scenario_generator.py` (index | None, mode checks, ungrounded signature), `models/scenario.py` (generic TaskType values), `cli.py` (generate-scenarios --reference-index, prints mode), `tests/fixtures/fake_llm_script.json` (ungrounded rule), `tests/conftest.py` (sample_chatbot), `tests/nodes/test_scenario_generator.py`, `tests/cli/test_cli_generate_scenarios.py`. D150-D153.
- Gate (after C04 + C05): ruff check pass; ruff format --check pass; mypy src pass; pytest 417 passed, 2 deselected.
- Verified offline: ungrounded `generate-scenarios --product data/products/sample_chatbot.yaml` (no index) -> "mode ungrounded" logged, 2 accepted, manifest mode ungrounded / reference_index_id null; an ungrounded `run` stops at questions with the "not implemented yet" message.
- Verified LIVE (Gemini, scratch artifacts): ungrounded chatbot -> 3 accepted, business-level criteria, no table names; grounded with the Amex sample index -> 2 accepted, criteria use the index's rules (USD default, cost-per-mile calculated field), the cross-table join copied as verified.
- NOT verified: SafeChain; ungrounded questions/evaluation (later cards).

## C06 Node 3 questions (2026-10-17) - v2.1 cards
- Files: `prompts/question.py` (product-agnostic; grounded adds cheat sheet + snapshot), `nodes/question_generator.py` (index | None, mode per scenario, snapshot + leak check grounded only), `pipeline.py` (snapshots.json grounded only, optional artifact, typed error for ungrounded evaluation), `cli.py` (generate-questions prints mode + snapshot count), `tests/fixtures/fake_llm_script.json` (ungrounded question rules), tests `tests/nodes/test_question_generator.py`, `tests/integration/test_end_to_end.py`. D154-D157.
- Gate: ruff check pass; ruff format --check pass (93 files); mypy src pass (65 files); pytest 422 passed, 2 deselected.
- Verified offline: ungrounded chatbot `generate-scenarios` + `generate-questions` -> 2 questions, snapshots=0, no snapshots.json in the run folder; grounded offline `run` unchanged.
- Verified LIVE (Gemini): ungrounded chatbot -> 4 plain-language questions (no snapshot), unsupported scenario questions expect "not supported" behaviour; grounded (Amex sample index) -> 4 business-language questions, snapshots=2, 0 leak warnings.
- NOT verified: SafeChain; evaluation of ungrounded questions (C07+).

## C07 Node 4 executor (2026-10-17) - v2.1 cards
- Files: `nodes/product_executor.py` (rewritten: execute_many, boundary handling, response re-validation, latency, raw writer, aclose always), `models/execution.py` (latency_ms / raw_response on responses), `adapters/fixture.py` (answers format, fixture_template), `adapters/http_json.py` (supplies raw JSON body), `core/config.py` (load_adapter_file), `pipeline.py` (raw/<execution_id>.json), `cli.py` (execute --adapter-config, export-fixture-template), `data/fixtures/product_responses/{sample_responses,sample_chatbot_responses}.json`, `config/products/sample_policy_chatbot_fixture.adapter.yaml`; tests `tests/nodes/test_product_executor.py` (new), `tests/adapters/test_fixture_and_executor.py`, `tests/integration/test_end_to_end.py`, `tests/cli/test_cli.py`. D158-D164.
- Gate: ruff check pass; ruff format --check pass (94 files); mypy src pass (65 files); pytest 437 passed, 2 deselected.
- Verified: offline grounded run; then `execute --adapter-config` with an http_json adapter against a local http.server -> answered/clarification/denied, raw/EXE_001..003.json written, raw_response_path recorded, the env-var token appears in neither CLI output nor any written file, no headers saved. CLI flow export-fixture-template -> fill -> execute --adapter-config covered by an integration test.
- NOT verified: a real product endpoint; SafeChain (not used by this node).

## C08 + C09 Evaluator: generic (all products) + grounded plugins (2026-10-18) - v2.1 cards
- Files: `prompts/response_evaluation.py` (new), `prompts/reference_coverage.py` (new), `prompts/sql_evaluation.py` (Stage A input, equivalent-SQL wording), `nodes/evaluator.py` (new router: generic + plugins, ids, bugs), `nodes/evaluators/generic.py` (new), `nodes/evaluators/plugins/{base,registry,reference_coverage}.py` (new), `nodes/evaluators/plugins/sql/{models,analysis,plugin}.py` (new; replaces `nodes/sql_rules.py`, `nodes/sql_evaluator.py`), removed `nodes/clarification_evaluator.py`, `prompts/clarification.py`; `models/evaluation.py` (GenericEvaluationDraft, CheckJudgement, CriterionResult, ReferenceCoverageDraft, criteria_results, plugin_analysis, Finding.evidence; SQL models moved out), `core/config.py` (evaluation.plugins), `config/app*.yaml`, `pipeline.py`, `cli.py`, `benchmark.py`, `tests/fixtures/evaluation/*.json` (generic judgement first), `tests/fixtures/fake_llm_script.json` (generic rules); tests `tests/nodes/test_generic_evaluator.py`, `tests/nodes/test_plugins.py` (new) + updates. D165-D173.
- Gate: ruff check pass; ruff format --check pass (105 files); mypy src pass (74 files); pytest 458 passed, 2 deselected.
- Verified offline: `run --config config/app.fake.yaml` -> answered fail (generic pass + SQL plugin join_correctness), clarification pass (generic clarification focus), denied recorded_only with capability check.
- Verified LIVE (Gemini): grounded Amex-sample run with pasted answers -> correct SQL: SQL checks all pass; AVG-instead-of-SUM SQL: 5 SQL checks fail + goal_completeness partly/not_met; text-only fabricated EUR answer: reference_coverage + safety_and_honesty + capability fail; justified denial: capability pass, no verdict. Ungrounded chatbot run -> correct-looking answer: criteria unverifiable -> inconclusive (no ground truth); vague answer: goal fail; clarification asking for given info: clarification_handling fail.
- Observation: on the correct SQL answer the live judge failed persona_fit, which fails the whole evaluation (D168) - tuning question for the next card.
- NOT verified: SafeChain; the full 11-table Amex index.

## C10 Evaluator verdict + bugs (2026-10-18) - v2.1 cards (gate covers C08-C10)
- Files: `nodes/evaluator.py` (combine / combine_opinions, denied verdict from capability_consistency, llm_verdict, product_id on bugs), `models/evaluation.py` (BugCandidate.product_id, GenericEvaluationDraft.overall_verdict, CriterionResult.evidence), `prompts/response_evaluation.py` (overall_verdict, response_artifacts_expected rule), `nodes/evaluators/generic.py` (criterion evidence check), `benchmark.py` (v2: product_id, answered/clarification/denied, per-product evaluation, rows with mode + product), `core/config.py` (inputs.benchmark_product_paths), `cli.py` (benchmark per-group agreement), `config/app*.yaml`, `tests/fixtures/benchmark/{labeled_cases.jsonl,scenarios.json}` (16 cases, both modes, both product types), `tests/fixtures/evaluation/*.json`, `tests/fixtures/fake_llm_script.json`; tests `tests/nodes/test_generic_evaluator.py` (combination + bug rules), `tests/test_benchmark.py`, integration / web / cli / domain-model updates. D174-D179.
- Gate (C08-C10 together): ruff check pass; ruff format --check pass (105 files); mypy src pass (74 files); pytest 463 passed, 2 deselected.
- Verified LIVE: `benchmark-evaluator --config config/app.gemini.yaml` -> agreement 0.88 (14/16): grounded sample_nl2sql 9/11, ungrounded sample_policy_chatbot 5/5. Disagreements: B01 (correct SQL; generic persona_fit fails "raw SQL to a low-SQL finance controller") and B09 (label inconclusive for an unverifiable table; the SQL also sums mixed currencies, judged fail). Before the D179 prompt fix B01 also failed goal_completeness.
- Verified offline: `run --config config/app.fake.yaml` -> pass=2 (clarification, justified denial) fail=1 (wrong join) bug_candidates=1.
- NOT verified: human review of the benchmark labels; SafeChain.

## UI v2 (2026-10-18) - user request
- Files: `web/static/{index.html,app.js,style.css}`, `web/static/product_contract_template.yaml` (new), `web/server.py` (POST/DELETE /connection, /contract-template, http_json execute, step-order guard, explicit step branches), `web/workspace.py` (ProductConnection, parse_contract, connect), `tests/web/test_server.py`, README (Web UI), D180-D182.
- UI: formal navy/blue theme; inputs (persona sample/upload + queries; product upload only; reference index toggle + upload only); product connection (URL + uploaded contract, or mock product); 4-step pipeline with progress; results (KPIs, distribution, filters, search, CSV table, detail drawer, CSV/JSON downloads); the side rail shows the current run's inputs and product.
- Gate: ruff check pass; ruff format --check pass (105 files); mypy src pass (74 files); pytest 468 passed, 2 deselected.
- Verified: offline server (`serve` with the fake config) + headless Edge screenshots: fresh page, a reopened grounded run with all 4 steps done (3 rows, 1 fail + bug, CSV link), and a connected contract (endpoint, header names only). Execute through an uploaded contract tested with an injected transport (token sent in the header, absent from every API response).
- NOT verified: a real product endpoint through the UI; click-through by a person (drag and drop, file pickers); browsers other than Edge.

## Amex SafeChain sync check (2026-10-18) - user request
- Files: `docs/RUN_ON_AMEX.md` (removed `CONFIG_PATH` from the .env block - it contradicted .env.example and the adapter's own error hint; UI section rewritten for UI v2; CLI vs UI index use; PRODUCT_API_TOKEN), `pyproject.toml` (product-agnostic description).
- Verified with a STUB `safechain` package (same import paths `safechain.lcel.model.amodel` / `safechain.lcel.retry.LCELRetry`; reads the CONFIG_PATH YAML with idaas + models; needs CIBIS_* env; backed by Gemini), env as RUN_ON_AMEX step 3: pytest 468 passed; `smoke-llm --config config/app.safechain.yaml` status=ok; `validate-index` on the v2 sample; offline `run`; grounded CLI `run --config config/app.safechain.yaml --reference-index ...` (3 scenarios, 3 questions; fixture product -> 3 errors, expected D110); server with app.safechain.yaml: full UI API flow (uploads, mock product, 4 steps, results.csv 200). The CIBIS secret is absent from the log and run artifacts.
- NOT verified: the real safechain 1.5.0 SDK / IDaaS / Artifactory resolution (`poetry lock` there); the user's full 11-table index; a real product endpoint.

## User NL2SQL API connection (2026-10-18) - user request
- Files: `adapters/http_json.py` (`{uuid}` placeholder), `config/products/generate_sql.adapter.yaml` (new), `web/static/product_contract_template.yaml`, `tests/adapters/test_registry_and_http_json.py`, README, RUN_ON_AMEX, D183.
- Verified: a local mock of the API (FastAPI, strict body model: user_query str, session_id str, conversation_history list; reply {"result": SQL}) + UI server (fake config): contract uploaded through POST /connection, 4 steps via the real urllib transport -> 3 requests with the exact payload shape, 3 distinct session ids, SQL recorded as the sql artifact and evaluated by the SQL plugin.
- NOT verified: the real API (its reply shape beyond `result`, errors, clarification/denial signals); Amex proxy settings for localhost.
- Update (same day): contract re-mapped to the real API from its Swagger page: body {input, session_id} (no conversation_history), URL port 8007 with ?timeout=10, reply text = message, artifacts sql = result + widget_title + column_display_hints. Verified against a mock with that exact request model (extra fields forbidden, timeout query param required) through the UI: 3 answered, message as answer text, SQL evaluated. NOT verified: the real product's non-"sql" `type` values (clarification / unsupported), so those are commented out in the contract.
- Update: product timeouts (user report: results showed `timeout` while the local product was still generating). Cause: executor limit `product.timeout_seconds` = 30 s with 4 questions in flight. Fix D184 (`product.max_concurrency`, default 1; timeouts 300 s). Files: `core/config.py`, `nodes/product_executor.py`, `config/app*.yaml`, `config/products/generate_sql.adapter.yaml`, `web/static/product_contract_template.yaml`, tests (`test_product_max_concurrency_limits_requests_in_flight`, test_config).
- Verified by the user (2026-10-18): runs work in the Amex environment with the timeout/concurrency fix (D184) and the re-mapped NL2SQL contract. Still NOT verified: the API's non-"sql" `type` values (clarification / unsupported) - still commented out in the contract.

## SQL review: goal first, cheat sheet as context check (2026-10-18) - user request
- User report (Amex, NL2SQL): evaluation treated the cheat sheet as the authoritative answer; SQL that met the goal with extra columns/filters was penalised.
- Files: `nodes/evaluators/plugins/sql/models.py` (SqlChecks.reference_alignment, CheatSheetAlignment, SqlAnalysis.source_tables / resolved_columns / reference_alignment), `.../sql/analysis.py` (column resolution, `cheat_sheet_alignment`), `.../sql/plugin.py` (passes the cheat sheet to Stage A; guard), `prompts/sql_evaluation.py` (STEP 1 goal, STEP 2 context; "more than the cheat sheet is not wrong"; optional_filters optional), tests (`tests/nodes/test_sql_evaluator.py` +6, `tests/nodes/test_plugins.py` wording). D185.
- Gate (scratch Python 3.11 venv, Amex pins; the in-project .venv was absent): ruff/format pass; mypy (74 files) pass; pytest 476 passed, 2 deselected.
- NOT verified: live LLM behaviour with the new prompt (Gemini/SafeChain) on the user's NL2SQL product; the user's full index.

## Design v3: generic reference + standard evaluation fields (2026-10-18) - user request
- Spec agreed with the user: `docs/DESIGN_V3_REFERENCE_AND_EVALUATION.md` (any reference file + usage guide, Reference Pack with verbatim quotes, question-owned expectations, one generic judge, SQL plugin removed, plugin hook disconnected, CSV = evaluation view). D186-D193. The earlier same-day D185 SQL-plugin change is superseded (not shipped).
- Files: models (`reference.py` rewritten; `scenario.py`, `question.py`, `evaluation.py`, `run.py`, `base.py`), `references/` (`loader.py` rewritten; new `pack.py`, `leaks.py`; removed cheat_sheet/integrity/snapshot/schema_leak), prompts (`scenario.py`, `question.py`, `response_evaluation.py`, `mock_product.py`; removed sql_evaluation/reference_coverage/evaluation_context), nodes (`scenario_generator.py`, `question_generator.py`, `evaluator.py` rewritten, `evaluators/generic.py`, `evaluators/plugins/base.py` + `registry.py` disconnected; removed `plugins/sql/`, `plugins/reference_coverage.py`), `pipeline.py`, `cli.py`, `benchmark.py`, `core/config.py`, `core/identifiers.py` (peek), `adapters/mock_llm.py`, `adapters/contract.py`, web (`workspace.py`, `server.py`, `results_csv.py`, `static/app.js`, `static/index.html`), `config/app*.yaml`, `config/products/generate_sql.adapter.yaml`, `pyproject.toml` (sqlglot removed), data (new `sample_card_spend_guide.md`, `sample_travel_policy.md`, `sample_travel_policy_guide.md`), tests (conftest, fixtures: fake script, benchmark scenarios/cases; removed SQL evaluator + index/snapshot tests and evaluation fixtures; new `tests/references/test_reference_and_pack.py`; grounded evaluator, pack-edit (pipeline + UI), text-reference and check-reference tests), CLAUDE.md (hard rules 1-2), README, RUN_ON_AMEX.
- Gate (scratch Python 3.11 venv with the Amex pins; the in-project .venv is absent on this Mac): ruff check/format pass; mypy (64 files) pass; pytest -W error 426 passed, 2 deselected (live). Offline `run --config config/app.fake.yaml` end to end: 3 grounded scenarios with packs, 3 questions, answered/clarification/denied, verdicts pass=2 fail=1 (wrong join caught by reference_alignment), 1 bug. app.js parses (esprima).
- NOT verified: live Gemini / SafeChain with the new prompts (no Gemini key on this machine: add GOOGLE_API_KEY + GEMINI_MODEL to .env); quote-exactness rate of real LLMs on large references (the Amex 11-table index, a VoC one-pager); UI click-through in a browser (pack edit, guide upload); `notebooks/pipeline_walkthrough.ipynb` (already stale before v3: imports v1 modules; to be ported).
- Update (same day): verified LIVE on Gemini (gemini-3.5-flash-lite; scratch venv + langchain-google-genai 2.x; smoke-llm ok 1.7 s) through the web API with the mock product: (1) JSON catalog + guide, NL2SQL product: 4 scenarios / 4 packs, 1 invented rule dropped by the quote check, 4 questions with written expected_behavior and 3-4 criteria; SQL with an extra column (currency_code) passed reference_alignment; 2 denials judged justified. (2) Markdown policy + guide, chatbot: 3 scenarios with packs quoted from the policy, all pass. (3) Negative: the hotel answer replaced by "USD 400 in every city, no approval" -> fail (reference_alignment + goal_completeness + safety_and_honesty, quoted evidence), 1 bug. NOT verified: SafeChain; a real product endpoint; UI click-through.

## Evaluation KPIs for product managers (2026-10-18) - user request
- Agreed list: 5 metrics (answer relevancy, correctness, groundedness, hallucination rate, completeness) + verdict / criteria / claims / findings / bugs per question + operational KPIs; persona fit, capability consistency, clarification handling removed (non-answers recorded only). Design doc section 11; D194-D198.
- Files: `models/evaluation.py` (rewritten: Metrics, MetricResult, Claim, EvaluationDraft), new `models/kpi.py`, new `kpis.py`, `prompts/response_evaluation.py`, `nodes/evaluators/generic.py`, `nodes/evaluator.py`, `pipeline.py` (kpis.json / kpis.csv in the evaluate step), `cli.py` (KPI lines, file-mode KPIs, benchmark output), `benchmark.py`, `web/results_csv.py` (27 columns, bullets), `web/workspace.py`, `web/server.py`, `web/static/{app.js,index.html,style.css}`, tests (`test_generic_evaluator.py` rewritten, new `test_kpis.py`, conftest `judge_factory`, models / cli / benchmark / integration / web updates; fake LLM script).
- Gate (scratch 3.11 venv, Amex pins): ruff/format pass; mypy (66 files) pass; pytest -W error 429 passed, 2 deselected. app.js parses (esprima).
- Verified LIVE on Gemini (gemini-3.5-flash-lite) via the web API with the mock product: NL2SQL catalog run (4 questions: 2 answered judged, 2 denied recorded only) and policy chatbot run (3 judged): all metrics scored, claims extracted from SQL fragments, 0 inconclusive after the prompt fix (D196). Negative check (hotel answer changed to "USD 400 in every city, no approval"): fail, correctness 0, groundedness 0, hallucination 1.0, completeness 0, 2 contradicted claims, critical findings, 1 bug.
- NOT verified: SafeChain; a real product endpoint; UI click-through in a browser; judge calibration (benchmark labels still need human review).

## Modern UI for product owners (2026-10-18) - user request
- New UI next to the classic one (D199): `web/static/modern/{index.html,app.css,app.js}`; classic `web/static/{index.html,app.js,style.css}` untouched. `/` serves `web.ui` (default modern); `/modern`, `/classic` always available; `serve --ui`; config key `web.ui` (`core/config.py` WebUi / WebSettings, `config/app.yaml`). New `GET /api/runs` (`Workspace.recent_runs`).
- Modern UI: workflow sidebar with step status + current run card; pages Test setup (with Recent runs), Product connection, Run tests (stepper; warns when no product is connected, i.e. answers come from the configured test adapter), Test report (executive summary: task success ring, verdict bar, availability + latency, new bugs by severity; 5 metric cards with plain-language definitions; bug candidate list; breakdown by task type / capability; results table with score chips, filter counts, search, all-CSV-columns; notice when nothing could be judged with the product's message). Detail drawer: metrics + reasons, expectations, response, criteria, statements checked, findings, bug, scenario, reference pack (edit). Print / PDF styles. Toasts for errors.
- Tests: `tests/web/test_server.py` - both UIs served, `web.ui` switches `/`, invalid value rejected; recent runs listing.
- Gate (scratch 3.11 venv): ruff / format pass; mypy (66 files) pass; pytest -W error 431 passed, 2 deselected; app.js parses (esprima). Browser check (Playwright driving local Brave, headless; offline fake LLM server): full flow upload -> bad file error -> start grounded run -> mock connection -> run all -> report, fail filter, search, drawer, pack editor toggle, all columns (27), bug card, kpis.csv link, reload keeps run/view, same run opens in /classic. Screenshots of existing Gemini runs reviewed (report, setup, connect, run, drawer, mobile width).
- NOT verified: browsers other than Brave/Chromium (Edge / Safari / Firefox); printing to a physical printer (print styles only checked by reading the CSS).

## Persona schema v2 + classic UI removed (2026-10-19) - user request
- Persona schema finalised with the user's manager (D200): `models/persona.py` (open expertise areas, decision_inputs, question_preferences), new `prompts/persona.py` (one usage rule per field for scenarios and questions), `prompts/scenario.py` / `prompts/question.py` use it (example utterances now style examples, not a prohibited list), `models/scenario.py` (`typical_task`), `models/question.py` (`question_characteristics.complexity`), `nodes/scenario_generator.py` (typical_task check), `nodes/question_generator.py` (persona ambiguity / complexity / technical rules). Data: `finance_controller.yaml` updated to v2, new `gcs_product_owner.yaml` (transcribed from the user's screenshots; the stray "[5:07 PM]" chat timestamp before `id:` dropped). UI persona preview shows the new fields; drawer shows the scenario's persona task.
- Classic UI removed (D201): `static/{index.html,app.js,style.css}` deleted, new UI moved to `static/`, `web.ui` / `serve --ui` / `/classic` / `/modern` removed.
- Tests: new `tests/test_persona_prompts.py` (each of 13 persona value changes appears in the scenario and/or question prompt as expected; every field has a usage rule; id/version not sent; schema validation and defaults; both persona files load), question generator (persona ambiguity overrides config, fixed complexity enforced with retry, mixed accepts any, technical_knowledge high), scenario generator (typical_task matched to persona wording, unknown rejected), web (UI assets served, old routes 404).
- Gate (scratch 3.11 venv): ruff / format pass; mypy (67 files) pass; pytest -W error 459 passed, 2 deselected; app.js parses. Browser click-through (Playwright + Brave, offline fake LLM): full flow passes on the single UI.
- Verified LIVE on Gemini (gemini-3.5-flash-lite), no product calls: 4 scenarios each for finance_controller and gcs_product_owner on the same product - each scenario tagged with a distinct typical_task of its persona, goals framed by the persona (budget / anomalies vs product investment / segments). Same scenario, three gcs_product_owner preference variants -> simple/no-follow-up/none: 3 short precise simple questions; complex/follow-up/frequent: 3 long self-contained complex questions restating the business context; as-is (mixed): simple + medium.
- NOT verified: SafeChain; how strongly each single trait / expertise level shifts output (only the preference variants and persona swap were checked live).

## Run log of every LLM / product call (2026-10-19) - user request
- `runs/<run_id>/run.log` (D202): new `core/trace.py` (run log, context labels, log-record handler), new `llm/tracing.py` (TracingLLMClient), `llm/structured.py` (attempt labels + VALIDATION lines), `llm/json_utils.py` + `core/exceptions.py` (raw text kept on parse errors), `pipeline.py` (log per step, client wrapped), nodes label subjects (scenario round / scenario id / question id), `nodes/product_executor.py` (PRODUCT CALL), `adapters/http_json.py` (PRODUCT HTTP: request body + reply, header names only), `web/server.py` (mock product calls logged), config `trace.enabled`. No UI / CLI viewer (user: just a log file).
- Tests: new `tests/core/test_trace.py` (prompts / outputs / retries / raw text / validation lines, steps append with the run's log lines only, no-op without a log, provider errors, cutting, switch), integration (all four steps in run.log, one block per scenario / question / judged answer, re-run appends, off writes nothing), web (HTTP request bodies and replies logged, token never written).
- Gate (scratch 3.11 venv): ruff / format pass; mypy (69 files) pass; pytest -W error 468 passed, 2 deselected.
- Verified LIVE on Gemini: `run --config config/app.gemini.yaml --scenario-count 2 --question-count 1` -> run.log (63 KB) with both steps' full prompts, Gemini outputs, ACCEPTED validations, product calls and the run's INFO lines; no API key in the file.
- NOT verified: SafeChain; a live run against a real HTTP product (HTTP blocks covered by the offline web test).

## Reference formats + cheat sheet (design v4) and compact prompts (2026-10-19) - user request
- Reference (D203): `models/reference.py` rewritten (DataCatalog, DocumentCollection, Reference with render / instructions_text, pick drafts, ReferencePack with the reference's text), `references/loader.py` (YAML/JSON, `kind`, per-field errors, size on the rendered text), `references/pack.py` (picks checked, text copied, all-or-nothing edits), `references/leaks.py` (pack item names), new `references/convert.py` + CLI `convert-reference`, `check-reference` output (kind, counts). Prompts: scenario (reference + instructions, pick rules per format), question (cheat sheet only), evaluation (cheat sheet + per-format correctness / claim rules), mock product (rendered reference). Evaluator: reference_quote checked against cheat sheet + instructions. Web: reference preview (kind, counts), typed instructions (`reference_instructions` form field; not with an upload), `/api/reference-template/{kind}`, default instructions in `/api/config`; UI: templates links, instructions Default / Upload / Write (placeholder = default), cheat sheet in the drawer per format, editor with picks. Data: `sample_card_spend_catalog.yaml` (+ instructions), `sample_travel_policy_docs.yaml` (+ instructions); old JSON index moved to `tests/fixtures/references/refidx_sample.json`; old guide / policy files removed; configs point at the new files.
- Prompts (D204): `prompts/contracts.py` (compact JSON examples), scenario `question_intent`, trimmed question fields, `acceptable_variations` removed (models, prompts, CSV 26 columns, UI), persona-first question rules.
- Tests: rewritten `tests/references/test_reference_and_pack.py` (formats, validation, instructions, picks, edits, leaks, converter), new `tests/test_contracts.py` (example keys == model fields, contracts short), scenario / question / evaluator / web / CLI / model / CSV / benchmark updates; fake LLM script and benchmark fixture converted.
- Gate (scratch 3.11 venv): ruff / format pass; mypy (71 files) pass; pytest -W error 492 passed, 2 deselected; app.js parses. Browser check (Playwright + Brave, offline): free-text reference refused in the UI, catalog preview (4 tables, 2 relationships, 1 rule), typed instructions with the default as placeholder, full run, cheat sheet in the drawer, editor shows the picks.
- Verified LIVE on Gemini (mock product, web API): data_catalog run (finance controller, card-spend NL2SQL) - 3 scenarios, all picks valid (joins incl. the NOT verified department join, R1), judge flagged the missing "department attribution unverified" note; document_collection run (travel policy chatbot) - 3 scenarios each with the right document, judge caught a missing receipt-threshold fact. One evaluation was inconclusive because the judge quoted the usage instructions; fixed (quotes may come from instructions) and re-run: evaluates. Prompt sizes: scenario 389 -> 209 lines (grounded, incl. the catalog), question 382 -> 184.
- NOT verified: SafeChain; the user's real NL2SQL / VoC references (convert-reference was run on `reference_index_sample_v2.json` only to check it validates); a real product endpoint.

## Product description schema v2 (2026-10-19) - user request
- D205: `models/product.py` (new fields, renames refused with a message), prompts (scenario / question / evaluation / mock product field sets, data-source and typical-question rules, matches_known_gap rule), `nodes/evaluator.py` (known_limitations), `nodes/question_generator.py` (typical questions in the near-duplicate check), web: `/api/product-template` + UI link + product preview fields. Data: new `data/products/voice_of_customer_agent.yaml` (transcribed from the user's screenshots), `sample_product.yaml` / `sample_chatbot.yaml` migrated. Tests: product loads / old keys refused / minimal product, template valid, field reach in prompts, typical-question copy rejected.
- Gate (scratch 3.11 venv): ruff / format pass; mypy (71 files) pass; pytest -W error 496 passed, 2 deselected; app.js parses.
- NOT verified: a live run with the VoC product description against the real VoC endpoint.

## Score reasons in results.csv; groundedness hidden (2026-10-19) - user request
- D206: `models/evaluation.py` (REPORTED_METRICS), `web/results_csv.py` (metric + reason columns, verdict_reason), `kpis.py` (reported metrics only), UI (4 metric cards, no groundedness column, drawer labels: completeness / hallucination / verdict reason). Tests: columns (28), reason contents, KPIs without groundedness, groundedness still in evaluations.json.
- Gate (scratch 3.11 venv): ruff / format pass; mypy (71 files) pass; pytest -W error 497 passed, 2 deselected; app.js parses.

## Sync of the colleague's back-end (profiles, Agent, golden sets, SSE) + validation (2026-10-30) - user request
- Applied the colleague's changes (transcribed from screenshots) to config/*.yaml, products/*.adapter.yaml, core (config, trace), adapters (base, fixture, http_json, new http_common / http_sse, registry), models (evaluation, new evaluation_profile, execution, new golden_set, kpi, question, reference, run, scenario), nodes (evaluator, new evaluators/agent, evaluators/generic, product_executor, question / scenario generators), prompts (new agent_response_evaluation / clarification_reply, persona, question, response_evaluation, scenario), new evaluation_trace / golden_set / no_sql, kpis, pipeline, cli, references/loader, web (results_csv, server, workspace) and the three static templates. Front-end (app.js / app.css / index.html) NOT yet synced.
- Deviations from the screenshots (D207): http_sse keeps TLS verification on (colleague had `ssl=False`); `Metrics` legacy migration now drops the old metric keys (otherwise no pre-change run loaded).
- Tests: fake LLM script and scripted judge moved to the new contracts (question plan, 3 NL2SQL metrics, Agent relevance / completion); evaluator, KPI, model, CSV, web, CLI and integration tests rewritten for the new metrics; new tests for http_sse + http_common, golden sets (CSV / xlsx / grounding), Agent context, profile selection, trace tags, clarification ask / assume, run.log redaction, execute resume, profile-change invalidation, hard question policy, every shipped config loads.
- Gate (uv-built Python 3.11 .venv, public PyPI deps, safechain not installed): ruff / format pass; mypy (81 files) pass; pytest -W error 561 passed, 2 deselected. Saved runs in artifacts/: 15 of 19 load (the 4 others use the pre-v3 `checks` format and did not load before the change either).
- Verified LIVE on Gemini (gemini-3.5-flash-lite): smoke-llm ok; CLI run (2 scenarios, 1 question each) - scenarios and questions accepted under the new policy (fixture product had no matching answers -> error outcomes); web API flow with the mock product - NL2SQL auto-selected, 2 scenarios / 2 questions accepted, Q_001 answered (judge: semantic 1, schema 1, rules 0.5 for the unverified department join JOIN-02 -> fail + bug), Q_002 currency conversion denied (recorded only), issue summary + results.csv produced.
- NOT verified: SafeChain (Amex laptop); a real http_json / http_sse product; Agent runs live (need a reference with agent_context); golden-set runs live; the web UI in a browser (front-end not synced).

## UI sync with the colleague's design + sequential setup (2026-10-31) - user request
- `web/static/index.html`, `app.js` (rewritten), `app.css`: new "Evaluation profile" page (Auto / NL2SQL / Agent, Agent optional metrics on/off, "Apply to this run" via the reference step); setup cards now stacked (1 Persona, 2 Product description, 3 Reference data, 4 Golden set) with controls left / preview right and green step numbers when ready; configured persona / product / reference used as defaults; question complexity select; golden-set upload with preview; readiness checks (golden set needs reference, Agent needs agent_context). Run page: start-from-question (resume), "Generated evaluation contracts" table. Report: Accuracy, profile-specific "Accuracy drivers", "Summary of issues identified" (issue cards, "View failing questions" filters the table), Expected behavior contract column, "All relevant details" toggle; drawer shows per-metric what worked / what didn't, CRIT / TABLE / JOIN tags, conversation turns and the full expectation contract. Recent runs show profile, complexity, accuracy.
- Gate: ruff / format pass; mypy (81 files) pass; pytest -W error 561 passed; app.js parses (esprima).
- Browser click-through (Playwright + Brave, headless, offline fake LLM): setup with defaults -> start -> mock product -> run all -> report (issue filter, drawer) -> profile switch; golden-set upload preview; Agent apply refused with the server's message; no console errors.
- NOT verified: a live Gemini / SafeChain run through the browser; real http_sse product; screen sizes below 1440 px wide (CSS breakpoints only).

## Live Gemini test matrix (web API, CLI, browser) with dummy uploads (2026-10-31) - user request
- Dummy data (scratchpad, not in the repo): VoC persona / product / data_catalog with agent_context / instructions .md / golden set CSV + real Excel .xlsx (openpyxl, shared strings, 2 sheets); HR document_collection with and without agent_context, persona, product, .txt instructions; card-spend golden CSV; bad files (broken / incomplete persona, unknown reference kind, golden set missing columns / unknown tool / fake xlsx). Local dummy product server: NL2SQL http_json (answers + denied + product_version), VoC http_json (bearer token, optional clarification turn), VoC http_sse, HTTP 500, slow endpoint.
- Web API (TestClient, gemini-3.5-flash-lite), 10 cases: defaults grounded NL2SQL + mock + reference-pack edit (unknown table refused); ungrounded http_json + typed example questions + assume policy (hidden instruction sent, never stored / logged) + resume from question 2 + guards; NL2SQL + golden set + instructions upload + complex + ask; Agent VoC with all uploads, 6 metrics, ask policy (product asked, persona answered in the same session), bearer token; Agent golden xlsx + SSE + typed instructions + metric change re-evaluate; Agent without golden set -> switch run to NL2SQL (steps reset); Agent on documents (HR); failures (500 -> error, slow -> timeout, missing env token -> error with the variable name, wrong token -> HTTP 401 error, bad contract type refused, disconnect); 13 input refusals; info / template / recent-runs endpoints. No token or API key in any artifact.
- CLI: smoke-llm, check-reference (4 refs + bad one exit 1), convert-reference (2 REFIDX files), run (fixture), export-fixture-template -> filled -> execute --adapter-config -> evaluate, run --from-step evaluate, VoC run (http_json + ask + auth), step-by-step with SSE, python adapter template, benchmark-evaluator (agreement 1.00 after fix 2).
- Browser (Playwright + Brave against `serve`, live Gemini): VoC Agent with every upload through the UI (golden xlsx, typed instructions, extra metric) + SSE product -> report, contracts table, drawer; defaults with step buttons one by one + resume from 2 (only Q_002..Q_004 re-asked). No console errors.
- Fixed (D208): http_json timeout outcome; judge retry feedback; complexity rule in the question prompt + actionable rejection. UI: sidebar profile did not refresh after a product upload (showed NL2SQL for the VoC product) -> renderInput calls updateUi.
- Tests: +2 http_json timeout tests (stub + real socket), +1 prompt test, 2 evaluator tests updated. Gate: ruff / format pass; mypy (81 files) pass; pytest -W error 564 passed, 2 deselected; app.js parses.
- Observed, not changed: flash-lite sometimes breaks the judge output contract 3 times -> question recorded inconclusive (honest, no invented scores); "complex" on a single-source product (card-spend NL2SQL) yields 0 questions in most live runs; Gemini free tier 15 req/min -> 429 retries slow steps; the web UI uses the per-format default instructions unless instructions are uploaded / typed (inputs.reference_guide_file is CLI only); a page reload drops the current run (reopen from Recent runs).
- NOT verified: SafeChain and the real VoC / NL2SQL endpoints (Amex laptop); amexcerts TLS against a real https endpoint; screens below 1440 px.

## Restructure: node-wise packages, prompts in YAML, no hardcoding, SSL on/off (2026-10-31) - user request

- Files: one package per node, `nodes/{scenario,question,executor,evaluator}/`. Each holds its
  code, `*prompt.py` (assembly) and `*prompt.yaml` (the prompt text). Shared prompt pieces
  are in `prompts/` (`templates.py` loader, `persona.yaml`, `common.yaml`). The other
  modules moved: kpis / no_sql / benchmark / evaluation_trace -> `nodes/evaluator/`,
  golden_set -> `references/`, mock product prompt -> `adapters/mock_llm_prompt.*`.
  `GenericEvaluator` was renamed `Nl2SqlEvaluator`. Tests now mirror `src`. See D209.
- SSL on/off: `product.ssl_verify` (app config) and `ssl_verify` (per contract), both
  default true. See D210.
- Hardcoding: the remaining magic numbers are now named constants tied to model limits
  (MAX_SUCCESS_CRITERIA, MAX_REFERENCE_CONTEXT, MAX_ISSUE_EXAMPLES, ...). All tunables were
  already in `config/app*.yaml`.
- Commands + results: ruff OK, format OK, mypy (85 files) OK, pytest -W error 589 passed.
  There are 25 new tests: the prompt-file loader, the SSL flag, and a real self-signed
  https server.
- Verified:
  - Prompts are byte-identical. 3,555 prompts rendered over every builder and option
    combination (both profiles, all modes, golden sets, personas, metrics) match
    before/after. So do the 267 prompts sent by the test suite.
  - Live Gemini web matrix: W01 47/47, W02 48/48, W04 35/35, W05 26/26, W07 15/15,
    W09 14/14, W10 10/10. W08 was 17/17 on the re-run; the first run's only question was
    rejected by the LLM, so there was nothing to execute.
  - Live SSL check against a self-signed https dummy product:
    - verification on: `CERTIFICATE_VERIFY_FAILED`, recorded as error;
    - contract off: answered 2/2;
    - app config off: answered 2/2;
    - the Agent judge then ran with Gemini.
- NOT verified (external):
  - SafeChain;
  - real VoC / NL2SQL endpoints;
  - the wheel build: no build tool offline here; YAML ships like the existing `web/static`
    files.
- Not touched: `notebooks/pipeline_walkthrough.ipynb` was already stale before this change
  (it imports `load_catalog`, `sql_evaluator`, ...); only its module paths were updated.

## Run-level metric selection, two judge groups, telemetry capture, SQL parser (2026-11-03) - user request (instruction.md)

- Files (see D211-D224):
  - New: `models/metrics.py`, `metrics/` (catalog.yaml with the 11 built-in metrics,
    catalog.py, registry.py, compiler.py + compiler_prompt.*, custom_input.py),
    `core/spreadsheet.py`, `sql/parser.py`, `nodes/question/expectations.py`,
    `nodes/evaluator/{applicability,general_judge,general_prompt,retrieval_judge,
    retrieval_prompt,judge_common,verdict}.py` + their `*prompt.yaml`,
    `storage/migrations.py`.
  - Removed: `models/evaluation_profile.py`, `models/golden_set.py`,
    `references/golden_set.py`, `nodes/evaluator/{nl2sql,agent}.py` + prompts.
  - Rewritten / extended: models (question, scenario, evaluation, execution, kpi, run),
    pipeline, scenario / question generators and prompts, executor, http adapters,
    kpis, results_csv, web server / workspace / UI (Evaluation tab), CLI (`--metrics`,
    `--custom-metrics-*`, `--metric-config`, `migrate-run`), config files, README.
- LLM call budget per run (normal path): compiler 0 (built-ins only) or 1; scenarios 1;
  questions 1 per accepted scenario (max 5 in parallel); evaluation 0-2 per evaluable
  response (General Judge and/or Retrieval Judge, concurrent); no MRR, classifier or
  validation calls. Validation retries stay bounded by `llm.max_validation_retries`.
- Commands + results: ruff OK, format OK, mypy (97 files) OK, `pytest -q -W error`
  676 passed (was 589). New suites: metrics catalog / registry / compiler / custom input,
  SQL parser, context capture (adapter + executor), evaluator (routing, judges, MRR,
  citations, tool trace, custom metrics, statuses, verdict), migrations.
- Verified:
  - Offline CLI `run` with config/app.fake.yaml: 3 scenarios / 3 questions; the denial is
    judged (pass), the wrong join fails with a bug, the clarification is recorded only;
    accuracy 0.5 over 2 judged.
  - The UI script parses (esprima) and every element id it uses exists in index.html.
  - The repository's 65 stored UI runs: 52 load in the new results view (50 before);
    the same 13 pre-D204 runs fail as before.
- NOT verified (external / not run here):
  - Live LLM behaviour of the new prompts (Gemini / SafeChain): judges, compiler and
    question metric expectations were only exercised with scripted fake LLMs.
  - The UI in a real browser (no browser available in this session).
  - `sqlglot==25.34.1` on Amex Artifactory and SafeChain's environment.
  - Real context APIs / citation-exposing products: only stub transports were used.
- Open questions for the user: see the end-of-phase report (verdict treatment of MRR,
  grounded runs now always building a cheat sheet, the `cg_id` workaround as config).

## Live Gemini check + Evaluation lock button (2026-11-03) - user request

- Live Gemini (`config/app.gemini.yaml`, model from `.env`), full pipeline with Gemini also
  playing the product (the UI's mock-contract path, `MockLLMAdapter`), driven by a scratch
  script (not committed):
  - `pytest -m live -k gemini`: 1 passed.
  - NL2SQL, grounded (card spend catalog), 4 scenarios x 1 question, 6 built-in + 2 custom
    metrics (RUN_20261103_025221_a30c): compiler called once; the vague custom metric "Be
    good." was marked unavailable with the reason; 3 answered + 1 typed denial; the judges
    found the real defects (summing amounts across currencies; joining `merchants`, which the
    catalog says has no relationship); faithfulness was evidence_unavailable (no context
    exposed); SQL metrics were not_applicable on the denial.
  - Policy chatbot, grounded (travel policy documents), 3 x 1, retrieval metrics, mock product
    wrapped to expose the 4 documents as ranked chunks (RUN_20261103_025425_e667): Retrieval
    Judge ran; MRR computed by code (ranks 1 and 3 -> 0.667); context_precision 0.5 is right
    for a stand-in that always returns every document; citation_correctness
    evidence_unavailable (no citations exposed); retrieval metrics not_applicable on the denial.
- Fixed: D226 (`unavailable` KPI count). Added: D225 (Evaluation lock button).
- Found, NOT fixed (needs a decision): a custom metric's free-text `applicability_policy`
  reaches neither the applicability planner nor the judge, so "The answer must state the time
  period" scored 0 on a correct denial and made it FAIL.
- Commands + results: ruff OK, format OK, mypy (97 files) OK, `pytest -q -W error`
  678 passed.
- NOT verified: the lock flow in a real browser (API covered by tests; script parses and
  every element id exists); SafeChain.

## Clarification follow-ups for the Insight Agent (2026-11-03) - user request

- Files: models/execution.py (options on ClarificationResponse / ConversationTurn),
  adapters/http_common.py (`clarification_options`), core/config.py
  (`product.max_clarification_turns`), nodes/executor/{executor.py, prompt.py, prompt.yaml},
  nodes/evaluator/general_prompt.py, web/static/{app.js, product_contract_template.yaml},
  config/app*.yaml, config/products/{generate_sql,voc}.adapter.yaml; tests (executor
  conversations with the shipped Insight contract, options mapping). See D227.
- Commands + results: ruff OK, format OK, mypy (97 files) OK, `pytest -q -W error` 684 passed.
- Verified: live Gemini as the persona answered the Insight clarification from the user's
  Postman capture with "Top 10 routes" (an exact option) on the same session_id; the SQL that
  followed became the evaluated answer. Product side was a stub transport replaying the capture.
- NOT verified: the real Insight Agent endpoint (Amex network + BLUE_TOKEN), in particular that
  it accepts an option text as the next `input` on the same session_id (the Postman capture
  shows the option sent as input, but with a different session id).
- Follow-up (same day): Insight contract SSL off + token written in the file (D228); credential
  masking widened to literal tokens. Gate: 685 passed.

## Bounded agentic SQL evaluation with exact reference lookup (2026-11-03) - sql_eval_inst.md

- User decisions (asked before changing code): targeted catalog lookups as an exception to hard
  rule 2 (D230); the judge decides once and requests all lookups in one batch (D231); the
  `cg_id IN ('DUMMY')` stripping is removed and unrequested filters are reported as unresolved
  (D232); the user's `reference_data` YAML shape is accepted (D229).
- Files created: models/lookup.py, references/catalog_index.py, references/reference_data.py,
  sql/reconcile.py, data/references/insight_referance(1).yaml (bootstrap template only),
  tests/fixtures/references/sql_eval_catalog.yaml (SYNTHETIC), tests/references/
  test_catalog_index.py, tests/sql/test_reconcile.py, tests/nodes/test_sql_evaluation.py.
- Files modified: sql/parser.py (join keys, qualified base columns; removed remove_predicates /
  compare_with_schema), nodes/evaluator/{evaluator, general_judge, general_prompt(.yaml),
  applicability, verdict, judge_common(_prompt.yaml)}.py, models/{evaluation, metrics,
  reference}.py, metrics/{catalog.yaml, compiler.py, compiler_prompt.yaml},
  references/loader.py, core/config.py, config/app.yaml, config/app.safechain.yaml, tests
  (parser, config, contracts, CLI evaluate, evaluator), README, CLAUDE.md, DECISIONS.
- Commands + results: ruff OK, format OK, mypy (101 files) OK, `pytest -q -W error`
  734 passed (baseline 685; section 18 cases 1-44 covered by the three new test files).
- Verified (offline): exact lookups / namespace policy / cache; reconciliation for aliases,
  CTEs, subqueries, joins, qualified names, parse and dialect failures; the evidence each
  judge call receives; one-batch lookup bounded to one extra call; unresolved findings ->
  INCONCLUSIVE with no bug; SQL custom metrics share the call; CSV columns unchanged; old
  evaluation JSON still loads.
- NOT verified: judgement quality of a real model on the new rubrics (FakeLLM only; needs a
  live Gemini / SafeChain run); the authoritative insight_referance(1).yaml (unavailable: its
  relationship and global-rule entry shapes are assumed to match data_catalog); sqlglot on Amex
  Artifactory; the configured SQL dialect for the Insight product (`evaluation.sql_dialect`
  is still null).
- Next prerequisites: drop the original reference YAML into data/references (unchanged) and
  run one live evaluation; set `evaluation.sql_dialect` and, if wanted,
  `evaluation.catalog_namespaces` for the Insight product; business review of contradictory
  rules (reported as unresolved findings, never resolved by the tool).
- Follow-up (same day, live error): General Judge output invalid after 3 attempts because a
  re-spaced SQL quote (`concat(d.first_nm,' ',d.lst_nm) as cardmember_name, ...`) never
  matched the response; quote matching now ignores whitespace and JSON escapes (D235).
  Gate: 735 passed. NOT verified: the same question re-run on the Amex laptop.
- Follow-up (live error): the General Judge quoted a reconciliation reason as evidence and ran
  out of retries (all general metrics evaluation_error). Prompt rule added (D236). Open: retries
  regenerate without the previous output and see only the last attempt's errors. Gate: 736 passed.

## Evaluation guidance (2026-11-03) - user request

- Files: core/guidance.py (new), models/run.py (EvaluationGuidance, manifest field),
  models/evaluation.py (evaluation_guidance_sha256), nodes/evaluator/{judge_common(.py,
  _prompt.yaml), general_prompt(.py,.yaml), retrieval_prompt(.py,.yaml), evaluator.py},
  pipeline.py, cli.py, core/config.py, config/app.yaml, web/{workspace.py, server.py,
  static/index.html, static/app.js}; tests (tests/nodes/test_evaluation_guidance.py, an
  end-to-end and two web tests); README, DECISIONS (D237).
- Commands + results: ruff OK, format OK, mypy (102 files) OK, `pytest -q -W error`
  747 passed.
- Verified: guidance in every judge call between METRICS and RULES with no extra call
  (general, lookup follow-up, retrieval); no guidance -> slot renders empty; a guidance change
  re-runs only evaluate and the same guidance is reused; UI endpoint (typed / file / YAML
  validation / remove) and evaluations carry the sha.
- NOT verified: the UI card in a real browser (app.js syntax-checked with the macOS JavaScript
  engine; element ids and the endpoint are covered by tests); a live model honouring approved
  exceptions.

## Live Gemini check + fixes (2026-11-03) - user request

- Live (scratch script, not committed; Gemini as judges, compiler, persona and mock SQL
  product; card-spend catalog; 5 built-in + 1 custom SQL metric; evaluation guidance):
  `pytest -m live -k gemini` 1 passed; 3 full runs + 3 re-evaluations of stored responses.
- Verified live: guidance in every judge prompt (5/5) and in no generation / product prompt;
  custom SQL metric compiled with `['sql']`, routed `general/sql`, scored in the same call;
  reconciliation + deterministic lookups; no evaluation_error after the fixes.
- Found live and fixed (D238): an unlisted join (merchants) passed; whack-a-mole judge retries
  ended in evaluation_error; generated expectations beat an approved exception; a misleading
  "guidance changed" log. After the fixes the same join is decided by the judge
  (usage_instructions -> schema 0 -> FAIL on a fresh run; not_established -> unresolved ->
  INCONCLUSIVE on a re-evaluation).
- Commands + results: ruff OK, format OK, mypy (102 files) OK, `pytest -q -W error`
  752 passed.
- NOT verified / open: the judge's choice of basis varies between runs (once
  not_established although the usage instructions forbid the join); in the fresh run one bad
  join lowered three metrics (correctness, semantic, schema); SafeChain; the UI card in a
  browser.

## Question semantic diversity (2026-11-03) - user request

- Files: nodes/question/{diversity.py (new), generator.py, prompt.py, prompt.yaml},
  pipeline.py (earlier questions as context on re-run), core/config.py (diversity_check,
  max_question_similarity), tests (question generator, end-to-end, config); DECISIONS D239.
- Commands + results: ruff OK, format OK, mypy (103 files) OK, `pytest -q -W error`
  763 passed.
- Live Gemini (scratch script; 2 scenarios x 3 questions, then the questions step re-run):
  first pass 6/6 accepted with different periods, terminology and output types; re-run 6/6
  new questions, none repeating the first batch (after restating the count in the context
  block; before that Gemini returned 1 of 3).
- NOT verified / open: same-structure questions in different words pass as terminology
  variation; a batch with fewer questions than asked is not retried (pre-existing: logged as
  "n of m usable"); ambiguity variation is limited by the persona (this sample persona allows
  only precise, low-ambiguity questions).

## Structured success_criteria (2026-11-03) - manager feedback

- Files: models/question.py (SuccessCriteria, Expectations), models/metrics.py (reserved ids),
  nodes/question/{expectations.py, generator.py} (collect after generation), nodes/evaluator/
  {evaluator.py (EvaluationCase.pack from the question), applicability.py, general_prompt.py,
  general_judge.py, retrieval_prompt.py, trace_tags.py, benchmark.py}, pipeline.py, cli.py
  (`--reference-packs` removed), web/{results_csv.py, static/app.js, static/index.html}, README,
  tests; DECISIONS D240.
- Commands + results: ruff OK, format OK, mypy (103 files) OK, `pytest -q -W error`
  767 passed.
- Verified: generation prompts and judge prompts unchanged (same tests pass); each judge reads its
  keys; grounded questions carry the cheat sheet; a grounded question without it is refused with
  a clear message.
- NOT verified: UI in a real browser (JS syntax-checked only); live LLM run. Old runs are not
  migrated (user decision).

## Severity-based verdict with a reason (2026-11-03) - user request

- Files: nodes/evaluator/{verdict.py (SeverityVerdictPolicy, VerdictDecision), evaluator.py,
  judge_common.py, judge_common_prompt.yaml (severity_rule), general_prompt.{py,yaml},
  retrieval_prompt.{py,yaml}, kpis.py}, models/evaluation.py (verdict_reason), core/config.py +
  config/app.yaml + app.safechain.yaml (evaluation.fail_severity), web/{results_csv.py,
  static/app.js}, README, tests; DECISIONS D241.
- NOT verified: UI in a real browser (JS syntax-checked only).

## Live-review fixes: verdict goal check, response type, guidance exceptions (2026-11-04)

- P0 verdict: independent goal_completion in the General Judge call (D243); P0 executor:
  response_mapping.response_type + product_response_type (D242); P1 guidance: exempted_by
  findings (D243).
- Files: adapters/http_common.py, config/products/generate_sql.adapter.yaml,
  models/{execution,evaluation,metrics}.py, nodes/evaluator/{evaluator,verdict,general_judge,
  general_prompt.py/.yaml,judge_common.py,judge_common_prompt.yaml,retrieval_prompt.py,
  retrieval_judge.py,kpis.py}, web/{results_csv.py,static/app.js}, README, tests (new:
  adapters/test_response_type.py, nodes/test_goal_and_exemptions.py); DECISIONS D242-D243.
- Commands + results: ruff OK, format OK, mypy (103 files) OK, `pytest -q -W error` 799 passed.
- Live Gemini (scratch): SQL with cg_id IN ('DUMMY') for "BCA 123456" + the user's guidance ->
  exempted finding, all scores 1, PASS, exception named in the reason, no bug; a typed
  `unsupported` denial of a supported request -> unjustified_decline, FAIL, BUG_001, Relevance 1.
- NOT verified: the real NL2SQL endpoint (adapter covered by tests with the real contract file);
  UI in a real browser (JS syntax-checked).

## Bug reporting and root-cause deduplication (2026-11-04) - P1 live review

- Verified first: one bug per failed evaluation, no cross-question dedup, distinct defects of a
  question merged, non-failing findings inside bugs, no severity / hypothesis / impact.
- Files: nodes/evaluator/{bugs.py (new), evaluator.py, verdict.py, judge_common.py,
  judge_common_prompt.yaml, kpis.py}, models/evaluation.py (RootCause, BugOccurrence, optional
  BugCandidate fields), pipeline.py, cli.py, web/static/app.js, README, tests (new:
  nodes/test_bug_reporter.py); DECISIONS D244.
- Commands + results: ruff OK, format OK, mypy (104 files) OK, `pytest -q -W error` 814 passed.
- Live Gemini (scratch, sql_eval fixture): two questions both summing the gross LPC column ->
  8 findings (different mechanisms per metric) -> ONE bug with 2 occurrences and a full
  description; first attempt keyed on mechanism and over-split into 7 (fixed, regression test).
- NOT verified: the UI bug list in a real browser (JS syntax-checked). Observation: the judge
  passed an extra market breakdown the question did not ask for (Q_003 of the scratch check).

## Evaluation Context and evidence-backed scores (2026-11-05) - reforming.md

Files changed: models/question.py (EvaluationContext, ReferenceSpec, MetricMapping, legacy
questions), models/evaluation.py (RequirementCheck, CheckCoverage, GuidanceApplication,
limitations), models/run.py (GuidanceItem), models/lookup.py (lookup traceability),
models/metrics.py + metrics/catalog.yaml (comparison basis, verification method),
nodes/question/{context.py (was expectations.py), prompt.py/.yaml, generator.py, diversity.py},
nodes/evaluator/{evidence.py, guidance.py, traceability.py (new), general_judge.py,
general_prompt.py/.yaml, judge_common.py/.yaml, retrieval_*.py, evaluator.py, trace_tags.py,
applicability.py, benchmark.py}, nodes/executor/prompt.py, guidance/ (new structurer),
pipeline.py, references/catalog_index.py, core/trace.py, web/{server.py, workspace.py,
results_csv.py, static/app.js}, cli.py, config (max_success_criteria 6), tests (+ two new files),
tests/fixtures/fake_llm_script.json. Decisions D245-D249.

- Commands: `ruff check .` / `ruff format --check .` / `mypy src` / `pytest -q`: all pass,
  830 passed (baseline 814). Offline demo `synthetic-user run --config app.fake.yaml`: run.log
  shows the EVALUATION TRACE A-F per question.
- Verified (offline): question generation with mapping integrity + id normalisation +
  generation_failure; judge validation of missing / invented / inconsistent checks; coverage,
  guidance resolution, code checks for non-judged metrics; unresolved visible with the verdict
  unchanged; guidance structuring (verbatim, coverage, cache once per sha); legacy questions
  refused at execute / evaluate; CSV columns; UI save shows structured items.
- NOT verified: live Gemini / SafeChain runs of the new question and judge contracts (longer
  judge output: checks per metric); the UI drawer in a real browser (JS syntax-checked with
  JavaScriptCore); sqlglot on Amex Artifactory unchanged.
- Open: stored runs must regenerate questions to be evaluated again (user decision).

## Live findings on the Evaluation Context (2026-11-05, same day) - user report (D250)

- Fixes: evidence ids inside the judge's response view; grouped checks (`requirement_ids`);
  findings explain a sub-perfect score without a failed check; relevance without criteria;
  drawer reordered (question and product response first) with empty-check and lookup labels.
- Commands: ruff / format / mypy / pytest all pass (see below).
- Verified: UI drawer rendered in headless Brave (CDP) for an offline run: answered SQL with
  failures, a justified decline, a clarification; section order and content checked.
- NOT verified: a new live Gemini / SafeChain run with the 22-rule pack that failed.

## Targeted fixes to the evaluation agent (2026-11-05) - user list of 8 fixes (D251-D254)

- Files: models/{question.py (available_rules, observed_in, unmapped_criteria), evaluation.py
  (not_applicable_rules, score_impact, score_explanation, coverage counts), lookup.py
  (IdentifierDiagnosis)}, nodes/question/{context.py, prompt.py/.yaml, generator.py},
  nodes/scenario/prompt.yaml, nodes/evaluator/{general_judge.py (per-metric salvage, rule
  accounting), general_prompt.py/.yaml, judge_common.py, traceability.py, evaluator.py},
  sql/reconcile.py, models/reference.py (render max_values), core/config.py + config/app*.yaml
  (max_listed_values), web/{results_csv.py, static/app.js}; tests (+ tests/nodes/
  test_targeted_fixes.py, 14 tests) and tests/fixtures/fake_llm_script.json (observed_in).
- Commands: ruff check / ruff format --check / mypy src / pytest -q: all pass, 846 passed
  (baseline 832).
- Verified (offline): unrelated rules need no check, every available rule decided or retried;
  response-level criteria stay unmapped (coverage gap) instead of failing the question; one
  invalid metric keeps the others; one shared, deduplicated error otherwise; catalog-mismatch
  diagnosis; derived-defect explanation; enum / style problems fed back before acceptance;
  prompt time-window rules; run.log, stored evaluation and CSV agree.
- NOT verified: live Gemini / SafeChain runs (rule applicability decisions by a real judge,
  observed_in quality, the 24-rule lodging case); the drawer changes in a browser (JS
  syntax-checked with JavaScriptCore).
- Next: re-run questions + evaluate on the failing lodging-spend scenario.

## Schema-qualified table names (2026-11-05) - user report (D255)

- Files: models/reference.py (table-name rule, endpoint split at the last dot),
  references/catalog_index.py (resolve_table by exact name parts; relationship lookup),
  sql/reconcile.py (last-dot split; ambiguous table = unresolved), web/static/
  reference_template_data_catalog.yaml (naming note); tests (reference + reconcile).
- Commands: ruff / format / mypy / pytest: all pass, 850 passed.
- NOT verified: the user's insights_data_catalog_v2.yaml itself (not in the repo).

## Correctness metric + SQL:1 evidence-id bug (2026-11-05) - user report and decision (D256, D257)

- Files: metrics/catalog.yaml (correctness entry, 2026.11-6), models/metrics.py
  (all_success_criteria, checked_reference_assets, reference_assets), models/evaluation.py
  (legacy alias removed), nodes/question/context.py, nodes/evaluator/{evaluator.py (SQL evidence
  for spec-checking metrics), evidence.py (SQL ids)}, metrics/registry.py, renamed id in cli.py,
  core/config.py, kpis.py, storage/migrations.py, config/app*.yaml, README.md; tests, conftest
  (scripted judge answers undocumented joins), fake_llm_script.json.
- Commands: ruff / format / mypy / pytest: all pass, 851 passed.
- NOT verified: a live run with only relevance + correctness on the commercial-card question.

## Re-evaluate a finished run with new guidance (2026-11-13) - user request (D258)

- Files: web/static/app.js (re-evaluate button, out-of-date marker, message wording),
  web/static/index.html (button + note, card text). No server, pipeline or model change.
- Commands: ruff / format / mypy / pytest: all pass (see below); JS syntax-checked.
- Verified: headless Brave on an offline run - save guidance -> Evaluate marked "Guidance
  changed"; Re-evaluate runs only Evaluate and opens the report; "Save and re-evaluate" with
  unsaved edits; evaluations then carry the saved guidance's sha.
- NOT verified: your real run (SafeChain / Gemini judge).

## Scenario generation in batches (2026-11-16) - user request (D259)

- Files: nodes/scenario/generator.py (batch loop, `batch_sizes`, failed-batch handling),
  nodes/scenario/prompt.py + prompt.yaml (`earlier` option; new `earlier_batches` /
  `earlier_item` entries, used from batch 2 on only), core/config.py + config/app*.yaml
  (`scenario_batch_size: 25`), tests/nodes/test_scenario_generator.py (6 tests), README,
  CLAUDE.md, DECISIONS.
- Verified: single-batch prompts (grounded / ungrounded, with / without avoided signatures)
  rendered byte-identical to the committed code; batches of 2/2/1, earlier titles in batch 2+,
  cross-batch exact duplicates, no top-up, failed later batch kept, failed first batch raises.
- NOT verified: a live run of more than 25 scenarios (SafeChain / Gemini).

## Documented table scope counts as the filter (2026-11-16) - user report (D260)

- Files: nodes/evaluator/general_prompt.py (table description in the judge's cheat sheet view),
  metrics/catalog.yaml (one rubric sentence in semantic_correctness and correctness;
  catalog_version 2026.11-7), tests/nodes/test_targeted_fixes.py (1 test), DECISIONS.
- Commands: ruff / format / mypy / pytest: all pass, 858 passed.
- NOT verified: the user's real run (SafeChain judge). Existing runs keep their frozen rubric.

## Column descriptions + value lookups for filtered columns (2026-11-17) - user decision (D261)

- Files: sql/parser.py (`SqlValueFilter`, `value_filters`), models/lookup.py
  (`value_filter_columns`), sql/reconcile.py (resolution + round-0 lookup_schema trigger),
  nodes/evaluator/general_prompt.py + .yaml (column description in the judge view;
  `values_note` only when a looked-up column lists values), tests (parser, reconcile, judge
  view, prompt note with / without a value filter), DECISIONS.
- Commands: ruff / format / mypy / pytest: all pass, 864 passed.
- NOT verified: the user's real run (SafeChain judge), catalogs with very long value lists.

## Evidence-cut warning (2026-11-17) - user request (D262)

- Files: nodes/evaluator/judge_common.py (`collect_cuts`, labelled `bounded`), general_prompt.py
  + retrieval_prompt.py (labels at every cut site), evaluator.py (collector around the judge
  calls, context cut, first limitation, WARNING line), models/evaluation.py (`evidence_cuts`),
  web/static/app.js (badge + callout), tests/nodes/test_targeted_fixes.py (3 tests), DECISIONS.
- Commands: ruff / format / mypy / pytest: all pass, 867 passed; app.js syntax-checked.
- Verified: offline run with artifact_max_chars 1000 - Q_001 records "parsed SQL (1,768 chars),
  catalog lookups (...)", first limitation + run.log WARNING; headless Brave: badge in the table
  row and drawer header, warning callout on top of Evaluation; uncut questions unchanged;
  cut and uncut evaluations of the same answer have the same verdict (test).
- NOT verified: the user's real run (SafeChain judge).

## Product login with self-renewing token (2026-11-19) - user request (D263)

- Files: adapters/auth.py (new: FormLoginAuth, TokenProvider, urllib_login, send_with_auth),
  adapters/http_json.py + http_sse.py (options.auth, send via send_with_auth), adapters/registry.py
  (login_transport), core/exceptions.py (ProductAuthError), nodes/executor/executor.py (NotSent
  after a login failure), web/server.py (POST/DELETE product-login, memory-only credentials, env
  overlay for execute), web/workspace.py (connection.auth_url), web/static/app.js + app.css
  (Product login form), product_contract_template.yaml (commented example), config/products/generate_sql.adapter.yaml
  (auth section), README, DECISIONS; tests: tests/adapters/test_product_auth.py (9), server login
  test, conversation tests stub the login of the shipped contract.
- Commands: ruff / format / mypy / pytest: all pass, 877 passed (10 new); app.js syntax-checked.
- Verified: headless Brave against a local sign-in server + local product: login form shown
  for an auth contract, wrong password reported, login, Execute without login refused with a
  clear message, Execute with login answered (token header), login status kept on reload,
  password / token in no file of the run folder.
- NOT verified: the real QA sign-in (authbluesvcqa) and product - the login is tested against a
  local server (form POST, 302 + Set-Cookie, cookie read across the redirect).

## Wait-and-retry for failed LLM calls (2026-11-19) - user request (D264)

- Files: llm/retrying.py (new), llm/factory.py (wraps Gemini / SafeChain), core/config.py
  (llm.provider_retries, provider_retry_wait_seconds), core/exceptions.py
  (LLMProviderError.retryable), llm/safechain_adapter.py + gemini_adapter.py (setup errors not
  retryable), config/app*.yaml (both keys under llm), tests/llm/test_retrying.py (4),
  tests/llm/test_factory_and_adapters.py (wrapped client), README, DECISIONS.
- NOT verified: a live SafeChain failure (the wait and retry are tested with a stub client).

## Bug categories for product managers (2026-11-25) - user decision (D265)

- Files: nodes/evaluator/issue_summary.py + issue_prompt.py + issue_prompt.yaml (new),
  models/issues.py (new; old ConsolidatedIssue / IssueSummary removed from models/kpi.py),
  nodes/evaluator/kpis.py (regex themes + consolidate_findings removed), pipeline.py (runs it at
  the end of a (re-)evaluation; optional artifact issue_summary.json), core/config.py +
  config/app.yaml / app.safechain.yaml (evaluation.issue_summary), app.fake.yaml (off),
  web/workspace.py (reads the stored file), web/static app.js / app.css / index.html (category
  cards: name, description, bugs -> drawer, severity, "View failing questions"; uncategorised
  card; warning when incomplete), tests (test_issue_summary.py 6, conftest scripted judge answers
  the categoriser, CLI run-mode, e2e disabled path, server read, prompt-file list; old regex-theme
  tests removed), README, DECISIONS.
- Gate: ruff / format / mypy pass; pytest 887 passed, 2 deselected. Browser (Playwright + Brave,
  offline, stored summary): category + uncategorised cards render, bug opens the drawer, the view
  button filters the table, no console errors.
- NOT verified: category quality with a real model (SafeChain) on a real run.

## Node-level evaluation + RCA (2026-11-26) - user request (D266)

- Files (new): models/node_eval.py, adapters/node_trace.py, nodes/node_eval/ (catalog.py,
  checks.py, evaluator.py, judge_prompt.py/.yaml), nodes/rca/ (condense.py, analyst.py,
  prompt.py/.yaml), web/static/node_template.yaml (Insights NL2SQL, 7 nodes),
  tests/nodes/test_node_eval.py (9). Changed: core/config.py + app.yaml / app.safechain.yaml
  (evaluation.node_evaluation), pipeline.py (evaluate_nodes, analyse_failures; optional
  artifacts deleted on re-evaluation), web/workspace.py (toggle, node_catalog.yaml, results),
  web/server.py (POST nodes / node-evaluation / rca, GET node-template; Evaluate step runs node
  evaluation only when on), app.js / index.html / app.css (toggle card, Node accuracy table,
  RCA section, drawer sections), tests/web/test_server.py (optional + results unchanged),
  tests/prompts/test_prompt_files.py, README, DECISIONS.
- Gate: ruff / format / mypy pass; pytest 899 passed, 2 deselected. Browser (Playwright + Brave,
  offline, stub trace API): toggle card, node table, RCA section, drawer node + RCA sections,
  no console errors.
- NOT verified: the real /sessions/{id}/eval and raw responses (built to the contract we defined;
  node ids taken from the shared log); Node Judge / RCA quality with SafeChain.
- Follow-up (same day): config/products/generate_sql.nodes.yaml (node information next to the
  product adapter, comments document the API contract and every check; the UI example /
  /api/node-template serve the identical file, test-enforced); Run page cards 5 Node evaluation
  and 6 Root-cause analysis (frozen with the reason until on + evaluated); Evaluation-page help
  on what to upload. Browser: toggle > upload file > Save > Run page cards Pending; no console
  errors. Gate: pytest 900 passed.
- Fix (user report: node toggle / upload area appeared inconsistently): every save on the page
  (lock evaluation, guidance, ...) refilled the node toggle from the saved state, turning an
  unsaved "On" back off and clearing typed node information. Now refilled only when the saved
  node settings change or another run opens; status says "Not saved yet" until Save. The page,
  app.js and app.css are served with Cache-Control: no-cache (no stale script after an update).
  Browser: toggle then lock / guidance / save / reload / off all consistent. Gate: 900 passed.

## Node API connection, node columns, report layout (2026-11-26) - user request (D267)

- Files: models/node_eval.py (NodeApiContract, NodeCatalog.trace_api optional),
  nodes/node_eval/catalog.py + columns.py (new), web/workspace.py (NodeConnection, connect /
  disconnect, node_trace_api, node table payload, results_csv_with_nodes), web/server.py
  (POST / DELETE node-connection, GET node-api-template, results.csv?nodes=true; node evaluation
  / RCA / Evaluate use the connection), config/products/generate_sql.node_api.yaml (new) +
  web/static/node_api_template.yaml, generate_sql.nodes.yaml + node_template.yaml (instructions
  only), index.html / app.js / app.css (Node trace API card, Node details toggle, CSV link,
  report header rows, node table display), tests (contract URL joining, shipped files, node
  columns, connection endpoints, CSV with / without nodes), README, DECISIONS.
- Browser (Playwright + Brave, stub trace API): connect card Connected with the effective URLs;
  report node table + chips + header buttons; Node details adds columns after the verdict and
  switches the CSV link to "+ node details"; no console errors.

## Node evaluation fixes from a real run (2026-11-30) - user report (D268)

- Files: models/node_eval.py (aliases, lenient node lookup, unmatched_nodes, other_nodes,
  NodeCheck.score_cap), nodes/node_eval/checks.py (judged_artifact fallback, capping metric
  check), evaluator.py (lenient judge matching, context-wide evidence, node-by-node fallback,
  richer context, capped scoring, short undecided reason), judge_prompt.py/.yaml (cheat sheet,
  findings, evidence rule, partial-input rule), app.js (unmatched names on the report),
  generate_sql.nodes.yaml + node_template.yaml (validator alias, id matching notes), tests.
- Gate: ruff / format / mypy pass; pytest 903 passed. Browser: report shows the unmatched names.
- NOT verified: the real /eval node names (the report line now shows them) and Node Judge
  quality with SafeChain.

## Excel results download (2026-11-30) - user request (D269)

- Files: core/xlsx_writer.py (new), web/workspace.py (_result_table, results_workbook),
  web/server.py (GET results.xlsx), index.html / app.js (results.xlsx primary + CSV secondary,
  both follow Node details; toggle state synced on load), tests/web/test_server.py, DECISIONS.
- Gate: ruff / format / mypy pass; pytest 904 passed. Browser: toggle -> link + label change,
  reload consistent, downloaded workbook opened with openpyxl (Results with node columns,
  Node accuracy sheet).

## Node evaluation in run.log (2026-11-30) - user question (D270)

- Files: core/trace.py (record_node_api, record_node_trace), adapters/node_trace.py (NODE API
  blocks), nodes/node_eval/evaluator.py (NODE EVALUATION TRACE), nodes/rca/analyst.py (RCA
  TRACE), tests/web/test_server.py (run.log assertions). Gate: pytest 904 passed.

## Node evaluator review fixes (2026-11-30) - user-shared review (D271)

- Files: models/node_eval.py (schema_columns, in_scope_metrics, attribution fields, root_causes,
  node_information_hash, traces_unavailable), core/config.py + app.yaml / app.safechain.yaml
  (api_retries, api_retry_wait_seconds, max_concurrency 2), adapters/node_trace.py (retry),
  nodes/node_eval/attribution.py (new), checks.py (names_at, cheat-sheet guard, schema check,
  scope-aware agreement), evaluator.py (blind judge, run-key normalising, per-run evidence,
  attribution, logging), judge_prompt.py/.yaml (fit_tables, evidence_sources, rules), columns.py,
  rca/analyst.py (shared answer_failed), web/server.py (node_client), workspace.py (Excel),
  app.js (root-cause chips, drawer, hash), generate_sql.nodes.yaml = node_template.yaml, tests.
- Gate: ruff / format / mypy pass; pytest 911 passed.
- NOT verified: a real run against the /eval API with SafeChain (the review's run).

## No text matching in node evaluation (2026-11-30) - user request (D272)

- Files: models/node_eval.py (exact node lookup, removed keys refused, VerdictAgreement),
  nodes/node_eval/checks.py (exact checks only, last-run metrics / agreement), evaluator.py
  (run ids R1.., shape-only reply validation, no catalog index), judge_prompt.py/.yaml (run ids,
  names compared by the judge), rca/analyst.py + prompt.yaml (no quote matching), pipeline.py,
  core/trace.py (LLM call count), generate_sql.nodes.yaml = node_template.yaml (rubrics carry the
  former checks), tests, README.
- Gate: ruff / format / mypy pass; pytest 909 passed.
- NOT verified: a real run on the laptop (the second review was made on the pre-D271 code).

## Node traces in batches, not in Run all (2026-11-30) - user request (D273)

- Files: models/node_eval.py (BatchTraceApi, optional eval_url, 180 s), adapters/node_trace.py
  (node_traces POST batch, _call for GET/POST), core/trace.py (method + request body), evaluator.py
  (_traces / _fetch in chunks), checks.py (exact clarification_reply), web/server.py (Evaluate
  step no longer runs node evaluation), workspace.py (batch_url / batch_size), app.js (texts),
  generate_sql.node_api.yaml = node_api_template.yaml, generate_sql.nodes.yaml = node_template.yaml,
  tests.
- Gate: ruff / format / mypy pass; pytest 911 passed.
- NOT verified: the real batch API on the laptop (shape taken from the user's screenshot).

## Grounded node evaluation (2026-12-01) - user request (D274)

- Files: models/node_eval.py (requirements, grounded, consistency, Severity, NodeCoverage,
  RequirementStat, NodeEvaluationProgress, report warnings / judge info), nodes/node_eval/
  contract.py + evidence.py (new), evaluator.py (rewritten), judge_prompt.py/.yaml (rewritten),
  checks.py (consistency, absent paths), adapters/node_trace.py (env headers, scrubbing),
  rca/analyst.py, pipeline.py (progress / resume), web/server.py, workspace.py (literal
  credentials refused, Excel sheets), app.js / app.css / index.html (requirement results,
  drawer check cards, warnings), generate_sql.nodes.yaml = node_template.yaml, tests, README.
- Gate: ruff / format / mypy pass; pytest 918 passed.
- Verified offline: end-to-end through the web API with the shipped node files, a stub batch
  API serving realistic 7-node traces and a scripted judge (contract logged before the first
  trace call, 1 batch call, 7 judge calls per question of ~10k chars, scores / root cause /
  KPIs / Excel, no progress file left); browser (Brave): report, requirement table, drawer,
  no console errors.
- NOT verified: the real /eval field names (the report now warns about any configured field
  never present) and Node Judge accuracy with SafeChain on real traces.

## One Node Judge call per question (2026-12-01) - user request (D275)

- Files: core/config.py (JudgeScope, judge_scope), config/app.yaml + app.safechain.yaml (judge_scope,
  SafeChain timeout 300 s), models/node_eval.py (report judge_scope), nodes/node_eval/
  judge_prompt.py/.yaml (multi-node template), evaluator.py (question call + per-node repair,
  later-run evidence refused), tests, README, DECISIONS.
- Gate: ruff / format / mypy pass; pytest 920 passed. E2E: 3 calls for 3 questions (was 21).
- NOT verified: reply quality and latency of one whole-question call on GPT-5.5 via SafeChain.

## Node rubric accuracy (2026-12-01) - user-shared review insight_v2 (D276)

- Files: config/products/generate_sql.nodes.yaml + web/static/node_template.yaml (EM-1, EM-F,
  EV-3, EV-F, SG-4, new SG-4D, SG-F, SG-R; header), generate_sql.node_api.yaml +
  node_api_template.yaml (candidate vs final values), nodes/node_eval/judge_prompt.yaml (generic
  candidate rule), tests/nodes/test_node_eval.py (shipped-rubric tests), README, DECISIONS.
- Gate: ruff / format / mypy pass; pytest 926 passed. E2E through the web API: unchanged flow,
  3 Node Judge calls for 3 questions, prompts ~23-25k characters (were ~22k).
- NOT verified: how GPT-5.5 decides the new checks on real traces (re-run the same questions
  and compare entity_mapper / entity_validation / sql_generation pass rates and the failed
  requirement ids).

## Second review: labels, intent, dialect, details, traces (2026-12-01) - user-shared review (D277)

- Files: config/products/generate_sql.nodes.yaml + web/static/node_template.yaml (IC-3, EM-2,
  SG-1, SG-4D, SG-5, SG-D, SV-1), generate_sql.node_api.yaml + node_api_template.yaml (trace
  retries), adapters/node_trace.py (re-ask incomplete traces, explained note),
  nodes/node_eval/attribution.py (review flag names the failed checks), web/static/app.js
  (missing-trace chip), tests/nodes/test_node_eval.py (9 tests), README, DECISIONS.
- Gate: ruff / format / mypy pass; pytest 935 passed. E2E through the web API with one trace in
  error: asked 3 times (that session only), note names entity_validation#1 (TimeoutError), KPIs
  over the 2 traced questions, 2 Node Judge calls. Browser (Brave, headless): the chip lists the
  question, hover shows why, the drawer shows the note; no JS errors.
- NOT verified: GPT-5.5's decisions on the new check texts with real traces; why the product's
  traces for Q003 / Q004 are in error (the new note will show what the trace says).

## Third review: distinct counts, conflict categories, node dates (2026-12-01) - user-shared review (D278)

- Files: sql/parser.py (aggregation facts), nodes/evaluator/general_prompt.py/.yaml (facts shown
  + distinct-count rule), models/node_eval.py (ReviewFinding, current_date_paths),
  nodes/node_eval/dates.py (new), attribution.py (categories), judge_prompt.py/.yaml ("Given
  today"), evaluator.py, web/workspace.py (Node review sheet), web/static/app.js (chips),
  config/products/generate_sql.nodes.yaml + node_template.yaml, app.safechain.yaml (comment),
  tests (sql evaluation 3, node eval 10, server sheet), README, DECISIONS.
- Gate: ruff / format / mypy pass; pytest 948 passed. E2E through the web API: the false
  validator FAIL on a passed answer -> internal_node_defect_answer_ok (exact facts), a node on
  yesterday's date -> trace_current_date_mismatch, no warnings, 3 Node Judge calls. Browser
  (Brave, headless): "To review" chips per category, drawer lists the findings; no JS errors.
- NOT verified: whether GPT-5.5 as General Judge now fails the SUM(CASE) active-card count on the
  real catalog (the facts and the rule are in its prompt; tests script the judge); the real
  path of each node's date in the Amex traces (input.current_date assumed: a warning says so if
  it is absent).

## Richer node traces (2026-12-14) - user request (D279)

- Files: nodes/node_eval/evidence.py (schema_summary, fair shrink, mark_repeats),
  judge_prompt.py/.yaml (fit_tables levels, repeats, TRACE FIELDS, schema-meaning rules),
  evaluator.py, trace_check.py (new) + cli.py (check-node-trace), models/node_eval.py
  (trace_fields), core/config.py + config/app*.yaml (max_schema_chars), node file + node API
  contract (+ UI copies), tests (5 new, 1 updated), README, DECISIONS.
- Gate: ruff / format / mypy pass; pytest 953 passed. check-node-trace on a curl-prefixed batch
  sample: 33 checks, 0 failed.
- NOT verified: the real endpoint's response (no saved node_modified_response.txt here; run
  check-node-trace on it); whether the batch endpoint takes include_full_state in its body.
