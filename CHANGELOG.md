# Changelog

All notable changes to mnemostack will be documented here. Format is based on
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and this project
adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [3.8.0] - 2026-12-13

### Added
- The admin console memory map shows tenant-scoped metadata groups, session
  timelines, and entity facts. Set `MNEMOSTACK_MAP_GROUP_FIELDS` to configure
  grouping fields (defaults to `session_id,project,host,tags`).
- HTTP and MCP graph writes accept an optional tenant-scoped `memory_id` on
  each fact. The console map uses those references to show entity mentions.
- CLI and admin inspector support for estimating, resuming, and comparing collection
  re-embeddings, with audited Qdrant alias changes for cutover and rollback.
- Admin inspector APIs for tenant provisioning and persistent collection maintenance jobs,
  plus last-used timestamps for file-backed service keys.
- Opt-in SQLite hourly statistics for HTTP and MCP, with an admin inspector overview API.
- Admin inspector APIs for traced recall and reranker comparison, answer synthesis,
  memory lookup, audited invalidation and deletion, and feedback.
- Admin web console: search playground with a per-hit score breakdown, record panel,
  in-page retract and delete dialogs with a change preview, labelled forms, and bundled
  Geist fonts (SIL OFL 1.1).
- Memory lookup in the admin inspector returns the memory's file tags and links from the
  graph, confined to its tenant.

### Changed
- `/recall`, `/answer` and the admin console reject an `as_of` value that is not a real
  calendar date or time with 422. Every other form accepted before keeps working.
- The admin console serves its page and static files with `Cache-Control: no-cache`.

## [3.7.1] - 2026-12-09

### Fixed
- Validate Qdrant-backed in-memory BM25 hits against current payloads and
  omit deleted, retracted, or edited hits from the default view. Call
  `refresh()` to rebuild the lexical index with new or edited text.
  A `BM25Retriever.from_qdrant` search now reads Qdrant and raises when it is
  unreachable instead of serving the cached copy; a `Recaller` reports that
  arm as failed and returns the other arms.
  Each search ranks matching documents once before validating successive batches.

## [3.7.0] - 2026-12-02

### Added
- Retract one graph triple per call with `POST /triples/invalidate` or
  `mnemostack_graph_invalidate`.
- `mnemostack doctor` warns when file-backed BM25 can return retracted text.
- Add `ingest.on_retracted` and a per-call `restore` option for HTTP and MCP
  writes. Results report whether a memory was reactivated or kept retracted,
  or a graph fact was kept closed. The default, `reactivate`, keeps the
  existing behavior. Set `ingest.on_retracted: keep` to keep re-sent memories
  retracted and preserve the end times of closed graph facts. In `keep` mode,
  `restore: true` overrides this for one call.
- Document Decisions reranking with `recall.arm_depth: 50` as an option for
  better answers, with the evidence and its limits.
  `benchmarks/locomo-answers/` has the paired LoCoMo test, and
  `benchmarks/locomo-rejudge/` has its answers judged again by a stronger model.

### Changed
- Without a `token_budget`, the preview in the main answer prompt increases
  from 400 to 1,200 characters per memory. Retries and list extraction keep
  the 400-character limit. Prompts can be larger and cost more, and the answer
  provider gets more text from each memory. Set a `token_budget` to limit the
  total memory text. For local models, check that the context size fits the
  larger prompts.
- License the OpenClaw plugin under Apache-2.0. This change does not affect
  the licence of versions already published.

### Fixed
- Report temporal lookup failures in recall traces and in `degraded`, even
  when the fallback returns results.
- Reject graph triple dates that overflow during UTC conversion before
  writing to the graph.

## [3.6.0] - 2026-11-29

### Added
- Add opt-in OpenAI Decisions reranking to HTTP, MCP, and CLI recall.
  Set `recall.reranker_backend: decisions` and supply `OPENAI_API_KEY`.
  Decisions sends the query and the first 2,000 characters of each candidate
  to OpenAI. A weak-recall retry and the recall performed by
  `mnemostack_answer` each make their own Decisions call when reranking
  candidates. OpenAI bills each call at about the price of its input tokens.
  Decisions kept updated facts in the correct order more often than the LLM
  reranker on the update cases measured.

## [3.5.0] - 2026-11-28

### Added
- Add `recall.arm_depth` and `MNEMOSTACK_RECALL_ARM_DEPTH` to tune how many
  candidates each retrieval arm contributes to HTTP, MCP, and CLI recall.
- Add the built-in `openai` embedding provider for CLI indexing and search,
  HTTP, and MCP. It reads `OPENAI_API_KEY` and defaults to
  `text-embedding-3-small` with 1536 dimensions.
- Document how to connect Claude Code and Codex to an existing deployment
  with the built-in MCP server: a launcher example for a collection with a
  custom embedding provider (`docs/mcp.md`), a setup decision table and a
  Codex integration (`integrations/`), and a root `AGENTS.md`.

### Fixed
- Use absolute GitHub documentation and image URLs in the package README so
  links work when the description is rendered on PyPI.

## [3.4.0] - 2026-11-16

### Added
- Add opt-in sliding-window chunks for memories written through
  `POST /memories` and `mnemostack_remember` (`ingest.remote_window_size`,
  `MNEMOSTACK_REMOTE_WINDOW_SIZE`; default 1 = off). The service builds the
  chunks that `Ingestor(window_size=N)` builds (same content, own point ids),
  from the stored neighbours of a memory (same tenant, same `source`,
  adjacent by `offset`). The write
  response reports the step in `windows`. Retracting or deleting a memory by
  id deletes the windows that hold it. `mnemostack rebuild-windows` backfills
  and repairs them. See `docs/remote-windows.md`.

### Changed
- `recall.text_search: auto` (the default) now uses native BM25 when no
  `bm25_paths` corpus is configured and the collection has the BM25-scored
  full-text index. New collections get that index when they are created, so a
  default install has a lexical arm with no extra setting. Without the index
  `auto` runs without a lexical arm, as before; an existing collection gains
  the arm after `mnemostack text-index`, with no restart. With `bm25_paths`
  set, `auto` still selects the in-process BM25 arm. Set `text_search: off` to
  keep recall without a lexical arm; new collections still get the index
  under `off`, `bm25` and `native_bm25`, at the cost of index memory and
  write time. Collections created under `sparse` do not get it. On a Qdrant
  server without BM25 scoring `auto` stays without a lexical arm.
  `mnemostack synthesize` with only the lexical source selected is unchanged
  under `auto`; set `native_bm25` for a lexical-only synthesis.
  `AsyncVectorStore` accepts `text_key` for the field that gets the index.
- `mnemostack doctor` reports whether `auto` runs with native BM25 on the
  collection.

### Upgrade notes
- API windows remain disabled by default. Set `ingest.remote_window_size`
  (`MNEMOSTACK_REMOTE_WINDOW_SIZE`) above 1 to enable them; callers must send
  a non-empty conversation `source` and distinct message `offset` values.
  Existing data is not backfilled automatically: use the explicitly scoped
  `mnemostack rebuild-windows` command. Windows add about one derived point
  per message once full windows exist, plus embedding and source-scan costs.
  Size 3 reduced update ordering from 21/24 to 17/24 on a development subset
  of LongMemEval; size 2's update-order effect is unmeasured. API-path
  retrieval gains have not been separately measured.
- Changing the secret policy does not purge stored windows automatically;
  rebuild them to remove windows blocked by the current policy.
- Native BM25 under `auto` can change retrieval results for collections with
  the scored text index. Set `recall.text_search: off` to disable the lexical
  arm. Existing collections are not automatically migrated; `mnemostack
  text-index` explicitly adds the index. See `docs/remote-windows.md` and the
  deployment guide for storage, concurrency and latency limitations.

## [3.3.0] - 2026-11-13

### Added
- Add an optional shared recall deadline across retrieval, query expansion,
  fallback, reranking, answer generation and retries (#240, #249). It is
  disabled by default. Expiry returns available results with `recall:deadline`;
  a timed-out ownership guard returns no results and never authorizes a read.
  Running synchronous work is not interrupted. Ranking checks between stages,
  GraphResurrection retains its own timeout, and bounded waits are suspended
  when the process-wide cap of 64 abandoned workers is reached.
- Add a separate `annotations` field for ranking-stage diagnostics, exposed
  through HTTP recall/answer results, MCP search and CLI JSON search (#243).
  Compatible payload copies remain deprecated and no longer overwrite stored
  client metadata or append to client-owned flags.
- Audit text-index, payload-index and sparse-backfill administration through
  the existing opt-in audit log, including partial backfill counts (#238).
- Add a reproducible, retrieval-only comparison and stage-order ablation for
  #232, with synthetic fixtures and per-query evidence (#250). These results
  measure that corpus, not general answer accuracy.

### Changed
- Run relevance calibration before exact-token rescue and gravity dampening
  after freshness blending; keep fallback scores in rank-sum units (#232).
  Result ordering can change. Gravity also recognizes five-letter prefixes
  for plain query words of at least six letters (#242).
- Aggregate anonymous metrics across tenants and omit the tenant label (#239).
  With authentication enabled, per-tenant metrics require an admin-scoped key;
  invalid keys receive 401 and valid non-admin keys receive 403.
- Reduce storage payload reads and index-time ID discovery (#246), share
  ranking-state reads and batch exposure writes (#247), and reuse query
  embeddings within a recall while indexing BM25 term postings (#248).
  BM25 uses additional memory and snapshots the input document list; failed
  embedding sharing can lengthen the no-deadline failure path.
- Reuse graph-probe and HTTP triple-write drivers and skip graph stopwords
  when substantive query terms are available (#241, #244). Triple writes now
  consume their results so execution/commit failures are reported.
- Read audit tails backwards instead of scanning the whole file (#245).
  `skipped` describes the portion read; the new `complete` field indicates
  whether the read reached the beginning of the file.
- Create validity and explicitly configured timestamp payload indexes only
  for new collections, in synchronous and asynchronous stores (#251).
  `doctor` warns about missing or wrongly typed indexes without changing its
  exit status. Add explicit graph name-index creation to maintenance (#244).
- Align documentation and docstrings with the supported APIs and behavior
  (#236, #239, #242).

### Fixed
- Retry wrapped owner-read protocol errors once without retrying writes
  (#231); prevent duplicate writes after internal batch errors, protect
  state mutations and isolate lexical result payloads (#232).
- Harden filter validation, tenant-scoped health checks, resource cleanup,
  HTTP/MCP error handling, write admission/cancellation and plugin response
  mapping (#232). Reject nonpositive indexing chunk sizes before pruning.
- Retry failed Markdown indexing without requiring another file edit and
  preserve tenant scope and native point ID types during pruning (#233,
  #246).
- Correct inclusive temporal boundaries, explicit-year parsing, relative-date
  overflow handling and original message offsets (#234).
- Mark partial list extraction as incomplete rather than returning confident
  partial counts; preserve query-expansion fallbacks, literal graph-name
  matching and CLI state/recording environment settings (#235).
- Stop treating bare years as exact numeric codes and avoid recall retries
  after internal TypeError; honor whitelisted named-entity triggers (#237).
  Unmarked four-digit codes in 1900–2099 also lose exact-token treatment.
- Bound tenantless ownership-probe waits and isolate nested result payloads
  passed to deadline workers (#249). Non-copyable custom objects retain the
  documented reduced-copy behavior.

### Upgrade notes
- Use `mnemostack-auto-recall` wherever the OpenClaw plugin runtime ID is
  referenced (#239).
- Configure admin authentication for Prometheus scrapes that need tenant
  labels; an admin key is a deployment-wide credential (#239).
- Existing collections are not automatically migrated to the new payload
  indexes. Run `mnemostack doctor` and apply its explicit `payload-index`
  commands to obtain the filtering optimization (#251).

## [3.2.0] - 2026-11-03

### Added
- Add an opt-in ingest secret-format policy (`ingest.secret_policy: "block"`,
  `MNEMOSTACK_SECRET_POLICY`, or `--secret-policy`) across SDK, file, HTTP,
  and MCP ingestion (#220). Matching input is rejected before embedding,
  enrichment, or storage, and existing file records are preserved on refusal.
  The default remains off; full dummy credentials can also match. See
  [scope and refusal behavior](docs/ingest-policy.md).
- Add a read-only, tenant-scoped A/B benchmark runner for retrieval
  configurations on an existing corpus, with chunk-ID relevance metrics,
  per-query losses, corpus fingerprints, and isolated learning state (#225).
  Model calls require explicit opt-in; query and result text are omitted by
  default. Synthetic benchmark MRR now counts missing probes as zero and
  reports historical found-only MRR separately (#224).
- Add an opt-in quickstart smoke runner for CLI and two stdio MCP clients,
  including source-evidence checks and repeat-indexing checks (#226).
  CLI search and answer gain `--require-rerank` to fail when reranking is
  unavailable or falls back; ordinary CLI behavior remains fail-open.

### Changed
- Calibrate relevance against utility and freshness in full and stateless
  recall pipelines; bound curiosity bonuses relative to incoming score scale
  and age (#227). `CuriosityBoost.bonus` now represents a fraction of that
  scale rather than an absolute score increment. Retrieval defaults and
  tenant/validity filters are unchanged.
- Improve onboarding and architecture documentation for SDK, CLI, HTTP, MCP,
  memory lifecycle, and a shared local archive walkthrough (#222, #223).

### Fixed
- Record token-budget before/after checkpoints in recall loss traces, while
  preserving first-pass snapshots across weak retries (#221).
- Keep all budget-selected memory text in answer-provider prompts instead of
  cropping each memory again to 400 characters (#228). The legacy preview
  remains for calls without a finite token budget; the budget still excludes
  prompt overhead, metadata, and output tokens.
- Correct source offsets for short paragraph tails after oversized paragraphs
  without changing chunk text or order (#229). Reprocessing affected sources
  can change stable chunk IDs; ordinary upserts do not remove legacy points,
  so old and corrected points may coexist until reconciled.

## [3.1.0] - 2026-10-29

- Add opt-in authenticated Streamable HTTP MCP with per-request service keys,
  tenant isolation, scope checks, and stateless JSON responses. Stdio remains the default.

- Add informational collection memory estimates to `doctor`, including
  heap RAM, page cache, disk usage, and JSON component counters. Missing
  telemetry warns without changing the diagnostic exit code.

- Add `vector.hnsw_ef` / `MNEMOSTACK_HNSW_EF` for query-time HNSW depth
  across CLI, HTTP, MCP, inspector, and synchronous/asynchronous vector
  stores. Unset values preserve Qdrant defaults. Document an opt-in
  TurboQuant 8-bit profile with rescoring and retained original vectors.
  Validation on five vector sets at a 1 GiB limit showed 2–20% lower peak
  memory with no loss of exact-neighbor recall; sequential p95 increased
  by 0.4–1.1 ms. These results compare complete profiles, not quantization alone.

- Make concurrency tests deterministic with bounded, synchronized snapshot
  writes and event-loop progress checks that do not depend on timer ticks.

## [3.0.0] - 2026-10-28

- **Native Qdrant BM25 text search** (#211). `recall.text_search: native_bm25`
  ranks the configured text payload directly on a Qdrant 1.20+ scored
  full-text index. It needs no client-side corpus or extra sparse vectors,
  respects the same filters, tenant scope, and validity view as other Qdrant
  retrievers, and keeps the existing `bm25` result/source contract.
  `mnemostack text-index` enables scoring on existing payload data, and
  `doctor` reports a text index without BM25 scoring as misconfigured.
- **BREAKING: Qdrant 1.20 is now required.** The service-level `lexical` and
  `qdrant_bm25` modes, plus `recall.text_search_fields`, were removed.
  Use `native_bm25` for server-side BM25, `sparse` for the existing sparse
  scorer, or `bm25` for a file-backed in-process corpus. Existing `lexical`
  deployments must run `mnemostack text-index` and switch the mode to
  `native_bm25` after upgrading Qdrant.
- **Removed legacy Python text-search APIs** (#211).
  `QdrantTextRetriever` and `build_qdrant_text_arms` are no longer exported
  from `mnemostack.recall`; `RecallConfig.text_search_fields` was removed
  with the legacy modes. Use the `native_bm25` configuration and
  `recall.text_key` for the payload field to index and search.
- **OpenAI-compatible LLM options from the environment** (#212).
  `MNEMOSTACK_LLM_OPTIONS` accepts a JSON object of request options for the
  `openai` provider across CLI, HTTP, and MCP deployments, including
  `reasoning_effort` and gateway-specific `chat_template_kwargs`.
  Explicit constructor `options` take precedence over the environment;
  malformed JSON and non-object values fail at provider construction.

## [2.6.2] - 2026-09-28

- **Tenantless graph reads outside recall are guarded too** (#207). The MCP
  `mnemostack_graph_query` tool, with auth off and no tenant configured,
  queried the graph unscoped and returned every tenant's triples while
  `mnemostack_search` on the same server refused. It now refuses when the
  graph holds several tenants (same two-query probe as the recall guard,
  re-checked every minute; a graph that cannot answer does not refuse, and
  `allow_cross_tenant` restores the old behavior). The unauthenticated
  `serve` startup check, which looked only at the collection, now also runs
  the recall guard over everything a tenantless recall reads, so a
  multi-tenant graph, or one tenant in the graph and another in the
  collection, refuses at startup rather than on every request.
  `GraphStore.tenant_sample()` is the graph's probe. Like the recall guard,
  this catches misconfiguration and is not a security boundary: it refuses
  only a graph verifiably holding several tenants — a probe that cannot
  answer lets the query through, and a sample is re-checked after a minute
  but kept while refreshes cannot answer — so untrusted clients need
  `--auth` (with auth off, a server-configured tenant confines the server
  to one tenant but is not access control).

## [2.6.1] - 2026-09-27

- **The LLM reranker accepts answers that echo its `ID=` label** (#204).
  The prompt labels each candidate `ID=R12: ...`; a model that answered in
  that form (`ID=R12 ID=R19`) had none of its ids matched, so the rerank
  silently kept the pipeline order. An answered id that matches no
  candidate as is is now retried without the label (and a trailing `:`),
  so a raw id that itself starts with `ID=` still resolves exactly (and
  the prompt's labels never take a shape such a raw id has). A rerank that
  keeps the original order because the LLM
  failed or no answered id matched a candidate is now marked
  `reranker:fallback` on the trace and in the degraded counter, as the
  scoring reranker's already was, instead of passing as a rerank; an
  explicit `NONE` verdict ("nothing relevant") is a valid answer in the
  default `relevant_only` mode and is not marked (in `full_reorder` it
  breaks the answer contract and is).

## [2.6.0] - 2026-09-27

- **Per-stage recall trace and loss report** (#200). `RecallTrace` recorded
  the retriever inputs, the fused order and the reranker's order, but not
  what the ranking pipeline did in between, so a memory that dropped out of
  the top results could not be traced to the stage that pushed it out. With
  a trace passed in, `Pipeline.apply` (and so `recall_flow`, the HTTP and
  MCP `include_trace` responses) now records the order after every stage in
  `trace.stages` (ids and scores only; with a tenant or `filters`, only
  results inside that scope are recorded, checked per snapshot, so a
  stage-injected record outside it never surfaces through the trace;
  results are unchanged). When a weak-recall retry rewrites `fused` to the
  merged order it returned, the first pass's order is kept in
  `trace.first_pass_fused`. `RecallTrace.loss_report(expected_ids,
  cutoffs=(1, 5, 10, 20, 30))` gives each expected id's position per
  retriever and per checkpoint (fused, each stage, post-rerank), or `None`
  when absent, and every move into or out of a top-k between consecutive
  checkpoints as gains and losses (after a weak-recall retry the merged
  order is the last checkpoint, `weak_retry_merge`). `StageTrace` is
  exported from `mnemostack.recall`.

## [2.5.0] - 2026-09-27

- **Tenantless recall over a verifiably multi-tenant collection is refused** (#193).
  `Recaller.recall(tenant=None)` meant "all tenants", so a consumer wired
  straight to a shared collection that forgot the argument silently searched
  every tenant at once — observed in a real deployment answering from another
  tenant's corpus with full confidence. A tenantless recall now probes the
  collection (two `limit=1` server-side queries, exact with or without a
  payload index on `tenant_id`; the answer is cached and re-checked every
  minute, one refresh at a time) and
  raises `CrossTenantRecallError` when what it would read holds more than
  one tenant — every collection behind the recaller is asked (an in-memory
  BM25 arm answers for the corpus it actually loaded), and one tenant each in
  two collections counts as two — on
  every public search surface of a recaller as configured — replacing its
  internals after construction is not covered (`recall`, `recall_async`,
  `search_many`, and
  so the answer generator's expansion retry, plus `synthesize`, whose
  `tenant=` scopes the supplied recaller and any directly supplied
  retrievers alike and backstops the merged report); collections with a
  single tenant, legacy points included, behave exactly as before, and a
  probe that cannot answer logs a warning. HTTP reports the refusal as
  `409` with the reason rather than a generic `500`. The scope is set once, not per call: `Recaller(default_tenant=...)`,
  `recall.tenant` in the config, `MNEMOSTACK_TENANT`, or `--tenant` on
  `search`/`answer`/`synthesize`/`serve`/`mcp-serve` — resolved once more at
  the top of `recall_flow`, so the pipeline stages (graph resurrection,
  learning state) and the post-pipeline backstop run under it too. On an
  unauthenticated `serve`/`mcp-serve` the scope is the surface's single
  tenant-resolution point, covering writes as well as reads, and the CLI's
  `feedback` and `resolve` default to the configured tenant too. Scoping
  hides points without a `tenant_id`: stamp an existing collection with
  `mnemostack tenant-migrate` first — a scoped `serve` warns at startup when
  it finds unstamped points. An unauthenticated `serve` refuses at startup
  to expose a multi-tenant collection, and `synthesize` reports the refusal
  instead of printing an empty report.
  `allow_cross_tenant=True` / `--allow-cross-tenant` restores the old
  behavior for deliberate cross-tenant tooling — documented as operating
  inside the trust boundary, not as a security control (with auth on, the
  service key still decides the tenant and none of this applies). A
  file-backed BM25 corpus is stamped with the configured tenant on the
  unauthenticated surfaces (`BM25Retriever(docs, tenant=...)` in the
  library, without mutating the caller's docs) so a scoped recall keeps its
  lexical arm, and the recaller logs once per arm when it has to skip an
  arm that cannot be tenant-scoped (previously silent). A blank or
  whitespace-only CONFIGURED tenant is treated as none; an explicit blank
  per-call tenant is refused rather than defaulted; nonblank tenant ids are
  never rewritten; a non-string configured tenant (YAML `tenant: 123`) is
  rejected at load. The graph is covered too (#194): the graph arm answers
  the same probe for the nodes it reads (two `LIMIT 1` Cypher queries over
  node `tenant` values; label-less, so on a single-tenant graph they scan
  every node, once a minute per recaller), so a tenantless recall over a
  graph holding several tenants, or one tenant in the graph and another in
  a collection, is refused. The graph resurrection stage, which walks the
  graph on its own, checks its graph together with the stores the recall
  read and the tenants of the results it would add to (so a direct
  `pipeline.apply(query, raw)` is covered too), and skips itself with a
  warning when they hold several tenants or cannot all be checked, instead
  of resurrecting any
  tenant's nodes (the recaller's `allow_cross_tenant`, also through a
  `QueryExpander`, lets it walk). An unreachable graph leaves the verdict
  undetermined, as for a collection — but the graph itself is then not read
  without a tenant: a tenantless recall, `synthesize` over direct arms and
  the resurrection stage read the graph only under a verdict that proved
  it and every other store they read single-tenant together, taken by a
  probe the graph itself answered. A graph that was down when the verdict
  was taken sits out until a verdict it answers (normally the next one,
  a minute later; a store that cannot answer keeps it out too), rather than
  being searched across tenants when it comes back. A collection that does
  not exist yet counts as holding no tenant, so a populated graph over a
  not-yet-ingested collection is read as before.
  `TripleExtractor.extract_and_store` takes `tenant=` like every other
  graph writer. `Pipeline.apply` takes `recaller=` (keyword-only), which
  `recall_flow` now passes; a `Pipeline` subclass overriding `apply` needs
  to accept it.
- **Configurable Qdrant quantization search parameters** (#196). On a
  quantized collection Qdrant scores candidates on the compressed vectors
  unless told otherwise, which can lower recall quality. New
  `vector.quantization_rescore` / `vector.quantization_oversampling`
  (`MNEMOSTACK_QUANTIZATION_RESCORE` / `MNEMOSTACK_QUANTIZATION_OVERSAMPLING`,
  `VectorStore(quantization_rescore=..., quantization_oversampling=...)`, the
  same on `AsyncVectorStore`) are sent as `search_params` with every dense
  query on every surface: HTTP server, inspector, MCP, and the CLI's
  `search`, `answer`, `synthesize`, `serve`, `mcp-serve` and `inspect`. The
  sparse lexical query never carries them. Unset (the default) sends no
  `search_params` at all, so requests are unchanged. Values are validated at
  config load (rescore a boolean, oversampling a finite number >= 1.0). A
  collection without quantization ignores the parameters, so they can be
  configured before quantization is enabled; `docs/recipes.md` has the
  step-by-step order and rollback. The same checks apply to values passed
  directly to `VectorStore` / `AsyncVectorStore`, and a non-numeric
  `MNEMOSTACK_QUANTIZATION_OVERSAMPLING` names the variable in its error.
- **An invalid configuration is a clean CLI error.** A config or env value
  rejected at load (bad value or wrong type), a config file that is not
  valid YAML, or one whose top level is not a mapping (`[]` and `false`
  included; an empty, comment-only or `null` file is still an empty config)
  now prints `error: invalid configuration: ...` and exits 2 instead of a
  Python traceback.

## [2.4.0] - 2026-09-04

- **New `openai` LLM provider — any OpenAI-compatible endpoint** (#187). The
  LLM registry knew only `gemini` and `ollama` (native `/api/generate`), so
  `serve --llm` could not talk to LiteLLM proxies, vLLM, llama.cpp server or
  API gateways. `--llm openai` speaks `POST {base}/v1/chat/completions`: the
  base URL comes from `llm.host` / `MNEMOSTACK_LLM_HOST` (a URL already
  ending in `/v1` is accepted, bare `host:port` gets a scheme), the Bearer
  token from `MNEMOSTACK_LLM_API_KEY` (unset or `none` sends no auth header,
  for keyless vLLM), and `--llm-model` passes through as `model`. Base URL
  and model are required and fail loud at construction — gateways have no
  meaningful defaults. The embedding-host inheritance stays ollama-only:
  an Ollama embedding endpoint is never a valid chat/completions base URL.
  Redirects are refused (a 3xx must not carry the bearer token to another
  origin), and SDK-level `token_param` / `options` knobs cover reasoning
  models that reject the classic `max_tokens` / `temperature` fields.

## [2.3.2] - 2026-09-03

- **An unconfigured graph no longer costs every request** (#181). The server's
  documented default still points the graph at `bolt://localhost:7687`, but the
  neo4j driver is lazy — constructing it never connects — so a store that was
  not there was rediscovered per query, by BOTH Bolt-owning components: the
  graph retriever and the graph-resurrection stage each paid refused Bolt
  attempts and logged a stack trace on every recall. An unreachable store now
  trips a shared 60-second cooldown: one warning naming the URI (userinfo
  redacted) and the window, then zero connection attempts until it expires,
  after which ONE half-open retry probe runs even under concurrent traffic —
  the first caller through claims it, a burst does not turn window expiry into
  one timeout per in-flight request — and a probe that succeeds clears the
  window at once, so a Memgraph that boots after the server rejoins without a
  restart. The bound holds from the first failure on; the very first contact
  is deliberately not serialized, since gating a healthy cold start behind one
  probe would cost every concurrent request its graph arm. A probe that
  reaches the store but fails as an operator error (bad Cypher, auth) releases
  the claim — reachable is reachable — and `DatabaseUnavailable` (Bolt answers,
  database down) counts as unreachable, since it too fails identically until
  an operator acts. A query with no graph-eligible words never consumes the
  claim. The breaker is per component (each carries its own credentials and
  can target its own store): a dead store costs at most one attempt per
  component per window. Health endpoints keep their live, bounded, silent
  probes — their job is to notice recovery immediately. Only connection-level
  failures trip the cooldown; a bad query or auth mistake keeps the loud
  per-call log, because those need fixing, not silencing. A driver whose
  CONSTRUCTION fails (a malformed URI — equally identical on every call, and
  previously a silent `None` retried forever) trips the same cooldown, so the
  cause is named once a window instead of never.
- **An explicitly empty `MNEMOSTACK_GRAPH_URI=` / `MNEMOSTACK_MEMGRAPH_URI=`
  disables the graph on the server path** (#181). The CLI has always had
  `--memgraph-uri ""` as the off switch, but a deployment configured only by
  environment — a container — had none: the env override ignored empty values
  and the documented localhost default won. For these two variables PRESENCE
  now decides, not truthiness, and the canonical name wins over the alias
  whenever it is present at all — an explicit empty string is a statement, not
  an accident to skip. This is a deliberate exception to the config layer's
  usual empty-means-unset rule, resolved in exactly one place (the config
  layer itself), so every consumer of the configuration agrees on whether the
  graph exists. An absent variable still expands to the documented server
  default; a file-configured URI is used as configured; a present-and-empty
  variable disables the graph even over a config file.
- **The configured Ollama host reaches the LLM on every surface** (#180). The
  embedding path resolves its host through `provider_kwargs` — the shared
  resolution point whose docstring promises a configured host can never be
  accepted by the config schema yet silently dropped — while the LLM was built
  with `model_kwargs` (model only) at eight call sites across the server, MCP
  and the CLI: `--ollama-host` pointed embeddings at the GPU box and every LLM
  call dialed localhost, so `/answer` returned empty 200s and the reranker
  logged `rerank failed` on a box with no local Ollama. `llm_kwargs` is the
  sibling resolution point used everywhere now; for the ollama provider the
  host inherits the embedding host (one box serving both models is the common
  deployment), and `llm.host` / `MNEMOSTACK_LLM_HOST` overrides the
  inheritance for split ones. The timeout (`llm.timeout` /
  `MNEMOSTACK_LLM_TIMEOUT`) is deliberately NOT inherited from the embedding
  timeout — generation is a different workload, and a short embedding timeout
  would cut off long answers. `OllamaLLM` itself now resolves
  explicit host → native `OLLAMA_HOST` → localhost, the same chain the ollama
  embedding provider has always documented; the README already claimed
  `OLLAMA_HOST` applied to "embeddings / LLM", and now it does.

## [2.3.1] - 2026-08-22

- **No payload value can raise out of a recall** (fixes a crash in 2.3.0's access accounting): `access_count` and `last_accessed` are ordinary payload fields a client fills, and the freshness stage coerced the counter a second time on its way into `compute_access_boost` — catching `TypeError`/`ValueError` but not `OverflowError`. `int(float("inf"))` raises exactly that, so a point carrying `access_count: inf` killed the entire recall **even with `access_bonus_max=0`**: the crash happened upstream of the switch meant to disable the feature. The stage no longer second-guesses the value; it hands the raw payload field to the one function that owns what a bad counter means, which already clamps huge integers and now covers non-finite floats too. `last_accessed` gets the same treatment for `TypeError`: a `datetime` or `bytes` in that field has a `.replace` taking different arguments, so the parse raised instead of failing to parse — an unreadable stamp now reads as "no evidence of use", the neutral 1.0, rather than a 500.

- **A memory with no event time ages by when it was written**: the freshness stage read the configured `timestamp` key, fell back to a date in the `source` filename, and then gave up — substituting a flat `0.5` for anything with neither. That is not a neutral default: it is the same number at a day old and at a year old, so such a memory never aged by anything at all. And it is not a rare corner — `timestamp` is optional on ingest, so every client that does not send one had its whole corpus frozen at that constant (the hermes connector did not send one until its 0.9.2, which is how this surfaced). `indexed_at`, which the ingest pipeline stamps on every point, is now the last resort in that chain: below the event time and below a dated source filename, both of which are evidence about the CONTENT, and above nothing at all. A point predating the `indexed_at` stamp, or carrying an unparseable one, still gets the historical `0.5` — and `indexed_at` is read as **strict ISO** here, unlike the configured `timestamp` key, which may legitimately be a numeric epoch in a foreign collection: this field is written by the stack itself and always written as ISO, so a number in it is corruption, and reading `12345` as 1970 would bury the memory at the bottom of every recall where ignoring it merely declines to age it. **`mnemostack index` and `index-markdown` now stamp the field too** — they were the write paths that did not (the markdown indexer bypasses `Ingestor` entirely), so documents indexed through either were exactly the ones this fallback could not reach. One instant per run, applied where all three chunking branches (prose, `--code`, sliding windows) converge rather than in each of them. Both merge paths **never set the field** (one shared `carry_write_time` rule, not a copy each): it carries whatever is stored — including a malformed value, since requiring a well-formed one would promote exactly the corrupt stamps the reader neutralises to *maximally fresh* — and leaves a legacy point without one untouched. A payload refresh rewrites fields; it does not write the point, so it has no business claiming to know when the point was written, and restamping would reset the age of an entire corpus to today. **The write stamp deliberately does not arm the echo penalty.** That penalty means "probably meta-noise from the conversation happening right now", which is a claim about when the content happened; `mnemostack index` stamps every point it writes with the current time, so letting an import arm it would halve the score of an entire archive for being loaded today. Expect ranking to move on any deployment whose collection lacks event times — that is the point, and the direction is that old material stops being indistinguishable from new.

- **Being used stops costing a memory its rank — `compute_decay` becomes `compute_access_boost`**: the freshness stage multiplied every blended score by a decay measured from `last_accessed`, which made retrieval strictly punishing. A memory recalled ONCE and then left cold fell to 0.56 within a month and hit the 0.1 floor within four, while a memory nothing had ever found kept a flat 1.0 forever — so junk nobody wanted outranked a useful fact nobody had needed lately. 2.3.0 shipped `serve --record-access` with that asymmetry documented as an Ebbinghaus trade; it is not one. Ageing by AGE was never the missing piece: it is the same stage's `freshness` term, computed from the memory's own timestamp and blended in by `freshness_weight`. Anchoring the access term to `indexed_at` — the obvious repair — would simply have counted age twice, once softened by that weight and once at full multiplicative strength. The two causes of a rank change are now separated: `freshness` answers "how old is this?", and the access term answers "has it been useful, lately?" — as a BONUS in `[1.0, 1 + access_bonus_max]` that decays back toward 1.0 and stops there. Use can raise a memory's rank; it can no longer lower it. Because this is the one term a recall's own output feeds back into, three things bound it: a small default ceiling (`access_bonus_max`, 0.25, reached at 10 accesses — the ceiling is hit rather than approached, so the knob means the bonus an operator actually gets), saturation in the counter so each further access buys strictly less than the one before, and recording restricted to points actually handed to the caller. **Setting `--access-bonus-max 0` (`MNEMOSTACK_ACCESS_BONUS_MAX`, or `access_bonus_max=0` on the pipeline builders) removes the access signal from ranking entirely** — that, not a preserved copy of the old model, is the compatibility answer for a deployment that stamps these keys but does not want them steering rank — and it is reachable from every recall surface alike — `serve`, `search`, `answer`, `mcp-serve`, the env var and the library builders, all through one resolver, because a knob whose wiring is retyped per entry point is a knob some entry point will not have (three shipped without it before this was caught), because a knob only a library caller can set would be no answer for the deployment that needs it (leaving `--record-access` off does not help there: the stage reads those keys whoever wrote them). Configured values are clamped to `[0, 1]` in `ServerConfig.__post_init__`, so every construction path shares the bound. A deployment that records no accesses is unaffected either way: an absent or unparseable `last_accessed` is exactly 1.0, as before. The payload key a recall reports is renamed `decay_factor` → `access_boost`, since the number is no longer a decay. `serve --record-access` remains **off by default**.

## [2.3.0] - 2026-08-21

- **Source-scoped retraction and a reconciliation listing — `source` on `POST /invalidate` and `DELETE /memories`, plus `GET /memories?source=…`**: the lifecycle surface only accepted explicit id lists, but the operation every client actually performs is "this file was rewritten (or this session reset) — forget what came from it", and there was no way to obtain those ids from the service. Both endpoints now take exactly one selector, `ids` or `source`; a source-scoped call is tenant-guarded and `index_root`-guarded like the id path, processes a bounded batch, and reports `complete: false` when more remain so the caller repeats until done (an unbounded delete-by-filter is one request that can run for minutes and cannot be metered). Matches are re-validated against each point's payload before anything is touched — the store's value match also matches an array payload containing the value, so a chunk whose `source` is `["a.md", "b.md"]` is not part of `source: "a.md"`. The new `read`-scoped listing returns `{id, content_hash, timestamp, indexed_at}` per point (ordered by id, `after`/`limit` pagination) and deliberately **no memory text**: it exists so a client can detect that its state and the service's have diverged — the failure mode where files silently never get re-indexed — without becoming a second read channel for memory content. `content_hash` is the source snapshot written at ingest; points stored before that feature return `null`, and `timestamp` is returned in the deployment's own domain (an ISO string under the default `recall.timestamp_format`, a number under `epoch`/`epoch_ms`) so the comparison a client makes is against what it actually stored. The listing takes the same `index_root` owner guard as its siblings, pushed down to the store (match that root, or carry none) rather than filtered in Python — a guard applied after the fact lets a bounded page scroll every point of the OTHER roots to fill itself, which is the collection-scale request this surface exists to avoid — and `timestamp` is preserved even at the Unix epoch, where a falsy test had silently substituted the legacy mirror. Source-scoped retraction is **first-retraction-wins**: a point the source already had invalidated is not restamped by a later source-scoped call (and is not counted in `requested`), because `invalidated_at` records when the memory was actually retracted; retract by id to change an existing retraction's bounds. The `after` cursor is validated and coerced in the same id domain as the lifecycle selectors — a collection using INTEGER point ids paginates correctly (the cursor travels as JSON text, and the store distinguishes `7` from `"7"`), and a malformed cursor is a `400` rather than an empty page that falsely reports the listing complete.

- **A floor-guaranteed result says so in a way that expires by itself** (closes #169): a result the vector floor APPENDS is on the page because the floor guarantees it, not because the ranking chose it, and consumers that treat a result list as a ranking need to tell the difference — the weak-recall merge must not let a guaranteed extra outvote a genuine hit. Marking it was easy; knowing when the mark stops being true was not. A later stage can legitimately promote that result, and nothing on the recall path can detect it: a pipeline may be composed entirely of stages that do not score (`ClassifyQuery` alone is a legal `Pipeline`), and `apply_rerank_safe` is fail-open, so a configured reranker that raised leaves one present with nothing reranked. Both proxies were tried and both were wrong in opposite directions. The mark is now the SCORE the floor stamped (`RecallResult.floor_score`), read through `is_floor_extra(result)`, which answers "the floor put it here and nothing has rescored it since" — so any stage that rescores the result retires the claim by doing its own job, and no one has to notice a re-ranking happened. It errs conservative: a stage that re-ranks without changing that result's score leaves the claim standing, which costs the result a vote in a weak-recall merge but never lets a guaranteed extra outrank a genuine hit.

- **One identity rule, everywhere the stack merges** (closes #172): the vector floor was fixed in #168, but the dicts that BUILD the lists it later sees still keyed the raw id — the fusion's own dedup, the recaller's merge dictionaries in `search_many`, the query-expansion path and the retriever path, the arm-attribution helper, the raw-vector-score lookup, and the low-confidence fallback's merge — a separate vector call, and so exactly the kind of second opinion that reports one memory under the other representation. The harm is not just a memory listed twice: RRF's `limit` cut then spends two of the caller's slots on it and drops a genuinely different memory to make room, and `sources` reported a memory both arms found as found by one — a wrong answer in the response and wrong evidence for the reinforcement that reads it. All of them key through `memory_key()` now, which moves to a leaf module (`recall/identity.py`) because `recaller` imports `fusion` and a rule living in either would make the other a cycle; `recaller` re-exports it, so existing imports keep working. Three of these sites carry BARE IDS into the fusion rather than objects, so the fusion's own key falls through to the value — normalising the dicts alone would have left the two disagreeing again; one list is mixed, with the MCA arm contributing objects and the retriever arms ids. And because the fusion now COLLAPSES what it used to list twice, it hands back a survivor carrying the arms of the copy it drops — a REPLACEMENT, never an edit: the objects it fuses are the caller's own (`merge_results` fuses a caller's memories directly, and `/answer` returns those originals unchanged when it REJECTS a retry, to represent what the served draft was generated from), and `dataclasses.replace` is no protection because a shallow copy shares the very `sources` list. Pooling in place put a discarded retry's arms on the caller's memories. The replacement copies `payload` too, since the fuse loops downstream write into it, and the whole operation is fail-open — a frozen dataclass copies happily and raises on the next line, which must not break a public function for input it used to accept; the item is simply handed back unpooled. Mapping items are pooled too, the shape `_get_key` documents as supported. One more consequence of the collapse: an arm whose weight is 0 casts no vote and now cannot claim the representative object either — keyed raw it was spared that by accident, because its `7` and an enabled arm's `"7"` were two entries and the fused key found the enabled one. Registering is not the same as representing, though: the same dictionary is where the non-expansion path finds the FLOOR's candidates, so a muted arm's hits are still registered — they simply yield the representative slot, carrying whatever was pooled onto them, to the first arm that votes. The pooling itself matters because the generic callers (query expansion, inference retry) have no merge step of their own, so an arm that found the memory under the other representation would otherwise vanish from `sources` — trading a duplicate row for a wrong attribution. And it gives each list ONE vote per memory: a list naming the same memory at two ranks would otherwise let a single arm out-vote genuine agreement between two — the same rule the weak-retry merge had to learn for its own passes, now held once, where every caller shares it.

- **The vector floor stops seating one memory twice** (closes #168): a point id is `str | int` in Qdrant, and one memory's representation can differ between the arm that ranked it and the arm that offered it as a floor candidate. `_apply_vector_floor` compared RAW ids in all three of its places, so a guaranteed candidate carrying `"1"` was invisible to a page already holding `1` — the same memory was appended a second time and the caller's page showed it twice. Keying the candidate pool raw did further damage the dedup on the way out cannot undo: two views of one memory each took a slot of `[: vector_floor]`, so a DIFFERENT memory the guarantee was meant to seat was sliced away before anything could notice it. All three now key through `memory_key()`, the identity rule the weak-retry path already settled on — it moves here, beside `RecallResult`, because a rule stated twice is a rule that drifts, and this is the fourth place to learn it independently.

- **`QueryExpander.recall` carries the caller's scope** (closes #166): this class is exported from `mnemostack.recall`, and its `recall()` dropped `tenant`, `include_invalidated` and `as_of` on the floor — so a multi-tenant library caller reaching for the documented-looking export got an unscoped read: no tenant on the retrievers, no tenant backstop after fusion, retracted facts visible, no error and nothing on a trace to show it. The scoping keywords are now forwarded to EVERY recall it makes, the original query and each paraphrase alike, and on both fallback paths (a query `apply_to` declines, and a model that returns no usable paraphrase) — those are the common ones, so scoping only the expansion branch would have left the leak open for ordinary queries. `trace=` is threaded too: the original query writes into the caller's trace, each paraphrase records into its own and is folded back with its retriever entries labelled `:expansion` and stamped with the paraphrase in `query`, so the extra retrieval an operator pays for is the extra retrieval they can see. Degradations carry over without re-`mark()`ing, which would count one failure twice in `/status.degraded_events`, and `fused` is rewritten to the merge the caller actually receives — passing the caller's trace to the original query's pass otherwise leaves it describing that pass alone, or empty when `include_original=False`. `post_rerank` is left alone on purpose: it means the reranker's order on the candidates it was given, and no reranker was shown a cross-query merge. Nothing in the shipped HTTP/MCP/CLI surfaces routed through this method — they all go through `recall_flow` — so this was never a live leak in a default deployment, but it was a public export whose failure mode was silence.

- **`mnemostack index --tenant <id>` — the fixed-window indexer is tenant-aware** (closes #160): `index-markdown` and the library ingest path had `--tenant`, and the remote write surface scopes ids by the key's tenant, but the plain `index` command wrote UNSCOPED ids. An operator indexing the same document a client had POSTed to `/memories` therefore created a second, parallel copy — invisible to tenant-filtered recall and unmanageable by `--prune` (2.2.0 only narrowed the docs claim; this is the feature). The id now comes from the library's `stable_chunk_id` with the tenant, so all three write paths agree on the id for a chunk and re-indexing what a client wrote deduplicates onto its points; `tenant_id` is stamped once immediately before upsert (no chunking branch can forget it), and the existing-id scan, upsert, `--prune` and `--refresh-payloads` are all tenant-scoped — pruning one tenant's edited document leaves another tenant's copy of the same source intact, and a refresh patch cannot touch a point recreated under another owner mid-run. Two guardrails come with it: `--recreate` is **refused** under a tenant (it drops the whole shared collection, which would delete every other tenant's points — same refusal `index-markdown` has), and the tenant's storage quota is enforced (`--quotas-file` / `MNEMOSTACK_QUOTAS_FILE`) before a single embedding call, so this path can no longer blow past `mnemostack quota set`. The quota check is on the run's GROSS growth rather than the net after `--prune`, because this indexer streams batch-by-batch (constant memory on a large corpus) and prunes only after the upserts land — a tenant at its cap re-indexing an edited corpus needs the cap raised for the run. `--tenant ""` is refused rather than silently indexing unscoped, and `tenant=None` reproduces the historical id byte for byte and writes no stamp: single-tenant deployments are untouched.

- **Server-side access accounting — `serve --record-access`**: the recall pipeline's freshness stage has always READ `access_count` and `last_accessed` (each recorded access extends a memory's effective half-life, so a fact that keeps being retrieved decays more slowly), but nothing in the stack ever WROTE them. Reinforcement therefore only worked if every client stamped the payloads itself — each one reimplementing the same read-modify-write, and one client forgetting silently disabled the stage for everyone sharing the collection. The service is the only party that sees every retrieval, so it can record the access where the retrieval happens: with the flag (or `MNEMOSTACK_RECORD_ACCESS`) every point a `/recall` or `/answer` returns gets its counter incremented and its timestamp stamped, inside the same worker thread that ran the recall, at a cost that is constant in the number of hits (one batched counter read, the store's own existence/ownership pre-check, and one batched write — three round-trips whatever the page size, not one per point). **Off by default** — it turns reads into writes, which is a cost and a data change an operator must choose. Three properties are contractual: it is **fail-open** (a failed write is logged and counted, never raised — the response is identical either way, since bookkeeping must not fail a recall whose results the caller already has); it is **best-effort** (Qdrant has no atomic increment, so the new count comes from the payload the recall already read, and two concurrent recalls of one point can record a single increment — the reader clamps reinforcement at 10 accesses, so the drift is worth far less than a lock per hit); and it writes only **point ids of the caller's tenant** (patches go through the store's tenant-aware batch hook, and a hit that is not a vector point — a knowledge-graph node is named, not addressed by point id — is filtered out before the write, so one graph hit cannot fail the whole batch and cost every other hit its bookkeeping). **Read the ranking note before enabling it.** This does not only add a counter: `compute_decay` returns 1.0 when `last_accessed` is absent, and nothing in the stack wrote that key before, so confidence decay has been INERT on every deployment that did not stamp the keys itself. Recording makes the stage live, and the effect is asymmetric in a way the reinforcement framing hides — a point recalled ONCE and then left cold starts decaying from that moment, while a point NEVER recalled keeps the undecayed ceiling forever. At the preset 30-day half-life: one access then silence scores 0.87 after a week, 0.56 after a month, and floors at 0.10 after about half a year, against a flat 1.0 for a memory nothing ever found. The factor multiplies the whole blended score, so `freshness_weight` does not scale it down, and it applies to pipeline recalls only (`full_pipeline`, the default) — raw RRF output is unaffected. That is the Ebbinghaus trade (recency of USE is the signal, and a memory nobody retrieved has no use to be recent), stated so it is a choice rather than a surprise. Under `text_search=qdrant_bm25` the recorded values are written correctly but do not reach RANKING for a point returned only by the lexical arm until the service restarts — that arm serves payloads from its startup snapshot, the same property already documented there for invalidation and deletion; refreshing the corpus per recall is deliberately not attempted, since the snapshot is what makes the arm cheap. Two smaller notes: the write is fail-open on errors but not on LATENCY — it is awaited before the response, bounded by the store's own timeout and one batch — and a `include_invalidated` / `as_of` query stamps the retracted points it surfaces, so a forensic read leaves a touch mark. New counters `mnemostack.access.recorded` / `…record_failed`.

- **`serve --retry-on-weak` — ask a nearly-empty recall again, in other words**: the stack has always carried the paraphrasing machinery (`QueryExpander`) and the answer path already retried its own sub-recalls, but `/recall` had no policy for "this returned nothing, try saying it differently". Now it can: with the flag (or `MNEMOSTACK_RETRY_ON_WEAK`), a recall whose result count falls below `--retry-weak-below` (default 1 — only a recall that returned NOTHING) is paraphrased by the answer LLM and asked again, and the rounds are FUSED — reciprocal-rank fusion across the original pass and each paraphrase, the same mechanism the stack uses to combine rankings of the same items from different queries. Fused, not concatenated, because concatenation is arrival order: a poor hit from the first paraphrase would hold a slot ahead of a better hit from the second, the budget trim would cut "the ranked prefix" of a list that was never ranked, and the trace would report that order as the one recall returned. Results come back carrying their FUSED score, like the query-expansion path — publishing each object's pre-fusion score would print numbers that do not describe the order they appear in, and a client sorting by score would undo the ranking. One memory stays one memory across passes: a store may return a point id as `1` in one pass and `"1"` in the next, so the retry canonicalises hits by `str(id)` BEFORE fusing them — a second notion of identity next to the fusion's own would seat the same memory in two slots of the caller's page. Ties are broken by pass order, so at `limit=1` a paraphrase's hit has to be found by more than one pass, or ranked higher, to take the single slot — being better phrased is not by itself enough. A paraphrase that returns only memories the caller already had still counts: finding the same memory twice is evidence about its rank, so the rounds are fused whenever a paraphrase retrieved ANYTHING, not only when it retrieved something unseen — reachable as soon as `--retry-weak-below` is above 1. Only paraphrases that come back empty leave the original results and their scores untouched. The `--vector-floor` guarantee survives the merge: each pass keeps that promise by returning MORE than `limit` (the guaranteed vector candidates are appended past the cut), so the floor is re-applied to the fused list in the order `recall_flow` itself uses — cut, then floor, then budget — and a retried recall honours the same contract as one left alone. With `include_trace`, each folded-back retriever entry carries the paraphrase that produced it in `query`, so two passes in one trace stay tellable apart (an inner expansion's own variant text, when it recorded one, is what actually reached the retriever and is kept). It also means every paraphrase is asked — a later one can outrank an earlier one, so stopping as soon as the page looks full would discard the better answer unread. **What counts as weak is a COUNT, not a score**, deliberately: fused scores are RRF values (`1/(k+rank)`), so they encode position in a list rather than confidence — a query whose only hit is irrelevant scores exactly as high as one whose only hit is perfect, and thresholding that would look like a quality signal while measuring nothing of the sort. Bounded by construction: ONE extra round, never a ladder, and at most two paraphrases, so a query that fails twice costs a known amount instead of an escalating one. A RETRY NEVER RETURNS LESS THAN IT WAS GIVEN: the fusion reorders by rank and the token budget stops at the first item that would overflow, so together they could leave the caller holding fewer memories than they arrived with — a corroborated newcomer taking the front, the smaller memories behind it trimmed away. When the merge cannot carry at least what the recall arrived with, the retry is a no-op and the original results come back with their own scores on them. That is a rule about the SIZE of the response and deliberately not about its membership: at a fixed `limit` a better-ranked memory does take a weaker one's slot, and it takes less than corroboration to do it — RRF scores a rank-1 hit the same wherever it was found, so a SINGLE paraphrase's single hit already ties the original's best and outranks whatever the original pass put last, which is the whole point of fusing the rounds — so `weak_retry_recovered` counts the NET gain, not an absence of swaps. Note that a retried response reports RRF scores (~0.01–0.05) where an unretried one reports the retriever's similarity scale: `score` is comparable within a response, never across a retried and an unretried one. `--retry-weak-below` is also settable as `MNEMOSTACK_RETRY_WEAK_BELOW`, so an env-configured deployment can tune the threshold it can already switch on. A recall that already filled the caller's `limit` is never retried even when the threshold is set above it — this feature exists to FIND more, not to re-rank a full page — and the token budget is re-applied to the MERGED list, because two lists that each fit it concatenate into one that does not, and the budget is documented as a hard cap on the response. `/answer` does not run this policy at all: its generator already performs inference and expansion retries over a fresh sub-recall, so a paraphrase round in front of that is a second bill for the same idea, and `AnswerRequest` has no field with which to decline it. Every recall in the retry carries the caller's tenant, filters, validity view and token budget UNCHANGED — the retry is the same question asked differently, not a wider one (a retry that quietly widened scope would be a tenant leak wearing a feature's clothes; this is also why it does not route through `QueryExpander.recall`, which takes no tenant — see #166). **The bill is bigger than one LLM call**: each variant repeats the caller's own recall — same pipeline, same reranker — so with a reranker configured (the `serve` default when an LLM is present) a weak recall costs up to THREE LLM calls (one paraphrase plus one rerank per variant) and two extra retrieval rounds. That is the price of the retry being the same question rather than a cheaper one. Off by default, and the per-request `retry_on_weak` field can only opt OUT: the client pays nothing for this while the server pays that bill, so switching it on is the operator's decision, like every other spend knob. A deployment with no LLM configured, a paraphrase that fails, or a retry that finds nothing all leave the original results untouched — a failed retry is a recall that did not improve, not a failed request. With `include_trace`, each paraphrase recalls into a trace of its own and its retrieval entries are folded back labelled `:retry` (the extra work is exactly what an operator reading a trace wants to see), degradations from the second pass carry over verbatim, and `fused` is rewritten to the order actually returned — sharing one trace across passes would have left it describing the LAST paraphrase while the response carried the merge. New counters `mnemostack.recall.weak_retry` (labelled with the tenant — it marks the ATTEMPT, where the bill is incurred, so a tenant whose paraphrases keep failing is visible and not only the ones whose retries helped), `…weak_retry_recovered`, `…weak_retry_failed`, `…weak_retry_no_variants`, `…weak_retry_unavailable` and `mnemostack.server.recall_retried` make the extra spend visible next to the per-tenant metering. `weak_retry_failed` and `weak_retry_unavailable` count toward `/status.degraded_events`; `weak_retry_no_variants` deliberately does NOT. That branch catches two different things and the retry reads the provider's own verdict to tell them apart, rather than guessing from an empty list: a provider reporting `ok=False` (this stack's providers signal failure by returning it, not by raising) is a fault — `weak_retry:paraphrase_failed` on the trace, and `/status` sees it once through the expander's `query_expansion.errors` — while a healthy model that answered with the query itself, which the expander drops as a duplicate, is the routine `weak_retry:no_variants` note. A working deployment whose model had nothing new to say must not read as a broken one, and an outage must not read as a shrug.

## [2.2.0] - 2026-08-20

Mnemostack 2.2.0 turns the deployed service into a bidirectional memory
control plane: clients can create, retract, and erase tenant-scoped memories
over HTTP, create memories over MCP, and write temporal graph triples. The
same shared validation and ingest path backs both transports, with
store-backed idempotency before embedding cost, write-scope authorization,
tenant quotas, and per-tenant request and embedding-spend metrics.

### Added

- **Remote write surface — `POST /memories`, `POST /triples` (HTTP) and `mnemostack_remember` (MCP)**: until now the service API could read (`/recall`, `/answer`) and correct (`/feedback`, MCP invalidate) — but never CREATE memories: ingest lived exclusively in the CLI/library next to the stores, which made a deployed multi-tenant service read-only for its clients. `POST /memories` takes a batch of `{text, source, offset, timestamp, tags, metadata}` items, embeds them SERVER-side (clients need no provider key), and stores them stamped with the key's tenant. Cost and abuse discipline is built in end to end: ids are deterministic from `(source, offset, text)` and duplicates are detected against the STORE — a retry or a re-sent conversation returns `duplicate` at zero embedding cost; requests are bounded (64 items, text/metadata/tag caps, reserved-namespace metadata rejected loudly — a client cannot plant `tenant_id`, `_embedding_space` or any structural key); the tenant's storage quota is enforced before any write (`507`, alongside the existing per-tenant `429` rate limit); and the embedding-space guard refuses mixed-space writes (`503`). Long documents pass `chunk: true` and are split server-side into the fixed windows `mnemostack index` uses at its default `--chunk-size` — in UNSCOPED (single-tenant) deployments with default settings the chunk ids are identical across both paths, so `--prune`/refresh/`resolve` treat remote documents like operator-indexed files (a custom `--chunk-size`, the section-aware markdown indexer, or tenant-scoped writes — whose ids are tenant-prefixed by design while the fixed-window `index` command is unscoped (a tenant-aware `index` is tracked as #160) — produce different ids) — with the total expansion capped per request (128 chunks). Deployments with a non-default `recall.text_key`/`timestamp_key` are honored (the keys are validated at service BOOT: blank values, the underscore namespace, equal text/timestamp keys, and collisions with any payload field the pipeline writes — including lifecycle markers — refuse startup loudly): the payload mirrors the text and the (ISO-validated, domain-converted) event time under the configured keys, so remote memories recall exactly like operator-indexed ones. Same-tenant writes are serialized in-process (quota preflight and duplicate detection are read-then-write sequences); cross-worker writers remain best-effort, as the quota contract has documented since it shipped. `POST /triples` brings the knowledge-graph write to HTTP parity with the MCP `mnemostack_graph_add_triple` tool: structured facts only, nodes/edges stamped with the key's tenant, and BOTH surfaces enforce one shared triple contract — non-blank UTF-8 entities capped at 512 chars, predicates as relation identifiers (a letter in any script, then letters/decimal digits/underscores; case variants merge by store convention, punctuation/space variants are rejected as silent-collision hazards, and number-like non-digit characters — superscripts, Roman numerals, circled digits — are rejected because the store's sanitizer would mangle or Cypher would refuse them), and ISO validity bounds with ordered intervals ('current' as the open upper bound). The MCP `mnemostack_remember` tool exposes the same contract (same validator, same caps, same dedup) to agent clients; use the existing invalidate paths to retract. Under auth all writes require the `write` scope; with auth off the endpoints serve the historical single-tenant mode unchanged.

- **Remote lifecycle surface — `POST /invalidate` and `DELETE /memories` (HTTP)**: the write surface above could create memories remotely but not retract or erase them — retraction lived only in the CLI and the MCP invalidate tool, so a service client (or a GDPR right-to-erasure request) had no remote path to remove data. `POST /invalidate` is the HTTP twin of `mnemostack_invalidate`: it marks points stale non-destructively (`invalidated_at`, optional world-time `valid_until`, optional `index_root` owner guard), and `DELETE /memories` hard-deletes points — vector, payload, and text — irreversibly. Both are `write`-scoped and tenant-guarded server-side (only points stamped with the key's tenant are touched; foreign or unknown ids are skipped indistinguishably, so response counts are not an existence oracle), bounded at 256 ids per request, and validated up front against the store's id domain (UUIDs or unsigned 64-bit integers; ISO-8601 timestamps; non-blank owner guard — `400` before any store round-trip, and a JSON boolean is rejected at the schema rather than coerced onto numeric point ids 1/0). ASCII digit-only string ids are matched as integer ids on both surfaces, duplicate ids count once, and both endpoints take the same `index_root` owner guard (points carrying no `index_root` tag are not protected by it). The MCP `mnemostack_invalidate` tool now enforces the same shared contract (previously unvalidated timestamps/ids are rejected as `invalid_argument`) and reports `error_kind` on every failure, matching `mnemostack_remember`. Operational caveats, documented in deployment.md: `DELETE /memories` carries a JSON request body, so proxies must preserve DELETE bodies; an in-process BM25 corpus built from Qdrant payloads is a startup snapshot and can keep serving deleted text until restart; file-backed BM25 corpora and graph facts are separate stores and are not touched by `DELETE /memories`; and lifecycle calls racing remote ingest across workers remain best-effort.

- **Per-tenant metering in `/metrics`**: quota and rate-limit *enforcement* were already per-tenant, but the counters were not — a service operator could not see which tenant was burning the deployment's embedding budget. Under `--auth` every authenticated request now increments `mnemostack_tenant_requests_total{tenant,endpoint}` (endpoint = route template, bounded cardinality), the `/memories` write path attributes embedding cost per tenant (`…_embedded_chunks_total` / `…_embedded_chars_total` — counted in the shared ingest layer with exception-aware emission — spend is attributed even when a later ingest step (upsert, storage) fails the request, while an embedding-space guard rejection aborts before any provider call and is not billed (a hard mid-batch crash bills the request's full item count as a bounded upper bound) — and the MCP remember tool attributes identically; duplicates and reactivations of invalidated points, which reuse the stored vector, cost zero, and a retry-ladder re-submission counts once; `RemoteMemoryResult` gains an additive `embed_attempted` field carrying the same per-item attribution), and guardrail rejections are counted per tenant (`…_quota_rejected_total` for 507s, `…_rate_limited_total` for 429s). Auth-off deployments emit no tenant metrics (the global counters already cover them). deployment.md gains the metering reference plus example Prometheus alerting rules (degraded recall, ingest failures, answer errors, per-tenant quota/rate/budget). Service keys are re-verified on every request and MCP tool call: file-keystore revocation takes effect on the caller's next call, while the OpenBao adapter's positive cache bounds grant-change latency to `MNEMOSTACK_OPENBAO_CACHE_TTL` (5 seconds by default).

## [2.1.0] - 2026-08-07

### Added

- **Graph hits participate in filtered recall via chunk attribution** (closes #151): under payload `filters={...}` the knowledge-graph retriever used to contribute nothing — graph nodes carry no chunk payload, so nothing was provable against the scope and everything was (correctly) excluded. The isolation contract is unchanged; the PROOF got richer. Filter keys the hit's own node metadata carries (`index_root`, `name`, `type`, `memory_class`, `tenant_id`) are checked in place — a mismatch drops the hit with zero extra requests, and a filter fully covered by them (the common `index_root` scope) costs nothing. Remaining keys are proven through the hit's chunks — and ONLY for a `:File` hit with a real `index_root`: the probe is pinned to `(source=its name, index_root=its own root)`. Work is bounded end to end PER PUBLIC RECALL, query expansion included: distinct query tokens are deduplicated and capped per call (16, first in query order — later terms of a very long query don't reach the graph); node probes draw from ONE ceiling shared by all expansion variants (96), with a cross-variant probe cache so a token any variant already probed costs zero backend requests and yields identical rows; discovery-candidate traversal draws from one shared pool sized to the larger of 500 and the call's own discovery budget — so with default settings the pool is 500, an explicitly raised `max_nodes` keeps its full single-call reach instead of being silently clamped, and either way the pool transitively caps the per-result relationship/validity queries (at most one per traversed candidate); and chunk probes are capped per recall (50) with a circuit breaker that trips on the first store failure (an outage costs one failed request per recall, not an allowance of serial timeouts — variants never re-probe a failing store). A drained allowance fails closed: hits are missed, never leaked, and later variants add nothing instead of restarting the spend; a single non-expanded call never loses results it could previously return. On a real server, index `source` and `index_root` (`mnemostack payload-index ... --schema keyword`) — the probes always filter by both. A caller's `source` condition is evaluated against the node NAME (the graph payload's own `source` key is the arm marker "memgraph", not a document). Entity nodes and legacy rootless file nodes have no pinnable chunks — probing them by bare name would let an unrelated same-named chunk attribute them — so they, and anything else unprovable including a failing probe, are excluded exactly as before: fail-closed, never leaked. Wired on all four surfaces (HTTP, MCP, CLI, `synthesize`) via the new `chunk_filter_probe_via(store)` factory backed by `VectorStore.any_matching_point()`; a custom store without that method keeps the historical drop-everything behavior.

- **`mnemostack payload-index`** (closes #150): create — or, with no argument, list — payload indexes for the fields recall filters on. A real Qdrant server evaluates a `filters={...}` condition on an unindexed field by scanning candidate payloads: a full-collection penalty per filtered query that is invisible locally, because the in-memory client matches without indexes (the same trap `text-index` already documents for MatchText). The command mirrors `text-index`'s conventions — idempotent, non-destructive, safe on a mounted pre-existing collection — with explicit schema selection (`keyword`/`integer`/`float`/`bool`/`datetime`; `text` redirects to `text-index`), loud backend errors (unlike the fail-open write-path helper), honest reporting of the type the collection actually recorded, and a refusal on type conflicts — a real server silently REPLACES an index re-created with a different type (verified live on v1.18.3), which would swap the field's filtering semantics behind the operator's back. `doctor` gains an informational `qdrant.payload_indexes` row listing the collection's indexes, with a hint when none are recorded. New `VectorStore.payload_indexes()` / `ensure_payload_index()` back the surface.

- **Code indexing (`index --code`)**: source-code files (a curated set of common languages, by extension) are indexed alongside `.md`/`.txt`, chunked at TOP-LEVEL definition boundaries instead of fixed character windows — a chunk is usually one function/class with its doc comment, which is what retrieval actually wants to return. The contract is deliberately narrow: boundary detection is a per-language-family line heuristic (no brace counting, no AST) whose worst case degrades to today's character chunking, never worse; chunk offsets exactly partition the file, so content-derived ids, `--prune`, diff-based payload refresh and `mnemostack resolve` (hash + position) all apply to code chunks unchanged. Code chunks carry `language`, `chunk_kind: "code"`, a best-effort `symbol`, and `code_tokens` — identifier subtokens split on `camelCase`/`snake_case` boundaries (full identifiers kept for exact-name gates) — which plugs into the existing multi-field lexical arms (`recall.text_search_fields: {code_tokens: …}` + `mnemostack text-index`) so a query containing "http"/"request" gate-matches `parseHttpRequest` (exact-subtoken matching, no stemming — a precision complement for identifier-shaped queries, with natural-language phrasing staying on the dense arm). Vendored/generated trees (`node_modules`, `__pycache__`, `vendor`, build outputs, …) are skipped by the code walk; the historical `.md`/`.txt` walk and the prose chunker are byte-for-byte unchanged, and `--code` is fully opt-in. See the new "Indexing a codebase (code-RAG)" recipe.

- **`build_server` extension hooks (`reranker=`, `recall_middleware=`)**: embedding the MCP server from Python previously offered no way to supply a custom reranker or wrap the recall call — a deployment wanting either had to monkeypatch private module attributes (`Reranker`, `get_llm`, `recall_flow`), which silently breaks on any internal refactor. Two tail-appended parameters close that: `reranker=` takes a ready instance used as-is (the server then does NOT resolve an answer LLM for reranking, so a scoring reranker works with no generative LLM configured), and `recall_middleware=` wraps the recall flow for both `mnemostack_search` and the recall inside `mnemostack_answer` — called as `middleware(recall_flow, recaller, query, limit, **kwargs)` with the REAL flow as the first argument, so a middleware forwards `**kwargs` unchanged instead of reproducing the flow's keyword contract. Positional back-compat preserved (signature-pinned by test).

### Changed

- **`RecallTrace` gains an authoritative `notes` list for routine signals**: stage-did-not-apply tags — `temporal:no_parse` (fires on every query without a parseable date) and the multi-field lexical arms' `<arm>:no_tokens` (suffix-classified, since each arm reports under its own name) — now surface in `notes` on both the MCP `search`/`answer` payloads and the HTTP `/recall`/`/answer` responses, so a client can distinguish a real fault from a routine signal. **Back-compat: `degraded` keeps carrying these tags too (DEPRECATED duplication)** — its stable-strings contract predates the split, and existing matchers/alerts must not change behavior on a minor upgrade; the duplication is removed at the next MAJOR, and a `degraded` entry absent from `notes` is a real fault. The degraded-events counter always excluded `temporal:no_parse`; with this release `<arm>:no_tokens` stops counting there too, so `/status` `degraded_events` no longer inflates on lexical deployments with short/stopword queries.

- **CI tests Python 3.14** (and the classifiers finally declare 3.13/3.14): the reference deployment runs on 3.14 — the production interpreter is no longer uncovered by the matrix.

- **`dev` extra now includes `fastmcp`**: the MCP runtime tests `importorskip` on it, so a `pip install -e '.[dev]'` environment — including every main-matrix CI job — silently skipped the whole MCP tool surface. The main test matrix now actually runs those tests.

## [2.0.1] - 2026-08-05

### Changed

- **Single-scan pruning (`--prune`)**: stale-chunk discovery no longer issues one filtered ID scan per visited source — on a many-file corpus that was O(files) scroll requests even when nothing was stale. Both indexing commands now discover stale points from the point snapshot they already loaded (`index-markdown` scrolls the root's payloads at startup; `index --refresh-payloads` scrolls the collection), so pruning costs ZERO additional store reads; without a snapshot (`index --prune` alone) discovery is adaptive — a selective re-index (up to 16 sources) keeps the narrow per-source indexed scans so one file in a large root never pays for paging the whole root, while a bulk map uses ONE root-scoped scroll: request count is O(min(sources, collection pages)). The full-root deletion reconcile (`index-markdown`) reads the same snapshot instead of a second whole-root scroll, which also makes the real prune consistent with the quota estimate computed from that snapshot, and means a source created by a concurrent writer mid-run can no longer be seeded for deletion. Scoping semantics are unchanged (only listed sources, same `index_root` attribution rules, sources with failed embeddings protected), stale ids are deleted in bounded groups (default 256) with tenant ownership re-validated by the tenant-aware delete, and new `mnemostack.ingest.prune_points_scanned` / `prune_delete_batches` counters sit next to the existing `pruned` metric so scan amplification is visible without backend access logs.

- **Batched payload mutations (`VectorStore.apply_payload_patches`)**: the payload patches the diff-based refresh produces are now applied through a bounded batch hook — one `batch_update_points` round-trip per group (default 100 points) carrying the per-point delete-then-set operations, instead of up to two HTTP requests per changed point. Semantics mirror the scalar guarded writes exactly: existence — and, with a tenant, ownership — is validated for the whole group BEFORE any mutation (a real Qdrant server 404s a batch naming a since-deleted point, unlike the local in-memory client, so a point concurrently removed mid-refresh is silently skipped instead of crashing the run; the residual check-then-write race is closed by re-filtering and retrying the idempotent group, never by swallowing the error), the server-owned `tenant_id` is restored on the set side and untouchable by unscoped patches, input order is preserved, the call waits for backend confirmation, and any other rejection raises so a partial batch never looks committed. The hook is non-abstract with a scalar fallback (`apply_patches_via`), so custom store implementations keep working unchanged; both refresh paths buffer only one pending group at a time.

- **Diff-based payload refresh (`index-markdown` and `index --refresh-payloads`)**: a warm re-index used to rewrite EVERY already-indexed point's payload unconditionally — on a large collection that is tens of thousands of no-op HTTP writes (plus the backend's WAL/replication work) after all embedding is already done, and it dominated warm-run time now that embedding is batched. Refresh now compares every OWNED field per point (each key the new payload would set, by normalized JSON value — container flavor, key order, mixed YAML key types, and YAML date/datetime objects against the ISO strings the backend stores them as (including `Z`/offset spellings of one instant) never register as changes; there is deliberately no lossy string fallback for other unsupported types, so e.g. a `Decimal` can never silently compare equal to its string form and skip a real change — plus the formerly-owned stale keys) and skips the point entirely when nothing effectively changed: an unchanged warm sync issues ZERO payload mutation requests. A point that DID change is rewritten with the historical delete-stale + full-merge-write pair, so overlapping refreshes stay last-writer-coherent instead of interleaving per-key fragments. The per-run snapshot capture timestamp follows a parity rule — an unchanged content hash keeps its stored capture time — because otherwise the timestamp alone would mark every point changed and the zero-mutation guarantee would be fiction on any real corpus. Semantics are observationally identical to the old delete-stale-keys + merge-write sequence — foreign payload fields stay untouched and uncompared, stale `_md_keys`/`_enrich_keys` fields still get deleted, embedding-space adoption still writes the guard-validated fingerprint (the first post-upgrade run patches once, every run after is free), and space conflicts remain refused. The completion summary now reports `compared / unchanged / patched` (the `refreshed` counter counts writes the store CONFIRMED applying — a tenant-skipped or since-vanished point doesn't inflate it), with matching `mnemostack.markdown.payloads_unchanged` / `payloads_patched` metrics — an accidental return to write-amplification is visible without reading backend access logs.

## [2.0.0] - 2026-08-05

> **2.0.0 is a breaking release**: role-aware embedding changes the DEFAULT
> semantics for known asymmetric model families (E5 transforms, decoder
> last-token pooling, Ollama timeout/host resolution), and pre-2.0
> collections of such families require an identity profile or a reindex.
> See the [1.x → 2.0 migration guide](docs/migration-1.x-to-2.0.md).

### Added

- **Bounded batch ingestion (`--embedding-batch-size` / `MNEMOSTACK_EMBEDDING_BATCH_SIZE` / `embedding.batch_size`, default 64)**: `index` and `index-markdown` now embed each fingerprint-sandwich group with ONE provider batch call (letting Ollama's `/api/embed` and hosted batch endpoints do their job) and commit it with ONE `upsert_batch` store round-trip where the store supports it — HTTP overhead no longer moves from the embedding endpoint to one Qdrant request per point. Memory stays bounded by the group size (vectors are never held for the whole corpus), deterministic-id skipping and per-source failure accounting are unchanged, committed earlier groups stay valid on a later failure, and the markdown quota hook still sees one all-or-nothing total before any write. The degradation ladder is now shared (`embed_documents_resilient`): native batch → per-item for providers without a batch API → guarded per-item on batch exceptions, isolating a poisoned chunk to its own failure instead of losing the group — identical semantics for `Ingestor`, the CLI indexer and the markdown sync.

- **Ollama provider modernization**: embedding now uses the current batch endpoint `POST /api/embed` — one request per batch instead of a thread pool of per-item legacy calls — with response cardinality validated (anything but exactly one non-empty vector per input is a provider failure, never partial success). Servers too old for `/api/embed` are detected ONCE on proven incompatibility (HTTP 404/405) and served through the legacy per-item endpoint with a loud warning; timeouts, 5xx and model errors propagate instead of being masked as an old server, and `doctor` shows the selected endpoint. The Ollama host finally REACHES the provider from configuration on every surface (CLI `--ollama-host`, `MNEMOSTACK_OLLAMA_HOST`, `embedding.ollama_host`, HTTP server, MCP, inspector — the config field used to be accepted and silently dropped), resolving as flag > env/config > native `OLLAMA_HOST` > localhost, so a client in a container or VM can reach a remote Ollama daemon directly. The embedding timeout is configurable independently of the Qdrant liveness timeout (`--embedding-timeout` / `MNEMOSTACK_EMBEDDING_TIMEOUT` / `embedding.timeout`; the Ollama default rises 30s→180s — cold loads of larger local models are legitimately slow). Vector dimensions: known tables first (quantization-suffix aware), then a one-shot PROBE of the live model — the blind 768 fallback is gone, so an unknown model with an unreachable host fails loud (`ProviderProbeError`) before a wrong-size collection can be created. New capability API: `provider.probe_capabilities()` returns a validated `EmbeddingCapabilities` (dimension, native-batch support, selected endpoint) or raises a typed `ProviderProbeError` — never an empty vector; the default implementation keeps third-party providers source-compatible.

- **Role-aware embedding profiles**: query and document embedding are now distinct semantic roles on `EmbeddingProvider` — `embed_query`/`embed_queries` and `embed_document`/`embed_documents` apply the model family's declarative *embedding profile* (E5's `query: `/`passage: ` prefixes, Qwen3-Embedding's query instruction) exactly once and delegate to the unchanged neutral primitives `embed`/`embed_batch`, so existing providers stay source-compatible and symmetric models produce bit-identical vectors. Every internal call site now uses its semantic role: ingestion and the markdown indexer embed documents, all retrievers embed queries, HyDE's hypothetical and the expansion-retry's hypothetical embed as documents (they imitate stored memories). Transforms are data (`{"kind": "prefix", ...}`), not callables, applied only to inference input — stored text, chunk ids, BM25 input and citations keep the original document text, so switching profiles never rewrites a corpus. Built-in profiles cover Qwen3-Embedding (with native dimensions 1024/2560/4096 — the Ollama provider now resolves them instead of blindly assuming 768), E5, and the multilingual-E5-instruct variant (instruction-formatted queries, unprefixed documents); `register_embedding_profile()` teaches mnemostack a new family without patching it — profiles are pure registry data over three transform kinds, no model-specific code paths. Each indexed point is stamped with a **document-space fingerprint** (content-based: provider + model + document transform + dimension + provider inference knobs — profile name/version are metadata and never hashed, so a rename/version bump can't demand a reindex of byte-identical vectors. The knobs pin the actual WEIGHTS, not the mutable label: HuggingFace contributes its pooling mode and resolved hub revision, Ollama the pulled model digest — a repointed `:latest`/`main` can't alias two different models into one space. The HuggingFace provider also gained `last`-token pooling — the correct mode for decoder-based embedding families (qwen3-embedding, e5-mistral) and their automatic default, inferred from the model identity or the loaded config's architecture — plus a `model_id` parameter giving an opaque local checkpoint path its canonical family identity (profile transforms, pooling default, fingerprints), with the tokenizer pinned to the model's resolved hub commit so both artifacts always come from one revision; Ollama dimension lookup understands quantized tags like `qwen3-embedding:0.6b-q8_0`. The key `_embedding_space` is protected from enrichers and frontmatter), and `index`/`index-markdown` refuse a collection whose stored fingerprint differs from the active configuration: two models can share a dimension, so the existing size check cannot catch a silently mixed collection. The check samples a bounded scroll prefix (large corpora are not re-scanned on every run), and to keep an undetected mixed state visible rather than laundered, payload refreshes never overwrite a point stamped with a different space — such points are skipped with a loud warning. Pre-fingerprint points keep working when the active profile embeds documents unchanged (a note explains the adoption path via `--refresh-payloads`) — but if the active profile transforms documents (e.g. E5), a pre-fingerprint collection is refused outright: its vectors were embedded from raw text and are not in the transformed space. The same honesty applies at recall: the `Recaller`, every built-in vector retriever (covering direct/synthesis use) and the inspector carry a revalidating space guard that raises `EmbeddingSpaceError` instead of silently comparing a transformed query against vectors from another space — registering an identity profile for the model keeps the legacy behavior without reindexing. Freshness is an explicit bounded contract: verdicts age out and recheck on an interval (a collection recreated — or healed — under a live server is noticed without a restart), the Ollama digest is re-resolved per index batch, and weights mutated underneath a running process are detected at the next revalidation, batch or process start — never mid-request. Write paths self-guard the same way: `Ingestor` revalidates per flush and the markdown sync per invocation (watch batches included), so a repointed tag is refused at the next write instead of stamping mixed spaces; and a pre-fingerprint HuggingFace collection whose vectors were mean-pooled is refused rather than silently adopted under the new last-token default. The `huggingface` extra now requires `transformers>=4.51` (Qwen3 architecture support). `doctor` reports the active profile and fingerprint.

## [1.4.0] - 2026-08-02

### Added

- **Verifiable citations (`mnemostack resolve`)**: a recall citation (`[id:...]`) has always been a deterministic label — `stable_chunk_id` commits to `(source, offset, text)` and the payload stores all three — but not a *verified* link. The new `mnemostack.provenance` module closes that gap: `resolve <chunk_id>` (CLI; also `GET /resolve/{id}` on the HTTP server and the `mnemostack_resolve` MCP tool) re-reads the CURRENT source document and returns an honest verdict — `intact` / `source_changed` / `moved` (citation still supported by the source), `changed` / `missing` (not supported), or `unresolvable` (cannot be verified from this process) — with the snapshot-hash comparison and the located fragment. The markdown indexer now stamps two additive payload fields at ingest (`source_content_hash`, `source_captured_at`; ~140 bytes/point, no migration — pre-existing points resolve via position with `snapshot: absent`), which lets an unchanged document verify by hash alone. The resolver understands the chunker's real geometry (synthetic `[heading > path]` prefixes, body-relative offsets under frontmatter, whitespace-stripped windows) and never falls back to the process working directory when a corpus root is known — a same-named file elsewhere must not turn a deleted source into `intact`. Runs strictly outside the recall path (recall latency untouched); under auth the lookup is tenant-scoped (another tenant's point is indistinguishable from an absent one). The HTTP/MCP surfaces are fail-closed: resolution stays disabled until the operator sets `MNEMOSTACK_RESOLVE_ROOTS` to the corpus directories the process may read — the stored `index_root` is payload data, not a security boundary — and the configured `recall.text_key` is honored throughout. The configured roots themselves must be REAL paths: the root directory is opened with a component-by-component no-follow walk, so a directory swapped for a symlink at open time is refused instead of re-anchoring the confinement outside the allowlist. Validated mechanically on two real corpora (531 + 1256 chunks, every mutation class scripted): 100% verdict accuracy, 100% resolution on retained sources, ingest overhead ≤ 5%.


## [1.3.0] - 2026-07-27

### Added

- **Multi-field lexical arms (`recall.text_search_fields`)**: title/heading fields are usually far more precise lexical signals than chunk bodies — under `text_search: lexical`, a mapping of payload field → fusion weight (YAML `text_search_fields: {title: 2.0, text: 1.0}`, env `MNEMOSTACK_TEXT_SEARCH_FIELDS="title:2.0,text:1.0"`) turns each field into its OWN lexically-gated arm: the MatchText gate runs on that field while the result text still comes from `text_key` (a hit surfaced only by the title arm carries its chunk body, not its title, into fusion and synthesis). Arms get distinct names (`qdrant_text` for the `text_key` field, `qdrant_text:<field>` otherwise), so fusion weights, the adaptive (Q-learning) profile, and latency/hit/trace/degraded telemetry stay per-arm — previously two same-class arms shared one name and were indistinguishable everywhere that matters; `Retriever` subclasses now accept a `name=` constructor override for exactly that reason. Weights apply at the fusion level (the gate filters, it cannot score); weight 1.0 is left to the adaptive profile, anything else is a static override. When set, the mapping REPLACES the arm set (list `text_key` explicitly to keep the body arm), and it requires `text_search: lexical` — any other mode fails loud at startup instead of silently ignoring the fields. Wired on every surface (HTTP server, MCP, CLI): `mnemostack text-index` creates the full-text index for EVERY configured gate field, `doctor` live-checks each one and validates the fields/mode pairing, and `--source bm25` still selects the whole lexical family (suffixed names match by their base). Verified against real Qdrant servers: per-field text indexes and title-gated matches replay in the CI smoke suite.

- **Real-Qdrant smoke tests in CI**: the release-verification scenarios for the text-search arms (MatchText against a real full-text index, sparse IDF ordering, tenant boundaries on both arms, named-layout scrolls, the post-hoc sparse-space refusal, and the `has_vector` coverage-gap → `sparse-backfill` flow) now replay in CI against real Qdrant service containers instead of being a manual pre-release step. Both sides of every pair are PINNED to officially-supported combinations (client/server major equal, minor diff ≤ 1): server `v1.15.4` with clients `1.14.3` (the declared dependency minimum) and `1.15.1`, plus the current aligned pair `v1.18.3` / `1.18.0` — a floating client would silently drift into unsupported combinations, so the smoke module itself now FAILS on an unsupported pair instead of relying on the warning the client prints and proceeds past. The deployment examples pin `qdrant/qdrant:v1.18.3` and carry the pairing rule alongside (same major, minor within 1 of your installed `qdrant-client`). The module (`tests/test_qdrant_server_smoke.py`) is gated by `MNEMOSTACK_TEST_QDRANT_URL`, so local runs without a server are unaffected; point it at any reachable Qdrant to run the smoke against your own deployment.

## [1.2.0] - 2026-07-25

### Added

- **Scalable text search over Qdrant (`recall.text_search`)**: the lexical arm of hybrid recall no longer has to live in client memory. The in-process BM25 is honest about its ceiling ("<100K documents", corpus loaded from files or scrolled into RAM) — two new arms move lexical matching into Qdrant itself, next to the vectors, at any collection size. **`lexical`** — a lexical-gated dense retriever (`QdrantTextRetriever`): the query's salient tokens (exact technical tokens first — IDs, IPs, versions — then content words) become a server-side full-text `MatchText` gate, and dense similarity ranks within the lexically-matching subset; works on a **pre-existing collection without reindexing** — the one prerequisite on a real server is a full-text payload index on the text field (`mnemostack text-index`, idempotent and non-destructive; the gate filters, it does not score). **`sparse`** — true server-side lexical *scoring* (`QdrantSparseRetriever` + `VectorStore(sparse_text=True)`): writes maintain a dependency-free sparse tf encoding of each chunk's text (`mnemostack.vector.SparseTextEncoder`, CRC-32 token hashing) in a named sparse space configured with Qdrant's IDF modifier, so queries rank by a tf·idf-like score computed on the server with no client-side corpus; needs the sparse space at ingest (new collections get it automatically under this mode; an existing dense collection requires a re-index into a sparse-mode collection — Qdrant servers refuse adding a sparse space post-hoc, and mnemostack surfaces that refusal loudly, never silently). One config switch drives both ingest and recall: `recall.text_search: auto | off | bm25 | qdrant_bm25 | lexical | sparse` (env `MNEMOSTACK_TEXT_SEARCH`; `auto` keeps today's behavior — file-corpus BM25 when `bm25_paths` is set, else no lexical arm; `qdrant_bm25` wires the existing `BM25Retriever.from_qdrant` payload-scrolled corpus as a first-class option for sub-100K collections). All modes are wired on every surface (HTTP server, MCP, CLI), validated by `doctor`, and payload-schema-aware (`text_key`/`timestamp_key`/`timestamp_format` from the previous entry, including schema declaration for the Recaller's per-field derivation). `VectorStore.search` gains an optional `text_any=` lexical gate (a nested should-clause composed with tenant/validity filters) and `sparse_search()`; both respect the tenant boundary and the validity view exactly like dense search. Migration honesty: a sparse-capable collection with UNCOVERED points (e.g. written through the dense-only async store) refuses loudly until the encodings exist — `mnemostack sparse-backfill` writes them onto every existing point (idempotent, nothing re-embedded), with coverage verified server-side (`has_vector`), not assumed from the space existing; `doctor` live-checks the configured arm's readiness (the sparse space / the full-text index), not just the config string; the `--source bm25` selector is an umbrella for whatever lexical arm is configured; sparse writes are sync-`VectorStore`-only (`AsyncVectorStore` does not maintain the space — documented), and `set_payload` text edits leave the sparse encoding stale until re-upsert/backfill. Minimum `qdrant-client` is now `>=1.14.3` (the `HasVectorCondition` import needs 1.13; 1.13.x–1.14.2 fail the sparse backfill in local mode — the floor is CI-enforced by a dedicated minimum-dependency job). Integration-tested against Qdrant server v1.15.4.
- **Configurable payload schema (`text_key` / `timestamp_key` / `timestamp_format`)**: recall now mounts a **pre-existing Qdrant collection with its own payload schema** — the promise of "a retrieval layer over your own Qdrant" previously stopped at two hardwired payload keys (`text`, `timestamp`) and ISO-string timestamps. Configure once (`recall.text_key` / `recall.timestamp_key` / `recall.timestamp_format` in config, or `MNEMOSTACK_TEXT_KEY` / `MNEMOSTACK_TIMESTAMP_KEY` / `MNEMOSTACK_TIMESTAMP_FORMAT`; `timestamp_format` is `iso` (default) | `epoch` (numeric seconds) | `epoch_ms`) and it threads through every read surface: the vector/HyDE/temporal retrievers, the `Recaller` fusion paths, the reranking pipeline stages (freshness, curiosity, graph-resurrection dedup), the answer/specificity prompt prefixes, the HTTP server, MCP (`build_server(text_key=..., ...)`), the CLI (schema is read from config/env — one deployment, one schema), and `synthesize(**kwargs)`. Two hard crashes on numeric timestamps are gone regardless of configuration: an epoch int in `timestamp` used to `AttributeError` the whole recall out of `FreshnessBlend` and 500 `/answer` inside the date-prefix renderer — every timestamp read now goes through one tolerant parser (`mnemostack.recall.validity.parse_payload_instant`: ISO strings, datetimes, numeric epochs — milliseconds detected by magnitude — and numeric strings; anything else degrades instead of raising). Temporal recall over an epoch collection is **correct, not just tolerant**: window filters are emitted in the collection's own domain (a numeric `Range` — a `DatetimeRange` can never match a numeric field, which previously meant silently zero temporal hits), window∩caller-filter intersection happens on the time line so mixed-domain bounds intersect instead of erroring out, and the in-memory BM25 filter mirror coerces mixed domains the same way. `TemporalRetriever` validates `timestamp_format` at construction (boot-fails-loud). Write paths are unchanged — mnemostack-written collections keep the standard schema; this is a READ-side mount for collections owned by another system.

## [1.1.0] - 2026-07-08

### Added

- **Tenant-level audit log (`MNEMOSTACK_AUDIT_FILE`)**: control-plane operations that change a tenant's resources are now recordable to an append-only JSONL trail — WHO did WHAT to WHICH tenant, with outcome. Covered: service-key issue/revoke, quota set/remove, `tenant-rm` (success / partial / aborted, with the failed-store list), `tenant-export` (a whole-corpus read of one tenant's data belongs in a trail), `tenant-migrate`, and admin-console **denials** (a presented-but-rejected key, or a non-admin key hitting a management endpoint — anonymous no-key probes are deliberately NOT logged; that's access-log noise, not a security signal). Events come from both surfaces: the CLI (actor `operator:cli`) and the `inspect --auth` admin console, where the actor is the **admin key's public id** — `Principal` gains an optional `key_id` field for this attribution (never key material: no plaintext, no hash — a hash is an offline-crackable fingerprint of the key). **Opt-in**: set `MNEMOSTACK_AUDIT_FILE=/path/to/audit.jsonl` (one env var for all surfaces); unset means nothing is written and nothing changes on upgrade. The contract is deliberately modest — a **best-effort operational trail, not a tamper-evident compliance ledger**: a failed audit write logs a loud error and the operation proceeds (a broken log must not take key management or an emergency offboarding down), appends are `flock`-serialized so CLI + console events never interleave, the file is created `0o640`, rotation is external (logrotate — reads skip and count a line truncated mid-write by a copytruncate rotation), and data-plane traffic (recall/answer/feedback) is out of scope (that's the access log's job). The admin console gains an **Audit tab** (admin-gated `GET /api/audit`, newest first; explains how to enable auditing when it's off). New module `mnemostack.audit` (`FileAuditLog`, `NullAuditLog`, `AuditLogError`, `audit_log_from_env`). Input-validation rejections and `--dry-run` passes are not audited (nothing was attempted against a store).
- **Tenant lifecycle: offboarding and backup (`tenant-rm`, `tenant-export`)**: the missing half of the tenant story (onboarding was `tenant-migrate` / `keys add` / `quota set`). `mnemostack tenant-rm --tenant <id>` deletes a tenant across **every store**: vector points (a server-side filter delete — new `VectorStore.delete_tenant`, which can never touch unscoped/legacy points or another tenant's), graph nodes **and** edges when `--memgraph-uri` is given (new `GraphStore.delete_tenant`, tenant-confined Cypher verified against live Memgraph), the tenant's service keys (revoked **first**, so a still-valid write/admin key can't re-write data into a store that was just cleaned — an unrevokable last-admin key, or a failed revocation, aborts the whole sweep with nothing deleted; with an external `MNEMOSTACK_KEYSTORE` backend `tenant-rm` can't revoke and refuses to sweep unless you pass `--external-keys-revoked` confirming you removed the key in that store first), its quota, and its per-tenant learning-state partitions (`q_table:<t>` / `ior_log:<t>`; the shipped state stores gain a `delete(key)` method). It **counts everything first** and prints a per-store report; `--dry-run` stops there, and the deletion itself requires an explicit `--yes` (irreversible, cross-store). Deletion is best-effort per store: one store's failure is reported loudly, the rest proceed, and the exit code is nonzero with a list of what remains — a partial outage doesn't strand the offboarding. This is the erasure path a multi-tenant operator needs (customer churn, GDPR right-to-erasure) that previously required manual surgery across five stores. `mnemostack tenant-export --tenant <id> [-o dump.jsonl] [--no-vectors]` writes the tenant's vector points as JSONL (a `meta` header line, then one `{"kind": "point", id, vector, payload}` per line) — the points are the source of truth (the graph is derived from ingest/links; re-index to rebuild it), so a point dump is the honest portable backup. Deliberately **not** exported: service keys (secrets — copy the key store explicitly if that's intended), quotas, learning state. `scroll(with_vectors=True)` now actually carries the embedding (`Hit` gains an optional `vector` field; search results and default scrolls are unchanged).
- **Pluggable key-store backends (`MNEMOSTACK_KEYSTORE`)**: the servers now build their key store through a factory (`mnemostack.auth.make_key_store`) instead of hard-wiring the local file, so deployments with an existing secret store can point verification at it. Two backends ship: `file` (the default — `FileKeyStore`, unchanged) and `openbao` — a new **verify-only** adapter (`mnemostack.openbao.OpenBaoKeyStore`) for [OpenBao](https://openbao.org) / Vault-compatible KV-v2 stores. Records live at `<mount>/<path_prefix>/<sha256-of-key>` with the same shape the file store uses (`tenant`, `scopes`), so **plaintext never reaches the store** — the lookup key is the hash, and record validation mirrors `FileKeyStore.verify` exactly (a malformed record denies; a `scopes` comma-string, which `bao kv put scopes=read,write` naturally produces, is accepted). Auth: a static token (`MNEMOSTACK_OPENBAO_TOKEN`, falling back to `BAO_TOKEN`/`VAULT_TOKEN`) or AppRole (`MNEMOSTACK_OPENBAO_ROLE_ID`/`SECRET_ID`, with one automatic re-login when the token expires). Any store error — unreachable, bad credentials, malformed response — **fails closed** (deny, logged loudly), and a selected-but-misconfigured backend **fails the server at boot** rather than silently denying or falling back to a file nobody maintains. Because MCP re-verifies the key on every tool call, positive lookups are cached briefly (`MNEMOSTACK_OPENBAO_CACHE_TTL`, default 5s — the bound on revocation latency); misses are never cached, so a just-issued key works immediately. The adapter is deliberately verify-only: key lifecycle (issue/rotate/revoke/audit) belongs to the store's own tooling, so it needs only a read-capable credential — `mnemostack keys` keeps managing the local file store (and warns when an external backend is selected), and the inspector admin console reports keys as externally managed (`501`) while quotas remain locally manageable. No new dependency (stdlib HTTP, TLS verified). For single-box deployments that just want the key file protected at rest, `docs/recipes.md` gains a **sops + age** encryption recipe (decrypt to `tmpfs` at start) — zero code, closes the "tenant map in disk backups" gap.

## [1.0.0] - 2026-07-07

### Added

- **Admin console in the web inspector (`inspect --auth`)**: the inspector gains an optional tenant-administration mode. `mnemostack inspect --auth` requires an **admin**-scoped service key on every `/api` call and unlocks two management panels on top of the existing read-only browse views: **service keys** (list redacted keys, issue a new key — its plaintext is shown **once** and never stored — and revoke) and **quotas** (list, set a tenant's `max_points`/`max_rps`/`burst` as a partial update, remove). Auth is by header (`X-API-Key` / `Authorization: Bearer`) that the page's JS sends from an in-memory key the operator enters — never a cookie, so there is no CSRF surface, and the key is not persisted (a reload re-prompts). The console guards against locking itself out: **revoking the last admin key is refused** (`409`, checked atomically in the key store so concurrent revokes can't both slip past it). Note that `admin` is a **global** operator scope (full access to every tenant's keys and quotas, not just the key's own tenant) — the console says so at issue time. The tenant list under `--auth` is the union of tenants seen in the data and tenants known to the key/quota stores, so a provisioned-but-empty tenant is visible (count 0). Without `--auth` the inspector is exactly the previous **read-only** data browser — the management endpoints return `403` and the key/quota stores aren't even opened. New CLI flags: `inspect --auth` / `--keys-file` / `--quotas-file` (env parity with `MNEMOSTACK_AUTH_ENABLED` / `MNEMOSTACK_KEYS_FILE` / `MNEMOSTACK_QUOTAS_FILE`). Because the admin console exposes key metadata and mutation, bind it to a trusted interface (localhost or a TLS-terminating proxy); the `0.0.0.0` warning is louder under `--auth`.
- **Per-tenant storage quota (max points)**: a tenant can be capped at a maximum number of stored vector points, enforced at ingest. Quotas live in a small per-tenant store (`mnemostack.quotas.FileQuotaStore`, a JSON file keyed by tenant, default `~/.config/mnemostack/quotas.json` / `MNEMOSTACK_QUOTAS_FILE`), managed by `mnemostack quota set --tenant <id> --max-points N` / `quota list` / `quota rm`. Enforcement: `Ingestor(max_points=...)` and `upsert_markdown_chunks(..., max_points=...)` refuse a write (`QuotaExceededError`) that would push the tenant over its limit — checked with a fresh tenant-scoped `count()` per flush, so it's precise even on re-ingest (deterministic ids upsert onto themselves and don't grow the count); refreshes of already-indexed chunks don't count. `mnemostack index-markdown --tenant <id>` resolves the tenant's quota from the store and exits `2` if the corpus would exceed it (add `--quotas-file` to point at a non-default store). A quota is a per-tenant policy (not per-key), so it lives separate from the service-key store; unlike auth it **fails open** (a corrupt/unreadable quota file logs loudly and imposes no limit rather than blocking all ingest — a broken guardrail must not take a deployment down). Unscoped ingest and any tenant without a quota are unaffected (`enforce_points_quota` is a no-op when the tenant or limit is unset). The check counts only genuinely-new points (a re-ingest of a tenant's existing corpus at its limit is not falsely rejected) — "already stored" is judged tenant-scoped, so adopting an unowned/legacy point that shares an id (a tenant-scoped write stamps `tenant_id` onto it) correctly counts as growth rather than slipping past the cap uncounted. Semantics of a rejection: a one-shot `index-markdown` refuses the whole run before writing; a streaming `Ingestor` that spans multiple batches commits earlier batches before a later one raises (a partial write); and `index-markdown --watch` whose initial full-corpus scan is over quota warns and still starts the daemon (nothing was written — and no prune or graph-link sync runs, so existing chunks and edges are left intact rather than dropped as "replaced"), queuing the whole existing corpus for retry so a later `quota set` re-indexes it without waiting for each file to be touched, then skips an over-quota file with a warning and keeps watching (re-reading the quota each file so a `quota set/rm` takes effect without a restart, and re-queuing the file so a raised quota lets it in on the next rescan — reported once, and the retry is backed off to the rescan cadence rather than re-embedding the rejected file on every poll) rather than exiting. The markdown check enforces the **exact net change** the operation applies: it counts only successfully-embedded new inserts (a failed embedding is neither stored nor blocks its source's prune) minus the points the run will prune (per-source replacements when re-indexing, plus a full-root walk's cross-file deletions). So a tenant at its cap can edit existing content, delete a file to free room, or replace one file with another — none is falsely rejected — while a genuine growth (or a no-`--prune` edit that leaves the old chunks) is still refused. Only net growth is checked: a non-increasing change (a `--prune` run that removes at least as many points as it adds) is always allowed, even for a tenant already over its cap — so lowering a quota below current usage doesn't block the `--prune` cleanup that brings it back under. The cap is **best-effort under concurrent ingest** — the count is read before the write, so parallel writers to one tenant can overshoot by ~one batch each with no cross-writer lock (it holds exactly for single-writer ingest); like the per-process metrics recorder, precise enforcement across processes would need shared state. `TenantQuota`, `QuotaStore`, `FileQuotaStore`, `QuotaExceededError`, `QuotaStoreError`, `enforce_points_quota`, `default_quotas_path` are exported from `mnemostack.quotas`. (Request rate limiting is a companion limit in the same store — see below.)
- **Per-tenant request rate limit (max rps)**: a tenant can be capped at a sustained request rate on the authenticated HTTP surface, enforced by a per-tenant token bucket. The limit lives in the same quota store as `max_points` — `mnemostack quota set --tenant <id> --max-rps R [--burst N]` (and `quota list` shows the rate/burst columns). `quota set` is now a **partial update**: it changes only the fields you pass, so setting a rate doesn't wipe a size cap (and vice versa); pass `--max-rps none` (or `--max-points none`) to clear one dimension. `mnemostack serve --auth` (or `MNEMOSTACK_AUTH_ENABLED`) enforces it: after a request's key resolves its tenant + scopes, a tenant with a `max_rps` quota spends one token per request; when the bucket is empty the endpoint returns **429** with a `Retry-After` header. Tokens refill at `max_rps`/second up to `burst` capacity (default `ceil(max_rps)`, min 1), so a tenant may burst then settles to the sustained rate. A tenant without a rate quota, and any unauthenticated (tenant-less) request, is never limited; the limiter is only active under `--auth`. Rate limiting happens **after** authentication and authorization, so an invalid key is rejected cheaply and can't spend a tenant's tokens. A live `mnemostack quota set` is picked up within a few seconds (a short per-tenant config cache) without restarting the server. Like the storage cap and the metrics recorder, the bucket is **per-process, best-effort**: N HTTP workers multiply the effective ceiling by N — for a hard global limit, front the service with a shared limiter (reverse proxy or a Redis token bucket). `TenantQuota` gains `max_rps` / `burst` fields; `RateLimitExceededError` is exported from `mnemostack.quotas` and `RateLimiter` / `TokenBucket` from `mnemostack.ratelimit`.
- **Per-tenant learning state (feedback isolation)**: the recall pipeline's Q-learning weights and inhibition-of-return (IoR) log are now partitioned by tenant, so a `write`-scoped tenant's feedback can no longer shift another tenant's ranking. Previously the state store keyed those blobs by the bare stage name (`q_table`, `ior_log`) — and `q_table` is keyed by `(source, query_type)`, labels identical across tenants — so one tenant's feedback moved the Q-value every other tenant reranked against (the leak persisted even with tenant-scoped result ids, since it isn't id-keyed). Now every state key is namespaced by the caller's tenant (`q_table:<tenant>`, `ior_log:<tenant>`, tenant percent-encoded), which isolates the Q-table, the UCB1 exploration denominator, **and** the IoR `keep_last` cap (a high-volume tenant can no longer evict another's IoR entries). Recall reads the tenant's own partition (via the pipeline context), and every write path threads the tenant: `apply_feedback(..., tenant=)`, `record_feedback` / `record_recall` on the stages, the auto-record-IoR path, and all three entry points — `mnemostack_feedback` (MCP) and `/feedback` (HTTP) derive the tenant from the caller's service key, and `mnemostack feedback --tenant <id>` (CLI) takes it explicitly. `tenant=None` keeps the unscoped, single-tenant state, so a non-auth deployment and existing state files are unchanged. `tenant_state_key` is available from `mnemostack.recall.pipeline.state`. The stateful stages' `record_feedback` / `record_recall` methods (🟡 experimental internals) gain an optional `tenant=`; the feedback helpers pass it only when set, so a custom stage with the legacy signature still works in a single-tenant deployment. This closes the feedback-isolation caveat documented for the multi-tenant auth surface.
- **Tenant-scoped knowledge graph**: the graph (Memgraph) is now tenant-isolated, so graph recall works under multi-tenant auth on **both** the HTTP and MCP surfaces — one shared graph, isolated by a server-owned `tenant` property on every node and edge (the twin of the vector store's `tenant_id`). Scoped writes (`GraphStore.add_triple` / `invalidate` / `sync_file_links`, all gaining a `tenant=` keyword) fold `tenant` into the node MERGE key **and** stamp it, so two tenants writing the same `(subject, predicate, object)` get distinct, isolated nodes and a scoped write can only ever touch its own tenant's records. Scoped reads — `GraphStore.query_triples` / `neighbors`, `MemgraphRetriever` (now advertises `accepts_tenant`, so the recall path pushes the tenant to it instead of skipping the graph), and the pipeline's `GraphResurrection` stage (reads the tenant from the recall's pipeline context, like `as_of`) — confine every probe/walk/relationship to `tenant` **and** stamp `tenant_id` into the result payload so graph hits survive the `filter_by_tenant` backstop instead of being dropped. Because the graph is scoped, the MCP graph tools are **no longer fail-closed under auth**: `mnemostack_graph_query` (a structured SPO query) is confined to the caller's tenant and `mnemostack_graph_add_triple` is stamped with it (still `write`-scoped), and the authenticated recall pipeline **keeps** the graph-resurrection stage (scoped) rather than dropping it. Adopt tenancy on an existing graph with `mnemostack tenant-migrate --tenant <id> --memgraph-uri <bolt>` (stamps nodes + edges; `--dry-run` / `--all` parity with the vector stamp) or `GraphStore.stamp_tenant(tenant, only_missing=True)`. The **markdown indexer is tenant-aware** — `mnemostack index-markdown --tenant <id>` (and `MarkdownSyncer(tenant=...)`) scope the chunk ids, payloads, and `:File` link nodes/edges, so a multi-tenant deployment has **no unscoped graph write path**. On a graph with no `tenant` property every unscoped write/read behaves exactly as pre-1.0 (single-tenant graphs are untouched and need no migration); unscoped writes are additionally hardened so they can't corrupt a *migrated* graph (an unscoped `add_triple` won't overwrite a tenant-owned edge; an unscoped `sync_file_links` re-index, gated on the source node's tenant, won't delete a tenant file's links). Graph result ids are tenant-namespaced (percent-encoded) so a tenant's IoR/feedback state can't collide with another's. Verified end-to-end against live Memgraph. `mnemostack.graph.store.TENANT_KEY` is exported.
- **Authenticated multi-tenant MCP server**: `mnemostack mcp-serve --auth` runs the MCP server as one authenticated tenant. Unlike HTTP (a credential per request), MCP's stdio transport is one client per process, so the server is launched **with** a service key (`--api-key` / `MNEMOSTACK_API_KEY`) that resolves the tenant + scopes for the whole process — the natural fit for how an MCP client (e.g. Claude Desktop) passes secrets via its server config. The key is **re-verified on every tool call**, so revoking it stops the session immediately (fail closed). Tools are scope-gated: `mnemostack_search` / `mnemostack_answer` need `read`, `mnemostack_invalidate` / `mnemostack_feedback` need `write`; an insufficient scope returns a structured error, not a result. The key's tenant is threaded into recall (and the answer generator's retry sub-recalls) and the invalidate owner-guard, so a tool call only ever touches its own tenant's data. Graph tools (`mnemostack_graph_query` / `mnemostack_graph_add_triple`) are **tenant-scoped** under auth — confined to (and stamped with) the caller's tenant like the rest of recall (see _Tenant-scoped knowledge graph_ above); `mnemostack_graph_add_triple` stays `write`-scoped. `mnemostack_health` stays unauthenticated (liveness). Boot fails loudly if auth is on without a valid key. **Off by default** — an unauthenticated `mcp-serve` behaves exactly as before. This completes the multi-tenant surface across both network entrypoints (HTTP + MCP).
- **Authenticated multi-tenant HTTP API**: the HTTP server can require a service key and scope requests per tenant, completing the multi-tenant story (data boundary → recall threading → **auth**). Enable with `mnemostack serve --auth` (or `MNEMOSTACK_AUTH_ENABLED=1`). When on, `/recall` and `/answer` require the `read` scope and `/feedback` requires `write` (**default-deny** — a missing or invalid key is `401`, an insufficient scope is `403`); the key is read from `Authorization: Bearer <key>` or the `X-API-Key` header. The tenant is **resolved from the key** (never asserted by the client) and threaded into `recall_flow(..., tenant=...)` and the answer generator's retry sub-recalls, so an authenticated caller only ever sees its own tenant's data (enforced by the vector boundary + the `filter_by_tenant` backstop). Liveness/readiness probes (`/healthz`, `/readyz`) stay **public** so Kubernetes can reach them; `/health`, `/status`, `/metrics` are operational and also unauthenticated (protect them at your proxy if they're sensitive). Keys come from the `FileKeyStore` (`--keys-file` / `MNEMOSTACK_KEYS_FILE`); issue them with `mnemostack keys add`. **Off by default** — single-tenant deployments serve unauthenticated, tenant-less recall exactly as before. (MCP auth is a separate follow-up.)
- **Read-only web inspector** (`mnemostack inspect`): a small, dependency-light operator console for looking at what's in a deployment — tenants (with per-tenant point counts), per-tenant collection size and invalidated/stale count, dependency reachability (Qdrant, and graph when configured), and stored records browsable or vector-searchable with payload filters and full-payload drill-down. **Read-only** (no ingest/invalidate/delete), so it's safe to point at production, and it runs as a **separate app/port** from the serving API (`mnemostack serve`) — it's an operator tool, not the public recall surface. **Tenant-aware from day one**: every data read is scoped by the selected tenant through the vector store's tenant boundary, so one tenant's view can never include another's records (browse and vector-search paths both). The tenant list is currently derived from the data (distinct `tenant_id` via Qdrant facet); once service keys land it will come from the key store and the tenant will be resolved from the caller's key rather than chosen freely. Served as a single self-contained HTML page (no external scripts/styles — CSP-safe). Backend endpoints: `GET /api/tenants`, `/api/overview?tenant=`, `/api/records?tenant=&q=&filters=`. Requires `pip install 'mnemostack[server]'`.
- **Tenant-scoped recall (multi-tenant recall path)**: `recall_flow(...)`, `Recaller.recall(...)` / `recall_async(...)`, `Recaller.search_many(...)`, and `AnswerGenerator.generate(...)` / `generate_async(...)` gain a `tenant=` that scopes the entire recall to one tenant. The tenant is pushed into the vector and temporal retrievers (server-side Qdrant filter, PR: multi-tenant vector boundary), and — crucially — a **`filter_by_tenant` backstop** runs after fusion, after the pipeline (which is where the graph-resurrection stage injects records), and inside `search_many`, so a tenant-scoped recall can never surface another tenant's data even if a retriever path forgot the filter. Retrievers that can't enforce a tenant (file-backed BM25, and the graph until it's tenant-scoped) are skipped under a tenant and their tenant-less hits are dropped by the backstop, so they're never fused into a tenant-scoped result. Retrievers advertise `accepts_tenant` (like `accepts_as_of`); `VectorRetriever` and `TemporalRetriever` set it. The answer generator threads the tenant into its expansion/inference retry sub-recalls too, so a low-confidence retry can't pull cross-tenant evidence. With no `tenant` (the default), behavior is unchanged — single-tenant deployments are unaffected. `filter_by_tenant` is exported from `mnemostack.recall`. This completes the read path for multi-tenant isolation on top of the vector-store boundary; authenticated tenant resolution (service keys → tenant) wires in separately.
- **Multi-tenant data boundary (vector layer)**: opt-in tenant isolation enforced in the vector store. `VectorStore` / `AsyncVectorStore` reads (`search`, `scroll`, `iter_ids`, `count`) take a `tenant=` that becomes a **mandatory** Qdrant filter AND-combined with any caller `filters` — a `tenant`-scoped read can never see another tenant's points (a `KEYWORD` payload index on `tenant_id` is created with the collection so that mandatory filter stays fast in a large shared collection). Writes (`upsert`, `upsert_batch`) take `tenant=` and stamp the `tenant_id` payload key, **overriding** any caller-supplied `tenant_id` so a write can't be redirected into another tenant's namespace (an **unscoped** write — `tenant=None` — strips any caller `tenant_id` so unauthenticated content such as markdown frontmatter can't inject itself into a tenant's scoped reads, while **preserving** an existing point's owner so an unscoped re-index of a migrated point isn't orphaned), and **refuse to overwrite** a point id already owned by a different tenant (`TenantConflictError`) so a guessed id can't take over or delete another tenant's data (a best-effort check-then-write — Qdrant has no compare-and-swap, so the primary defense is the tenant-scoped ids never colliding between honest writers; a precisely-timed adversarial write to a *guessed* foreign id under concurrency is a documented residual, mitigated by serializing writes per collection). Every write path that targets a point by id is tenant-guarded so the vector layer is a real isolation boundary: `invalidate`, `set_payload`, `delete_payload_keys`, and `delete_points` gain a `tenant=` owner-guard (a caller who knows another tenant's deterministic point id can't relabel, overwrite, invalidate, or delete it), and `delete_payload_keys` additionally **refuses to remove `tenant_id` itself** (stripping the isolation key would make a point vanish from its owner's scoped reads). Chunk ids are **tenant-scoped** (`stable_chunk_id(..., tenant=)`), so two tenants ingesting identical `(source, offset, text)` get distinct ids instead of one clobbering the other; `prune_stale_chunks(..., tenant=)` is likewise scoped so one tenant's re-index can't delete another's same-`source` chunks. `tenant_id` is a protected payload key — only the `Ingestor`'s `tenant` sets it, never metadata or an enrich hook. `Ingestor(..., tenant=...)` stamps every ingested chunk. Migration: `mnemostack tenant-migrate --tenant <id>` stamps existing points into a tenant (only those lacking a `tenant_id` by default, so it's idempotent; `--all` to force-relabel every point — requires `--yes` when some already carry a `tenant_id`, which is the cleanup path for a legacy collection where `tenant_id` was an ordinary payload field; `--dry-run` to preview) — a server-side payload-only merge, ids and vectors untouched. A tenant-aware re-ingest computes tenant-scoped ids that differ from the migrated points' legacy ids, so run the first post-migration re-ingest with `--prune` (tenant-scoped) to drop the legacy duplicates. `mnemostack.vector.TENANT_ID_KEY` is exported. With no `tenant` this is a no-op — single-tenant deployments are unchanged. This is the data-layer foundation; wiring `tenant` through the recall path and authenticated tenant resolution (service keys/scopes) are separate follow-ups.
- **Service keys + scopes (multi-tenant auth foundation)**: `mnemostack.auth` provides authenticated tenant resolution — a service key maps to a `Principal(tenant, scopes)`, so a request's tenant comes from its credential and a client can never assert a tenant it wasn't issued. Keys are stored **hashed** (SHA-256): the plaintext is shown once at creation and never persisted, so a leaked key file can't be replayed; the file is written `0600`. `KeyStore` is a pluggable Protocol with a `FileKeyStore` default (a JSON file of hashed records, atomic writes); implement `verify()` to back it with a real secret store. Scopes gate operations — `read` (recall/inspect), `write` (ingest/invalidate/feedback), `admin` (backup/export/delete, key management), with `admin` implying the others. Managed via `mnemostack keys add --tenant <id> --scopes read,write` (prints the key once), `keys list` (hashes never shown), and `keys revoke <id>`; the store path is `$MNEMOSTACK_KEYS_FILE` or `~/.config/mnemostack/keys.json`. This is credential storage only — wiring it into the HTTP/MCP surfaces (auth middleware + default-deny) is a separate step.

### Documentation

- **Docs synced to the multi-tenant + auth surface**: now that the whole tenant boundary has landed (vector data layer → recall threading → HTTP auth → MCP auth), the reference docs describe it end to end. `docs/api-stability.md` gains a **Multi-tenancy & authentication** section plus per-surface notes (the `tenant=` keyword on `VectorStore`/`AsyncVectorStore` and the recall/answer entry points, `TenantConflictError` / `TENANT_ID_KEY` / `filter_by_tenant` / `stamp_tenant`, the `mnemostack.auth` surface — `Principal`/`KeyStore`/`FileKeyStore`/`SCOPES`, the `keys` and `tenant-migrate` CLI commands, `serve --auth` / `mcp-serve --auth` and the auth env vars `MNEMOSTACK_AUTH_ENABLED` / `MNEMOSTACK_KEYS_FILE` (plus `MNEMOSTACK_API_KEY` for `mcp-serve`), and the server-owned `tenant_id` payload key). `docs/migration-0.8-to-1.0.md` documents adopting tenancy on an existing collection (server-owned `tenant_id`, `stamp_tenant` back-fill, no re-index) and issuing keys. `docs/mcp.md` and `docs/deployment-quickstart.md` now point to `--auth` as the server-enforced tenant boundary (distinct from the soft, caller-supplied `filters`). Every listed surface documents that multi-tenancy/auth is **opt-in and additive**. (The knowledge graph was subsequently tenant-scoped too — see _Tenant-scoped knowledge graph_ above — and the docs were updated to match.) Docs-only; no code change.

- **`mnemostack doctor`**: a read-only deployment diagnostic that checks config and every dependency in one command, with a tri-state exit code (0 healthy / 1 a core recall dependency down / 2 config invalid) for CI and health gates. It validates the config (embedding provider name, `rerank_mode`), probes the embedding provider (a live reachability call — embeds a tiny string, same as `mnemostack health`) and Qdrant (reachability, collection, point count, and a **stored-vs-provider vector-dimension mismatch** check that catches a collection built with a different embedding model), reports the LLM (config/construction check by default; `--check-llm` adds a live billable generation probe) and the graph (or `disabled` when unconfigured), and prints an actionable remediation hint on each failure. The graph is optional/fail-soft, so a configured-but-unreachable graph is a warning that does not fail the exit code (only embedding/Qdrant/config do). `--json` emits the structured report. It's **read-only** — never creates or modifies a collection (unlike code paths that call `ensure_collection`), so it's safe to run against production. Complements `mnemostack health` with LLM/graph/config coverage and remediation.
- **Operator health/readiness endpoints**: the HTTP server exposes Kubernetes-style probes alongside the existing `/health`. `GET /healthz` is a liveness probe — it returns `200` with `{status, version}` whenever the process is up and never checks a backend, so a probe failure means "restart me", not "a dependency is down". `GET /readyz` is a readiness probe — it checks the two hard dependencies recall needs and returns `503 not_ready` when either is down so a load balancer stops routing traffic: **Qdrant** (the vector store) via a bounded reachability ping, and the **embedding provider** (recall can't embed a query without it) via a cached reachability check refreshed in the background (serve-stale-while-revalidate, single-flight): probes read the last known value and never call the provider inline, so they neither pay a live embedding call each time nor hang on a slow/wedged provider. The graph is optional/fail-soft and is deliberately **not** pinged on this probe — a live graph check would let a slow/blackholed Memgraph add latency to `/readyz` and trip a probe timeout, gating readiness on the graph through the back door; graph reachability lives on `/health` and `/status` instead. `GET /status` is an operator snapshot: version, configured provider/LLM/collection/Qdrant URL, live dependency reachability, and headline counters (recall invocations + serving-path degradation events) curated from the in-memory recorder. The degradation total comes from an explicit allowlist of serving-path counters, and recall's per-call trace degradations (reranker unavailable/fallback, retriever failures — which otherwise live only on the response's `degraded` field) are mirrored into a `mnemostack.recall.degraded` counter so they're visible here too; routine signals like a query with no parseable date are excluded. All three probes share one **short-timeout** Qdrant ping (reachability only — a fresh deploy with no collection yet is still ready — and a dedicated `qdrant_health_timeout` client so a slow/blackholed Qdrant returns `503` promptly instead of tying up a worker for the recall client's full timeout). `/health` (unchanged shape) remains for existing callers. `InMemoryRecorder` is now thread-safe (locked writes, snapshot reads) so a `/status` or `/metrics` scrape concurrent with recall can't raise `dictionary changed size during iteration`. The probe timeout is configurable (`vector.health_timeout` / `MNEMOSTACK_VECTOR_HEALTH_TIMEOUT` / `mnemostack serve --qdrant-health-timeout`, default 2s). A `POST /answer` rejected because the LLM isn't configured now records a counter so the outage shows up in `degraded_events` instead of silently reading 0.

### Known limitations (operator notes)

These are intentional, documented boundaries of this release — not regressions. Review them before an internet-facing deployment.

- **Multi-tenancy & auth are opt-in.** Everything above is **off by default**; an unauthenticated, single-tenant deployment behaves exactly as before. Tenant isolation is only enforced once `--auth` (or `MNEMOSTACK_AUTH_ENABLED`) is on and requests carry a service key.
- **Operator endpoints are unauthenticated.** `/health`, `/healthz`, `/readyz`, `/status`, `/metrics` are not behind the service-key check — they expose version, dependency reachability, and counters. Separately, `mnemostack inspect` **without `--auth`** is an open read-only console whose browse views (`/api/records`) return **stored memory contents** (payloads and text), not just health — treat it as sensitive. Bind the server / inspector to a trusted interface or front it with an authenticating proxy.
- **Quota store fails open.** A corrupt/unreadable quota file logs loudly and imposes **no** limit rather than blocking traffic — a broken guardrail must not take a deployment down. Monitor the log if you rely on quotas.
- **Rate limiting is per-process, best-effort.** `serve --auth` enforces `max_rps` with an in-process token bucket; running N workers multiplies the effective ceiling by N. For a hard global limit, front the service with a reverse proxy / shared limiter (the `mnemostack.ratelimit` seam supports swapping the backend). The MCP surface is not rate-limited (one process = one principal).
- **The Qdrant tenant owner-guard is check-then-write (no compare-and-swap).** The primary defense against a tenant-scoped write claiming another tenant's point is the tenant-prefixed deterministic id scheme; the ownership guard is a second line. An adversary who *guesses* another tenant's exact point id and races a write can theoretically slip past the check (a tamper, not a cross-tenant read leak). For a hard guarantee under adversarial concurrent writes, serialize writes per collection or front the store with a CAS-capable layer.
- **A pre-existing `tenant_id` payload needs a forced relabel.** By default `tenant-migrate` only stamps points whose `tenant_id` is **missing** — points that already carry a `tenant_id` (e.g. it was used as ordinary application metadata) are **skipped**, so that stale value keeps acting as the tenant owner on scoped reads. If your collection used `tenant_id` for anything before adopting tenancy, audit those values and force the relabel with `tenant-migrate --tenant <id> --all --yes`.

## [0.8.0] - 2026-07-05

### Added

- **Graph auth through every entry point**: `graph.user` / `graph.password` / `graph.database` (already on `GraphConfig`) are now threaded from config into every graph connection built by the CLI, MCP server, and HTTP server — previously those surfaces constructed `GraphStore` / `MemgraphRetriever` with only `uri` + `timeout`, so a Memgraph/Neo4j deployment that requires auth or a non-default database was unusable from them. Construction goes through one shared helper (`mnemostack.graph.make_graph_store`); `MemgraphRetriever` and the pipeline's graph-resurrection stage now also honor `database`. Auth is sourced from the config file or env (`MNEMOSTACK_GRAPH_USER` / `MNEMOSTACK_GRAPH_PASSWORD` / `MNEMOSTACK_GRAPH_DATABASE`), not typed CLI flags — a password on `argv` leaks via `ps`. It reaches every graph-touching entry point, including `mnemostack serve` / `mcp-serve` and non-raw `search` / `answer` (the CLI's pipeline path). The anonymous default is unchanged, so local/on-prem deployments that need no auth are unaffected.

- **Generic markdown indexer** (`mnemostack index-markdown <dir>`): index a folder of markdown files with structure preserved. YAML frontmatter becomes payload fields (usable as recall `filters`), the markdown-aware chunker splits on headers and carries the heading path into each chunk's payload, and `[[wikilinks]]` / inline `[text](note.md)` links become `File -[LINKS_TO]-> File` graph edges when a Memgraph URI is configured (`--memgraph-uri`). Link resolution is case-insensitive and matches by note name or relative path; unresolved targets are kept as dangling edges. Re-index is idempotent (`stable_chunk_id`) with `--prune` for removed chunks, and each re-index re-syncs a file's outgoing links (`GraphStore.sync_file_links`) so removed links are dropped. Built for arbitrary markdown folders; Obsidian vaults work as a side effect (no dedicated plugin). Link extraction and heading detection use a real CommonMark parser (`markdown-it-py`, a new lightweight pure-Python dependency), so code spans/blocks, HTML comments, escapes, Setext headings, and other CommonMark edge cases are handled to spec (`[[wikilinks]]` are added by a small inline plugin, so they're excluded from code/comments too); frontmatter still uses `pyyaml`. Heading detection is container-aware (a heading inside a block quote or list is not a document section) and covers ATX and Setext forms. Library entry: `mnemostack.markdown.collect_markdown(...)` (+ `parse_frontmatter` / `extract_links`). Re-indexing refreshes changed frontmatter into the payload without re-embedding — only keys this indexer owns are rewritten, so foreign payload fields (external enrichment, `invalidated_at`/`valid_until` validity markers) are preserved. `--prune` (remove chunks of deleted files) and the graph deleted-file reconciliation apply only to a full-root directory walk. `--recreate` validates that the folder has markdown before dropping the collection. `--index-root DIR` pins the corpus root for a nested single-file or subdirectory refresh so it updates the same chunks/graph nodes as the parent directory index.
- **Markdown file-watcher** (`mnemostack index-markdown <dir> --watch`): after the initial index, keep the collection (and graph) in sync as files change — add / modify / delete are applied incrementally per file, without a full reindex. Uses `watchdog` when installed (the new optional `watch` extra: `pip install 'mnemostack[watch]'`) for native OS filesystem events, and falls back to an mtime-polling scan otherwise, so the core stays dependency-light. Events are debounced (`--watch-debounce`, default 0.5s) so an editor's write burst or rapid saves collapse to one re-index, with the latest event winning (a final delete removes the file's chunks and clears its `LINKS_TO` edges; anything else re-indexes current state). A per-file update touches only that file — never siblings — and a failure on one file is reported without stopping the watch. The per-file index/remove logic (`mnemostack.markdown.MarkdownSyncer`) is shared with the one-shot walk, so a single-file update behaves identically to a full walk for the file it touches. A startup catch-up and a periodic safety-net rescan (watchdog mode) reconcile changes the event stream can't report (files changed during the initial index, directory moves/deletes, externally-edited symlink targets); reconciliation is scoped to the watched subtree and to markdown-owned sources. Creating a note that satisfies an existing dangling `[[wikilink]]` (or same-directory `[x](note.md)` link) in another note re-resolves that referring link — the referrer's edge is re-pointed at the new note, as a full reindex would. (Two limitations re-resolve only on a full `index-markdown` reindex: a still-dangling cross-directory/root-absolute inline path link, e.g. `[x](../sub/b.md)`, whose stored node name is source-relative and not matchable from the new note alone; and picking the sorted-canonical note when two files share a stem — an already-resolved link isn't re-pointed when a second same-stem note is added later.)
- **Stale-fact invalidation (validity timestamps)**: memories can now be marked stale without deleting or re-embedding them, so superseded facts stop surfacing. `VectorStore.invalidate(ids, valid_until=..., index_root=...)` (and its `AsyncVectorStore` mirror) sets three optional bi-temporal payload keys — `invalidated_at` (system-time: when we recorded it stale), `valid_until` / `valid_from` (world-time: when the fact was true) — via a merge write (vector untouched, `index_root` owner-guarded like `--refresh-payloads`). Recall hides invalidated facts by default: `recall_flow(...)`, `Recaller.recall(...)` / `recall_async(...)` gain `include_invalidated=False` and `as_of="<iso>"` (point-in-time recall of what was valid at an instant, ignoring later invalidation — same predicate as the graph's `query_triples(as_of=...)`). Surfaces: `mnemostack invalidate <id>...` and `--include-invalidated` / `--as-of` on `search` / `answer` (CLI); the `mnemostack_invalidate` tool (with `index_root` owner guard) and the two recall params on `mnemostack_search` / `mnemostack_answer` (MCP); `include_invalidated` / `as_of` on `POST /recall` and `/answer` (HTTP — the write endpoint stays deferred, the server is read+feedback). The validity view is enforced consistently across the whole recall path: filtered per hit before fusion (with over-fetch so stale hits can't crowd out current ones), pushed into `MemgraphRetriever` and the pipeline's graph-resurrection stage as point-in-time Cypher, and threaded into the answer generator's retry sub-recalls. Graph validity timestamps are canonicalized so the graph's raw-string Cypher comparison stays correct across timezone offsets and formats: a value carrying a time-of-day — any separator, basic/ISO-week form, or offset that `datetime.fromisoformat` accepts — is rewritten to the UTC-instant form `YYYY-MM-DDTHH:MM:SS[.ffffff]Z`, while a **bare calendar date stays a date** (`2024-01-01`; a basic `20240101` is normalized to the extended date form) so date-only bounds keep their long-standing shape. An `as_of` query value is expanded to a full midnight-UTC instant so it sorts correctly against instant bounds while still comparing as a prefix of a date-only bound. This is the vector-side twin of the graph's existing `GraphStore.invalidate` bi-temporal model. **Behavior note:** an index that has never called `invalidate` is unaffected (no chunk carries the key); the default `include_invalidated=False` only changes results once you start invalidating. Helpers `is_current` / `valid_at` / `filter_by_validity` are exported from `mnemostack.recall`. **Scope:** invalidation covers Qdrant-backed retrieval (vector, temporal, point-in-time graph recall, and BM25 built from Qdrant payloads after a rebuild); a file-backed BM25 corpus (`bm25_paths`) carries no validity payload and is not filtered — build BM25 from Qdrant if lexical search must respect invalidation.
- **Recipes doc (`docs/recipes.md`)**: runnable extension recipes for the two dependency-free hooks. Reranking — a reference `ScoringReranker` backed by `bge-reranker-v2-m3` (Apache-2.0, a well-tested small multilingual reranker, with the same-size Apache-2.0 `Qwen3-Reranker-0.6B` noted as an alternative to benchmark) via a `sentence-transformers` `CrossEncoder`, with quantized-backend notes, quality-first alternatives, hosted-endpoint wrapping, and explicit warnings (Jina's multilingual v2/v3 weights are CC-BY-NC — its English-only v1 models are Apache-2.0; pre-2024 rerankers collapse on non-English). BM25 analyzers — per-language `tokenizer=` recipes (regex + Snowball stemming default, Russian-first `simplemma` lemmatization, mixed-language `langdetect` routing) with an honest note that stemming gains scale with morphology and BM25's Russian ceiling is why the stack fuses with dense vectors. Core stays dependency-free; every library shown is the application's choice.

- **Async API across the library surface**: signature-stable async mirrors for every blocking entry point — `recall_flow_async(...)`, `Ingestor.ingest_async(...)` / `ingest_one_async(...)`, `AnswerGenerator.generate_async(...)`, and `synthesize_async(...)` (joining the existing `Recaller.recall_async` and `AsyncVectorStore`). Each runs the blocking stack in a worker thread (`asyncio.to_thread`) so asyncio services can gather concurrent calls without blocking the event loop; results and contracts are identical to the sync counterparts, and the signatures stay stable if internals later switch to native-async clients. Note the documented `Ingestor` caveat: the skip-seen cache is per-instance and unsynchronized — run one ingest at a time per instance.

- **Token-budget recall**: recall can now trim its final ranking to a hard token budget — the ranked prefix whose total result-text tokens fit the cap; the budget is never overshot (an oversized top hit yields an empty list rather than a blown budget). Available everywhere: `recall_flow(..., token_budget=...)` / `Recaller.recall(...)` / `recall_async(...)` in the library, `token_budget` on `POST /recall` and `POST /answer`, on the `mnemostack_search` / `mnemostack_answer` MCP tools, and `--token-budget` on `mnemostack search` / `answer` / `serve` / `mcp-serve`. The budget also reaches the answer generator's expansion/inference retry paths, whose fresh sub-recalls are re-capped before every prompt (`AnswerGenerator.generate(..., token_budget=...)`). A server-wide default can be set via `recall.token_budget` in the config file or `MNEMOSTACK_TOKEN_BUDGET`; per-request values override it. Counting uses a dependency-free estimator (ASCII ≈ 4 chars/token, non-ASCII scripts ≈ 2 chars/token so multilingual text is not under-budgeted); library callers can pass an exact `token_counter=` (e.g. a tiktoken encoder) instead. New helpers are exported from `mnemostack.recall`: `estimate_tokens`, `sum_tokens`, `apply_token_budget`, `TokenCounter`.
- **Token usage reporting**: `/recall`, `/answer`, `mnemostack_search`, `mnemostack_answer`, and `mnemostack answer --json` now report `tokens_estimate` (estimated text tokens of the returned results/context — the value the budget is enforced against). Answer surfaces additionally report `tokens_used` — the LLM provider's reported usage for the generation call that produced the answer (`Answer.tokens_used` in the library; provider-specific semantics, `null` when the provider reports nothing).

### Fixed

- **Point-in-time graph validity now compares parsed instants**: `as_of` recall compared `valid_from`/`valid_until` against the query instant as **raw strings** in Cypher, which mis-orders mixed sub-second precision — a fractional bound `2026-01-01T00:00:00.500000Z` sorted *before* a whole-second `as_of` `2026-01-01T00:00:00Z` (because `.` < `Z`), so a fact valid for another half-second was wrongly treated as expired. The shared predicate (`MemgraphRetriever`, the pipeline's graph-resurrection stage, and `GraphStore.query_triples`) now parses each bound with Cypher `datetime()` so instants order correctly regardless of precision — no data migration. The `'current'`/NULL markers are guarded by `CASE` *before* any `datetime()` call (Memgraph raises on `datetime(NULL)`/`datetime('current')` and doesn't guarantee `OR` short-circuits), and a bare-date bound (`2024-01-01`) has midnight-UTC appended in Cypher (Memgraph's `datetime()` rejects a date with no timezone). A non-canonical bound (e.g. unvalidated free text an LLM stored in `valid_from` via `TripleExtractor`) is regex-vetted and falls back to the old raw-string compare rather than reaching `datetime()` — so one malformed value excludes only its own fact instead of raising and blanking all graph recall for the query; the two graph recall paths that swallow errors now also log them. Verified end-to-end against a live Memgraph.
- **Multi-root markdown graph recall no longer collapses same-named files**: the markdown indexer scopes `:File` nodes by `(name, index_root)` on write (`GraphStore.sync_file_links`), but `MemgraphRetriever` grouped candidates by `name` alone and expanded relationships with an unscoped `MATCH (n {name: $name})`. So when two markdown corpora indexed into one graph shared a relative filename (both have `index.md`), recall collapsed them into a single `graph:<name>` result and serialized `LINKS_TO` edges from *every* root into it. The retriever now carries `index_root` through its candidate key and pins each relationship expansion to the specific `(name, index_root)` node, so same-named files from different roots stay distinct (`graph:<index_root>:<name>`) and only surface their own root's edges. `:Entity` nodes (which have no `index_root`) are unchanged — their id stays `graph:<name>` and their payload gains `index_root: null`.
- **Default validity view is pushed into Qdrant**: recall's default "hide invalidated facts" filter is now applied server-side as a Qdrant `IsEmpty(invalidated_at)` condition on the vector search, so stale facts are never fetched instead of fetched-then-dropped client-side behind a heuristic over-fetch. On a corpus where the closest vector hits are mostly invalidated, valid facts can no longer be crowded out of the candidate pool. `VectorStore.search` / `AsyncVectorStore.search` gain `hide_invalidated=`, and `VectorRetriever` advertises validity-awareness and pushes it for the default view. Point-in-time (`as_of`) recall stays client-side — its `valid_from`/`valid_until` bounds may be bare dates that a server-side datetime range could mis-order (silently dropping valid facts) — and the client-side `filter_by_validity` remains the correctness backstop for every path, including a file-backed BM25 corpus that carries no validity payload.

## [0.7.1] - 2026-06-21

### Fixed
- **`ScoringReranker` fallback signal is now thread-safe**: it previously recorded its keep-original-order fallback in a per-instance `last_fallback_reason` attribute that `apply_rerank_safe` read back. A single reranker instance is shared across concurrent requests (the HTTP server runs recall in a thread pool), so that mutable state raced — a fallback could be mis-attributed to, or lost from, another request's recall trace (results were always correct; only the `degraded`/`post_rerank` trace fields were affected). The signal is now stateless: a reranker opts into an identity contract via a `fallback_keeps_input_object` class marker — it returns the same `results` object on a kept-order fallback and a new list on success — and `apply_rerank_safe` detects the fallback by identity only for rerankers that advertise it. Rerankers that sort in place and return the input list are unaffected (a successful reorder is never misread as a fallback).

## [0.7.0] - 2026-06-20

### Added

- **Pluggable BM25 tokenizer/analyzer**: `BM25`, `BM25Retriever`, and `BM25Retriever.from_qdrant(...)` accept `tokenizer=...` so applications can apply language-aware or domain-specific normalization consistently to both corpus and query text. The default tokenizer and exact-token behavior are unchanged.
- **Score-based reranking**: `ScoringReranker` and `RelevanceScorer` provide a backend-agnostic reranker for scorers that return one numeric relevance score per candidate. Dedicated rerank models/services can now plug in without using the generative LLM ID-output contract.

## [0.6.1] - 2026-06-15

### Fixed

- **`FreshnessStage` crash on a `None` source from BM25 hits** ([#72](https://github.com/udjin-labs/mnemostack/issues/72)): `BM25Retriever.from_qdrant` wrote `source=None` for Qdrant points that carry neither `source` nor `source_file`, and `FreshnessStage` read it with `payload.get("source", "")` (which returns the present `None`, not the default) before passing it to a regex — raising `TypeError` and aborting the whole 8-stage pipeline for any query whose fused pool contained such a BM25 hit. Fixed at both ends: the BM25 loader no longer writes a `None` source, and the stage normalizes `None → ""` before the date-from-source parse.

## [0.6.0] - 2026-06-11

### Security

- **Tenant-isolation leak in filtered recall (affects 0.5.0 and earlier)**: in all prior releases, several recall paths ignored `filters=`, so a filtered fused recall could return data from outside the filtered scope — in multi-tenant deployments, **one tenant's query could return another tenant's chunks**. `Recaller.recall(filters=)` and `AnswerGenerator.generate(recall_filters=)` were library-level APIs in those releases (HTTP/MCP/CLI did not expose filters yet), so deployments that relied on them for isolation — rather than post-filtering results themselves — are affected and **should upgrade**. The leaking paths, all fixed and covered by adversarial isolation tests: `BM25Retriever` (silently ignored filters; now applies the same semantics in-process via the new exported `payload_matches`, restricting candidates *before* the top-K cut), the MCA exact-token arm, the legacy `Recaller(bm25_docs=...)` constructor path, `TemporalRetriever` (replaced a caller timestamp constraint with the parsed query window instead of intersecting), the answer generator's expansion-retry sub-recalls, and pipeline-appended results (graph resurrection). Sources that cannot attribute results to the filtered scope (the knowledge-graph retriever — graph nodes carry no chunk payload) now contribute nothing rather than leak.

### Added

- **Recall filters on every surface**: `filters` is now accepted by HTTP `/recall` and `/answer`, MCP `mnemostack_search` / `mnemostack_answer`, the CLI (`--filters '{"tenant": "a"}'` on search/answer) and `recall_flow()`. Exact-match and `gte`/`lte` range conditions, same semantics as the native Qdrant filter. On `/answer` paths the filter also scopes the generator's retry sub-recalls.
- **Ollama think control and options passthrough**: `OllamaLLM(think=..., options=...)`. `options` is merged into the request's generation options (e.g. `num_ctx`, `top_p`; explicit keys override the per-call temperature/num_predict). `think` controls reasoning on models that support it and defaults to **False**: reasoning models (qwen3, deepseek-r1 and similar) otherwise spend the whole `num_predict` budget on thoughts and return empty text, which silently degrades reranking, query expansion and extraction into their fallbacks. `think=False` is accepted by every model and ignored by servers that predate the field — only `think=True` errors on models without thinking support. Pass `think=None` to omit the field and keep the model's own default. **Behavior change** for Ollama deployments with reasoning models: internal generations now produce text instead of silently empty responses.
- **Verbatim finalize**: `AnswerGenerator(list_finalize="verbatim")` skips the finalize LLM pass and assembles the answer deterministically from the extracted items (count → the number, list → comma-joined items). Recommended for non-English corpora, where an LLM finalize pass can paraphrase or distort the extracted items. Default stays `"llm"`.
- **Payload fields in the answer context**: `AnswerGenerator(context_fields=["author", "amount"])` projects the named payload fields into each memory's context line (lists comma-joined, long values truncated, missing fields silently skipped). Projection affects only what the answer prompt shows — retrieval still ranks by `text`, so content that must be findable belongs in the text itself.
- **Ingest-time payload enrichment**: `Ingestor(enrich=callable)` calls a user-supplied extractor for every final item (including assembled window chunks) and merges the returned dict into the chunk payload. Fail-open (a raising hook logs and the item is indexed without enrichment; counter `mnemostack.ingest.enrich_failed`); `text`/`source`/`offset`/`index_root` and an explicit item timestamp cannot be overridden. CLI: `mnemostack index --enrich package.module:function`. The mechanism is core, the extractor is user-supplied — content extraction is corpus- and language-specific, so mnemostack ships none.
- **Follow-up question rewriting**: `rewrite_followup(query, history, llm)` resolves pronouns and ellipses in conversational follow-ups into a standalone question before recall. The caller passes the conversation history (mnemostack holds no dialog state); one LLM call, instructed to return self-contained questions unchanged; fail-open to the original query on any error. An optional `needs_rewrite=` callable skips the call for queries the caller's own (language-specific) heuristic considers standalone; `prompt_template=` overrides the built-in prompt.
- **Payload refresh without re-embedding**: `mnemostack index --refresh-payloads` rewrites the payloads of already-indexed chunks in place via the new `VectorStore.set_payload(id, payload)` (merge semantics, vectors untouched), so enrichment output and other new payload fields reach existing collections without paying for re-embedding. Enrichment records which keys it wrote (`_enrich_keys` in the payload); refresh deletes keys a previous enrichment owned that the new run no longer produces (new `VectorStore.delete_payload_keys`), so stale enriched facts stop feeding `filters=` and `context_fields=` while fields written by other paths are left alone. Points owned by another index root are never refreshed.

### Changed

- **Ollama thinking is disabled by default**: `OllamaLLM` now sends `think=False` unless callers opt into another value. Reasoning-model users who relied on thinking should pass `think=True`; pass `think=None` to omit the field and keep the model's own default.

### Fixed

- **List/count extraction is order-insensitive**: in `list_extract_mode` the extract pass now walks the whole candidate pool in batches (`list_extract_batch_size`, default 40) and merges items across batches, instead of reading only the top 40. Pool position no longer decides whether a memory is seen — the pool order itself is non-deterministic (RRF over expanded queries), which made extraction results vary run-to-run. Cost is one LLM call per batch instead of one total; a failed batch is skipped without discarding the other batches' items.
- **Empty extracts are retried once**: a non-empty pool with a zero-item extract gets one more extraction pass before falling back/abstaining (counter: `mnemostack.answer.list_extract_empty_retry`). Extraction is the lossy, non-deterministic step — retrieval doesn't change between passes, the LLM's reading does.

## [0.5.0] - 2026-06-11

### Added

- **Stale-chunk pruning**: `mnemostack index --prune` deletes chunks that a re-indexed file no longer produces (edits shifted offsets, the document shrank, chunking parameters changed). Only the sources indexed in the current run are touched, and the delete is scoped to the indexing root (recorded as a new additive `index_root` payload field): a same-named file indexed from another root, or chunks indexed by earlier versions that did not record a root, are never pruned — rebuild those with `--recreate` if needed. Sources with failed embeddings are skipped (the old chunk stays until a replacement lands). The same logic is available to library users as `mnemostack.ingest.prune_stale_chunks(store, fresh_ids_by_source, index_root=...)`, backed by the new `VectorStore.delete_points(ids)`. Chunk ids themselves are unchanged — the `stable_chunk_id` scheme is API and will only change in a major release.
- **Localizable abstention text**: `AnswerGenerator(abstention_text=...)` replaces the hardcoded English "Not in memory." for non-English deployments — in the empty-memory answer, in the built-in prompts that instruct the LLM which marker to reply with on low evidence, and in the retry logic that detects abstentions (`should_retry` gained an `abstention_text=` parameter; the English literal is always recognized too). User-supplied `prompt_template`/`prompt_overrides` are left verbatim.
- **Pluggable question classifier**: `AnswerGenerator(question_classifier=...)` overrides the built-in English-regex category classifier; an unknown returned category falls back to `general` (fail-open).
- `--raw` flag on `mnemostack search` / `mnemostack answer` restores plain fused recall without the post-processing pipeline.
- **Benchmark harness metadata**: LoCoMo probe outputs now record the `--only-questions` path and the number of QA rows actually evaluated, so filtered probe artifacts are distinguishable from full runs.

### Changed

- **All entry points now rank identically**: CLI, HTTP server and MCP server share one canonical post-recall chain (`recall_flow`: 3x candidate pool -> pipeline -> rerank fail-open -> limit -> vector floor). MCP search/answer and CLI search/answer now run the full 8-stage recall pipeline that was previously HTTP-only; pass `--raw` (CLI) to get the old plain-recall behavior.
- **Learning state moved out of /tmp**: the pipeline state file now defaults to `$XDG_STATE_HOME/mnemostack/server-state.json` (or `~/.local/state/...`), with a one-time automatic migration from the old `/tmp` path. `FileStateStore` takes a cross-process `flock` around reads and writes, so multiple servers sharing one state file no longer corrupt it.
- **Gemini retry storms tamed**: retry backoff is jittered in both the embedding and LLM clients, and batch-embedding fallback probes a single item first — if the provider is down, the remaining items fail fast instead of issuing two retries each.
- **Documentation follow-ups from the PR #54-#60 audit**: the README vision-ingest example is fail-open for captioning, graceful-degradation docs now name the query-expansion exception and trace/degraded tags, and the benchmark README clarifies degraded semantics for empty-ground-truth rows and probe metadata.

### Fixed

- A finalize-stage LLM failure in list-extract mode no longer discards already-extracted items: the answer is built deterministically from them (count questions get the number, list questions get the joined items).
- LLM echoes of the `REWRITTEN_ANSWER:` prompt label are stripped from specificity-resolver output instead of leaking into answers.
- MCP lazy component initialization is serialized with a lock — concurrent first requests no longer build duplicate recallers/embedders.

## [0.4.8] - 2026-06-11

### Added

- **Count/list aggregation recipe**: `AnswerGenerator` now supports the wide-recall-pool plus `list_extract_mode` recipe for count and "list all X" questions. In this mode, count/list questions use a two-pass extract-and-aggregate flow with one extra LLM call; other question categories are unaffected. The recipe is documented in the README and exposed in the LoCoMo harness with `--list-extract` and `--pool`.
- **Per-prompt overrides and explicit category routing**: `AnswerGenerator` now supports per-prompt override text and explicit question-category routing, so callers can localize or specialize prompts while keeping category-aware answer behavior predictable.

## [0.4.7] - 2026-06-11

### Added

- **Provider-universal image description**: `describe_image()` is now available on the `LLMProvider` base class. `OllamaLLM.describe_image()` adds a real implementation through `/api/generate` with the `images` field for vision-capable models such as llava, llama3.2-vision, and qwen2.5-vl. Providers without vision support return a fail-open `LLMResponse` error instead of breaking ingestion.

### Fixed

- **Gemini thinking-model text extraction**: `GeminiLLM._extract_text()` now joins answer text parts and skips thought parts, so Gemini Pro and Flash models with a thinking budget no longer return empty extraction when a thought part appears first.

## [0.4.6] - 2026-06-11

### Added

- **Multimodal ingest support**: `GeminiLLM.describe_image()` adds opt-in VLM image captioning for PR #58, allowing image descriptions to be appended to ingested text while text-only pipelines remain unaffected. Gemini text generation and image captioning now share the `_generate_content` transport, with 4 new vision tests covering the behavior.

## [0.4.5] - 2026-06-10

### Added

- **Timestamps are first-class in ingest**: `IngestItem` gains an explicit `timestamp` field (ISO-8601) that lands in `payload["timestamp"]`; passing it via `metadata` still works. Every payload now records `indexed_at` (UTC). Sliding-window chunks carry the temporal range of the window (`window_start_ts` / `window_end_ts`) alongside the middle item's timestamp.
- **Recall trace and degraded flags**: new `mnemostack.recall.trace` module (`RecallTrace`, `apply_rerank_safe`). `Recaller.recall()` accepts an optional per-call `trace` that captures per-retriever ranked lists (with errors and latency), the fused order, the post-rerank order, and stable degradation tags (`retriever:<name>:failed`, `reranker:fallback`, `reranker:unavailable`, `temporal:no_parse`). HTTP `/recall` and `/answer` always return `degraded` and accept `include_trace`; MCP `mnemostack_search` / `mnemostack_answer` return `degraded`, search accepts `include_trace`. Fail-open behavior is unchanged: degradations are now visible instead of silent.
- **Temporal parsing**: part-of-month expressions in English and Russian (`early/mid/late April`, `в начале/середине/конце апреля` -> day 1-10 / 11-20 / 21-EOM windows) and `around <date>` qualifiers (`around/about/circa/примерно/около/где-то`) widen the window to +/-3 days while keeping the exact target date.
- **LoCoMo benchmark coverage**: photo captions (`blip_caption`) are now ingested into the benchmark corpus, covering image evidence that was previously dropped silently.
- **LoCoMo harness**: per-QA `degraded` recording and an `--only-questions` probe mode for cheap fix-validation iterations.
- **CI**: mypy typecheck job (src fully clean, config in `pyproject.toml`) and coverage reporting in the test matrix.
- `mnemostack index --recreate` now asks for confirmation (shows point count); `--yes/-y` skips the prompt, non-interactive runs without `--yes` exit with code 2.

### Changed

- New LoCoMo headline, measured with the documented default config (`window_size=3`, query expansion, top-K 25) on the same judge (`gemini-3-flash-preview`): **82.9%** strict / **92.7%** combined (signal-only: 78.0% / 90.6%). Two methodology changes vs the previous 82.5/92.2 measurement, both about data fidelity: photo captions are now ingested into the benchmark corpus (697/1540 signal QA cite image turns as evidence), and answer prompts show the time of day of each memory.
- Answer context no longer truncates timestamps to the date: time of day is kept when meaningful (`[2023-05-08 13:41]`), midnight/date-only values render as date. **This changes the answer prompt, so LoCoMo numbers are not directly comparable to the 82.5/92.2 baseline.**
- `ensure_collection()` (sync and async) raises `DimensionMismatchError` when an existing collection stores vectors of a different size than the embedding provider produces. Previously the mismatch surfaced as garbage search results; deployments that were silently mis-dimensioned will now fail loudly at startup.
- The LoCoMo docs now clarify that the LLM reranker and graph retrieval are runtime-only options, not part of the benchmark methodology.

### Fixed

- `TemporalRetriever` emits a `mnemostack.recall.temporal_no_parse` counter and exposes `explain_empty()` so an unparsed date is distinguishable from an empty corpus.

## [0.4.4] - 2026-06-10

### Fixed

- Restored the default rerank behavior to `relevant_only`, matching the pre-0.4.3 baseline while keeping `full_reorder` available through `rerank_mode` / `MNEMOSTACK_RERANK_MODE`.
- Preserved vector-floor candidates in the MCP search and answer path after reranking.
- Aligned search and answer reranking so both paths apply the same rerank mode semantics.

## [0.4.1] - 2026-05-03

- Documentation restructuring and improvements.

## [0.4.0] - 2026-05-03

### Added

- Sliding-window message chunking on ingest, controlled by a new `vector.window_size` config (default `1`, i.e. legacy behavior). Larger windows widen the context each chunk carries, improving recall on questions whose evidence spans neighboring turns — PR #33.
- Opt-in query expansion for recall via the new `--query-expansion` flag on `mnemostack answer`. When enabled, the recaller widens the search with reformulated queries before answering.
- Smart retry on low-confidence answers: when query expansion is on, `AnswerGenerator` retries with an expanded query and a HyDE-style hypothetical answer before giving up. Exposed as `retry_with_expansion` / `expansion_llm` constructor args on `AnswerGenerator`.
- New `mnemostack.recall.query_expansion` module and `Recaller` constructor support for query expansion (`embedding_provider`, `vector_store`, `expansion_llm`).

### Changed

- `Ingestor.ingest()` no longer materializes the input iterator up-front; it streams items lazily so large corpora ingest with bounded memory.
- `AnswerGenerator.generate()` now resolves the question category before short-circuiting on empty memories, so category-aware behavior runs even when retrieval returns nothing.

### Benchmarks

- LoCoMo, all numbers re-measured with the new `gemini-3-flash-preview` judge (apples-to-apples):
  - v0.3.0 baseline: **76.7%** strict (1524/1986) / **88.1%** combined.
  - v0.4.0 with `window_size=3`, `top_k=25`, `gemini-3-flash-preview` answerer: **82.5%** strict / **92.2%** combined.
  - Delta attributable to the v0.4.0 retrieval improvements: **+5.8pp strict / +4.1pp combined**.
- Earlier `gemini-2.5-flash`-judge numbers (e.g. 67.8% / 80.4% on v0.3.0) are not directly comparable — the new judge is more lenient on partials, which alone moves v0.3.0 from 67.8% to 76.7% strict.

### Docs

- Refreshed LoCoMo benchmark numbers using the `gemini-3-flash-preview` judge.
- Fixed category names and aligned table formatting across benchmark documents.

## [0.3.0] - 2026-05-02

### Added

- Entity-centric knowledge synthesis (`synthesize()`) — issue #30.
- `SynthesisFact` / `SynthesisResult` with markdown/JSON rendering.
- CLI command `mnemostack synthesize <entity>`.
- Graceful degradation — works with any subset of backends.
- Related entities extraction from graph.
- Optional LLM summarization pass.

## [0.2.1] - 2026-05-02

### Added

- MD wrapper generation on document ingestion (`Ingestor(wrapper_dir=...)`) — issue #29.
- `IngestItem.tags` and per-item `wrapper_dir` override.
- `IngestStats.wrappers_created` and `wrappers_updated` counters.
- Optional graph integration for File→Tag linking.

### Changed

- Wrapper failures are warning-only and never break ingest.

## [0.2.0] - 2026-04-26

### Changed

- feat(answer): enable proven P1 answer-generation features by default for the 0.2.0 stable release:
  - `category_aware_prompts=True` to route list, temporal, multi-hop, inference, and adversarial questions through category-specific prompts.
  - `specificity_resolver=True` to rewrite placeholder answers when concrete evidence is available.
  - `inference_retry=True` to retry low-confidence open-domain inference answers with decomposed evidence queries.
  - `list_extract_mode=False` remains off by default because LoCoMo results were a wash.
- Explicit constructor arguments remain backward compatible: pass `category_aware_prompts=False`, `specificity_resolver=False`, or `inference_retry=False` to keep the old 0.2.0b6 behavior.

### Benchmarks

- Full LoCoMo run, 10/10 conversations (1986 QA), same Gemini Flash judge for both rows:
  - Strict accuracy: 66.4% (1319/1986, first full run) → **67.8%** (1346/1986, 0.2.0b6 with P1), **+1.4pp**.
  - Combined (correct + partial): 79.2% → **80.4%**, +1.2pp.
  - Per-category strict: `cat_3` open-domain reasoning 31.2% → **41.7%** (+10.5pp), `cat_2` temporal 64.5% → **69.8%** (+5.3pp), `cat_4` 69.2% → 69.6% (+0.4pp), `cat_1` 34.8% → 34.4% (−0.4pp), `cat_5` 90.1% → 89.7% (−0.4pp, within run-to-run noise).
- Conv-50 was rerun in isolation on 2026-04-27 (after the Gemini RPD reset) and merged with the other 9 conversations from the 2026-04-26 b6+all-P1 full run; both halves use the same pipeline and judge.
- Mechanism for the `cat_3` lift: `inference_retry` decomposed evidence queries, which converts a chunk of previous "not in memory" answers into correct ones; combined with `category_aware_prompts` for `cat_2`/`cat_3` the gains stack.
- These are now the official numbers cited in `README.md`.

## [0.2.0b6] - 2026-04-26

### Added

- feat(answer): cat_3 inference retry with query decomposition (#21)

### Fixed

- fix(answer): specificity resolver uses merged_memories after retry (#23)

## [0.2.0b5] - 2026-04-26

### Added

- feat(answer): specificity resolver — opt-in via `specificity_resolver=True` (#20)

## [0.2.0b4] - 2026-04-26

### Added

- feat(answer): retrieval-then-extract for list/count questions, opt-in via `list_extract_mode` (#19)

## [0.2.0b3] - 2026-04-26

### Fixed

- feat(answer): multi-hop category protection — fix cat_4 regression from category-aware routing (#17)

## [0.2.0b2] - 2026-04-26

### Added

- feat(answer): category-aware prompt routing (opt-in via `category_aware_prompts=True`) (#16)

## [0.2.0b1] - 2026-04-26

### Changed

- **BREAKING**: `bm25_docs_from_qdrant()` and `BM25Retriever.from_qdrant()` default `limit` changed from `40000` to `None` (unbounded). For users who relied on the implicit cap, pass `limit=40000` explicitly. Rationale: silent data loss for users with active conversations.

### Added

- feat: `newer_than` / `older_than` ISO timestamp filters for rolling-window BM25 corpora loaded from Qdrant.

## [0.2.0a6] - 2026-04-26

### Fixed

- fix(utils): is_heartbeat_poll false positive on mid-message HEARTBEAT_OK mention (#13)

## [0.2.0a5] - 2026-04-26

### Added

- feat: utils.text.strip_metadata_blocks() and is_heartbeat_poll() — clean agent-runtime metadata envelopes from transcripts before chunking/embedding

## [0.2.0a4] - 2026-04-26

### Added

- feat: BM25Retriever.from_qdrant() — build BM25 corpus from existing Qdrant payloads (#11)

### Fixed

- fix: bm25_docs_from_qdrant uses raw Qdrant point ids by default so RRF fuses BM25+vector hits on the same chunk

## [0.2.0a3] - 2026-04-25

### Fixed

- **Temporal year regex extended past 2030.** `extract_temporal()` now matches `20\d{2}` (2000-2099) instead of `20[12]\d` (2010-2029). Queries with years 2030+ no longer silently fall back to current year (PR #7).
- **Month + year matches preferred over bare year matches.** `extract_temporal("april 2035")` now returns the April-only window instead of the entire 2035; bare-year fallback applies only when no month is mentioned (PR #7).
- **`VectorStore.collection_exists()` and `AsyncVectorStore.collection_exists()` no longer mask non-404 errors.** The previous `except Exception: return False` swallowed Qdrant auth, network, and runtime errors, making them look like missing collections to callers. Now only `ValueError("not found")` and `UnexpectedResponse(404)` map to `False`; everything else re-raises (PR #7). Regression tests added.
- **`embedding.model` and `llm.model` from `Config` are now actually applied.** PR #5 added these fields but service surfaces ignored them; CLI / HTTP server / MCP now pass them into `get_provider(...)` and `get_llm(...)` (PR #8).
- **`mnemostack serve --llm` default now reads from `Config`** instead of being hardcoded to `gemini` (PR #8).

### Added

- **Explicit stateful feedback API** (PR #9). The 8-stage pipeline now has a real way to learn from usage:
  - `POST /feedback` HTTP endpoint with `{hit_id, signal, query, query_type, source, sources, reward}`. Signals: `useful` (reward 1.0), `clicked` (0.7), `irrelevant` (0.0); explicit `reward` overrides the map.
  - `mnemostack feedback <hit_id>` CLI command writing into the same state file (PR #10).
  - `mnemostack_feedback` MCP tool with the same contract (PR #10).
  - `--auto-record-ior` / `MNEMOSTACK_AUTO_RECORD_IOR` opt-in flag for the HTTP server. When enabled, `/recall` records returned ids into the inhibition-of-return state automatically. Off by default to avoid silent state drift.
  - `build_full_pipeline(enable_stateful_stages=False)` master toggle for deterministic benchmark runs. When `False`, Q-learning, IoR, and CuriosityBoost are removed from the pipeline so accumulated state cannot affect scores.
  - Shared `mnemostack.feedback` module (`apply_feedback`, `feedback_reward`, `feedback_query_type`, `feedback_sources`, `record_recall_events`, `record_feedback_events`, `FeedbackOutcome`, `FeedbackHit`) used by all three surfaces — single source of truth.
- **CLI overrides for provider models:** `--embedding-model` (in the common parser block) and `--llm-model` (in `answer`/`mcp-serve`/`serve`) (PR #8).
- **`MNEMOSTACK_EMBEDDING_MODEL` and `MNEMOSTACK_LLM_MODEL` environment variables** wired through `Config.load()` (PR #8).
- **`MNEMOSTACK_STATE_PATH` environment variable** for MCP feedback state file location (PR #10).

### Changed

- `ServerConfig.graph_uri` is now `str | None` so HTTP server can run with the graph layer fully disabled (PR #9 internal).
- README and docstrings updated for stateful learning behavior, CLI/MCP feedback usage, and benchmark-mode toggle.

## [0.2.0a2] - 2026-04-25

### Fixed

- **`recall_async` no longer hangs** — replaced the previous `asyncio.to_thread` path with a direct `await asyncio.to_thread(...)` call signature that works reliably under all async test harnesses (PR #2). Health checks gained timeouts so a dead Memgraph cannot stall startup or `/health`.
- **Path validation before destructive index ops** — `mnemostack index --recreate` now verifies the input path exists *before* dropping/recreating the Qdrant collection (PR #3). A typo in `--path` no longer wipes your index.
- **Graph contract is now consistent** — `add_triple` writes `valid_until = "current"` for both nodes and relationships; `MemgraphRetriever`, `GraphResurrection`, `query_triples`, and `end_validity` all read with `coalesce(x.valid_until, 'current') = 'current'`, so legacy `NULL` markers continue to work without migration (PR #3). A `mnemostack graph-migrate-current --dry-run` CLI is provided for hosts that want to normalize storage explicitly.
- **`TemporalRetriever` filter merge** — caller filters (workspace/source/tenant scope) are now preserved instead of being overwritten by the temporal timestamp filter (PR #4).
- **Vector + Temporal dedupe** — temporal hits keep the original Qdrant point id instead of a `temporal:` prefix, so RRF can dedupe the same hit returned by both retrievers (PR #4).
- **Async/sync Qdrant filter parity** — `AsyncVectorStore._build_filter` now dispatches to `DatetimeRange` for ISO-string ranges and `Range` for numeric, matching the sync `VectorStore` behavior (PR #4).
- **Query classification false positives** — `ClassifyQuery` and `is_exact_token_query` now match against tokenized words instead of raw substrings, so markers like `id` or `api` no longer fire inside `idea`/`bridge`/`hidden`/`apiary` (PR #4).

### Changed

- **HTTP server defaults to `127.0.0.1`** instead of `0.0.0.0`, with an explicit warning printed on stderr when `--host 0.0.0.0` is used (PR #3). The HTTP API has no built-in auth or rate limiting; expose it only behind a reverse proxy.
- **Gemini API key is sent via `x-goog-api-key` header** instead of as a `?key=` query string parameter, so it no longer appears in proxy/access logs (PR #3, embeddings + LLM paths).
- **`/recall` and `/answer` no longer leak raw exception text** — backend errors are logged with full stack via `log.exception(...)` and the client receives a generic `"recall failed"` / `"answer failed"` (PR #3).
- **CLI and MCP `search` / `answer` now use the same retriever-mode `Recaller`** as the HTTP server: Vector + Temporal by default, with optional BM25 (`--bm25-path`) and optional Memgraph (`--memgraph-uri`). The legacy `Recaller(embedding_provider=, vector_store=)` path is no longer used for service surfaces (PR #4). Bench numbers from `locomo_single` are now achievable from CLI/MCP, not just HTTP.
- **Single-source `Config`** — CLI, HTTP server (`ServerConfig.from_env`), and MCP (`main()`) all resolve through `Config.load()` with backward-compatible env aliases (`MNEMOSTACK_PROVIDER`/`_EMBEDDING_PROVIDER`/`_EMBEDDING`, `MNEMOSTACK_QDRANT_URL`/`_QDRANT_HOST`/`_VECTOR_HOST`, `MNEMOSTACK_LLM`/`_LLM_PROVIDER`, `MNEMOSTACK_GRAPH_URI`/`_MEMGRAPH_URI`, `MNEMOSTACK_BM25_PATHS`) (PR #5). `Config` itself now carries `graph.timeout`, `graph.health_timeout`, and `recall.bm25_paths`.
- **Docker image installs the `[server]` extra at build time** instead of running `pip install` in the container entrypoint (PR #6). `examples/docker-compose.yml` no longer needs network access at start.

### Added

- `mnemostack graph-migrate-current` CLI to backfill legacy `NULL` graph validity markers to the explicit `"current"` marker (with `--dry-run`).
- `build_bm25_docs(paths)` helper used by HTTP, CLI, and MCP recall setup (PR #4).
- `MNEMOSTACK_GRAPH_TIMEOUT`, `MNEMOSTACK_GRAPH_HEALTH_TIMEOUT`, and `MNEMOSTACK_BM25_PATHS` environment variables (PRs #3, #5).
- Regression coverage: 8 new tests covering env aliases, CLI defaults, server env resolution, async filter parity, graph migration, embedding header, and exception scrub (PRs #3, #4, #5).

### Docs

- README updated for 0.2.x: corrected retriever defaults (Vector + Temporal default, BM25 + Memgraph optional), accurate description of the 8-stage pipeline (stateful stages have APIs but standard CLI/HTTP/MCP do not auto-record feedback), refreshed env table with all new aliases.
- ARCHITECTURE.md aligned with code: `observability/` directory (was `monitoring/`), MCP server marked as shipped with current tool names, graph contract documents the `"current"` marker, config example reflects PR #5 schema.
- SECURITY.md gained explicit notes on HTTP without built-in auth and on LLM-backed features sending memory text to the configured provider.
- Chunking and chunk-id wording corrected (deterministic UUID-shaped content id, deterministic character windows by default).

## [0.2.0a1] - 2026-04-24

### Fixed

- **`TemporalRetriever` silently returned zero hits** (PR #1 by @perlowja). Two compounding bugs hidden behind a broad `except Exception: return []`: the retriever emitted a nested qdrant-raw filter shape that `VectorStore._build_filter` didn't understand, and `_build_filter` always built a numeric `Range` even for ISO datetime strings, which pydantic rejected. Both paths now use a dispatch-by-type filter builder, and the fallback logs a `WARNING` so future silent-zero cases are observable. 7 new regression tests in `tests/test_temporal_retriever.py`. This was a real bug affecting any install that relied on the temporal recall path — users on `0.1.0a14` should upgrade.

### Added

- **Progressive Tiers API** (`mnemostack search --tier {1,2,3}`, `mnemostack answer --tier {1,2,3}`). Optional output budgets that let agents pay only for the detail they actually need:
  - **Tier 1** (~50 tokens): list view only — score, id, and source labels. Use when the agent just needs to know *whether* anything relevant exists in memory.
  - **Tier 2** (~200 tokens): short (~40 char) snippets around hits. Default-useful recall for most triage flows.
  - **Tier 3** (~500 tokens): fuller 200-char previews and up to 10 results. Use when the agent actually needs to read memory.
  - Omitting `--tier` keeps the existing full-output behavior (backward compatible). Covered by 9 unit tests in `tests/test_cli_tiers.py`.
- **MCP integration guides** for Claude Desktop / Claude Code, Cursor, and OpenClaw under `integrations/`. Each is self-contained (install / verify / uninstall / troubleshooting). The OpenClaw guide explicitly documents coexistence with the host's native memory tools — MCP is an out-of-band channel for sub-agents and external hosts, not a replacement for in-host recall.

### Docs

- Progressive Tiers examples added to `README.md` and `examples/quickstart.md`, including the `answer --tier 1` shortcut that drops the `SOURCES:` block when only the answer text is wanted.

## [0.1.0a14] - 2026-04-19

### Added

- **Weighted RRF fusion** (`reciprocal_rank_fusion(weights=[...])`). Classical equal-weight RRF stays the default; callers can now lift sources they trust more for a given workload (for example BM25 and graph on exact-token queries).
- **Adaptive per-query-shape weights in `Recaller`** (`adaptive_weights=True`, opt-in). Light regex+keyword detection picks a profile per query: exact-token queries (IPs, ports, version strings, API / UUID markers) lift BM25 and the graph retriever; person queries lift the graph retriever; temporal queries (`when`, `когда`, `yesterday` …) lift the temporal retriever; general queries keep classical equal weights. Measured on our real production corpus (10 needle probes): recall@1 went 50% → 60% with recall@5 unchanged at 90%. Static `retriever_weights={...}` always wins over adaptive when both are set.
- **`HyDERetriever`** (opt-in, not in the default `Recaller`). Generates a hypothetical answer via an LLM, embeds that, and searches vectors for memories similar to the synthesised answer. Ships with measured limitations in the docstring — on dialogue-backed memory (our LoCoMo smoke) it gave +1 correct on the hardest cat_3 reasoning sample (14.3% → 21.4%) at the cost of one extra LLM roundtrip per query. Ship it when your query↔answer vocabulary gap is large (structured docs, code, schemas); skip it for general dialogue memory. 5 unit tests included.

## [0.1.0a13] - 2026-04-18

### Added

- **Streaming `Ingestor` API** (`mnemostack.ingest`): batched, idempotent, LRU-cached streaming ingest from arbitrary Python code. `IngestItem` / `IngestStats` / `stable_chunk_id` are public.
- **`mnemostack serve` HTTP API** (opt-in via `pip install 'mnemostack[server]'`): `/recall`, `/answer`, `/health`, `/metrics`, `/docs` FastAPI endpoints with pydantic schemas. Docker-compose example runs the server on port 8000 by default.
- **`/metrics` Prometheus endpoint**: counters and summary histograms in standard text exposition format, no extra dependency.
- **`Recaller.recall_async`** plus parallel retriever dispatch: retrievers run concurrently in a thread pool, the async wrapper lets HTTP endpoints yield the event loop while embedding / Qdrant / Memgraph work happens. Verified with five concurrent recalls completing in roughly one single-recall wall-clock.
- **`MemgraphRetriever` probes by `telegram_id`, handle, and `name_lower`**: numeric queries (>=6 digits) resolve to the canonical Person if `n.telegram_id` is set; non-ASCII names now match correctly via the precomputed `name_lower` property (Memgraph's `toLower()` lower-cases ASCII only).
- **Reproducible LoCoMo harness** in-tree: `benchmarks/download_locomo.sh` + `benchmarks/run_locomo.sh`, results land under `benchmarks/results/`.
- **Synthetic long-horizon benchmark** (`benchmarks/synthetic_longhorizon.py`): generates configurable-size corpora with planted needles and measures `recall@K` and MRR.
- Community health files: `CODE_OF_CONDUCT.md`, `SECURITY.md`, issue and PR templates.
- `Dockerfile` and an updated `examples/docker-compose.yml` that brings up Qdrant + Memgraph + mnemostack as a working stack.

### Changed

- **`mnemostack index` is now idempotent**: deterministic UUID-5 chunk ids derived from `(source, offset, content)`. Re-runs skip unchanged chunks (no duplicates, no wasted embedding calls).
- `/health` endpoint uses a ping-level Qdrant check (`get_collections`) so fresh deployments without any ingested points are reported healthy.
- Server translation layer now reads `RecallResult.payload` / `.sources` correctly — earlier build returned `source=null` in production despite mocks passing.

### Fixed

- `Reranker` composite-id parser (paths with `/` or `:`): ids are preserved intact, lookup falls back to prefix/substring so LLM outputs that truncate ids still resolve.
- Pyproject URLs now point at the `udjin-labs` GitHub org.
- README: full per-section rewrite with Quick start, 30-second Docker try-it-out, honest LoCoMo benchmark table, integration walkthrough for markdown-backed assistants, and environment variable reference.

### Internal

- 207 passing tests (up from 183 at `0.1.0a11.post1`), including new Ingestor, async Recaller, and server contract suites.

## [0.1.0a12] - 2026-04-17

### Documentation

- README: added "Who is this for" and "How it works in one paragraph" sections for new users.
- README: added `Environment` table listing `GEMINI_API_KEY`, `OLLAMA_HOST`, `MNEMOSTACK_COLLECTION`, `MNEMOSTACK_QDRANT_URL`, `MNEMOSTACK_GRAPH_URI`.
- README: documented `RecallResult` fields returned by `Recaller.recall()`.
- README: added full-stack Python API example (4 retrievers + 8-stage pipeline + LLM reranker) — the exact configuration used for the published LoCoMo benchmark.
- README: added "Building a BM25 corpus" walkthrough so the full-stack example is self-contained.
- README: added "Pipeline state" and "Graceful degradation" subsections describing `FileStateStore` and failure behaviour across retrievers and reranker.
- Features list rewritten to reflect the current 4-source retrieval architecture, 8 named pipeline stages, `MessagePairChunker`, and `QueryExpander`.
- Benchmark section on README now ships in the PyPI page (previous `a11` release had the old README).

### Internal

- No behavioural changes. Functionally identical to `0.1.0a11` / `0.1.0a11.post1`; this release exists so the documentation on PyPI matches the code.

## [0.1.0a11.post1] - 2026-04-17

### Documentation

- README: added full LoCoMo benchmark table for this build (1986 QA, 66.4% correct / 79.2% combined), per-category breakdown, and an honest-numbers disclaimer about the difference between full-benchmark aggregate and sub-category cherry-picking reported by some vendors.
- No code changes; functional behaviour is identical to `0.1.0a11`.

## [0.1.0a11] - 2026-04-17

### Parity with legacy workspace stack

mnemostack reached parity with the reference `workspace/scripts/enhanced-recall.py` on a head-to-head benchmark over 12 real workspace queries (clean state for both, top-5 keyword coverage).

Scoreboard:
- Before today: `LEGACY 4 / MNEMOSTACK 0 / 8 ties` (28 vs 21 keywords)
- After a11:    `LEGACY 0 / MNEMOSTACK 2 / 10 ties` (28 vs 30 keywords)

The gap was a packaging miss, not a missing idea. This release ports the remaining pieces from the legacy pipeline and makes them available as first-class modules.

### New

- **Retriever abstraction** (`mnemostack.recall.retrievers`) with four built-in retrievers: `VectorRetriever`, `BM25Retriever`, `MemgraphRetriever`, `TemporalRetriever`. `Recaller` now accepts `retrievers=[...]` and fuses N ranked lists via RRF, matching the legacy architecture where Memgraph and temporal search are first-class sources instead of post-ranking stages.
- **`GraphResurrection` pipeline stage** (`mnemostack.recall.pipeline.resurrection`) — spreading activation via Memgraph 1-hop walk, scored by seed overlap, capped at 0.30.
- **`benchmarks/locomo_single.py`** — single-variant LoCoMo runner (no A/B compare), so full 10-sample runs no longer double the cost.

### Improved

- **Pipeline stage order** now mirrors legacy: `ClassifyQuery → ExactTokenRescue → GravityDampen → HubDampen → QLearningReranker → CuriosityBoost → FreshnessBlend → InhibitionOfReturn → GraphResurrection`. Q-learning runs before Freshness so cold-state boosts land on raw RRF scores.
- **`QLearningReranker`**: adds UCB1 exploration bonus for under-sampled sources (default `min_samples=10`, `exploration_bonus=0.1`) and switches to multiplicative blend (`(1-w)*score + w*avg_q`) so unseen sources get a measurable lift at defaults. `use_blend=False` keeps the old additive path available.
- **`FreshnessBlend`**: always-current files (`MEMORY.md`, `AGENTS.md`, `TOOLS.md`, `IDENTITY.md`, `USER.md`, `SOUL.md`, `RULES.md`, `HEALTHCHECK.md`) now receive a static freshness of `0.8` so they are not out-ranked by today's transcripts. Configurable via `always_current_files` / `always_current_freshness`.
- **`Reranker`**: ID parser now supports composite identifiers (paths, `graph:Kairos`, etc.) and falls back to prefix/substring match when the LLM drops trailing segments (for example emitting `/path/MEMORY.md` instead of `/path/MEMORY.md:45`). The longest full-ID match wins.
- **`Recaller`**: backward-compatible dual constructor. Existing code using `Recaller(embedding_provider=..., vector_store=..., bm25_docs=...)` continues to work; new code can pass `Recaller(retrievers=[VectorRetriever(...), BM25Retriever(...), MemgraphRetriever(), TemporalRetriever(...)])`.

### Fixed

- `Reranker` silently dropped composite IDs because the previous regex (`\b[\w-]+\b`) could not match slashes. The parser now keeps full tokens and strips only trailing punctuation.
- Rerank lookups no longer miss the right result when the LLM truncates a composite ID — fuzzy prefix/substring fallback resolves the longest matching entry in the result set.

### Tests

183 passing (up from 170 in a10) — 7 new tests for `GraphResurrection`, 13 total for the new retrievers + rerank fixes + always-current freshness.

## [0.1.0a10] - 2026-04-17

### Improved

Same set of changes as a9, re-released because a9 on PyPI shipped an intermediate snapshot without the final ablation-tested configuration. See a9 notes below.

## [0.1.0a9] - 2026-04-17

### Improved

- Strengthened temporal answer generation for relative-time memories (for example, converting "yesterday" and "last week" against the memory timestamp instead of returning the session date).
- Added a targeted inference rule for hypothetical and cross-memory questions so the answer layer is less likely to fall back to "Not in memory." when the evidence is present but requires light synthesis.
- Small-batch LoCoMo ablation identified the best-performing configuration as: recaller bugfix from a8 + temporal prompt fix + inference prompt fix, while larger context windows (`max_memories=25`) and more aggressive list prompting did not help.

### Benchmark (LoCoMo, 5 samples / 75 QA, full_pipeline)

- correct 61.3% / combined 80.0%
- By category: cat_2 temporal 88.2%, cat_4 multi-hop 100%, cat_1 list 39%, cat_3 reasoning 27%
- Compared with workspace `enhanced-recall.py` baseline of 51% correct / 68% combined on 1986 QA.

## [0.1.0a8] - 2026-04-17

### Fixed

- **Critical indent bug in `Recaller.recall()`**: `return results` was inside the fusion `for` loop, causing recall to return only the first result regardless of `limit`. LoCoMo benchmark correctness on a 60 QA sample went from 28.3% to 56.7% after the fix (combined 38.3% → 73.3%).

## [0.1.0a7] - 2026-04-17

### Added — full 8-stage pipeline ported from the reference enhanced-recall implementation

- `mnemostack.recall.pipeline` subpackage with composable stage architecture
  - `Pipeline` orchestrator (sequence of Stage instances)
  - `PipelineContext` shared state (query, query_type, tokens, extras)
  - `Stage` base class for custom stages
- `StateStore` abstraction — plug in persistence for stateful stages
  - `InMemoryStateStore` (thread-safe, lost on restart)
  - `FileStateStore` (atomic JSON writes)
- 8 built-in stages:
  - `ClassifyQuery` — categorize queries (person/project/decision/event/technical/general)
  - `ExactTokenRescue` — boost exact-match sources for infra queries (IPs, ports, versions)
  - `GravityDampen` — penalize results where query terms are absent in content
  - `HubDampen` — penalize top-degree graph hubs (prevents domination by overconnected nodes)
  - `FreshnessBlend` — blend similarity with recency + echo penalty for sub-10min results
  - `InhibitionOfReturn` — penalize recently-recalled memories (biological diversity)
  - `CuriosityBoost` — surface old, rarely-recalled memories
  - `QLearningReranker` — learn which retrieval sources perform best per query type
- Presets: `build_full_pipeline()` and `build_stateless_pipeline()` for common configurations

### Tests
- 25 pipeline tests (stages + orchestrator + presets + integration)
- Total: 160 passing

## [0.1.0a6] - 2026-04-17

### Added
- `mnemostack.observability` — metrics infrastructure (counters, histograms, pluggable recorder)
  - `NullRecorder` (default, zero overhead), `LoggingRecorder`, `InMemoryRecorder`
  - Integration with Recaller + AnswerGenerator (latency + throughput metrics)
  - Protocol-based — plug in Prometheus / OpenTelemetry / StatsD via `set_recorder()`
- `VectorStore.scroll()` and `iter_ids()` — memory-efficient iteration over large collections
  - Supports optional payload filters
  - Uses Qdrant native scroll API with cursor-based pagination

### Tests
- 10 observability tests (counters, histograms, decorators, faulty-recorder safety)
- 4 new vector tests (scroll, iter_ids, filters on scroll)
- Total: 135 passing

## [0.1.0a5] - 2026-04-17

### Added
- Batch embedding via Gemini `:batchEmbedContents` endpoint (3-5x speedup on corpora)
- Parallel batch embedding for Ollama (thread pool)
- Smarter chunkers: `CharChunker`, `ParagraphChunker`, `MarkdownChunker` (header-aware, code-block-safe)
- `AsyncVectorStore` — asyncio variant for high-concurrency servers
- Structured logging under `mnemostack.*` namespace with `configure_logging()` helper
- Replaced silent failures with `logger.warning`/`logger.error` in Gemini and Reranker
- CHANGELOG.md, CONTRIBUTING.md

### Tests
- 9 embedding tests (+4 batch)
- 14 chunking tests
- 7 logging tests
- 5 async vector tests
- Total: 128 passing

## [0.1.0a4] - 2026-04-17

### Added
- `mnemostack.config` — YAML config loader with env var overrides and `Config.load()` / `Config.save()`
- `mnemostack.graph.TripleExtractor` — LLM-based extraction of knowledge graph triples from free-form text
- CLI commands: `mnemostack init` (create example config), `mnemostack config` (show resolved config)
- `examples/docker-compose.yml` — minimal stack with Qdrant + Memgraph
- `examples/quickstart.md` — end-to-end user guide

## [0.1.0a3] - 2026-04-17

### Added
- `mnemostack.mcp.server` — FastMCP server exposing 5 tools: health, search, answer, graph_query, graph_add_triple
- CLI command `mnemostack mcp-serve` for running stdio MCP server
- `mnemostack.graph.GraphStore` — Memgraph/Neo4j wrapper with temporal validity (valid_from/valid_until)
- `mnemostack.consolidation` — phase orchestrator for memory lifecycle (runtime + built-in health phases)
- `mnemostack.recall.Reranker` — LLM-based rerank of retrieval results
- Point-in-time graph queries via `as_of` parameter

## [0.1.0a2] - 2026-04-17

### Fixed
- Dependency version upper bounds (`httpx<1`, `qdrant-client<2`, etc.) to prevent pip from pulling pre-release `httpx 1.0.dev` with `--pre` flag

## [0.1.0a1] - 2026-04-17 (yanked)

First published release under the name `mnemostack` (renamed from `memvault` due to PyPI similarity with `mem-vault`). Scaffold + embedding + vector + recall + answer.

### Yanked
Dependency constraints too loose; `pip install --pre mnemostack` pulled broken httpx variant. Fixed in 0.1.0a2.
