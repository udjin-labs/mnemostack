# MCP Server

## Overview

Mnemostack exposes durable agent memory through MCP tools. Run the MCP server locally, connect it to an MCP-capable client, and your agent can search indexed memories, synthesize answers, record feedback, and, when Memgraph is configured, query, add, or retract temporal graph facts.

The default transport is stdio. An optional authenticated Streamable HTTP transport supports shared remote access. Both use lazy initialization: component failures are returned as structured JSON from the tools.

## Authenticated HTTP

Use FastMCP 3.4.2 or newer, included in the `mcp` extra:

```bash
mnemostack mcp-serve --transport http --auth --host 127.0.0.1 --port 8001
```

The endpoint is `/mcp`. Each client sends its own service key in the
`Authorization: Bearer <service-key>` header. Issue keys with `mnemostack keys add`.
The key determines the tenant and tool scopes. Revocation is checked on each request and tool call.
HTTP requires authentication; `--api-key` is reserved for stdio and is rejected in HTTP mode.
`MNEMOSTACK_API_KEY` does not provide a shared identity in HTTP mode.

The transport uses stateless HTTP requests and JSON responses, without a persistent MCP session.
Storage, quotas, and feedback state remain persistent; stateless transport does not disable memory.
Available protocol versions depend on the installed FastMCP version.

Keep the listener on loopback behind an HTTPS proxy for remote use.
The proxy must validate Host and Origin headers and prevent direct access to the listener.
Never send service keys over unencrypted remote HTTP.

Clients must support Streamable HTTP and a configured Bearer header.
This mode is not an OAuth authorization server and does not provide a browser login flow.
An OAuth-only connector requires a separate integration.
Direct browser JavaScript also needs an explicit CORS policy at the proxy;
browser-hosted services that connect from their backend do not need browser CORS.

Stdio commands and client configurations remain unchanged.

## Installation

```bash
pip install 'mnemostack[mcp]'
```

Run Qdrant for vector storage:

```bash
# tag rule: match your installed qdrant-client - same major, minor within 1
docker run -p 6333:6333 qdrant/qdrant:v1.20.0
```

Optional: run Memgraph to enable graph tools:

```bash
docker run -p 7687:7687 memgraph/memgraph:latest
```

> **Note:** These quickstart containers are ephemeral — data is lost on restart unless you mount volumes. For durable deployments, use persistent storage; see the deployment guide when available.

Index something into the same collection before expecting useful recall:

```bash
export GEMINI_API_KEY=your-key-here
mnemostack index ./notes --provider gemini --collection my-memory --recreate
```

## Running the server

Start the stdio MCP server:

```bash
export GEMINI_API_KEY=your-key-here
mnemostack mcp-serve --provider gemini --collection my-memory
```

Useful flags:

```bash
mnemostack mcp-serve \
  --provider gemini \
  --embedding-model gemini-embedding-001 \
  --collection my-memory \
  --qdrant http://localhost:6333 \
  --llm gemini \
  --llm-model gemini-2.5-flash-lite \
  --bm25-path ./notes \
  --rerank-mode relevant_only \
  --state-path ~/.local/state/mnemostack/server-state.json
```

Enable graph tools by adding Memgraph:

```bash
mnemostack mcp-serve \
  --provider gemini \
  --collection my-memory \
  --memgraph-uri bolt://localhost:7687
```

### Gemini model compatibility

The Gemini examples use `gemini-embedding-001` for a new collection. For an existing collection, keep the embedding model and settings used to build its index.

These examples use `gemini-2.5-flash-lite`, which Google lists separately from `gemini-2.5-flash`. Do not switch to `gemini-3.5-flash-lite` by changing only the model ID. Update the request to use `thinkingLevel` instead of `thinkingBudget` and omit deprecated sampling parameters. See the [Google migration guide](https://aistudio.google.com/docs/whats-new-gemini-3.6#migrate-to-gemini-3-5-flash-lite).

The underlying server also reads these environment variables:

```bash
export MNEMOSTACK_COLLECTION=my-memory
export MNEMOSTACK_EMBEDDING=gemini
export MNEMOSTACK_EMBEDDING_MODEL=gemini-embedding-001
export MNEMOSTACK_LLM=gemini
export MNEMOSTACK_LLM_MODEL=gemini-2.5-flash-lite
export MNEMOSTACK_QDRANT_HOST=http://localhost:6333
export MNEMOSTACK_MEMGRAPH_URI=bolt://localhost:7687
export MNEMOSTACK_GRAPH_TIMEOUT=5.0
export MNEMOSTACK_BM25_PATHS="./notes:./docs"
export MNEMOSTACK_STATE_PATH=~/.local/state/mnemostack/server-state.json
export MNEMOSTACK_RERANK_MODE=relevant_only
```

### Multi-tenant auth (optional)

For a multi-tenant deployment, run the server as one authenticated tenant with `--auth` and a service key:

```bash
mnemostack mcp-serve --auth --api-key "$MNEMOSTACK_API_KEY" --collection my-memory
```

The key (`--api-key` or `MNEMOSTACK_API_KEY`) sets the process tenant and scopes.
The server re-verifies it on every tool call, so revocation takes effect
on the next call. A failed key check blocks the call. Each data and graph tool call
is confined to the key's tenant. Search, answer, graph query, and health
require `read`. The health tool reports point counts for the key's tenant.
`mnemostack_remember`, `mnemostack_invalidate`, `mnemostack_feedback`,
`mnemostack_graph_add_triple`, and `mnemostack_graph_invalidate` require `write`.
Issue keys with `mnemostack keys add --tenant <id> --scopes read,write` and set
per-tenant quotas with `mnemostack quota set`. Auth is off by default.

### Library extension hooks (`build_server`)

Embedding the server from Python (`from mnemostack.mcp import build_server`) exposes two tail-appended hooks, so a downstream deployment never has to monkeypatch module internals:

```python
mcp = build_server(
    collection="my-memory",
    reranker=my_reranker,                # any object with rerank(query, results)
    recall_middleware=my_middleware,     # policy wrapper around the recall flow
)
```

- `reranker=` — a ready instance that takes precedence over the built-in backend. A scoring reranker (e.g. an HTTP cross-encoder behind `ScoringReranker`) works with no generative LLM configured.
- `recall_middleware=` — called as `middleware(recall_flow, recaller, query, limit, **kwargs)` for both `mnemostack_search` and the top-level recall inside `mnemostack_answer` (the answer generator's internal retry sub-recalls are not wrapped); it must return the result list. The real `recall_flow` arrives as the first argument, so the middleware forwards `**kwargs` unchanged (never reproducing the flow's keyword contract) and can implement policies like widened multi-pool retrieval with a single re-rank pass. It runs inside the caller's request: keep it thread-safe and fail-open, like the flow it wraps.

Both hooks are **build-time, operator-supplied code — a trust boundary**, not request-derived input. In particular, under `--auth` the tenant confinement holds only for a middleware that forwards `tenant` and `trace` unchanged into the passed `recall_flow` (as documented above): one that drops them, or queries `recaller` directly instead of calling the flow it was given, bypasses the tenant backstops and the trace scrub. Treat a middleware with the same review rigor as the server configuration itself.

### OpenAI Decisions reranking

For `mnemostack mcp-serve`, set `recall.reranker_backend: decisions` or
`MNEMOSTACK_RERANKER_BACKEND=decisions` and supply `OPENAI_API_KEY` in the
server environment. The default backend is `llm`. The `recall.decisions_model`
setting (or `MNEMOSTACK_DECISIONS_MODEL`) defaults to `gpt-6-luna`.
Python callers can use `build_server(reranker_backend="decisions")` with
optional `decisions_model=` and `arm_depth=` arguments.

Decisions sends the query and the first 2,000 characters of each candidate
to OpenAI. A weak-recall retry and the recall performed by
`mnemostack_answer` each make their own Decisions call when reranking
candidates. OpenAI bills each call at about the price of its input tokens.
Decisions scores up to the arm depth (20 by default, capped at 400) and kept
updated facts in the correct order more often than the LLM reranker on the
update cases measured. If answer quality matters more than cost, consider it
with `recall.arm_depth: 50`. The deployment guide has the measured gain, the
cost and the limits. Search works with `llm.provider: none`.
See [deployment settings](deployment.md#openai-decisions-reranking).

### Existing collection with a custom embedding provider

`mnemostack mcp-serve` includes `gemini`, `ollama`, `huggingface`, and
`openai`. You can switch an existing collection to the built-in `openai`
provider without reindexing if the custom provider met all of these conditions.

- It reported the name `openai:text-embedding-3-small` and dimension 1536.
- It sent the text unchanged to `text-embedding-3-small`, with no prefixes
  and no `dimensions` parameter.
- It stored the vectors exactly as the OpenAI API returned them, with no
  normalisation, centering or other post-processing in `embed` or
  `embed_batch`. The embedding-space check cannot detect such changes.
- It used the inherited `embed_document`, `embed_documents`, `embed_query`,
  and `embed_queries` methods and added no fingerprint extras.

Before switching the MCP client, review the old provider against these
conditions, set `OPENAI_API_KEY`, and run
`mnemostack search "<query for a known record>" --provider openai --embedding-model text-embedding-3-small --collection <collection> --json`
with your existing collection settings. Use a query that matches the known
record and verify that the record ranks at or near the top of the JSON
results and that its `sources` array includes `"vector"`. That entry shows
only that vector search ran with the new provider. A zero exit code alone is
insufficient. For example, a rejected API key can cause the search to skip
vector retrieval and still return lexical matches.

This check writes no collection data. It samples up to 16 stored points. If
any sampled point has a different embedding-space fingerprint, the command
prints an error and exits with code 2. A missing collection also produces an
error and exit code 2, with no collection created. Points outside the
sample can still have a different fingerprint. If the points carry no
fingerprint because an older mnemostack indexed them, the check cannot
verify their embedding space. You must know
which provider and model built those vectors before switching. After verifying
compatibility, run `mnemostack mcp-serve --provider openai --embedding-model text-embedding-3-small`
with the same collection settings.

For other custom providers, use a small launcher to register the provider,
build the server, and run it. The server exposes the native tools and schemas.

```python
# mnemostack_mcp.py
from mnemostack.embeddings import EmbeddingProvider, register_provider
from mnemostack.mcp import build_server


class MyProvider(EmbeddingProvider):
    def __init__(self, model: str | None = None):  # `model` arrives when embedding_model is set
        self.model = model or "my-model"

    @property
    def name(self) -> str:
        return "my-provider"

    @property
    def dimension(self) -> int:
        return 512  # the dimension of the existing collection

    def embed(self, text: str) -> list[float]: ...

    def embed_batch(self, texts: list[str]) -> list[list[float]]: ...


register_provider("my-provider", MyProvider)

mcp = build_server(
    collection="my-memory",              # the existing collection
    embedding_provider="my-provider",    # the name registered above
    qdrant_host="http://localhost:6333",
)

if __name__ == "__main__":
    mcp.run()  # stdio
```

Point the client at the launcher instead of the `mnemostack` command, with the Python of the environment where mnemostack is installed:

```bash
claude mcp add mnemostack -- /path/to/venv/bin/python /path/to/mnemostack_mcp.py
codex mcp add mnemostack -- /path/to/venv/bin/python /path/to/mnemostack_mcp.py
```

- **Registration is process-local.** `register_provider` fills a registry inside one Python process. An MCP server that a client launches is a new process, so the launcher must register the provider itself, even when the HTTP service (`mnemostack serve` or your own wrapper) already runs with the same provider. An unregistered name fails with `Unknown embedding provider`.
- **Use the provider and model that built the collection.** Another model, or another dimension, gives poor recall or dimension errors; see [Embedding provider mismatch](#embedding-provider-mismatch).
- **A collection with its own payload schema** also needs `text_key=`, `timestamp_key=` and `timestamp_format=` in `build_server`, with the values of `recall.*` in the deployment's config.
- **Shared remote access** uses the same launcher with the HTTP transport. Build with `auth_enabled=True, transport="http"` (and `keys_file=` if the keys are not at the default path) and run `mcp.run(transport="http", host="127.0.0.1", port=8001, stateless_http=True, json_response=True)`. The rules of [Authenticated HTTP](#authenticated-http) apply unchanged.

Check the connection from a fresh client session before relying on it:

1. The tool list holds `mnemostack_search` and `mnemostack_remember`.
2. `mnemostack_health` reports the expected collection and a point count above zero.
3. `mnemostack_search` returns a record that you know is in the collection.
4. `mnemostack_remember` stores a test fact with `"stored": 1`.
5. A second, new session finds that fact with `mnemostack_search`.

## Client configuration

### Claude Desktop

Add a server entry to your Claude Desktop MCP config.

macOS path:

```text
~/Library/Application Support/Claude/claude_desktop_config.json
```

Example:

```json
{
  "mcpServers": {
    "mnemostack": {
      "command": "mnemostack",
      "args": [
        "mcp-serve",
        "--provider", "gemini",
        "--collection", "my-memory",
        "--qdrant", "http://localhost:6333"
      ],
      "env": {
        "GEMINI_API_KEY": "your-key-here"
      }
    }
  }
}
```

Restart Claude Desktop after editing the config. Ask Claude to call `mnemostack_health` first.

### Claude Code

Add Mnemostack as a stdio MCP server:

```bash
claude mcp add mnemostack -- \
  mnemostack mcp-serve \
    --provider gemini \
    --collection my-memory \
    --qdrant http://localhost:6333
```

If the provider needs credentials, make sure they are available in the environment that launches Claude Code:

```bash
export GEMINI_API_KEY=your-key-here
claude
```

For a deployment on another host, connect to its [authenticated HTTP](#authenticated-http) endpoint instead of starting a local process:

```bash
claude mcp add --transport http mnemostack https://memory.example.com/mcp \
  --header "Authorization: Bearer $MNEMOSTACK_API_KEY"
```

### Codex

Add Mnemostack as a stdio MCP server:

```bash
codex mcp add mnemostack --env GEMINI_API_KEY=your-key-here -- \
  mnemostack mcp-serve \
    --provider gemini \
    --collection my-memory \
    --qdrant http://localhost:6333
```

The command writes this entry to `~/.codex/config.toml`:

```toml
[mcp_servers.mnemostack]
command = "mnemostack"
args = ["mcp-serve", "--provider", "gemini", "--collection", "my-memory", "--qdrant", "http://localhost:6333"]

[mcp_servers.mnemostack.env]
GEMINI_API_KEY = "your-key-here"
```

For a deployment on another host, use its authenticated HTTP endpoint. Codex reads the service key from the named environment variable:

```bash
codex mcp add mnemostack --url https://memory.example.com/mcp \
  --bearer-token-env-var MNEMOSTACK_API_KEY
```

`codex mcp list` shows the entry. For a custom embedding provider, see [Existing collection with a custom embedding provider](#existing-collection-with-a-custom-embedding-provider).

### Cursor

Add a stdio MCP server in Cursor settings. The exact UI changes between Cursor versions, but the server shape is:

```json
{
  "mcpServers": {
    "mnemostack": {
      "command": "mnemostack",
      "args": [
        "mcp-serve",
        "--provider", "gemini",
        "--collection", "my-memory",
        "--qdrant", "http://localhost:6333"
      ],
      "env": {
        "GEMINI_API_KEY": "your-key-here"
      }
    }
  }
}
```

After saving, reload Cursor and check that `mnemostack_health`, `mnemostack_search`, `mnemostack_answer`, `mnemostack_feedback`, `mnemostack_resolve`, `mnemostack_invalidate`, and `mnemostack_remember` appear in the MCP tools list.

### Other MCP clients

Use stdio transport:

```json
{
  "command": "mnemostack",
  "args": ["mcp-serve", "--provider", "gemini", "--collection", "my-memory"],
  "env": {
    "GEMINI_API_KEY": "your-key-here"
  }
}
```

For clients that do not support per-server `env`, export variables before starting the client process.

## Available tools

Seven base tools are always registered (`health`, `search`, `answer`, `feedback`,
`resolve`, `invalidate`, `remember`). Three graph tools (`graph_query`,
`graph_add_triple`, `graph_invalidate`) appear only when a Memgraph URI is configured.

### `mnemostack_health`

**Purpose:** Check health of mnemostack components: embedding provider, vector store, and optional graph.

**Input parameters:** None.

**Return shape:**

```json
{
  "ok": true,
  "components": {
    "embedding": {
      "ok": true,
      "provider": "gemini",
      "dimension": 768,
      "message": "..."
    },
    "vector": {
      "ok": true,
      "collection": "my-memory",
      "exists": true,
      "points": 1234
    },
    "graph": {
      "ok": true,
      "nodes": 42,
      "edges": 57,
      "message": "..."
    }
  }
}
```

`components.graph` is present only when `MNEMOSTACK_MEMGRAPH_URI`, `MNEMOSTACK_GRAPH_URI`, or `--memgraph-uri` is configured.

On a failed check, a component contains `{"ok": false, "message": "..."}`; on an exception it contains `{"ok": false, "error": "..."}`. Top-level `ok` becomes `false`.

**Example usage scenario:** At the start of an agent session, call `mnemostack_health` to verify that the configured collection exists and that provider credentials are valid.

### `mnemostack_search`

**Purpose:** Hybrid recall over indexed memories. Returns top-K results ranked by reciprocal rank fusion across vector recall, temporal recall, optional BM25, and optional Memgraph, refined by the same configurable ranking pipeline and fail-open reranker the HTTP server uses.

**Input parameters:**

| Name | Type | Default | Description |
| --- | --- | --- | --- |
| `query` | `string` | Required | Natural-language or exact-token query. |
| `limit` | `integer` | `10` | Maximum number of recall hits to return. |
| `include_trace` | `boolean` | `false` | Also return the recall `trace` (per-retriever ranked lists, fused order, the order after each ranking-pipeline stage, post-rerank order). Verbose; debugging only. |
| `filters` | `object` | `null` | Payload filters applied inside every retriever: exact match (`{"tenant": "a"}`) or `gte`/`lte` ranges (`{"timestamp": {"gte": "2026-01-01"}}`). Results never include points outside the filtered scope — a soft isolation mechanism for multi-tenant memory. Note: filters are caller-supplied, **not an authorization boundary**. For a server-enforced tenant boundary, run `mnemostack mcp-serve --auth` instead: the tenant is derived from the service key (not the request), stamped on writes, and enforced on reads — see [api-stability.md](api-stability.md#multi-tenancy--authentication). **Prerequisite:** data indexed with a plain `mnemostack index` (no `--tenant`) carries no `tenant_id`, so under `--auth` it's invisible to recall until you stamp it (`mnemostack tenant-migrate --tenant <t>`) or re-index with `mnemostack index --tenant <t>`. Otherwise inject filters in your proxy. |
| `token_budget` | `integer` | `null` | Hard cap on the total (estimated) text tokens of the returned results: the final ranking is cut to the prefix that fits (never overshot). Unset falls back to the server-wide default (`--token-budget` / `MNEMOSTACK_TOKEN_BUDGET`), if any. |
| `include_invalidated` | `boolean` | `false` | Include facts marked stale. By default, memories with an `invalidated_at` payload marker are hidden from recall. |
| `as_of` | `string` | `null` | Point-in-time recall (ISO-8601): return facts valid at this world-time instant (`valid_from <= as_of < valid_until`), ignoring later invalidation. Reads `valid_from`/`valid_until` on the stored points; each bound is optional — a missing `valid_from` means indefinite past, a missing `valid_until` indefinite future, and a point carrying neither is valid at every instant, so `as_of` cannot exclude it on world-time grounds. `invalidated_at` is NOT an input: `as_of` ignores it by design, so a point-in-time view can be a SUPERSET of the default one — it returns facts that ordinary recall hides as stale. |

**Return shape:**

```json
{
  "ok": true,
  "query": "what did we decide about auth?",
  "count": 2,
  "degraded": [],
  "tokens_estimate": 34,
  "results": [
    {
      "id": "2f6a...",
      "text": "We decided to keep OAuth behind the API gateway...",
      "score": 0.0328,
      "sources": ["vector", "bm25"],
      "annotations": {},
      "payload": {
        "source": "notes/auth.md",
        "offset": 120,
        "timestamp": "2026-04-20T10:15:00Z"
      }
    }
  ]
}
```

Ranking `annotations` contains `flags`, `dampened`, `echo_penalty`, `access_boost`, `freshness`, `ior_penalty`, `curiosity_boosted`, and `q_value` when the corresponding stages act on that result. A payload copy of an annotation is written only when stored metadata has no key of that name; payload copies are deprecated in favour of `annotations`. For stored metadata using any of these eight names, the payload keeps the client value, and client-stored `flags` is no longer appended to.

**The order of `results` is authoritative — do not re-sort by `score`.** Many
stages and fallback paths write that number, on different scales; a rerank then
changes the order without rewriting it, so the scores need not be in the order
the array is. The number is not a similarity, not a confidence, and not
comparable across calls. See
[what `score` is not](api-stability.md#what-score-is-not).

`notes` is the authoritative list of routine signals — stages that did not apply to this query (e.g. `"temporal:no_parse"` on any query without a parseable date); informational, never a fault. `degraded` lists components that actually fell back while serving the call (e.g. `"retriever:bm25:failed"`, `"reranker:fallback"`) — plus, deprecated until the next major, a back-compat duplicate of the routine tags (existing matchers keep working across a minor upgrade). A `degraded` entry absent from `notes` is a real fault. `retriever:temporal:failed` means a temporal lookup failed, even if its fallback returned results. `tokens_estimate` is the estimated total text tokens of the returned results — the value `token_budget` is enforced against (heuristic: ≈4 chars/token for ASCII, ≈2 for non-ASCII scripts; leave margin rather than budgeting to an exact context limit). With `include_trace: true` the response additionally carries a `trace` object.

On failure:

```json
{
  "ok": false,
  "error": "...",
  "query": "what did we decide about auth?"
}
```

**Example usage scenario:** Before editing an old subsystem, search `"what did we decide about auth gateway"` and read the top 3 results before proposing changes.

### `mnemostack_answer`

**Purpose:** Generate a concise factual answer from retrieved memories. It uses hybrid recall, then an LLM layer to synthesize a short answer with confidence and citations.

**Input parameters:**

| Name | Type | Default | Description |
| --- | --- | --- | --- |
| `query` | `string` | Required | Question to answer from memory. |
| `limit` | `integer` | `10` | Number of memories to retrieve before answer synthesis. |
| `filters` | `object` | `null` | Same semantics as in `mnemostack_search`; the answer is generated only from in-scope memories, including the generator's retry sub-recalls. |
| `token_budget` | `integer` | `null` | Hard cap on the total (estimated) text tokens of the memories fed to the answer LLM; same contract as in `mnemostack_search`. Unset falls back to the server-wide default. |
| `include_invalidated` | `boolean` | `false` | Include facts marked stale; same contract as in `mnemostack_search`. |
| `as_of` | `string` | `null` | Point-in-time recall (ISO-8601); same contract as in `mnemostack_search`. |

**Return shape:**

```json
{
  "ok": true,
  "query": "Which database did we pick for graph memory?",
  "answer": "We picked Memgraph, with temporal facts stored as subject-predicate-object triples.",
  "confidence": 0.86,
  "sources": ["architecture-notes.md"],
  "degraded": [],
  "fallback_recommended": false,
  "tokens_estimate": 41,
  "tokens_used": 187,
  "error": null
}
```

`degraded` has the same semantics as in `mnemostack_search`. `tokens_estimate` is the estimated text tokens of the context memories; `tokens_used` is the LLM provider's reported usage for answer generation plus a specificity rewrite when it changes the answer (provider-specific semantics; `null` when the provider reports nothing). The answer tool does not take `include_trace` (use the HTTP `/answer` endpoint when you need the full trace).

If the answer generator cannot produce a reliable answer, `ok` may be `false`, `confidence` may be low, and `fallback_recommended` may be `true`. On exceptions, the tool returns:

```json
{
  "ok": false,
  "error": "...",
  "query": "Which database did we pick for graph memory?"
}
```

**Example usage scenario:** Ask `"What deployment steps did we use last time for the staging agent?"` after a context compaction, then follow the citations if confidence is low.

### `mnemostack_feedback`

**Purpose:** Record explicit feedback into the configured state store for Q-learning weights and inhibition-of-return tracking. Since 0.5.0 `mnemostack_search` runs the configurable pipeline against the same state store (hub dampening is SDK-only with non-empty `hub_degrees` and does not run on CLI, HTTP or MCP paths), so recorded feedback influences subsequent search ranking in the same deployment (Q-learning weights, inhibition-of-return).

**Input parameters:**

| Name | Type | Default | Description |
| --- | --- | --- | --- |
| `hit_id` | `string` | Required | Result id from `mnemostack_search` or a cited source id. |
| `signal` | `string` | Required | One of `useful`, `irrelevant`, or `clicked`. |
| `query` | nullable `string` | `null` | Original query. Used to infer query type when `query_type` is not supplied. |
| `query_type` | nullable `string` | `null` | Explicit query type override, such as `general`, `exact_token`, `person`, or `temporal`. |
| `source` | nullable `string` | `null` | Single retriever/source label to update. |
| `sources` | nullable `string[]` | `null` | Multiple retriever/source labels, usually copied from a search result's `sources`. |
| `reward` | nullable `number` | `null` | Optional override in `[0.0, 1.0]`. Defaults: `useful=1.0`, `clicked=0.7`, `irrelevant=0.0`. |

Use `sources` when copying labels from a `mnemostack_search` result. Use `source` only when you want to update one explicit retriever label.

**Return shape:**

```json
{
  "ok": true,
  "hit_id": "2f6a...",
  "signal": "useful",
  "reward": 1.0,
  "query_type": "general",
  "ior_recorded": false,
  "q_learning_updates": 2
}
```

Validation failures return structured errors:

```json
{
  "ok": false,
  "error": "signal must be one of: useful, irrelevant, clicked"
}
```

**Example usage scenario:** After the agent uses a result from `mnemostack_search`, call feedback with the hit id, `signal: "useful"`, the original query, and the result's `sources` array; subsequent searches in the same deployment pick the signal up through the stateful pipeline stages.

### `mnemostack_invalidate`

**Purpose:** Mark memories stale by id, non-destructively. A write tool (parallel to `mnemostack_graph_add_triple`): it sets an `invalidated_at` marker (and optionally `valid_until`) on each point's payload without deleting or re-embedding it. Invalidated facts drop out of default recall but stay reachable via `include_invalidated` / `as_of`.

**Input parameters:**

| Name | Type | Default | Description |
| --- | --- | --- | --- |
| `ids` | `array<string\|integer>` | Required | Point id(s) to mark stale — UUIDs or unsigned 64-bit integers, max 256 per call; ASCII digit-only strings are matched as integer ids. |
| `valid_until` | `string` | `null` | World-time the fact stopped being true (ISO-8601); optional, separate from the system-time invalidation stamp. Another ISO-8601 value replaces the stored expiry; `null` preserves it. Clearing it is unsupported. |
| `invalidated_at` | `string` | `null` | System-time stamp (ISO-8601); default: now (UTC). |
| `index_root` | `string` | `null` | Owner guard: when set, points owned by a different `index_root` are skipped, so one root cannot invalidate another's chunks in a shared collection. Points carrying no `index_root` tag (legacy / library-ingested) are not protected by the guard. |

Callers can set `invalidated_at`, for example to preserve original dates during
an import, so the value cannot prove when the retraction happened.

**Return shape:**

```json
{
  "ok": true,
  "requested": 2,
  "invalidated": 2
}
```

`invalidated` is the number of points actually updated — ids that do not exist, belong to another tenant, or fail the `index_root` owner guard are skipped indistinguishably (the count is not an existence oracle), so it may be less than `requested`. Every failure carries `error_kind` (`invalid_argument` for contract violations — non-ISO timestamps, malformed ids, over-cap lists — `unauthorized` for key/scope failures, `error` otherwise), matching `mnemostack_remember`. The same contract is served over HTTP as `POST /invalidate`.

**Example usage scenario:** When the agent learns a stored fact is superseded (a preference changed, a project moved), call `mnemostack_invalidate` with the stale result's id; later searches stop returning it, but an `as_of` query can still reconstruct what was believed before.

### `mnemostack_remember`

**Purpose.** Store a memory for the caller's tenant. The server embeds new
text. Requires the `write` scope under auth.

**Input parameters:**

| Name | Type | Default | Description |
| --- | --- | --- | --- |
| `text` | `string` | Required | The memory content. Plain items are capped at 32,768 characters; longer documents need `chunk`. |
| `source` | `string` | `""` | Logical origin (e.g. `chat/2026-08-19`); part of the deterministic id. Required when `chunk` is true. |
| `offset` | `integer` | `0` | Position within `source` for multi-part documents. |
| `timestamp` | `string` | `null` | Event time of the content (ISO-8601); drives temporal recall. |
| `tags` | nullable `array<string>` | `null` | Optional tags stored in the payload. |
| `metadata` | nullable `object` | `null` | Free payload fields, filterable at recall. Server-reserved keys (underscore-prefixed, structural ones like `tenant_id`/`source`, `tags`/`timestamp` — use their dedicated parameters — and the lifecycle marker `invalidated_at`, settable only through `mnemostack_invalidate`) are rejected. `valid_from`/`valid_until` are allowed but must be ISO-8601 (`current` allowed for `valid_until`); numbers must fit signed 64-bit integers and be finite; nesting depth is capped. |
| `chunk` | `boolean` | `false` | Split a long document server-side into the fixed windows `mnemostack index` uses at its default `--chunk-size` (identical chunk ids under default settings in unscoped deployments; tenant-scoped ids are tenant-prefixed, so match them with `mnemostack index --tenant <id>`, and a custom chunk size or the markdown indexer differ); the expansion is capped per call. |
| `restore` | `boolean` | `false` | Reactivate matching retracted memories in `keep` mode. Applies to every chunk in the call. |

**Return shape:**

```json
{
  "ok": true,
  "results": [{"id": "…", "status": "stored", "offset": 0, "retraction": null}],
  "stored": 1,
  "duplicates": 0,
  "failed": 0
}
```

Each result's `status` is `stored`, `duplicate` or `failed`. The
`retraction` field is `null` for ordinary writes and duplicates. When a
re-send matches a retracted memory, `ingest.on_retracted`
(`MNEMOSTACK_ON_RETRACTED`) decides what happens.

- `reactivate` is the default. It clears `invalidated_at` and reports
  `stored` with `retraction: "reactivated"`. The server keeps the vector,
  metadata and `valid_until`. It saves the latest removed retraction time
  as `_last_invalidated_at` and the UTC ISO-8601 reactivation time as
  `_reactivated_at`.
- `keep` leaves the memory hidden from ordinary recall and reports
  `duplicate` with `retraction: "kept"`. Use `restore: true` to reactivate it.

An `as_of` query at or after the saved `valid_until` still excludes the
memory. Invalidation can set a different end time, and a null end time in
that call preserves the saved value.

Matching uses the same tenant, source, offset and text. A different source
or offset, or reworded text, creates a new memory. The setting applies only
to HTTP and MCP writes. File indexing and SDK writes use their own behavior.

`tenant-migrate` keeps the old memory ids, so a write for the new tenant
does not recognise the memories it moved, even in `keep` mode. Sending one
again stores a new, visible memory. `restore: true` also creates a copy and
does not reactivate the old memory.

Tool failures return `ok: false`, `error` and an `error_kind` of
`invalid_argument`, `unauthorized`, `quota_exceeded`, `embedding_space`,
`embedding_failed`, `ingest_policy` or `error`. Invalid arguments rejected
by the MCP schema surface as protocol validation errors.

The tenant's storage quota is enforced before any write — the tool reads the quota store configured via `mcp-serve --quotas-file` / `MNEMOSTACK_QUOTAS_FILE` / `build_server(quotas_file=…)`. **Point it at the same file `serve --quotas-file` uses**: a deployment with quotas at a non-default path that starts `mcp-serve` without this setting gets HTTP writes capped but MCP writes unbounded.

With `ingest.remote_window_size` above 1 the response also carries `windows` (`created`, `removed`, `ambiguous_offsets`, `skipped_sources`, `blocked_by_secret_policy`, `complete`, `reason`): the service builds sliding-window chunks over the stored neighbours of the memory, which needs a distinct, increasing `offset` per message of one `source`. `mnemostack_invalidate` deletes the windows that hold a retracted memory. See [remote-windows.md](remote-windows.md).

**Example usage scenario:** The user states a durable fact ("we deploy Fridays at 15:00") — call `mnemostack_remember` with the fact and a `source` like `chat/<date>`; a later `mnemostack_search` for "deploy schedule" returns it. To retract, use `mnemostack_invalidate` with the stored id.

### `mnemostack_graph_query`

**Availability:** Only registered when Memgraph is configured with `--memgraph-uri`, `MNEMOSTACK_MEMGRAPH_URI`, or `MNEMOSTACK_GRAPH_URI`.

**Purpose:** Query the knowledge graph with optional subject-predicate-object filters and point-in-time validity.

**Tenancy:** scoped to the caller's tenant under auth, else to the configured tenant. With neither, a query over a graph holding several tenants is refused (`ok: false`) unless `MNEMOSTACK_ALLOW_CROSS_TENANT` is set. This catches misconfiguration and is not a security boundary: a graph that cannot answer the tenant probe is not refused on that account, and a probe's answer is re-checked after a minute but kept while the graph cannot answer. For untrusted clients run with `--auth`: with auth off, a configured tenant confines the server to one tenant but is not access control (with auth on, the key decides the tenant).

**Input parameters:**

| Name | Type | Default | Description |
| --- | --- | --- | --- |
| `subject` | nullable `string` | `null` | Optional subject filter. |
| `predicate` | nullable `string` | `null` | Optional predicate filter. |
| `obj` | nullable `string` | `null` | Optional object filter. |
| `as_of` | nullable `string` | `null` | Optional ISO date. Returns only facts valid at that date. |
| `limit` | `integer` | `50` | Maximum number of triples to return. |

**Return shape:**

```json
{
  "ok": true,
  "count": 1,
  "triples": [
    {
      "subject": "alice",
      "predicate": "works_on",
      "obj": "mnemostack",
      "valid_from": "2026-04-01",
      "valid_until": null
    }
  ]
}
```

On failure:

```json
{
  "ok": false,
  "error": "..."
}
```

**Example usage scenario:** Query `subject: "alice", predicate: "works_on", as_of: "2026-05-01"` to find what Alice was working on at a specific date.

### `mnemostack_graph_add_triple`

**Availability:** Only registered when Memgraph is configured with `--memgraph-uri`, `MNEMOSTACK_MEMGRAPH_URI`, or `MNEMOSTACK_GRAPH_URI`.

**Purpose:** Add a temporal fact `(subject, predicate, object)` to the graph. Nodes are created on demand.

**Input parameters:**

| Name | Type | Default | Description |
| --- | --- | --- | --- |
| `subject` | `string` | Required | Subject node, such as a person, project, or service. |
| `predicate` | `string` | Required | Relationship identifier: a letter (any script) followed by letters, decimal digits, or underscores, max 512 chars. The store uppercases relationship types, so case variants merge into one relation; punctuation/space variants (`works-at`, `works at`), leading digits, and number-like characters that are not decimal digits (`²`, `Ⅳ`, `①`) are rejected. Examples: `works_on`, `owns`, `depends_on`, `prefers`. |
| `obj` | `string` | Required | Object node or value. |
| `valid_from` | nullable `string` | `null` | Optional ISO date when the fact starts being valid. |
| `valid_until` | nullable `string` | `null` | Optional ISO date when the fact stops being valid. |
| `memory_id` | nullable `string\|integer` | `null` | UUID or unsigned 64-bit point ID of an existing memory in the caller's tenant. The graph stores it on the fact as a canonical string. |
| `restore` | `boolean` | `false` | Allow writing over a closed fact in `keep` mode. |

**Return shape:**

```json
{
  "ok": true,
  "subject": "alice",
  "predicate": "works_on",
  "obj": "mnemostack",
  "kept_closed": false
}
```

In `keep` mode, `kept_closed` is true when a matching fact with an end time
is preserved. The graph cannot tell a planned end from a retraction, so
changing or clearing that end time requires `restore: true`. The tool matches
nodes with the `Entity` label. If either node on a closed fact lacks that
label, writing the triple creates a separate fact.

On failure:

```json
{
  "ok": false,
  "error": "...",
  "error_kind": "invalid_argument"
}
```

Every failure carries `error_kind` (`invalid_argument` for contract violations — including the predicate shape and inverted validity intervals — `unauthorized` for key/scope failures, `ingest_policy` for content rejected by the ingest policy, `error` otherwise), matching `mnemostack_remember`.

A malformed, unknown, or foreign-tenant `memory_id` returns `invalid_argument`
with `status_code: 422` in the tool result.

**Example usage scenario:** When a project handoff happens, write `subject: "alice", predicate: "owns", obj: "billing-api", valid_from: "2026-05-11"` so future temporal graph queries can recover ownership.

### `mnemostack_graph_invalidate`

Retract one triple in the caller's tenant. The tool requires a configured graph
and the `write` scope. Pass `subject`, `predicate`, and `obj` as strings, using
the same rules as `mnemostack_graph_add_triple`. The optional `valid_until`
is an ISO-8601 end time and defaults to now in UTC.

The tool closes only open facts and returns `{"ok": true, "closed": n}`.
An open fact has no end time or uses the `current` marker. A fact with an end
time counts as zero, even if that time is in the future. Missing facts and
facts in other tenants also count as zero.

Retraction matches facts regardless of node labels. Adding a triple over HTTP
or MCP uses `Entity` nodes. If either node on the closed fact has a different
label in place of `Entity`, adding the triple again creates a separate fact
and the original stays closed.

You can set an end time before the fact's `valid_from`. The fact then matches
no `as_of` time.

Failures return `ok: false` and an `error_kind` of `invalid_argument`,
`unauthorized`, or `error`. Over HTTP, use `POST /triples/invalidate` with
`object` in place of `obj`. The HTTP response contains only `closed`.

## Recommended agent instructions

Add a short instruction block to agents that can use the MCP tools:

```text
You have access to Mnemostack durable memory.

Use mnemostack_search when the answer may depend on prior sessions, project decisions,
user preferences, exact identifiers, incidents, or anything not present in the current
context. Use mnemostack_answer for concise factual answers grounded in memory. Prefer
mnemostack_search when you need to inspect raw sources or exact wording.

After using a memory result, call mnemostack_feedback to record usefulness signals for observability and for deployments that apply stateful recall stages:
- signal="useful" when a result helped the final answer or action
- signal="irrelevant" when a result looked related but was not useful
- signal="clicked" when you inspect a result and want to record exposure

Do not invent memories. If recall is empty or confidence is low, say so and ask a
focused follow-up or proceed from current context only.
```

If graph tools are available, add:

```text
Use mnemostack_graph_query for relationship or point-in-time questions, such as who
owned a service on a date. Use mnemostack_graph_add_triple only for explicit facts
from the user, project docs, or tool output; do not write inferred facts as truth.
Use mnemostack_graph_invalidate to close a superseded graph fact.
```

## Common workflows

### Project recall

1. Search the project name plus the decision or component.
2. Read the top hits.
3. Use feedback on the hit that informed the answer.

Example:

```json
{
  "query": "mnemostack auth gateway decision",
  "limit": 5
}
```

### Compaction recovery

After an agent context compaction or restart, ask broad orientation questions first:

```json
{
  "query": "current status blockers and next steps for billing-api migration",
  "limit": 10
}
```

Then narrow to exact decisions:

```json
{
  "query": "billing-api migration final database choice",
  "limit": 5
}
```

### Personal preferences lookup

Use `mnemostack_search` before making style, tooling, communication, or workflow assumptions:

```json
{
  "query": "user preference for PR review style and commit messages",
  "limit": 5
}
```

### Exact-token lookup: IPs, IDs, error strings

Use the exact token in the query. If BM25 paths are configured, exact-token retrieval can rescue strings that embeddings may blur.

```json
{
  "query": "10.42.7.19 ECONNRESET invoice-worker",
  "limit": 10
}
```

### Temporal questions

Ask with explicit dates when possible:

```json
{
  "query": "who owned billing-api on 2026-04-15",
  "limit": 10
}
```

If graph tools are enabled, query the graph directly:

```json
{
  "subject": "billing-api",
  "predicate": "owned_by",
  "as_of": "2026-04-15",
  "limit": 10
}
```

### Feedback after useful or irrelevant recall

Useful result:

```json
{
  "hit_id": "2f6a...",
  "signal": "useful",
  "query": "what did we decide about auth",
  "sources": ["vector", "bm25"]
}
```

Irrelevant result:

```json
{
  "hit_id": "9b18...",
  "signal": "irrelevant",
  "query": "what did we decide about auth",
  "sources": ["vector"]
}
```

Clicked/read result:

```json
{
  "hit_id": "2f6a...",
  "signal": "clicked",
  "query": "what did we decide about auth",
  "sources": ["vector", "bm25"]
}
```

## Environment variables

These are the MCP-relevant environment variables read by `mnemostack mcp-serve` / `mnemostack.mcp.server`.

| Variable | Default | Description |
| --- | --- | --- |
| `MNEMOSTACK_COLLECTION` | `mnemostack` | Qdrant collection name. Alias for `MNEMOSTACK_VECTOR_COLLECTION`. |
| `MNEMOSTACK_EMBEDDING` | `gemini` | Embedding provider. Alias of `MNEMOSTACK_EMBEDDING_PROVIDER` / `MNEMOSTACK_PROVIDER`. |
| `MNEMOSTACK_EMBEDDING_MODEL` | Provider default | Embedding model override. |
| `MNEMOSTACK_LLM` | `gemini` | LLM provider for answer generation. Alias of `MNEMOSTACK_LLM_PROVIDER`. |
| `MNEMOSTACK_LLM_MODEL` | Provider default | LLM model override. |
| `MNEMOSTACK_QDRANT_HOST` | `http://localhost:6333` | Qdrant URL. Alias of `MNEMOSTACK_VECTOR_HOST` / `MNEMOSTACK_QDRANT_URL`. |
| `MNEMOSTACK_MEMGRAPH_URI` | unset | Memgraph Bolt URI. If unset, graph tools are not registered. Alias of `MNEMOSTACK_GRAPH_URI`. |
| `MNEMOSTACK_LLM_HOST` | unset | LLM endpoint. Ollama: defaults to inheriting the embedding Ollama host, so one GPU box serves both; set only for split deployments. `openai` provider: required base URL of the OpenAI-compatible endpoint. |
| `MNEMOSTACK_LLM_API_KEY` | unset | Bearer token for the `openai` LLM provider. Unset or `none` sends no auth header (keyless vLLM / llama.cpp). |
| `MNEMOSTACK_TENANT` | unset | Tenant every recall is scoped to when the call names none. Over a collection holding several tenants, an unscoped recall fails instead of searching all of them. |
| `MNEMOSTACK_ALLOW_CROSS_TENANT` | unset | Deliberately allow tenantless recall over a multi-tenant collection (not a security control). |
| `MNEMOSTACK_QUANTIZATION_RESCORE` | unset | Qdrant quantization search: rescore candidates with the original vectors. Dense queries only; unset = not sent. See [the recipe](recipes.md#quantizing-a-collection-without-losing-recall-quality). |
| `MNEMOSTACK_QUANTIZATION_OVERSAMPLING` | unset | Qdrant quantization search: candidate oversampling factor (finite, >= 1.0). Dense queries only; unset = not sent. |
| `MNEMOSTACK_HNSW_EF` | unset | Positive integer HNSW search depth. Higher values trade search effort for candidate recall, with or without quantization. Dense queries only. |
| `MNEMOSTACK_LLM_TIMEOUT` | provider default | LLM request timeout in seconds. Not inherited from the embedding timeout — generation is a different workload. |
| `MNEMOSTACK_GRAPH_TIMEOUT` | `5.0` | Memgraph operation timeout in seconds. |
| `MNEMOSTACK_BM25_PATHS` | unset | File or directory paths for BM25 exact-token retrieval, separated by `os.pathsep` (`:` on Unix, `;` on Windows). |
| `MNEMOSTACK_RECALL_OVERALL_DEADLINE` | unset | Optional positive finite shared recall budget in seconds (`recall.overall_deadline: null` disables it). Bounds retriever, expansion, vector fallback, reranker and answer LLM waits across retries. Synchronous work already running may finish in the background. |
| `MNEMOSTACK_RERANK_MODE` | `relevant_only` | LLM reranker contract: `relevant_only` returns a relevant subset, `full_reorder` ranks the whole candidate list. |
| `MNEMOSTACK_RERANKER_BACKEND` | `llm` | Set to `decisions` to use the OpenAI Decisions API for reranking. Requires `OPENAI_API_KEY`. |
| `MNEMOSTACK_DECISIONS_MODEL` | `gpt-6-luna` | Model used by the Decisions reranker. |
| `MNEMOSTACK_TOKEN_BUDGET` | unset | Server-wide default token budget for `mnemostack_search` / `mnemostack_answer`; per-call `token_budget` overrides it. |
| `MNEMOSTACK_STATE_PATH` | `$XDG_STATE_HOME/mnemostack/server-state.json` (falling back to `~/.local/state/mnemostack/server-state.json`; a legacy `/tmp` state file is migrated once) | JSON state file for feedback and stateful recall stages. **Note:** only read by the module entrypoint (`python -m mnemostack.mcp.server`); the CLI `mnemostack mcp-serve` uses `--state-path` instead (same default). |

Common provider variables:

| Variable | Used for |
| --- | --- |
| `GEMINI_API_KEY` | Gemini embeddings and Gemini LLM. |
| `OPENAI_API_KEY` | OpenAI embeddings. |
| `OLLAMA_HOST` | Ollama embeddings or LLM, defaulting to `http://localhost:11434` in typical Ollama setups. |

## Troubleshooting

### Tool not visible in agent

- Confirm the client is configured for stdio with `command: "mnemostack"` and `args: ["mcp-serve", ...]`.
- Restart or reload the MCP client after changing config.
- Run the command manually in a terminal. If it exits immediately, fix the printed error first.
- Make sure you installed the MCP extra: `pip install 'mnemostack[mcp]'`.

### Missing API key

Symptoms: `mnemostack_health` reports `components.embedding.ok=false`, or `mnemostack_answer` returns an LLM/provider error.

Fix: export the provider key in the same environment that launches the MCP client:

```bash
export GEMINI_API_KEY=your-key-here
```

For desktop apps, put the key in the server `env` block if the client supports it.

### Qdrant unreachable

Symptoms: `components.vector.ok=false`, connection refused, timeout, or DNS errors.

Fix:

```bash
# tag rule: match your installed qdrant-client - same major, minor within 1
docker run -p 6333:6333 qdrant/qdrant:v1.20.0
mnemostack health --provider gemini --collection my-memory --qdrant http://localhost:6333
```

If Qdrant runs remotely, set `--qdrant`, `MNEMOSTACK_QDRANT_HOST`, or `MNEMOSTACK_QDRANT_URL` to the reachable URL.

### Wrong collection

Symptoms: health is green, but `points` is `0` or search returns unrelated memories.

Fix: use the same collection name for indexing and MCP serving:

```bash
mnemostack index ./notes --provider gemini --collection my-memory --recreate
mnemostack mcp-serve --provider gemini --collection my-memory
```

Call `mnemostack_health` and check `components.vector.collection` and `components.vector.points`.

### Embedding provider mismatch

Symptoms: search quality is poor, or Qdrant errors mention vector dimensions.

Cause: the collection was indexed with one embedding provider/model and served with another provider/model with a different dimension.

Fix: serve with the same provider/model used for indexing, or recreate the collection:

```bash
mnemostack index ./notes \
  --provider gemini \
  --embedding-model gemini-embedding-001 \
  --collection my-memory \
  --recreate

mnemostack mcp-serve \
  --provider gemini \
  --embedding-model gemini-embedding-001 \
  --collection my-memory
```

### Graph tools not appearing: Memgraph not configured

`mnemostack_graph_query`, `mnemostack_graph_add_triple`, and
`mnemostack_graph_invalidate` are registered only when a Memgraph URI is configured
at server startup.

Fix:

```bash
docker run -p 7687:7687 memgraph/memgraph:latest
mnemostack mcp-serve \
  --provider gemini \
  --collection my-memory \
  --memgraph-uri bolt://localhost:7687
```

Then restart the MCP client. If the tools still do not appear, call `mnemostack_health` and check `components.graph`.

### Search finds memories, but answer is poor

Symptoms: `mnemostack_search` returns relevant memories, but `mnemostack_answer` gives a weak answer, low confidence, missing citations, or says it cannot answer.

Cause: retrieval is working; the issue is above retrieval — answer synthesis, LLM provider behavior, prompt fit, reranking, context budget, or confidence policy.

Fix:

- Inspect the raw `mnemostack_search` results first to confirm retrieval quality.
- Increase `limit` for `mnemostack_answer` to give the LLM more context.
- Check that `MNEMOSTACK_LLM`, `--llm`, and provider credentials are correctly configured.
- Try a more specific query.
- If the raw memories are correct, prefer using `mnemostack_search` results directly in the agent prompt instead of treating this as an indexing problem.

### Search returns empty after indexing

Symptoms: indexing succeeds and `mnemostack_health` shows `points > 0`, but `mnemostack_search` returns no useful hits.

Check:

- Use the same `--collection` for indexing and MCP serving.
- Use the same `--provider` and `--embedding-model` for indexing and querying. Mismatched embedding models produce incompatible vectors.
- Make sure `--qdrant`, `MNEMOSTACK_QDRANT_HOST`, or `MNEMOSTACK_QDRANT_URL` points to the same Qdrant instance used during indexing.
- Try a broader query.
- Configure `--bm25-path` / `MNEMOSTACK_BM25_PATHS` if you rely on exact-token lookup for IDs, IPs, filenames, or error strings.
