# Deployment Guide

## Overview

This guide covers running Mnemostack in production with durable storage.

The main production rule is simple: durable memory must be actually durable. Do not run Qdrant or Memgraph as throwaway containers without persistent volumes. Do not expose the HTTP API without authentication. Do not change embedding models on an existing collection without a migration plan.

Mnemostack can run as either:

- an **MCP server** using stdio for local integrations or authenticated Streamable HTTP for shared remote access; or
- an **HTTP server** for applications and services that call `/recall`, `/answer`, `/memories` (remote write: server-side embedding, tenant-stamped; `DELETE /memories` = hard delete for erasure requests), `/invalidate` (non-destructive retraction), `GET /memories` (reconciliation listing), `/triples` (graph write), `POST /triples/invalidate` (graph fact retraction), `/feedback`, `/health` (plus `/healthz` / `/readyz` / `/status` probes), and `/metrics`.

Both modes use the same backing stores:

- **Qdrant** stores vector memory and payloads.
- **Memgraph** optionally stores temporal graph facts.
- **BM25** optionally indexes a file-based corpus for exact-token retrieval.
- **FileStateStore** stores recall feedback and stateful pipeline data in a JSON file.

## Recommended architecture

```text
             +------------------+
             |      Agent       |
             | Claude / app /   |
             | service runtime  |
             +---------+--------+
                       |
          MCP stdio or HTTP API
                       |
             +---------v--------+
             |   Mnemostack     |
             | MCP or HTTP      |
             | recall service   |
             +----+--------+----+
                  |        |
        vector +  |        | graph facts
        payloads  |        | optional
                  |        |
        +---------v--+  +--v----------+
        |  Qdrant    |  |  Memgraph   |
        | persistent |  | persistent  |
        | volume     |  | volume      |
        +------------+  +-------------+
                  |
                  | optional exact-token corpus
                  v
        +----------------+
        | BM25 files     |
        | mounted read   |
        +----------------+
```

Recommended production shape:

1. Run Qdrant with a persistent volume or managed disk.
2. Run Memgraph only if you need graph-backed memory or MCP graph tools.
3. Run Mnemostack as a small stateless service, except for the configured state file.
4. Put a reverse proxy with authentication in front of the HTTP server.
5. Keep the embedding provider and embedding model pinned for each collection.

For MCP-only local use, the MCP server uses stdio and should not be exposed on the network. Qdrant and Memgraph still need durable storage if the memory matters.

## Production Docker Compose

The compose file below runs:

- Qdrant with a persistent named volume.
- Memgraph with a persistent named volume.
- Mnemostack HTTP server on an internal Docker network.
- A mounted state directory for `FileStateStore`.
- A mounted read-only corpus directory for BM25.

Save as `docker-compose.yml` and keep secrets in `.env` or your deployment secret manager.

```yaml
services:
  qdrant:
    image: qdrant/qdrant:v1.20.0  # match your qdrant-client: same major, minor within 1
    restart: unless-stopped
    volumes:
      - qdrant_storage:/qdrant/storage
    environment:
      QDRANT__LOG_LEVEL: INFO
      # Prefer enabling Qdrant API keys when your Mnemostack deployment can
      # pass the key to Qdrant, or when a private proxy injects it.
      # Current Mnemostack CLI/server flags configure the Qdrant URL, not an
      # api_key parameter, so do not enable this line unless your deployment
      # has that wiring in place.
      # QDRANT__SERVICE__API_KEY: ${QDRANT_API_KEY:?set QDRANT_API_KEY}
    networks:
      - mnemostack
    # Healthcheck omitted from this example; the official qdrant/qdrant image
    # may not include bash or timeout. Use restart: unless-stopped instead.

  memgraph:
    # Pin this to a tested Memgraph version in production; avoid floating `latest`.
    image: memgraph/memgraph:latest
    restart: unless-stopped
    volumes:
      - memgraph_data:/var/lib/memgraph
    command:
      - "--bolt-server-name-for-init=Neo4j/5.11.0"
    networks:
      - mnemostack
    # Expose Bolt only to trusted networks if external tools need it.
    # ports:
    #   - "127.0.0.1:7687:7687"

  mnemostack:
    build:
      context: .
      dockerfile: Dockerfile
    restart: unless-stopped
    depends_on:
      - qdrant
      - memgraph
    environment:
      GEMINI_API_KEY: ${GEMINI_API_KEY:?set GEMINI_API_KEY}
      # CLI flags in `command` below take precedence over env vars.
      # Env vars listed here for visibility; remove duplicates if you prefer.
    volumes:
      - ./corpus:/data/corpus:ro
      - mnemostack_state:/var/lib/mnemostack
    networks:
      - mnemostack
      - edge
    expose:
      - "8000"
    command:
      - serve
      - --host
      - 0.0.0.0
      - --port
      - "8000"
      - --provider
      - gemini
      - --embedding-model
      - gemini-embedding-001
      - --llm
      - gemini
      - --llm-model
      - gemini-2.5-flash-lite
      - --collection
      - production-memory
      - --qdrant
      - http://qdrant:6333
      - --memgraph-uri
      - bolt://memgraph:7687
      - --bm25-path
      - /data/corpus
      - --state-path
      - /var/lib/mnemostack/state.json

  # Example reverse proxy. Configure TLS and real auth before exposing this.
  caddy:
    image: caddy:2
    restart: unless-stopped
    depends_on:
      - mnemostack
    ports:
      - "443:443"
    volumes:
      - ./Caddyfile:/etc/caddy/Caddyfile:ro
      - caddy_data:/data
      - caddy_config:/config
    networks:
      - edge

volumes:
  qdrant_storage:
  memgraph_data:
  mnemostack_state:
  caddy_data:
  caddy_config:

networks:
  mnemostack:
    internal: true
  edge:
```

Example `.env`:

```bash
GEMINI_API_KEY=...
# Required only if you enable Qdrant API-key authentication.
QDRANT_API_KEY=change-me-to-a-long-random-value
```

Example `Caddyfile` with basic auth:

```caddyfile
memory.example.com {
  encode zstd gzip

  basicauth /* {
    ops-user $2a$14$REPLACE_WITH_CADDY_HASH_PASSWORD
  }

  reverse_proxy mnemostack:8000
}
```

Generate a Caddy password hash with:

```bash
docker run --rm caddy:2 caddy hash-password --plaintext 'your-long-password'
```

`depends_on` controls startup order, not readiness. Keep `restart: unless-stopped`; if Qdrant or Memgraph is still starting, Mnemostack health checks may fail briefly until dependencies become reachable.

If you do not need graph memory, remove the `memgraph` service and explicitly disable graph: pass `--memgraph-uri ""`, or set an empty `MNEMOSTACK_GRAPH_URI=` / `MNEMOSTACK_MEMGRAPH_URI=` where you configure by environment. **Important:** the `mnemostack serve` CLI defaults `--memgraph-uri` to `bolt://localhost:7687` when omitted, so simply removing the flag does **not** disable graph. An unreachable graph is fail-soft with a cooldown — one warning and at most one Bolt attempt per minute for each of the two recall-path graph components, not one per request; health endpoints keep their live bounded probes — but explicit off is still cleaner. The `mnemostack mcp-serve` entrypoint reads from config where the default is `None` (disabled), so omitting is safe there. Verify with `/health` after startup.

## Persistence model

### Qdrant

Qdrant is the primary durable store for vector memory. It stores embeddings, IDs, text payloads, source metadata, and collection state.

In Docker, persist:

```yaml
volumes:
  - qdrant_storage:/qdrant/storage
```

If this volume is missing, removed, or mounted to the wrong path, the collection will disappear after container recreation. A common symptom is:

```text
collection exists=false, points=0
```

Use one collection per memory namespace. This example creates an index with `gemini-embedding-001`. For an existing collection, use the same embedding model and settings for indexing and recall. See the [MCP Gemini notes](mcp.md#gemini-model-compatibility) before changing the generation model.

```bash
mnemostack index ./corpus \
  --provider gemini \
  --embedding-model gemini-embedding-001 \
  --collection production-memory \
  --qdrant http://localhost:6333
```

### Memgraph

Memgraph is optional. It stores temporal graph facts for graph recall and MCP graph tools.

Each item in `POST /triples` may include a `memory_id` alongside `subject`,
`predicate`, `object`, and the optional validity bounds. Supply a UUID or an
unsigned 64-bit point ID (an integer or a digit-only string). The memory must
exist in the caller's tenant. The endpoint stores the canonical ID on the fact
and returns HTTP 422 before writing the batch if any reference is malformed,
unknown, or owned by another tenant.

Use `POST /triples/invalidate` or `mnemostack_graph_invalidate` to retract one
triple in the caller's tenant. An open fact has no end time or uses the
`current` marker. Retraction closes only open facts. A fact with an end time
counts as zero, even if that time is in the future.

Retraction matches facts regardless of node labels. Adding a triple over HTTP
or MCP uses `Entity` nodes. If either node on the closed fact has a different
label in place of `Entity`, adding the triple again creates a separate fact
and the original stays closed.

You can set an end time before the fact's `valid_from`. The fact then matches
no `as_of` time.

Persist:

```yaml
volumes:
  - memgraph_data:/var/lib/memgraph
```

If Memgraph is down, Mnemostack can still recall from Qdrant and BM25. Graph-backed results and graph tools will fail or degrade until Memgraph returns.

### State store

The recall pipeline can use `FileStateStore(path)` for Q-learning weights, inhibition-of-return history, and other stateful recall data. For the HTTP server, pass:

```bash
--state-path /var/lib/mnemostack/state.json
```

Persist the parent directory:

```yaml
volumes:
  - mnemostack_state:/var/lib/mnemostack
```

The state file is small JSON. It is not the memory corpus. Losing it resets learned feedback and stateful ranking behavior, but does not delete indexed memories from Qdrant.

Since 0.5.0 the default state location is `$XDG_STATE_HOME/mnemostack/server-state.json` (falling back to `~/.local/state/...`; a legacy `/tmp` state file is migrated once, atomically), and `FileStateStore` takes a cross-process `flock` around reads and writes — CLI, HTTP and MCP processes on the same host can safely share one state file on a local POSIX filesystem. The caveat that remains: do not share the state file over a network filesystem (NFS and friends — advisory locks are unreliable there) and do not rely on `flock` on non-POSIX platforms. For those cases use one writer, disable stateful writes, or implement a custom `StateStore` backed by Redis or your database.

### BM25 corpus

BM25 is file-based. Mnemostack builds BM25 docs from configured paths:

```bash
--bm25-path /data/corpus
```

or:

```bash
export MNEMOSTACK_BM25_PATHS=/data/corpus:/data/extra-notes
```

Mount the corpus read-only in production:

```yaml
volumes:
  - ./corpus:/data/corpus:ro
```

BM25 helps with exact strings: IDs, filenames, error messages, user handles, ticket numbers, and uncommon names. Keep the mounted corpus in sync with what you expect exact-token recall to find.

## Backups and restore

Backups are not optional. If agents depend on memory, memory is production data.

### Qdrant snapshots

The examples below include an `api-key` header. If Qdrant API-key authentication is disabled in your deployment, omit `-H "api-key: $QDRANT_API_KEY"`.

Create a collection snapshot:

```bash
curl -sS -X POST \
  -H "api-key: $QDRANT_API_KEY" \
  http://localhost:6333/collections/production-memory/snapshots | jq
```

List snapshots:

```bash
curl -sS \
  -H "api-key: $QDRANT_API_KEY" \
  http://localhost:6333/collections/production-memory/snapshots | jq
```

Download a snapshot:

```bash
curl -fL \
  -H "api-key: $QDRANT_API_KEY" \
  -o production-memory.snapshot \
  http://localhost:6333/collections/production-memory/snapshots/SNAPSHOT_NAME
```

Restore according to the Qdrant version you run. Test restore on a staging Qdrant before you trust the backup. A backup that has never been restored is only a hope.

Also back up the raw Qdrant volume if your infrastructure supports crash-consistent volume snapshots.

### Memgraph dump/load

For graph data, export a Cypher dump:

```bash
docker compose exec -T memgraph mgconsole --execute "DUMP DATABASE;" > memgraph.dump.cypherl
```

Restore into a clean Memgraph instance:

```bash
docker compose exec -T memgraph mgconsole < memgraph.dump.cypherl
```

Validate after restore:

```bash
docker compose exec -T memgraph mgconsole --execute "MATCH (n) RETURN count(n);"
docker compose exec -T memgraph mgconsole --execute "MATCH ()-[r]->() RETURN count(r);"
```

For large graphs, prefer storage-level snapshots or the backup mechanism recommended for your Memgraph edition and version. Always test restore.

### State store

The state store is a JSON file. Copy it while the service is stopped, or use a filesystem snapshot:

```bash
docker compose stop mnemostack
docker run --rm \
  -v mnemostack_mnemostack_state:/state:ro \
  -v "$PWD/backups:/backup" \
  busybox cp /state/state.json /backup/state-$(date +%F).json
docker compose start mnemostack
```

Restore by copying the JSON file back to the configured `--state-path`.

### Recommended schedule

A practical baseline:

- Qdrant snapshots: hourly for active systems, daily for low-write systems.
- Qdrant volume snapshots: daily.
- Memgraph dump or volume snapshot: daily, or more often if graph writes matter.
- State store copy: daily.
- Retention: 7 daily, 4 weekly, 3 monthly, adjusted for your compliance needs.
- Restore drill: at least once per month.

## Security

### Qdrant API key

Use a Qdrant API key when your deployment can pass the key from Mnemostack to Qdrant, or when a private proxy injects it:

```yaml
environment:
  QDRANT__SERVICE__API_KEY: ${QDRANT_API_KEY:?set QDRANT_API_KEY}
```

Clients must send:

```bash
-H "api-key: $QDRANT_API_KEY"
```

The current public Mnemostack CLI/server flags configure the Qdrant URL (`--qdrant`, `MNEMOSTACK_QDRANT_URL`, `MNEMOSTACK_QDRANT_HOST`) and do not expose a Qdrant `api_key` flag. If you have not added that wiring, keep Qdrant on an internal network instead of turning on Qdrant auth and breaking the service.

Do not expose ports `6333` or `6334` to the public internet.

### Memgraph auth

Keep Memgraph on a private network by default. Only expose Bolt (`7687`) to trusted hosts that need direct graph access.

If your Memgraph edition/version supports authentication, enable it and create a least-privilege user for Mnemostack. Store credentials in your secret manager, not in the compose file. If you run without Memgraph auth, compensate with network isolation: Docker internal networks, firewall rules, and no public port binding.

### HTTP server

`mnemostack serve` does not require authentication **by default** — a single-tenant deployment is meant to sit behind your existing auth layer. For multi-tenant deployments it has a built-in **service-key auth** mode (`--auth`, described below); enable it, or keep the server behind your own auth layer, before exposing it.

By default it binds to `127.0.0.1`. Binding to all interfaces prints a warning:

```bash
mnemostack serve --host 0.0.0.0 --port 8000
```

Only do this behind a reverse proxy with:

- TLS,
- authentication,
- request size limits,
- rate limits,
- access logs.

Treat `/recall`, `/answer`, and `/feedback` as sensitive. They can reveal indexed memory and influence future ranking state.

The `filters` parameter on `/recall` and `/answer` provides data isolation inside the retrievers (no point outside the filtered scope is returned), but it is **caller-supplied — not an authorization boundary**. A client that can reach the endpoint can pass any filter, or none.

For multi-tenant deployments, use the built-in **service-key auth** instead of trusting client filters: start the server with `mnemostack serve --auth`, issue per-tenant keys with `mnemostack keys add --tenant <id> --scopes read,write`, and clients present the key via `Authorization: Bearer <key>` or `X-API-Key`. The **tenant is resolved from the key** (a client can't assert another tenant) and enforced through the vector store's tenant filter plus a post-fusion `filter_by_tenant` backstop, so an authenticated caller only ever sees its own tenant's data. `/recall` and `/answer` require `read`; `/feedback`, `/memories` (both `POST` and `DELETE`), `/invalidate`, `/triples`, and `/triples/invalidate` require `write`; a missing/invalid key is `401`, an insufficient scope `403` (default-deny). Keys are re-verified against the key store on **every request** — with the file keystore, revoking a key (`mnemostack keys revoke`) takes effect on the caller's next call, with no restart or session to wait out; the OpenBao adapter's positive cache instead bounds revocation and other grant changes to `MNEMOSTACK_OPENBAO_CACHE_TTL` (5 seconds by default; see its section below). The lifecycle endpoints are tenant-guarded server-side: `POST /invalidate` marks only the key's tenant's points stale and `DELETE /memories` hard-deletes only points stamped with the key's tenant — foreign or unknown ids are skipped indistinguishably, so response counts are not an existence oracle for other tenants' ids. Both lifecycle endpoints take **exactly one selector**: `ids` (UUIDs or unsigned 64-bit integers, ASCII digit-only strings matched as integer ids, at most 256 per request, duplicates counted once) or `source` — every memory ingested from one document or session, which is the operation a client actually has when a file is rewritten or a session is reset (there is otherwise no way to obtain the id list). A source-scoped call processes a bounded batch and reports `complete: false` when more remain, so the caller repeats the identical request until it reports `true` — an unbounded delete-by-filter would be one request that runs for minutes and cannot be metered. Source matching is re-validated against each point's payload before anything is touched: Qdrant's value match also matches an array payload containing the value, so a chunk whose `source` is `["a.md", "b.md"]` is **not** part of `source: "a.md"`.

Index a corpus **for a tenant** with `mnemostack index --tenant <id>` (the fixed-window indexer, mirroring `index-markdown --tenant`): ids, payload stamps, prune and payload refresh are all scoped, so operator-indexed documents and the same documents written through `/memories` land on the same points instead of two parallel copies. `--recreate` is refused under a tenant (it drops the whole shared collection — prune the tenant's sources instead), and the tenant's storage quota applies: point the run at the same quota store (`--quotas-file` / `MNEMOSTACK_QUOTAS_FILE`) and a run that would push the tenant past `--max-points` is refused before a single embedding call. That check is on the run's **gross** growth, not the net after `--prune`, because the points are written before the prune runs — a tenant sitting at its cap re-indexing an edited corpus needs the cap raised for the run. Pre-existing collections created before this release should also run `mnemostack payload-index source --schema keyword` once — the source-scoped lifecycle endpoints and the listing filter on `source`, and an unindexed filter is a collection scan per call (new collections index it automatically).

`GET /memories?source=…` answers the other half — "what do you hold from this source, and does it still match what I have" — returning `{id, content_hash, timestamp, indexed_at}` per point, ordered by id, paginated with `after` (`limit` up to 500) and gated by the `read` scope. `after` is the last id of the previous page and is validated in the same id domain as the lifecycle selectors (a malformed cursor is a `400`, not an empty page). Like any id cursor, it assumes the store yields a stable order across calls — Qdrant does; a CUSTOM store whose iteration order can change between calls cannot be paginated correctly by any cursor and must not back this endpoint (the source-scoped lifecycle calls are unaffected: each re-selects from the start and passes no cursor). `timestamp` comes back in the deployment's own domain — an ISO string under the default `recall.timestamp_format: iso`, a number under `epoch`/`epoch_ms`. It deliberately returns **no memory text**: the check exists so a client can detect divergence between its own state and the service's, and it must not become a second read channel for memory content with its own scope semantics. `content_hash` is the source snapshot recorded at ingest; points stored before that feature return `null`. All three source-capable endpoints — the listing, `POST /invalidate` and `DELETE /memories` — accept the same `index_root` owner guard, which skips points owned by a different indexing root (a point carrying no `index_root` tag is not protected by it, and is still selected under any guard). `DELETE /memories` carries its bounded id list in a JSON request body; verify that every reverse proxy and ingress on the deployment path preserves DELETE bodies before relying on it for erasure. One scoping note on the serialization contract: the in-process same-tenant write lock covers `POST /memories` against itself — lifecycle calls racing a concurrent re-remember of the same content are best-effort, like cross-worker writers. Graph facts written via `/triples` are separate records (retract them with `POST /triples/invalidate` or `mnemostack_graph_invalidate`), and file-backed BM25 corpora (`bm25_paths`) are operator-owned files outside the erasure surface. Writes are additionally bounded per tenant: the storage quota (`mnemostack quota set --tenant <tenant> --max-points N`) is enforced before any `/memories` write (`507 Insufficient Storage` when exceeded — embedding is paid by the SERVER, so cap every external tenant), and the per-tenant rate limit (`--max-rps`) applies to authenticated data calls (`429`). Client metadata cannot set server-owned payload keys (`tenant_id`, underscore-prefixed structural keys, `tags`/`timestamp` which have dedicated capped fields, the lifecycle marker `invalidated_at` — retraction goes through the invalidate API — and the deployment's configured `recall.text_key`/`timestamp_key`; all rejected with `400`). Metadata `valid_from`/`valid_until` must parse as ISO-8601 (`current` allowed for `valid_until`), numbers must fit signed int64 and be finite, and nesting depth is capped — all rejected with `400` before any embedding cost, and duplicate content re-sent to `/memories` is detected against the store and costs zero embedding calls. If you run `mcp-serve` next to `serve`, give it the same quota store (`mcp-serve --quotas-file` / `MNEMOSTACK_QUOTAS_FILE`) so the MCP remember tool enforces the same caps. Two operational notes: same-tenant writes are serialized within one process, but across multiple workers/processes the storage quota stays a best-effort guardrail (concurrent near-cap writers can land slightly over; the count-before-write contract documented since the quota shipped) and a concurrent duplicate may pay embedding twice while still storing one point. The operator endpoints stay **unauthenticated even under `--auth`** — `/health`, `/healthz`, `/readyz`, `/status`, `/metrics` expose version, dependency reachability, and counters; under `--auth`, `/metrics` shows tenant labels only to an `admin` key; protect them at your proxy (or bind to a trusted interface) if that's sensitive. (Auth is off by default — single-tenant deployments are unaffected.) You can still additionally inject a tenant filter at a reverse proxy for defense-in-depth. Upgrade note: on 0.5.0 and earlier, several retrievers ignored `filters=` entirely — see the Security section of the changelog.

### Re-sending retracted items

Set `ingest.on_retracted: keep` in YAML or `MNEMOSTACK_ON_RETRACTED=keep` in the
environment to preserve retractions when clients re-send data. The default is
`reactivate`. These settings apply only to HTTP and MCP writes. File indexing
and SDK writes use their own behavior.

`POST /memories` and `POST /triples` accept a top-level `restore` boolean. The
MCP tools `mnemostack_remember` and `mnemostack_graph_add_triple` accept the same
parameter. It defaults to `false`. Set it to `true` to use the default
`reactivate` behavior for that call.

Memory results report `retraction` as `null`, `"reactivated"` or `"kept"`.
A kept memory stays hidden from ordinary recall and counts as a duplicate.
A reactivated memory reuses its vector and keeps its `valid_until`. The server
stores only the latest retraction time in `_last_invalidated_at` and records
the reactivation in `_reactivated_at` as a UTC ISO-8601 timestamp. The match
requires the same tenant, source, offset and text. Text from another source or
offset, or reworded text, creates a new memory.

`tenant-migrate` keeps the old memory ids, so a write for the new tenant
does not recognise the memories it moved, even in `keep` mode. Sending one
again stores a new, visible memory. `restore: true` also creates a copy and
does not reactivate the old memory.

Graph write results report `kept_closed: true` when a matching closed fact is
preserved. It still counts as added. The graph cannot tell a planned end from
a retraction, so `keep` protects every end time. Changing or clearing that end
time requires `restore: true`. Writes match nodes with the `Entity` label.
If either node of the closed fact lacks that label, the write creates a
separate fact.

### External key store (OpenBao / Vault-compatible)

By default service keys live in a local hashed-JSON file (`FileKeyStore`). If you
already run a secret store, point verification at it instead — key lifecycle
(rotation, audit, replication across `serve` nodes) then belongs to the store's
own tooling rather than a flat file you replicate by hand:

```bash
export MNEMOSTACK_KEYSTORE=openbao
export MNEMOSTACK_OPENBAO_URL=https://bao.internal:8200
export BAO_TOKEN=...                       # or MNEMOSTACK_OPENBAO_TOKEN, or AppRole:
# export MNEMOSTACK_OPENBAO_ROLE_ID=...    #   MNEMOSTACK_OPENBAO_SECRET_ID=...
mnemostack serve --auth                    # mcp-serve --auth reads the same env
```

Records live in the KV-v2 engine at `<mount>/<path_prefix>/<sha256-of-key>`
(defaults `secret` / `mnemostack/keys`, override with `MNEMOSTACK_OPENBAO_MOUNT`
/ `MNEMOSTACK_OPENBAO_PATH_PREFIX`) with the same shape the file store uses —
the plaintext never reaches the store, only its hash:

```bash
KEY=msk_$(openssl rand -hex 24)            # you mint the key; give it to the client
HASH=$(printf %s "$KEY" | sha256sum | cut -d' ' -f1)
bao kv put secret/mnemostack/keys/$HASH tenant=acme scopes=read,write
bao kv delete secret/mnemostack/keys/$HASH   # revoke
```

Semantics to know before switching:

- **Verify-only.** The adapter only ever *reads* (a read-capable token/AppRole is
  all it needs). `mnemostack keys` and the inspector's Keys panel manage the
  local file store only — under an external backend the panel reports keys as
  externally managed (`501`) and the CLI warns; quotas stay locally manageable.
- **Fail closed.** An unreachable/misconfigured store denies every key (and a
  selected-but-misconfigured backend fails the server at boot). Positive lookups
  are cached briefly (`MNEMOSTACK_OPENBAO_CACHE_TTL`, default 5s) so the MCP
  server's per-tool-call re-verification doesn't pay a network round trip each
  time; the TTL bounds how long **any** grant change (revocation, scope
  downgrade, tenant move) takes effect. Misses are never cached — a just-added
  key works immediately. Only the KV **v2** engine is supported; pointing at a
  v1 mount denies every key, so verify with one `bao kv get` before switching.
  Redirect responses from the store are refused (never followed), so the store
  token can't be re-sent to another host.
- No new dependency: the adapter uses the standard library's HTTP client with
  TLS verification on.

For a single box that doesn't want another daemon, encrypt the key file at rest
instead — see the sops + age recipe in [recipes.md](recipes.md).

### Per-tenant quotas and rate limits

Under `--auth` you can cap each tenant's resource use from a small per-tenant quota store (`mnemostack quota set --tenant <id> …`; JSON file at `MNEMOSTACK_QUOTAS_FILE`, default `~/.config/mnemostack/quotas.json`):

- **Storage** — `--max-points N` caps how many vector points a tenant may store. `mnemostack index-markdown --tenant <id>` resolves the cap from the quota store automatically and refuses a write that would exceed it. The library `Ingestor` enforces a cap only when the application passes it (`Ingestor(tenant=…, max_points=N)`) — a plain `Ingestor(tenant=…)` is **not** auto-capped from the store, so resolve `FileQuotaStore().get(tenant)` yourself in a custom ingest path. The quota store **fails open**: a corrupt/unreadable file logs loudly and imposes no limit rather than blocking ingest, so monitor the log if you rely on it.
- **Request rate** — `--max-rps R` (with an optional `--burst N`) throttles a tenant's requests on the authenticated HTTP surface; over the rate the server returns **`429`** with a `Retry-After` header. The limiter is **per-process** (a token bucket), so with N workers the effective ceiling is N×`max_rps`; for a hard global limit, enforce it at your reverse proxy instead. Tenants without a rate quota, and unauthenticated single-tenant deployments, are never throttled.

`quota set` is a partial update (only the fields you pass change; pass `none` to clear one), and `quota list` / `quota rm` round it out.

### Tenant offboarding and backup

When a tenant leaves (customer churn, an erasure request), remove it across every store in one command instead of manual surgery:

```bash
mnemostack tenant-rm --tenant acme --memgraph-uri bolt://localhost:7687 --dry-run
# tenant 'acme':                      <- per-store counts, nothing deleted yet
#   vector points:    5120
#   graph nodes:      312
#   ...
mnemostack tenant-rm --tenant acme --memgraph-uri bolt://localhost:7687 --yes
```

This deletes the tenant's vector points (a server-side filter delete — unscoped/legacy points and other tenants are never matched), its graph nodes **and** edges (`--memgraph-uri` defaults to the graph configured in your config/env, so a graph deployment is swept automatically; pass `--no-graph` to opt out on a vector-only deployment — and if the stack config can't be loaded, one of `--memgraph-uri` / `--no-graph` is required, since a config-file graph would otherwise be invisible), its service keys, its quota, and its learning-state partitions.

**Do not issue keys for a tenant while it is being offboarded**, and for a hard guarantee pause the servers (or wait past `MNEMOSTACK_OPENBAO_CACHE_TTL` for an external key store). `tenant-rm` revokes the tenant's keys before sweeping and re-scans after, but a single CLI pass cannot lock out key issuance cluster-wide: a key minted mid-sweep is caught by the re-scan and **reported as a partial removal** (so you re-run), not silently ignored — but the window is only fully closed by not issuing keys during the operation. Because keys go first, each data store is then swept from **live state** (never a stale preflight count), so a point, collection, or quota an *authenticated* writer created just before revocation is still caught — what's left after that is only out-of-band/unauthenticated writers, which is why the command reports a best-effort sweep rather than claiming the tenant is provably gone. The deletion is gated behind `--yes` and is **best-effort per store**: a failing store is reported, the rest proceed, and a nonzero exit lists what remains — re-run after fixing it.

Keys are handled **first** so a still-valid key can't re-write data into a store that was just cleaned. On a local key store the tenant's keys are revoked (and if that would remove the last usable admin key, or the revocation fails, the whole sweep aborts with nothing deleted — issue another admin key / fix the store and re-run). With an external key store (`MNEMOSTACK_KEYSTORE=openbao`) `tenant-rm` **cannot** revoke — revoke the tenant's key(s) there first (e.g. `bao kv delete ...`), then re-run with `--external-keys-revoked` to confirm and sweep the data stores.

Before removing (or for a plain backup), dump the tenant's data:

```bash
mnemostack tenant-export --tenant acme -o acme.jsonl
```

The export is the tenant's vector points (vectors + payloads, JSONL) — the portable source of truth. The graph is derived (rebuild by re-indexing), and keys/quotas/learning state are deliberately excluded (keys are secrets; copy the key store explicitly if that's really intended).

### Audit log (control-plane operations)

Set `MNEMOSTACK_AUDIT_FILE=/var/log/mnemostack/audit.jsonl` (one env var, all surfaces) to record tenant administration and the collection index commands as one JSON line: who (`operator:cli`, or the admin key's public id at the `inspect --auth` console), what (`keys.issue`/`keys.revoke`, `quota.set`/`quota.remove`, `tenant.rm`/`tenant.export`/`tenant.migrate`, `auth.denied`, `collection.text_index`/`collection.payload_index`/`collection.sparse_backfill`), which tenant or collection, and the outcome (`success` / `error` / `partial` / `aborted` / `denied`). Unset (the default) nothing is written. The admin console shows the trail in an **Audit** tab.

Know what it is and isn't:

- **Best-effort, never blocking.** A failed audit write logs a loud error and the operation proceeds — a broken log must not take key management or an emergency offboarding down. It is an *operational trail*, not a tamper-evident compliance ledger: anyone who can write the file can edit it. For tamper evidence, ship the JSONL to an external collector.
- **No key material, ever.** Events carry public key ids only — never a plaintext key or hash. Admin-console denials are logged for *presented-but-rejected* credentials (with the client IP); anonymous no-key probes are not (access-log noise).
- **Data plane is out of scope.** Recall/answer/feedback requests belong to your HTTP access logs; the audit trail is for operations that change a tenant's resources. Input-validation rejections and `--dry-run` passes (nothing attempted) are likewise not recorded.
- **Rotate externally.** The file grows without bound — point logrotate at it. Reading the trail (the Audit tab / `GET /api/audit`) reads backwards in blocks until the requested number of valid events is found or the file start is reached. The `skipped` count covers complete lines in the blocks read; `complete: true` means the count covers the whole file. Appends are `flock`-serialized with a bounded ~2s wait (CLI + console never interleave, and a hung lock-holder can't stall an audited operation), the file is created `0o640`, and readers skip-and-count a line truncated by a copytruncate rotation. Both reads and writes refuse symlinks in **every** path component and require a regular file owned by the running user (or root) that is no looser than `0640` — a planted link, FIFO, or pre-created world-accessible file fails loudly instead of diverting, hanging, or leaking the trail. So point `MNEMOSTACK_AUDIT_FILE` at a real path (a deliberately symlinked log directory is refused too), and if you pre-provision the file (e.g. via logrotate `create`), make it `0640` and owned by the service user.

### MCP

The MCP server uses stdio by default:

```bash
mnemostack mcp-serve --provider gemini --collection production-memory
```

It should be launched by the local MCP client. It does not need a listening TCP port. Do not wrap MCP stdio in a network service unless you add a proper transport security and auth model.

For shared remote access, use `mnemostack mcp-serve --transport http --auth`.
This binds to `127.0.0.1:8001/mcp` by default. Each client supplies its own
Bearer service key; the server does not bind all clients to one process key.
See [authenticated HTTP MCP](mcp.md#authenticated-http) for TLS, proxy validation,
client requirements, and the distinction from OAuth connectors.

For multi-tenant use, `mcp-serve --auth` runs the process as one authenticated tenant: launch it with a service key (`--api-key` / `MNEMOSTACK_API_KEY`) that resolves the tenant + scopes for the whole process (the natural fit for how an MCP client passes secrets in its server config). The key is **re-verified on every tool call**, so revoking it stops the data/graph tools immediately; they are scope-gated (`search`/`answer` need `read`, `invalidate`, `feedback`, `graph_add_triple`, and `graph_invalidate` need `write`) and confined to the key's tenant — including the tenant-scoped graph tools. (`mnemostack_health` requires `read` and reports point counts for the key's tenant; revocation blocks it too.)

### Web inspector / admin console

`mnemostack inspect` serves a small **read-only** operator console (default `127.0.0.1:8100`) for browsing tenants, per-tenant size, records, and dependency reachability. It never writes to the data, so it's safe to point at production — but it exposes memory contents, so bind it to a trusted interface (localhost or a proxy).

`mnemostack inspect --auth` turns it into a **tenant-administration console**. Every `/api` call requires an **admin**-scoped service key sent by header. The management panels issue and revoke keys and set quotas. The last admin key is protected from revocation. For file-backed keys, `GET /api/keys` includes the last successful verification time in UTC, updated at most once per minute per key. `POST /api/console/tenants` accepts `tenant`, `scopes`, optional `label`, and optional `max_points`, `max_rps`, and `burst`. It returns the plaintext key once and returns `409` if the tenant already has keys. Keep the console on a trusted interface behind TLS. Without `--auth` management endpoints return `403`.

With `--auth`, `POST /api/console/jobs` starts a background job with `kind` and `options`. Supported kinds are `text_index`, `payload_index` (requires `field` and `schema`), `sparse_backfill`, and `snapshot`. Set `options.collection` to target a different collection. A second active job for the same collection returns `409`. `GET /api/console/jobs` lists the latest 50 jobs, and `POST /api/console/jobs/{id}/cancel` requests cancellation of sparse backfills between batches. Index and snapshot jobs return `409` on cancellation requests. Job state lives at `MNEMOSTACK_JOBS_FILE`, defaulting to `jobs.sqlite` next to the audit file or `~/.local/state/mnemostack/jobs.sqlite`. Use a separate job file for each inspector process. On restart, unfinished jobs are marked failed. Starts, accepted cancellation requests, and outcomes are recorded when auditing is enabled.

Memory lookup, invalidation, deletion, and feedback require an explicit tenant or a configured default tenant. Invalidation, deletion, and feedback record their outcomes as `memory.invalidate`, `memory.delete`, and `memory.feedback` when auditing is enabled.

`inspect` and `serve` resolve the learning-state file in the same order. An explicit `--state-path` takes precedence over `MNEMOSTACK_STATE_PATH`, followed by the built-in default. If `serve` uses a custom path, use the same path for `inspect` so console feedback reaches that deployment's learning state.

Set `MNEMOSTACK_STATS_FILE=/var/lib/mnemostack/stats.sqlite` on the HTTP and MCP servers to enable a shared SQLite rollup, and set the same path on the inspector to read it. The servers store UTC hourly search and degraded-search counts, degraded tag counts, latency histograms, and embedded character counts by tenant. Writes prune buckets older than 90 days. The rollup stores no memory text or queries. The admin-only `GET /api/console/overview` opens the database read-only and reports history for the last 24, 168, or 720 hourly buckets. The overview includes `history_error` if it cannot read the database. Set `MNEMOSTACK_EMBED_PRICE_PER_MTOK` on the inspector to estimate embedding cost at four characters per token. Latency estimates use histogram bucket upper bounds and cap at 6,400 ms.

On POSIX, new stats databases and SQLite sidecars use mode `0640` or tighter,
and directories created for the database use `0750` or tighter. Run all
writers under the same OS account and give it write access to the stats
directory. To share live stats with a separate inspector account, provision
a dedicated shared group and a setgid stats directory so the database and
sidecars inherit the group. Give the inspector read access to the database
and sidecars and directory traversal access. Read-only WAL access requires
the sidecars to be readable when present, or a writable directory so SQLite
can create them. Use the same OS account for reliable live access across
writer restarts, or point the inspector at a consistent SQLite backup in a
directory it can write to. Existing installations can adjust ownership and
permissions on the database and stats directory during maintenance.


With `--auth`, admin keys can also call `/api/console/recall` for traced recall without recording access or learning state. Set `compare: true` to also get the `without_reranker` result list and its `without_reranker_degraded` and `without_reranker_notes` fields. `/api/console/answer` uses the same query scope and returns HTTP 501 when the LLM is unavailable. Both accept an optional `tenant` and otherwise use the server's default scope. `GET /api/console/memory/{id}` returns the payload and validity fields. Use `POST /api/console/memory/{id}/invalidate` or `DELETE /api/console/memory/{id}` with a `tenant` query parameter or a configured default tenant. Both operations are audited when `MNEMOSTACK_AUDIT_FILE` is set. `POST /api/console/feedback` submits feedback using the tenant in the request body or the configured default. `inspect` takes the same recall flags as `serve`. Its `--memgraph-uri` defaults to the configured graph URI and leaves graph disabled when no URI is configured. Record lookup, browsing, invalidation, and deletion need only Qdrant.

### `GEMINI_API_KEY` handling

Only set provider keys for providers you use. For Gemini:

```bash
export GEMINI_API_KEY=...
```

In production:

- inject it through a secret manager or `.env` file excluded from git;
- do not bake it into the Docker image;
- avoid logging the environment;
- rotate it if it appears in logs, shell history, screenshots, or issue reports.

## Monitoring

### Mnemostack health

HTTP:

```bash
curl -fsS http://localhost:8000/health | jq
```

CLI:

```bash
mnemostack health \
  --provider gemini \
  --embedding-model gemini-embedding-001 \
  --collection production-memory \
  --qdrant http://localhost:6333
```

MCP clients can call `mnemostack_health`.

Health checks differ by entrypoint:

- **HTTP `/health`** checks Qdrant endpoint reachability and Memgraph ping (when configured). It does **not** validate embedding provider, collection existence, or point count.
- **HTTP `/healthz`** (liveness) returns `200` whenever the process is up and checks no backend — a failure means "restart the pod", not "a dependency is down". Point a Kubernetes `livenessProbe` here.
- **HTTP `/readyz`** (readiness) checks the two hard dependencies recall needs — Qdrant (bounded ping; timeout `vector.health_timeout` / `--qdrant-health-timeout`, default 2s) and the embedding provider (reachability cached and refreshed in the background, so probes don't pay a live embedding call each time and a slow/wedged provider can't hang the probe) — and returns `503 not_ready` when either is down, so a load balancer stops routing traffic. The graph is optional/fail-soft and is deliberately **not** pinged here — a live graph check would let a slow/blackholed Memgraph add latency to the probe and trip its timeout; graph reachability is on `/health` and `/status` instead. Point a Kubernetes `readinessProbe` here.
- **HTTP `/status`** returns an operator snapshot: version, configured provider/LLM/collection/Qdrant URL, live dependency reachability, and headline counters (recall volume + total degradation events).
- **CLI `mnemostack health`** checks the embedding provider and Qdrant, reporting collection existence and point count. Missing or empty collections do not fail the check; it does not probe Memgraph.
- **CLI `mnemostack doctor`** is the full read-only diagnostic: it validates config (provider names, `rerank_mode`), probes the embedding provider (a live reachability call — embeds a tiny string), Qdrant (reachability + collection + point count + a stored-vs-provider **vector-dimension mismatch** check that catches a collection built with a different embedding model), the LLM (config/construction check by default; `--check-llm` adds a live billable generation probe), and the graph (or `disabled`), printing a remediation hint per failure. Exit codes: `0` healthy / `1` a core recall dependency (embedding or Qdrant) down / `2` config invalid — usable directly in a CI or deploy gate. The graph is optional/fail-soft, so a configured-but-unreachable graph is a warning that does not fail the exit code. `--json` for machine consumption. It's read-only — never creates or modifies a collection — so it's safe against production.
- **MCP `mnemostack_health`** checks the embedding provider and Qdrant, reporting collection existence and point count, and also probes Memgraph when configured. Missing or empty collections do not fail the check.

For production monitoring, use `/healthz` for liveness and `/readyz` for readiness probes, and combine with periodic CLI `mnemostack doctor` for collection and dimension diagnostics.

`doctor` also reports `qdrant.memory`: collection-wide estimates for disk,
heap RAM, resident page cache, and expected cache. JSON output includes byte
counters and available component breakdowns. These estimates are not process
RSS or a RAM limit; cold data can enter the evictable OS page cache. An
unavailable memory endpoint produces a warning without changing doctor's exit code.
On non-Unix Qdrant hosts, the API reports zero cached bytes regardless of residency.
The diagnostic does not change collection memory placement or quantization.

### Prometheus metrics

The HTTP server exposes Prometheus text metrics:

```bash
curl -fsS http://localhost:8000/metrics
```

Useful alerts:

- elevated `/recall` or `/answer` latency;
- rising error rate;
- zero successful recalls over an expected traffic window;
- embedding provider failures;
- Qdrant unavailable;
- Memgraph unavailable when graph is required.

#### Per-tenant metering (under `--auth`)

Every authenticated data request increments `mnemostack_tenant_requests_total{tenant,endpoint}` (the endpoint label is the route template, e.g. `POST /memories`; requests the rate limiter then rejects are included, so the 429 ratio is `rate_limited / requests`). The write path additionally attributes embedding cost — `mnemostack_tenant_embedded_chunks_total{tenant}` and `mnemostack_tenant_embedded_chars_total{tenant}` count items whose embedding was actually paid for: spend is attributed even when a later ingest step (upsert, storage) fails the request, while an embedding-space guard rejection (the 503 misconfiguration shape) aborts before any provider call and is not billed, and a request the pipeline hard-crashes mid-batch bills its full item count as an upper bound (bounded by the request caps); duplicates cost zero, and so do reactivations of invalidated points (they reuse the stored vector); an item the provider's retry ladder re-submits still counts once — and the guardrails count their rejections: `mnemostack_tenant_quota_rejected_total{tenant}` (507s) and `mnemostack_tenant_rate_limited_total{tenant}` (429s). Scrapes presenting an `admin`-scoped key receive these per-tenant series. Anonymous scrapes receive totals with the `tenant` label removed. Scrapes are not counted as tenant requests or rate limited. With auth off no tenant metrics are emitted (the global counters cover single-tenant deployments).

Configure Prometheus with an `admin`-scoped key stored in a file:

```yaml
scrape_configs:
  - job_name: mnemostack
    static_configs:
      - targets: ["localhost:8000"]
    authorization:
      credentials_file: /etc/prometheus/mnemostack-admin-key
```

An `admin` key is a deployment-wide credential: in the admin console it manages keys and quotas for all tenants and can read the records of every tenant. Protect the key file accordingly, and do not issue `admin` keys to tenants.

#### Example Prometheus rules

The three per-tenant alerts below require the authenticated scrape.

The stack ships no alerting itself — these are starting points for your `rules.yml` (adjust thresholds to your traffic):

```yaml
groups:
  - name: mnemostack
    rules:
      - alert: MnemostackRecallDegraded
        expr: rate(mnemostack_recall_degraded_total[10m]) > 0.1
        for: 10m
        annotations:
          summary: "recall is running degraded (an arm is failing or empty)"
      - alert: MnemostackIngestFailures
        expr: rate(mnemostack_ingest_failed_total[10m]) > 0
        for: 15m
        annotations:
          summary: "ingest items are failing to embed or store"
      - alert: MnemostackAnswerErrors
        expr: rate(mnemostack_answer_errors_total[10m]) > 0
        for: 15m
        annotations:
          summary: "answer generation is erroring"
      - alert: MnemostackTenantOverQuota
        expr: increase(mnemostack_tenant_quota_rejected_total[1h]) > 10
        annotations:
          summary: "tenant {{ $labels.tenant }} keeps hitting its storage quota"
      - alert: MnemostackTenantRateLimited
        expr: increase(mnemostack_tenant_rate_limited_total[15m]) > 100
        annotations:
          summary: "tenant {{ $labels.tenant }} is being rate-limited hard"
      - alert: MnemostackTenantEmbeddingBudget
        expr: increase(mnemostack_tenant_embedded_chars_total[1h]) > 5e7
        annotations:
          summary: "tenant {{ $labels.tenant }} embedded >50M chars in an hour"
```

### Qdrant dashboard

If you expose Qdrant dashboard/API for operators, bind it to localhost or a VPN-only interface and require the API key. Watch:

- collection point count;
- disk usage;
- segment count and optimizer activity;
- snapshot success/failure;
- latency under recall load.

### Memgraph monitoring

Watch:

- process RSS and container memory;
- Bolt connection failures;
- node and relationship counts;
- query latency;
- disk usage under `/var/lib/memgraph`.

### Log levels

Set Qdrant logging with:

```yaml
environment:
  QDRANT__LOG_LEVEL: INFO
```

For Mnemostack, start with normal application logs. Increase verbosity only while debugging because recall payloads may contain sensitive memory text.

## Scaling

Set `recall.arm_depth` (or `MNEMOSTACK_RECALL_ARM_DEPTH`) to control how many
candidates each retrieval arm requests per query. On a point-in-time query,
if the first vector window contains only expired memories, the vector fallback
can return candidates up to the request window. The graph arm keeps
its own cap of 10 (`MemgraphRetriever(max_nodes=10)`).

When ranking is enabled, the fused candidate window can grow to at least the
configured depth. The built-in LLM reranker ranks only the top 20 candidates.
A scoring reranker supplied through `build_server(reranker=...)` or the SDK can
rank a deeper list up to its own `max_items`. Query expansion uses the same arm
depth for each variant and caps the merged pool at the flow's candidate window.
Vector-floor and token-budget rules still apply. With the setting unset, regular
recall uses 20 candidates per arm and CLI synthesis uses its fact limit.

### OpenAI Decisions reranking

Set `recall.reranker_backend: decisions` or
`MNEMOSTACK_RERANKER_BACKEND=decisions` to opt in for HTTP, MCP, and CLI recall.
The default backend is `llm`. Set `recall.decisions_model` or
`MNEMOSTACK_DECISIONS_MODEL` to override the default model, `gpt-6-luna`.
Set `OPENAI_API_KEY` in the process environment for Decisions reranking.
Server startup fails if the key is missing. `search --raw` and
`answer --raw` skip reranking. Decisions works with `llm.provider: none`
for recall. Answer generation still requires an LLM provider.

Decisions sends the query and the first 2,000 characters of each candidate
to OpenAI. It scores up to the effective arm depth (20 by default, capped at
400). A weak-recall retry and the recall performed by `mnemostack_answer`
each make their own Decisions call when reranking candidates. OpenAI bills
each call at about the price of its input tokens. Decisions kept updated
facts in the correct order more often than the LLM reranker on the update
cases measured. If the call fails, recall keeps the pre-rerank order and
reports `reranker:fallback` in `degraded`.

If answer quality matters more than cost, consider Decisions with
`recall.arm_depth: 50`, and test it on your own data. In a
[paired LoCoMo test](https://github.com/udjin-labs/mnemostack/blob/main/benchmarks/locomo-answers/README.md)
with mnemostack 3.6.0 and up to 25 memories per answer, it gave 69.9% strictly
correct answers. The default depth and LLM reranker gave 67.7%. Across 1,540
questions, the exact McNemar test gives p = 0.0055. A check added after the
run compares the 10 conversations as whole groups and gives p = 0.0547, so the
evidence for other conversations is suggestive, not conclusive. Reranking cost
about $0.0013 per question, and the LLM reranker with the same model cost about
$0.0003. The test changed the depth and the reranker together, was in English
only, and used the same model to write and judge the answers. A
[separate, stronger judge](https://github.com/udjin-labs/mnemostack/blob/main/benchmarks/locomo-rejudge/README.md)
gave almost the same gain on the same answers: 71.0% against 68.8%, with McNemar
p = 0.0048 and p = 0.0547 by conversation. It is not a new sample, so the
evidence stays suggestive. Its literal rule also rejected some answers for facts
that the question did not ask for. The tests did not include depth 50 without
Decisions. Decisions stays opt-in, because it needs an OpenAI
key and sends candidate text to OpenAI.

### Lexical search beyond the in-process BM25

The in-process lexical arm (BM25 over `bm25_paths`) holds its corpus
in client memory and scores in Python. Its search time grows with the corpus:
every document that contains a query word is scored, and common words select
most documents. In a benchmark with one client the arm took about 30 ms at
5,000 documents, 90 ms at 20,000 and 450 ms at 100,000, and it was the slowest
part of a recall from 20,000 documents on. Concurrent clients slow each other
down, because the scoring holds the interpreter lock. Use the in-process arm
for small collections. `recall.text_search` (env `MNEMOSTACK_TEXT_SEARCH`)
selects the arm; pick by collection size and whether you can re-index:

| Mode | Corpus lives | Scoring | Scale | Reindex needed |
|---|---|---|---|---|
| `bm25` (auto-default with `bm25_paths`) | client RAM, from files | true BM25 | small; latency grows with size | — |
| `native_bm25` | Qdrant full-text index | native BM25 | any | no |
| `sparse` | Qdrant sparse vectors | server tf·idf-like (IDF modifier) | any | **yes** (space written at ingest) |

Search can still return retracted text from `bm25_paths` because these files
carry no validity data. `mnemostack doctor` warns when file-backed BM25 uses
paths from the configuration file or `MNEMOSTACK_BM25_PATHS`. The same search
limitation applies to paths another command receives through `--bm25-path`,
which `doctor` cannot see.
Use `native_bm25` when search must respect retractions.

- `auto` (the default) selects `bm25` when `bm25_paths` is configured.
  Otherwise it uses native BM25 as soon as the collection has the BM25-scored
  full-text index, and no lexical arm until then. Collections created by
  mnemostack get the index at creation (not under `sparse`); for an older
  collection run
  `mnemostack text-index` once (no restart: a running service looks for
  the index during recall, at most every 30 seconds). `mnemostack doctor`
  shows which case applies. Set `off` to run without a lexical arm; new
  collections still get the index.
- `native_bm25` requires Qdrant server and client 1.20 or newer. Run
  `mnemostack text-index` once to enable BM25 scoring on the existing text
  payload. Existing points become searchable without re-uploading data or
  creating sparse vectors. New writes are visible immediately.
  In the same benchmark the lexical arm took 12 to 18 ms from 5,000 to
  100,000 documents, a whole recall at 100,000 documents took 56 ms against
  444 ms, and more client threads raised the throughput. Retrieval tests on
  LoCoMo and LongMemEval gave the same ranking quality as the in-process arm.
- The same trap applies to **payload filters** (`filters={...}` on
  `/recall`, the MCP tools, or library calls): a real server evaluates a
  filter on an unindexed field by scanning candidate payloads — a
  full-collection penalty per filtered query that is invisible locally,
  because the in-memory client matches without indexes. Create an index
  once per filtered field with `mnemostack payload-index <field> --schema
  keyword|integer|float|bool|datetime` (idempotent; `keyword` for string
  tags/ids, `datetime` for `timestamp_format: iso` timestamps,
  `integer`/`float` for epoch timestamps and numerics). `mnemostack
  payload-index` with no field lists the collection's existing indexes, and
  `doctor` reports them. New collections created by the CLI get `keyword` indexes on
  `tenant_id` and `source` and a `datetime` index on `invalidated_at`.
  When both `recall.timestamp_key` and `recall.timestamp_format` are present
  in the config file or the environment, the timestamp key also gets a
  `datetime` index for `iso`, or a `float` index for `epoch`/`epoch_ms`. A
  config file written by `mnemostack init` contains both keys. With neither
  a file nor environment values, and for an unknown format, no timestamp
  index is created.
  For existing collections, startup and reads never add these indexes. Run
  `mnemostack doctor` for missing or wrongly typed validity and configured
  timestamp index hints, then run the printed `mnemostack payload-index`
  commands explicitly (for example
  `mnemostack payload-index invalidated_at --schema datetime`). For a wrong
  type, explicitly drop the existing index in Qdrant before creating the
  correct one; the command refuses conflicting types. These hints do not
  change the diagnostic exit code.

- **Filtered graph recall needs two of them.** The knowledge-graph
  retriever attributes its file hits through their chunks with existence
  probes pinned by `source` and `index_root` — on a real server, index BOTH
  once per collection, or every filtered query reaching the graph arm pays
  payload scans for its probes:

  ```bash
  mnemostack payload-index source --schema keyword
  mnemostack payload-index index_root --schema keyword
  ```
- `sparse` is an alternative scored lexical arm at scale: new collections indexed
  under this mode get the sparse space automatically. Switching an existing
  dense collection requires a **re-index into a collection created under
  sparse mode** — Qdrant servers cannot add a new sparse space to an existing
  collection; the attempt fails loudly, never silently. `mnemostack
  sparse-backfill` is for the OTHER gap: a collection
  that already has the space but holds points written dense-only (e.g.
  through the async store) — it writes the missing encodings without
  re-embedding anything.
- Native BM25 requires Qdrant 1.20. The compose example and minimum Python
  client version are pinned to 1.20. The sparse coverage check uses the same
  supported server baseline.
- All modes respect the tenant boundary and validity view exactly like dense
  search, and follow the configured payload schema.
- **`sparse` writes are sync-only today**: `AsyncVectorStore` does not
  maintain the sparse space — a deployment ingesting through the async store
  under `text_search: sparse` would write dense-only points that never
  surface from sparse recall. Ingest through the sync `VectorStore`/CLI, or
  run `mnemostack sparse-backfill` after async writes.
- Editing a chunk's text via `set_payload` (`index --refresh-payloads`)
  leaves its sparse encoding stale (like the dense vector): re-upsert or run
  `mnemostack sparse-backfill` after bulk text edits.

### Single-node vs distributed Qdrant

Start single-node unless you already know you need more. Single-node Qdrant with persistent disk is simpler to back up, restore, and reason about.

Move to distributed Qdrant when:

- collection size exceeds a single node's disk or memory budget;
- recall latency is constrained by vector search load;
- you need high availability across nodes.

Plan this as an infrastructure migration. Test snapshot and restore before moving production traffic.

### Read replicas

If your workload is read-heavy, use read replicas or a managed Qdrant topology that supports your availability target. Keep writes and snapshot behavior clear: agents are sensitive to stale memory when they expect recently indexed facts to appear immediately.

### Multiple MCP server instances

MCP servers are normally launched per client over stdio. They are mostly stateless and can point at the same Qdrant collection and Memgraph instance.

Multiple MCP instances on the same host can share one `MNEMOSTACK_STATE_PATH`: since 0.5.0 `FileStateStore` locks the file across processes (`flock`) for every read and write. Do not share the file over a network filesystem — for multi-host learning state, use one writer or implement a shared `StateStore`.

### Multiple HTTP server instances

The HTTP server can be replicated behind a load balancer because Qdrant and Memgraph hold the durable corpus. The exception is the file state store. Options:

1. Disable stateful writes and use stateless recall only.
2. Use sticky routing to a single stateful instance.
3. Replace `FileStateStore` with a database-backed store.

Same-host replicas can share the state file (cross-process `flock` since 0.5.0). Do not put it on a shared network mount and assume concurrent writes are safe — advisory locks are unreliable over NFS.

## Upgrades and rollback

### Mnemostack

Mnemostack's public API is intended to evolve additively in minor releases. Still, treat upgrades like production changes:

```bash
pip install --upgrade 'mnemostack[server]'
# or rebuild the Docker image from a pinned git tag / release
```

Before upgrade:

1. Back up Qdrant, Memgraph, and state store.
2. Record current package version and image digest.
3. Run smoke tests in staging against a copy of production data.
4. Check `/health`, `/metrics`, and representative recall queries.

### Qdrant

Pin Qdrant versions in compose instead of using `latest` in production:

```yaml
image: qdrant/qdrant:v1.20.0  # match your qdrant-client: same major, minor within 1
```

Read Qdrant release notes before upgrading. Test snapshots and collection compatibility on staging.

### Changing the embedding provider

Re-embedding copies the stored text into a new Qdrant collection using the new
provider. The copy preserves point IDs, tenant ownership, validity metadata,
indexes, replication factor, write consistency factor, and shard count. Use a
fresh physical collection name for each embedding space.
Run the same command with the same provider and model to resume an interrupted
copy. After copying, the migration reconciles the two collections by point ID.
It deletes stale target points, embeds new or changed text, and replaces
payloads when only their metadata changed. The CLI result and inspector job
message report those counts. Pause source writes during the final run through
cutover if you need an exact match. Qdrant scrolls can observe writes between
pages.

On the same host, the CLI and inspector allow one active re-embed per physical
target when their jobs files are in the same directory. Each target has its
own lock file in that directory. Runs on different hosts are not coordinated.

Estimate the work without calling an embedding provider, then copy and compare.
The estimate uses four stored characters per token. Price is in your currency
per million tokens and time is based on the supplied tokens per minute. For
compare, keep the CLI's configured provider and model set to those of the
source. The explicit provider flags select the target embedding configuration.

```bash
mnemostack reembed estimate --source production-memory \
  --price-per-mtok 0.10 --tokens-per-minute 100000
mnemostack reembed run --source production-memory --target production-memory-v2 \
  --provider ollama --embedding-model nomic-embed-text --batch-size 64
mnemostack reembed compare --source production-memory --target production-memory-v2 \
  --provider ollama --embedding-model nomic-embed-text \
  "What have we decided about backups?" "Who owns the release process?"
```

For a deployment currently configured with a physical collection name, create
a distinct alias pointing to that collection. Set the deployment's collection
(for example, `MNEMOSTACK_COLLECTION`) to the alias and restart the serving
processes with their existing embedding settings.

```bash
mnemostack alias set production-memory-live production-memory
mnemostack alias show
```

At cutover, pause serving and ingestion while you point the alias to the
new collection and update the deployment to use the target provider, model,
and endpoint. Restart the serving processes with those settings before
resuming traffic. The alias update is atomic in Qdrant. A provider change that
changes vector dimensions normally needs only `--allow-dimension-change`.
The target must have completed with zero points skipped for unusable text.
Rerun older migrations to reconcile the target and record the skipped count before cutover. Reserve
`--allow-incomplete` for emergencies where you accept an incomplete target.

```bash
mnemostack alias set production-memory-live production-memory-v2 --allow-dimension-change
```

For rollback, pause traffic, switch the alias back to `production-memory`,
and restart with the original embedding settings. Both physical collections
are kept. Writes made after cutover stay in the collection that received them
and need reconciliation if you roll back.

```bash
mnemostack alias set production-memory-live production-memory --allow-dimension-change
```

The admin inspector APIs under `inspect --auth` can estimate, compare up to
20 questions, and list or set aliases. The alias API accepts the optional
booleans `allow_dimension_change` and `allow_incomplete`. Submit a `reembed`
job with `target`,
`provider`, and optional `model` and `host` options. It uses the inspector's
configured collection as its source and supports progress and cancellation
between batches.

### Rollback

Rollback means restoring the whole memory contract:

- Mnemostack version or image digest;
- Qdrant version;
- collection name;
- embedding provider and model;
- Memgraph data if used;
- state file if feedback/ranking state matters.

If a deployment corrupts or deletes data, stop writes first. Restore Qdrant from a snapshot or volume backup, restore Memgraph if needed, copy back the state JSON, then restart Mnemostack.

## Embedding model consistency

This is critical: use the same embedding provider and model for indexing and querying a collection.

Example consistent setup:

```bash
mnemostack index ./corpus \
  --provider gemini \
  --embedding-model gemini-embedding-001 \
  --collection production-memory

mnemostack serve \
  --provider gemini \
  --embedding-model gemini-embedding-001 \
  --collection production-memory
```

If you index with one model and query with another, one of two things usually happens:

- the vector dimension differs and Qdrant rejects the query/upsert; or
- the dimension matches but the vector space differs, producing low-quality or misleading recall.

Do not rely on provider defaults for production unless you pin the package version and understand the default. Prefer explicit flags or environment variables:

```bash
export MNEMOSTACK_PROVIDER=gemini
export MNEMOSTACK_EMBEDDING_MODEL=gemini-embedding-001
export MNEMOSTACK_COLLECTION=production-memory
# Ollama deployments: the endpoint and the embedding timeout are first-class
# (flag > MNEMOSTACK_* env/config > native OLLAMA_HOST > localhost); the
# embedding timeout is independent of the short Qdrant liveness timeout.
export MNEMOSTACK_OLLAMA_HOST=http://192.0.2.10:11434
export MNEMOSTACK_EMBEDDING_TIMEOUT=180
export MNEMOSTACK_EMBEDDING_BATCH_SIZE=64
```

Migration to a new model should use a new collection, not in-place mutation.

## Mounting a pre-existing collection (foreign payload schema)

Recall can run over a Qdrant collection **written by another system** — no
re-embedding, no payload rewrite. Two things usually differ in such a
collection: the payload field names, and how timestamps are stored. Both are
configuration:

```yaml
recall:
  text_key: content            # payload key holding the chunk text
  timestamp_key: updated_at    # payload key holding the timestamp
  timestamp_format: epoch      # iso (RFC3339 strings) | epoch (seconds) | epoch_ms
```

(or `MNEMOSTACK_TEXT_KEY` / `MNEMOSTACK_TIMESTAMP_KEY` /
`MNEMOSTACK_TIMESTAMP_FORMAT` — one deployment, one schema; the CLI, HTTP
server, and MCP all read the same setting).

Notes for this mode:

- **`timestamp_format` matters for temporal recall correctness**, not just
  display: window filters are sent to Qdrant in the field's own domain. With
  `iso` configured against a numeric field (or vice versa) the range condition
  matches nothing and temporal recall silently contributes zero — which is
  also the symptom to check first if date-scoped queries return nothing.
- Timestamp **values** are parsed tolerantly everywhere regardless of the
  format setting (ISO strings, numeric epochs — milliseconds detected by
  magnitude — datetimes); unparseable values degrade (no freshness decay, no
  date prefix) instead of erroring.
- Validity/invalidation keys (`invalidated_at`, `valid_from`, `valid_until`)
  need no mapping: absent fields mean "current", so a foreign collection is
  fully visible by default.
- Remote ingest (HTTP `POST /memories`, MCP `mnemostack_remember`) writes the configured
  text and timestamp keys. `mnemostack index`, `index-markdown` and the SDK
  `Ingestor` keep writing the standard schema (`text`/`timestamp`) — don't point
  them at a foreign-schema collection.
- Remote ingest can also build sliding-window chunks
  (`ingest.remote_window_size`, off by default); see
  [remote-windows.md](remote-windows.md) for the rules and the costs.
- The embedding-consistency rule above still applies: query with the same
  model that produced the collection's vectors.

## Smoke tests

Run these after first deploy, after every upgrade, and after restore.

### CLI health

```bash
mnemostack health \
  --provider gemini \
  --embedding-model gemini-embedding-001 \
  --collection production-memory \
  --qdrant http://localhost:6333
```

Expected: embedding OK, vector OK, collection exists.

### CLI search

Index a small known document first:

```bash
mkdir -p /tmp/mnemostack-smoke
printf 'smoke-memory: the deployment color is blue.\n' > /tmp/mnemostack-smoke/smoke.md

mnemostack index /tmp/mnemostack-smoke \
  --provider gemini \
  --embedding-model gemini-embedding-001 \
  --collection production-memory \
  --qdrant http://localhost:6333
```

Search:

```bash
mnemostack search "deployment color" \
  --provider gemini \
  --embedding-model gemini-embedding-001 \
  --collection production-memory \
  --qdrant http://localhost:6333 \
  --limit 5
```

Expected: the result includes `deployment color is blue`.

### HTTP health

```bash
curl -fsS http://localhost:8000/health | jq
```

### HTTP recall

```bash
curl -fsS http://localhost:8000/recall \
  -H 'content-type: application/json' \
  -d '{"query":"deployment color","limit":5}' | jq
```

Expected: non-empty `results` containing the smoke document.

### Metrics

```bash
curl -fsS http://localhost:8000/metrics | head
```

Expected: Prometheus text output.

## Common production failures

### Qdrant disk full

Symptoms:

- indexing fails;
- Qdrant logs write or segment errors;
- recall may still work for older data;
- snapshots fail.

Fix:

1. Stop or reduce writes.
2. Increase disk or move Qdrant storage to a larger volume.
3. Confirm snapshots work again.
4. Re-run failed indexing jobs.

Prevention: alert on disk usage before 80% and keep snapshot storage separate from the Qdrant data volume.

### Memgraph OOM

Symptoms:

- container restarts;
- graph tools fail;
- recall falls back to vector/BM25 only;
- Bolt connection errors in health checks.

Fix:

1. Increase memory limit or reduce graph size/query load.
2. Check expensive graph queries.
3. Restart Memgraph and run `mnemostack doctor`.
4. If data is corrupted or missing, restore from dump or volume snapshot.

Prevention: monitor RSS and relationship count growth.

### Embedding API rate limits

Symptoms:

- indexing slows or fails;
- `/recall` fails when query embedding cannot be generated;
- `/answer` may also fail if the LLM provider is rate-limited.

Fix:

1. Back off indexing jobs.
2. Reduce concurrency.
3. Retry with exponential backoff.
4. Consider local embeddings through Ollama or HuggingFace if external limits are unacceptable.

Prevention: separate bulk indexing windows from interactive recall traffic.

### State store permissions

Symptoms:

- `/feedback` fails;
- `--auto-record-ior` requests fail or log write errors;
- `mnemostack_access_record_failed_total` grows under `--record-access` (the reinforcement write is failing; recall itself is unaffected — it is fail-open by contract);
- state file remains empty or missing.

Fix:

```bash
docker compose exec mnemostack sh -lc 'id && ls -ld /var/lib/mnemostack && touch /var/lib/mnemostack/.write-test'
```

Make the mounted directory writable by the container user. The project Dockerfile runs as user `mnemos`.

### Collection missing after Qdrant restart without volume

Symptoms:

- `mnemostack health` reports `exists=False`;
- point count is zero;
- previous recall results disappear after container recreation.

Cause: Qdrant was started without a persistent `/qdrant/storage` mount, or the wrong volume was mounted.

Fix:

1. Stop Qdrant.
2. Attach the correct volume or restore a snapshot.
3. Re-index if no backup exists.
4. Add a smoke test that restarts Qdrant and verifies the collection still exists.

## Production checklist

Before going live:

- [ ] Qdrant uses a persistent volume mounted at `/qdrant/storage`.
- [ ] Qdrant is not publicly exposed; Qdrant API-key auth is enabled if your deployment can pass the key.
- [ ] Memgraph is either disabled or stored on a persistent volume.
- [ ] Memgraph is network-isolated or authenticated according to your deployment model.
- [ ] Mnemostack HTTP is behind TLS and authentication before any external exposure.
- [ ] MCP uses local stdio, or authenticated HTTP behind an HTTPS proxy with Host and Origin validation.
- [ ] `GEMINI_API_KEY` and other provider keys are injected as secrets, not committed.
- [ ] Embedding provider and model are pinned for each collection.
- [ ] Indexing and serving use the same collection and embedding model.
- [ ] `FileStateStore` path is on persistent storage if feedback state matters.
- [ ] BM25 corpus paths are mounted read-only and match the intended exact-token corpus.
- [ ] Qdrant, Memgraph, and state store backups are scheduled.
- [ ] Restore has been tested in staging.
- [ ] `/health` returns OK.
- [ ] `/metrics` is scraped or checked.
- [ ] A known smoke query returns the expected memory.
- [ ] Disk, memory, latency, and error alerts are configured.
