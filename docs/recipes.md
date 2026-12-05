# Recipes: rerankers, BM25 analyzers, key-file encryption, citation audits

Concrete, runnable recipes for extension points mnemostack ships but
deliberately keeps dependency-free: the score-based reranker
(`ScoringReranker` / `RelevanceScorer`), the pluggable BM25 analyzer
(`BM25Retriever(tokenizer=...)`), and hardening the service-key file at rest.
The core installs none of the models or libraries below — they live in *your*
application/host, so you pick the licensing and coverage you need.

Both stages are complementary: a BM25 analyzer improves **which** candidates
enter the pool; a reranker improves the **order** of candidates already
retrieved. Large or multilingual corpora usually want both.

---

## Reranking with a cross-encoder

`ScoringReranker` needs a backend with a single method — `score(query,
documents) -> Iterable[float]`, one score per document, higher = more
relevant. A cross-encoder fits this interface directly.

### Reference model: `bge-reranker-v2-m3`

For a self-hosted default, `BAAI/bge-reranker-v2-m3` is a strong pick:
**Apache-2.0** (usable in commercial self-hosting), ~0.6 B params (CPU-viable),
and a well-tested small multilingual reranker — reported MIRACL nDCG@10 ≈ 69
overall and ≈ 68 on Russian, near the top of RusBEIR among small models. A
same-size Apache-2.0 alternative worth benchmarking is `Qwen/Qwen3-Reranker-0.6B`,
which reports higher reranking scores on some public tables but is more
instruction/format-sensitive — validate it on your own data before switching.
Run either through `sentence-transformers`' `CrossEncoder`:

```python
# pip install sentence-transformers   (your app's dependency, not mnemostack's)
from sentence_transformers import CrossEncoder

from mnemostack.recall import ScoringReranker


class CrossEncoderScorer:
    """RelevanceScorer backed by a sentence-transformers CrossEncoder."""

    def __init__(self, model_name: str = "BAAI/bge-reranker-v2-m3"):
        self.model = CrossEncoder(model_name)

    def score(self, query: str, documents: list[str]) -> list[float]:
        # CrossEncoder scores (query, doc) pairs; returns one float per pair.
        return self.model.predict([(query, doc) for doc in documents]).tolist()


reranker = ScoringReranker(CrossEncoderScorer(), max_items=100)
reranked = reranker.rerank(query, results)   # results: list[RecallResult]
```

`max_items` bounds the cross-encoder to the top-N candidates (it is far more
expensive than the retrievers); everything past `max_items` keeps its fused
order. Reranking is fail-open — if the model errors or returns the wrong number
of scores, the original order is preserved (see the `ScoringReranker`
docstring for the identity contract that keeps this thread-safe).

Wire it into the shared flow like any other reranker — but feed it a **wider
pool than you return**, or the reranker only reorders the handful you asked for.
`recall_flow` widens its internal pool (to `max(3 × limit, 30)`) only when a `pipeline=`
is passed; with no pipeline it recalls exactly `limit`. So either recall the
wide pool yourself and slice after reranking:

```python
pool = recaller.recall(query, limit=100)      # candidates for the reranker
reranked = reranker.rerank(query, pool)[:10]  # rerank the 100, keep the top 10
```

or let `recall_flow` widen the pool by giving it the ranking pipeline (which
also applies reranking internally, so you don't pass `reranker=` twice):

```python
from mnemostack.recall import recall_flow
from mnemostack.recall.pipeline import InMemoryStateStore, build_full_pipeline

# The stateful stages (Q-learning / inhibition-of-return / curiosity) read and
# write a state store; use InMemoryStateStore for a stateless process, or
# FileStateStore(path) to persist feedback across restarts.
pipeline = build_full_pipeline(state_store=InMemoryStateStore(), graph_uri=None)
results = recall_flow(recaller, query, limit=10, pipeline=pipeline, reranker=reranker)
# recall_flow fetches ~30 candidates, reranks, then cuts to limit=10
```

### Faster CPU / GPU inference

`sentence-transformers` can run the model through an OpenVINO (CPU) or ONNX
(GPU) backend instead of plain PyTorch. Each backend needs its own extras
(they pull in Optimum + the OpenVINO / ONNX Runtime):

```bash
pip install "sentence-transformers[openvino]"   # CPU
pip install "sentence-transformers[onnx]"        # ONNX Runtime (CPU)
pip install "sentence-transformers[onnx-gpu]"    # ONNX Runtime (GPU)
```

```python
CrossEncoder("BAAI/bge-reranker-v2-m3", backend="openvino")  # CPU
CrossEncoder("BAAI/bge-reranker-v2-m3", backend="onnx")      # GPU
```

Note that `backend=` alone loads (or exports) the *unoptimized* backend model.
The larger wins — OpenVINO INT8 quantization (~2–3× on CPU) and ONNX O4
optimization (GPU) — require a separate one-time export step, after which you
point the loader at the saved artifact via
`model_kwargs={"file_name": "openvino/openvino_model_qint8_quantized.xml"}`
(or the ONNX equivalent). See the sentence-transformers "Speeding up Inference"
guide for the exact export commands; benchmark the optimized file, not the
plain `backend=` load, or you'll measure the wrong model.

### Quality-first (larger, still Apache-2.0)

If latency budget allows a 4 B-class model, `Qwen/Qwen3-Reranker-4B` and
`mixedbread-ai/mxbai-rerank-large-v2` are battle-tested Apache-2.0 options that
score higher on multilingual benchmarks. Qwen3-Reranker is instruction- and
harness-sensitive — validate your prompt/formatting against your own data
before trusting a headline number.

### Hosted rerankers (near-free at small scale)

If you would rather not self-host weights, TEI-compatible endpoints and hosted
rerankers (Cohere, Voyage, …) fit the same `RelevanceScorer` interface — wrap
the HTTP call in `score()`. At small volumes these are close to free (e.g.
Voyage's free tier covers a large monthly token allowance). This sends your
query and candidate text to a third party; keep that in mind for private
corpora.

### What NOT to use

- **Jina's multilingual rerankers.** The multilingual `jina-reranker-v2`/`v3`
  weights are **CC-BY-NC** — non-commercial only, so don't ship them in a
  commercial self-hosted product. (Jina's older English-only v1 models such as
  `jina-reranker-v1-tiny-en` / `v1-turbo-en` are Apache-2.0, but being
  English-only they aren't a multilingual option anyway — use `bge-reranker-v2-m3`
  for that.)
- **Pre-2024 rerankers on non-English text.** Older models (e.g.
  `bge-reranker-large`) collapse on Russian and other non-English corpora
  (reported RU nDCG in the mid-40s vs. ~68 for `bge-reranker-v2-m3`). Never
  recommend them as a multilingual default.

> Benchmark figures above are as **reported** by the respective model cards and
> public leaderboards (MIRACL, RusBEIR). Treat them as directional and measure
> on your own corpus — mnemostack does not tune for any single benchmark.

---

## BM25 language analyzers

`BM25Retriever` applies one `tokenizer(text) -> list[str]` to both corpus and
query. The default is deliberately minimal — lowercase + Unicode word split —
which is ideal for exact identifiers, filenames and hashes but rigid for
morphologically rich languages, where the same word appears in many surface
forms. A custom analyzer normalizes those variants so relevant documents enter
the candidate pool in the first place.

> **Reality check.** Stemming's payoff scales with morphology: reported MAP
> gains are large for Finnish (~+0.25) and German (~+0.16) but small for
> Russian (~+0.06), and lemmatization is **not** justified for English. BM25's
> absolute ceiling on Russian is low (MIRACL ~0.33) regardless of analyzer —
> which is exactly why mnemostack fuses BM25 with dense vectors rather than
> leaning on lexical search alone. Analyzers help; they are not a silver bullet.

Core stays dependency-free — every library below is your application's choice.

### Default recipe: regex + Snowball stemming

A stemmer folds inflected forms to a common root. `PyStemmer` (BSD) wraps the
Snowball stemmers for ~20 languages:

```python
# pip install PyStemmer
import re

import Stemmer

from mnemostack.recall import BM25Retriever

_WORD_RE = re.compile(r"\w+", re.UNICODE)


def snowball_analyzer(language: str = "english"):
    stemmer = Stemmer.Stemmer(language)

    def analyze(text: str) -> list[str]:
        tokens = _WORD_RE.findall(text.lower())
        return stemmer.stemWords(tokens)

    return analyze


retriever = BM25Retriever(docs, tokenizer=snowball_analyzer("english"))
```

The same analyzer is applied to queries automatically. When you build the BM25
corpus straight from Qdrant, thread it through `from_qdrant` so corpus and
query stay consistent (it also skips a redundant re-tokenization pass):

```python
retriever = BM25Retriever.from_qdrant(client, "memory",
                                      tokenizer=snowball_analyzer("german"))
```

Search validates candidates against live Qdrant, so the next search excludes
documents that were deleted, retracted, moved to another tenant, edited, or
no longer match a filter or the build scope. Call `retriever.refresh()` to pick
up new documents, new text, and documents that newly match. For live collections
with a scored Qdrant text index, use `text_search: native_bm25`.

### Russian-first recipe: lemmatization

For Russian, a lemmatizer (surface form → dictionary form) is often a better
fit than a stemmer. `simplemma` is a good default — MIT-licensed and
**zero heavy dependencies**, covering many languages from bundled word lists:

```python
# pip install simplemma
import re

import simplemma

_WORD_RE = re.compile(r"\w+", re.UNICODE)


def lemma_analyzer(lang: str = "ru"):
    def analyze(text: str) -> list[str]:
        return [simplemma.lemmatize(tok, lang=lang) for tok in _WORD_RE.findall(text.lower())]

    return analyze


retriever = BM25Retriever(docs, tokenizer=lemma_analyzer("ru"))
```

If you need morphological analysis beyond dictionary lemmatization,
`pymorphy3` (MIT) is the heavier, more accurate Russian option — same wiring,
swap the `analyze` body for a `MorphAnalyzer().parse(tok)[0].normal_form` call.

### Mixed-language recipe: detect then route

When a single corpus mixes languages per document, detect the language and
route to the matching analyzer. `langdetect` is a common choice; cache the
per-language analyzers so you build each stemmer once:

```python
# pip install langdetect PyStemmer
import re

import Stemmer
from langdetect import DetectorFactory, LangDetectException, detect

# langdetect is nondeterministic on short/ambiguous text unless seeded — and an
# unseeded detector could stem the same text as different languages at index
# time vs. query time, silently breaking lexical matches. Seed once at import.
DetectorFactory.seed = 0

_WORD_RE = re.compile(r"\w+", re.UNICODE)
# langdetect codes -> Snowball language names you support
_LANGS = {"en": "english", "de": "german", "ru": "russian", "fi": "finnish"}
_STEMMERS = {name: Stemmer.Stemmer(name) for name in set(_LANGS.values())}


def routing_analyzer(default: str = "english"):
    def analyze(text: str) -> list[str]:
        try:
            lang = _LANGS.get(detect(text), default)
        except LangDetectException:
            lang = default
        tokens = _WORD_RE.findall(text.lower())
        return _STEMMERS[lang].stemWords(tokens)

    return analyze


retriever = BM25Retriever(docs, tokenizer=routing_analyzer())
```

Per-document detection is a pragmatic default; for short or code-heavy text
detection is unreliable, so fall back to a fixed `default` language rather than
mis-routing. If your corpus is single-language, skip detection entirely and use
the fixed-language recipe above — it is cheaper and never mis-detects.

### Pre-tokenized documents

If you already hold `BM25Doc` objects whose `tokens` came from the same
analyzer, pass `retokenize=False` to avoid a second pass:

```python
BM25Retriever(pretokenized_docs, tokenizer=my_analyzer, retokenize=False)
```

## Encrypting the service-key file at rest (sops + age)

`FileKeyStore` stores keys **hashed** (never plaintext), so a leaked
`keys.json` can't be replayed — but the file still reveals the tenant map,
scopes, and revocation state, and it travels with any disk backup or snapshot.
For a single-box deployment that doesn't want to run a secret store, the honest
minimum is encrypting the file at rest with [sops](https://github.com/getsops/sops)
and [age](https://github.com/FiloSottile/age):

```bash
# One-time: generate a host identity and encrypt the key file with it.
age-keygen -o /etc/mnemostack/age.key            # note the public key it prints
sops --encrypt --age <age-public-key> \
    ~/.config/mnemostack/keys.json > /etc/mnemostack/keys.enc.json
shred -u ~/.config/mnemostack/keys.json          # remove the plaintext-metadata copy
```

At service start, decrypt to a path that never touches persistent disk
(`tmpfs`), point the server at it, and keep permissions tight:

```bash
# e.g. in the systemd unit (ExecStartPre) or an entrypoint script:
export SOPS_AGE_KEY_FILE=/etc/mnemostack/age.key
install -m 700 -d /run/mnemostack                 # /run is tmpfs
sops --decrypt /etc/mnemostack/keys.enc.json > /run/mnemostack/keys.json
chmod 600 /run/mnemostack/keys.json

MNEMOSTACK_KEYS_FILE=/run/mnemostack/keys.json mnemostack serve --auth
```

Manage keys against the decrypted path (`mnemostack keys add --keys-file
/run/mnemostack/keys.json ...`), then re-encrypt:

```bash
sops --encrypt --age <age-public-key> \
    /run/mnemostack/keys.json > /etc/mnemostack/keys.enc.json
```

Zero code changes; backups now carry only the sops-encrypted blob. If you
outgrow the file (multi-node, rotation/audit requirements), switch the backend
instead: `MNEMOSTACK_KEYSTORE=openbao` — see the deployment guide.

---

## Auditing answer citations against their sources

Every recall result carries a stable, citable id (`[id:...]`), and — since
the verifiable-citations feature — that id can be *checked*, not just
trusted. `mnemostack resolve` re-reads the current source document and
returns an honest verdict:

| Verdict | Meaning | Citation supported? |
|---|---|---|
| `intact` | fragment at its recorded position (snapshot hash matches, or position holds for pre-feature points) | yes |
| `source_changed` | fragment in place; the document changed elsewhere | yes |
| `moved` | exact fragment found at a different position (edits above shifted it) | yes |
| `changed` | document exists but no longer contains the fragment | **no** |
| `missing` | source document deleted or renamed | **no** |
| `unresolvable` | no source in the payload / not readable from this process | cannot verify |

Audit every fragment a query would cite, end to end (`search --json` emits
one `id` per recalled chunk; `answer`'s `sources` list carries document
paths, so the per-fragment audit goes through the recall ids):

```bash
# 1. Recall, keeping the chunk ids
mnemostack search "when did we switch the backup tooling?" --json \
  | jq -r '.[].id' > /tmp/cited-ids

# 2. Verify each citation against the live corpus
while read -r id; do
  mnemostack resolve "$id" || echo "UNSUPPORTED: $id"
done < /tmp/cited-ids
```

Exit codes make this scriptable: `0` = still supported by the source,
`1` = not supported (`changed` / `missing`), `2` = cannot be verified.
`--json` emits the full resolution (verdict, snapshot comparison, offsets,
and — for supported verdicts — the located fragment; `changed` deliberately
returns no file content). If a corpus was relocated after indexing, point
the resolver at the new root: `mnemostack resolve <id> --root /new/path`.
Resolution is confined to the corpus root: `../` escapes, symlinks leading
outside, and (on the HTTP/MCP surfaces) bare filesystem paths are refused
as `unresolvable`. The HTTP and MCP surfaces are additionally fail-closed:
they resolve nothing until the operator sets `MNEMOSTACK_RESOLVE_ROOTS` to
the corpus directories the process may read (the stored `index_root` is
payload data, not a security boundary), and their `changed` verdicts never
return file content. Configure REAL paths: a root whose own path contains a
symlinked component is refused (the root is opened with a component-by-
component no-follow walk, so a directory swapped for a symlink at open time
cannot re-anchor the confinement). The CLI, as the operator surface, trusts the local
filesystem it is pointed at.

The check never runs inside recall (latency untouched), and under `--auth`
it is tenant-scoped: a foreign tenant's id is indistinguishable from an
absent one.

## Indexing a codebase (code-RAG)

`mnemostack index --code` turns a source tree into a searchable corpus — useful as "semantic grep" over a large, unfamiliar or historical codebase, especially plugged into an agent via [the MCP server](mcp.md). Three pieces work together:

**1. Syntax-aware chunking.** With `--code`, common source-file extensions are indexed alongside `.md`/`.txt`, split at top-level definition boundaries instead of fixed character windows — a chunk is usually one function or class with its doc comment. Detection is a deliberate heuristic (no AST): a missed boundary degrades to plain character chunking, never worse. Code chunks carry `language`, `chunk_kind: "code"`, a best-effort `symbol` (the definition's name) and `code_tokens` (see below); vendored trees (`node_modules`, `__pycache__`, `vendor`, build outputs, …) are skipped.

```bash
mnemostack index ./my-repo --code --prune --collection my-code
```

Re-runs are cheap: unchanged files are skipped by content-derived ids, unchanged payloads cost zero writes, and `--prune` removes chunks that edits no longer produce.

**2. A code-capable embedding model.** General-text embedding models are noticeably weaker on source code — prefer a model trained on code for the dense arm (any provider works; the [role-aware profile system](../docs/api-stability.md) applies the model's query/document transforms automatically). The stack is model-agnostic: pick the best code embedder available to you and set it with `--embedding-model` / `MNEMOSTACK_EMBEDDING_MODEL`.

Notes: `--code` affects which files are walked and how code files are chunked — prose files keep the classic chunker, and the `index` command's existing machinery (`--prune`, `--refresh-payloads`, provenance `resolve`) applies to code chunks unchanged. Code chunks follow the run's scoping: a plain `index` writes them unscoped, so in a shared authenticated collection they will not be returned by tenant-filtered recall — index code into its own collection (as above), or pass `--tenant <id>` (which scopes ids, payload stamps, `--prune` and `--refresh-payloads` alike) if isolation is needed. Window chunking (`--window-size`) is a prose feature and does not apply to code files.

## Quantizing a collection without losing recall quality

Qdrant [quantization](https://qdrant.tech/documentation/guides/quantization/) keeps a compressed copy of every vector in RAM. It saves memory only when the original vectors move to disk at the same time (step 2); quantization alone adds the compressed copy next to the originals. With default search parameters, though, candidates are scored on the compressed vectors, and recall quality can drop. Two search parameters recover it: `rescore` re-scores the candidates with the original vectors, and `oversampling` fetches more candidates than requested (e.g. `2.0` = twice the limit) so the rescoring has something to choose from.

mnemostack sends these parameters with every dense query when they are configured; unset (the default), no search parameters are sent at all. The sparse lexical arm is never quantized and never receives them.

**1. Configure the search parameters first.** A collection without quantization ignores them, so this step changes nothing yet:

```yaml
vector:
  quantization_rescore: true
  quantization_oversampling: 2.0   # finite, >= 1.0
```

or `MNEMOSTACK_QUANTIZATION_RESCORE=true` and `MNEMOSTACK_QUANTIZATION_OVERSAMPLING=2.0`. Restart every consumer (`serve`, `mcp-serve`, `inspect`, and any SDK process building its own `VectorStore(quantization_rescore=..., quantization_oversampling=...)`).

**2. Then enable quantization on the collection**, keeping the int8 copy in RAM and moving the originals to disk (mnemostack's dense vector is the unnamed one, hence the `""` key):

```bash
curl -X PATCH "$QDRANT_URL/collections/mnemostack" \
  -H 'Content-Type: application/json' \
  -d '{"vectors": {"": {"on_disk": true}},
       "quantization_config": {"scalar": {"type": "int8", "quantile": 0.99, "always_ram": true}}}'
```

Qdrant builds the quantized copy in the background; the collection keeps serving meanwhile. Doing it in this order means no query ever runs against quantized vectors without rescoring. Rescoring now reads the original vectors from disk, so fast storage matters; measure latency on your own data before and after.

**Rollback:** `-d '{"vectors": {"": {"on_disk": false}}, "quantization_config": "Disabled"}'` brings the originals back to RAM and removes the quantized copy; the configured search parameters can stay, they are ignored again.

### General-purpose TurboQuant 8-bit profile

Qdrant 1.20 supports a pinned TurboQuant 8-bit copy with full-precision
originals on disk. This profile is independent of document type. It is
opt-in, not a new default. Compare retrieval quality and latency on an
isolated collection copy before changing a live collection.

Configure the consumers first:

```yaml
vector:
  hnsw_ef: 256
  quantization_rescore: true
  quantization_oversampling: 2.0
```

The environment equivalents are `MNEMOSTACK_HNSW_EF=256`,
`MNEMOSTACK_QUANTIZATION_RESCORE=true`, and
`MNEMOSTACK_QUANTIZATION_OVERSAMPLING=2.0`. SDK users pass `hnsw_ef=256`
alongside the quantization arguments to `VectorStore` or `AsyncVectorStore`.
The same settings reach CLI search, HTTP, MCP, and inspector dense queries.
BM25 and sparse queries do not receive them. Unset `hnsw_ef` keeps Qdrant's
default; a positive integer overrides the query-time search depth.
Increasing it can improve candidate recall at additional search cost,
even on an unquantized collection. It does not change index construction.

On the isolated copy, apply this collection configuration separately:

```bash
curl -X PATCH "$QDRANT_URL/collections/$COLLECTION" \
  -H 'Content-Type: application/json' \
  -d '{"vectors": {"": {"memory": "cold"}},
       "hnsw_config": {"memory": "cached"},
       "quantization_config": {"turbo": {"bits": "bits8", "memory": "pinned"}}}'
```

Wait for indexing and quantization to finish before measuring. Keep the
original vectors: rescoring needs them. The compressed copy is about one
quarter of float32 vector size, but it is additional storage, not fourfold
total disk savings. Cold originals can still enter the OS page cache, so
this profile does not impose a hard RAM limit. Measure warm and cold
latency and the full workload, not only isolated query timings.

Validation on five vector sets (16,916–20,000 points, 512–3,072 dimensions)
at a 1 GiB limit completed 10,240 requests without errors. Compared with
cached float32 at ef=128, this profile used 2–20% less peak memory including
file cache, with no lower recall of exact top-20 neighbors on any set.
Sequential p95 increased by 0.4–1.1 ms; concurrency-four p95 differed by
less than 0.3 ms. This compares complete profiles, not quantization alone,
and measures neighbor fidelity, not answer accuracy or a production guarantee.

To undo the storage profile, restore the collection's previous vector and
HNSW memory settings and set `quantization_config` to `"Disabled"`.
Unset `hnsw_ef` too if the previous query-depth behavior is required.
MnemoStack does not change collection storage automatically.
