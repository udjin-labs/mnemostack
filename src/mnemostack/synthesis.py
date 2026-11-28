"""Entity-centric knowledge synthesis.

The public ``synthesize`` entry point gathers evidence about one entity from
whatever recall backends are available, deduplicates near-identical chunks, and
returns a structured result that can be rendered as Markdown or JSON.
"""

from __future__ import annotations

import inspect
import json
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from typing import Any

from .ingest import stable_chunk_id
from .llm.base import LLMProvider
from .recall.recaller import Recaller, RecallResult
from .recall.retrievers import (
    BM25Retriever,
    MemgraphRetriever,
    Retriever,
    TemporalRetriever,
    VectorRetriever,
    chunk_filter_probe_via,
)
from .recall.validity import filter_by_tenant

_TIMESTAMP_KEYS = ("timestamp", "created_at", "date", "time")
_STOPWORDS = {
    "about",
    "after",
    "also",
    "and",
    "are",
    "because",
    "been",
    "but",
    "for",
    "from",
    "has",
    "have",
    "into",
    "its",
    "that",
    "the",
    "their",
    "them",
    "then",
    "there",
    "this",
    "was",
    "were",
    "with",
    "you",
    "your",
    "это",
    "как",
    "для",
    "или",
    "что",
    "она",
    "они",
    "его",
    "про",
    "на",
}


@dataclass
class SynthesisFact:
    """A single synthesized fact/evidence item."""

    text: str
    source: str
    timestamp: str | None = None
    relevance_score: float = 0.0
    subtopic: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_json(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "text": self.text,
            "source": self.source,
            "timestamp": self.timestamp,
            "relevance_score": self.relevance_score,
        }
        if self.subtopic:
            payload["subtopic"] = self.subtopic
        if self.metadata:
            payload["metadata"] = self.metadata
        return payload


@dataclass
class SynthesisResult:
    """Structured result returned by :func:`synthesize`."""

    entity: str
    facts: list[SynthesisFact]
    related_entities: list[str] = field(default_factory=list)
    timeline: list[SynthesisFact] = field(default_factory=list)
    summary: str | None = None

    def markdown(self) -> str:
        lines = [f"# {self.entity}", ""]
        if self.summary:
            lines.extend(["## Summary", self.summary.strip(), ""])

        lines.append("## Facts")
        if not self.facts:
            lines.append("(no facts found)")
        else:
            grouped: dict[str, list[SynthesisFact]] = defaultdict(list)
            has_subtopics = any(f.subtopic for f in self.facts)
            for fact in self.facts:
                grouped[fact.subtopic or "General"].append(fact)
            for topic, facts in grouped.items():
                if has_subtopics:
                    lines.extend(["", f"### {topic}"])
                for fact in facts:
                    meta = f"source={fact.source}, score={fact.relevance_score:.3f}"
                    if fact.timestamp:
                        meta += f", time={fact.timestamp}"
                    lines.append(f"- {fact.text} ({meta})")
        lines.append("")

        if self.related_entities:
            lines.append("## Related entities")
            for ent in self.related_entities:
                lines.append(f"- {ent}")
            lines.append("")

        if self.timeline:
            lines.append("## Timeline")
            for fact in self.timeline:
                lines.append(f"- {fact.timestamp}: {fact.text} ({fact.source})")
            lines.append("")

        return "\n".join(lines).rstrip() + "\n"

    def to_json(self) -> dict[str, Any]:
        return {
            "entity": self.entity,
            "facts": [f.to_json() for f in self.facts],
            "related_entities": list(self.related_entities),
            "timeline": [f.to_json() for f in self.timeline],
            "summary": self.summary,
        }


def synthesize(
    entity: str,
    sources: list[str] | None = None,
    format: str = "markdown",
    max_results: int = 50,
    llm_summarize: bool = False,
    **kwargs: Any,
) -> SynthesisResult:
    """Collect known information about ``entity`` into a structured summary.

    Backends are intentionally optional. Callers may pass ``recaller=...`` or
    ``retrievers=[...]`` directly, or pass components used to construct default
    retrievers (``embedding_provider``/``vector_store``, ``bm25_docs``,
    ``memgraph_uri``). Missing or failing backends are skipped.
    ``arm_depth`` sets the number of candidates per retrieval arm. It takes a
    positive integer and defaults to ``max_results`` when unset.
    """
    entity = entity.strip()
    if not entity:
        raise ValueError("entity must not be empty")
    if format not in {"markdown", "json"}:
        raise ValueError("format must be 'markdown' or 'json'")
    if max_results < 1:
        raise ValueError("max_results must be >= 1")
    arm_depth = kwargs.get("arm_depth")
    if arm_depth is not None and (
        isinstance(arm_depth, bool) or not isinstance(arm_depth, int) or arm_depth < 1
    ):
        raise ValueError("arm_depth must be a positive integer")

    source_filter = _normalize_sources(sources)
    recaller = _filter_recaller(
        kwargs.get("recaller"), source_filter
    ) or _build_recaller_from_kwargs(source_filter, kwargs)
    # One tenant for the whole report: the explicit argument, else the
    # supplied recaller's own scope. Both paths below run under it, and the
    # merged results are backstopped, so one report never mixes tenants.
    from .recall.recaller import CrossTenantRecallError

    explicit = kwargs.get("tenant")
    if isinstance(explicit, str) and not explicit.strip():
        # Same rule as Recaller.recall: an explicit blank scope is refused,
        # never treated as "no tenant" (which would fall back to a default).
        raise CrossTenantRecallError("blank tenant: synthesize(tenant=...) is empty")
    tenant = explicit or getattr(recaller, "default_tenant", None) or None
    # The synthesis-level opt-out governs a supplied recaller too: run a
    # shallow copy with the flag set, never mutate the caller's object.
    if kwargs.get("allow_cross_tenant") and recaller is not None:
        recaller = _with_cross_tenant_opt_out(recaller)
    depth = max_results if arm_depth is None else arm_depth
    raw_results = _query_recaller(
        recaller, entity, max_results, kwargs.get("filters"), tenant=tenant, depth=depth
    )
    raw_results.extend(
        _query_retrievers(
            kwargs.get("retrievers"),
            entity,
            depth,
            source_filter,
            kwargs.get("filters"),
            tenant=tenant,
            allow_cross_tenant=bool(
                kwargs.get(
                    "allow_cross_tenant",
                    getattr(_innermost_recaller(recaller), "allow_cross_tenant", False),
                )
            ),
        )
    )
    raw_results = [r for r in raw_results if _result_source_enabled(r, source_filter)]
    raw_results = filter_by_tenant(raw_results, tenant)

    # Schema resolution: explicit kwargs win; otherwise the SUPPLIED recaller
    # — or, in the documented retrievers=[...] construction, the first
    # schema-aware direct retriever — carries the schema the retrieval used,
    # and the facts/timeline must read the same keys.
    if recaller is not None:
        derived = {
            "text_key": getattr(recaller, "text_key", "text"),
            "timestamp_key": getattr(recaller, "timestamp_key", "timestamp"),
            "timestamp_format": getattr(recaller, "timestamp_format", "iso"),
        }
    else:
        from .recall.recaller import derive_payload_schema

        missing = tuple(
            f
            for f in ("text_key", "timestamp_key", "timestamp_format")
            if not kwargs.get(f)
        )
        derived = derive_payload_schema(list(kwargs.get("retrievers") or []), missing)
    text_key = str(kwargs.get("text_key") or derived.get("text_key", "text"))
    timestamp_key = str(kwargs.get("timestamp_key") or derived.get("timestamp_key", "timestamp"))
    timestamp_format = str(
        kwargs.get("timestamp_format") or derived.get("timestamp_format", "iso")
    )
    facts = _dedupe_facts(
        _facts_from_results(
            raw_results,
            text_key=text_key,
            timestamp_key=timestamp_key,
        ),
        max_results=max_results,
    )
    if len(facts) >= int(kwargs.get("cluster_min_results", 8)):
        _assign_subtopics(facts, entity)
    timeline = _timeline(facts, timestamp_format)
    related_entities = _related_entities(entity, raw_results, kwargs)
    summary = _summarize(entity, facts, related_entities, kwargs) if llm_summarize else None

    return SynthesisResult(
        entity=entity,
        facts=facts,
        related_entities=related_entities,
        timeline=timeline,
        summary=summary,
    )


async def synthesize_async(
    entity: str,
    sources: list[str] | None = None,
    format: str = "markdown",
    max_results: int = 50,
    llm_summarize: bool = False,
    **kwargs: Any,
) -> SynthesisResult:
    """Async wrapper around `synthesize`.

    Runs the blocking work (recall across backends, optional LLM summary) in
    a worker thread so asyncio services are not blocked. Same contract and
    result as `synthesize`.
    """
    import asyncio

    return await asyncio.to_thread(
        synthesize, entity, sources, format, max_results, llm_summarize, **kwargs
    )


def _normalize_sources(sources: list[str] | None) -> set[str] | None:
    if sources is None:
        return None
    aliases = {"graph": "memgraph"}
    return {aliases.get(s.lower(), s.lower()) for s in sources}


def _build_recaller_from_kwargs(
    source_filter: set[str] | None, kwargs: dict[str, Any]
) -> Recaller | None:
    retrievers: list[Retriever] = []
    embedding = kwargs.get("embedding_provider") or kwargs.get("embedding")
    vector_store = kwargs.get("vector_store")
    # Payload schema of a pre-existing collection — same kwargs the other
    # surfaces expose (text_key / timestamp_key / timestamp_format).
    text_key = kwargs.get("text_key", "text")
    timestamp_key = kwargs.get("timestamp_key", "timestamp")
    timestamp_format = kwargs.get("timestamp_format", "iso")
    if (
        _source_enabled("vector", source_filter)
        and embedding is not None
        and vector_store is not None
    ):
        retrievers.append(
            VectorRetriever(
                embedding=embedding,
                vector_store=vector_store,
                text_key=text_key,
                timestamp_key=timestamp_key,
                timestamp_format=timestamp_format,
            )
        )
    if _source_enabled("bm25", source_filter) and kwargs.get("bm25_docs"):
        retrievers.append(
            BM25Retriever(
                docs=list(kwargs["bm25_docs"]),
                timestamp_key=timestamp_key,
                timestamp_format=timestamp_format,
                tenant=kwargs.get("tenant"),
            )
        )
    memgraph_uri = kwargs.get("memgraph_uri")
    if _source_enabled("memgraph", source_filter) and (memgraph_uri or kwargs.get("graph_driver")):
        retrievers.append(
            MemgraphRetriever(
                uri=memgraph_uri or "bolt://localhost:7687",
                user=kwargs.get("memgraph_user", ""),
                password=kwargs.get("memgraph_password", ""),
                database=kwargs.get("memgraph_database"),
                driver=kwargs.get("graph_driver"),
                timeout=float(kwargs.get("graph_timeout", 5.0)),
                chunk_filter_probe=chunk_filter_probe_via(
                    vector_store,
                    timestamp_key=timestamp_key,
                    timestamp_format=timestamp_format,
                ),
            )
        )
    if (
        _source_enabled("temporal", source_filter)
        and embedding is not None
        and vector_store is not None
    ):
        retrievers.append(
            TemporalRetriever(
                embedding=embedding,
                vector_store=vector_store,
                text_key=text_key,
                timestamp_key=timestamp_key,
                timestamp_format=timestamp_format,
            )
        )
    if not retrievers:
        return None
    return Recaller(
        retrievers=retrievers,
        text_key=text_key,
        timestamp_key=timestamp_key,
        timestamp_format=timestamp_format,
        default_tenant=kwargs.get("tenant"),
        allow_cross_tenant=bool(kwargs.get("allow_cross_tenant", False)),
    )


#: The "bm25" source selector is an UMBRELLA for the configured lexical arm:
#: whatever recall.text_search chose (in-process BM25, the Qdrant-gated dense
#: retriever, or sparse scoring) answers to it — operators select "the lexical
#: arm", not an implementation name.
_LEXICAL_SOURCE_ALIASES = {"bm25", "sparse"}


def _expand_source_filter(source_filter: set[str] | None) -> set[str] | None:
    if source_filter is not None and "bm25" in source_filter:
        return set(source_filter) | _LEXICAL_SOURCE_ALIASES
    return source_filter


def _source_enabled(name: str, source_filter: set[str] | None) -> bool:
    source_filter = _expand_source_filter(source_filter)
    if source_filter is None:
        return True
    # Custom arms may carry suffixed names; the base is the selectable family.
    return name in source_filter or name.partition(":")[0] in source_filter


def _filter_recaller(recaller: Any, source_filter: set[str] | None) -> Any:
    if recaller is None or source_filter is None:
        return recaller
    retrievers = getattr(recaller, "retrievers", None)
    if not retrievers:
        return recaller
    filtered = [
        retr
        for retr in retrievers
        if _source_enabled(str(getattr(retr, "name", "")).lower(), source_filter)
    ]
    clone = Recaller(
        retrievers=filtered,
        overall_deadline=getattr(recaller, "overall_deadline", None),
        rrf_k=getattr(recaller, "rrf_k", 60),
        retriever_weights=getattr(recaller, "retriever_weights", None),
        adaptive_weights=getattr(recaller, "adaptive_weights", False),
        # The rebuilt recaller must carry the ORIGINAL's payload schema — a
        # source filter must not silently reset a foreign-collection mount.
        text_key=getattr(recaller, "text_key", "text"),
        timestamp_key=getattr(recaller, "timestamp_key", "timestamp"),
        timestamp_format=getattr(recaller, "timestamp_format", "iso"),
        # ... and the ORIGINAL's tenant scope, for the same reason: a source
        # filter must not silently widen a tenant-scoped recaller to all
        # tenants (or re-arm the fail-closed guard the caller opted out of).
        default_tenant=getattr(recaller, "default_tenant", None),
        allow_cross_tenant=getattr(recaller, "allow_cross_tenant", False),
    )
    # The clone's tenant probe asks exactly the kept arms' collections: each
    # collection-backed arm declares its own store (BM25 loaded from Qdrant
    # included), so an arm filtered out no longer vetoes the recall.
    return clone


def _result_source_enabled(result: RecallResult, source_filter: set[str] | None) -> bool:
    if source_filter is None:
        return True
    source_filter = _expand_source_filter(source_filter) or source_filter
    sources = {str(s).lower() for s in (getattr(result, "sources", []) or [])}
    # Suffixed custom arm sources select by their base family name too.
    sources |= {s.partition(":")[0] for s in sources}
    if "graph" in source_filter:
        source_filter = {*source_filter, "memgraph"}
    return bool(sources & source_filter)


def _innermost_recaller(recaller: Any) -> Any:
    """The object a chain of QueryExpander wrappers finally delegates to —
    where the fail-closed guard runs and its opt-out lives. Only real
    QueryExpander instances are unwrapped (a mock or proxy that fabricates
    a ``.recaller`` attribute is not a wrapper), and a cycle stops the walk."""
    from .recall.expansion import QueryExpander

    seen: set[int] = set()
    while isinstance(recaller, QueryExpander) and id(recaller) not in seen:
        seen.add(id(recaller))
        inner = getattr(recaller, "recaller", None)
        if inner is None:  # e.g. a spec'd mock: isinstance holds, no instance field
            break
        recaller = inner
    return recaller


def _with_cross_tenant_opt_out(recaller: Any, _seen: frozenset[int] = frozenset()) -> Any:
    """A copy of ``recaller`` whose fail-closed guard is opted out — the flag
    set where the guard actually runs. QueryExpander wrappers are copied
    level by level and the flag lands on the copy of the innermost object;
    the caller's objects are never mutated. On a duck-typed recaller without
    a guard the flag is inert."""
    import copy

    from .recall.expansion import QueryExpander

    clone: Any = copy.copy(recaller)
    inner = getattr(recaller, "recaller", None)
    if isinstance(recaller, QueryExpander) and inner is not None and id(recaller) not in _seen:
        clone.recaller = _with_cross_tenant_opt_out(inner, _seen | {id(recaller)})
    else:
        clone.allow_cross_tenant = True
    return clone


def _query_recaller(
    recaller: Any,
    entity: str,
    max_results: int,
    filters: dict[str, Any] | None,
    *,
    tenant: str | None = None,
    depth: int | None = None,
) -> list[RecallResult]:
    if recaller is None:
        return []
    from .recall.recaller import CrossTenantRecallError

    depth = max_results if depth is None else depth
    # Duplicate facts may occupy multiple fused ranks before synthesis dedupes them.
    pool_limit = max(max_results, depth)
    tkw: dict[str, Any] = {"tenant": tenant} if tenant is not None else {}
    kwargs = {
        "limit": pool_limit,
        "vector_limit": depth,
        "bm25_limit": depth,
        "filters": filters,
        **tkw,
    }
    try:
        # The wrapper is what gets called, so its own signature decides.
        parameters = inspect.signature(recaller.recall, follow_wrapped=False).parameters
    except Exception:
        pass
    else:
        accepts_kwargs = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in parameters.values())
        if not accepts_kwargs:
            kwargs = {
                key: value
                for key, value in kwargs.items()
                if key in parameters
                and parameters[key].kind
                in (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)
            }
        if tkw and "tenant" not in kwargs:
            return []
        try:
            return list(recaller.recall(entity, **kwargs))
        except CrossTenantRecallError:
            raise
        except Exception:
            return []
    try:
        return list(recaller.recall(entity, **kwargs))
    except CrossTenantRecallError:
        raise
    except TypeError:
        if tkw:
            # A recaller that cannot take the scope must not run unscoped.
            return []
        try:
            return list(recaller.recall(entity, limit=pool_limit, filters=filters))
        except CrossTenantRecallError:
            raise
        except TypeError:
            try:
                return list(recaller.recall(entity, limit=pool_limit))
            except CrossTenantRecallError:
                raise
            except Exception:
                return []
        except Exception:
            return []
    except Exception:
        return []


def _query_retrievers(
    retrievers: list[Any] | None,
    entity: str,
    max_results: int,
    source_filter: set[str] | None,
    filters: dict[str, Any] | None,
    *,
    tenant: str | None = None,
    allow_cross_tenant: bool = False,
) -> list[RecallResult]:
    """Query caller-supplied retrievers directly — under the same tenant
    rules as the recaller path: the fail-closed guard when unscoped, the
    tenant handed only to arms that can enforce it (others are skipped),
    and the isolation backstop on the merged output."""
    from .recall.recaller import graph_read_ok, refuse_tenantless
    from .recall.validity import filter_by_tenant

    # Same family-aware matching as the recaller path: a suffixed
    # custom suffixed arms remain part of their lexical family
    # the "bm25" umbrella selects. Filter FIRST, so the guard below probes
    # exactly the collections this synthesis will read.
    enabled = [
        r
        for r in retrievers or []
        if _source_enabled(str(getattr(r, "name", "")).lower(), source_filter)
    ]
    if not enabled:
        return []
    gate: tuple[Any, frozenset[int]] = ("allowed", frozenset())
    if tenant is None:
        gate = refuse_tenantless(enabled, allow_cross_tenant=allow_cross_tenant)
    results: list[RecallResult] = []
    for retr in enabled:
        tkw: dict[str, Any] = {}
        if tenant is not None:
            if not getattr(retr, "accepts_tenant", False):
                continue  # cannot enforce the scope — same rule as the recaller
            tkw["tenant"] = tenant
        elif not allow_cross_tenant and not graph_read_ok(retr, *gate):
            continue  # a graph the guard's probe did not prove single-tenant
        try:
            results.extend(retr.search(entity, limit=max_results, filters=filters, **tkw))
        except TypeError:
            if tkw:
                continue  # a scoped arm that rejects `tenant` must not run unscoped
            try:
                results.extend(retr.search(entity, limit=max_results))
            except Exception:
                continue
        except Exception:
            continue
    return filter_by_tenant(results, tenant)


def _facts_from_results(
    results: list[RecallResult],
    *,
    text_key: str = "text",
    timestamp_key: str = "timestamp",
) -> list[SynthesisFact]:
    facts: list[SynthesisFact] = []
    for result in results:
        text = (getattr(result, "text", "") or "").strip()
        if not text:
            continue
        sources = list(getattr(result, "sources", []) or [])
        payload = dict(getattr(result, "payload", {}) or {})
        source = ",".join(sources) or str(payload.get("source") or "unknown")
        facts.append(
            SynthesisFact(
                text=text,
                source=source,
                timestamp=_extract_timestamp(payload, timestamp_key=timestamp_key),
                relevance_score=float(getattr(result, "score", 0.0) or 0.0),
                metadata={
                    "id": getattr(result, "id", None),
                    **_safe_metadata(payload, text_key=text_key),
                },
            )
        )
    facts.sort(key=lambda f: f.relevance_score, reverse=True)
    return facts


def _extract_timestamp(payload: dict[str, Any], *, timestamp_key: str = "timestamp") -> str | None:
    # The configured schema key wins; the legacy candidates stay as fallbacks
    # so mixed corpora keep their timeline.
    for key in (timestamp_key, *_TIMESTAMP_KEYS):
        value = payload.get(key)
        if value is not None and value != "":
            return str(value)
    return None


def _safe_metadata(payload: dict[str, Any], *, text_key: str = "text") -> dict[str, Any]:
    # Exclude the chunk text under WHATEVER key the schema stores it — a
    # foreign text_key would otherwise duplicate the full text into metadata.
    return {
        k: v
        for k, v in payload.items()
        if k not in {"text", text_key} and isinstance(v, (str, int, float, bool, type(None)))
    }


def _dedupe_facts(facts: list[SynthesisFact], max_results: int) -> list[SynthesisFact]:
    kept: list[SynthesisFact] = []
    seen_hashes: set[str] = set()
    for fact in facts:
        normalized = _normalize_text(fact.text)
        if not normalized:
            continue
        content_id = stable_chunk_id("synthesis", 0, normalized)
        if content_id in seen_hashes:
            continue
        if any(_similar(normalized, _normalize_text(existing.text)) for existing in kept):
            continue
        seen_hashes.add(content_id)
        kept.append(fact)
        if len(kept) >= max_results:
            break
    return kept


def _normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower())


def _similar(a: str, b: str, threshold: float = 0.92) -> bool:
    if not a or not b:
        return False
    if a in b or b in a:
        return min(len(a), len(b)) / max(len(a), len(b)) > 0.75
    matcher = SequenceMatcher(None, a, b)
    if matcher.real_quick_ratio() < threshold:
        return False
    if matcher.quick_ratio() < threshold:
        return False
    return matcher.ratio() >= threshold


def _assign_subtopics(facts: list[SynthesisFact], entity: str) -> None:
    entity_tokens = set(_tokens(entity))
    for fact in facts:
        tokens = [t for t in _tokens(fact.text) if t not in entity_tokens and t not in _STOPWORDS]
        if not tokens:
            fact.subtopic = "General"
            continue
        counts = Counter(tokens)
        fact.subtopic = counts.most_common(1)[0][0].capitalize()


def _tokens(text: str) -> list[str]:
    return re.findall(r"[\w@-]+", text.lower(), flags=re.UNICODE)


def _timeline(facts: list[SynthesisFact], timestamp_format: str = "iso") -> list[SynthesisFact]:
    stamped = [f for f in facts if f.timestamp]
    return sorted(stamped, key=lambda f: _timestamp_sort_key(f.timestamp, timestamp_format))


def _timestamp_sort_key(timestamp: str | None, timestamp_format: str = "iso") -> tuple[int, str]:
    if not timestamp:
        return (1, "")
    raw = timestamp.strip()
    # Any stored domain (ISO, numeric epoch string) sorts chronologically —
    # numerics read in the CONFIGURED unit; a non-instant string keeps its raw
    # lexicographic slot, as before.
    from .recall.validity import numeric_unit_for, parse_payload_instant

    dt = parse_payload_instant(raw, numeric_unit=numeric_unit_for(timestamp_format))
    if dt is not None:
        return (0, dt.isoformat())
    return (0, raw)


def _related_entities(
    entity: str, results: list[RecallResult], kwargs: dict[str, Any]
) -> list[str]:
    provider = kwargs.get("related_entity_provider")
    if provider is not None:
        try:
            return _unique_strings(provider(entity), exclude={entity})
        except Exception:
            return []
    related: list[str] = []
    for result in results:
        sources = {s.lower() for s in (getattr(result, "sources", []) or [])}
        payload = dict(getattr(result, "payload", {}) or {})
        if "memgraph" not in sources and payload.get("source") != "memgraph":
            continue
        text = getattr(result, "text", "") or ""
        related.extend(re.findall(r"->\s*([^;\n]+)", text))
        name = payload.get("name")
        if name:
            related.append(str(name))
    return _unique_strings(related, exclude={entity})


def _unique_strings(values: Any, exclude: set[str]) -> list[str]:
    excluded = {v.lower() for v in exclude}
    out: list[str] = []
    seen: set[str] = set()
    for value in values or []:
        text = str(value).strip()
        if not text or text.lower() in excluded or text.lower() in seen:
            continue
        seen.add(text.lower())
        out.append(text)
    return out


def _summarize(
    entity: str,
    facts: list[SynthesisFact],
    related_entities: list[str],
    kwargs: dict[str, Any],
) -> str | None:
    llm: LLMProvider | None = kwargs.get("llm")
    if llm is None:
        return None
    evidence = "\n".join(f"- {f.text}" for f in facts[:20])
    related = ", ".join(related_entities[:20]) or "none"
    prompt = (
        "Summarize known information about the entity below using only the provided evidence. "
        "Be concise and factual.\n\n"
        f"Entity: {entity}\nRelated entities: {related}\nEvidence:\n{evidence}\n\nSummary:"
    )
    try:
        response = llm.generate(
            prompt,
            max_tokens=int(kwargs.get("summary_max_tokens", 300)),
            temperature=float(kwargs.get("summary_temperature", 0.0)),
        )
    except Exception:
        return None
    if getattr(response, "error", None):
        return None
    text = (getattr(response, "text", "") or "").strip()
    return text or None


def dumps(result: SynthesisResult, format: str = "markdown") -> str:
    """Render a synthesis result for callers that want a string."""
    if format == "markdown":
        return result.markdown()
    if format == "json":
        return json.dumps(result.to_json(), ensure_ascii=False, indent=2)
    raise ValueError("format must be 'markdown' or 'json'")


__all__ = ["SynthesisFact", "SynthesisResult", "synthesize", "dumps"]
