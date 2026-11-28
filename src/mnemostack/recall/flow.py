"""The canonical post-recall flow shared by every entry point.

CLI, HTTP and MCP used to assemble recall → pipeline → rerank → top-K →
vector-floor each in their own way, so the same query ranked differently
depending on the surface. This module is the single implementation.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from .deadline import get_deadline, isolate_results, start_deadline
from .tokens import TokenCounter, apply_token_budget
from .trace import ChildTrace, RecallTrace, apply_rerank_safe
from .validity import filter_by_tenant

if TYPE_CHECKING:
    from .pipeline import Pipeline
    from .recaller import Recaller, RecallResult
    from .reranker import RecallReranker


def recall_flow(
    recaller: Recaller,
    query: str,
    limit: int = 10,
    *,
    pipeline: Pipeline | None = None,
    reranker: RecallReranker | None = None,
    filters: dict[str, object] | None = None,
    trace: RecallTrace | None = None,
    token_budget: int | None = None,
    token_counter: TokenCounter | None = None,
    include_invalidated: bool = False,
    as_of: str | None = None,
    tenant: str | None = None,
    vector_limit: int | None = None,
    bm25_limit: int | None = None,
) -> list[RecallResult]:
    """Run hybrid recall plus the canonical post-processing chain.

    With a pipeline, recall fetches a wider raw pool (3x the requested
    limit, at least 30) so the ranking stages have candidates to work
    with; the reranker is applied fail-open via `apply_rerank_safe`; the
    result is cut to `limit` and vector-floor guarantees are re-applied
    after the cut. Without a pipeline this degrades to plain recall.

    `limit` is an output upper bound, not a guaranteed result count.
    In retriever mode, `vector_limit` sizes every arm, including the MCA
    prefilter. In legacy mode, `vector_limit` and `bm25_limit` size their
    respective arms. Arm limits default to 20 and are independent of the
    output limit. Explicit arm limits must be at least 1 and can widen the
    fused pool before pipeline/reranking.

    `reranker=None` means "no reranking requested" and leaves the trace
    untouched. A caller that *wanted* a reranker but could not build one
    should mark `reranker:unavailable` on the trace itself.

    `token_budget` trims the *final* order (after rerank, top-K cut and
    vector floor) to the ranked prefix whose total text tokens fit the
    budget — see `apply_token_budget` for the exact contract.

    `include_invalidated` / `as_of` control validity: by default stale
    facts are dropped from the candidate pool (before the pipeline) so
    they never influence ranking — see `Recaller.recall`.
    """
    if vector_limit is not None and vector_limit < 1:
        raise ValueError("vector_limit must be >= 1")
    if bm25_limit is not None and bm25_limit < 1:
        raise ValueError("bm25_limit must be >= 1")

    # Resolve the recaller's construction-time tenant HERE, not only inside
    # Recaller.recall: the pipeline stages (graph resurrection, IoR/Q-table
    # state) and the post-pipeline isolation backstop below all read this
    # variable, and a default applied only to the retrieval step would let
    # them run unscoped.
    # Duck-typed recallers are accepted here, so only a real string counts.
    if tenant is None:
        default = getattr(recaller, "default_tenant", None)
        if isinstance(default, str) and default:
            tenant = default
    # The graph stages check the real recaller behind any QueryExpander (one
    # guarded, cycle-aware unwrap shared with synthesis).
    from ..synthesis import _innermost_recaller

    caller_traced = trace is not None
    trace = start_deadline(_innermost_recaller(recaller), trace)

    raw_limit = max(limit * 3, 30) if pipeline is not None else limit
    arm_limits: dict[str, Any] = {}
    if vector_limit is not None:
        arm_limits["vector_limit"] = vector_limit
    if bm25_limit is not None:
        arm_limits["bm25_limit"] = bm25_limit
    if pipeline is not None or reranker is not None:
        raw_limit = max(raw_limit, vector_limit or 0, bm25_limit or 0)
    recalled = recaller.recall(
        query,
        limit=raw_limit,
        filters=filters,
        trace=trace,
        include_invalidated=include_invalidated,
        as_of=as_of,
        tenant=tenant,
        **arm_limits,
    )
    results = recalled
    if pipeline is not None:
        from .filters import result_passes_filters
        from .pipeline import Pipeline
        from .validity import numeric_unit_for

        _ts_key = getattr(recaller, "timestamp_key", "timestamp")
        _unit = numeric_unit_for(getattr(recaller, "timestamp_format", "iso"))

        def _in_scope(r) -> bool:
            # The caller's scope, as the filter and the backstop below apply
            # it: stage snapshots record only results inside it, checked
            # while each result's payload is at hand, so a stage-injected
            # record outside it never surfaces through the trace while an
            # in-scope one a later stage drops still shows as a loss.
            if tenant is not None and (r.payload or {}).get("tenant_id") != tenant:
                return False
            return not filters or result_passes_filters(
                r, filters, timestamp_key=_ts_key, numeric_unit=_unit
            )

        # The per-stage trace keywords go only to a traced call, so a Pipeline
        # subclass whose `apply` predates them keeps working untraced.
        trace_kw: dict[str, Any] = {}
        if trace is not None and (caller_traced or type(pipeline).apply is Pipeline.apply):
            trace_kw["trace"] = trace
            if tenant is not None or filters:
                trace_kw["trace_scope"] = _in_scope
        deadline = get_deadline(trace)
        if deadline is not None and deadline.expired():
            trace.mark("recall:deadline")
        else:
            results = pipeline.apply(
                query,
                results,
                as_of=as_of,
                include_invalidated=include_invalidated,
                tenant=tenant,
                # Graph stages check their graph together with the stores this
                # recaller read, under its allow_cross_tenant — the real recaller,
                # not a QueryExpander wrapping it.
                recaller=_innermost_recaller(recaller),
                **trace_kw,
            )
        if filters:
            # Pipeline stages may append candidates that never passed the
            # filtered retrievers (e.g. graph resurrection injects records
            # with no tenant/timestamp payload). Enforce the caller's scope
            # on the pipeline output too: anything that cannot be attributed
            # to the scope is dropped, not leaked.
            results = [
                r
                for r in results
                if result_passes_filters(
                    r, filters, timestamp_key=_ts_key, numeric_unit=_unit
                )
            ]
        # Tenant backstop AFTER the pipeline: the graph-resurrection stage can
        # inject graph records that carry no tenant_id and never passed the
        # tenant-scoped retrievers, so re-apply the isolation net here (recall's
        # own backstop ran before the pipeline).
        results = filter_by_tenant(results, tenant)
    if reranker is not None:
        deadline = get_deadline(trace)
        if deadline is None:
            results = apply_rerank_safe(reranker, query, results, trace)
        elif deadline.expired():
            trace.mark("recall:deadline")
        else:

            child = ChildTrace(deadline=deadline)
            memo: dict = {}
            to_rerank, to_floor = results, recalled

            def rerank():
                # Both copies are part of the bounded work: a large payload
                # or a slow `__deepcopy__` must not run outside the deadline.
                # The floor step below reads `recalled`. It must see the
                # nested values the reranker changed, as it does without a
                # deadline, so it gets the same copies through one memo.
                candidates = isolate_results(to_rerank, memo)
                floor_pool = isolate_results(to_floor, memo)
                return apply_rerank_safe(reranker, query, candidates, child), floor_pool

            completed = deadline.run(rerank, None, on_timeout=lambda: trace.mark("recall:deadline"))
            if completed is not None:
                results, recalled = completed
                trace.post_rerank = child.post_rerank
                for tag in child.degraded:
                    trace.mark(tag)
    results = results[:limit]
    # Nothing to clear here any more. The floor's claim is the score it
    # stamped (`floor_score`), so a stage that rescores a result retires
    # the claim by doing its own job — no one has to detect that a
    # re-ranking happened. This line used to try, twice, and both proxies
    # were wrong: a pipeline can be composed entirely of stages that do
    # not score (`ClassifyQuery` alone is a legal pipeline), and
    # `apply_rerank_safe` is fail-open, so a configured reranker that
    # raised leaves one present with nothing reranked (#169).
    apply_floor = getattr(recaller, "apply_vector_floor_after_rerank", None)
    if apply_floor is not None:
        results = apply_floor(results, recalled)
    if token_budget is not None:
        before_budget = results
        results, used = apply_token_budget(results, token_budget, token_counter)
        if trace is not None:
            trace.record_budget(
                before_budget, results, token_budget, used,
                recaller=recaller, tenant=tenant, filters=filters,
            )
    return results


async def recall_flow_async(
    recaller: Recaller,
    query: str,
    limit: int = 10,
    *,
    pipeline: Pipeline | None = None,
    reranker: RecallReranker | None = None,
    filters: dict[str, object] | None = None,
    trace: RecallTrace | None = None,
    token_budget: int | None = None,
    token_counter: TokenCounter | None = None,
    include_invalidated: bool = False,
    as_of: str | None = None,
    tenant: str | None = None,
    vector_limit: int | None = None,
    bm25_limit: int | None = None,
) -> list[RecallResult]:
    """Async wrapper around `recall_flow`.

    Runs the blocking recall stack (embedding calls, Qdrant HTTP, Memgraph
    Bolt, CPU-bound BM25, pipeline stages, LLM rerank) in a worker thread so
    asyncio services are not blocked. Same contract and results as
    `recall_flow`; the public signature stays stable if the internals ever
    switch to native-async retrievers.
    """
    import asyncio

    return await asyncio.to_thread(
        recall_flow,
        recaller,
        query,
        limit,
        pipeline=pipeline,
        reranker=reranker,
        filters=filters,
        trace=trace,
        token_budget=token_budget,
        token_counter=token_counter,
        include_invalidated=include_invalidated,
        as_of=as_of,
        tenant=tenant,
        vector_limit=vector_limit,
        bm25_limit=bm25_limit,
    )
