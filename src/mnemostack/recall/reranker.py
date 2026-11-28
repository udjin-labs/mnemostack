"""LLM-based reranker — reorders top retrieval results by relevance to query.

Uses a ranking prompt instead of embedding similarity. Works well for
queries where semantic similarity alone is too broad (e.g. 'when did X happen'
can match any mention of X, but only specific dates are actually relevant).
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, replace
from typing import Protocol

from ..llm.base import LLMProvider
from ..reranker_cache import RerankerCache
from .recaller import RecallResult

logger = logging.getLogger(__name__)

RERANK_MODE_RELEVANT_ONLY = "relevant_only"
RERANK_MODE_FULL_REORDER = "full_reorder"
RERANK_MODES = frozenset({RERANK_MODE_RELEVANT_ONLY, RERANK_MODE_FULL_REORDER})

#: The `ID=` label the prompt puts before each candidate, when a model
#: echoes it back in its answer.
_ID_LABEL = re.compile(r"^id=", re.IGNORECASE)

_RELEVANT_ONLY_PROMPT = """Rank these memories by how well they answer a query.

QUERY: {query}

MEMORIES:
{memories}

RULES:
1. Output ONLY a space-separated list of memory IDs, most relevant first.
2. Include only memories that are actually relevant (skip irrelevant ones).
3. If none are relevant, output: NONE
4. No explanation, no prose, just the IDs.

RELEVANT_IDS:"""

_FULL_REORDER_PROMPT = """Rank these memories by how well they answer a query.

QUERY: {query}

MEMORIES:
{memories}

RULES:
1. Output ONLY a space-separated list of ALL memory IDs, most relevant first.
2. Include every memory ID exactly once, even if some memories seem irrelevant.
3. Do not drop, skip, filter, or omit any IDs; downstream stages handle filtering.
4. If the memory list is empty, output: NONE
5. No explanation, no prose, just the IDs.

RANKED_IDS:"""


@dataclass
class RerankResult:
    """Reranked memory with new position."""

    result: RecallResult
    new_rank: int  # 0-indexed
    original_rank: int


class RecallReranker(Protocol):
    """Reranking interface shared by the serving surfaces."""

    def rerank(self, query: str, results: list[RecallResult], /) -> list[RecallResult]: ...


class Reranker:
    """Rerank retrieval results using an LLM.

    Args:
        llm: LLM provider (Gemini Flash works well with thinkingBudget=0)
        max_items: how many top-K to rerank (reranking all is expensive)
        max_tokens: minimum LLM output budget for rerank responses
        rerank_mode: prompt contract to use. Allowed values are
            "relevant_only" (default; model may return only relevant IDs) and
            "full_reorder" (model should return every candidate ID once).
            Final filtering is still performed by callers via their limit.
    """

    #: `rerank` returns the exact input list only when it keeps the original
    #: order as a fallback (LLM error, or no answered id matched a
    #: candidate) and a new list otherwise, so `apply_rerank_safe` marks the
    #: fallback on the trace instead of letting it pass as a rerank.
    fallback_keeps_input_object = True

    def __init__(
        self,
        llm: LLMProvider,
        max_items: int = 20,
        max_tokens: int = 200,
        cache_ttl: float = 300.0,
        rerank_mode: str = RERANK_MODE_RELEVANT_ONLY,
    ):
        self.llm = llm
        self.max_items = max_items
        self.max_tokens = max_tokens
        if rerank_mode not in RERANK_MODES:
            allowed = ", ".join(sorted(RERANK_MODES))
            raise ValueError(f"rerank_mode must be one of: {allowed}")
        self.rerank_mode = rerank_mode
        self.cache = RerankerCache(ttl_seconds=cache_ttl)

    def rerank(
        self,
        query: str,
        results: list[RecallResult],
    ) -> list[RecallResult]:
        """Rerank top results by LLM-judged relevance.

        Items beyond max_items stay at their original positions after reranked
        prefix. If LLM fails, original order is preserved.
        """
        if not results:
            return []
        head = results[: self.max_items]
        tail = results[self.max_items :]

        candidate_ids = [str(r.id) for r in results]
        cached = self.cache.get(query, candidate_ids)
        if cached is not None:
            logger.info(
                "reranker cache HIT (rate: %.1f%%, hits: %d)",
                self.cache.stats.hit_rate,
                self.cache.stats.hits,
            )
            # Copies, not the cached objects themselves. The entry lives
            # for `cache_ttl` and is handed to every request that repeats
            # this (query, id-set), so returning it by reference makes one
            # request's results another's: anything downstream that writes
            # to a result — the vector floor stamping an appended
            # candidate's score, a weak-recall retry writing fused scores —
            # would edit what a later request receives, and two concurrent
            # requests would edit it at once. `payload` and `sources` are
            # rebuilt too, since those are mutated in place as well.
            return [
                replace(r, payload=dict(r.payload or {}), sources=list(r.sources)) for r in cached
            ]

        prompt_ids = self._ordinal_ids(head)
        prompt = self._build_prompt(query, head, prompt_ids)
        effective_max_tokens = max(self.max_tokens, self._token_floor(len(head)))
        resp = self.llm.generate(prompt, max_tokens=effective_max_tokens, temperature=0.0)
        if not resp.ok:
            logger.warning("rerank failed, keeping original order: %s", resp.error)
            return results  # graceful fallback

        if self.rerank_mode == RERANK_MODE_RELEVANT_ONLY and self._says_none(resp.text):
            # A verdict the relevant_only prompt asks for ("nothing
            # relevant"), not a failure: the order stands, as a NEW list,
            # so it is not reported as a fallback. full_reorder allows NONE
            # only for an empty list, which never reaches the LLM, so there
            # it is a broken answer and falls back like one.
            return list(results)
        ranked_ids = self._parse_ids(resp.text)
        if not ranked_ids:
            logger.warning("rerank produced no usable ids, keeping original order")
            return results

        ordinal_map = {
            prompt_id: result for prompt_id, result in zip(prompt_ids, head, strict=True)
        }
        # Build id → result map. Keep this as a fallback so LLMs that drop
        # trailing segments (e.g. `MEMORY.md` instead of `MEMORY.md:45`) still
        # resolve to the right result.
        id_map = {str(r.id): r for r in head}

        def _resolve(rid: str) -> RecallResult | None:
            if rid in ordinal_map:
                return ordinal_map[rid]
            if rid in id_map:
                return id_map[rid]
            # Models sometimes echo the prompt's own label (`ID=R12:`); left
            # wrapped, no token resolves and the rerank silently keeps the
            # pipeline order. Unwrapped only after the exact lookups, so a
            # raw id that itself looks like a label still wins.
            bare = self._unlabel(rid)
            if bare != rid:
                if bare in ordinal_map:
                    return ordinal_map[bare]
                if bare in id_map:
                    return id_map[bare]
            # Bare numbers are not the R-prefixed labels sent to the model.
            # Only an exact numeric raw ID may resolve to a candidate.
            if bare.isdecimal():
                return None
            # Fuzzy fallback: longest full-id that starts with the candidate,
            # or that the candidate starts with. This catches composite ids
            # (paths / namespaced keys) when the LLM emits a shorter form.
            matches = [full for full in id_map if full.startswith(rid) or rid.startswith(full)]
            if len(matches) == 1:
                return id_map[matches[0]]
            if len(matches) > 1:
                # Prefer the longest match (most specific)
                matches.sort(key=len, reverse=True)
                return id_map[matches[0]]
            return None

        reordered: list[RecallResult] = []
        seen: set[str] = set()
        for rid in ranked_ids:
            r = _resolve(rid)
            if r is not None and str(r.id) not in seen:
                reordered.append(r)
                seen.add(str(r.id))
        if self.rerank_mode == RERANK_MODE_FULL_REORDER and len(reordered) < len(head) * 0.8:
            logger.warning(
                "rerank parsed %d of %d candidate ids",
                len(reordered),
                len(head),
            )
        if not reordered:
            logger.warning("rerank produced no usable ids, keeping original order")
            return results
        # Append results the LLM didn't rank (keeps them available)
        for r in head:
            if str(r.id) not in seen:
                reordered.append(r)
        reordered.extend(tail)

        # Copies on the way IN as well as out. `reordered` is the list this
        # call is about to return, and the caller writes to results — so
        # storing it directly hands the cache to the first caller's edits
        # and every later hit reads them, however carefully the hit path
        # copies afterwards.
        self.cache.put(
            query,
            candidate_ids,
            [replace(r, payload=dict(r.payload or {}), sources=list(r.sources)) for r in reordered],
        )
        logger.debug(
            "reranker cache MISS (rate: %.1f%%, misses: %d)",
            self.cache.stats.hit_rate,
            self.cache.stats.misses,
        )

        return reordered

    def _token_floor(self, candidate_count: int) -> int:
        if self.rerank_mode == RERANK_MODE_FULL_REORDER:
            return candidate_count * 10
        return candidate_count * 8

    @staticmethod
    def _ordinal_ids(results: list[RecallResult]) -> list[str]:
        raw_ids = {str(r.id) for r in results}
        # A raw id shaped like an echoed label (`ID=R0`) would make the
        # answer `ID=R0` ambiguous between that candidate and the one
        # labelled R0, so labels skip those shapes too.
        labelled_raw = {
            rid[3:].rstrip(":").lower() for rid in raw_ids if rid.lower().startswith("id=")
        }
        used: set[str] = set()
        prompt_ids: list[str] = []
        for i in range(len(results)):
            prefix = "R"
            prompt_id = f"{prefix}{i}"
            while prompt_id in raw_ids or prompt_id in used or prompt_id.lower() in labelled_raw:
                prefix += "R"
                prompt_id = f"{prefix}{i}"
            used.add(prompt_id)
            prompt_ids.append(prompt_id)
        return prompt_ids

    def _build_prompt(
        self,
        query: str,
        results: list[RecallResult],
        prompt_ids: list[str],
    ) -> str:
        lines = []
        for prompt_id, r in zip(prompt_ids, results, strict=True):
            text = r.text.strip().replace("\n", " ")[:300]
            lines.append(f"ID={prompt_id}: {text}")
        memories_str = "\n".join(lines)
        prompt_template = (
            _FULL_REORDER_PROMPT
            if self.rerank_mode == RERANK_MODE_FULL_REORDER
            else _RELEVANT_ONLY_PROMPT
        )
        return prompt_template.format(query=query, memories=memories_str)

    @staticmethod
    def _unlabel(token: str) -> str:
        """``ID=R12:`` -> ``R12``: the prompt's candidate label, echoed."""
        return _ID_LABEL.sub("", token).rstrip(":")

    @staticmethod
    def _says_none(raw: str) -> bool:
        """Whether the answer is the prompt's explicit ``NONE`` verdict
        (optionally after its ``RELEVANT_IDS:`` / ``RANKED_IDS:`` label, and
        possibly followed by prose, e.g. "NONE of these are relevant")."""
        first_line = raw.strip().split("\n", 1)[0]
        return (
            re.match(r"(?:(?:RELEVANT|RANKED)_IDS:?\s*)?NONE\b", first_line.strip(), re.I)
            is not None
        )

    @staticmethod
    def _parse_ids(raw: str) -> list[str]:
        """Extract IDs from LLM output like '3 7 1' or 'NONE'.

        IDs can be integers, strings, or composite forms (paths with slashes
        and colons, e.g. `notes/MEMORY.md:45` or `graph:alice-works-on-x`).

        The regex captures any run of non-whitespace, non-comma characters,
        which covers all forms we emit from Retrievers.
        """
        text = raw.strip()
        if text.upper().startswith("NONE"):
            return []
        # Take only the first line (LLM might add prose despite instructions)
        first_line = text.split("\n", 1)[0]
        # Split on whitespace / commas; keep composite tokens intact. A token
        # echoing the prompt's label form (`ID=R12:`) is kept as is here and
        # unwrapped at resolution (see `_unlabel`), so a raw id that itself
        # starts with `ID=` still resolves exactly.
        tokens = [t.strip().rstrip(".") for t in re.split(r"[\s,]+", first_line) if t.strip()]
        labels = {"RELEVANT_IDS", "RANKED_IDS", "NONE", ""}
        return [t for t in tokens if t.upper().rstrip(":") not in labels]
