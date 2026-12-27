"""Answer generation — inference layer on top of hybrid recall.

Synthesizes concise factual answers from retrieved memories, with explicit
confidence scoring and source citations. Designed to be honest about
uncertainty: low confidence → caller should fall back to raw evidence.
"""

from __future__ import annotations

import json
import logging
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from functools import partial
from typing import TYPE_CHECKING, Any, cast

from ..embeddings.roles import embed_documents_via, embed_queries_via
from ..llm.base import LLMProvider, LLMResponse
from ..observability import counter, histogram
from .deadline import Deadline, get_deadline, start_deadline
from .inference_retry import decompose_query, merge_results, should_retry
from .recaller import RecallResult
from .specificity import detect_placeholders, resolve_specificity
from .tokens import TokenCounter, apply_token_budget, sum_tokens
from .trace import ChildTrace, RecallTrace

logger = logging.getLogger(__name__)

# Default per-memory preview for unbudgeted prompts.
_MEMORY_PREVIEW_CHARS = 400
# Per-memory preview for the unbudgeted main answer prompt.
_MAIN_ANSWER_PREVIEW_CHARS = 1200


def _expired(trace: RecallTrace | None) -> bool:
    if (
        trace is not None
        and get_deadline(trace) is not None
        and cast(Deadline, get_deadline(trace)).expired()
    ):
        trace.mark("recall:deadline")
        return True
    return False


def _generate_llm(llm: LLMProvider, prompt: str, *, trace=None, **kwargs) -> LLMResponse:
    if trace is None or get_deadline(trace) is None:
        return llm.generate(prompt, **kwargs)
    response = cast(Deadline, get_deadline(trace)).run(
        lambda: llm.generate(prompt, **kwargs),
        LLMResponse(text="", error="recall deadline exceeded"),
        on_timeout=lambda: trace.mark("recall:deadline"),
    )
    return response


class _IncompleteListExtraction(RuntimeError):
    """Retain extracted items without treating a partial pool as complete."""

    def __init__(self, items: list[str], contributing: list[RecallResult]):
        super().__init__("list extraction incomplete")
        self.items = items
        self.contributing = contributing


def _display_ts(ts: Any, numeric_unit: str = "auto") -> str:
    """Render a payload timestamp for the answer prompt.

    Accepts every shape a (possibly foreign) collection stores — ISO string,
    datetime, epoch seconds/ms — an int must render as its date, not
    AttributeError the whole /answer request. Keeps the time of day when it
    carries information; a bare date or an exact-midnight timestamp renders as
    date-only. Unparseable values fall back to their first 10 characters (the
    historical behavior for non-ISO strings).
    """
    from .validity import parse_payload_instant

    dt = parse_payload_instant(ts, numeric_unit=numeric_unit)
    if dt is None:
        return str(ts)[:10]
    if (dt.hour, dt.minute, dt.second) == (0, 0, 0):
        return dt.strftime("%Y-%m-%d")
    return dt.strftime("%Y-%m-%d %H:%M")

if TYPE_CHECKING:
    from .recaller import Recaller

# Scripts written without word separators: word-boundary regexes never match
# inside running text there (adjacent characters are all \w). Hiragana,
# Katakana, CJK ideographs (ext. A + unified + compatibility), Hangul, Thai.
_NONSPACED_SCRIPT_RE = re.compile(
    "[\u3040-\u30ff"  # Hiragana, Katakana
    "\u3400-\u4dbf"  # CJK ideographs extension A
    "\u4e00-\u9fff"  # CJK unified ideographs
    "\uf900-\ufaff"  # CJK compatibility ideographs
    "\uac00-\ud7af"  # Hangul syllables
    "\u0e00-\u0e7f]"  # Thai
)

_CONFIDENCE_RULES = """After your answer, on a NEW line, output ONLY:
CONFIDENCE: <float 0.0-1.0>

Where:
- 1.0 = directly stated in one memory
- 0.7-0.9 = clear inference from multiple memories
- 0.4-0.6 = partial/uncertain
- 0.0-0.3 = weak or contradictory evidence"""

_DEFAULT_PROMPT = """Answer a question based on retrieved memories.

MEMORIES:
{context}

RULES:
1. Answer with the SHORTEST factual answer possible. No filler, no sentence form.
2. For list questions (what kinds of, who are, which ones): list ALL mentioned items, comma-separated. Be exhaustive.
3. For date questions (when): absolute date (e.g. "7 May 2023", "2022").
   CRITICAL: convert relative time against the TIMESTAMP of the memory that mentions it.
   - "[2023-02-25] I met Jean yesterday" → event date is 24 February 2023 (session date MINUS 1)
   - "[2023-01-08] I joined the group last week" → event date is the week before 1 January 2023 (ONE WEEK before session date)
   - "[2023-03-13] Grandma passed away last week" → event is the week before 6 March 2023
   - "[2023-05-08] I went to the group yesterday" → 7 May 2023
   If the question asks "when", NEVER return the memory's own timestamp when that memory uses words like "yesterday", "last week", "a few weeks ago", "the week before" — subtract the implied interval first.
   Prefer the phrasing the ground truth likely uses (e.g. "December 2022" vs "1 January 2023" — if the event was in the previous month, answer with the month-year of the event, not the session date that describes it).
4. For identity/label questions: exact label, no explanation.
5. If multiple memories contradict, prefer the most recent one.
6. If the memories genuinely don't contain an answer, reply: "Not in memory."
   For hypothetical or inference questions ("might be", "would be", "likely", "probably", "what if"): attempt a reasonable inference from available evidence rather than defaulting to "Not in memory." Only say "Not in memory" when there is truly zero relevant context.
7. If the answer requires inference from multiple memories, do it. For cross-hop questions ("common between X and Y", "what do both..."), connect facts from different memories before answering.
8. NO meta commentary, NO explanation, JUST the answer.

After your answer, on a NEW line, output ONLY:
CONFIDENCE: <float 0.0-1.0>

Where:
- 1.0 = directly stated in one memory
- 0.7-0.9 = clear inference from multiple memories
- 0.4-0.6 = partial/uncertain
- 0.0-0.3 = weak or contradictory evidence

QUESTION: {query}

ANSWER:"""

_LIST_PROMPT = """Answer a list or count question based on retrieved memories.

MEMORIES:
{context}

RULES:
1. Answer with a COMPLETE list of ALL items from the memories matching the question.
2. Comma-separated. NO duplicates.
3. NO partial subsets — include EVERY mentioned item even if you're unsure.
4. Use specific names/labels, not vague placeholders ('home country' → exact country, 'that book' → title).
5. If you list 2 items but there might be more — keep scanning the memories first.
6. For count questions, count all matching distinct items after scanning all memories.
7. If multiple memories contradict, prefer the most recent one.
8. If the memories genuinely don't contain an answer, reply: "Not in memory."
9. NO meta commentary, NO explanation, JUST the answer.

{confidence_rules}

QUESTION: {query}

ANSWER:"""

_LIST_EXTRACT_PROMPT = """You will scan {n_memories} memories and extract ALL items matching the question.

QUESTION: {query}

MEMORIES:
{context}

INSTRUCTIONS:
1. Read EVERY memory. Don't skip.
2. Extract every distinct item that directly matches the question's predicate (e.g. 'pets' = animals owned, 'activities' = things actively done by the person, 'cities visited' = explicit travel destinations).
3. Return JSON: {{"items": ["item1", "item2", ...]}}
4. Each item must be:
   - Specific (use exact names, not 'her dog' → 'Luna')
   - Distinct (no duplicates or near-duplicates like 'cat' and 'cats')
   - Directly supported by memory text (don't infer or generalize)
5. If question asks for a count rather than list — still return all items, count derived from list length.
6. If no items match — return {{"items": []}}

JSON_OUTPUT:"""

_LIST_FINALIZE_PROMPT = """Format these extracted items as a final answer.

QUESTION: {query}

EXTRACTED ITEMS: {items}

RULES:
1. Output the items as a comma-separated list. NO filler.
2. For count questions: output just the number.
3. Use the exact specific names from the items list (no generalizations like 'her dog').
4. Do not invent items. Do not omit items.

ANSWER:"""

_INFERENCE_PROMPT = """Answer an inference question based on retrieved memories.

MEMORIES:
{context}

RULES:
1. This is an inference question (might be / would be / likely). Make a reasonable inference from any relevant evidence in the memories.
2. DO NOT answer 'Not in memory' if even partial evidence exists. Examples:
   - 'What might X's political leaning be?' → infer from values/causes they mention
   - 'Would Y be religious?' → infer from references/practices
   - 'Does Z prefer beach or mountains?' → infer from places they live/visit/discuss
3. Answer format: short answer + (if uncertain) qualifier like 'likely', 'probably', 'leans towards'.
4. Only say 'Not in memory' when there is ZERO relevant evidence at all.
5. If multiple memories contradict, prefer the most recent one.
6. NO meta commentary, NO explanation, JUST the answer.

{confidence_rules}

QUESTION: {query}

ANSWER:"""

_MULTIHOP_PROMPT = """Answer a multi-hop reasoning question based on retrieved memories.

MEMORIES:
{context}

RULES:
1. This is a multi-hop reasoning question requiring evidence from MULTIPLE memories. Do not answer from a single memory.
2. Connect facts from different sessions/dates/speakers before answering.
3. Be specific about WHO did WHAT and WHY when stating motivations or causes.
4. Answer in 1-2 sentences with key entities, actions, and reasons explicitly named.
5. If multiple aspects exist (e.g. 'what motivated X' has emotional + practical reasons), list both.
6. If the memories genuinely don't contain an answer, reply: "Not in memory."
7. NO meta commentary, NO explanation, JUST the answer.

{confidence_rules}

QUESTION: {query}

ANSWER:"""

_TEMPORAL_PROMPT = """Answer a temporal question based on retrieved memories.

MEMORIES:
{context}

RULES:
1. Answer with the SHORTEST factual answer possible. No filler, no sentence form.
2. For date questions: absolute date (e.g. "7 May 2023", "June 2022").
3. For relative phrases ('yesterday', 'last week', 'a few weeks ago'), compute event date from the memory's own session timestamp first.
   CRITICAL: convert relative time against the TIMESTAMP of the memory that mentions it.
   - "[2023-02-25] I met Jean yesterday" → event date is 24 February 2023 (session date MINUS 1)
   - "[2023-01-08] I joined the group last week" → event date is the week before 1 January 2023 (ONE WEEK before session date)
   - "[2023-03-13] Grandma passed away last week" → event is the week before 6 March 2023
   - "[2023-05-08] I went to the group yesterday" → 7 May 2023
   If the question asks "when", NEVER return the memory's own timestamp when that memory uses words like "yesterday", "last week", "a few weeks ago", "the week before" — subtract the implied interval first.
   Prefer the phrasing the ground truth likely uses (e.g. "December 2022" vs "1 January 2023" — if the event was in the previous month, answer with the month-year of the event, not the session date that describes it).
4. Always answer with absolute date (e.g. '7 May 2023', 'June 2022').
5. If multiple memories contradict, prefer the most recent one.
6. If the memories genuinely don't contain an answer, reply: "Not in memory."
7. NO meta commentary, NO explanation, JUST the answer.

{confidence_rules}

QUESTION: {query}

ANSWER:"""

_ADVERSARIAL_PROMPT = """Answer a question based on retrieved memories.

MEMORIES:
{context}

RULES:
1. This may be an adversarial question — the asked entity/fact might not exist in memories.
2. Answer 'Not in memory' UNLESS there is direct, specific, unambiguous evidence in the memories.
3. Do not infer for adversarial questions.
4. If multiple memories contradict, prefer the most recent one.
5. NO meta commentary, NO explanation, JUST the answer.

{confidence_rules}

QUESTION: {query}

ANSWER:"""

_PROMPT_BY_CATEGORY = {
    "list": _LIST_PROMPT,
    "count": _LIST_PROMPT,
    "temporal": _TEMPORAL_PROMPT,
    "multihop": _MULTIHOP_PROMPT,
    "inference": _INFERENCE_PROMPT,
    "adversarial": _ADVERSARIAL_PROMPT,
    "general": _DEFAULT_PROMPT,
}

# Placeholders each overridable prompt must contain (see prompt_overrides).
_OVERRIDE_PLACEHOLDERS = {
    "list": ("{context}", "{query}"),
    "count": ("{context}", "{query}"),
    "temporal": ("{context}", "{query}"),
    "multihop": ("{context}", "{query}"),
    "inference": ("{context}", "{query}"),
    "adversarial": ("{context}", "{query}"),
    "general": ("{context}", "{query}"),
    "list_extract": ("{context}", "{query}"),
    "list_finalize": ("{query}", "{items}"),
}

_MONTH_PATTERN = (
    r"jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|"
    r"jul(?:y)?|aug(?:ust)?|sep(?:tember)?|sept|oct(?:ober)?|"
    r"nov(?:ember)?|dec(?:ember)?"
)


def classify_question(query: str) -> str:
    """Classify a question shape for answer prompt routing.

    The classifier is intentionally conservative: recognizable high-precision
    patterns route to specialized prompts; ambiguous questions fall back to
    ``general`` to preserve legacy behavior.
    """
    q = re.sub(r"\s+", " ", query.strip().lower())
    if not q:
        return "general"

    if re.search(
        r"\b(something never mentioned|never mentioned|not mentioned|"
        r"made[- ]?up|fictional|nonexistent|does not exist)\b",
        q,
    ) and re.match(r"^(what|which|who|where|when|how)\b", q):
        return "adversarial"

    if re.search(r"\b(how many|count)\b", q):
        return "count"

    if re.match(
        r"^(what are|list|name all|who are|what kinds of|what events|"
        r"what activities|what symbols|what items)\b",
        q,
    ) or re.match(
        r"^which (?:cities|places|locations|countries|books|movies|films|"
        r"events|activities|symbols|items|people|members|pets)\b",
        q,
    ):
        return "list"

    if re.search(
        r"\b(both|common between|across (?:sessions|dates|speakers|memories)|"
        r"what was the connection between|"
        r"what motivated|what did .+ take away from|what do .+ and .+|"
        r"what did .+ and .+ both|how does .+ compare to .+)\b",
        q,
    ):
        return "multihop"

    if re.search(
        r"\b(when|what year|which year|what month|which month|what date|"
        r"which date)\b",
        q,
    ) or re.match(rf"^in ({_MONTH_PATTERN}|20(?:20|21|22|23|24))\b", q):
        return "temporal"

    if (
        re.search(
            r"\b(would|likely|probably|what if|do you think|"
            r"what kind of person)\b",
            q,
        )
        or re.search(r"\bmight\b(?!['’]ve)", q)
        or re.search(
            r"\bwhat(?:'s| is) their (?:likely |probable )?(?:political )?leaning\b",
            q,
        )
    ):
        return "inference"

    return "general"


@dataclass
class Answer:
    """Synthesized answer with provenance.

    `tokens_used` is the token usage the LLM provider reported for the
    generation call(s) that produced this answer's text (semantics are
    provider-specific — e.g. total tokens vs output-only) and `None` when
    the provider reports nothing or the text was assembled without an LLM
    call. When the specificity resolver rewrites the text, its usage is
    added on top of the draft's. Preliminary calls (classification,
    extraction batches, retries that were discarded) are not included.
    """

    text: str
    confidence: float
    sources: list[str] = field(default_factory=list)
    raw: str = ""
    error: str | None = None
    tokens_used: int | None = None
    #: Estimated text tokens of the memory pool that produced the final
    #: answer. The retry paths can swap in a freshly recalled pool, so this
    #: may differ from an estimate over the memories the caller passed in.
    context_tokens_estimate: int | None = None
    #: The memory pool that actually produced the answer — the same pool the
    #: estimate above measures. After an accepted retry it is the merged
    #: retry pool, which can contain points the CALLER never saw: a caller
    #: that accounts for what its memories were used for (access recording)
    #: needs the pool, not just the estimate. Appended at the tail; Answer
    #: may be constructed positionally.
    context_memories: list[RecallResult] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return self.error is None


class _UsageTrackingLLM(LLMProvider):
    """Pass-through LLM wrapper that sums reported `tokens_used` across calls.

    Per-call object, never stored on the generator — the generator instance
    is shared across server worker threads, so usage must not accumulate in
    instance state (same race the reranker fallback signal had).
    """

    def __init__(self, llm: LLMProvider, trace: RecallTrace | None = None):
        self._llm = llm
        self._trace = trace
        self.tokens_used: int | None = None

    def generate(self, prompt, max_tokens=200, temperature=0.0):
        resp = _generate_llm(
            self._llm, prompt, trace=self._trace,
            max_tokens=max_tokens, temperature=temperature,
        )
        used = getattr(resp, "tokens_used", None)
        if used is not None:
            self.tokens_used = (self.tokens_used or 0) + used
        return resp

    @property
    def name(self) -> str:
        return getattr(self._llm, "name", "unknown")


class AnswerGenerator:
    """Generate concise answers from retrieved memories.

    Args:
        llm: LLM provider (usually Gemini Flash with thinkingBudget=0)
        max_memories: how many top memories to include in the prompt
        max_tokens: LLM output budget
        confidence_threshold: callers can use .should_fallback(answer) to decide
    """

    def __init__(
        self,
        llm: LLMProvider,
        max_memories: int = 15,
        max_tokens: int = 200,
        confidence_threshold: float = 0.5,
        prompt_template: str | None = None,
        category_aware_prompts: bool = True,
        list_extract_mode: bool = False,
        specificity_resolver: bool = True,
        inference_retry: bool = True,
        recaller: Recaller | None = None,
        retry_with_expansion: bool = False,
        expansion_llm: LLMProvider | None = None,
        prompt_overrides: dict[str, str] | None = None,
        abstention_text: str = "Not in memory.",
        question_classifier: Callable[[str], str] | None = None,
        *,
        # Keyword-only: AnswerGenerator is public API and some callers pass
        # the options above positionally — new options must not shift them.
        list_extract_batch_size: int = 40,
        list_finalize: str = "llm",
        context_fields: Sequence[str] | None = None,
        timestamp_key: str | None = None,
        timestamp_format: str | None = None,
        arm_depth: int | None = None,
    ):
        if arm_depth is not None and arm_depth < 1:
            raise ValueError("arm_depth must be >= 1")
        self.llm = llm
        self.max_memories = max_memories
        self.max_tokens = max_tokens
        self.confidence_threshold = confidence_threshold
        self.abstention_text = abstention_text
        self._custom_prompt_template = prompt_template is not None
        self.prompt_template = prompt_template or self._localize_abstention(_DEFAULT_PROMPT)
        # Built-in prompts instruct the LLM to reply with the literal English
        # marker; keep them in sync with the configured abstention text so a
        # localized deployment never gets "Not in memory." back from the
        # low-evidence path. User-supplied templates and prompt_overrides are
        # left verbatim — their authors write their own abstention line.
        self._builtin_prompts = {
            name: self._localize_abstention(template)
            for name, template in _PROMPT_BY_CATEGORY.items()
        }
        self.category_aware_prompts = category_aware_prompts
        self.list_extract_mode = list_extract_mode
        if list_extract_batch_size < 1:
            raise ValueError("list_extract_batch_size must be >= 1")
        if list_finalize not in ("llm", "verbatim"):
            raise ValueError('list_finalize must be "llm" or "verbatim"')
        self.list_extract_batch_size = list_extract_batch_size
        self.list_finalize = list_finalize
        # Payload fields projected into the answer context, e.g. ["author",
        # "amount"]. Projection affects only what the answer prompt SHOWS —
        # retrieval ranks by text, so content that must be findable (image
        # captions and the like) belongs in the text itself.
        self.context_fields: tuple[str, ...] = tuple(context_fields or ())
        #: Payload key holding each memory's timestamp — configurable so the
        #: dated context prefix works over a pre-existing collection's schema —
        #: and how its numeric values are read. When omitted, a supplied
        #: recaller's schema applies (a library caller shouldn't have to
        #: repeat what its recaller already knows).
        self.timestamp_key = (
            timestamp_key or getattr(recaller, "timestamp_key", None) or "timestamp"
        )
        self.timestamp_format = (
            timestamp_format or getattr(recaller, "timestamp_format", None) or "iso"
        )
        self.specificity_resolver = specificity_resolver
        self.inference_retry = inference_retry
        self.recaller = recaller
        self.arm_depth = arm_depth
        self.retry_with_expansion = retry_with_expansion
        self.expansion_llm = expansion_llm
        self.question_classifier = question_classifier or classify_question
        self.prompt_overrides = dict(prompt_overrides or {})
        for name, template in self.prompt_overrides.items():
            placeholders = _OVERRIDE_PLACEHOLDERS.get(name)
            if placeholders is None:
                raise ValueError(
                    f"unknown prompt override {name!r}; "
                    f"valid names: {sorted(_OVERRIDE_PLACEHOLDERS)}"
                )
            missing = [ph for ph in placeholders if ph not in template]
            if missing:
                raise ValueError(
                    f"prompt override {name!r} must contain {missing} placeholders"
                )

    def _localize_abstention(self, template: str) -> str:
        """Swap the literal English abstention marker for the configured one."""
        if self.abstention_text == "Not in memory.":
            return template
        return template.replace("Not in memory.", self.abstention_text).replace(
            "Not in memory", self.abstention_text
        )

    @staticmethod
    def _cap_memories(
        memories: list[RecallResult],
        token_budget: int | None,
        token_counter: TokenCounter | None,
    ) -> list[RecallResult]:
        if token_budget is None:
            return memories
        capped, _ = apply_token_budget(memories, token_budget, token_counter)
        return capped

    def generate(
        self,
        query: str,
        memories: list[RecallResult],
        recall_filters: dict[str, object] | None = None,
        category: str | None = None,
        *,
        token_budget: int | None = None,
        token_counter: TokenCounter | None = None,
        include_invalidated: bool = False,
        as_of: str | None = None,
        tenant: str | None = None,
        trace: RecallTrace | None = None,
    ) -> Answer:
        """Synthesize answer from retrieved memories.

        `trace` shares a recall deadline with retrieval and answer retries.
        When absent, a recaller with `overall_deadline` starts a new budget.

        `category` overrides the classifier for this call — pass it when
        the caller routes question classes itself. For a persistent custom
        router, pass `question_classifier=` to the constructor instead (the
        built-in classifier's patterns are English).
        Valid values: the keys of the category prompt map ("list", "count",
        "temporal", "multihop", "inference", "adversarial", "general").

        `token_budget` caps the total text tokens of the memories fed to any
        LLM prompt this call makes — including the fresh sub-recalls of the
        expansion/inference retry paths, which would otherwise bypass a
        budget the caller applied to `memories` up front (see
        `apply_token_budget` for the trimming contract).

        With a finite budget, selected memory text is rendered in full.
        Without a budget, the main answer prompt shows up to 1,200 characters
        of each memory. Retries and list extraction show up to 400. A caller
        that already trimmed memories must still pass its budget here to
        enable full-text rendering.
        The default token counter is heuristic. Metadata, query, instructions,
        and output tokens are not included; callers must reserve provider
        context space for them. This is not a model-input size guarantee.

        `include_invalidated` / `as_of` must match the validity view the
        caller used to fetch `memories`: the expansion/inference retry paths
        run fresh sub-recalls, so without threading these a point-in-time
        (`as_of`) retry would answer from default-current memories instead of
        the requested historical view.

        `tenant` scopes only the retry paths' fresh sub-recalls to that tenant.
        The primary answer is generated from the `memories` you pass in, so the
        **caller** must have already scoped those to the tenant (e.g. via
        `recall_flow(..., tenant=...)`); `tenant` here does not re-filter them.
        """
        from ..synthesis import _innermost_recaller

        trace = start_deadline(_innermost_recaller(self.recaller), trace)
        trace_kw = {"trace": trace} if get_deadline(trace) is not None else {}
        counter("mnemostack.answer.calls", 1)
        memories = self._cap_memories(memories, token_budget, token_counter)

        if category is not None and category not in _PROMPT_BY_CATEGORY:
            raise ValueError(
                f"unknown category {category!r}; valid: {sorted(_PROMPT_BY_CATEGORY)}"
            )

        prompt_template = self.prompt_template
        explicit_category = category
        category = explicit_category or "general"
        if self.category_aware_prompts:
            if explicit_category is None:
                category = self.question_classifier(query)
                if category not in _PROMPT_BY_CATEGORY:
                    # fail-open: a misbehaving custom classifier must not
                    # break answer generation
                    category = "general"
            counter(
                "mnemostack.answer.question_category",
                1,
                labels={"category": category},
            )
            if not self._custom_prompt_template:
                prompt_template = self.prompt_overrides.get(
                    category, self._builtin_prompts[category]
                )

        if not memories:
            counter("mnemostack.answer.empty_memory", 1)
            answer = Answer(
                text=self.abstention_text,
                confidence=0.0,
                sources=[],
                raw="",
            )
        elif self.list_extract_mode and category in {"list", "count"}:
            try:
                answer = self._generate_list_extract(
                    query, memories, category, token_counter=token_counter,
                    budgeted_context=token_budget is not None,
                    **trace_kw,
                )
            except _IncompleteListExtraction as exc:
                counter("mnemostack.answer.list_extract_incomplete", 1)
                return Answer(
                    text=", ".join(exc.items) if category == "list" else "",
                    confidence=0.0,
                    sources=self._sources_for_items(exc.items, exc.contributing),
                    error="list extraction incomplete",
                    context_tokens_estimate=sum_tokens(memories, token_counter),
                    context_memories=list(memories),
                )
        else:
            answer = self._generate_single_prompt(
                query=query,
                memories=memories[: self.max_memories],
                prompt_template=prompt_template,
                budgeted_context=token_budget is not None,
                preview_chars=_MAIN_ANSWER_PREVIEW_CHARS,
                **trace_kw,
            )

        specificity_memories = memories
        if (
            self.retry_with_expansion
            and self.recaller is not None
            and should_retry(
                answer.text,
                answer.confidence,
                low_confidence_threshold=0.5,
                abstention_text=self.abstention_text,
            )
            and not _expired(trace)
        ):
            answer, specificity_memories = self._retry_with_expansion_answer(
                query=query,
                memories=memories,
                draft=answer,
                prompt_template=prompt_template,
                recall_filters=recall_filters,
                token_budget=token_budget,
                token_counter=token_counter,
                include_invalidated=include_invalidated,
                as_of=as_of,
                tenant=tenant,
                **trace_kw,
            )
        elif (
            self.category_aware_prompts
            and self.inference_retry
            and category == "inference"
            and self.recaller is not None
            and should_retry(answer.text, answer.confidence, abstention_text=self.abstention_text)
            and not _expired(trace)
        ):
            answer, specificity_memories = self._retry_inference_answer(
                query=query,
                memories=memories,
                draft=answer,
                prompt_template=prompt_template,
                recall_filters=recall_filters,
                token_budget=token_budget,
                token_counter=token_counter,
                include_invalidated=include_invalidated,
                as_of=as_of,
                tenant=tenant,
                **trace_kw,
            )
        answer = self._apply_specificity_resolver(
            query, answer, specificity_memories, category,
            **trace_kw,
        )
        # Report the context that actually produced the answer: after an
        # accepted retry that is the merged retry pool, not the caller's
        # memories. Successful list/count extraction walks the full pool and
        # sets the estimate itself; every other path (including extraction's
        # single-prompt fallback) prompts over at most max_memories.
        if answer.context_tokens_estimate is None:
            # Single-prompt paths: only this slice ever reached the LLM. The
            # retry paths return the WHOLE merged pool, but prompt over
            # `[:max_memories]` — reporting the rest would name memories
            # nothing read.
            prompted = specificity_memories[: self.max_memories]
            answer.context_tokens_estimate = sum_tokens(prompted, token_counter)
            if not answer.context_memories:
                answer.context_memories = list(prompted)
        elif not answer.context_memories:
            # Extraction set the estimate itself because it walked the FULL
            # pool in batches; there the whole pool really was read.
            answer.context_memories = list(specificity_memories)
        return answer

    async def generate_async(
        self,
        query: str,
        memories: list[RecallResult],
        recall_filters: dict[str, object] | None = None,
        category: str | None = None,
        *,
        token_budget: int | None = None,
        token_counter: TokenCounter | None = None,
        include_invalidated: bool = False,
        as_of: str | None = None,
        tenant: str | None = None,
        trace: RecallTrace | None = None,
    ) -> Answer:
        """Async wrapper around `generate`.

        Runs the blocking work (LLM calls, retry sub-recalls) in a worker
        thread so asyncio services are not blocked. Safe for concurrent calls
        on one generator: generation keeps no per-call state on the instance.
        """
        trace_kw = {"trace": trace} if trace is not None else {}
        import asyncio

        return await asyncio.to_thread(
            partial(
                self.generate,
                query,
                memories,
                recall_filters,
                category,
                token_budget=token_budget,
                token_counter=token_counter,
                include_invalidated=include_invalidated,
                as_of=as_of,
                tenant=tenant,
                **trace_kw,
            )
        )

    def _retry_with_expansion_answer(
        self,
        query: str,
        memories: list[RecallResult],
        draft: Answer,
        prompt_template: str,
        recall_filters: dict[str, object] | None = None,
        token_budget: int | None = None,
        token_counter: TokenCounter | None = None,
        include_invalidated: bool = False,
        as_of: str | None = None,
        tenant: str | None = None,
        trace: RecallTrace | None = None,
    ) -> tuple[Answer, list[RecallResult]]:
        """Retry low-confidence answers with expansion + HyDE vector RRF.

        *recall_filters* keeps the retry inside the same filtered scope as
        the primary recall — without it, a low-confidence first answer would
        let this path pull unfiltered hits from outside the scope.
        *include_invalidated* / *as_of* keep it inside the same validity view.
        """
        trace_kw = {"trace": trace} if get_deadline(trace) is not None else {}
        if self.expansion_llm is None or self.recaller is None or self.recaller.embedding is None:
            return draft, memories

        prompt = f"Rephrase this question 2 ways + give a hypothetical answer:\n{query}"
        with histogram("mnemostack.answer.llm_latency_ms"):
            resp = _generate_llm(self.expansion_llm, prompt, trace=trace, max_tokens=200)
        if not resp.ok:
            return draft, memories

        expanded_texts = self._parse_expansion_retry_text(resp.text)
        if len(expanded_texts) < 3:
            return draft, memories

        # The parsed expansion is [rephrase, rephrase, hypothetical answer]
        # (prompt order): the rephrases are QUERIES, but the hypothetical is a
        # HyDE-style synthetic DOCUMENT — it must be embedded in the document
        # space or an asymmetric profile would put it on the wrong side.
        deadline = get_deadline(trace)

        def embed():
            vectors = embed_queries_via(self.recaller.embedding, [query, *expanded_texts[:2]])
            if deadline is None or not deadline.expired():
                vectors.extend(embed_documents_via(self.recaller.embedding, [expanded_texts[2]]))
            return vectors

        try:
            vectors: list[list[float]] = embed() if deadline is None else deadline.run(
                embed, [], on_timeout=lambda: cast(RecallTrace, trace).mark("recall:deadline")
            )
        except Exception as exc:
            logger.warning("Answer retry embedding failed (%s); keeping draft", type(exc).__name__)
            return draft, memories
        vectors = [v for v in vectors if v]
        if not vectors or _expired(trace):
            return draft, memories

        # search_many filters each vector's list for validity and trims before
        # RRF, so a stale hit recurring across expanded vectors can't be boosted
        # into the merged context ahead of a valid single-vector hit.
        tkw: dict[str, Any] = {"tenant": tenant} if tenant is not None else {}
        if self.arm_depth is not None:
            tkw["vector_limit"] = self.arm_depth

        def search():
            return self.recaller.search_many(
                vectors,
                limit=self.max_memories,
                filters=dict(recall_filters) if recall_filters is not None else None,
                include_invalidated=include_invalidated,
                as_of=as_of,
                **tkw,
            )

        merged_memories: list[RecallResult] = search() if deadline is None else deadline.run(
            search, [], on_timeout=lambda: cast(RecallTrace, trace).mark("recall:deadline")
        )
        # The fresh sub-recall bypassed any budget the caller applied to the
        # primary memories; re-cap before this pool reaches another prompt.
        merged_memories = self._cap_memories(merged_memories, token_budget, token_counter)
        if not merged_memories:
            return draft, memories

        retry_answer = self._generate_single_prompt(
            query=query,
            memories=merged_memories[: self.max_memories],
            prompt_template=prompt_template,
            budgeted_context=token_budget is not None,
            preview_chars=_MEMORY_PREVIEW_CHARS,
            **trace_kw,
        )
        if retry_answer.ok:
            return retry_answer, merged_memories
        return draft, memories

    @staticmethod
    def _parse_expansion_retry_text(raw: str) -> list[str]:
        """Extract two rephrases and one hypothetical answer from loose LLM text."""
        lines = []
        for line in raw.splitlines():
            line = line.strip()
            if not line:
                continue
            line = re.sub(r"^[-*\d.)\s]+", "", line).strip()
            line = re.sub(
                r"^(?:rephrase|question|hypothetical answer|answer)\s*\d*\s*[:：-]\s*",
                "",
                line,
                flags=re.IGNORECASE,
            ).strip()
            if line:
                lines.append(line.strip('"'))
        if len(lines) >= 3:
            return lines[:3]
        parts = [p.strip(' -\t\n\r"') for p in re.split(r"[;\n]+", raw) if p.strip()]
        return parts[:3]

    def _retry_inference_answer(
        self,
        query: str,
        memories: list[RecallResult],
        draft: Answer,
        prompt_template: str,
        recall_filters: dict[str, object] | None,
        token_budget: int | None = None,
        token_counter: TokenCounter | None = None,
        include_invalidated: bool = False,
        as_of: str | None = None,
        tenant: str | None = None,
        trace: RecallTrace | None = None,
    ) -> tuple[Answer, list[RecallResult]]:
        """Retry low-confidence inference answers with decomposed evidence queries."""
        trace_kw = {"trace": trace} if get_deadline(trace) is not None else {}
        if self.recaller is None:
            return draft, memories
        if trace is not None and get_deadline(trace) is not None:
            sub_queries: list[str] = cast(Deadline, get_deadline(trace)).run(
                lambda: decompose_query(query, self.llm), [],
                on_timeout=lambda: trace.mark("recall:deadline"),
            )
        else:
            sub_queries = decompose_query(query, self.llm)
        if not sub_queries:
            return draft, memories

        sub_results: list[list[RecallResult]] = []
        tkw: dict[str, Any] = {"tenant": tenant} if tenant is not None else {}
        if self.arm_depth is not None:
            tkw.update(vector_limit=self.arm_depth, bm25_limit=self.arm_depth)
        for sub_query in sub_queries:
            if _expired(trace):
                break
            if get_deadline(trace) is not None:
                tkw["trace"] = ChildTrace(deadline=get_deadline(trace))
            try:
                # Keep sub-recalls inside the same filtered scope AND validity
                # view the caller used, so an as_of retry stays point-in-time.
                sub_results.append(
                    self.recaller.recall(
                        sub_query,
                        limit=10,
                        filters=dict(recall_filters) if recall_filters is not None else None,
                        include_invalidated=include_invalidated,
                        as_of=as_of,
                        **tkw,
                    )
                )
            except Exception as exc:
                logger.warning("Inference sub-recall failed (%s); keeping available evidence", type(exc).__name__)
                sub_results.append([])
            child = tkw.get("trace")
            if child is not None and "recall:deadline" in child.degraded:
                cast(RecallTrace, trace).mark("recall:deadline")

        merged_memories = merge_results(memories, *sub_results)
        # Decomposed sub-recalls bypassed any caller-applied budget; re-cap
        # before the merged pool reaches another prompt.
        merged_memories = self._cap_memories(merged_memories, token_budget, token_counter)
        if not merged_memories:
            return draft, memories

        retry_answer = self._generate_single_prompt(
            query=query,
            memories=merged_memories[: self.max_memories],
            prompt_template=prompt_template,
            budgeted_context=token_budget is not None,
            preview_chars=_MEMORY_PREVIEW_CHARS,
            **trace_kw,
        )
        if (
            retry_answer.ok
            and "not in memory" not in retry_answer.text.lower()
            and self.abstention_text.lower() not in retry_answer.text.lower()
            and retry_answer.confidence >= 0.5
        ):
            return retry_answer, merged_memories
        return draft, memories

    def _apply_specificity_resolver(
        self,
        query: str,
        answer: Answer,
        memories: list[RecallResult],
        category: str,
        trace: RecallTrace | None = None,
    ) -> Answer:
        trace_kw = {"trace": trace} if get_deadline(trace) is not None else {}
        if (
            not self.specificity_resolver
            or not self.category_aware_prompts
            or category == "adversarial"
            or not answer.ok
        ):
            return answer
        if not detect_placeholders(answer.text) or _expired(trace):
            return answer

        # Track the resolver's own LLM usage: when it rewrites the text, the
        # returned answer was produced by draft + resolver calls together, so
        # reporting only the draft's tokens would underreport.
        tracking_llm = _UsageTrackingLLM(
            self.llm, **trace_kw
        )
        rewritten = resolve_specificity(
            query=query,
            draft_answer=answer.text,
            candidate_memories=memories[: self.max_memories],
            llm=tracking_llm,
            timestamp_key=self.timestamp_key,
            timestamp_format=self.timestamp_format,
        )
        if rewritten == answer.text:
            return answer
        answer.text = rewritten
        if tracking_llm.tokens_used is not None:
            answer.tokens_used = (answer.tokens_used or 0) + tracking_llm.tokens_used
        return answer

    def _generate_list_extract(
        self,
        query: str,
        memories: list[RecallResult],
        category: str = "list",
        token_counter: TokenCounter | None = None,
        *,
        budgeted_context: bool = False,
        trace: RecallTrace | None = None,
    ) -> Answer:
        trace_kw = {"trace": trace} if get_deadline(trace) is not None else {}
        extracted = self._extract_items_over_pool(
            query, memories, budgeted_context=budgeted_context,
            **trace_kw,
        )
        if extracted is not None and not extracted[0] and not _expired(trace):
            # The pool is non-empty but extraction found nothing. Extraction
            # is the lossy, non-deterministic step (not retrieval) — give it
            # one more pass before abstaining.
            counter("mnemostack.answer.list_extract_empty_retry", 1)
            extracted = self._extract_items_over_pool(
                query, memories, budgeted_context=budgeted_context,
                **trace_kw,
            )
        if extracted is None or not extracted[0]:  # every batch failed / still empty
            # The single-prompt fallback sees only max_memories; leave the
            # context estimate unset so generate() reports that smaller pool,
            # not the full pool extraction failed to use.
            return self._fallback_list_answer(
                query, memories, budgeted_context=budgeted_context,
                **trace_kw,
            )
        items, contributing = extracted

        # Extraction walked the FULL pool in batches — that is the context
        # that produced whatever answer the paths below assemble.
        pool_tokens = sum_tokens(memories, token_counter)

        sources = self._sources_for_items(items, contributing)

        if self.list_finalize == "verbatim":
            # Deterministic assembly straight from the extracted items: no
            # second LLM pass to paraphrase or distort them (a real failure
            # mode on non-English corpora).
            text = str(len(items)) if category == "count" else ", ".join(items)
            return Answer(
                text=text,
                confidence=0.8,
                sources=sources,
                raw="",
                context_tokens_estimate=pool_tokens,
            )

        finalize_template = self.prompt_overrides.get(
            "list_finalize", self._localize_abstention(_LIST_FINALIZE_PROMPT)
        )
        finalize_prompt = finalize_template.format(query=query, items=json.dumps(items))
        with histogram("mnemostack.answer.llm_latency_ms"):
            final_resp = _generate_llm(
                self.llm, finalize_prompt, trace=trace, max_tokens=self.max_tokens
            )
        if not final_resp.ok or not final_resp.text.strip():
            # The extract pass already produced verified items — losing them
            # to a re-generation fallback discards correct data and, with
            # localized prompts, can leak a default-language answer. Format
            # deterministically instead: a count for count questions, the
            # comma-joined items otherwise.
            counter("mnemostack.answer.list_finalize_fallback", 1)
            text = str(len(items)) if category == "count" else ", ".join(items)
            return Answer(
                text=text,
                confidence=0.6,
                sources=sources,
                raw=final_resp.text,
                # The failed finalizer call did not produce this text (it is
                # assembled deterministically from the extracted items), so
                # its usage would misattribute a discarded call.
                tokens_used=None,
                context_tokens_estimate=pool_tokens,
            )

        return Answer(
            text=final_resp.text.strip(),
            confidence=0.8,
            sources=sources,
            raw=final_resp.text,
            tokens_used=getattr(final_resp, "tokens_used", None),
            context_tokens_estimate=pool_tokens,
        )

    def _sources_for_items(
        self, items: list[str], contributing: list[RecallResult]
    ) -> list[str]:
        """Source attribution for extracted items.

        The extract output carries no item→memory mapping, so provenance is
        recovered by matching the item as a whole word/phrase (boundary-
        anchored, so a short item like "Ann" doesn't claim a memory that
        only says "annual"): memories that contain an extracted item are
        cited first. Without this, `_extract_sources`' truncation could
        cite unrelated early memories of a contributing batch while
        dropping the one that actually holds the answer. Items the LLM
        paraphrased (no literal match) fall back to batch order.
        """
        matched_ids: set[int] = set()
        # Items can be extracted from projected payload fields too (the
        # context line shows them) — match against the same content the LLM
        # saw, not just the memory text.
        lowered = [(m, self._provenance_haystack(m)) for m in contributing]
        per_item: list[list[RecallResult]] = []
        for item in items:
            needle = item.lower().strip()
            if not needle:
                continue
            pattern = re.compile(rf"(?<!\w){re.escape(needle)}(?!\w)")
            item_matches: list[RecallResult] = []
            for memory, text in lowered:
                if id(memory) not in matched_ids and pattern.search(text):
                    matched_ids.add(id(memory))
                    item_matches.append(memory)
            if not item_matches and _NONSPACED_SCRIPT_RE.search(needle):
                # Non-spaced scripts (CJK, Thai): adjacent characters count
                # as \w, so a correct phrase never matches with boundaries.
                # Plain containment for these items only — spaced-script
                # items keep the boundary requirement ("Ann" must not claim
                # "annual").
                for memory, text in lowered:
                    if id(memory) not in matched_ids and needle in text:
                        matched_ids.add(id(memory))
                        item_matches.append(memory)
            per_item.append(item_matches)
        # Round-robin across items: every item's FIRST supporting memory
        # outranks anyone's second mention, so one frequently-mentioned item
        # can't crowd the others out of the truncated source list.
        matched: list[RecallResult] = []
        for rank in range(max((len(m) for m in per_item), default=0)):
            for item_matches in per_item:
                if rank < len(item_matches):
                    matched.append(item_matches[rank])
        remainder = [m for m in contributing if id(m) not in matched_ids]
        return self._extract_sources(matched + remainder)

    @staticmethod
    def _render_field_value(value: object) -> str | None:
        """One rendering for projected payload values, shared by the context
        line and provenance matching — attribution must search exactly what
        the prompt showed, including the truncation."""
        if value is None or value == "":
            return None
        if isinstance(value, (list, tuple)):
            value = ", ".join(str(v) for v in value)
        rendered = str(value).replace("\n", " ")
        if len(rendered) > 100:
            rendered = rendered[:100] + "…"
        return rendered

    def _provenance_haystack(self, memory: RecallResult) -> str:
        """Lower-cased searchable content of a memory for item attribution:
        the text plus any projected context_fields values, mirroring what
        the extract prompt actually showed the LLM (same rendering, same
        truncation)."""
        parts = [memory.text or ""]
        for key in self.context_fields:
            rendered = self._render_field_value(memory.payload.get(key))
            if rendered is not None:
                parts.append(rendered)
        return "\n".join(parts).lower()

    def _extract_items_over_pool(
        self, query: str, memories: list[RecallResult], *, budgeted_context: bool = False,
        trace: RecallTrace | None = None,
    ) -> tuple[list[str], list[RecallResult]] | None:
        """Run the extract prompt over the WHOLE pool in batches.

        A single fixed window made extraction order-sensitive: a relevant
        memory below the cut silently never reached the LLM, and the pool
        order itself is non-deterministic (RRF over expanded queries).
        Walking every batch removes the order dependence — position in the
        pool no longer decides whether a memory is seen.

        Returns None when every batch failed (LLM error or unparseable
        output). Raises _IncompleteListExtraction when only some failed.
        Otherwise returns (items, contributing_memories) where items are
        merged across batches preserving first-seen order and the memories
        come from the batches that actually produced items — source
        attribution must point at the supporting batches, not the pool
        prefix (`_extract_sources` truncates, so an answer found deep in
        the pool would otherwise cite unrelated earlier memories).
        """
        template = self.prompt_overrides.get(
            "list_extract", self._localize_abstention(_LIST_EXTRACT_PROMPT)
        )
        merged: list[str] = []
        seen: set[str] = set()
        contributing: list[RecallResult] = []
        any_batch_ok = False
        failed_batches = 0
        for start in range(0, len(memories), self.list_extract_batch_size):
            if _expired(trace):
                if any_batch_ok:
                    raise _IncompleteListExtraction(merged, contributing)
                return None
            batch = memories[start : start + self.list_extract_batch_size]
            prompt = template.format(
                n_memories=len(batch),
                context=self._format_context(
                    batch, self.context_fields, self.timestamp_key, self.timestamp_format,
                    budgeted_context=budgeted_context,
                ),
                query=query,
            )
            with histogram("mnemostack.answer.llm_latency_ms"):
                resp = _generate_llm(self.llm, prompt, trace=trace, max_tokens=self.max_tokens)
            if not resp.ok:
                failed_batches += 1
                continue
            try:
                items = self._parse_extracted_items(resp.text)
            except (TypeError, ValueError, json.JSONDecodeError):
                failed_batches += 1
                continue
            any_batch_ok = True
            if items:
                contributing.extend(batch)
            for item in items:
                # Batches can't see each other's output, so the same item
                # may come back with different casing or spacing — dedupe on
                # a normalized key (counts use len(items)), keep the first
                # display form.
                key = " ".join(item.split()).casefold()
                if key not in seen:
                    seen.add(key)
                    merged.append(item)
        if not any_batch_ok:
            return None
        if failed_batches:
            raise _IncompleteListExtraction(merged, contributing)
        return merged, contributing

    def _fallback_list_answer(
        self,
        query: str,
        memories: list[RecallResult],
        *,
        budgeted_context: bool = False,
        trace: RecallTrace | None = None,
    ) -> Answer:
        trace_kw = {"trace": trace} if get_deadline(trace) is not None else {}
        answer = self._generate_single_prompt(
            query=query,
            memories=memories[: self.max_memories],
            prompt_template=self.prompt_overrides.get("list", self._builtin_prompts["list"]),
            budgeted_context=budgeted_context,
            preview_chars=_MEMORY_PREVIEW_CHARS,
            **trace_kw,
        )
        if answer.ok:
            answer.confidence = 0.3
        return answer

    def _generate_single_prompt(
        self,
        query: str,
        memories: list[RecallResult],
        prompt_template: str,
        *,
        budgeted_context: bool = False,
        preview_chars: int = _MEMORY_PREVIEW_CHARS,
        trace: RecallTrace | None = None,
    ) -> Answer:
        context = self._format_context(
            memories, self.context_fields, self.timestamp_key, self.timestamp_format,
            budgeted_context=budgeted_context,
            preview_chars=preview_chars,
        )
        prompt = prompt_template.format(
            context=context,
            query=query,
            confidence_rules=_CONFIDENCE_RULES,
        )

        with histogram("mnemostack.answer.llm_latency_ms"):
            resp = _generate_llm(self.llm, prompt, trace=trace, max_tokens=self.max_tokens)
        if not resp.ok:
            counter("mnemostack.answer.errors", 1)
            return Answer(
                text="",
                confidence=0.0,
                sources=[],
                raw="",
                error=resp.error,
                # getattr: duck-typed providers may return LLMResponse-like
                # objects without a usage field.
                tokens_used=getattr(resp, "tokens_used", None),
            )

        text, confidence = self._parse_response(resp.text)
        bucket = "high" if confidence >= 0.7 else ("medium" if confidence >= 0.4 else "low")
        counter("mnemostack.answer.by_confidence", 1, labels={"bucket": bucket})
        return Answer(
            text=text,
            confidence=confidence,
            sources=self._extract_sources(memories),
            raw=resp.text,
            tokens_used=getattr(resp, "tokens_used", None),
        )

    def should_fallback(self, answer: Answer) -> bool:
        """Whether caller should show raw memories instead of this answer."""
        if answer.error:
            return True
        return answer.confidence < self.confidence_threshold

    @staticmethod
    def _format_context(
        memories: list[RecallResult],
        context_fields: Sequence[str] = (),
        timestamp_key: str = "timestamp",
        timestamp_format: str = "iso",
        *,
        budgeted_context: bool = False,
        preview_chars: int = _MEMORY_PREVIEW_CHARS,
    ) -> str:
        """Render already selected memory text.

        Internal callers enable full text only after applying a finite
        memory-text budget. Without a budget, the main answer prompt shows
        up to 1,200 characters of each memory. Retries and list extraction
        show up to 400. This helper itself does not perform budget selection.
        """
        from .validity import numeric_unit_for

        unit = numeric_unit_for(timestamp_format)
        lines = []
        for i, m in enumerate(memories, 1):
            text = m.text.strip().replace("\n", " ")
            if not budgeted_context:
                text = text[:preview_chars]
            source = m.payload.get("source", "")
            ts = m.payload.get(timestamp_key)
            prefix = f"[{i}]"
            # `is not None` + non-empty, NOT truthiness: epoch 0 is a real
            # instant (1970-01-01) and must keep its date prefix.
            if ts is not None and ts != "":
                prefix = f"{prefix} [{_display_ts(ts, unit)}]"
            if source:
                prefix = f"{prefix} ({source})"
            for key in context_fields:
                rendered = AnswerGenerator._render_field_value(m.payload.get(key))
                if rendered is None:
                    continue  # a memory without the field renders without it
                prefix = f"{prefix} {key}={rendered}"
            lines.append(f"{prefix} {text}")
        return "\n".join(lines)

    @staticmethod
    def _extract_sources(memories: list[RecallResult]) -> list[str]:
        seen: set[str] = set()
        out: list[str] = []
        for m in memories:
            src = m.payload.get("source", "")
            if src and src not in seen:
                seen.add(src)
                out.append(src)
        return out[:5]

    @staticmethod
    def _parse_extracted_items(raw: str) -> list[str]:
        """Parse extraction-pass JSON into a clean item list."""
        data = json.loads(raw.strip())
        if not isinstance(data, dict):
            raise ValueError("extracted JSON must be an object")
        items = data.get("items")
        if not isinstance(items, list):
            raise ValueError("extracted JSON must contain an items list")
        seen: set[str] = set()
        out: list[str] = []
        for item in items:
            if not isinstance(item, str):
                continue
            item = item.strip()
            if not item or item in seen:
                continue
            seen.add(item)
            out.append(item)
        return out

    @staticmethod
    def _parse_response(raw: str) -> tuple[str, float]:
        """Extract answer and confidence from LLM output."""
        lines = raw.strip().split("\n")
        answer_lines: list[str] = []
        confidence = 0.5
        for line in lines:
            match = re.match(r"CONFIDENCE:\s*(-?[0-9.]+)", line.strip(), re.IGNORECASE)
            if match:
                try:
                    confidence = max(0.0, min(1.0, float(match.group(1))))
                except ValueError:
                    pass
            else:
                answer_lines.append(line)
        return "\n".join(answer_lines).strip(), confidence
