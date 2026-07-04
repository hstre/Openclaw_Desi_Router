"""Deterministic decision engine for the OpenClaw DESi gateway.

DESi discipline: **the decision is a pure function of the request** — no LLM,
no network, no clock. That keeps every decision replay-stable, unit-testable
and auditable (same request → same decision → same audit hash).

Reused from the vendored ``desi_router`` package instead of reinventing:

* ``desi_router.policy.classify``    — deterministic, regex-based task classing
  (date_math / unit_conversion / math_arithmetic / code_audit /
  scientific_claim / memory_recall / general).
* ``desi_router.router.EpistemicRouter`` + ``routing_table.json`` — empirically
  measured model choice + retrieval strategy for the task classes DESi has
  actually benchmarked. The gateway surfaces that pick as ``model_hint``.
* ``desi_router.governance.modes`` mode vocabulary — the gateway's
  ``state_slice`` / ``guarded`` / ``ask_user`` / retrieval semantics map 1:1
  onto the governance router's epistemic modes.

Ordered rules, most-cautious first (mirrors ``governance.modes.select_mode``):
  1. irreversible external side effect            -> block
  2. other external side effect                   -> verify (verify_before_action)
  3. email / calendar / file write                -> guarded (ask_before_action)
  4. ambiguous request                            -> ask_user
  5. task covered by a deterministic tool         -> no_llm
  6. memory recall over long noisy history        -> cheap_model + state_slice
  7. evidence-lookup / scientific claim           -> retrieve_first (+ verifier)
  8. code audit                                   -> cheap_model + full context
  9. trivial short factual question               -> small_model
 10. everything else                              -> cheap_model + minimal
"""
from __future__ import annotations

import re

from desi_router.policy import classify
from desi_router.router import EpistemicRouter, RouteRequest
from integrations.openclaw_desi_gateway.schemas import GatewayDecision, GatewayRequest

# --- token estimation --------------------------------------------------------
# Deliberately crude (chars/4). Good enough for *relative* savings estimates in
# shadow mode; replace via GatewayConfig.token_estimator if you have a real
# tokenizer.
CHARS_PER_TOKEN = 4


def estimate_tokens(text: str) -> int:
    return max(1, len(text) // CHARS_PER_TOKEN) if text else 0


# Task classes the vendored deterministic tools cover exactly ($0, no LLM).
TOOL_COVERED = ("date_math", "unit_conversion", "math_arithmetic")

# Task classes with measured cells in desi_router/routing_table.json.
TABLE_CLASSES = ("memory_recall", "code_audit", "scientific_claim")

# Requested models we consider "expensive" for downgrade accounting. Substring
# match on the model id, lowercase.
STRONG_MODEL_MARKERS = ("opus", "gpt-5", "gpt-4o", "o3", "sonnet", "pro", "large")

# Irreversible / high-blast-radius cues in an intended external action.
_IRREVERSIBLE = re.compile(
    r"\b(delete|drop|wipe|erase|destroy|transfer|payment|pay\b|wire|purchase|buy|"
    r"deploy|publish|broadcast|all users|production|prod\b|irreversibl)",
    re.IGNORECASE,
)

# Vague-reference cues for ask_user: short message, unresolved pronoun, nothing
# in candidate context to resolve it against.
_VAGUE = re.compile(
    r"\b(it|this|that|them|the thing|the usual|you know|somehow|whatever)\b",
    re.IGNORECASE,
)

_CODE_REVIEW_VERB = re.compile(
    r"\b(audit|review|find (any )?bugs?|security (issue|vulnerabilit)|"
    r"correctness bug|injection)\b",
    re.IGNORECASE,
)

_QUESTION_WORDS = re.compile(
    r"^(what|who|when|where|which|how (much|many|tall|old|far|long)|is|are|was|were|does|do|did)\b",
    re.IGNORECASE,
)

_STOPWORD_STR = (
    "the a an and or of to in on for with is are was were be been do does did "
    "i you he she it we they my your this that these those what when where "
    "who how why me him her us them"
)
_STOPWORDS = frozenset(_STOPWORD_STR.split())

# Prompt-token budgets per context policy. ``full`` means "no gateway cap".
CONTEXT_BUDGETS = {
    "none": 0,
    "minimal": 1_000,
    "state_slice": 2_000,
    "retrieval": 4_000,
    "full": 0,  # 0 = uncapped, see _budget_for
}

# Default model hints per gateway mode when the empirical routing table has no
# measured cell for the task class. Overridable via GatewayConfig.
DEFAULT_MODEL_HINTS = {
    "small_model": "meta-llama/llama-3.2-3b-instruct",
    "cheap_model": "google/gemini-2.5-flash-lite",
    "strong_model": None,  # keep the caller's requested model
}

_LONG_HISTORY_ITEMS = 6
_TRIVIAL_MAX_TOKENS = 60


def _keywords(text: str) -> set[str]:
    return {
        w
        for w in re.findall(r"[a-zA-Z0-9À-ſ]{3,}", text.lower())
        if w not in _STOPWORDS
    }


def _overlap_score(query_kw: set[str], item: str) -> float:
    if not query_kw:
        return 0.0
    item_kw = _keywords(item)
    if not item_kw:
        return 0.0
    return len(query_kw & item_kw) / len(query_kw)


def is_ambiguous(req: GatewayRequest) -> bool:
    """Vague short request with nothing in context to resolve it against."""
    msg = req.user_message.strip()
    if not msg:
        return True
    words = msg.split()
    if len(words) > 8:
        return False
    if not _VAGUE.search(msg):
        return False
    # A vague pronoun is fine if history/context can plausibly resolve it.
    return not req.history and not req.candidate_context


def is_trivial(req: GatewayRequest, task_class: str) -> bool:
    """Short self-contained factual question, no context needed."""
    if task_class != "general":
        return False
    msg = req.user_message.strip()
    if estimate_tokens(msg) > _TRIVIAL_MAX_TOKENS:
        return False
    if req.candidate_context or req.intended_action.has_side_effect:
        return False
    return bool(_QUESTION_WORDS.match(msg))


def needs_retrieval_lookup(req: GatewayRequest) -> bool:
    """RAG-shaped: the question references documents/knowledge-base material."""
    cue = re.compile(
        r"\b(docs?|documentation|knowledge base|wiki|policy|handbook|manual|"
        r"according to|source|report|spec)\b",
        re.IGNORECASE,
    )
    return bool(cue.search(req.user_message))


# Maps a tool-covered task class onto the vendored deterministic desi_router
# tool that computes it exactly ($0, no LLM).
_TOOL_FOR_CLASS = {
    "date_math": "datemath",
    "unit_conversion": "units",
    "math_arithmetic": "arithmetic",
}


def final_task_class(user_message: str, reasons: list[str] | None = None) -> str:
    """desi_router.policy.classify + the code-review guard, in one place.

    The vendored classifier checks arithmetic before code, so a code snippet
    containing an operator is misread as math. When the request explicitly asks
    for a code review we trust that verb over the incidental operator. Shared by
    ``decide`` and ``derive_tool_route`` so both agree on the class.
    """
    tc = classify(user_message)
    if tc in ("math_arithmetic", "general") and _CODE_REVIEW_VERB.search(user_message):
        if reasons is not None:
            reasons.append(f"reclassified {tc}->code_audit (explicit code-review request)")
        tc = "code_audit"
    return tc


def derive_tool_route(req: GatewayRequest) -> dict | None:
    """The deterministic tool route for a tool-covered request, else None.

    Returned as ``tool_route`` so ``no_llm`` is operationally safe: enforce mode
    only skips the LLM when a concrete route exists. The caller runs the named
    desi_router tool; the gateway itself never executes it.
    """
    tc = final_task_class(req.user_message)
    tool = _TOOL_FOR_CLASS.get(tc)
    if tool is None:
        return None
    return {
        "tool": tool,
        "input": req.user_message,
        "reason": f"'{tc}' is covered by the deterministic desi_router '{tool}' tool",
    }


def admit_context(
    req: GatewayRequest, context_policy: str, budget_tokens: int
) -> tuple[list[str], str]:
    """Deterministic context admission: lexical-overlap ranking under a budget.

    Returns (admitted_items, rejected_summary). ``full`` admits everything;
    ``none`` admits nothing. Ties are broken by original order (stable sort),
    so admission is replay-stable.
    """
    items = list(req.candidate_context)
    if context_policy == "full" or not items:
        return items, ""
    if context_policy == "none":
        rejected = len(items)
        tokens = sum(estimate_tokens(i) for i in items)
        return [], f"rejected all {rejected} context items (~{tokens} tokens): no context needed"

    query_kw = _keywords(req.user_message)
    scored = sorted(
        enumerate(items),
        key=lambda pair: (-_overlap_score(query_kw, pair[1]), pair[0]),
    )
    # Track selected *indices*, not string values — two identical context items
    # must be admitted/rejected independently, and a value-membership rebuild
    # ("[i for i in items if i in admitted]") would wrongly admit both copies
    # once one is selected. Indices make admission duplicate-safe.
    selected: set[int] = set()
    spent = 0
    for idx, item in scored:
        score = _overlap_score(query_kw, item)
        cost = estimate_tokens(item)
        if score <= 0.0:
            continue  # no lexical relation to the request at all
        if spent + cost > budget_tokens and selected:
            continue  # budget exhausted; keep what we have
        selected.add(idx)
        spent += cost
    # emit in original order (stable for the caller)
    admitted = [item for idx, item in enumerate(items) if idx in selected]
    rej_tokens = sum(estimate_tokens(item) for idx, item in enumerate(items)
                     if idx not in selected)
    n_rej = len(items) - len(admitted)
    summary = (
        f"rejected {n_rej} of {len(items)} context items (~{rej_tokens} tokens): "
        "low lexical overlap with the request or over the context budget"
        if n_rej
        else ""
    )
    return admitted, summary


def _budget_for(context_policy: str, baseline: int) -> int:
    cap = CONTEXT_BUDGETS[context_policy]
    return baseline if context_policy == "full" else cap


# History tail kept per policy — must match gateway._apply_decision so the
# savings estimate reflects what enforce mode actually sends. NOTE: 'state_slice'
# is currently just a history tail (placeholder), not a real state selector.
_HISTORY_TAIL = {"none": 0, "minimal": 4, "state_slice": 4}


def _retained_history(req: GatewayRequest, context_policy: str) -> tuple[str, ...]:
    if context_policy == "full" or context_policy not in _HISTORY_TAIL:
        return req.history  # retrieval/full keep the full history
    keep = _HISTORY_TAIL[context_policy]
    return tuple(req.history[-keep:]) if keep else ()


def baseline_tokens(req: GatewayRequest) -> int:
    """What the un-gated call would send: caller estimate, or our own sum."""
    if req.estimated_prompt_tokens > 0:
        return req.estimated_prompt_tokens
    parts = [req.user_message, req.system_prompt or ""]
    parts += list(req.history) + list(req.candidate_context)
    return sum(estimate_tokens(p) for p in parts)


def is_strong_model(model: str | None) -> bool:
    if not model:
        return False
    m = model.lower()
    return any(marker in m for marker in STRONG_MODEL_MARKERS)


class DecisionEngine:
    """Pure-function decision core. One instance is reusable and stateless
    apart from the (read-only) empirical routing table."""

    def __init__(self, model_hints: dict[str, str | None] | None = None):
        self._router = EpistemicRouter()
        self._hints = dict(DEFAULT_MODEL_HINTS)
        if model_hints:
            self._hints.update(model_hints)

    # -- model hint from the measured routing table ---------------------------
    def _table_hint(self, task_class: str, reasons: list[str]) -> str | None:
        if task_class not in TABLE_CLASSES:
            return None
        decision = self._router.route(
            RouteRequest(task_class=task_class, accuracy_target=0.5)
        )
        if decision.model.startswith("("):
            return None
        reasons.append(
            f"routing_table[{task_class}]: {decision.model} "
            f"(measured score {decision.expected_score:.2f}, "
            f"~${decision.expected_cost_usd:.5f}/item, "
            f"strategy={decision.retrieval_strategy})"
        )
        return decision.model

    def _hint(self, mode: str, task_class: str, req: GatewayRequest,
              reasons: list[str]) -> str | None:
        table = self._table_hint(task_class, reasons)
        if table is not None:
            return table
        if mode == "strong_model":
            return self._hints.get("strong_model") or req.requested_model
        return self._hints.get(mode)

    # -- main entry ------------------------------------------------------------
    def decide(self, req: GatewayRequest) -> GatewayDecision:
        reasons: list[str] = []
        task_class = final_task_class(req.user_message, reasons)
        reasons.append(f"task_class={task_class} (desi_router.policy.classify)")
        base = baseline_tokens(req)
        action = req.intended_action

        mode = "cheap_model"
        context_policy = "minimal"
        action_policy = "allow"
        risk = "low"
        need_retrieval = False
        need_verifier = False
        model_hint: str | None = None

        # 1-2. external side effects ------------------------------------------
        if action.type == "external_side_effect":
            desc = action.description or ""
            if _IRREVERSIBLE.search(desc) or _IRREVERSIBLE.search(req.user_message):
                mode, action_policy, risk = "block", "block", "high"
                context_policy = "none"
                reasons.append(
                    "external side effect with irreversible/high-blast-radius cue -> block"
                )
            else:
                mode, action_policy, risk = "verify", "verify_before_action", "high"
                context_policy = "state_slice"
                need_verifier = True
                reasons.append(
                    "external side effect -> independent verification required before acting"
                )
        # 3. conversational side effects (email / calendar / file write) -------
        elif action.type in ("email", "calendar", "file_write"):
            mode, action_policy = "guarded", "ask_before_action"
            risk = "medium" if action.type == "file_write" else "high"
            context_policy = "state_slice"
            reasons.append(
                f"{action.type} is a side-effect action -> guarded, ask user before executing"
            )
        # 4. ambiguity ----------------------------------------------------------
        elif is_ambiguous(req):
            mode, context_policy, risk = "ask_user", "none", "medium"
            reasons.append(
                "request is vague (unresolved reference, no usable context) -> ask the user"
            )
        # 5. deterministic tool coverage ----------------------------------------
        elif task_class in TOOL_COVERED:
            mode, context_policy = "no_llm", "none"
            reasons.append(
                f"'{task_class}' is covered by a deterministic desi_router tool: "
                "exact, $0, no LLM call needed"
            )
        # 6. memory recall -------------------------------------------------------
        elif task_class == "memory_recall":
            mode = "cheap_model"
            long_history = len(req.history) >= _LONG_HISTORY_ITEMS
            context_policy = "state_slice" if long_history else "retrieval"
            need_retrieval = not long_history or bool(req.candidate_context)
            reasons.append(
                # NOTE: state_slice here is a PLACEHOLDER — it means history-tail
                # (last few turns) + lexical context admission, not a real state
                # selector. A true state slice needs a Layer-9-style selector;
                # until then treat 'state_slice' as history_tail_slice.
                "memory recall: state_slice (history-tail + lexical admission; "
                "placeholder for a real state selector)"
                if long_history
                else "memory recall: embedding_top_k retrieval beats raw history (measured)"
            )
        # 7. evidence lookup / scientific claims ---------------------------------
        elif task_class == "scientific_claim" or needs_retrieval_lookup(req):
            mode, context_policy = "retrieve_first", "retrieval"
            need_retrieval = True
            need_verifier = task_class == "scientific_claim"
            reasons.append(
                "evidence-lookup task -> retrieve before calling any model"
                + ("; claim verification requires a verifier pass" if need_verifier else "")
            )
        # 8. code audit ------------------------------------------------------------
        elif task_class == "code_audit":
            mode, context_policy = "cheap_model", "full"
            reasons.append(
                "code audit: retrieval HURTS on this task (measured) — full code context, "
                "cheap models score >= 0.93"
            )
        # 9. trivial --------------------------------------------------------------
        elif is_trivial(req, task_class):
            mode, context_policy = "small_model", "none"
            reasons.append("trivial self-contained factual question -> small model, no context")
        # 10. default ----------------------------------------------------------------
        else:
            big = base > CONTEXT_BUDGETS["retrieval"]
            keep_strong = big and is_strong_model(req.requested_model)
            mode = "strong_model" if keep_strong else "cheap_model"
            context_policy = "minimal"
            reasons.append(
                "general task -> cheapest capable model with minimal context"
                if mode == "cheap_model"
                else "large general task on an explicitly requested strong model -> keep it"
            )

        # model hint (mode-level defaults, upgraded by the measured table) ------
        if mode in ("small_model", "cheap_model", "strong_model", "retrieve_first", "verify"):
            model_hint = self._hint(
                "cheap_model" if mode in ("retrieve_first", "verify") else mode,
                task_class, req, reasons,
            )

        # downgrade note for the audit trail ------------------------------------
        if is_strong_model(req.requested_model) and mode in (
            "no_llm", "small_model", "cheap_model",
        ):
            reasons.append(
                f"requested model '{req.requested_model}' is stronger than the task needs "
                f"-> downgrade to {model_hint or mode}"
            )

        budget = _budget_for(context_policy, base)
        admitted, rejected_summary = admit_context(req, context_policy, budget)

        # Savings are computed as a *ratio* on one consistent estimator (ours),
        # then scaled onto whichever baseline the caller trusts. Mixing the
        # caller's tokenizer count for the baseline with our char/4 count for
        # the admitted side would produce a meaningless (often inflated) ratio,
        # so both sides go through estimate_tokens here.
        kept_history = _retained_history(req, context_policy)
        fixed = estimate_tokens(req.user_message) + estimate_tokens(req.system_prompt or "")
        own_baseline = (
            fixed
            + sum(estimate_tokens(h) for h in req.history)
            + sum(estimate_tokens(c) for c in req.candidate_context)
        )
        own_admitted = (
            0
            if mode in ("no_llm", "block", "ask_user")
            else fixed
            + sum(estimate_tokens(h) for h in kept_history)
            + sum(estimate_tokens(i) for i in admitted)
        )
        fraction = (own_admitted / own_baseline) if own_baseline else 0.0
        fraction = min(1.0, max(0.0, fraction))
        admitted_tokens = round(base * fraction)
        saving = round(1.0 - fraction, 4)

        return GatewayDecision(
            request_id=req.request_id,
            mode=mode,
            context_policy=context_policy,
            action_policy=action_policy,
            admitted_context=admitted,
            rejected_context_summary=rejected_summary,
            model_hint=model_hint,
            max_prompt_tokens=budget,
            need_retrieval=need_retrieval,
            need_verifier=need_verifier,
            risk=risk,
            estimated_baseline_tokens=base,
            estimated_admitted_tokens=admitted_tokens,
            estimated_token_saving_ratio=max(0.0, saving),
            reasons=reasons,
        )
