"""The gateway itself: SHADOW (default) / ADVISORY / ENFORCE.

* SHADOW   — observe only. The original request is passed through untouched;
             the DESi decision is computed and logged so savings can be
             measured *before* anyone trusts the gateway with real traffic.
             Operational flags are left neutral so nothing can act on them.
* ADVISORY — same as shadow, plus a ``suggested_request`` the caller may adopt
             (reduced context, model hint applied). Ignoring it is fine.
* ENFORCE  — the decision is applied and the operational flags are set. The
             caller MUST honor them:
               - ``blocked``                     -> do not call, refuse
               - ``skip_llm`` + ``tool_route``   -> run the named tool, no LLM
               - ``requires_user_input``         -> ask the clarification, stop
               - ``need_retrieval``              -> retrieve first
               - ``need_verifier``               -> run a verifier
               - ``requires_user_confirmation``  -> confirm the side effect
               - ``halt_before_llm``             -> do NOT send an LLM call yet

``halt_before_llm`` is the hard contract: while it is True the caller must not
send ``effective_request`` until the named gate (tool / retrieval / verifier /
user input) is satisfied. The gateway never calls an LLM and never performs the
action itself.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from integrations.openclaw_desi_gateway.audit import AuditLog
from integrations.openclaw_desi_gateway.engine import DecisionEngine, derive_tool_route
from integrations.openclaw_desi_gateway.schemas import (
    GatewayDecision,
    GatewayRequest,
    SchemaError,
)

SHADOW = "shadow"
ADVISORY = "advisory"
ENFORCE = "enforce"
GATEWAY_MODES = (SHADOW, ADVISORY, ENFORCE)


@dataclass
class GatewayResult:
    gateway_mode: str
    original_request: dict[str, Any]
    decision: GatewayDecision
    effective_request: dict[str, Any] | None = None
    suggested_request: dict[str, Any] | None = None
    # --- descriptive flags (set in every mode; pure data) --------------------
    need_retrieval: bool = False
    need_verifier: bool = False
    # --- operational flags (only asserted in ENFORCE) ------------------------
    skip_llm: bool = False
    requires_user_confirmation: bool = False
    requires_user_input: bool = False
    blocked: bool = False
    halt_before_llm: bool = False
    tool_route: dict[str, Any] | None = None
    clarification_question: str | None = None
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "gateway_mode": self.gateway_mode,
            "original_request": self.original_request,
            "decision": self.decision.to_dict(),
            "effective_request": self.effective_request,
            "suggested_request": self.suggested_request,
            "need_retrieval": self.need_retrieval,
            "need_verifier": self.need_verifier,
            "skip_llm": self.skip_llm,
            "requires_user_confirmation": self.requires_user_confirmation,
            "requires_user_input": self.requires_user_input,
            "blocked": self.blocked,
            "halt_before_llm": self.halt_before_llm,
            "tool_route": self.tool_route,
            "clarification_question": self.clarification_question,
            "notes": self.notes,
        }


def _apply_decision(original: dict[str, Any], decision: GatewayDecision) -> dict[str, Any]:
    """Build the reduced/re-routed request implied by a decision."""
    req = copy.deepcopy(original)
    if decision.context_policy != "full":
        req["candidate_context"] = list(decision.admitted_context)
    if decision.context_policy in ("none", "minimal", "state_slice"):
        # history is the other prefill sink; a state slice keeps only the tail
        keep = 0 if decision.context_policy == "none" else 4
        req["history"] = list(req.get("history") or [])[-keep:] if keep else []
    if decision.model_hint:
        req["requested_model"] = decision.model_hint
    req["estimated_prompt_tokens"] = decision.estimated_admitted_tokens
    meta = dict(req.get("metadata") or {})
    meta["desi_gateway"] = {
        "mode": decision.mode,
        "context_policy": decision.context_policy,
        "action_policy": decision.action_policy,
        "audit_id": decision.audit_id,
    }
    req["metadata"] = meta
    return req


def _clarification_question(req: GatewayRequest) -> str:
    """A concrete question to send back for an ambiguous request. Honors a
    caller-supplied hint in metadata, else a generic prompt."""
    hint = (req.metadata or {}).get("clarification_question")
    if isinstance(hint, str) and hint.strip():
        return hint.strip()
    msg = req.user_message.strip()
    snippet = (msg[:80] + "…") if len(msg) > 80 else msg
    return (
        "Your request is ambiguous and cannot be resolved from context. "
        f"Could you clarify what you mean by: “{snippet}”?"
    )


class DesiGateway:
    """Provider-agnostic pre-call gateway. One instance per process is fine."""

    def __init__(
        self,
        mode: str = SHADOW,
        audit_path: str | Path = "runs/desi_gateway_audit.jsonl",
        engine: DecisionEngine | None = None,
        continue_after_retrieval: bool = False,
    ):
        if mode not in GATEWAY_MODES:
            raise SchemaError(f"gateway mode must be one of {GATEWAY_MODES}, got {mode!r}")
        self.mode = mode
        self.engine = engine or DecisionEngine()
        self.audit = AuditLog(audit_path)
        # If the host loop resumes the gateway *after* it has retrieved, it can
        # opt out of the retrieve_first hard stop.
        self.continue_after_retrieval = continue_after_retrieval

    def process(self, event: dict[str, Any] | GatewayRequest) -> GatewayResult:
        req = event if isinstance(event, GatewayRequest) else GatewayRequest.from_dict(event)
        original = req.to_dict()
        decision = self.engine.decide(req)
        self.audit.append(req, decision, self.mode)

        result = GatewayResult(
            gateway_mode=self.mode,
            original_request=original,
            decision=decision,
            # descriptive — safe to expose in every mode
            need_retrieval=decision.need_retrieval,
            need_verifier=decision.need_verifier,
        )

        if self.mode == SHADOW:
            result.effective_request = copy.deepcopy(original)
            result.notes.append(
                "shadow mode: decision logged, original request returned unchanged"
            )
            return result

        suggested = _apply_decision(original, decision)
        if self.mode == ADVISORY:
            result.effective_request = copy.deepcopy(original)
            result.suggested_request = suggested
            result.notes.append("advisory mode: suggestion attached, caller may ignore it")
            return result

        # ENFORCE — assert the operational flags -----------------------------
        return self._enforce(req, decision, suggested, result)

    def _enforce(self, req, decision, suggested, result) -> GatewayResult:
        mode = decision.mode

        if mode == "block":
            result.blocked = True
            result.halt_before_llm = True
            result.effective_request = None
            result.notes.append("enforce: blocked — " + "; ".join(decision.reasons))
            return result

        if mode == "no_llm":
            route = derive_tool_route(req)
            result.tool_route = route
            if route is not None:
                result.skip_llm = True
                result.halt_before_llm = True
                result.effective_request = None
                result.notes.append(
                    f"enforce: no LLM — deterministic tool route '{route['tool']}'"
                )
            else:
                # Safety net: never silently skip the LLM without a concrete
                # deterministic route to run in its place.
                result.effective_request = suggested
                result.notes.append(
                    "enforce: no_llm decided but no tool route available — "
                    "NOT skipping; forwarding the reduced request instead"
                )
            return result

        if mode == "ask_user":
            result.requires_user_input = True
            result.halt_before_llm = True
            result.effective_request = None
            result.clarification_question = _clarification_question(req)
            result.notes.append("enforce: ask user — halted before LLM, no request sent")
            return result

        if mode == "verify":
            result.need_verifier = True
            result.halt_before_llm = True
            result.effective_request = suggested
            result.notes.append(
                "enforce: verifier required before acting — do not send until it passes"
            )
            return result

        if mode == "retrieve_first":
            result.need_retrieval = True
            result.effective_request = suggested
            if not self.continue_after_retrieval:
                result.halt_before_llm = True
                result.notes.append(
                    "enforce: retrieve first — halted before LLM until retrieval is done"
                )
            else:
                result.notes.append("enforce: retrieval attached (caller resumes after retrieval)")
            return result

        if mode == "guarded":
            result.requires_user_confirmation = True
            result.effective_request = suggested
            result.notes.append(
                "enforce: side-effect action — confirm with the user before executing"
            )
            return result

        # small_model / cheap_model / strong_model — a normal routed call
        result.effective_request = suggested
        result.notes.append("enforce: decision applied to the outgoing request")
        return result
