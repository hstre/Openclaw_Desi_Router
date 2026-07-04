"""The gateway itself: SHADOW (default) / ADVISORY / ENFORCE.

* SHADOW   — observe only. The original request is passed through untouched;
             the DESi decision is computed and logged so savings can be
             measured *before* anyone trusts the gateway with real traffic.
* ADVISORY — same as shadow, plus a ``suggested_request`` the caller may adopt
             (reduced context, model hint applied). Ignoring it is fine.
* ENFORCE  — the decision is applied: context reduced, model swapped, the call
             skipped for ``no_llm``, user confirmation demanded for
             guarded/ask_user, and ``block`` refuses outright.

The gateway never calls an LLM and never performs the action itself — it
returns flags (``skip_llm``, ``requires_user_confirmation``, ``blocked``,
``need_verifier``) that the surrounding agent loop honors.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from integrations.openclaw_desi_gateway.audit import AuditLog
from integrations.openclaw_desi_gateway.engine import DecisionEngine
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
    skip_llm: bool = False
    requires_user_confirmation: bool = False
    blocked: bool = False
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "gateway_mode": self.gateway_mode,
            "original_request": self.original_request,
            "decision": self.decision.to_dict(),
            "effective_request": self.effective_request,
            "suggested_request": self.suggested_request,
            "skip_llm": self.skip_llm,
            "requires_user_confirmation": self.requires_user_confirmation,
            "blocked": self.blocked,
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


class DesiGateway:
    """Provider-agnostic pre-call gateway. One instance per process is fine."""

    def __init__(
        self,
        mode: str = SHADOW,
        audit_path: str | Path = "runs/desi_gateway_audit.jsonl",
        engine: DecisionEngine | None = None,
    ):
        if mode not in GATEWAY_MODES:
            raise SchemaError(f"gateway mode must be one of {GATEWAY_MODES}, got {mode!r}")
        self.mode = mode
        self.engine = engine or DecisionEngine()
        self.audit = AuditLog(audit_path)

    def process(self, event: dict[str, Any] | GatewayRequest) -> GatewayResult:
        req = event if isinstance(event, GatewayRequest) else GatewayRequest.from_dict(event)
        original = req.to_dict()
        decision = self.engine.decide(req)
        self.audit.append(req, decision, self.mode)

        result = GatewayResult(
            gateway_mode=self.mode,
            original_request=original,
            decision=decision,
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

        # ENFORCE ------------------------------------------------------------
        if decision.mode == "block":
            result.blocked = True
            result.effective_request = None
            result.notes.append("enforce: blocked — " + "; ".join(decision.reasons))
            return result
        if decision.mode == "no_llm":
            result.skip_llm = True
            result.effective_request = None
            result.notes.append(
                "enforce: no LLM call — task is covered by a deterministic tool"
            )
            return result
        if decision.mode in ("ask_user", "guarded") or decision.action_policy in (
            "ask_before_action",
        ):
            result.requires_user_confirmation = True
        result.effective_request = suggested
        result.notes.append("enforce: decision applied to the outgoing request")
        return result
