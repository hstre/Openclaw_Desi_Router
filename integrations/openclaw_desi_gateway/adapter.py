"""Thin, generic boundary between an OpenClaw-style call and the gateway.

This is intentionally a *stub*, not a deep integration. It maps a generic
"raw call" dict onto a ``GatewayRequest`` and maps a ``GatewayResult`` back to
a generic "call directive" dict. The field names are generic; the ``# MAP:``
comments mark exactly what a real OpenClaw wiring must supply from its own
provider/agent-call layer.

Nothing here calls OpenClaw, an LLM, or the network — it is pure translation.
"""
from __future__ import annotations

from typing import Any

from integrations.openclaw_desi_gateway.gateway import GatewayResult
from integrations.openclaw_desi_gateway.schemas import GatewayRequest


def from_openclaw_call(raw_call: dict[str, Any]) -> GatewayRequest:
    """Translate a generic OpenClaw-style call into a ``GatewayRequest``.

    ``raw_call`` is a provider-agnostic dict. The mapping below is deliberately
    permissive and documents what a real adapter must pull from OpenClaw's
    internal call object.
    """
    # MAP: OpenClaw request/trace id -> request_id (generate one if absent).
    request_id = str(raw_call.get("request_id") or raw_call.get("id") or "unknown")
    # MAP: OpenClaw conversation/session id.
    session_id = str(raw_call.get("session_id") or raw_call.get("conversation_id") or "")

    # MAP: the latest user turn. OpenClaw may keep this inside a messages[] list;
    # a real adapter extracts the last user message here.
    user_message = raw_call.get("user_message")
    messages = raw_call.get("messages") or []
    system_prompt = raw_call.get("system_prompt")
    history: list[str] = list(raw_call.get("history") or [])
    if user_message is None and messages:
        # Derive from a messages[] array: last user msg = user_message, the rest
        # = history, first system msg = system_prompt.
        for m in messages:
            role, content = m.get("role"), str(m.get("content", ""))
            if role == "system" and system_prompt is None:
                system_prompt = content
            elif role in ("user", "assistant"):
                history.append(f"{role}: {content}")
        last_user = next(
            (m for m in reversed(messages) if m.get("role") == "user"), None
        )
        user_message = str(last_user.get("content", "")) if last_user else ""
        if history and last_user is not None:
            history = history[:-1]  # the final user turn is the message, not history
    user_message = user_message or ""

    # MAP: retrieval candidates OpenClaw already gathered (RAG chunks, memory).
    candidate_context = list(raw_call.get("candidate_context") or raw_call.get("context") or [])
    # MAP: tool names available on this call.
    tools_available = list(raw_call.get("tools_available") or raw_call.get("tools") or [])
    # MAP: what the agent intends to do with the response. Absent -> "answer".
    intended_action = raw_call.get("intended_action") or {"type": "answer"}
    # MAP: the model OpenClaw was about to call.
    requested_model = raw_call.get("requested_model") or raw_call.get("model")
    # MAP: OpenClaw's own prompt-token estimate, if it has one.
    estimated_prompt_tokens = int(raw_call.get("estimated_prompt_tokens") or 0)

    return GatewayRequest.from_dict(
        {
            "request_id": request_id,
            "session_id": session_id,
            "user_message": user_message,
            "system_prompt": system_prompt,
            "history": history,
            "candidate_context": candidate_context,
            "tools_available": tools_available,
            "intended_action": intended_action,
            "requested_model": requested_model,
            "estimated_prompt_tokens": estimated_prompt_tokens,
            "metadata": dict(raw_call.get("metadata") or {}),
        }
    )


def to_openclaw_call(result: GatewayResult) -> dict[str, Any]:
    """Translate a ``GatewayResult`` into a generic OpenClaw call directive.

    The directive tells the host loop what to do next. A real adapter maps these
    generic flags onto OpenClaw's actual control flow (skip the provider call,
    swap the model, pause for user input, run a tool, etc.).
    """
    d = result.decision
    return {
        "request_id": d.request_id,
        # MAP: the top-level action OpenClaw's loop should take.
        "directive": _directive(result),
        # MAP: send this to the provider *only if* directive == "call_llm".
        "effective_request": result.effective_request,
        # MAP: OpenClaw model id — needs mapping from the DESi model_hint.
        "model_hint": d.model_hint,
        # operational flags (honor in this priority order)
        "blocked": result.blocked,
        "halt_before_llm": result.halt_before_llm,
        "skip_llm": result.skip_llm,
        "requires_user_input": result.requires_user_input,
        "requires_user_confirmation": result.requires_user_confirmation,
        "need_retrieval": result.need_retrieval,
        "need_verifier": result.need_verifier,
        "tool_route": result.tool_route,
        "clarification_question": result.clarification_question,
        "risk": d.risk,
        "reasons": d.reasons,
        "audit_id": d.audit_id,
        "estimated_token_saving_ratio": d.estimated_token_saving_ratio,
    }


def _directive(result: GatewayResult) -> str:
    """Collapse the flags into one action label for the host loop."""
    if result.blocked:
        return "block"
    if result.skip_llm and result.tool_route:
        return "run_tool"
    if result.requires_user_input:
        return "ask_user"
    if result.halt_before_llm and result.need_retrieval:
        return "retrieve_first"
    if result.halt_before_llm and result.need_verifier:
        return "verify_first"
    if result.requires_user_confirmation:
        return "confirm_then_act"
    return "call_llm"
