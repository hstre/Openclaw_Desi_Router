"""Request/decision schemas for the OpenClaw DESi gateway.

Plain dataclasses + explicit validation, stdlib only. The wire format is JSON;
``GatewayRequest.from_dict`` / ``GatewayDecision.to_dict`` define the contract
documented in the README. Validation is strict on the fields the decision
engine relies on and lenient on everything else (extra keys land in
``metadata``-style passthrough, unknown keys are rejected only where they would
silently change semantics).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

ACTION_TYPES = (
    "none",
    "answer",
    "tool_call",
    "email",
    "calendar",
    "file_write",
    "external_side_effect",
)

MODES = (
    "no_llm",
    "small_model",
    "cheap_model",
    "strong_model",
    "retrieve_first",
    "verify",
    "ask_user",
    "guarded",
    "block",
)

CONTEXT_POLICIES = ("none", "minimal", "state_slice", "retrieval", "full")
ACTION_POLICIES = ("allow", "ask_before_action", "verify_before_action", "block")
RISK_LEVELS = ("low", "medium", "high")

# Action types that have a side effect outside the conversation.
SIDE_EFFECT_ACTIONS = ("email", "calendar", "file_write", "external_side_effect")


class SchemaError(ValueError):
    """Raised when an incoming event does not match the gateway request schema."""


@dataclass(frozen=True)
class IntendedAction:
    type: str = "none"
    description: str | None = None

    def __post_init__(self) -> None:
        if self.type not in ACTION_TYPES:
            raise SchemaError(
                f"intended_action.type must be one of {ACTION_TYPES}, got {self.type!r}"
            )

    @property
    def has_side_effect(self) -> bool:
        return self.type in SIDE_EFFECT_ACTIONS


@dataclass(frozen=True)
class GatewayRequest:
    request_id: str
    session_id: str = ""
    user_message: str = ""
    system_prompt: str | None = None
    history: tuple[str, ...] = ()
    candidate_context: tuple[str, ...] = ()
    tools_available: tuple[str, ...] = ()
    intended_action: IntendedAction = field(default_factory=IntendedAction)
    requested_model: str | None = None
    estimated_prompt_tokens: int = 0
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.request_id or not isinstance(self.request_id, str):
            raise SchemaError("request_id must be a non-empty string")
        if not isinstance(self.user_message, str):
            raise SchemaError("user_message must be a string")
        if self.estimated_prompt_tokens < 0:
            raise SchemaError("estimated_prompt_tokens must be >= 0")

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> GatewayRequest:
        if not isinstance(d, dict):
            raise SchemaError(f"event must be a JSON object, got {type(d).__name__}")
        action_raw = d.get("intended_action") or {}
        if not isinstance(action_raw, dict):
            raise SchemaError("intended_action must be an object")
        action = IntendedAction(
            type=action_raw.get("type", "none"),
            description=action_raw.get("description"),
        )

        def _str_list(key: str) -> tuple[str, ...]:
            v = d.get(key) or ()
            if isinstance(v, str) or not all(isinstance(x, str) for x in v):
                raise SchemaError(f"{key} must be a list of strings")
            return tuple(v)

        try:
            est = int(d.get("estimated_prompt_tokens") or 0)
        except (TypeError, ValueError) as e:
            raise SchemaError(f"estimated_prompt_tokens must be an integer: {e}") from e

        return cls(
            request_id=d.get("request_id", ""),
            session_id=d.get("session_id", "") or "",
            user_message=d.get("user_message", "") or "",
            system_prompt=d.get("system_prompt"),
            history=_str_list("history"),
            candidate_context=_str_list("candidate_context"),
            tools_available=_str_list("tools_available"),
            intended_action=action,
            requested_model=d.get("requested_model"),
            estimated_prompt_tokens=est,
            metadata=dict(d.get("metadata") or {}),
        )

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["history"] = list(self.history)
        d["candidate_context"] = list(self.candidate_context)
        d["tools_available"] = list(self.tools_available)
        d["intended_action"] = {
            "type": self.intended_action.type,
            "description": self.intended_action.description,
        }
        return d


@dataclass
class GatewayDecision:
    request_id: str
    mode: str
    context_policy: str
    action_policy: str
    admitted_context: list[str] = field(default_factory=list)
    rejected_context_summary: str = ""
    model_hint: str | None = None
    max_prompt_tokens: int = 0
    need_retrieval: bool = False
    need_verifier: bool = False
    risk: str = "low"
    estimated_baseline_tokens: int = 0
    estimated_admitted_tokens: int = 0
    estimated_token_saving_ratio: float = 0.0
    reasons: list[str] = field(default_factory=list)
    audit_id: str = ""

    def __post_init__(self) -> None:
        if self.mode not in MODES:
            raise SchemaError(f"mode must be one of {MODES}, got {self.mode!r}")
        if self.context_policy not in CONTEXT_POLICIES:
            raise SchemaError(
                f"context_policy must be one of {CONTEXT_POLICIES}, got {self.context_policy!r}"
            )
        if self.action_policy not in ACTION_POLICIES:
            raise SchemaError(
                f"action_policy must be one of {ACTION_POLICIES}, got {self.action_policy!r}"
            )
        if self.risk not in RISK_LEVELS:
            raise SchemaError(f"risk must be one of {RISK_LEVELS}, got {self.risk!r}")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
