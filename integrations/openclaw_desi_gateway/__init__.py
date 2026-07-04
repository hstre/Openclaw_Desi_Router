"""DESi Gateway for OpenClaw-style agents.

A provider-agnostic pre-call gateway: before an agent sends a request to an
expensive LLM, DESi decides whether the call is justified, whether the context
should be reduced, whether a cheaper model is enough, whether retrieval or a
verifier is needed, whether the user should be asked, or whether the action
should be guarded/blocked.

Default runtime mode is SHADOW: observe, decide, log — never change behavior.
"""
from integrations.openclaw_desi_gateway.adapter import (
    from_openclaw_call,
    to_openclaw_call,
)
from integrations.openclaw_desi_gateway.audit import AuditLog, verify_chain
from integrations.openclaw_desi_gateway.engine import (
    DecisionEngine,
    derive_tool_route,
)
from integrations.openclaw_desi_gateway.gateway import DesiGateway, GatewayResult
from integrations.openclaw_desi_gateway.schemas import (
    GatewayDecision,
    GatewayRequest,
    IntendedAction,
)

__all__ = [
    "AuditLog",
    "DecisionEngine",
    "DesiGateway",
    "GatewayDecision",
    "GatewayRequest",
    "GatewayResult",
    "IntendedAction",
    "derive_tool_route",
    "from_openclaw_call",
    "to_openclaw_call",
    "verify_chain",
]
