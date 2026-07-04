"""JSONL audit log for gateway decisions.

Reuses the vendored ``desi_router.audit.AuditRecord`` discipline: every record
carries a sha256 hash over the canonical (query, task/constraint context,
decision) so the *decision* is replay-stable and tamper-evident, even though
any downstream model output is not. The gateway's ``audit_id`` is that hash.
"""
from __future__ import annotations

import datetime as _dt
import json
from pathlib import Path
from typing import Any

from desi_router.audit import AuditRecord
from integrations.openclaw_desi_gateway.schemas import GatewayDecision, GatewayRequest


def decision_audit_record(req: GatewayRequest, decision: GatewayDecision) -> AuditRecord:
    """Build the deterministic desi_router audit record for one decision."""
    from desi_router.policy import classify

    return AuditRecord(
        query=req.user_message,
        task_class=classify(req.user_message),
        constraints={
            "intended_action": req.intended_action.type,
            "requested_model": req.requested_model,
            "estimated_prompt_tokens": req.estimated_prompt_tokens,
            "n_history": len(req.history),
            "n_candidate_context": len(req.candidate_context),
        },
        decision=decision.to_dict() | {"audit_id": ""},  # hash excludes itself
        answer=None,
        answer_source="gateway",
    )


class AuditLog:
    """Append-only JSONL writer. One line per gateway decision."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def append(
        self,
        req: GatewayRequest,
        decision: GatewayDecision,
        gateway_mode: str,
        extra: dict[str, Any] | None = None,
    ) -> str:
        record = decision_audit_record(req, decision)
        decision.audit_id = record.decision_hash
        line = {
            "ts": _dt.datetime.now(_dt.timezone.utc).isoformat(),
            "gateway_mode": gateway_mode,
            "request_id": req.request_id,
            "session_id": req.session_id,
            "decision": decision.to_dict(),
            "decision_hash": record.decision_hash,
        }
        if extra:
            line["extra"] = extra
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(line, ensure_ascii=False, sort_keys=True) + "\n")
        return record.decision_hash
