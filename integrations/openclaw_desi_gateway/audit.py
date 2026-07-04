"""Append-only, hash-chained JSONL audit log for gateway decisions.

Two layers of integrity:

1. **Per-decision hash** — reuses the vendored ``desi_router.audit.AuditRecord``
   discipline: a sha256 over the canonical (query, task/constraint context,
   decision). Same request in → same ``decision_hash``. This is what the
   gateway surfaces as ``audit_id``.

2. **Chain hash** — each line also carries ``prev_hash`` (the previous line's
   ``chain_hash``, genesis = 64 zeros) and ``chain_hash`` = sha256(prev_hash +
   decision_hash + canonical(core line fields)). Tampering with, reordering or
   deleting a line breaks the chain from that point on; ``verify_chain`` detects
   it. The chain state is recovered from the existing file on open, so appends
   survive process/container restarts.
"""
from __future__ import annotations

import datetime as _dt
import hashlib
import json
from pathlib import Path
from typing import Any

from desi_router.audit import AuditRecord
from integrations.openclaw_desi_gateway.schemas import GatewayDecision, GatewayRequest

GENESIS_HASH = "0" * 64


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


def _chain_hash(prev_hash: str, decision_hash: str, core: dict[str, Any]) -> str:
    canonical = json.dumps(core, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(
        (prev_hash + decision_hash + canonical).encode("utf-8")
    ).hexdigest()


class AuditLog:
    """Append-only, hash-chained JSONL writer. One line per gateway decision."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._last_hash = self._recover_last_hash()

    def _recover_last_hash(self) -> str:
        """Read the chain_hash of the final existing line so appends continue
        the chain across restarts. Genesis if the file is absent/empty."""
        if not self.path.exists():
            return GENESIS_HASH
        last = GENESIS_HASH
        with self.path.open(encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    last = json.loads(line).get("chain_hash", last)
                except json.JSONDecodeError:
                    continue
        return last

    def append(
        self,
        req: GatewayRequest,
        decision: GatewayDecision,
        gateway_mode: str,
        extra: dict[str, Any] | None = None,
    ) -> str:
        record = decision_audit_record(req, decision)
        decision.audit_id = record.decision_hash

        # Core fields the chain hash commits to (excludes the timestamp, which is
        # non-deterministic, and the chain fields themselves).
        core = {
            "gateway_mode": gateway_mode,
            "request_id": req.request_id,
            "session_id": req.session_id,
            "decision": decision.to_dict(),
            "decision_hash": record.decision_hash,
        }
        prev_hash = self._last_hash
        chain_hash = _chain_hash(prev_hash, record.decision_hash, core)

        line = dict(core)
        line["ts"] = _dt.datetime.now(_dt.timezone.utc).isoformat()
        line["prev_hash"] = prev_hash
        line["chain_hash"] = chain_hash
        if extra:
            line["extra"] = extra
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(line, ensure_ascii=False, sort_keys=True) + "\n")
        self._last_hash = chain_hash
        return record.decision_hash


def verify_chain(path: str | Path) -> tuple[bool, str]:
    """Recompute the chain over an audit file. Returns (ok, message).

    Detects tampering, reordering and deletion: each line's ``prev_hash`` must
    equal the running hash, and its ``chain_hash`` must equal the recomputed
    hash over (prev_hash, decision_hash, core fields).
    """
    p = Path(path)
    if not p.exists():
        return True, "no audit file (empty chain is vacuously valid)"
    prev = GENESIS_HASH
    n = 0
    with p.open(encoding="utf-8") as f:
        for lineno, raw in enumerate(f, 1):
            raw = raw.strip()
            if not raw:
                continue
            n += 1
            try:
                rec = json.loads(raw)
            except json.JSONDecodeError as e:
                return False, f"line {lineno}: invalid JSON ({e})"
            if rec.get("prev_hash") != prev:
                return False, f"line {lineno}: prev_hash mismatch (broken/reordered chain)"
            core = {
                "gateway_mode": rec.get("gateway_mode"),
                "request_id": rec.get("request_id"),
                "session_id": rec.get("session_id"),
                "decision": rec.get("decision"),
                "decision_hash": rec.get("decision_hash"),
            }
            expected = _chain_hash(prev, rec.get("decision_hash", ""), core)
            if rec.get("chain_hash") != expected:
                return False, f"line {lineno}: chain_hash mismatch (tampered line)"
            prev = expected
    return True, f"chain valid ({n} entries)"
