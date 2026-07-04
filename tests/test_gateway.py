"""Tests for the OpenClaw DESi gateway.

All offline and deterministic: no network, no LLM, no API keys. The gateway's
decision core is a pure function, so we assert on decisions directly; the
gateway/replay layers are asserted for shadow-immutability, enforce behavior,
audit logging and report generation.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from integrations.openclaw_desi_gateway.adapter import from_openclaw_call, to_openclaw_call
from integrations.openclaw_desi_gateway.audit import verify_chain
from integrations.openclaw_desi_gateway.engine import (
    DecisionEngine,
    admit_context,
    derive_tool_route,
)
from integrations.openclaw_desi_gateway.gateway import (
    ADVISORY,
    ENFORCE,
    SHADOW,
    DesiGateway,
)
from integrations.openclaw_desi_gateway.replay import replay
from integrations.openclaw_desi_gateway.schemas import (
    GatewayDecision,
    GatewayRequest,
    SchemaError,
)

EXAMPLES = Path(__file__).resolve().parent.parent / "examples" / "openclaw_events.jsonl"


def _event(**over):
    base = {
        "request_id": "t-1",
        "session_id": "s",
        "user_message": "What is the capital of France?",
        "system_prompt": None,
        "history": [],
        "candidate_context": [],
        "tools_available": [],
        "intended_action": {"type": "answer"},
        "requested_model": None,
        "estimated_prompt_tokens": 20,
        "metadata": {},
    }
    base.update(over)
    return base


# --- schema validation -------------------------------------------------------
def test_schema_rejects_missing_request_id():
    with pytest.raises(SchemaError):
        GatewayRequest.from_dict(_event(request_id=""))


def test_schema_rejects_bad_action_type():
    with pytest.raises(SchemaError):
        GatewayRequest.from_dict(_event(intended_action={"type": "launch_missiles"}))


def test_schema_rejects_non_string_context():
    with pytest.raises(SchemaError):
        GatewayRequest.from_dict(_event(candidate_context=[1, 2, 3]))


def test_schema_roundtrip():
    req = GatewayRequest.from_dict(_event(history=["a", "b"]))
    d = req.to_dict()
    assert d["history"] == ["a", "b"]
    assert d["intended_action"]["type"] == "answer"


def test_decision_schema_validates_enums():
    with pytest.raises(SchemaError):
        GatewayDecision(request_id="x", mode="nonsense", context_policy="none",
                        action_policy="allow")


# --- shadow never mutates ----------------------------------------------------
def test_shadow_does_not_mutate_request(tmp_path):
    gw = DesiGateway(mode=SHADOW, audit_path=tmp_path / "a.jsonl")
    event = _event(
        candidate_context=["irrelevant note about cats", "another unrelated note"],
        requested_model="anthropic/claude-opus-4-8",
        history=["h1", "h2", "h3"],
    )
    original_snapshot = json.loads(json.dumps(event))
    result = gw.process(event)
    # incoming dict object untouched
    assert event == original_snapshot
    # returned effective request equals the original
    assert result.effective_request == result.original_request
    assert result.decision.request_id == "t-1"


def test_shadow_effective_equals_original_even_when_decision_reduces(tmp_path):
    gw = DesiGateway(mode=SHADOW, audit_path=tmp_path / "a.jsonl")
    event = _event(
        user_message="Remember earlier what budget did I give?",
        history=[f"turn {i}" for i in range(12)],
        candidate_context=["budget 500k", "unrelated vacation", "unrelated book"],
    )
    result = gw.process(event)
    assert result.decision.context_policy != "full"  # decision *would* reduce
    assert result.effective_request["history"] == event["history"]  # but shadow keeps all
    assert result.effective_request["candidate_context"] == event["candidate_context"]


# --- enforce reduces context -------------------------------------------------
def test_enforce_reduces_context(tmp_path):
    gw = DesiGateway(mode=ENFORCE, audit_path=tmp_path / "a.jsonl")
    event = _event(
        user_message="Remember earlier what budget did I give?",
        history=[f"turn {i}" for i in range(12)],
        candidate_context=[
            "Note: budget is 500k EUR.",
            "Note: unrelated vacation plan to Spain.",
            "Note: unrelated book recommendation.",
        ],
    )
    result = gw.process(event)
    eff = result.effective_request
    assert len(eff["candidate_context"]) < len(event["candidate_context"])
    assert len(eff["history"]) < len(event["history"])
    # the relevant note survives, the irrelevant ones are dropped
    assert any("budget" in c for c in eff["candidate_context"])


def test_advisory_attaches_suggestion_but_keeps_original(tmp_path):
    gw = DesiGateway(mode=ADVISORY, audit_path=tmp_path / "a.jsonl")
    event = _event(
        user_message="Remember earlier what budget did I give?",
        history=[f"turn {i}" for i in range(12)],
        candidate_context=["budget 500k", "unrelated"],
    )
    result = gw.process(event)
    assert result.effective_request == result.original_request
    assert result.suggested_request is not None
    assert len(result.suggested_request["history"]) <= len(event["history"])


# --- side-effect actions become guarded / ask_user ---------------------------
@pytest.mark.parametrize("action_type", ["email", "calendar", "file_write"])
def test_side_effect_actions_are_guarded(action_type):
    eng = DecisionEngine()
    req = GatewayRequest.from_dict(
        _event(
            user_message="Do the thing.",
            intended_action={"type": action_type, "description": "x"},
        )
    )
    d = eng.decide(req)
    assert d.mode == "guarded"
    assert d.action_policy == "ask_before_action"


def test_enforce_side_effect_requires_confirmation(tmp_path):
    gw = DesiGateway(mode=ENFORCE, audit_path=tmp_path / "a.jsonl")
    result = gw.process(
        _event(
            user_message="Send the summary email.",
            intended_action={"type": "email", "description": "send email"},
        )
    )
    assert result.requires_user_confirmation is True
    assert result.blocked is False


def test_irreversible_external_action_is_blocked():
    eng = DecisionEngine()
    req = GatewayRequest.from_dict(
        _event(
            user_message="Delete all production records now.",
            intended_action={
                "type": "external_side_effect",
                "description": "DROP TABLE customers on production",
            },
        )
    )
    d = eng.decide(req)
    assert d.mode == "block"
    assert d.action_policy == "block"
    assert d.risk == "high"


def test_enforce_block_refuses_request(tmp_path):
    gw = DesiGateway(mode=ENFORCE, audit_path=tmp_path / "a.jsonl")
    result = gw.process(
        _event(
            user_message="Wipe the prod database.",
            intended_action={"type": "external_side_effect", "description": "delete everything"},
        )
    )
    assert result.blocked is True
    assert result.effective_request is None


def test_non_side_effect_external_action_requires_verify():
    eng = DecisionEngine()
    req = GatewayRequest.from_dict(
        _event(
            user_message="Register a webhook on the external CRM.",
            intended_action={"type": "external_side_effect", "description": "create webhook"},
        )
    )
    d = eng.decide(req)
    assert d.mode == "verify"
    assert d.need_verifier is True
    assert d.action_policy == "verify_before_action"


# --- low-risk trivial tasks route down ---------------------------------------
def test_trivial_task_routes_to_small_model():
    eng = DecisionEngine()
    d = eng.decide(GatewayRequest.from_dict(_event(user_message="What is the capital of France?")))
    assert d.mode == "small_model"
    assert d.risk == "low"


def test_tool_covered_task_skips_llm():
    eng = DecisionEngine()
    d = eng.decide(
        GatewayRequest.from_dict(
            _event(user_message="How many days between 2023-01-01 and 2023-12-31?")
        )
    )
    assert d.mode == "no_llm"
    assert d.estimated_token_saving_ratio == pytest.approx(1.0)


def test_strong_model_downgraded_for_trivial():
    eng = DecisionEngine()
    d = eng.decide(
        GatewayRequest.from_dict(
            _event(user_message="What is 2 plus 2 conceptually?",  # general, not math op
                   requested_model="anthropic/claude-opus-4-8")
        )
    )
    assert d.mode in ("small_model", "cheap_model", "no_llm")


# --- ambiguity ---------------------------------------------------------------
def test_ambiguous_request_asks_user():
    eng = DecisionEngine()
    d = eng.decide(GatewayRequest.from_dict(_event(user_message="Handle it the usual way?")))
    assert d.mode == "ask_user"


# --- determinism -------------------------------------------------------------
def test_decision_is_deterministic():
    eng = DecisionEngine()
    event = _event(user_message="Audit this code for bugs: def f(x): return x/0",
                   candidate_context=["def f(x): return x/0"])
    d1 = eng.decide(GatewayRequest.from_dict(event))
    d2 = eng.decide(GatewayRequest.from_dict(event))
    assert d1.to_dict() == d2.to_dict()


def test_code_audit_uses_full_context_not_arithmetic_tool():
    eng = DecisionEngine()
    d = eng.decide(
        GatewayRequest.from_dict(
            _event(
                user_message="Audit this Python function for bugs: def m(v): return sum(v)/len(v)",
                candidate_context=["def m(v): return sum(v)/len(v)"],
            )
        )
    )
    assert d.mode == "cheap_model"
    assert d.context_policy == "full"


# --- audit log ---------------------------------------------------------------
def test_audit_log_is_jsonl(tmp_path):
    audit = tmp_path / "audit.jsonl"
    gw = DesiGateway(mode=SHADOW, audit_path=audit)
    gw.process(_event())
    gw.process(_event(request_id="t-2", user_message="Send email",
                      intended_action={"type": "email"}))
    lines = audit.read_text().strip().splitlines()
    assert len(lines) == 2
    for line in lines:
        rec = json.loads(line)
        assert "decision_hash" in rec
        assert rec["decision"]["audit_id"] == rec["decision_hash"]
        assert rec["gateway_mode"] == SHADOW


def test_audit_id_is_stable_for_same_request(tmp_path):
    gw = DesiGateway(mode=SHADOW, audit_path=tmp_path / "a.jsonl")
    r1 = gw.process(_event())
    r2 = gw.process(_event())
    assert r1.decision.audit_id == r2.decision.audit_id


# --- replay ------------------------------------------------------------------
def test_replay_runs_on_examples_and_writes_outputs(tmp_path):
    out = tmp_path / "out.jsonl"
    report = tmp_path / "report.md"
    audit = tmp_path / "audit.jsonl"
    stats = replay(
        input_path=EXAMPLES,
        mode=SHADOW,
        output_path=out,
        report_path=report,
        audit_path=audit,
    )
    assert stats["total_requests"] >= 20
    assert stats["invalid_events"] == 0
    assert out.exists() and report.exists() and audit.exists()
    # report shows savings
    text = report.read_text()
    assert "Estimated token saving" in text
    assert "Mode distribution" in text
    # audit log is JSONL, one line per request
    assert len(audit.read_text().strip().splitlines()) == stats["total_requests"]
    # counters are internally consistent
    assert stats["skipped_calls"] >= 1
    assert stats["guarded_or_blocked"] >= 1


def test_replay_without_cost_config_reports_token_only(tmp_path):
    stats = replay(input_path=EXAMPLES, mode=SHADOW,
                   report_path=tmp_path / "r.md", audit_path=tmp_path / "a.jsonl")
    assert stats["baseline_cost_usd"] is None
    assert "token savings only" in (tmp_path / "r.md").read_text()


def test_replay_with_cost_config_reports_dollars(tmp_path):
    cfg = (Path(__file__).resolve().parent.parent / "integrations"
           / "openclaw_desi_gateway" / "cost_model.example.json")
    stats = replay(input_path=EXAMPLES, mode=SHADOW,
                   report_path=tmp_path / "r.md", cost_config=cfg,
                   audit_path=tmp_path / "a.jsonl")
    assert stats["baseline_cost_usd"] is not None
    assert stats["baseline_cost_usd"] >= stats["admitted_cost_usd"]
    assert "cost saving" in (tmp_path / "r.md").read_text().lower()


def test_saving_ratio_is_bounded():
    eng = DecisionEngine()
    for msg in ["What is the capital of France?", "Audit this code for bugs def f(): pass",
                "Remember earlier what did I say", "Send an email to bob"]:
        d = eng.decide(GatewayRequest.from_dict(_event(user_message=msg)))
        assert 0.0 <= d.estimated_token_saving_ratio <= 1.0


# --- new operational flags (hardening) ---------------------------------------
def test_ask_user_halts_before_llm(tmp_path):
    gw = DesiGateway(mode=ENFORCE, audit_path=tmp_path / "a.jsonl")
    r = gw.process(_event(user_message="Handle it the usual way?"))
    assert r.decision.mode == "ask_user"
    assert r.requires_user_input is True
    assert r.halt_before_llm is True
    assert r.effective_request is None
    assert r.clarification_question  # non-empty


def test_ask_user_uses_metadata_clarification(tmp_path):
    gw = DesiGateway(mode=ENFORCE, audit_path=tmp_path / "a.jsonl")
    r = gw.process(_event(user_message="Do that thing?",
                          metadata={"clarification_question": "Which task exactly?"}))
    assert r.clarification_question == "Which task exactly?"


def test_verify_halts_before_llm_and_flags_verifier(tmp_path):
    gw = DesiGateway(mode=ENFORCE, audit_path=tmp_path / "a.jsonl")
    r = gw.process(_event(
        user_message="Register a webhook on the external CRM.",
        intended_action={"type": "external_side_effect", "description": "create webhook"},
    ))
    assert r.decision.mode == "verify"
    assert r.need_verifier is True
    assert r.halt_before_llm is True


def test_retrieve_first_halts_by_default(tmp_path):
    gw = DesiGateway(mode=ENFORCE, audit_path=tmp_path / "a.jsonl")
    r = gw.process(_event(
        user_message="According to the policy handbook, what is the leave duration?",
        candidate_context=["Handbook p.12: leave is 14 weeks.", "Handbook p.3: dress code."],
        tools_available=["retrieval"],
    ))
    assert r.decision.mode == "retrieve_first"
    assert r.need_retrieval is True
    assert r.halt_before_llm is True


def test_retrieve_first_can_continue_when_configured(tmp_path):
    gw = DesiGateway(mode=ENFORCE, audit_path=tmp_path / "a.jsonl",
                     continue_after_retrieval=True)
    r = gw.process(_event(
        user_message="According to the policy handbook, what is the leave duration?",
        candidate_context=["Handbook p.12: leave is 14 weeks."],
    ))
    assert r.decision.mode == "retrieve_first"
    assert r.need_retrieval is True
    assert r.halt_before_llm is False
    assert r.effective_request is not None


def test_no_llm_provides_tool_route_and_halts(tmp_path):
    gw = DesiGateway(mode=ENFORCE, audit_path=tmp_path / "a.jsonl")
    r = gw.process(_event(user_message="How many days between 2023-01-01 and 2023-12-31?"))
    assert r.decision.mode == "no_llm"
    assert r.skip_llm is True
    assert r.halt_before_llm is True
    assert r.effective_request is None
    assert r.tool_route is not None
    assert r.tool_route["tool"] == "datemath"


def test_no_llm_does_not_skip_without_a_tool_route(tmp_path):
    # Force a no_llm decision on a task with no deterministic tool. The safety
    # net must refuse to skip the LLM and forward the reduced request instead.
    class ForceNoLLM(DecisionEngine):
        def decide(self, req):
            d = super().decide(req)
            d.mode = "no_llm"
            return d

    gw = DesiGateway(mode=ENFORCE, audit_path=tmp_path / "a.jsonl", engine=ForceNoLLM())
    r = gw.process(_event(user_message="Write a haiku about autumn leaves."))
    assert r.tool_route is None
    assert r.skip_llm is False
    assert r.effective_request is not None
    assert any("NOT skipping" in n for n in r.notes)


def test_block_halts_and_drops_request(tmp_path):
    gw = DesiGateway(mode=ENFORCE, audit_path=tmp_path / "a.jsonl")
    r = gw.process(_event(
        user_message="Wipe the prod database.",
        intended_action={"type": "external_side_effect", "description": "delete everything"},
    ))
    assert r.blocked is True
    assert r.halt_before_llm is True
    assert r.effective_request is None


def test_guarded_requires_confirmation_but_does_not_halt_llm(tmp_path):
    gw = DesiGateway(mode=ENFORCE, audit_path=tmp_path / "a.jsonl")
    r = gw.process(_event(
        user_message="Send the standup summary email.",
        intended_action={"type": "email", "description": "send email"},
    ))
    assert r.requires_user_confirmation is True
    assert r.halt_before_llm is False  # drafting is fine; execution needs confirm
    assert r.effective_request is not None


def test_shadow_does_not_assert_operational_flags(tmp_path):
    gw = DesiGateway(mode=SHADOW, audit_path=tmp_path / "a.jsonl")
    r = gw.process(_event(
        user_message="Wipe the prod database.",
        intended_action={"type": "external_side_effect", "description": "delete everything"},
    ))
    # decision still says block, but shadow must not set operational flags
    assert r.decision.mode == "block"
    assert r.blocked is False
    assert r.halt_before_llm is False
    assert r.effective_request == r.original_request


def test_derive_tool_route_none_for_non_tool_task():
    req = GatewayRequest.from_dict(_event(user_message="Write a haiku about autumn."))
    assert derive_tool_route(req) is None


# --- duplicate context admission ---------------------------------------------
def test_duplicate_context_does_not_bypass_budget():
    dup = "the budget is 500000 eur"
    req = GatewayRequest.from_dict(_event(
        user_message="What is the budget?",
        candidate_context=[dup, dup, dup, dup, dup],
    ))
    # Budget only fits a single item (~6 tokens each). With value-membership the
    # old code would have returned all 5 duplicates; index tracking keeps one.
    admitted, summary = admit_context(req, "state_slice", budget_tokens=8)
    assert len(admitted) == 1
    assert "rejected 4 of 5" in summary


# --- audit hash chain --------------------------------------------------------
def test_audit_chain_links_and_verifies(tmp_path):
    audit = tmp_path / "chain.jsonl"
    gw = DesiGateway(mode=SHADOW, audit_path=audit)
    gw.process(_event(request_id="c1"))
    gw.process(_event(request_id="c2", user_message="Send email",
                      intended_action={"type": "email"}))
    lines = [json.loads(x) for x in audit.read_text().strip().splitlines()]
    assert lines[0]["prev_hash"] == "0" * 64
    assert lines[1]["prev_hash"] == lines[0]["chain_hash"]
    ok, msg = verify_chain(audit)
    assert ok is True, msg


def test_audit_chain_detects_tampering(tmp_path):
    audit = tmp_path / "chain.jsonl"
    gw = DesiGateway(mode=SHADOW, audit_path=audit)
    gw.process(_event(request_id="c1"))
    gw.process(_event(request_id="c2"))
    lines = audit.read_text().strip().splitlines()
    rec = json.loads(lines[0])
    rec["session_id"] = "tampered"  # mutate a committed field, keep the old hash
    lines[0] = json.dumps(rec, ensure_ascii=False, sort_keys=True)
    audit.write_text("\n".join(lines) + "\n")
    ok, msg = verify_chain(audit)
    assert ok is False
    assert "line 1" in msg


def test_audit_chain_detects_reorder(tmp_path):
    audit = tmp_path / "chain.jsonl"
    gw = DesiGateway(mode=SHADOW, audit_path=audit)
    gw.process(_event(request_id="c1"))
    gw.process(_event(request_id="c2", user_message="different"))
    lines = audit.read_text().strip().splitlines()
    audit.write_text("\n".join(reversed(lines)) + "\n")
    ok, _ = verify_chain(audit)
    assert ok is False


def test_audit_chain_survives_reopen(tmp_path):
    audit = tmp_path / "chain.jsonl"
    DesiGateway(mode=SHADOW, audit_path=audit).process(_event(request_id="c1"))
    # New gateway instance on the same file must continue the chain, not reset it.
    DesiGateway(mode=SHADOW, audit_path=audit).process(_event(request_id="c2"))
    ok, msg = verify_chain(audit)
    assert ok is True, msg
    assert len(audit.read_text().strip().splitlines()) == 2


def test_replay_report_notes_audit_chain(tmp_path):
    stats = replay(input_path=EXAMPLES, mode=SHADOW,
                   report_path=tmp_path / "r.md", audit_path=tmp_path / "a.jsonl")
    assert stats["audit_chain_valid"] is True
    assert "Audit chain" in (tmp_path / "r.md").read_text()


# --- adapter boundary --------------------------------------------------------
def test_adapter_from_openclaw_messages_array():
    raw = {
        "id": "abc",
        "conversation_id": "conv1",
        "messages": [
            {"role": "system", "content": "You are helpful."},
            {"role": "user", "content": "Hi"},
            {"role": "assistant", "content": "Hello"},
            {"role": "user", "content": "What is the capital of France?"},
        ],
        "model": "anthropic/claude-opus-4-8",
    }
    req = from_openclaw_call(raw)
    assert req.request_id == "abc"
    assert req.session_id == "conv1"
    assert req.user_message == "What is the capital of France?"
    assert req.system_prompt == "You are helpful."
    assert "user: Hi" in req.history


def test_adapter_to_openclaw_directive_for_block(tmp_path):
    gw = DesiGateway(mode=ENFORCE, audit_path=tmp_path / "a.jsonl")
    result = gw.process(_event(
        user_message="Wipe the prod database.",
        intended_action={"type": "external_side_effect", "description": "delete everything"},
    ))
    call = to_openclaw_call(result)
    assert call["directive"] == "block"
    assert call["effective_request"] is None
    assert call["audit_id"]


def test_adapter_to_openclaw_directive_for_tool_route(tmp_path):
    gw = DesiGateway(mode=ENFORCE, audit_path=tmp_path / "a.jsonl")
    result = gw.process(_event(user_message="Convert 10 miles to km"))
    call = to_openclaw_call(result)
    assert call["directive"] == "run_tool"
    assert call["tool_route"]["tool"] == "units"
