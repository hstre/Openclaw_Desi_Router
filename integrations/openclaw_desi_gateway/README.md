# DESi Gateway for OpenClaw-style agents

**Stop wasting expensive LLM calls before they happen.**

DESi runs *before* your LLM call. Given a request an agent is about to send, it
decides — deterministically, with no model in the loop — whether:

- the context should be reduced (drop the noise, keep the state slice),
- a cheaper or smaller model is enough,
- retrieval or a verifier is needed first,
- the user should be asked,
- or a side-effecting / risky action should be guarded or blocked.

The first version runs in **shadow mode**: it observes requests and measures the
savings it *would* have produced, without changing any real behavior. Once the
shadow logs show the decisions are sane, you flip it to advisory, then enforce.

It is complementary to KV-cache compression and output guardrails: DESi acts
**before prefill / context admission**, not after the model has already received
an oversized prompt.

---

## Where it sits

```
agent builds request ──▶ DESi gateway ──▶ (decision) ──▶ your LLM client
                              │
                              └──▶ audit log (JSONL, hash-chained decisions)
```

The gateway never calls an LLM and never performs the action itself. It returns
a decision plus flags (`skip_llm`, `requires_user_confirmation`, `blocked`,
`need_verifier`) that your existing agent loop honors.

## Input / output

**Input** (one JSON object per request):

```json
{
  "request_id": "string",
  "session_id": "string",
  "user_message": "string",
  "system_prompt": "string|null",
  "history": ["..."],
  "candidate_context": ["..."],
  "tools_available": ["..."],
  "intended_action": {"type": "none|answer|tool_call|email|calendar|file_write|external_side_effect", "description": "string|null"},
  "requested_model": "string|null",
  "estimated_prompt_tokens": 0,
  "metadata": {}
}
```

**Output** (the decision):

```json
{
  "request_id": "string",
  "mode": "no_llm|small_model|cheap_model|strong_model|retrieve_first|verify|ask_user|guarded|block",
  "context_policy": "none|minimal|state_slice|retrieval|full",
  "action_policy": "allow|ask_before_action|verify_before_action|block",
  "admitted_context": ["..."],
  "rejected_context_summary": "string",
  "model_hint": "string|null",
  "max_prompt_tokens": 0,
  "need_retrieval": true,
  "need_verifier": true,
  "risk": "low|medium|high",
  "estimated_baseline_tokens": 0,
  "estimated_admitted_tokens": 0,
  "estimated_token_saving_ratio": 0.0,
  "reasons": ["..."],
  "audit_id": "string"
}
```

## Runtime modes

| Mode | What it does |
|---|---|
| **shadow** (default) | Computes and logs the decision. Returns the request **unchanged**. Nothing about the real call changes. |
| **advisory** | Same, plus a `suggested_request` (reduced context / model hint applied). The caller may adopt or ignore it. |
| **enforce** | Applies the decision: reduces context, swaps in `model_hint`, sets `skip_llm` for `no_llm`, sets `requires_user_confirmation` for guarded/ask_user, and refuses (`blocked`) for `block`. |

```python
from integrations.openclaw_desi_gateway import DesiGateway

gw = DesiGateway(mode="shadow")           # default; safe to run in production
result = gw.process(event_dict)           # event matches the input schema above
result.decision.mode                      # what DESi decided
result.effective_request                  # in shadow == the original request
```

To move a call site onto DESi's decision, switch the mode:

```python
DesiGateway(mode="advisory")   # inspect result.suggested_request, adopt if you trust it
DesiGateway(mode="enforce")    # honor result.skip_llm / .blocked / .requires_user_confirmation / .effective_request
```

## Replay / benchmarking

Run recorded events through the gateway offline and get a savings report:

```bash
python -m integrations.openclaw_desi_gateway.replay \
  --input examples/openclaw_events.jsonl \
  --mode shadow \
  --output runs/desi_gateway_shadow.jsonl \
  --report runs/desi_gateway_report.md \
  --cost-config integrations/openclaw_desi_gateway/cost_model.example.json
```

The report shows total requests, baseline vs admitted prompt tokens, estimated
token (and, with a cost config, dollar) savings, how many calls DESi would skip
or downgrade, how many need retrieval/verifier, and the mode/risk distribution.

## Cost model

Cost reporting is optional and carries **no provider secrets**. Supply a JSON
file of input prices per 1M tokens (see `cost_model.example.json`). With no cost
config, the report shows **token savings only** — it never invents dollar
figures.

## How the decision is made

The decision is a **pure function of the request** — same request in, same
decision out, same `audit_id`. It reuses the existing DESi router rather than
inventing a second architecture:

- `desi_router.policy.classify` — deterministic task classing.
- `desi_router.router.EpistemicRouter` + `routing_table.json` — the empirically
  measured model pick, surfaced as `model_hint`.
- `desi_router.governance.modes` — the epistemic mode vocabulary the gateway's
  `state_slice` / `guarded` / `ask_user` / retrieval decisions map onto.
- `desi_router.audit.AuditRecord` — the hash that becomes `audit_id`.

## What's real vs. estimated

Token/cost numbers in shadow mode are **estimates** from a crude char/4
tokenizer applied consistently to both the baseline and admitted sides. They are
directionally useful for spotting waste, not a billing statement. No claims
about realized savings are made until enforce-mode logs exist.
