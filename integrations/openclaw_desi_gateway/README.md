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
a decision plus explicit top-level operational flags (below) that your existing
agent loop honors.

### Operational flags on `GatewayResult`

In **enforce** mode these tell the host loop exactly what to do. `halt_before_llm`
is the hard contract: while it is `True`, do **not** send `effective_request`
until the named gate is satisfied.

| Flag | Meaning |
|---|---|
| `blocked` | Refuse the call outright. |
| `skip_llm` + `tool_route` | Run the named deterministic tool instead of the LLM. |
| `requires_user_input` | Ask `clarification_question`, then stop. |
| `requires_user_confirmation` | Confirm the side-effect action before executing. |
| `need_retrieval` | Retrieve context before calling. |
| `need_verifier` | Run a verifier before acting on the answer. |
| `halt_before_llm` | Do not send an LLM call yet (set for block / no_llm / ask_user / verify / retrieve_first). |
| `tool_route` | `{"tool", "input", "reason"}` when a deterministic tool covers the task, else `null`. |
| `clarification_question` | The question to ask when `requires_user_input`. |

`need_retrieval` / `need_verifier` are descriptive and set in every mode;
the acting flags (`blocked`, `skip_llm`, `halt_before_llm`,
`requires_user_input`, `requires_user_confirmation`, `tool_route`) are asserted
**only in enforce** — shadow and advisory leave them neutral so nothing can act
on them.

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
| **enforce** | Applies the decision and asserts the operational flags above. `no_llm` only skips the LLM when a `tool_route` exists; `ask_user` / `verify` / `retrieve_first` / `block` / `no_llm` all set `halt_before_llm` so the loop cannot silently continue. |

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
DesiGateway(mode="enforce")    # honor result.blocked / .halt_before_llm / .skip_llm / .tool_route / …
```

## Wiring into OpenClaw

`adapter.py` is the (deliberately shallow) boundary — no deep OpenClaw
integration yet:

```python
from integrations.openclaw_desi_gateway import DesiGateway, from_openclaw_call, to_openclaw_call

gw = DesiGateway(mode="shadow")
req = from_openclaw_call(raw_openclaw_call)     # generic dict -> GatewayRequest
directive = to_openclaw_call(gw.process(req))   # GatewayResult -> {"directive": ..., ...}
```

`to_openclaw_call` collapses the flags into a single `directive`
(`call_llm` / `run_tool` / `ask_user` / `retrieve_first` / `verify_first` /
`confirm_then_act` / `block`). The `# MAP:` comments in `adapter.py` mark what a
real wiring must still pull from OpenClaw's provider/agent-call layer (message
extraction, model-id mapping, tool execution).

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
- `desi_router.audit.AuditRecord` — the per-decision hash that becomes `audit_id`.

## Audit log

The audit log is an **append-only, hash-chained JSONL** file. Each line carries:

- `decision_hash` — sha256 over the canonical (query, constraints, decision);
  same request in → same hash. This is the `audit_id`.
- `prev_hash` / `chain_hash` — `chain_hash = sha256(prev_hash + decision_hash +
  core_fields)`, with `prev_hash` = the previous line's `chain_hash` (genesis =
  64 zeros). Tampering with, reordering, or deleting a line breaks the chain
  from that point on.

`verify_chain(path)` recomputes the chain and returns `(ok, message)`; the replay
report prints the result. The chain state is recovered from the existing file on
open, so appends continue correctly across process/container restarts.

## What's real vs. estimated

Token/cost numbers are **estimates** from a crude char/4 tokenizer applied
consistently to both the baseline and admitted sides. On the included **synthetic
replay fixture**, the gateway estimates ~23.5% prompt-token reduction in shadow
mode. That number comes from artificial fixture events — **real savings require
logs from actual OpenClaw traffic.** No claims about realized savings are made
until enforce-mode logs exist.

> Note on `state_slice`: it is currently a **placeholder** — history-tail (last
> few turns) + lexical context admission, not yet a real state selector. A true
> state slice needs a Layer-9-style selector; the name is kept stable in the
> output schema but treat it as `history_tail_slice` for now.
