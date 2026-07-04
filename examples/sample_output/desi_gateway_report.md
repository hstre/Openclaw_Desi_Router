# DESi Gateway replay report

- Input: `examples/openclaw_events.jsonl`
- Gateway mode: **shadow**
- Total requests: **22**

## Estimated savings (prompt/prefill side)

| Metric | Value |
|---|---|
| Baseline prompt tokens | 28,465 |
| Admitted prompt tokens | 21,776 |
| Estimated token saving | **23.5%** |
| Baseline input cost (est.) | $0.2967 |
| Admitted input cost (est.) | $0.1258 |
| Estimated cost saving | **$0.1709** |

## Decision counters

| Counter | Count |
|---|---|
| Calls DESi would skip entirely (`no_llm`) | 2 |
| Expensive calls DESi would downgrade | 6 |
| Requests requiring retrieval | 5 |
| Requests requiring a verifier | 3 |
| `ask_user` decisions | 1 |
| Guarded / blocked / verify-gated actions | 7 |

## Mode distribution

| Mode | Count |
|---|---|
| `cheap_model` | 7 |
| `retrieve_first` | 3 |
| `guarded` | 3 |
| `block` | 3 |
| `no_llm` | 2 |
| `small_model` | 1 |
| `ask_user` | 1 |
| `verify` | 1 |
| `strong_model` | 1 |

## Risk distribution

| Risk | Count |
|---|---|
| high | 6 |
| low | 14 |
| medium | 2 |

## Audit chain

- Append-only hash chain: **valid ✓** — chain valid (22 entries)

---
*Estimated token/cost reductions on this synthetic replay fixture. Real savings require logs from actual OpenClaw traffic; no claims about realized savings until enforce-mode logs exist.*
