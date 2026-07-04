# Openclaw DESi Router

A lightweight **pre-call gateway** that puts DESi in front of OpenClaw-style LLM
agents. Before an agent sends an expensive request, DESi decides whether the
call is justified, whether the context should be reduced, whether a cheaper
model is enough, whether retrieval or a verifier is needed, whether to ask the
user, or whether to guard/block the action — and measures the savings it would
produce.

> **Stop wasting expensive LLM calls before they happen.**

The gateway runs in **shadow mode by default**: it observes and logs, without
changing any real behavior.

## Layout

```
desi_router/                          # vendored verbatim from hstre/DESi (see VENDORED.md)
integrations/openclaw_desi_gateway/   # the adapter — start here
  ├─ README.md                        # full docs for the gateway
  ├─ schemas.py                       # request/decision schemas + validation
  ├─ engine.py                        # deterministic decision core (no LLM)
  ├─ gateway.py                       # shadow / advisory / enforce
  ├─ audit.py                         # JSONL, hash-chained decision log
  ├─ cost_model.py                    # optional, config-driven cost estimate
  └─ replay.py                        # offline replay / benchmark CLI
examples/openclaw_events.jsonl        # 22 mixed example requests
tests/                                # offline pytest suite (no network)
```

## Quick start

```bash
python -m pytest -q                                 # run the tests (offline)

python -m integrations.openclaw_desi_gateway.replay \
  --input examples/openclaw_events.jsonl \
  --mode shadow \
  --output runs/desi_gateway_shadow.jsonl \
  --report runs/desi_gateway_report.md \
  --cost-config integrations/openclaw_desi_gateway/cost_model.example.json
```

Full documentation: [`integrations/openclaw_desi_gateway/README.md`](integrations/openclaw_desi_gateway/README.md).

The `desi_router/` package is vendored from the upstream DESi repo and must not
be edited here — see [`desi_router/VENDORED.md`](desi_router/VENDORED.md).
