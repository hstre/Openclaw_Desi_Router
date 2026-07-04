"""Replay / benchmark CLI.

Feed recorded OpenClaw-style events (JSONL, one gateway request per line)
through the gateway and produce:

* a JSONL output with one decision per request,
* a JSONL audit log (append-only, hash-chained decisions),
* a markdown report with token/cost savings and the decision distribution.

Usage::

    python -m integrations.openclaw_desi_gateway.replay \
        --input examples/openclaw_events.jsonl \
        --mode shadow \
        --output runs/desi_gateway_shadow.jsonl \
        --report runs/desi_gateway_report.md \
        [--cost-config integrations/openclaw_desi_gateway/cost_model.example.json] \
        [--audit runs/desi_gateway_audit.jsonl]

No network, no LLM: the replay is fully offline and deterministic.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from integrations.openclaw_desi_gateway.audit import verify_chain
from integrations.openclaw_desi_gateway.cost_model import CostModel
from integrations.openclaw_desi_gateway.engine import is_strong_model
from integrations.openclaw_desi_gateway.gateway import GATEWAY_MODES, SHADOW, DesiGateway
from integrations.openclaw_desi_gateway.schemas import SchemaError


def replay(
    input_path: str | Path,
    mode: str = SHADOW,
    output_path: str | Path | None = None,
    report_path: str | Path | None = None,
    cost_config: str | Path | None = None,
    audit_path: str | Path | None = None,
) -> dict:
    """Run the gateway over a JSONL event file; return the stats dict."""
    input_path = Path(input_path)
    audit_path = Path(audit_path) if audit_path else Path("runs/desi_gateway_audit.jsonl")
    gw = DesiGateway(mode=mode, audit_path=audit_path)
    costs = CostModel.load(cost_config)

    stats: dict = {
        "total_requests": 0,
        "invalid_events": 0,
        "baseline_prompt_tokens": 0,
        "admitted_prompt_tokens": 0,
        "skipped_calls": 0,          # mode == no_llm
        "downgraded_calls": 0,       # strong requested -> small/cheap/no_llm
        "need_retrieval": 0,
        "need_verifier": 0,
        "ask_user": 0,
        "guarded_or_blocked": 0,
        "mode_distribution": Counter(),
        "risk_distribution": Counter(),
        "baseline_cost_usd": 0.0 if costs.enabled else None,
        "admitted_cost_usd": 0.0 if costs.enabled else None,
    }

    results = []
    with input_path.open(encoding="utf-8") as f:
        for lineno, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                event = json.loads(line)
                result = gw.process(event)
            except (json.JSONDecodeError, SchemaError) as e:
                stats["invalid_events"] += 1
                results.append({"line": lineno, "error": str(e)})
                continue
            d = result.decision
            stats["total_requests"] += 1
            stats["baseline_prompt_tokens"] += d.estimated_baseline_tokens
            stats["admitted_prompt_tokens"] += d.estimated_admitted_tokens
            stats["mode_distribution"][d.mode] += 1
            stats["risk_distribution"][d.risk] += 1
            if d.mode == "no_llm":
                stats["skipped_calls"] += 1
            requested = event.get("requested_model")
            if is_strong_model(requested) and d.mode in ("no_llm", "small_model", "cheap_model"):
                stats["downgraded_calls"] += 1
            if d.need_retrieval:
                stats["need_retrieval"] += 1
            if d.need_verifier:
                stats["need_verifier"] += 1
            if d.mode == "ask_user":
                stats["ask_user"] += 1
            if d.mode in ("guarded", "block") or d.action_policy in (
                "ask_before_action", "verify_before_action", "block",
            ):
                stats["guarded_or_blocked"] += 1
            if costs.enabled:
                base_cost = costs.input_cost_usd(requested, d.estimated_baseline_tokens)
                adm_model = d.model_hint or requested
                adm_cost = costs.input_cost_usd(adm_model, d.estimated_admitted_tokens)
                stats["baseline_cost_usd"] += base_cost or 0.0
                stats["admitted_cost_usd"] += adm_cost or 0.0
            results.append(result.to_dict())

    base, adm = stats["baseline_prompt_tokens"], stats["admitted_prompt_tokens"]
    stats["estimated_token_saving_ratio"] = round(1 - adm / base, 4) if base else 0.0
    stats["mode_distribution"] = dict(stats["mode_distribution"])
    stats["risk_distribution"] = dict(stats["risk_distribution"])
    # Verify the append-only hash chain we just wrote.
    chain_ok, chain_msg = verify_chain(audit_path)
    stats["audit_chain_valid"] = chain_ok
    stats["audit_chain_message"] = chain_msg

    if output_path:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("w", encoding="utf-8") as f:
            for r in results:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    if report_path:
        rp = Path(report_path)
        rp.parent.mkdir(parents=True, exist_ok=True)
        rp.write_text(render_report(stats, mode, input_path), encoding="utf-8")

    return stats


def render_report(stats: dict, mode: str, input_path: Path) -> str:
    base, adm = stats["baseline_prompt_tokens"], stats["admitted_prompt_tokens"]
    lines = [
        "# DESi Gateway replay report",
        "",
        f"- Input: `{input_path}`",
        f"- Gateway mode: **{mode}**",
        f"- Total requests: **{stats['total_requests']}**"
        + (f" ({stats['invalid_events']} invalid events skipped)"
           if stats["invalid_events"] else ""),
        "",
        "## Estimated savings (prompt/prefill side)",
        "",
        "| Metric | Value |",
        "|---|---|",
        f"| Baseline prompt tokens | {base:,} |",
        f"| Admitted prompt tokens | {adm:,} |",
        f"| Estimated token saving | **{stats['estimated_token_saving_ratio']:.1%}** |",
    ]
    if stats["baseline_cost_usd"] is not None:
        saved = stats["baseline_cost_usd"] - stats["admitted_cost_usd"]
        lines += [
            f"| Baseline input cost (est.) | ${stats['baseline_cost_usd']:.4f} |",
            f"| Admitted input cost (est.) | ${stats['admitted_cost_usd']:.4f} |",
            f"| Estimated cost saving | **${saved:.4f}** |",
        ]
    else:
        lines.append("| Cost estimate | *(no cost config supplied — token savings only)* |")
    lines += [
        "",
        "## Decision counters",
        "",
        "| Counter | Count |",
        "|---|---|",
        f"| Calls DESi would skip entirely (`no_llm`) | {stats['skipped_calls']} |",
        f"| Expensive calls DESi would downgrade | {stats['downgraded_calls']} |",
        f"| Requests requiring retrieval | {stats['need_retrieval']} |",
        f"| Requests requiring a verifier | {stats['need_verifier']} |",
        f"| `ask_user` decisions | {stats['ask_user']} |",
        f"| Guarded / blocked / verify-gated actions | {stats['guarded_or_blocked']} |",
        "",
        "## Mode distribution",
        "",
        "| Mode | Count |",
        "|---|---|",
    ]
    for m, c in sorted(stats["mode_distribution"].items(), key=lambda kv: -kv[1]):
        lines.append(f"| `{m}` | {c} |")
    lines += ["", "## Risk distribution", "", "| Risk | Count |", "|---|---|"]
    for r, c in sorted(stats["risk_distribution"].items()):
        lines.append(f"| {r} | {c} |")
    if "audit_chain_valid" in stats:
        state = "valid ✓" if stats["audit_chain_valid"] else "BROKEN ✗"
        lines += [
            "",
            "## Audit chain",
            "",
            f"- Append-only hash chain: **{state}** — {stats['audit_chain_message']}",
        ]
    lines += [
        "",
        "---",
        "*Estimated token/cost reductions on this synthetic replay fixture. "
        "Real savings require logs from actual OpenClaw traffic; no claims about "
        "realized savings until enforce-mode logs exist.*",
        "",
    ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="python -m integrations.openclaw_desi_gateway.replay",
        description="Replay OpenClaw-style events through the DESi gateway (offline).",
    )
    ap.add_argument("--input", required=True, help="JSONL file, one gateway request per line")
    ap.add_argument("--mode", default=SHADOW, choices=GATEWAY_MODES)
    ap.add_argument("--output", default=None, help="JSONL decisions output path")
    ap.add_argument("--report", default=None, help="Markdown report output path")
    ap.add_argument("--cost-config", default=None, help="Optional JSON cost config")
    ap.add_argument("--audit", default=None,
                    help="Audit JSONL path (default runs/desi_gateway_audit.jsonl)")
    args = ap.parse_args(argv)

    stats = replay(
        input_path=args.input,
        mode=args.mode,
        output_path=args.output,
        report_path=args.report,
        cost_config=args.cost_config,
        audit_path=args.audit,
    )
    print(json.dumps(stats, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
