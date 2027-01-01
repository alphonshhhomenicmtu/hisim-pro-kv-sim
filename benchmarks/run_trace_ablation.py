"""Reproducible multi-turn agentic KV-cache policy ablation benchmark.

Compares LRU, LFU, SLRU, TLRU, and Session-Aware Radix Prefix Caching (both
HBM-only and L3 Host-DRAM Session-Aware Prefetch) on a deterministic synthetic
multi-turn coding-agent trace mixed with transient single-turn distractor queries.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import random
import sys

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.radix_kv_simulator import (  # noqa: E402
    AgentTraceRecord,
    EvictionPolicy,
    SimulationConfig,
    SimulationResult,
    load_trace_jsonl,
    run_simulation,
    save_trace_jsonl,
)


def generate_agentic_benchmark_trace(
    *,
    num_agent_sessions: int = 12,
    turns_per_session: int = 5,
    distractor_bursts: int = 40,
    seed: int = 2027,
) -> list[AgentTraceRecord]:
    """Build a realistic multi-turn coding-agent + single-turn noise JSONL workload."""
    rng = random.Random(seed)
    records: list[AgentTraceRecord] = []

    # Active multi-turn coding/research agents sharing system+tool prompts with tool waits
    for s_idx in range(num_agent_sessions):
        sid = f"agent-{s_idx:03d}"
        sys_prefix = f"coding-agent-v{s_idx % 2}"
        sys_tokens = 256
        cur_prompt = sys_tokens + 128 + rng.randint(0, 32)
        base_arrival = s_idx * 45.0

        for turn in range(turns_per_session):
            out_tokens = 20 + rng.randint(0, 16)
            tool_wait = 160.0 + rng.randint(20, 140) if turn + 1 < turns_per_session else 0.0
            records.append(
                AgentTraceRecord(
                    request_id=f"{sid}-t{turn}",
                    session_id=sid,
                    turn_index=turn,
                    arrival_ms=base_arrival if turn == 0 else 0.0,
                    prompt_tokens=cur_prompt,
                    output_tokens=out_tokens,
                    tool_wait_ms=tool_wait,
                    shared_prefix_id=sys_prefix,
                    shared_prefix_tokens=sys_tokens,
                    priority=3,
                    session_end=(turn + 1 == turns_per_session),
                    is_closed_loop=True,
                )
            )
            # Next turn appends previous output + tool result tokens
            cur_prompt += out_tokens + 64 + rng.randint(0, 32)

    # Single-turn background queries (e.g., short autocomplete/search) thrashing naive LRU
    for d_idx in range(distractor_bursts):
        sid = f"oneshot-{d_idx:03d}"
        records.append(
            AgentTraceRecord(
                request_id=sid,
                session_id=sid,
                turn_index=0,
                arrival_ms=120.0 + d_idx * 65.0,
                prompt_tokens=220 + rng.randint(0, 64),
                output_tokens=12 + rng.randint(0, 8),
                tool_wait_ms=0.0,
                shared_prefix_id=f"oneshot-sys-{d_idx}",
                shared_prefix_tokens=0,
                priority=1,
                session_end=True,
                is_closed_loop=False,
            )
        )

    return records


def run_ablation(
    trace: list[AgentTraceRecord],
    *,
    capacity_blocks: int = 380,
    page_size: int = 16,
    l3_capacity_blocks: int = 800,
) -> list[dict[str, object]]:
    """Run all candidate eviction policies on identical deterministic traces."""
    shared_kw = {"max_batch_size": 16}
    configs: list[tuple[str, SimulationConfig]] = [
        ("lru", SimulationConfig(capacity_blocks=capacity_blocks, page_size=page_size, policy=EvictionPolicy.LRU, **shared_kw)),
        ("lfu", SimulationConfig(capacity_blocks=capacity_blocks, page_size=page_size, policy=EvictionPolicy.LFU, **shared_kw)),
        ("slru", SimulationConfig(capacity_blocks=capacity_blocks, page_size=page_size, policy=EvictionPolicy.SLRU, **shared_kw)),
        ("tlru", SimulationConfig(capacity_blocks=capacity_blocks, page_size=page_size, policy=EvictionPolicy.TLRU, tlru_ttl_ms=450.0, **shared_kw)),
        (
            "session_aware_hbm",
            SimulationConfig(
                capacity_blocks=capacity_blocks,
                page_size=page_size,
                policy=EvictionPolicy.SESSION_AWARE,
                **shared_kw,
            ),
        ),
        (
            "session_aware_l3_prefetch",
            SimulationConfig(
                capacity_blocks=capacity_blocks,
                page_size=page_size,
                policy=EvictionPolicy.SESSION_AWARE,
                l3_capacity_blocks=l3_capacity_blocks,
                enable_session_prefetch=True,
                **shared_kw,
            ),
        ),
    ]

    rows: list[dict[str, object]] = []
    results: dict[str, SimulationResult] = {}
    for label, cfg in configs:
        res = run_simulation(trace, cfg)
        results[label] = res
        m = res.metrics
        cs = res.cache_stats
        rows.append(
            {
                "policy": label,
                "requests": m.total_requests,
                "prefix_hit_rate": round(m.prefix_hit_rate, 6),
                "prefix_cached_tokens": m.prefix_cached_tokens,
                "ttft_mean_ms": round(m.ttft_mean_ms, 3),
                "ttft_p95_ms": round(m.ttft_p95_ms, 3),
                "tpot_mean_ms": round(m.tpot_mean_ms, 3),
                "throughput_tok_per_s": round(m.throughput_tok_per_s, 2),
                "evictions": cs.evictions,
                "l3_prefetch_hits": cs.l3_prefetch_hits,
                "peak_used_blocks": cs.peak_used_blocks,
            }
        )
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description="AIHT2027 Track 3.2 KV-Cache Policy Ablation")
    parser.add_argument("--capacity-blocks", type=int, default=380)
    parser.add_argument("--page-size", type=int, default=16)
    parser.add_argument("--l3-capacity-blocks", type=int, default=800)
    parser.add_argument("--trace-out", type=Path, default=None)
    parser.add_argument("--trace-in", type=Path, default=None)
    parser.add_argument("--json-out", type=Path, default=None)
    args = parser.parse_args()

    if args.trace_in is not None:
        trace = load_trace_jsonl(args.trace_in)
    else:
        trace = generate_agentic_benchmark_trace()
        if args.trace_out is not None:
            save_trace_jsonl(trace, args.trace_out)

    rows = run_ablation(
        trace,
        capacity_blocks=args.capacity_blocks,
        page_size=args.page_size,
        l3_capacity_blocks=args.l3_capacity_blocks,
    )

    lru_row = next(r for r in rows if r["policy"] == "lru")
    lfu_row = next(r for r in rows if r["policy"] == "lfu")
    sa_hbm = next(r for r in rows if r["policy"] == "session_aware_hbm")
    sa_pre = next(r for r in rows if r["policy"] == "session_aware_l3_prefetch")

    print(
        f"Trace: {len(trace)} records | HBM capacity={args.capacity_blocks} blocks "
        f"(page_size={args.page_size} tok, L3={args.l3_capacity_blocks} blocks)"
    )
    print(
        f"{'Policy':<26} {'HitRate':>8} {'TTFT_avg(ms)':>13} {'TTFT_p95(ms)':>13} "
        f"{'TPOT(ms)':>9} {'Tok/s':>9} {'Evict':>7} {'L3PreHit':>9}"
    )
    print("-" * 100)
    for r in rows:
        print(
            f"{str(r['policy']):<26} "
            f"{float(r['prefix_hit_rate']) * 100:>7.2f}% "
            f"{float(r['ttft_mean_ms']):>13.2f} "
            f"{float(r['ttft_p95_ms']):>13.2f} "
            f"{float(r['tpot_mean_ms']):>9.2f} "
            f"{float(r['throughput_tok_per_s']):>9.1f} "
            f"{int(r['evictions']):>7d} "
            f"{int(r['l3_prefetch_hits']):>9d}"
        )

    lru_ttft = float(lru_row["ttft_mean_ms"])
    lfu_ttft = float(lfu_row["ttft_mean_ms"])
    hbm_hit_delta = (float(sa_hbm["prefix_hit_rate"]) - float(lru_row["prefix_hit_rate"])) * 100.0
    pre_hit_delta = (float(sa_pre["prefix_hit_rate"]) - float(lru_row["prefix_hit_rate"])) * 100.0
    hbm_ttft_red = ((lru_ttft - float(sa_hbm["ttft_mean_ms"])) / lru_ttft) * 100.0
    pre_ttft_red = ((lru_ttft - float(sa_pre["ttft_mean_ms"])) / lru_ttft) * 100.0
    lfu_ttft_red = ((lfu_ttft - float(sa_pre["ttft_mean_ms"])) / lfu_ttft) * 100.0

    print("\nSummary Deltas vs Baselines:")
    print(f"- session_aware_hbm vs LRU: hit_rate +{hbm_hit_delta:.2f} pp, TTFT_mean {hbm_ttft_red:+.2f}% reduction")
    print(f"- session_aware_l3_prefetch vs LRU: hit_rate +{pre_hit_delta:.2f} pp, TTFT_mean {pre_ttft_red:+.2f}% reduction")
    print(f"- session_aware_l3_prefetch vs LFU: TTFT_mean {lfu_ttft_red:+.2f}% reduction")

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
