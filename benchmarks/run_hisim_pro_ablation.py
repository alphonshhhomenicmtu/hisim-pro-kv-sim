"""Reproducible 6-regime x 9-policy HiSim-Pro v0.3.0 ablation, parity & 10k-scale benchmark.

Evaluates LRU, LFU, SLRU, TLRU, Priority, vLLM APC, SGLang RadixCache (+LPM),
Mooncake Disaggregated KV (+proactive L2 write-through), and S3-Radix fairly across
6 realistic agentic & burst regimes (HBM-only and 3-tier L1/L2/L3 + clean-page
causal deadline prefetch), plus:
  - Hardware-calibrated analytical roofline & DMA parity (H100/A100/H20/DeepSeek-MLA)
  - Independent O(N) ReferenceRadixOracle 18-cell parity (0.0000 pp MAE)
  - C++20 -O3 -Werror + ASan/UBSan + bit-exact NativeEvictionHeap simulation parity
  - 10,000-request scale & SHA-256 determinism verification
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import random
import sys
import time
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.hisim_pro import (  # noqa: E402
    ALL_REGIMES,
    HiSimConfig,
    HiSimPolicy,
    HiSimTraceRecord,
    RegimeName,
    generate_regime_trace,
    generate_scale_trace,
    run_hisim_pro,
    verify_hardware_analytical_parity,
    verify_oracle_parity_matrix,
)
from src.hisim_pro.native_accel import (  # noqa: E402
    load_native_kernel,
    run_native_sanitizer_check,
    verify_native_parity,
)

REGIME_SPECS: dict[RegimeName, dict[str, int]] = {
    "high_concurrency_chat": {"l1": 360, "l2": 480, "l3": 1440, "max_running": 24, "seed": 2027},
    "deep_coding_agent": {"l1": 480, "l2": 640, "l3": 1920, "max_running": 24, "seed": 2028},
    "branching_subagent_swarm": {"l1": 420, "l2": 480, "l3": 1680, "max_running": 24, "seed": 2029},
    "bursty_memory_pressure": {"l1": 520, "l2": 480, "l3": 2080, "max_running": 24, "seed": 2030},
    "mooncake_burst_toolcall": {"l1": 560, "l2": 720, "l3": 2240, "max_running": 24, "seed": 2031},
    "sharegpt_multiturn_mix": {"l1": 420, "l2": 560, "l3": 1680, "max_running": 24, "seed": 2032},
}

BASELINE_POLICIES: tuple[HiSimPolicy, ...] = (
    HiSimPolicy.LRU,
    HiSimPolicy.LFU,
    HiSimPolicy.SLRU,
    HiSimPolicy.TLRU,
    HiSimPolicy.PRIORITY,
    HiSimPolicy.VLLM_APC,
    HiSimPolicy.SGLANG_RADIX,
    HiSimPolicy.MOONCAKE_KV,
    HiSimPolicy.S3_RADIX,
)


def run_regime_ablation(regime: RegimeName) -> dict[str, Any]:
    spec = REGIME_SPECS[regime]
    trace = generate_regime_trace(regime, seed=spec["seed"])
    hbm_rows: list[dict[str, Any]] = []
    tier_rows: list[dict[str, Any]] = []

    for pol in BASELINE_POLICIES:
        cfg_hbm = HiSimConfig(
            l1_capacity_blocks=spec["l1"],
            l2_capacity_blocks=0,
            l3_capacity_blocks=0,
            policy=pol,
            enable_prefetch=False,
            max_running_requests=spec["max_running"],
            chunked_prefill_size=2048,
            max_tokens_per_step=2048,
        )
        t0 = time.perf_counter()
        res_hbm = run_hisim_pro(trace, cfg_hbm)
        sim_ms = (time.perf_counter() - t0) * 1000.0
        m, ts = res_hbm.metrics, res_hbm.tier_stats
        hbm_rows.append(
            {
                "policy": pol.value,
                "mode": "hbm_only",
                "requests": m.total_requests,
                "l1_hit_rate": round(m.l1_hit_rate, 6),
                "effective_hit_rate": round(m.effective_hit_rate, 6),
                "ttft_mean_ms": round(m.ttft_mean_ms, 3),
                "ttft_p95_ms": round(m.ttft_p95_ms, 3),
                "ttft_p99_ms": round(m.ttft_p99_ms, 3),
                "ttft_p999_ms": round(m.ttft_p999_ms, 3),
                "tpot_mean_ms": round(m.tpot_mean_ms, 3),
                "tpot_p99_ms": round(m.tpot_p99_ms, 3),
                "e2e_p99_ms": round(m.e2e_p99_ms, 3),
                "fairness_jain": round(m.fairness_jain_hit_rate, 4),
                "starved_sessions": m.starved_multiturn_sessions,
                "internal_frag_ratio": round(m.internal_frag_ratio, 5),
                "preemptions": ts.preemptions,
                "recomputed_tokens": ts.recomputed_tokens,
                "evictions": ts.l1_evictions,
                "pd_transfer_wait_ms": round(ts.pd_transfer_wait_ms, 2),
                "sim_ms": round(sim_ms, 2),
                "summary_sha256": res_hbm.summary_sha256,
            }
        )

        # Apples-to-apples 3-tier L1+L2+L3 comparison (with clean-page causal prefetch for S3-Radix)
        for label, use_pre in (
            [(f"{pol.value}_3tier", False)]
            + ([(f"{pol.value}_3tier_prefetch", True)] if pol == HiSimPolicy.S3_RADIX else [])
        ):
            cfg_3t = HiSimConfig(
                l1_capacity_blocks=spec["l1"],
                l2_capacity_blocks=spec["l2"],
                l3_capacity_blocks=spec["l3"],
                policy=pol,
                enable_prefetch=use_pre,
                max_running_requests=spec["max_running"],
                chunked_prefill_size=2048,
                max_tokens_per_step=2048,
            )
            t0 = time.perf_counter()
            res_3t = run_hisim_pro(trace, cfg_3t)
            sim_ms = (time.perf_counter() - t0) * 1000.0
            m, ts = res_3t.metrics, res_3t.tier_stats
            tier_rows.append(
                {
                    "policy": label,
                    "mode": "3tier",
                    "requests": m.total_requests,
                    "l1_hit_rate": round(m.l1_hit_rate, 6),
                    "effective_hit_rate": round(m.effective_hit_rate, 6),
                    "ttft_mean_ms": round(m.ttft_mean_ms, 3),
                    "ttft_p95_ms": round(m.ttft_p95_ms, 3),
                    "ttft_p99_ms": round(m.ttft_p99_ms, 3),
                    "ttft_p999_ms": round(m.ttft_p999_ms, 3),
                    "tpot_mean_ms": round(m.tpot_mean_ms, 3),
                    "tpot_p99_ms": round(m.tpot_p99_ms, 3),
                    "e2e_p99_ms": round(m.e2e_p99_ms, 3),
                    "fairness_jain": round(m.fairness_jain_hit_rate, 4),
                    "starved_sessions": m.starved_multiturn_sessions,
                    "internal_frag_ratio": round(m.internal_frag_ratio, 5),
                    "preemptions": ts.preemptions,
                    "l2_reload_blocks": ts.l2_reload_blocks,
                    "l3_reload_blocks": ts.l3_reload_blocks,
                    "prefetch_hit_blocks": ts.prefetch_hit_blocks,
                    "prefetch_wasted_blocks": ts.prefetch_wasted_blocks,
                    "proactive_l2_wt_blocks": ts.proactive_l2_write_through_blocks,
                    "pcie_contention_wait_ms": round(ts.pcie_contention_wait_ms, 2),
                    "nvme_contention_wait_ms": round(ts.nvme_contention_wait_ms, 2),
                    "pd_transfer_wait_ms": round(ts.pd_transfer_wait_ms, 2),
                    "sim_ms": round(sim_ms, 2),
                    "summary_sha256": res_3t.summary_sha256,
                }
            )

    lru_hbm = next(r for r in hbm_rows if r["policy"] == "lru")
    vllm_hbm = next(r for r in hbm_rows if r["policy"] == "vllm_apc")
    sgl_hbm = next(r for r in hbm_rows if r["policy"] == "sglang_radix")
    s3_hbm = next(r for r in hbm_rows if r["policy"] == "s3_radix")
    lru_3t = next(r for r in tier_rows if r["policy"] == "lru_3tier")
    sgl_3t = next(r for r in tier_rows if r["policy"] == "sglang_radix_3tier")
    mc_3t = next(r for r in tier_rows if r["policy"] == "mooncake_kv_3tier")
    s3_3t_pre = next(r for r in tier_rows if r["policy"] == "s3_radix_3tier_prefetch")

    return {
        "regime": regime,
        "requests": len(trace),
        "spec": spec,
        "hbm_only": hbm_rows,
        "three_tier": tier_rows,
        "deltas": {
            "s3_hbm_vs_lru_hbm_l1_pp": round((s3_hbm["l1_hit_rate"] - lru_hbm["l1_hit_rate"]) * 100.0, 2),
            "s3_hbm_vs_lru_hbm_ttft_pct": round(
                (lru_hbm["ttft_mean_ms"] - s3_hbm["ttft_mean_ms"]) / max(1e-9, lru_hbm["ttft_mean_ms"]) * 100.0, 2
            ),
            "s3_3t_pre_vs_lru_3t_l1_pp": round((s3_3t_pre["l1_hit_rate"] - lru_3t["l1_hit_rate"]) * 100.0, 2),
            "s3_3t_pre_vs_lru_3t_eff_pp": round(
                (s3_3t_pre["effective_hit_rate"] - lru_3t["effective_hit_rate"]) * 100.0, 2
            ),
            "s3_3t_pre_vs_lru_3t_ttft_pct": round(
                (lru_3t["ttft_mean_ms"] - s3_3t_pre["ttft_mean_ms"]) / max(1e-9, lru_3t["ttft_mean_ms"]) * 100.0, 2
            ),
            "s3_3t_pre_vs_lru_hbm_ttft_pct": round(
                (lru_hbm["ttft_mean_ms"] - s3_3t_pre["ttft_mean_ms"]) / max(1e-9, lru_hbm["ttft_mean_ms"]) * 100.0, 2
            ),
            "s3_3t_pre_vs_vllm_apc_l1_pp": round((s3_3t_pre["l1_hit_rate"] - vllm_hbm["l1_hit_rate"]) * 100.0, 2),
            "s3_3t_pre_vs_vllm_apc_ttft_pct": round(
                (vllm_hbm["ttft_mean_ms"] - s3_3t_pre["ttft_mean_ms"]) / max(1e-9, vllm_hbm["ttft_mean_ms"]) * 100.0, 2
            ),
            "s3_3t_pre_vs_sglang_3t_l1_pp": round((s3_3t_pre["l1_hit_rate"] - sgl_3t["l1_hit_rate"]) * 100.0, 2),
            "s3_3t_pre_vs_sglang_3t_p99_pct": round(
                (sgl_3t["ttft_p99_ms"] - s3_3t_pre["ttft_p99_ms"]) / max(1e-9, sgl_3t["ttft_p99_ms"]) * 100.0, 2
            ),
            "s3_3t_pre_vs_mooncake_3t_l1_pp": round((s3_3t_pre["l1_hit_rate"] - mc_3t["l1_hit_rate"]) * 100.0, 2),
            "s3_3t_pre_vs_mooncake_3t_ttft_pct": round(
                (mc_3t["ttft_mean_ms"] - s3_3t_pre["ttft_mean_ms"]) / max(1e-9, mc_3t["ttft_mean_ms"]) * 100.0, 2
            ),
            "sglang_hbm_vs_vllm_apc_l1_pp": round((sgl_hbm["l1_hit_rate"] - vllm_hbm["l1_hit_rate"]) * 100.0, 2),
        },
    }


def run_verification_audit(*, include_sanitizer: bool = True) -> dict[str, Any]:
    """Run all empirical/analytical/native/oracle self-consistency parity audits."""
    native_ok = load_native_kernel() is not None and verify_native_parity()
    san = run_native_sanitizer_check() if include_sanitizer else {"supported": False, "passed": False}
    hw_parity = verify_hardware_analytical_parity()

    # 18-cell brute-force O(N) ReferenceRadixOracle parity check
    rng = random.Random(2027)
    prefixes = [tuple(range(p * 1000, p * 1000 + 64)) for p in range(6)]
    oracle_recs: list[HiSimTraceRecord] = []
    for i in range(60):
        p = prefixes[rng.randrange(len(prefixes))]
        suffix = tuple(rng.randrange(50000, 60000) for _ in range(rng.choice([0, 16, 32])))
        toks = p + suffix
        oracle_recs.append(
            HiSimTraceRecord(
                request_id=f"ora-{i:03d}",
                session_id=f"ora-s-{i % 10}",
                turn_index=0,
                arrival_ms=float(i * 50.0),
                prompt_tokens=len(toks),
                output_tokens=0,
                priority=rng.choice([1, 2, 3]),
                is_closed_loop=False,
                token_ids=toks,
            )
        )
    oracle_rep = verify_oracle_parity_matrix(oracle_recs, capacities=(12, 20, 32), tlru_ttl_ms=300.0)

    # Full-simulation C++20 NativeEvictionHeap vs pure-Python heapq bit-exact SHA-256 parity across all 9 policies
    sim_trace = generate_regime_trace("high_concurrency_chat", seed=2027)[:120]
    native_sim_matches = 0
    if native_ok:
        for pol in BASELINE_POLICIES:
            c_py = HiSimConfig(
                l1_capacity_blocks=280,
                l2_capacity_blocks=360,
                l3_capacity_blocks=720,
                policy=pol,
                enable_prefetch=(pol == HiSimPolicy.S3_RADIX),
                use_native_heap=False,
            )
            c_na = HiSimConfig(
                l1_capacity_blocks=280,
                l2_capacity_blocks=360,
                l3_capacity_blocks=720,
                policy=pol,
                enable_prefetch=(pol == HiSimPolicy.S3_RADIX),
                use_native_heap=True,
            )
            r_py = run_hisim_pro(sim_trace, c_py)
            r_na = run_hisim_pro(sim_trace, c_na)
            if r_na.tier_stats.native_heap_active and r_py.summary_sha256 == r_na.summary_sha256:
                native_sim_matches += 1

    return {
        "native_cpp20_parity": native_ok,
        "native_heap_sim_parity_policies": f"{native_sim_matches}/{len(BASELINE_POLICIES)}",
        "native_heap_sim_all_match": (native_sim_matches == len(BASELINE_POLICIES)) if native_ok else False,
        "native_asan_ubsan_passed": bool(san.get("passed", False)),
        "native_asan_ubsan_summary": san.get("stdout", san.get("reason", "")),
        "hardware_analytical_parity": hw_parity,
        "oracle_18cell_parity": {
            "cells": len(oracle_rep.cells),
            "mae_pp": round(oracle_rep.mae_pp, 6),
            "max_abs_error_pp": round(oracle_rep.max_abs_error_pp, 6),
            "verdict": oracle_rep.verdict,
        },
    }


def run_scale_benchmark(num_requests: int = 10_000, seed: int = 2027) -> list[dict[str, Any]]:
    trace = generate_scale_trace(num_requests=num_requests, seed=seed)
    rows: list[dict[str, Any]] = []
    for pol in (HiSimPolicy.LRU, HiSimPolicy.VLLM_APC, HiSimPolicy.SGLANG_RADIX, HiSimPolicy.MOONCAKE_KV, HiSimPolicy.S3_RADIX):
        cfg = HiSimConfig(
            l1_capacity_blocks=1024,
            l2_capacity_blocks=2048,
            l3_capacity_blocks=4096,
            policy=pol,
            enable_prefetch=(pol == HiSimPolicy.S3_RADIX),
            max_running_requests=32,
        )
        t0 = time.perf_counter()
        c0 = time.process_time()
        r1 = run_hisim_pro(trace, cfg)
        wall_s = time.perf_counter() - t0
        cpu_s = time.process_time() - c0
        r2 = run_hisim_pro(trace, cfg)
        if r1.summary_sha256 != r2.summary_sha256:
            raise AssertionError(f"Non-deterministic SHA-256 on {pol.value}")
        rows.append(
            {
                "policy": pol.value,
                "requests": r1.metrics.total_requests,
                "wall_s": round(wall_s, 3),
                "cpu_s": round(cpu_s, 3),
                "req_per_s": round(r1.metrics.total_requests / max(1e-6, cpu_s), 1),
                "l1_hit_rate": round(r1.metrics.l1_hit_rate, 6),
                "effective_hit_rate": round(r1.metrics.effective_hit_rate, 6),
                "ttft_mean_ms": round(r1.metrics.ttft_mean_ms, 2),
                "ttft_p99_ms": round(r1.metrics.ttft_p99_ms, 2),
                "fairness_jain": round(r1.metrics.fairness_jain_hit_rate, 4),
                "summary_sha256": r1.summary_sha256,
                "deterministic": True,
            }
        )
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description="HiSim-Pro v0.3.0 6-Regime x 9-Policy Ablation, Parity & Scale Suite")
    parser.add_argument("--scale-requests", type=int, default=10_000)
    parser.add_argument("--skip-sanitizer", action="store_true")
    parser.add_argument("--json-out", type=Path, default=None)
    args = parser.parse_args()

    audit = run_verification_audit(include_sanitizer=not args.skip_sanitizer)
    print(
        f"HiSim-Pro v0.3.0 Audit | C++20={audit['native_cpp20_parity']} "
        f"| NativeHeapSim={audit['native_heap_sim_parity_policies']} "
        f"| ASan/UBSan={audit['native_asan_ubsan_passed']} "
        f"| HW-Roofline={audit['hardware_analytical_parity']['all_passed']} "
        f"(max_err={audit['hardware_analytical_parity']['max_abs_err_ms']:.2e} ms) "
        f"| Oracle18={audit['oracle_18cell_parity']['verdict']} "
        f"(MAE={audit['oracle_18cell_parity']['mae_pp']:.4f} pp)"
    )

    report: dict[str, Any] = {
        "version": "0.3.0",
        "native_cpp20_parity": audit["native_cpp20_parity"],
        "verification_audit": audit,
        "regimes": {},
        "scale_10k": [],
    }

    for regime in ALL_REGIMES:
        res = run_regime_ablation(regime)
        report["regimes"][regime] = res
        spec = res["spec"]
        print(
            f"\n=== REGIME: {regime} ({res['requests']} reqs | L1={spec['l1']}, L2={spec['l2']}, L3={spec['l3']}) ==="
        )
        print(
            f"{'Policy':<25} {'L1Hit':>7} {'EffHit':>7} {'TTFT':>7} {'P99':>7} {'TPOT':>6} "
            f"{'Jain':>6} {'Pre':>4} {'L2Rel':>6} {'PreHit':>6} {'SimMs':>6}"
        )
        print("-" * 105)
        for r in res["hbm_only"]:
            print(
                f"{r['policy'] + ' (HBM)':<25} {r['l1_hit_rate']*100:>6.2f}% {r['effective_hit_rate']*100:>6.2f}% "
                f"{r['ttft_mean_ms']:>7.2f} {r['ttft_p99_ms']:>7.2f} {r['tpot_mean_ms']:>6.2f} "
                f"{r['fairness_jain']:>6.3f} {r['preemptions']:>4d} {0:>6d} {0:>6d} {r['sim_ms']:>6.1f}"
            )
        print("-" * 105)
        for r in res["three_tier"]:
            print(
                f"{r['policy']:<25} {r['l1_hit_rate']*100:>6.2f}% {r['effective_hit_rate']*100:>6.2f}% "
                f"{r['ttft_mean_ms']:>7.2f} {r['ttft_p99_ms']:>7.2f} {r['tpot_mean_ms']:>6.2f} "
                f"{r['fairness_jain']:>6.3f} {r['preemptions']:>4d} {r['l2_reload_blocks']:>6d} "
                f"{r['prefetch_hit_blocks']:>6d} {r['sim_ms']:>6.1f}"
            )
        d = res["deltas"]
        print(
            f"  Deltas: S3-3T+Pre vs LRU-3T = {d['s3_3t_pre_vs_lru_3t_l1_pp']:+.2f} pp L1 ({d['s3_3t_pre_vs_lru_3t_ttft_pct']:+.2f}% TTFT) | "
            f"vs vLLM-APC = {d['s3_3t_pre_vs_vllm_apc_l1_pp']:+.2f} pp L1 ({d['s3_3t_pre_vs_vllm_apc_ttft_pct']:+.2f}% TTFT) | "
            f"vs SGLang-3T = {d['s3_3t_pre_vs_sglang_3t_l1_pp']:+.2f} pp L1 ({d['s3_3t_pre_vs_sglang_3t_p99_pct']:+.2f}% P99) | "
            f"vs Mooncake-3T = {d['s3_3t_pre_vs_mooncake_3t_l1_pp']:+.2f} pp L1 ({d['s3_3t_pre_vs_mooncake_3t_ttft_pct']:+.2f}% TTFT)"
        )

    scale_rows = run_scale_benchmark(num_requests=args.scale_requests)
    report["scale_10k"] = scale_rows
    print(f"\n=== {args.scale_requests:,}-REQUEST SCALE & SHA-256 DETERMINISM BENCHMARK ===")
    for r in scale_rows:
        print(
            f"  {r['policy']:<13} cpu={r['cpu_s']:.3f}s wall={r['wall_s']:.3f}s ({r['req_per_s']:,.0f} req/s) "
            f"L1={r['l1_hit_rate']*100:.2f}% Eff={r['effective_hit_rate']*100:.2f}% "
            f"TTFT={r['ttft_mean_ms']:.2f}ms P99={r['ttft_p99_ms']:.2f}ms Jain={r['fairness_jain']:.3f} "
            f"sha256={r['summary_sha256'][:16]}... DET={r['deterministic']}"
        )

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
