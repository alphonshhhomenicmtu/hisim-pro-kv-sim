"""Unified CLI for HiSim-Pro v0.3.0 (ModelScope AIHT2027 Track 3.2).

Subcommands:
  - run       Replay a normalized trace (AgentX Weka / SGLang / Mooncake / BurstGPT /
              ShareGPT / vLLM log) across selected policies and emit a SHA-256 manifest.
  - parity    Validate simulated hit rates against server-observed cached_tokens (zero leakage).
  - audit     Run C++20 -Werror/ASan/UBSan, NativeEvictionHeap 9-policy SHA-256 parity,
              4-GPU analytical roofline parity, and 18-cell ReferenceRadixOracle parity.
  - benchmark Run the 6-regime x 9-policy ablation and 10k-request scale check.
  - demo      Build the self-contained offline HTML dashboard from a benchmark JSON report.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
from typing import Sequence

from src.hisim_pro.calibration import (
    VALID_OFFLOAD_TIERS,
    VALID_PARETO_STRATEGIES,
    run_pareto_frontier_sweep,
)
from src.hisim_pro.engine import run_hisim_pro
from src.hisim_pro.hardware import PRESET_HARDWARE_PROFILES, build_hardware_calibrated_config
from src.hisim_pro.parity import (
    build_reproducibility_manifest,
    evaluate_parity_matrix,
    load_agentic_trace_jsonl,
)
from src.hisim_pro.schema import (
    HiSimConfig,
    HiSimPolicy,
    VALID_HISIM_POLICIES,
    VALID_PREFILL_PRIORITIES,
    VALID_SCHEDULE_POLICIES,
)
from src.hisim_pro.trace_formats import VALID_TRACE_FORMATS


def _parse_policies(raw: str) -> list[HiSimPolicy]:
    items = [p.strip().lower() for p in raw.split(",") if p.strip()]
    if not items:
        raise ValueError("At least one policy must be specified")
    for name in items:
        if name not in VALID_HISIM_POLICIES:
            raise ValueError(f"Unknown policy '{name}'. Valid: {VALID_HISIM_POLICIES}")
    return [HiSimPolicy(name) for name in items]


def _parse_caps(raw: str) -> list[int]:
    caps = [int(c.strip()) for c in raw.split(",") if c.strip()]
    if not caps or any(c <= 0 for c in caps):
        raise ValueError("Capacities must be positive comma-separated integers")
    return caps


def _build_cfg(args: argparse.Namespace, pol: HiSimPolicy, l1_cap: int) -> HiSimConfig:
    hw_profile = getattr(args, "hw_profile", None)
    sched = getattr(args, "schedule_policy", "auto")
    pf_prio = getattr(args, "prefill_priority", "decode_first")
    chunk_sz = int(getattr(args, "chunk_size", 2048))
    max_tok_step = max(2048, chunk_sz)
    use_native = getattr(args, "use_native_heap", False)
    if hw_profile:
        if hw_profile not in PRESET_HARDWARE_PROFILES:
            raise ValueError(f"Unknown --hw-profile '{hw_profile}'. Valid: {sorted(PRESET_HARDWARE_PROFILES)}")
        gpu_name, model_name = PRESET_HARDWARE_PROFILES[hw_profile]
        cfg, _ = build_hardware_calibrated_config(
            gpu_name,
            model_name,
            policy=pol,
            page_size=args.page_size,
            l1_capacity_override=l1_cap,
            enable_prefetch=(getattr(args, "prefetch", False) and pol == HiSimPolicy.S3_RADIX),
            max_running_requests=args.max_running,
            schedule_policy=sched,
        )
        # Apply explicit L2/L3/strict/native/chunk overrides when provided
        return HiSimConfig(
            l1_capacity_blocks=cfg.l1_capacity_blocks,
            l2_capacity_blocks=args.l2,
            l3_capacity_blocks=args.l3,
            page_size=cfg.page_size,
            policy=pol,
            max_running_requests=cfg.max_running_requests,
            chunked_prefill_size=chunk_sz,
            max_tokens_per_step=max_tok_step,
            step_base_ms=cfg.step_base_ms,
            prefill_tokens_per_ms=cfg.prefill_tokens_per_ms,
            decode_tokens_per_ms=cfg.decode_tokens_per_ms,
            kv_read_blocks_per_ms=cfg.kv_read_blocks_per_ms,
            pcie_bw_tokens_per_ms=cfg.pcie_bw_tokens_per_ms,
            pcie_base_latency_ms=cfg.pcie_base_latency_ms,
            nvme_bw_tokens_per_ms=cfg.nvme_bw_tokens_per_ms,
            nvme_base_latency_ms=cfg.nvme_base_latency_ms,
            pd_transfer_bw_tokens_per_ms=cfg.pd_transfer_bw_tokens_per_ms,
            tlru_ttl_ms=args.tlru_ttl_ms,
            enable_prefetch=(getattr(args, "prefetch", False) and pol == HiSimPolicy.S3_RADIX),
            strict_invariants=getattr(args, "strict", False),
            schedule_policy=sched,
            prefill_priority=pf_prio,
            use_native_heap=use_native,
        )

    return HiSimConfig(
        l1_capacity_blocks=l1_cap,
        l2_capacity_blocks=args.l2,
        l3_capacity_blocks=args.l3,
        page_size=args.page_size,
        policy=pol,
        chunked_prefill_size=chunk_sz,
        max_tokens_per_step=max_tok_step,
        enable_prefetch=(getattr(args, "prefetch", False) and pol == HiSimPolicy.S3_RADIX),
        max_running_requests=args.max_running,
        tlru_ttl_ms=args.tlru_ttl_ms,
        strict_invariants=getattr(args, "strict", False),
        schedule_policy=sched,
        prefill_priority=pf_prio,
        use_native_heap=use_native,
    )


def _cmd_run(args: argparse.Namespace) -> int:
    bundle = load_agentic_trace_jsonl(
        args.trace,
        trace_format=args.format,
        mooncake_block_size=args.mooncake_block_size,
        page_size=args.page_size,
    )
    policies = _parse_policies(args.policies)
    runs: list[dict[str, object]] = []

    print(
        f"Loaded {len(bundle.records)} requests [format={bundle.source_format}] "
        f"(sha256={bundle.input_sha256[:16]}... | stripped_obs_fields={list(bundle.dropped_observation_fields)})"
    )
    print(
        f"{'Policy':<13} {'L1Hit':>7} {'EffHit':>7} {'TTFT':>8} {'P99':>8} {'TPOT':>6} "
        f"{'Jain':>6} {'Frag%':>6} {'Pre':>4} {'SHA256':>16}"
    )
    print("-" * 95)
    for pol in policies:
        cfg = _build_cfg(args, pol, args.l1)
        res = run_hisim_pro(bundle.records, cfg)
        m, ts = res.metrics, res.tier_stats
        print(
            f"{pol.value:<13} {m.l1_hit_rate*100:>6.2f}% {m.effective_hit_rate*100:>6.2f}% "
            f"{m.ttft_mean_ms:>8.2f} {m.ttft_p99_ms:>8.2f} {m.tpot_mean_ms:>6.2f} "
            f"{m.fairness_jain_hit_rate:>6.3f} {m.internal_frag_ratio*100:>5.2f}% "
            f"{ts.preemptions:>4d} {res.summary_sha256[:14]}.."
        )
        runs.append(
            {
                "policy": pol.value,
                "config": asdict(cfg),
                "metrics": asdict(m),
                "tier_stats": asdict(ts),
                "summary_sha256": res.summary_sha256,
            }
        )

    if args.json_out is not None:
        manifest = build_reproducibility_manifest(
            input_sha256=bundle.input_sha256,
            runs=runs,
            mode="native_cpp20_heap" if args.use_native_heap else "pure_python",
            extra={
                "trace_file": args.trace.name,
                "source_format": bundle.source_format,
                "hw_profile": args.hw_profile,
                "stripped_obs_fields": list(bundle.dropped_observation_fields),
            },
        )
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        print(f"Wrote manifest: {args.json_out} (manifest_sha256={manifest['manifest_sha256'][:16]}...)")
    return 0


def _cmd_parity(args: argparse.Namespace) -> int:
    bundle = load_agentic_trace_jsonl(
        args.trace,
        trace_format=args.format,
        mooncake_block_size=args.mooncake_block_size,
        page_size=args.page_size,
    )
    policies = _parse_policies(args.policies)
    l1_caps = _parse_caps(args.l1_caps)
    configs = [_build_cfg(args, pol, cap) for pol in policies for cap in l1_caps]
    report = evaluate_parity_matrix(bundle, configs, metric_mode=args.metric_mode)
    print(
        f"Track 3.2 Parity Audit ({report.metric_mode} | format={bundle.source_format}) | "
        f"MAE={report.mae_pp:.4f} pp | Max={report.max_abs_error_pp:.4f} pp | VERDICT={report.verdict}"
    )
    print(f"{'Policy':<13} {'L1':>6} {'Matched':>8} {'Sim%':>8} {'Srv%':>8} {'Err(pp)':>9} {'|Err|':>8}")
    print("-" * 68)
    for c in report.cells:
        print(
            f"{c.policy:<13} {c.l1_capacity_blocks:>6d} {c.matched_requests:>8d} "
            f"{c.sim_hit_rate*100:>7.2f}% {c.server_hit_rate*100:>7.2f}% "
            f"{c.error_pp:>+9.4f} {c.abs_error_pp:>8.4f}"
        )
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(report.to_dict(), indent=2) + "\n", encoding="utf-8")
        print(f"Wrote parity report: {args.json_out}")
    return 0


def _cmd_audit(args: argparse.Namespace) -> int:
    from benchmarks.run_hisim_pro_ablation import run_verification_audit

    audit = run_verification_audit(include_sanitizer=not args.skip_sanitizer)
    hw = audit["hardware_analytical_parity"]
    ora = audit["oracle_18cell_parity"]
    print("=== HiSim-Pro v0.3.0 Full Empirical & Analytical Verification Audit ===")
    print(f"  C++20 -O3 -Werror Kernel Parity : {audit['native_cpp20_parity']}")
    print(f"  C++20 Native Heap 9-Policy Sim  : {audit['native_heap_sim_parity_policies']} (all_match={audit['native_heap_sim_all_match']})")
    print(f"  C++20 ASan + UBSan Stress Check : {audit['native_asan_ubsan_passed']} ({audit['native_asan_ubsan_summary']})")
    print(f"  Hardware Analytical Parity (4x) : {hw['all_passed']} (max_err={hw['max_abs_err_ms']:.2e} ms)")
    print(f"  ReferenceRadixOracle (18 cells) : {ora['verdict']} (MAE={ora['mae_pp']:.6f} pp, max={ora['max_abs_error_pp']:.6f} pp)")
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
        print(f"Wrote audit report: {args.json_out}")
    ok = (
        hw["all_passed"]
        and ora["verdict"] == "EXCELLENT"
        and (not audit["native_cpp20_parity"] or audit["native_heap_sim_all_match"])
        and (args.skip_sanitizer or audit["native_asan_ubsan_passed"])
    )
    return 0 if ok else 1


def _cmd_benchmark(args: argparse.Namespace) -> int:
    from benchmarks.run_hisim_pro_ablation import main as ablation_main
    import sys

    saved = sys.argv
    sys.argv = ["run_hisim_pro_ablation.py", "--scale-requests", str(args.scale_requests)]
    if args.skip_sanitizer:
        sys.argv.append("--skip-sanitizer")
    if args.json_out is not None:
        sys.argv.extend(["--json-out", str(args.json_out)])
    try:
        return ablation_main()
    finally:
        sys.argv = saved


def _cmd_demo(args: argparse.Namespace) -> int:
    from benchmarks.build_demo_dashboard import build_dashboard

    out = build_dashboard(args.report, args.out)
    print(f"Generated offline interactive dashboard: {out}")
    return 0


def _cmd_pareto(args: argparse.Namespace) -> int:
    bundle = load_agentic_trace_jsonl(
        args.trace,
        trace_format=args.format,
        mooncake_block_size=args.mooncake_block_size,
        page_size=args.page_size,
    )
    l1_caps = _parse_caps(args.l1_caps) if args.l1_caps else None
    chunk_sizes = _parse_caps(args.chunk_sizes)
    prefill_prios = [x.strip().lower() for x in args.prefill_priorities.split(",") if x.strip()]
    offload_tiers = [x.strip().lower() for x in args.offload_tiers.split(",") if x.strip()]
    strategies = [x.strip().lower() for x in args.strategies.split(",") if x.strip()]

    report = run_pareto_frontier_sweep(
        bundle.records,
        hw_profile=args.hw_profile,
        page_size=args.page_size,
        l1_caps=l1_caps,
        chunk_sizes=chunk_sizes,
        prefill_priorities=prefill_prios,
        offload_tiers=offload_tiers,
        strategies=strategies,
        max_running_requests=args.max_running,
        use_native_heap=args.use_native_heap,
    )
    wp = report.workload_profile
    print(
        f"=== HiSim-Pro Real-Trace Calibration & Latency/VRAM Pareto Sweep [{args.hw_profile}] ==="
    )
    print(
        f"Trace: {args.trace.name} (format={bundle.source_format}, reqs={wp.total_requests}, "
        f"sessions={wp.unique_sessions}, multiturn={wp.multiturn_sessions}, burst_cv={wp.burstiness_cv:.2f})"
    )
    print(
        f"Prefix Tree: nodes={wp.prefix_tree_nodes}, leaves={wp.prefix_tree_leaves}, "
        f"max_branch={wp.max_branching_factor}, theoretical_max_reuse={wp.theoretical_max_prefix_reuse_rate*100:.2f}%"
    )
    print(
        f"Evaluated {len(report.points)} configs | 3D Pareto Frontier: "
        f"{sum(1 for p in report.points if p.pareto_optimal_3d)} points | sweep_sha256={report.sweep_sha256[:16]}..."
    )
    print(
        f"{'Strategy':<18} {'L1':>5} {'VRAM(GiB)':>9} {'Chunk':>5} {'Prio':<14} {'Tier':<9} "
        f"{'L1Hit':>7} {'EffHit':>7} {'P99TTFT':>8} {'P99TPOT':>8} {'3D*':>4}"
    )
    print("-" * 112)
    frontier = sorted(
        (p for p in report.points if p.pareto_optimal_3d),
        key=lambda p: (p.l1_capacity_blocks, p.ttft_p99_ms, p.tpot_p99_ms),
    )
    for p in frontier:
        print(
            f"{p.strategy:<18} {p.l1_capacity_blocks:>5d} {p.l1_vram_gib:>9.4f} {p.chunk_size:>5d} "
            f"{p.prefill_priority:<14} {p.kv_offload_tier:<9} {p.l1_hit_rate*100:>6.2f}% "
            f"{p.effective_hit_rate*100:>6.2f}% {p.ttft_p99_ms:>8.2f} {p.tpot_p99_ms:>8.2f} {'YES':>4}"
        )
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        payload = report.to_dict()
        payload["source_trace"] = {
            "trace_file": args.trace.name,
            "source_format": bundle.source_format,
            "input_sha256": bundle.input_sha256,
            "stripped_obs_fields": list(bundle.dropped_observation_fields),
        }
        args.json_out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        print(f"Wrote Pareto report: {args.json_out}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="hisim-pro",
        description="HiSim-Pro v0.3.0 pure-CPU agentic radix KV-cache simulator CLI (AIHT2027 Track 3.2)",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_run = sub.add_parser("run", help="Replay a trace across policies (auto-detects 5 serving trace formats)")
    p_run.add_argument("--trace", type=Path, required=True)
    p_run.add_argument("--format", choices=VALID_TRACE_FORMATS, default="auto")
    p_run.add_argument("--mooncake-block-size", type=int, default=512)
    p_run.add_argument("--policies", type=str, default="lru,vllm_apc,sglang_radix,mooncake_kv,s3_radix")
    p_run.add_argument("--l1", type=int, default=480)
    p_run.add_argument("--l2", type=int, default=0)
    p_run.add_argument("--l3", type=int, default=0)
    p_run.add_argument("--page-size", type=int, default=16)
    p_run.add_argument("--max-running", type=int, default=32)
    p_run.add_argument("--tlru-ttl-ms", type=float, default=600.0)
    p_run.add_argument("--hw-profile", type=str, default=None, choices=sorted(PRESET_HARDWARE_PROFILES))
    p_run.add_argument("--schedule-policy", type=str, default="auto", choices=VALID_SCHEDULE_POLICIES)
    p_run.add_argument("--prefill-priority", type=str, default="decode_first", choices=VALID_PREFILL_PRIORITIES)
    p_run.add_argument("--chunk-size", type=int, default=2048)
    p_run.add_argument("--use-native-heap", action="store_true")
    p_run.add_argument("--prefetch", action="store_true")
    p_run.add_argument("--strict", action="store_true")
    p_run.add_argument("--json-out", type=Path, default=None)
    p_run.set_defaults(func=_cmd_run)

    p_par = sub.add_parser("parity", help="Compare simulated vs server observed cached_tokens (zero leakage)")
    p_par.add_argument("--trace", type=Path, required=True)
    p_par.add_argument("--format", choices=VALID_TRACE_FORMATS, default="auto")
    p_par.add_argument("--mooncake-block-size", type=int, default=512)
    p_par.add_argument("--policies", type=str, default="lru,slru,tlru,priority")
    p_par.add_argument("--l1-caps", type=str, default="64,128")
    p_par.add_argument("--l2", type=int, default=0)
    p_par.add_argument("--l3", type=int, default=0)
    p_par.add_argument("--page-size", type=int, default=16)
    p_par.add_argument("--max-running", type=int, default=32)
    p_par.add_argument("--tlru-ttl-ms", type=float, default=600.0)
    p_par.add_argument("--hw-profile", type=str, default=None, choices=sorted(PRESET_HARDWARE_PROFILES))
    p_par.add_argument("--schedule-policy", type=str, default="auto", choices=VALID_SCHEDULE_POLICIES)
    p_par.add_argument("--use-native-heap", action="store_true")
    p_par.add_argument("--metric-mode", choices=("l1", "effective"), default="l1")
    p_par.add_argument("--json-out", type=Path, default=None)
    p_par.set_defaults(func=_cmd_parity)

    p_aud = sub.add_parser("audit", help="Run C++20 ASan/UBSan + HW analytical + 18-cell Oracle parity audit")
    p_aud.add_argument("--skip-sanitizer", action="store_true")
    p_aud.add_argument("--json-out", type=Path, default=None)
    p_aud.set_defaults(func=_cmd_audit)

    p_ben = sub.add_parser("benchmark", help="Run 6-regime x 9-policy ablation + audit + 10k scale suite")
    p_ben.add_argument("--scale-requests", type=int, default=10_000)
    p_ben.add_argument("--skip-sanitizer", action="store_true")
    p_ben.add_argument("--json-out", type=Path, default=None)
    p_ben.set_defaults(func=_cmd_benchmark)

    p_demo = sub.add_parser("demo", help="Generate offline interactive HTML dashboard")
    p_demo.add_argument(
        "--report",
        type=Path,
        default=Path("benchmarks/hisim_pro_v030_6regime_report_20261223.json"),
    )
    p_demo.add_argument("--out", type=Path, default=Path("demo/hisim_dashboard.html"))
    p_demo.set_defaults(func=_cmd_demo)

    p_par_sweep = sub.add_parser(
        "pareto",
        help="Run real-trace prefix-tree calibration & Latency/VRAM Pareto frontier sweep across scheduling & offload tiers",
    )
    p_par_sweep.add_argument("--trace", type=Path, required=True)
    p_par_sweep.add_argument("--format", choices=VALID_TRACE_FORMATS, default="auto")
    p_par_sweep.add_argument("--mooncake-block-size", type=int, default=512)
    p_par_sweep.add_argument("--page-size", type=int, default=16)
    p_par_sweep.add_argument("--hw-profile", type=str, default="h100_qwen7b", choices=sorted(PRESET_HARDWARE_PROFILES))
    p_par_sweep.add_argument("--l1-caps", type=str, default=None, help="Comma-separated L1 block capacities (auto-sized if omitted)")
    p_par_sweep.add_argument("--chunk-sizes", type=str, default="256,512,2048")
    p_par_sweep.add_argument("--prefill-priorities", type=str, default=",".join(VALID_PREFILL_PRIORITIES))
    p_par_sweep.add_argument("--offload-tiers", type=str, default=",".join(VALID_OFFLOAD_TIERS))
    p_par_sweep.add_argument("--strategies", type=str, default=",".join(VALID_PARETO_STRATEGIES))
    p_par_sweep.add_argument("--max-running", type=int, default=24)
    p_par_sweep.add_argument("--use-native-heap", action="store_true")
    p_par_sweep.add_argument("--json-out", type=Path, default=None)
    p_par_sweep.set_defaults(func=_cmd_pareto)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
