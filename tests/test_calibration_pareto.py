"""TDD tests for Track 3.2 Real-Trace Production Calibration, Prefix-Tree Profiler & Pareto Sweep."""

from __future__ import annotations

import json
from pathlib import Path
import pytest

from src.hisim_pro import (
    HiSimConfig,
    HiSimPolicy,
    HiSimTraceRecord,
    analyze_prefix_tree_workload,
    generate_production_agentic_trace,
    load_agentic_trace_jsonl,
    run_hisim_pro,
    run_pareto_frontier_sweep,
    write_production_sample_trace,
)
from src.hisim_pro.cli import main as cli_main


def test_prefill_priority_modes_conservation_and_stall_physics() -> None:
    """prefill_first, decode_first, and sarathi_hybrid conserve tokens and model real ITL tradeoffs."""
    # Active long-decoding request + simultaneous large prefill burst that saturates max_tokens_per_step=256
    trace = [
        HiSimTraceRecord("dec-0", "s-dec", 0, 0.0, 64, 20, is_closed_loop=False, session_end=True),
        HiSimTraceRecord("pf-0", "s-pf0", 0, 5.0, 512, 4, is_closed_loop=False, session_end=True),
        HiSimTraceRecord("pf-1", "s-pf1", 0, 6.0, 512, 4, is_closed_loop=False, session_end=True),
    ]
    results = {}
    for prio in ("prefill_first", "decode_first", "sarathi_hybrid"):
        cfg = HiSimConfig(
            l1_capacity_blocks=256,
            page_size=16,
            policy=HiSimPolicy.VLLM_APC,
            chunked_prefill_size=256,
            max_tokens_per_step=256,
            prefill_priority=prio,
            strict_invariants=True,
        )
        res = run_hisim_pro(trace, cfg)
        results[prio] = res
        for o in res.outcomes:
            assert (
                o.l1_cached_tokens
                + o.shared_wait_tokens
                + o.l2_reloaded_tokens
                + o.l3_reloaded_tokens
                + o.uncached_prefill_tokens
                == o.prompt_tokens
            )
            assert o.finish_ms >= o.first_token_ms
    # Under prefill_first, full-budget prefills stall the active decoder -> higher TPOT than sarathi_hybrid
    dec_pf = {o.request_id: o for o in results["prefill_first"].outcomes}["dec-0"]
    dec_sh = {o.request_id: o for o in results["sarathi_hybrid"].outcomes}["dec-0"]
    assert dec_sh.tpot_ms < dec_pf.tpot_ms

    with pytest.raises(ValueError, match="Unsupported prefill_priority"):
        HiSimConfig(l1_capacity_blocks=64, prefill_priority="invalid_mode")


def test_prefix_tree_workload_analyzer_exact_reuse_and_branching() -> None:
    """analyze_prefix_tree_workload computes exact prefix tree topology & theoretical reuse ceiling."""
    # 3 requests sharing a 2-block (32-token) root prefix, then branching into distinct 1-block leaves:
    # Total prompt blocks = 9, unique tree nodes = 2 (shared) + 3 (leaves) = 5 -> reuse = 4/9.
    recs = [
        HiSimTraceRecord("r0", "s0", 0, 0.0, 48, 0, block_ids=(10, 20, 101), is_closed_loop=False),
        HiSimTraceRecord("r1", "s1", 0, 10.0, 48, 0, block_ids=(10, 20, 102), is_closed_loop=False),
        HiSimTraceRecord("r2", "s2", 0, 25.0, 48, 0, block_ids=(10, 20, 103), is_closed_loop=False),
    ]
    prof = analyze_prefix_tree_workload(recs, page_size=16)
    assert prof.total_requests == 3
    assert prof.total_prompt_blocks == 9
    assert prof.unique_prefix_blocks == 5
    assert prof.prefix_tree_nodes == 5
    assert prof.prefix_tree_leaves == 3
    assert prof.max_branching_factor == 3
    assert prof.max_depth_blocks == 3
    assert prof.theoretical_max_prefix_reuse_rate == pytest.approx(4.0 / 9.0, abs=1e-6)
    assert prof.recommended_l1_blocks_tight < prof.recommended_l1_blocks_balanced < prof.recommended_l1_blocks_ample


def test_production_agentic_trace_fixture_zero_leakage_and_multiturn_prefix_structure(tmp_path: Path) -> None:
    """Production ShareGPT/Mooncake-style trace saves/loads cleanly via auto format with burstiness CV > 1."""
    trace_path = tmp_path / "prod_trace.jsonl"
    recs = write_production_sample_trace(trace_path, seed=202703)
    assert len(recs) == 198
    bundle = load_agentic_trace_jsonl(trace_path, trace_format="auto")
    assert bundle.source_format == "agentic"
    assert len(bundle.records) == 198
    assert bundle.observed_cached_tokens == {}
    assert bundle.dropped_observation_fields == ()

    prof = analyze_prefix_tree_workload(bundle.records, page_size=16)
    assert prof.multiturn_sessions >= 30
    assert prof.max_turns_per_session >= 5
    assert prof.burstiness_cv > 1.0
    assert prof.theoretical_max_prefix_reuse_rate > 0.55
    assert prof.max_branching_factor >= 10


def test_pareto_frontier_dominance_invariant_and_determinism() -> None:
    """Every Pareto-flagged point must be truly non-dominated, and sweep SHA-256 is deterministic."""
    recs = generate_production_agentic_trace(seed=202703)
    rep1 = run_pareto_frontier_sweep(
        recs,
        hw_profile="h100_qwen7b",
        l1_caps=(384, 512),
        chunk_sizes=(256, 2048),
        prefill_priorities=("prefill_first", "sarathi_hybrid"),
        offload_tiers=("hbm_only", "l1_l2_l3"),
    )
    rep2 = run_pareto_frontier_sweep(
        recs,
        hw_profile="h100_qwen7b",
        l1_caps=(384, 512),
        chunk_sizes=(256, 2048),
        prefill_priorities=("prefill_first", "sarathi_hybrid"),
        offload_tiers=("hbm_only", "l1_l2_l3"),
    )
    assert rep1.sweep_sha256 == rep2.sweep_sha256
    assert len(rep1.points) > 0

    # Verify strict mathematical non-dominance of every 3D Pareto point
    pts = rep1.points
    frontier_3d = [p for p in pts if p.pareto_optimal_3d]
    assert len(frontier_3d) >= 2
    for p in frontier_3d:
        a = (round(p.l1_vram_gib, 6), round(p.ttft_p99_ms, 4), round(p.tpot_p99_ms, 4))
        for q in pts:
            b = (round(q.l1_vram_gib, 6), round(q.ttft_p99_ms, 4), round(q.tpot_p99_ms, 4))
            assert not (b[0] <= a[0] and b[1] <= a[1] and b[2] <= a[2] and b != a)

    # Verify hisim_pro_hybrid sits on the Pareto frontier and beats canonical HBM baselines cleanly
    assert rep1.strategy_summary["hisim_pro_hybrid"]["pareto_3d_count"] >= 1
    h2h = rep1.head_to_head_tight_vram
    assert h2h["hisim_pro_vs_canonical_hbm_deltas"]["vs_vllm_default_hbm"]["l1_hit_pp"] > 5.0
    assert h2h["hisim_pro_vs_canonical_hbm_deltas"]["vs_vllm_default_hbm"]["ttft_mean_reduction_pct"] > 35.0
    assert h2h["hisim_pro_vs_canonical_hbm_deltas"]["vs_vllm_default_hbm"]["ttft_p99_reduction_pct"] > 20.0
    assert h2h["hisim_pro_vs_canonical_hbm_deltas"]["vs_vllm_default_hbm"]["tpot_p99_reduction_pct"] > 0.0
    assert h2h["hisim_pro_deltas"]["vs_vllm_default"]["l1_hit_pp"] > 2.0


def test_pareto_sweep_accepts_mooncake_and_sharegpt_external_traces(tmp_path: Path) -> None:
    """Pareto CLI and API work seamlessly on Mooncake FAST'25 JSONL and ShareGPT JSON traces."""
    mc_path = tmp_path / "mooncake_prod.jsonl"
    mc_rows = [
        {"timestamp": i * 25, "input_length": 512 if i % 2 == 0 else 1024, "output_length": 24, "hash_ids": [10, 20 + (i % 3)]}
        for i in range(16)
    ]
    mc_path.write_text("\n".join(json.dumps(r) for r in mc_rows) + "\n", encoding="utf-8")

    out_json = tmp_path / "mc_pareto.json"
    rc = cli_main(
        [
            "pareto",
            "--trace",
            str(mc_path),
            "--format",
            "auto",
            "--hw-profile",
            "h100_qwen7b",
            "--l1-caps",
            "128,256",
            "--chunk-sizes",
            "256,1024",
            "--prefill-priorities",
            "prefill_first,sarathi_hybrid",
            "--offload-tiers",
            "hbm_only,l1_l2",
            "--json-out",
            str(out_json),
        ]
    )
    assert rc == 0
    data = json.loads(out_json.read_text(encoding="utf-8"))
    assert data["schema_version"] == "hisim-pro-pareto-v1"
    assert data["source_trace"]["source_format"] == "mooncake"
    assert data["workload_profile"]["theoretical_max_prefix_reuse_rate"] > 0.5
    assert len(data["pareto_frontier_3d"]) >= 1
    assert len(data["sweep_sha256"]) == 64


def test_cli_run_with_chunk_size_and_prefill_priority_matches_pareto_point_sha256(tmp_path: Path) -> None:
    """Any Pareto sweep point is bit-exact reproducible via `hisim-pro run --trace --chunk-size --prefill-priority`."""
    trace_path = tmp_path / "sample.jsonl"
    recs = write_production_sample_trace(trace_path, seed=202703)[:40]
    from src.hisim_pro.schema import save_hisim_trace_jsonl

    save_hisim_trace_jsonl(recs, trace_path)
    rep = run_pareto_frontier_sweep(
        recs,
        hw_profile="h100_qwen7b",
        l1_caps=(256,),
        chunk_sizes=(256,),
        prefill_priorities=("sarathi_hybrid",),
        offload_tiers=("l1_l2_l3",),
        strategies=("hisim_pro_hybrid",),
    )
    pt = rep.points[0]

    man_path = tmp_path / "run_man.json"
    rc = cli_main(
        [
            "run",
            "--trace",
            str(trace_path),
            "--hw-profile",
            "h100_qwen7b",
            "--policies",
            "s3_radix",
            "--l1",
            str(pt.l1_capacity_blocks),
            "--l2",
            str(pt.l2_capacity_blocks),
            "--l3",
            str(pt.l3_capacity_blocks),
            "--max-running",
            "24",
            "--chunk-size",
            "256",
            "--prefill-priority",
            "sarathi_hybrid",
            "--prefetch",
            "--json-out",
            str(man_path),
        ]
    )
    assert rc == 0
    man = json.loads(man_path.read_text(encoding="utf-8"))
    assert man["runs"][0]["summary_sha256"] == pt.summary_sha256


def test_pareto_validation_rejects_bad_inputs() -> None:
    """Pareto sweep fails closed on empty records, unknown strategy/tier/profile, or infeasible L1 cap."""
    recs = generate_production_agentic_trace(seed=202703)[:10]
    with pytest.raises(ValueError, match="non-empty"):
        run_pareto_frontier_sweep([])
    with pytest.raises(ValueError, match="Unknown hw_profile"):
        run_pareto_frontier_sweep(recs, hw_profile="no_such_gpu")
    with pytest.raises(ValueError, match="Unknown strategy"):
        run_pareto_frontier_sweep(recs, strategies=("bad_strat",))
    with pytest.raises(ValueError, match="Unknown kv_offload_tier"):
        run_pareto_frontier_sweep(recs, offload_tiers=("bad_tier",))
    with pytest.raises(ValueError, match="smaller than maximum request depth"):
        run_pareto_frontier_sweep(recs, l1_caps=(8,))


def test_committed_production_sample_trace_and_pareto_report_integrity() -> None:
    """Shipped production trace fixture & Pareto report stay reproducible and internally consistent."""
    repo_root = Path(__file__).resolve().parent.parent
    trace_path = repo_root / "benchmarks" / "sample_production_agentic_trace.jsonl"
    report_path = repo_root / "benchmarks" / "hisim_pro_v030_pareto_report.json"
    assert trace_path.exists(), "Expected benchmarks/sample_production_agentic_trace.jsonl"
    assert report_path.exists(), "Expected benchmarks/hisim_pro_v030_pareto_report.json"

    bundle = load_agentic_trace_jsonl(trace_path, trace_format="auto")
    assert len(bundle.records) == 198
    assert bundle.observed_cached_tokens == {}
    data = json.loads(report_path.read_text(encoding="utf-8"))
    assert data["schema_version"] == "hisim-pro-pareto-v1"
    assert data["source_trace"]["input_sha256"] == bundle.input_sha256
    assert data["strategy_summary"]["hisim_pro_hybrid"]["pareto_3d_count"] >= 1
    assert len(data["pareto_frontier_3d"]) >= 3
