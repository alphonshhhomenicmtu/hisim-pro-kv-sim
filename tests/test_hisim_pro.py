"""Comprehensive high-fidelity, conservation, determinism, C++20 parity & 4-regime tests for HiSim-Pro."""

from __future__ import annotations

import json
from pathlib import Path
import time

import pytest

from benchmarks.run_hisim_pro_ablation import run_regime_ablation
from src.hisim_pro import (
    ALL_REGIMES,
    HiSimConfig,
    HiSimPolicy,
    HiSimTraceRecord,
    generate_regime_trace,
    generate_scale_trace,
    load_hisim_trace_jsonl,
    run_hisim_pro,
    save_hisim_trace_jsonl,
)
from src.hisim_pro.native_accel import NativeEvictionHeap, load_native_kernel, verify_native_parity


def test_chunked_prefill_respects_step_token_budget_and_concurrent_decode() -> None:
    """A 1024-token prompt with chunked_prefill_size=256 takes >=4 scheduler iterations without starving decode."""
    r_long = HiSimTraceRecord(
        request_id="1-long-prefill",
        session_id="s-long",
        turn_index=0,
        arrival_ms=0.0,
        prompt_tokens=1024,
        output_tokens=2,
        is_closed_loop=False,
        session_end=True,
    )
    r_short = HiSimTraceRecord(
        request_id="0-short-decode",
        session_id="s-short",
        turn_index=0,
        arrival_ms=0.0,
        prompt_tokens=64,
        output_tokens=6,
        is_closed_loop=False,
        session_end=True,
    )
    cfg = HiSimConfig(
        l1_capacity_blocks=256,
        page_size=16,
        policy=HiSimPolicy.LRU,
        chunked_prefill_size=256,
        max_tokens_per_step=256,
        strict_invariants=True,
    )
    res = run_hisim_pro([r_short, r_long], cfg)
    by_id = {o.request_id: o for o in res.outcomes}
    # Short request finishes prefill on chunk 1; long request spans >=4 chunks -> strictly later TTFT
    assert by_id["1-long-prefill"].ttft_ms > by_id["0-short-decode"].ttft_ms
    assert res.tier_stats.scheduler_iterations >= 5
    assert res.tier_stats.l1_final_used_blocks + res.tier_stats.l1_final_free_blocks == 256


def test_hbm_saturation_triggers_preemption_recompute_and_zero_leak_refcounts() -> None:
    """When concurrent decode growth saturates HBM, LIFO/low-priority preemption fires cleanly with zero leaks."""
    # Each request starts with 4 prompt blocks (64 tok) + grows by 4 decode blocks (64 output tok) = 8 blocks.
    # 4 concurrent requests enter at t=0 requiring 4*5=20 initial blocks (fits in 24), then grow past 24 -> preempt!
    trace = [
        HiSimTraceRecord(
            request_id=f"burst-{i}",
            session_id=f"sb-{i}",
            turn_index=0,
            arrival_ms=0.0,
            prompt_tokens=64,
            output_tokens=64,
            shared_prefix_id=f"uniq-{i}",
            priority=4 if i == 0 else 1,
            is_closed_loop=False,
            session_end=True,
        )
        for i in range(4)
    ]
    cfg_no_l2 = HiSimConfig(
        l1_capacity_blocks=24,
        l2_capacity_blocks=0,
        page_size=16,
        policy=HiSimPolicy.LRU,
        max_running_requests=8,
        allow_preemption=True,
        strict_invariants=True,
    )
    res = run_hisim_pro(trace, cfg_no_l2)
    assert res.metrics.total_requests == 4
    assert res.tier_stats.preemptions >= 1
    assert res.tier_stats.l1_peak_used_blocks <= 24
    assert res.tier_stats.l1_final_used_blocks + res.tier_stats.l1_final_free_blocks == 24
    # Highest-priority request burst-0 must not be preempted before low-priority requests
    by_id = {o.request_id: o for o in res.outcomes}
    assert by_id["burst-0"].preempt_count == 0


def test_three_tier_l1_l2_l3_cascading_spill_reload_and_pcie_nvme_contention() -> None:
    """Blocks evicted from L1 spill to L2, then cascade to L3 NVMe, and reload cleanly with contention accounting."""
    # Session A establishes 64-token prefix (4 blocks), gets pushed out of L1 (6 blocks) and L2 (4 blocks) into L3 (16 blocks)
    trace = [
        HiSimTraceRecord(
            request_id="a-t0",
            session_id="sess-a",
            turn_index=0,
            arrival_ms=0.0,
            prompt_tokens=64,
            output_tokens=4,
            tool_wait_ms=150.0,
            shared_prefix_id="sys-a",
            shared_prefix_tokens=64,
            priority=3,
            is_closed_loop=True,
        ),
        HiSimTraceRecord(
            request_id="a-t1",
            session_id="sess-a",
            turn_index=1,
            arrival_ms=0.0,
            prompt_tokens=80,
            output_tokens=4,
            shared_prefix_id="sys-a",
            shared_prefix_tokens=64,
            priority=3,
            is_closed_loop=True,
            session_end=True,
        ),
    ] + [
        HiSimTraceRecord(
            request_id=f"filler-{i}",
            session_id=f"sf-{i}",
            turn_index=0,
            arrival_ms=25.0 + i * 20.0,
            prompt_tokens=80,
            output_tokens=4,
            shared_prefix_id=f"fill-{i}",
            priority=1,
            is_closed_loop=False,
            session_end=False,
        )
        for i in range(4)
    ]

    cfg = HiSimConfig(
        l1_capacity_blocks=8,
        l2_capacity_blocks=4,
        l3_capacity_blocks=32,
        page_size=16,
        policy=HiSimPolicy.LRU,
        # Fast NVMe so cost-aware reload elects L3 promotion over recompute
        nvme_bw_tokens_per_ms=180.0,
        nvme_base_latency_ms=0.2,
        pcie_bw_tokens_per_ms=400.0,
        prefill_tokens_per_ms=40.0,
        strict_invariants=True,
    )
    res = run_hisim_pro(trace, cfg)
    ts = res.tier_stats
    assert ts.l1_to_l2_offloads > 0
    assert ts.l2_to_l3_offloads > 0
    assert ts.l2_peak_used_blocks <= 4
    assert ts.l3_peak_used_blocks <= 32
    assert ts.l3_reload_blocks > 0
    by_id = {o.request_id: o for o in res.outcomes}
    assert by_id["a-t1"].l3_reloaded_tokens > 0


def test_coalesced_decode_is_bit_exact_with_single_step_scheduler() -> None:
    """Fast multi-step decode coalescing must match single-step iteration stepping bit-for-bit."""
    trace = generate_regime_trace("deep_coding_agent", seed=77)[:40]
    for pol in (HiSimPolicy.LRU, HiSimPolicy.S3_RADIX):
        cfg = HiSimConfig(
            l1_capacity_blocks=320,
            l2_capacity_blocks=640,
            l3_capacity_blocks=1280,
            policy=pol,
            enable_prefetch=(pol == HiSimPolicy.S3_RADIX),
            strict_invariants=True,
        )
        r_fast = run_hisim_pro(trace, cfg, coalesce_decode=True)
        r_step = run_hisim_pro(trace, cfg, coalesce_decode=False)
        assert r_fast.tier_stats.scheduler_iterations == r_step.tier_stats.scheduler_iterations
        assert r_fast.tier_stats.l1_evictions == r_step.tier_stats.l1_evictions
        assert r_fast.tier_stats.l2_reload_blocks == r_step.tier_stats.l2_reload_blocks
        assert r_fast.tier_stats.preemptions == r_step.tier_stats.preemptions
        assert r_fast.metrics.l1_cached_tokens == r_step.metrics.l1_cached_tokens
        assert r_fast.metrics.ttft_mean_ms == pytest.approx(r_step.metrics.ttft_mean_ms, abs=1e-9)
        assert r_fast.metrics.makespan_ms == pytest.approx(r_step.metrics.makespan_ms, abs=1e-9)
        for a, b in zip(r_fast.outcomes, r_step.outcomes):
            assert a.request_id == b.request_id
            assert a.l1_cached_tokens == b.l1_cached_tokens
            assert a.l2_reloaded_tokens == b.l2_reloaded_tokens
            assert a.first_token_ms == pytest.approx(b.first_token_ms, abs=1e-9)
            assert a.finish_ms == pytest.approx(b.finish_ms, abs=1e-9)


def test_s3_radix_strict_causality_no_future_oracle_leakage() -> None:
    """Without client hints, altering future turn k+1 unseen tokens/wait cannot change turn k's outcomes."""
    base = [
        HiSimTraceRecord(
            request_id="c-t0",
            session_id="causal-s",
            turn_index=0,
            arrival_ms=0.0,
            prompt_tokens=128,
            output_tokens=16,
            tool_wait_ms=100.0,
            shared_prefix_id="sys-c",
            shared_prefix_tokens=64,
            priority=3,
            is_closed_loop=True,
        ),
        HiSimTraceRecord(
            request_id="c-t1",
            session_id="causal-s",
            turn_index=1,
            arrival_ms=0.0,
            prompt_tokens=192,
            output_tokens=16,
            shared_prefix_id="sys-c",
            shared_prefix_tokens=64,
            priority=3,
            is_closed_loop=True,
            session_end=True,
        ),
    ]
    mutated = [
        base[0],
        HiSimTraceRecord(
            request_id="c-t1",
            session_id="causal-s",
            turn_index=1,
            arrival_ms=0.0,
            prompt_tokens=512,  # radically different unseen future turn
            output_tokens=64,
            shared_prefix_id="sys-c",
            shared_prefix_tokens=64,
            priority=3,
            is_closed_loop=True,
            session_end=True,
        ),
    ]
    cfg = HiSimConfig(
        l1_capacity_blocks=64,
        l2_capacity_blocks=128,
        policy=HiSimPolicy.S3_RADIX,
        enable_prefetch=True,
        use_client_wait_hint=False,
        strict_invariants=True,
    )
    r1 = run_hisim_pro(base, cfg)
    r2 = run_hisim_pro(mutated, cfg)
    assert r1.outcomes[0] == r2.outcomes[0]


def test_branching_subagent_swarm_shares_parent_radix_trunk() -> None:
    """Parallel child sub-agents inherit and hit the orchestrator's exact parent prefix blocks."""
    orch = HiSimTraceRecord(
        request_id="orch-0",
        session_id="orch",
        turn_index=0,
        arrival_ms=0.0,
        prompt_tokens=256,
        output_tokens=16,
        tool_wait_ms=200.0,
        shared_prefix_id="swarm-sys",
        shared_prefix_tokens=64,
        rag_doc_id="repo-doc",
        rag_doc_tokens=64,
        priority=4,
        is_closed_loop=True,
    )
    child = HiSimTraceRecord(
        request_id="child-0",
        session_id="child-a",
        turn_index=0,
        arrival_ms=60.0,
        prompt_tokens=320,
        output_tokens=16,
        shared_prefix_id="swarm-sys",
        shared_prefix_tokens=64,
        parent_session_id="orch",
        parent_shared_tokens=256,
        rag_doc_id="repo-doc",
        rag_doc_tokens=64,
        priority=3,
        is_closed_loop=False,
        session_end=True,
    )
    cfg = HiSimConfig(l1_capacity_blocks=128, page_size=16, policy=HiSimPolicy.S3_RADIX, strict_invariants=True)
    res = run_hisim_pro([orch, child], cfg)
    by_id = {o.request_id: o for o in res.outcomes}
    assert by_id["child-0"].l1_cached_tokens == 256


def test_four_regime_ablation_s3_radix_strictly_beats_lru_and_conserves_all_tiers() -> None:
    """Across all 4 canonical regimes, S3-Radix strictly beats LRU on L1 hit rate and 3-tier + prefetch cuts TTFT."""
    for regime in ALL_REGIMES:
        res = run_regime_ablation(regime)
        d = res["deltas"]
        assert d["s3_hbm_vs_lru_hbm_l1_pp"] > 0.0, (regime, d)
        assert d["s3_3t_pre_vs_lru_3t_l1_pp"] > 0.0, (regime, d)
        assert d["s3_3t_pre_vs_lru_3t_ttft_pct"] > 0.0, (regime, d)


def test_10k_request_scale_replay_throughput_and_sha256_deterministic() -> None:
    """10,000-request realistic agentic trace replays cleanly with high throughput and identical SHA-256.

    Benchmark idle throughput is ~7,500-8,500 req/s (~1.2-1.3s CPU on Apple Silicon Python 3.12);
    unit-test bounds allow generous headroom for Python 3.10, virtualized ARM64 Docker, and shared CI hosts.
    """
    trace = generate_scale_trace(num_requests=10_000, seed=2027)
    assert len(trace) == 10_000
    for pol in (HiSimPolicy.LRU, HiSimPolicy.S3_RADIX):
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
        assert r1.metrics.total_requests == 10_000
        assert cpu_s < 8.0, f"10k replay CPU time exceeded portable CI bound for {pol.value}: cpu={cpu_s:.3f}s wall={wall_s:.3f}s"
        assert wall_s < 25.0, f"10k replay wall time exceeded portable CI bound for {pol.value}: wall={wall_s:.3f}s"
        assert r1.summary_sha256 == r2.summary_sha256
        assert r1.tier_stats.l1_final_used_blocks + r1.tier_stats.l1_final_free_blocks == 1024


def test_cpp20_native_kernel_compiles_and_matches_python_bit_exact() -> None:
    """C++20 -std=c++20 -O3 -Werror radix/heap kernel builds cleanly and matches Python bit-for-bit."""
    lib = load_native_kernel(force_rebuild=True)
    if lib is None:
        pytest.skip("No C++20 compiler available on host")
    assert verify_native_parity()
    heap = NativeEvictionHeap()
    try:
        heap.upsert(10, 5.0, 100.0, 1)
        heap.upsert(20, 2.0, 200.0, 2)
        heap.upsert(30, 2.0, 150.0, 3)
        # Update node 20 to higher priority so node 30 becomes min
        heap.upsert(20, 9.0, 250.0, 2)
        assert len(heap) == 3
        assert heap.pop_min() == 30
        heap.remove(10)
        assert heap.pop_min() == 20
        assert heap.pop_min() == -1
    finally:
        heap.close()


def test_hisim_jsonl_roundtrip_and_oversized_fail_closed(tmp_path: Path) -> None:
    """HiSim JSONL I/O preserves branching/RAG metadata and rejects corrupt lines or oversized requests."""
    trace = generate_regime_trace("branching_subagent_swarm", seed=11)[:10]
    p = tmp_path / "swarm.jsonl"
    save_hisim_trace_jsonl(trace, p)
    assert load_hisim_trace_jsonl(p) == trace

    bad = tmp_path / "corrupt.jsonl"
    bad.write_text(json.dumps(trace[0].to_dict()) + "\n{bad\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Malformed JSON at line 2"):
        load_hisim_trace_jsonl(bad)

    huge = HiSimTraceRecord(
        request_id="huge",
        session_id="s-huge",
        turn_index=0,
        arrival_ms=0.0,
        prompt_tokens=1024,
        output_tokens=16,
        is_closed_loop=False,
    )
    with pytest.raises(ValueError, match="requires"):
        run_hisim_pro([huge], HiSimConfig(l1_capacity_blocks=16, page_size=16))


def test_congestion_aware_prefetch_gate_and_pinned_counter_invariants() -> None:
    """Speculative prefetch yields to >80% pinned HBM while preserving exact pinned counter invariants."""
    from src.hisim_pro.memory import HierarchicalRadixCache, SessionTracker

    cfg = HiSimConfig(
        l1_capacity_blocks=10,
        l2_capacity_blocks=20,
        l3_capacity_blocks=20,
        page_size=16,
        policy=HiSimPolicy.S3_RADIX,
        enable_prefetch=True,
        strict_invariants=True,
    )
    sessions = {
        "s_live": SessionTracker("s_live", status="ACTIVE"),
        "s_wait": SessionTracker("s_wait", status="WAITING_TOOL"),
    }
    cache = HierarchicalRadixCache(cfg, sessions)
    # Pin 9 of 10 blocks (>80% pinned threshold)
    pinned = cache.insert_chain_pinned(cache.root, list(range(100, 109)), 1.0, "s_live", 2)
    assert cache.l1_pinned_blocks == 9
    cache.check_invariants(full_tree=True)
    # Speculative prefetch must be suppressed under >80% pinned HBM pressure
    assert cache.try_deadline_prefetch("s_wait", [999, 1000], 2.0) == 0
    for node in reversed(pinned):
        cache.unpin_node(node, 3.0)
    assert cache.l1_pinned_blocks == 0
    cache.check_invariants(full_tree=True)
