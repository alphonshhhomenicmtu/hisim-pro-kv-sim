"""Unit, conservation, closed-loop, and policy-ablation tests for radix_kv_simulator."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from benchmarks.run_trace_ablation import generate_agentic_benchmark_trace, run_ablation
from src.radix_kv_simulator import (
    AgentTraceRecord,
    EvictionPolicy,
    SimulationConfig,
    load_trace_jsonl,
    run_simulation,
    save_trace_jsonl,
)


def test_exact_page_aligned_prefix_sharing() -> None:
    """Two requests sharing exact full prefix pages hit cached KV; partial tail does not."""
    prefix = tuple(range(100, 132))  # 32 tokens = 2 pages of size 16
    r0 = AgentTraceRecord(
        request_id="req-0",
        session_id="s0",
        turn_index=0,
        arrival_ms=0.0,
        prompt_tokens=36,
        output_tokens=0,
        token_ids=prefix + (1, 2, 3, 4),  # 2 full pages + 4-token tail
        is_closed_loop=False,
        session_end=True,
    )
    r1 = AgentTraceRecord(
        request_id="req-1",
        session_id="s1",
        turn_index=0,
        arrival_ms=20.0,
        prompt_tokens=40,
        output_tokens=0,
        token_ids=prefix + (1, 2, 99, 98, 97, 96, 95, 94),  # shares only 32-token page prefix
        is_closed_loop=False,
        session_end=True,
    )
    cfg = SimulationConfig(capacity_blocks=16, page_size=16, policy=EvictionPolicy.LRU)
    res = run_simulation([r0, r1], cfg)

    by_id = {o.request_id: o for o in res.outcomes}
    assert by_id["req-0"].prefix_cached_tokens == 0
    assert by_id["req-1"].prefix_cached_tokens == 32
    assert by_id["req-1"].uncached_prefill_tokens == 8


def test_pinning_and_conservation_under_tight_capacity() -> None:
    """Active concurrent requests pin their blocks without violating capacity bounds."""
    # Each request takes 4 prompt blocks + 1 output block = 5 blocks; capacity = 12 => at most 2 concurrent
    trace = [
        AgentTraceRecord(
            request_id=f"c-{i}",
            session_id=f"sess-{i}",
            turn_index=0,
            arrival_ms=0.0,
            prompt_tokens=64,
            output_tokens=16,
            shared_prefix_id=f"uniq-{i}",
            is_closed_loop=False,
            session_end=True,
        )
        for i in range(5)
    ]
    cfg = SimulationConfig(
        capacity_blocks=12,
        page_size=16,
        policy=EvictionPolicy.LRU,
        max_batch_size=8,
    )
    res = run_simulation(trace, cfg)
    assert res.cache_stats.peak_used_blocks <= 12
    assert res.cache_stats.final_used_blocks + res.cache_stats.final_free_blocks == 12
    assert res.metrics.total_requests == 5


def test_oversized_single_request_fails_closed() -> None:
    """A request larger than cache capacity fails loudly instead of deadlocking."""
    rec = AgentTraceRecord(
        request_id="too-big",
        session_id="s-big",
        turn_index=0,
        arrival_ms=0.0,
        prompt_tokens=256,
        output_tokens=32,
        is_closed_loop=False,
    )
    cfg = SimulationConfig(capacity_blocks=10, page_size=16)
    with pytest.raises(ValueError, match="exceeds|requires"):
        run_simulation([rec], cfg)


def test_closed_loop_turn_ordering_enforces_tool_wait() -> None:
    """Closed-loop turn k+1 must never submit before turn k completes plus tool_wait_ms."""
    trace = [
        AgentTraceRecord(
            request_id="agent-t0",
            session_id="agent-1",
            turn_index=0,
            arrival_ms=10.0,
            prompt_tokens=64,
            output_tokens=10,
            tool_wait_ms=125.0,
            shared_prefix_id="sys",
            shared_prefix_tokens=32,
            is_closed_loop=True,
        ),
        AgentTraceRecord(
            request_id="agent-t1",
            session_id="agent-1",
            turn_index=1,
            arrival_ms=0.0,
            prompt_tokens=96,
            output_tokens=10,
            tool_wait_ms=0.0,
            shared_prefix_id="sys",
            shared_prefix_tokens=32,
            session_end=True,
            is_closed_loop=True,
        ),
    ]
    cfg = SimulationConfig(capacity_blocks=32, page_size=16, policy=EvictionPolicy.LRU)
    res = run_simulation(trace, cfg)
    t0, t1 = res.outcomes[0], res.outcomes[1]
    assert t0.request_id == "agent-t0"
    assert t1.request_id == "agent-t1"
    assert t1.submit_ms == pytest.approx(t0.finish_ms + 125.0, abs=1e-9)
    # Turn 1 should hit turn 0's cached 64 prompt + 10 generated tokens => floor(74/16)*16 = 64 tokens
    assert t1.prefix_cached_tokens == 64


def test_determinism_identical_across_repeated_runs() -> None:
    """Identical trace and config must yield bit-identical metrics and outcomes."""
    trace = generate_agentic_benchmark_trace(num_agent_sessions=6, turns_per_session=4, distractor_bursts=12, seed=42)
    cfg = SimulationConfig(
        capacity_blocks=180,
        page_size=16,
        policy=EvictionPolicy.SESSION_AWARE,
        l3_capacity_blocks=360,
        enable_session_prefetch=True,
    )
    r1 = run_simulation(trace, cfg)
    r2 = run_simulation(trace, cfg)
    assert r1.metrics == r2.metrics
    assert r1.cache_stats == r2.cache_stats
    assert r1.outcomes == r2.outcomes


def test_jsonl_roundtrip_and_malformed_input_rejection(tmp_path: Path) -> None:
    """JSONL loader preserves exact tokens/fields and rejects corrupt JSONL lines."""
    trace = generate_agentic_benchmark_trace(num_agent_sessions=2, turns_per_session=2, distractor_bursts=2, seed=7)
    jsonl_path = tmp_path / "trace.jsonl"
    save_trace_jsonl(trace, jsonl_path)
    reloaded = load_trace_jsonl(jsonl_path)
    assert reloaded == trace

    bad_path = tmp_path / "bad.jsonl"
    bad_path.write_text(json.dumps(trace[0].to_dict()) + "\n{not valid json\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Malformed JSON at line 2"):
        load_trace_jsonl(bad_path)


def test_slru_tlru_and_priority_policies_conserve_and_differentiate() -> None:
    """SLRU, TLRU, and Priority execute cleanly and respect policy-specific eviction order."""
    trace = [
        AgentTraceRecord(
            request_id="hi-0",
            session_id="hi",
            turn_index=0,
            arrival_ms=0.0,
            prompt_tokens=64,
            output_tokens=0,
            tool_wait_ms=100.0,
            shared_prefix_id="hi-root",
            shared_prefix_tokens=64,
            priority=5,
            is_closed_loop=True,
        ),
        AgentTraceRecord(
            request_id="lo-0",
            session_id="lo",
            turn_index=0,
            arrival_ms=15.0,
            prompt_tokens=64,
            output_tokens=0,
            shared_prefix_id="lo-root",
            shared_prefix_tokens=64,
            priority=1,
            is_closed_loop=False,
            session_end=True,
        ),
        AgentTraceRecord(
            request_id="noise-0",
            session_id="noise",
            turn_index=0,
            arrival_ms=30.0,
            prompt_tokens=64,
            output_tokens=0,
            shared_prefix_id="noise-root",
            shared_prefix_tokens=64,
            priority=2,
            is_closed_loop=False,
            session_end=True,
        ),
        AgentTraceRecord(
            request_id="hi-1",
            session_id="hi",
            turn_index=1,
            arrival_ms=0.0,
            prompt_tokens=64,
            output_tokens=0,
            shared_prefix_id="hi-root",
            shared_prefix_tokens=64,
            priority=5,
            is_closed_loop=True,
            session_end=True,
        ),
    ]
    # Capacity = 8 blocks (holds 2 x 64-tok requests). When noise-0 arrives, LRU evicts hi-0, whereas PRIORITY evicts lo-0.
    lru_res = run_simulation(trace, SimulationConfig(capacity_blocks=8, page_size=16, policy=EvictionPolicy.LRU))
    assert {o.request_id: o for o in lru_res.outcomes}["hi-1"].prefix_cached_tokens == 0

    for pol in (EvictionPolicy.SLRU, EvictionPolicy.TLRU, EvictionPolicy.PRIORITY):
        res = run_simulation(
            trace,
            SimulationConfig(capacity_blocks=8, page_size=16, policy=pol, tlru_ttl_ms=20.0),
        )
        assert res.metrics.total_requests == 4
        assert res.cache_stats.peak_used_blocks <= 8
        assert res.cache_stats.final_used_blocks + res.cache_stats.final_free_blocks == 8
        if pol == EvictionPolicy.PRIORITY:
            by_id = {o.request_id: o for o in res.outcomes}
            assert by_id["hi-1"].prefix_cached_tokens == 64


def test_session_aware_beats_lru_and_lfu_on_agentic_trace() -> None:
    """Session-aware cache + prefetch achieves strictly higher hit rate and lower TTFT than LRU/LFU."""
    trace = generate_agentic_benchmark_trace(num_agent_sessions=12, turns_per_session=5, distractor_bursts=40, seed=2027)
    rows = run_ablation(trace, capacity_blocks=380, page_size=16, l3_capacity_blocks=800)
    by_policy = {str(r["policy"]): r for r in rows}

    assert float(by_policy["session_aware_hbm"]["prefix_hit_rate"]) > float(by_policy["lru"]["prefix_hit_rate"])
    assert float(by_policy["session_aware_hbm"]["prefix_hit_rate"]) > float(by_policy["lfu"]["prefix_hit_rate"])
    assert float(by_policy["session_aware_l3_prefetch"]["ttft_mean_ms"]) < float(by_policy["lru"]["ttft_mean_ms"])
    assert float(by_policy["session_aware_l3_prefetch"]["ttft_mean_ms"]) < float(by_policy["lfu"]["ttft_mean_ms"])
    assert int(by_policy["session_aware_l3_prefetch"]["l3_prefetch_hits"]) > 0
