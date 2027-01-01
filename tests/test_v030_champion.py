"""Comprehensive v0.3.0 verification tests: C++20 ASan/UBSan, 9-policy native heap parity,
18-cell ReferenceRadixOracle parity, 4-GPU hardware analytical parity, 5 real-world trace
formats, vLLM APC / SGLang LPM / Mooncake PD baselines, fragmentation, fairness & P99.9."""

from __future__ import annotations

import json
from pathlib import Path
import random

import pytest

from src.hisim_pro import (
    ALL_REGIMES,
    HiSimConfig,
    HiSimPolicy,
    HiSimTraceRecord,
    build_hardware_calibrated_config,
    generate_regime_trace,
    hash_token_block,
    load_agentic_trace_jsonl,
    normalize_agentic_trace,
    run_hisim_pro,
    verify_hardware_analytical_parity,
    verify_oracle_parity_matrix,
)
from src.hisim_pro.cli import main as cli_main
from src.hisim_pro.native_accel import (
    NativeEvictionHeap,
    hash_token_blocks_fast,
    load_native_kernel,
    run_native_sanitizer_check,
    verify_native_parity,
)
from src.hisim_pro.parity import evaluate_parity_matrix


def test_cpp20_asan_ubsan_clean_and_aba_nan_null_safety() -> None:
    """C++20 kernel compiles with -Werror -Wconversion -Wshadow and passes 50k-op ASan+UBSan stress."""
    res = run_native_sanitizer_check()
    if not res.get("supported"):
        pytest.skip("No C++20 compiler available on host")
    assert res["passed"], f"ASan/UBSan failed: {res}"
    assert res.get("stderr", "") == ""
    assert "PASS radix_heap_san_test" in str(res.get("stdout", ""))

    # Explicit Python-level ABA, NaN, closed-heap guard checks
    assert verify_native_parity()
    heap = NativeEvictionHeap()
    try:
        heap.upsert(7, 1.0, 0.0, 1)
        heap.remove(7)
        heap.upsert(7, 99.0, 0.0, 2)
        heap.upsert(8, 10.0, 0.0, 3)
        heap.upsert(9, float("nan"), 0.0, 4)
        assert heap.peek_min() == 8
        assert heap.pop_min() == 8
        assert heap.pop_min() == 7
        assert heap.pop_min() == 9
        assert heap.pop_min() == -1
        # Verify dense sparse-set + sparse hash-map fallback interoperability (negative & >kDenseCap IDs)
        huge_id = (1 << 22) + 77
        heap.upsert(-42, 3.0, 0.0, 10)
        heap.upsert(huge_id, 1.5, 0.0, 11)
        heap.upsert(12, 2.0, 0.0, 12)
        assert len(heap) == 3
        assert heap.pop_min() == huge_id
        assert heap.pop_min() == 12
        assert heap.pop_min() == -42
        assert heap.pop_min() == -1
    finally:
        heap.close()
    assert len(heap) == 0
    with pytest.raises(RuntimeError, match="closed"):
        heap.pop_min()


def test_cpp20_native_heap_bit_exact_simulation_parity_all_9_policies() -> None:
    """C++20 NativeEvictionHeap drives all 9 policies bit-identically to pure-Python heapq."""
    if load_native_kernel() is None:
        pytest.skip("No C++20 compiler available on host")
    trace = generate_regime_trace("high_concurrency_chat", seed=2027)[:140]
    for pol in HiSimPolicy:
        cfg_py = HiSimConfig(
            l1_capacity_blocks=280,
            l2_capacity_blocks=360,
            l3_capacity_blocks=720,
            policy=pol,
            enable_prefetch=(pol == HiSimPolicy.S3_RADIX),
            strict_invariants=True,
            use_native_heap=False,
        )
        cfg_na = HiSimConfig(
            l1_capacity_blocks=280,
            l2_capacity_blocks=360,
            l3_capacity_blocks=720,
            policy=pol,
            enable_prefetch=(pol == HiSimPolicy.S3_RADIX),
            strict_invariants=True,
            use_native_heap=True,
        )
        r_py = run_hisim_pro(trace, cfg_py)
        r_na = run_hisim_pro(trace, cfg_na)
        assert r_na.tier_stats.native_heap_active is True
        assert r_py.summary_sha256 == r_na.summary_sha256, f"Native parity mismatch on {pol.value}"
        assert r_py.metrics == r_na.metrics


def test_cpp20_batch_token_block_hash_matches_python_bit_exact() -> None:
    """Batch C++20 token-block hashing matches pure-Python hash_token_block bit-for-bit."""
    tokens = [0, 1, -1, -42, 42, 128000, (1 << 31) - 1, 999999] * 12  # 96 tokens = 6 pages
    native_blocks = hash_token_blocks_fast(tokens, 16)
    py_blocks = tuple(hash_token_block(tokens[i * 16 : (i + 1) * 16]) for i in range(6))
    assert native_blocks == py_blocks
    assert hash_token_blocks_fast([], 16) == ()
    assert hash_token_blocks_fast([1, 2, 3], 16) == ()


def test_reference_radix_oracle_18cell_zero_pp_mae() -> None:
    """Independent brute-force O(N) ReferenceRadixOracle matches HiSim-Pro at 0.0000 pp MAE."""
    rng = random.Random(2027)
    prefixes = [tuple(range(p * 1000, p * 1000 + 64)) for p in range(6)]
    recs = []
    for i in range(60):
        p = prefixes[rng.randrange(len(prefixes))]
        suffix = tuple(rng.randrange(50000, 60000) for _ in range(rng.choice([0, 16, 32])))
        toks = p + suffix
        recs.append(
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
    report = verify_oracle_parity_matrix(recs, capacities=(12, 20, 32), tlru_ttl_ms=300.0)
    assert len(report.cells) == 18
    assert report.verdict == "EXCELLENT"
    assert report.mae_pp == 0.0
    assert report.max_abs_error_pp == 0.0


def test_hardware_calibrated_gpu_profiles_and_analytical_roofline_parity() -> None:
    """First-principles GPU+Model roofline profiles match closed-form TTFT, ITL & full-duplex PCIe."""
    audit = verify_hardware_analytical_parity()
    assert audit["all_passed"] is True
    assert audit["profiles_verified"] == 4
    assert audit["max_abs_err_ms"] < 1e-6

    cfg, deriv = build_hardware_calibrated_config("H100-80GB-SXM5", "Qwen2.5-7B", l2_dram_gb=16.0)
    assert deriv["kv_bytes_per_token"] == 2 * 28 * 4 * 128 * 2
    assert cfg.l1_capacity_blocks > 50_000
    assert cfg.l2_capacity_blocks > 10_000
    with pytest.raises(ValueError, match="Unknown GPU"):
        build_hardware_calibrated_config("NO_SUCH_GPU", "Qwen2.5-7B")
    with pytest.raises(ValueError, match="Unknown model"):
        build_hardware_calibrated_config("H100-80GB-SXM5", "NO_SUCH_MODEL")


def test_trace_format_mooncake_subblock_expansion_and_prefix_hits(tmp_path: Path) -> None:
    """Mooncake FAST'25 JSONL auto-detects, expands 512-tok hash_ids to 16-tok pages, and hits exact prefix."""
    p = tmp_path / "mooncake.jsonl"
    rows = [
        {"timestamp": 1000, "input_length": 1024, "output_length": 16, "hash_ids": [46, 47]},
        {"timestamp": 1150, "input_length": 1536, "output_length": 16, "hash_ids": [46, 47, 99]},
        {"timestamp": 1300, "input_length": 1024, "output_length": 16, "hash_ids": [46, 88]},
    ]
    p.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    bundle = load_agentic_trace_jsonl(p, trace_format="auto", mooncake_block_size=512, page_size=16)
    assert bundle.source_format == "mooncake"
    assert len(bundle.records) == 3
    assert bundle.records[0].arrival_ms == 0.0
    assert bundle.records[1].arrival_ms == 150.0
    assert bundle.records[0].block_ids is not None and len(bundle.records[0].block_ids) == 64

    res = run_hisim_pro(bundle.records, HiSimConfig(l1_capacity_blocks=512, page_size=16, strict_invariants=True))
    by_id = {o.request_id: o for o in res.outcomes}
    assert by_id["mc-000000"].l1_cached_tokens == 0
    assert by_id["mc-000001"].l1_cached_tokens == 1024  # Exact 2 x 512-token prefix match!
    assert by_id["mc-000002"].l1_cached_tokens == 512   # Exact 1 x 512-token prefix match!


def test_trace_format_burstgpt_csv_ingestion_and_replay(tmp_path: Path) -> None:
    """BurstGPT CSV auto-detects, converts seconds to ms, and replays with strict invariants."""
    csv_path = tmp_path / "burstgpt.csv"
    csv_path.write_text(
        "Timestamp,Model,Request tokens,Response tokens,Total tokens,Log Type\n"
        "10.0,ChatGPT,256,32,288,Conversation log\n"
        "10.25,ChatGPT,320,24,344,Conversation log\n"
        "10.50,GPT-4,512,64,576,API log\n",
        encoding="utf-8",
    )
    bundle = load_agentic_trace_jsonl(csv_path)
    assert bundle.source_format == "burstgpt"
    assert len(bundle.records) == 3
    assert bundle.records[0].arrival_ms == 0.0
    assert bundle.records[1].arrival_ms == pytest.approx(250.0)
    res = run_hisim_pro(bundle.records, HiSimConfig(l1_capacity_blocks=256, strict_invariants=True))
    assert res.metrics.total_requests == 3
    assert res.outcomes[1].l1_cached_tokens == 128


def test_trace_format_sharegpt_multiturn_exact_cross_turn_reuse(tmp_path: Path) -> None:
    """ShareGPT JSON multi-turn dialogues build cumulative token_ids + output_token_ids for warm hits."""
    p = tmp_path / "sharegpt.json"
    convs = [
        {
            "id": "conv-01",
            "conversations": [
                {"from": "system", "value": " ".join(f"sysword{i}" for i in range(20))},
                {"from": "human", "value": " ".join(f"question{i}" for i in range(20))},
                {"from": "gpt", "value": " ".join(f"answer{i}" for i in range(18))},
                {"from": "human", "value": " ".join(f"followup{i}" for i in range(16))},
                {"from": "gpt", "value": " ".join(f"secondans{i}" for i in range(12))},
            ],
        }
    ]
    p.write_text(json.dumps(convs), encoding="utf-8")
    bundle = load_agentic_trace_jsonl(p)
    assert bundle.source_format == "sharegpt"
    assert len(bundle.records) == 2
    assert bundle.records[0].output_token_ids is not None
    res = run_hisim_pro(bundle.records, HiSimConfig(l1_capacity_blocks=128, page_size=16, strict_invariants=True))
    assert res.outcomes[0].l1_cached_tokens == 0
    # Turn 1 must reuse Turn 0's prompt + generated assistant pages!
    t0_full_pages = (bundle.records[0].prompt_tokens + bundle.records[0].output_tokens) // 16
    assert res.outcomes[1].l1_cached_tokens == t0_full_pages * 16


def test_trace_format_vllm_openai_log_strips_nested_cached_tokens() -> None:
    """vLLM/SGLang OpenAI logs strictly isolate nested usage.prompt_tokens_details.cached_tokens."""
    rows = [
        {
            "id": "cmpl-0",
            "session_id": "s-v",
            "turn_index": 0,
            "arrival_ms": 0.0,
            "token_ids": list(range(32)),
            "usage": {"prompt_tokens": 32, "completion_tokens": 0, "prompt_tokens_details": {"cached_tokens": 0}},
            "ttft": 4.2,
            "tpot": 0.0,
        },
        {
            "id": "cmpl-1",
            "session_id": "s-v",
            "turn_index": 1,
            "arrival_ms": 50.0,
            "token_ids": list(range(48)),
            "usage": {"prompt_tokens": 48, "completion_tokens": 0, "prompt_tokens_details": {"cached_tokens": 32}},
            "ttft": 2.1,
        },
    ]
    bundle = normalize_agentic_trace(rows, trace_format="auto")
    assert bundle.source_format == "vllm_log"
    assert bundle.observed_cached_tokens == {"cmpl-0": 0, "cmpl-1": 32}
    assert "usage.prompt_tokens_details.cached_tokens" in bundle.dropped_observation_fields
    assert "ttft" in bundle.dropped_observation_fields
    for rec in bundle.records:
        d = rec.to_dict()
        assert "usage" not in d and "cached_tokens" not in d and "ttft" not in d
    rep = evaluate_parity_matrix(bundle, [HiSimConfig(l1_capacity_blocks=32, policy=HiSimPolicy.VLLM_APC)])
    assert rep.verdict == "EXCELLENT" and rep.mae_pp == 0.0


def test_vllm_apc_tie_breaker_deepest_first_and_block_conservation() -> None:
    """vLLM APC breaks equal-timestamp eviction ties by deepest suffix (-depth) first."""
    # Two requests arrive and finish in the exact same step (equal last_access_ms):
    # - short: 1 block (depth 1)
    # - deep:  3 blocks (depth 1 -> 2 -> 3)
    # Capacity = 4. Next request of 1 block must evict deep's leaf (depth 3) under vllm_apc,
    # whereas standard LRU breaks ties by insert_seq (evicting short, insert_seq=1)!
    short_r = HiSimTraceRecord("a-short", "s1", 0, 0.0, 16, 0, block_ids=(101,), is_closed_loop=False)
    deep_r = HiSimTraceRecord("b-deep", "s2", 0, 0.0, 48, 0, block_ids=(201, 202, 203), is_closed_loop=False)
    evict_r = HiSimTraceRecord("c-evict", "s3", 0, 20.0, 16, 0, block_ids=(301,), is_closed_loop=False)
    probe_short = HiSimTraceRecord("d-probe-short", "s4", 0, 40.0, 16, 0, block_ids=(101,), is_closed_loop=False)

    res_apc = run_hisim_pro(
        [short_r, deep_r, evict_r, probe_short],
        HiSimConfig(l1_capacity_blocks=4, policy=HiSimPolicy.VLLM_APC, strict_invariants=True),
    )
    res_lru = run_hisim_pro(
        [short_r, deep_r, evict_r, probe_short],
        HiSimConfig(l1_capacity_blocks=4, policy=HiSimPolicy.LRU, strict_invariants=True),
    )
    apc_hit = {o.request_id: o.l1_cached_tokens for o in res_apc.outcomes}["d-probe-short"]
    lru_hit = {o.request_id: o.l1_cached_tokens for o in res_lru.outcomes}["d-probe-short"]
    assert apc_hit == 16  # vllm_apc evicted depth=3 leaf instead of depth=1 short!
    assert lru_hit == 0   # standard LRU evicted earliest insert_seq (short)!


def test_sglang_radix_lpm_scheduling_and_starvation_aging() -> None:
    """SGLang Radix+LPM admits prefix-matching waiters ahead of cold waiters, bounded by aging."""
    warm = HiSimTraceRecord("a-warm", "s0", 0, 0.0, 64, 4, block_ids=(1, 2, 3, 4), is_closed_loop=False)
    # While `blocker` occupies max_running=1, two requests queue at t=20: cold arrives first (t=20),
    # matching arrives slightly later (t=21). LPM must admit `c-match` before `b-cold`!
    blocker = HiSimTraceRecord("a-block", "s1", 0, 19.0, 16, 8, block_ids=(9,), is_closed_loop=False)
    cold = HiSimTraceRecord("b-cold", "s2", 0, 20.0, 64, 2, block_ids=(11, 12, 13, 14), is_closed_loop=False)
    match = HiSimTraceRecord("c-match", "s3", 0, 21.0, 64, 2, block_ids=(1, 2, 3, 4), is_closed_loop=False)

    cfg_lpm = HiSimConfig(
        l1_capacity_blocks=64,
        policy=HiSimPolicy.SGLANG_RADIX,
        max_running_requests=1,
        lpm_starvation_ms=250.0,
        strict_invariants=True,
    )
    cfg_fcfs = HiSimConfig(
        l1_capacity_blocks=64,
        policy=HiSimPolicy.LRU,
        max_running_requests=1,
        strict_invariants=True,
    )
    r_lpm = {o.request_id: o for o in run_hisim_pro([warm, blocker, cold, match], cfg_lpm).outcomes}
    r_fcfs = {o.request_id: o for o in run_hisim_pro([warm, blocker, cold, match], cfg_fcfs).outcomes}
    assert r_lpm["c-match"].admit_ms < r_lpm["b-cold"].admit_ms
    assert r_fcfs["b-cold"].admit_ms < r_fcfs["c-match"].admit_ms


def test_mooncake_disaggregated_pd_transfer_and_proactive_l2_write_through() -> None:
    """Mooncake KV records RDMA PD transfer latency & non-thrashing proactive L2 write-through."""
    trace = generate_regime_trace("mooncake_burst_toolcall", seed=2031)[:80]
    cfg = HiSimConfig(
        l1_capacity_blocks=420,
        l2_capacity_blocks=640,
        l3_capacity_blocks=1280,
        policy=HiSimPolicy.MOONCAKE_KV,
        max_running_requests=24,
        strict_invariants=True,
    )
    res = run_hisim_pro(trace, cfg)
    assert res.config["pd_disaggregated"] is True
    assert res.config["proactive_l2_write_through"] is True
    assert res.tier_stats.pd_transfer_wait_ms > 0.0
    assert res.tier_stats.proactive_l2_write_through_blocks > 0
    assert res.tier_stats.l2_peak_used_blocks <= 640


def test_memory_fragmentation_accounting_page_size_scaling_and_coalesce_parity() -> None:
    """Internal fragmentation is 0 at page_size=1, grows with page_size, and is bit-exact under coalescing."""
    trace = [
        HiSimTraceRecord("f0", "s0", 0, 0.0, 53, 19, tool_wait_ms=80.0, is_closed_loop=True),
        HiSimTraceRecord("f1", "s0", 1, 0.0, 91, 21, is_closed_loop=True, session_end=True),
    ]
    r1 = run_hisim_pro(trace, HiSimConfig(l1_capacity_blocks=1024, page_size=1, strict_invariants=True))
    r16_fast = run_hisim_pro(trace, HiSimConfig(l1_capacity_blocks=128, page_size=16, strict_invariants=True), coalesce_decode=True)
    r16_step = run_hisim_pro(trace, HiSimConfig(l1_capacity_blocks=128, page_size=16, strict_invariants=True), coalesce_decode=False)
    r64 = run_hisim_pro(trace, HiSimConfig(l1_capacity_blocks=64, page_size=64, strict_invariants=True))

    assert r1.metrics.internal_frag_ratio == 0.0
    assert r1.tier_stats.prefix_alignment_waste_tokens == 0
    assert r16_fast.metrics.internal_frag_ratio > 0.0
    assert r64.metrics.internal_frag_ratio > r16_fast.metrics.internal_frag_ratio
    assert r16_fast.tier_stats.prefix_alignment_waste_tokens > 0
    # Bit-exact fragmentation accounting between coalesced decode and single-step execution!
    assert r16_fast.tier_stats.internal_frag_ratio == r16_step.tier_stats.internal_frag_ratio
    assert r16_fast.tier_stats.internal_frag_tokens_mean == r16_step.tier_stats.internal_frag_tokens_mean


def test_multiturn_fairness_jain_index_and_tail_latency_monotonicity() -> None:
    """Jain fairness, exact MLPerf TPOT/ITL, and P50<=P95<=P99<=P99.9 monotonicity hold strictly."""
    trace = generate_regime_trace("sharegpt_multiturn_mix", seed=2032)
    cfg = HiSimConfig(
        l1_capacity_blocks=420,
        l2_capacity_blocks=560,
        l3_capacity_blocks=1680,
        policy=HiSimPolicy.S3_RADIX,
        enable_prefetch=True,
        strict_invariants=True,
    )
    res = run_hisim_pro(trace, cfg)
    m = res.metrics
    assert 0.0 < m.fairness_jain_hit_rate <= 1.0
    assert m.ttft_p50_ms <= m.ttft_p95_ms <= m.ttft_p99_ms <= m.ttft_p999_ms
    assert m.tpot_p95_ms <= m.tpot_p99_ms <= m.tpot_p999_ms
    assert m.e2e_p95_ms <= m.e2e_p99_ms <= m.e2e_p999_ms

    # Exact MLPerf ITL check: output_tokens=2 has 1 decode step -> itl_ms == (finish - first_token) / 1
    r_2tok = HiSimTraceRecord("two", "s2", 0, 0.0, 64, 2, is_closed_loop=False)
    o_2 = run_hisim_pro([r_2tok], HiSimConfig(l1_capacity_blocks=64)).outcomes[0]
    assert o_2.tpot_ms == pytest.approx(o_2.finish_ms - o_2.first_token_ms, abs=1e-12)
    assert o_2.itl_ms == o_2.tpot_ms


def test_conservation_of_prompt_tokens_identity_all_policies_all_regimes() -> None:
    """Exact token conservation identity holds for every request across all 9 policies and 6 regimes."""
    for regime in ALL_REGIMES:
        trace = generate_regime_trace(regime, seed=2027)[:60]
        for pol in HiSimPolicy:
            cfg = HiSimConfig(
                l1_capacity_blocks=520,
                l2_capacity_blocks=480,
                l3_capacity_blocks=960,
                policy=pol,
                enable_prefetch=(pol == HiSimPolicy.S3_RADIX),
                max_running_requests=24,
            )
            res = run_hisim_pro(trace, cfg)
            for o in res.outcomes:
                total_parts = (
                    o.l1_cached_tokens
                    + o.shared_wait_tokens
                    + o.l2_reloaded_tokens
                    + o.l3_reloaded_tokens
                    + o.uncached_prefill_tokens
                )
                assert total_parts == o.prompt_tokens, (regime, pol.value, o)
                assert o.prefetch_saved_tokens <= o.l1_cached_tokens


def test_cli_audit_and_hw_profile_run_subcommands(tmp_path: Path) -> None:
    """CLI `audit` and `run --format mooncake --hw-profile h100_qwen7b --use-native-heap` pass end-to-end."""
    audit_json = tmp_path / "audit.json"
    rc_aud = cli_main(["audit", "--json-out", str(audit_json)])
    assert rc_aud == 0
    aud = json.loads(audit_json.read_text(encoding="utf-8"))
    assert aud["hardware_analytical_parity"]["all_passed"] is True
    assert aud["oracle_18cell_parity"]["verdict"] == "EXCELLENT"
    assert aud["oracle_18cell_parity"]["mae_pp"] == 0.0

    mc_trace = tmp_path / "mc.jsonl"
    mc_trace.write_text(
        json.dumps({"timestamp": 0, "input_length": 512, "output_length": 16, "hash_ids": [1]}) + "\n"
        + json.dumps({"timestamp": 50, "input_length": 1024, "output_length": 16, "hash_ids": [1, 2]}) + "\n",
        encoding="utf-8",
    )
    manifest_json = tmp_path / "run_manifest.json"
    rc_run = cli_main(
        [
            "run",
            "--trace",
            str(mc_trace),
            "--format",
            "mooncake",
            "--hw-profile",
            "h100_qwen7b",
            "--policies",
            "vllm_apc,sglang_radix,mooncake_kv,s3_radix",
            "--l1",
            "256",
            "--l2",
            "256",
            "--use-native-heap",
            "--json-out",
            str(manifest_json),
        ]
    )
    assert rc_run == 0
    man = json.loads(manifest_json.read_text(encoding="utf-8"))
    assert man["metadata"]["source_format"] == "mooncake"
    assert man["metadata"]["hw_profile"] == "h100_qwen7b"
    assert len(man["runs"]) == 4


def test_mooncake_pd_short_output_causality_no_time_travel() -> None:
    """Disaggregated PD completion must always satisfy finish_ms >= first_token_ms and e2e_ms >= ttft_ms."""
    recs = [
        HiSimTraceRecord("mc-out0", "s0", 0, 0.0, 256, 0, is_closed_loop=False, session_end=True),
        HiSimTraceRecord("mc-out1", "s1", 0, 50.0, 256, 1, is_closed_loop=False, session_end=True),
        HiSimTraceRecord("mc-out2", "s2", 0, 100.0, 256, 2, is_closed_loop=False, session_end=True),
    ]
    res = run_hisim_pro(recs, HiSimConfig(l1_capacity_blocks=128, policy=HiSimPolicy.MOONCAKE_KV, strict_invariants=True))
    by_id = {o.request_id: o for o in res.outcomes}
    for rid, o in by_id.items():
        assert o.finish_ms >= o.first_token_ms, (rid, o)
        assert o.e2e_ms >= o.ttft_ms, (rid, o)
    assert by_id["mc-out0"].pd_transfer_wait_ms == 0.0
    assert by_id["mc-out1"].pd_transfer_wait_ms > 0.0
    assert by_id["mc-out1"].finish_ms == pytest.approx(by_id["mc-out1"].first_token_ms, abs=1e-12)
    assert by_id["mc-out2"].finish_ms > by_id["mc-out2"].first_token_ms


def test_s3_radix_no_session_end_hint_strict_zero_leakage() -> None:
    """With use_session_end_hints=False, toggling rec.session_end must produce bit-identical results."""
    import dataclasses

    from src.hisim_pro.workloads import generate_regime_trace

    trace = generate_regime_trace("deep_coding_agent", seed=42)
    trace_stripped = [dataclasses.replace(r, session_end=False) for r in trace]
    cfg = HiSimConfig(
        l1_capacity_blocks=160,
        l2_capacity_blocks=320,
        l3_capacity_blocks=640,
        page_size=16,
        policy=HiSimPolicy.S3_RADIX,
        enable_prefetch=False,
        use_native_heap=True,
        use_session_end_hints=False,
        idle_session_ttl_ms=900.0,
        strict_invariants=True,
    )
    r_orig = run_hisim_pro(trace, cfg)
    r_strip = run_hisim_pro(trace_stripped, cfg)
    assert r_orig.summary_sha256 == r_strip.summary_sha256
    assert r_orig.metrics.l1_hit_rate == pytest.approx(r_strip.metrics.l1_hit_rate, abs=1e-12)


def test_committed_v031_no_hint_ablation_report_integrity() -> None:
    report_path = Path(__file__).resolve().parents[1] / "benchmarks" / "hisim_pro_v031_no_hint_ablation.json"
    assert report_path.exists()
    raw = report_path.read_text(encoding="utf-8")
    assert "/Us" "ers/" not in raw
    data = json.loads(raw)
    assert data["schema_version"] == "0.3.1"
    assert len(data["regimes"]) == 6
    for reg, rdata in data["regimes"].items():
        assert rdata["zero_session_end_leak_sha256_verified"] is True, reg
        assert "s3_radix_no_hint_causal_evict" in rdata
