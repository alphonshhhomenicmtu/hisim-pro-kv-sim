"""Independent replay checks for shared pages, causal input, and deep prefixes."""

from dataclasses import replace

from src.hisim_pro import (
    HiSimConfig,
    HiSimProEngine,
    HiSimTraceRecord,
    run_hisim_pro,
)
from src.radix_kv_simulator import AgentTraceRecord, SimulationConfig, run_simulation


def _replays(records, capacity, policy="lru", **options):
    yield run_simulation(records, SimulationConfig(capacity, policy=policy, **options))
    cfg = HiSimConfig(capacity, policy=policy, strict_invariants=True, **options)
    yield run_hisim_pro(records, cfg)


def _cached(outcome):
    if hasattr(outcome, "l1_cached_tokens"):
        return outcome.l1_cached_tokens
    return outcome.prefix_cached_tokens


def test_shared_production_and_dma_readiness():
    trace = [
        AgentTraceRecord(k, k, 0, 0, 64, 1, token_ids=tuple(range(64)), is_closed_loop=False)
        for k in "abc"
    ]
    for policy in ("lru", "slru", "tlru", "priority"):
        pro = HiSimConfig(7, policy=policy, chunked_prefill_size=16,
                          max_tokens_per_step=16, strict_invariants=True)
        for result in (run_simulation(trace, SimulationConfig(7, policy=policy)),
                       run_hisim_pro(trace, pro)):
            producer, first, second = result.outcomes
            assert producer.uncached_prefill_tokens == 64
            for follower in (first, second):
                assert follower.first_token_ms >= producer.first_token_ms
                assert _cached(follower) == 0
                assert follower.shared_wait_tokens == 64
                assert follower.uncached_prefill_tokens == 0

    # A decode page crossing preempts the owner of unfinished reservations.
    # The waiter must rejoin the replacement producer, not use the cancelled KV.
    pressure = [
        HiSimTraceRecord("a", "a", 0, 0, 16, 17, is_closed_loop=False, priority=5),
        *(HiSimTraceRecord(k, k, 0, 0, 64, 0, token_ids=tuple(range(64)), is_closed_loop=False)
          for k in "bc"),
    ]
    engine = HiSimProEngine(HiSimConfig(
        6, l2_capacity_blocks=6, chunked_prefill_size=2, max_tokens_per_step=2, strict_invariants=True))
    _, owner, waiter = engine.run(pressure).outcomes
    assert owner.preempt_count == 1
    assert waiter.shared_wait_tokens == 64 and waiter.first_token_ms >= owner.first_token_ms
    assert engine.cache.l1_pinned_blocks == 0
    assert all(n.ready_at_ms <= waiter.finish_ms for n in engine.cache.nodes.values())

    # Two pages spill together. One page overflows to NVMe, the other returns
    # by H2D. Neither transfer may read its source before t=32.
    cfg = HiSimConfig(2, l2_capacity_blocks=1, l3_capacity_blocks=2, enable_prefetch=True,
                      pcie_bw_tokens_per_ms=1, pcie_base_latency_ms=0,
                      nvme_bw_tokens_per_ms=16, nvme_base_latency_ms=0)
    engine = HiSimProEngine(cfg)
    cache = engine.cache
    for key in (1, 2):
        cache.insert_node(cache.root, key, 0, "s", 1, False)
    assert cache.ensure_free_blocks(2, 0)
    assert cache.pcie_d2h.busy_until_ms == 32
    assert next(iter(cache.l2_store.values())).ready_at_ms == 32
    assert next(iter(cache.l3_store.values())).ready_at_ms == 33
    assert cache.try_deadline_prefetch("s", [2], 0) == 1
    assert not cache.match_l1_prefix([2], now_ms=47)
    assert cache.match_l1_prefix([2], now_ms=48)[0].ready_at_ms == 48
    followers = [
        HiSimTraceRecord(k, k, 0, 1, 16, 0, block_ids=(2,), is_closed_loop=False)
        for k in "bc"
    ]
    for outcome in engine.run(followers).outcomes:
        assert outcome.first_token_ms >= 48
        assert outcome.shared_wait_tokens == 16 and outcome.l1_cached_tokens == 0


def test_mvp_prefetch_is_independent_of_future_turn_input():
    for wait, lead in ((100, 60), (300, 180)):
        probes = []
        for future in (2, 4):
            trace = [
                AgentTraceRecord("a0", "a", 0, 0, 16, 0, tool_wait_ms=wait, token_ids=(1,) * 16),
                AgentTraceRecord("a1", "a", 1, 0, 32, 0, token_ids=(1,) * 16 + (future,) * 16,
                                 session_end=True),
            ]
            for sid, t, key in (("y", 10, 2), ("x", 20, 3), ("probe", 60, 3)):
                trace.append(AgentTraceRecord(sid, sid, 0, t, 32, 0, is_closed_loop=False,
                                              token_ids=(1,) * 16 + (key,) * 16))
            result = run_simulation(trace, SimulationConfig(
                2, l3_capacity_blocks=4, enable_session_prefetch=True, l3_prefetch_lead_ms=lead))
            out = {o.request_id: o for o in result.outcomes}
            assert out["a1"].submit_ms == out["a0"].finish_ms + wait
            assert out["probe"].finish_ms < out["a1"].submit_ms
            probes.append(out["probe"])
        assert probes[0] == probes[1]
        assert probes[0].prefix_cached_tokens == 32


def test_recorded_assistant_ids_preserve_cross_turn_pages():
    first = AgentTraceRecord("a", "s", 0, 0, 24, 9, token_ids=tuple(range(24)))
    second = AgentTraceRecord("b", "s", 1, 0, 35, 0, token_ids=tuple(range(35)), session_end=True)
    assert "output_token_ids" not in first.to_dict()
    for ids, expected in ((None, 16), (tuple(range(24, 33)), 32), ((99,) * 9, 16)):
        record = replace(first, output_token_ids=ids)
        for item in (record, HiSimTraceRecord.from_mvp(record)):
            assert type(item).from_dict(item.to_dict()) == item
            assert item.output_token_ids == ids
        for policy in ("lru", "slru", "tlru", "priority"):
            for result in _replays([record, second], 16, policy):
                assert result.metrics.total_prompt_tokens == 59
                assert _cached(result.outcomes[1]) == expected
                rate = getattr(result.metrics, "prefix_hit_rate", None)
                if rate is None:
                    rate = result.metrics.l1_hit_rate
                assert rate == expected / 59
    for item in (first, HiSimTraceRecord.from_mvp(first)):
        try:
            replace(item, output_token_ids=(1,))
        except ValueError as exc:
            assert "output_token_ids" in str(exc)
        else:
            raise AssertionError("mismatched assistant length accepted")


def test_tlru_parity_fresh_and_expired_pages():
    # At t=60 page A is older but was touched twice. Fresh LFU keeps A,
    # expired-first evicts A. Both policies must agree on the entire hit vector.
    records = [
        AgentTraceRecord(str(i), str(i), 0, i * 20, 16, 0, is_closed_loop=False, token_ids=(k,) * 16)
        for i, k in enumerate((1, 1, 2, 3, 1))
    ]
    assert SimulationConfig(2).tlru_ttl_ms == HiSimConfig(2).tlru_ttl_ms
    for ttl, expected in ((600, 16), (30, 0)):
        for result in _replays(records, 2, "tlru", tlru_ttl_ms=ttl):
            assert [_cached(o) for o in result.outcomes] == [0, 16, 0, 0, expected]


def test_deep_radix_traversal_and_eviction_are_iterative():
    for pages in (1100, 1200):
        size = 16 * pages
        first = AgentTraceRecord("a", "a", 0, 0, size, 0, token_ids=tuple(range(size)),
                                 is_closed_loop=False)
        warm = replace(first, request_id="b", session_id="b", arrival_ms=1000)
        other = replace(first, request_id="c", session_id="c", arrival_ms=2000, token_ids=(7,) * size)
        for result in _replays([first, warm, other], pages):
            assert [_cached(o) for o in result.outcomes] == [0, size, 0]
            assert result.metrics.total_requests == 3
