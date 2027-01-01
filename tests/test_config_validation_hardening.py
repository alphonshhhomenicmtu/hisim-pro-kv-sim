"""Input validation and boundary hardening tests for HiSimConfig."""

from __future__ import annotations

import pytest

from src.hisim_pro import HiSimConfig, HiSimTraceRecord, run_hisim_pro


@pytest.mark.parametrize(
    "field_name",
    [
        "step_base_ms",
        "prefill_tokens_per_ms",
        "decode_tokens_per_ms",
        "kv_read_blocks_per_ms",
        "pcie_bw_tokens_per_ms",
        "nvme_bw_tokens_per_ms",
        "pd_transfer_bw_tokens_per_ms",
    ],
)
@pytest.mark.parametrize("bad_value", [0.0, -1.0, float("nan"), float("inf"), float("-inf")])
def test_hisim_config_rejects_non_positive_or_non_finite_rates(field_name: str, bad_value: float) -> None:
    """Throughput rates and step_base_ms must be strictly finite and positive."""
    with pytest.raises(ValueError):
        HiSimConfig(l1_capacity_blocks=64, **{field_name: bad_value})


@pytest.mark.parametrize(
    "field_name",
    [
        "pcie_base_latency_ms",
        "nvme_base_latency_ms",
        "pd_transfer_base_latency_ms",
        "tlru_ttl_ms",
        "prefetch_lead_ms",
        "prefetch_max_pcie_queue_ms",
        "lpm_starvation_ms",
    ],
)
@pytest.mark.parametrize("bad_value", [-0.1, -5.0, float("nan"), float("inf"), float("-inf")])
def test_hisim_config_rejects_negative_or_non_finite_latencies(field_name: str, bad_value: float) -> None:
    """Base latencies, TTLs, and thresholds must be finite and non-negative."""
    with pytest.raises(ValueError):
        HiSimConfig(l1_capacity_blocks=64, **{field_name: bad_value})


@pytest.mark.parametrize("bad_value", [-0.01, 1.01, float("nan"), float("inf"), float("-inf")])
def test_hisim_config_rejects_invalid_slru_protected_fraction(bad_value: float) -> None:
    """SLRU protected fraction must be finite and in [0, 1]."""
    with pytest.raises(ValueError):
        HiSimConfig(l1_capacity_blocks=64, slru_protected_fraction=bad_value)


def test_hisim_config_allows_zero_optional_latencies_and_large_l1() -> None:
    """Zero optional latencies and large L1 capacity remain valid and yield finite positive TTFT."""
    cfg = HiSimConfig(
        l1_capacity_blocks=10**9,
        pcie_base_latency_ms=0.0,
        nvme_base_latency_ms=0.0,
        pd_transfer_base_latency_ms=0.0,
        tlru_ttl_ms=0.0,
        prefetch_lead_ms=0.0,
        prefetch_max_pcie_queue_ms=0.0,
        lpm_starvation_ms=0.0,
    )
    trace = [
        HiSimTraceRecord(
            request_id="req-0",
            session_id="sess-0",
            turn_index=0,
            arrival_ms=0.0,
            prompt_tokens=32,
            output_tokens=4,
            is_closed_loop=False,
            session_end=True,
        )
    ]
    res = run_hisim_pro(trace, cfg)
    assert res.metrics.ttft_mean_ms > 0.0
    assert len(res.outcomes) == 1
