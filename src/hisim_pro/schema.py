"""Schemas, 3-tier hardware configs, and deterministic result containers for HiSim-Pro.

Compatible with SGLang's `agentic_trace` JSONL format, Mooncake FAST'25 traces,
BurstGPT, ShareGPT, vLLM serving logs, and the legacy MVP `AgentTraceRecord`, while
supporting branching sub-agent shared prefixes, RAG document reuse, chunked-prefill
budgets, LPM cache-aware scheduling, disaggregated Prefill-Decode KV transfer,
preemption/recompute, memory fragmentation, multi-turn fairness, P99/P99.9 tail
latencies, and L1(HBM) -> L2(Host DRAM) -> L3(NVMe/SSD) bandwidth-limited transfers.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

from src.radix_kv_simulator import AgentTraceRecord


class HiSimPolicy(str, Enum):
    """Supported KV-cache eviction & serving baseline policies in HiSim-Pro."""

    LRU = "lru"
    LFU = "lfu"
    SLRU = "slru"
    TLRU = "tlru"
    PRIORITY = "priority"
    VLLM_APC = "vllm_apc"
    SGLANG_RADIX = "sglang_radix"
    MOONCAKE_KV = "mooncake_kv"
    S3_RADIX = "s3_radix"


VALID_HISIM_POLICIES: tuple[str, ...] = tuple(p.value for p in HiSimPolicy)
VALID_SCHEDULE_POLICIES: tuple[str, ...] = ("auto", "fcfs", "lpm")
VALID_PREFILL_PRIORITIES: tuple[str, ...] = ("decode_first", "prefill_first", "sarathi_hybrid")


@dataclass(frozen=True)
class HiSimTraceRecord:
    """Single request or closed-loop agent turn in a HiSim-Pro trace."""

    request_id: str
    session_id: str
    turn_index: int
    arrival_ms: float
    prompt_tokens: int
    output_tokens: int
    tool_wait_ms: float = 0.0
    shared_prefix_id: str = "default"
    shared_prefix_tokens: int = 0
    parent_session_id: str | None = None
    parent_shared_tokens: int = 0
    rag_doc_id: str | None = None
    rag_doc_tokens: int = 0
    priority: int = 1
    session_end: bool = False
    is_closed_loop: bool = True
    token_ids: tuple[int, ...] | None = None
    block_ids: tuple[int, ...] | None = None
    output_token_ids: tuple[int, ...] | None = None

    def __post_init__(self) -> None:
        if not self.request_id.strip():
            raise ValueError("request_id must be non-empty")
        if not self.session_id.strip():
            raise ValueError("session_id must be non-empty")
        if self.turn_index < 0:
            raise ValueError("turn_index must be >= 0")
        if not math.isfinite(self.arrival_ms) or self.arrival_ms < 0.0:
            raise ValueError("arrival_ms must be finite and >= 0")
        if not math.isfinite(self.tool_wait_ms) or self.tool_wait_ms < 0.0:
            raise ValueError("tool_wait_ms must be finite and >= 0")
        if self.prompt_tokens <= 0:
            raise ValueError("prompt_tokens must be > 0")
        if self.output_tokens < 0:
            raise ValueError("output_tokens must be >= 0")
        if self.shared_prefix_tokens < 0 or self.parent_shared_tokens < 0 or self.rag_doc_tokens < 0:
            raise ValueError("prefix token counts must be >= 0")
        if self.output_token_ids is not None and len(self.output_token_ids) != self.output_tokens:
            raise ValueError("output_token_ids length must equal output_tokens")
        if self.token_ids is not None and len(self.token_ids) != self.prompt_tokens:
            raise ValueError(
                f"len(token_ids)={len(self.token_ids)} != prompt_tokens={self.prompt_tokens}"
            )

    @classmethod
    def from_mvp(cls, rec: AgentTraceRecord) -> "HiSimTraceRecord":
        return cls(
            request_id=rec.request_id,
            session_id=rec.session_id,
            turn_index=rec.turn_index,
            arrival_ms=rec.arrival_ms,
            prompt_tokens=rec.prompt_tokens,
            output_tokens=rec.output_tokens,
            tool_wait_ms=rec.tool_wait_ms,
            shared_prefix_id=rec.shared_prefix_id,
            shared_prefix_tokens=rec.shared_prefix_tokens,
            priority=rec.priority,
            session_end=rec.session_end,
            is_closed_loop=rec.is_closed_loop,
            token_ids=rec.token_ids,
            output_token_ids=rec.output_token_ids,
        )

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "request_id": self.request_id,
            "session_id": self.session_id,
            "turn_index": self.turn_index,
            "arrival_ms": self.arrival_ms,
            "prompt_tokens": self.prompt_tokens,
            "output_tokens": self.output_tokens,
            "tool_wait_ms": self.tool_wait_ms,
            "shared_prefix_id": self.shared_prefix_id,
            "shared_prefix_tokens": self.shared_prefix_tokens,
            "priority": self.priority,
            "session_end": self.session_end,
            "is_closed_loop": self.is_closed_loop,
        }
        if self.parent_session_id is not None:
            payload["parent_session_id"] = self.parent_session_id
            payload["parent_shared_tokens"] = self.parent_shared_tokens
        if self.rag_doc_id is not None:
            payload["rag_doc_id"] = self.rag_doc_id
            payload["rag_doc_tokens"] = self.rag_doc_tokens
        if self.token_ids is not None:
            payload["token_ids"] = list(self.token_ids)
        if self.block_ids is not None:
            payload["block_ids"] = list(self.block_ids)
        if self.output_token_ids is not None:
            payload["output_token_ids"] = list(self.output_token_ids)
        return payload

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "HiSimTraceRecord":
        raw_tokens = raw.get("token_ids")
        output_ids = raw.get("output_token_ids")
        raw_blocks = raw.get("block_ids")
        return cls(
            request_id=str(raw["request_id"]),
            session_id=str(raw["session_id"]),
            turn_index=int(raw["turn_index"]),
            arrival_ms=float(raw["arrival_ms"]),
            prompt_tokens=int(raw["prompt_tokens"]),
            output_tokens=int(raw["output_tokens"]),
            output_token_ids=tuple(map(int, output_ids)) if output_ids is not None else None,
            tool_wait_ms=float(raw.get("tool_wait_ms", 0.0)),
            shared_prefix_id=str(raw.get("shared_prefix_id", "default")),
            shared_prefix_tokens=int(raw.get("shared_prefix_tokens", 0)),
            parent_session_id=(
                str(raw["parent_session_id"]) if raw.get("parent_session_id") is not None else None
            ),
            parent_shared_tokens=int(raw.get("parent_shared_tokens", 0)),
            rag_doc_id=str(raw["rag_doc_id"]) if raw.get("rag_doc_id") is not None else None,
            rag_doc_tokens=int(raw.get("rag_doc_tokens", 0)),
            priority=int(raw.get("priority", 1)),
            session_end=bool(raw.get("session_end", False)),
            is_closed_loop=bool(raw.get("is_closed_loop", True)),
            token_ids=tuple(int(x) for x in raw_tokens) if raw_tokens is not None else None,
            block_ids=tuple(int(x) for x in raw_blocks) if raw_blocks is not None else None,
        )


@dataclass(frozen=True)
class HiSimConfig:
    """High-fidelity SGLang/vLLM/Mooncake continuous-batching + 3-tier KV hierarchy config."""

    # L1 (GPU HBM) & paging
    l1_capacity_blocks: int
    page_size: int = 16
    policy: HiSimPolicy | str = HiSimPolicy.LRU

    # Continuous-batching chunked-prefill & decode scheduler
    max_running_requests: int = 32
    chunked_prefill_size: int = 2048
    max_tokens_per_step: int = 2048
    step_base_ms: float = 1.2
    prefill_tokens_per_ms: float = 180.0
    decode_tokens_per_ms: float = 95.0
    kv_read_blocks_per_ms: float = 900.0
    allow_preemption: bool = True
    preemption_offload_to_l2: bool = True

    # L2 (Host DRAM / RDMA pool via PCIe) and L3 (NVMe/SSD) hierarchical KV storage
    l2_capacity_blocks: int = 0
    l3_capacity_blocks: int = 0
    pcie_bw_tokens_per_ms: float = 320.0
    pcie_base_latency_ms: float = 0.25
    nvme_bw_tokens_per_ms: float = 55.0
    nvme_base_latency_ms: float = 1.5
    async_offload_on_evict: bool = True

    # Policy tuning parameters
    slru_protected_fraction: float = 0.5
    tlru_ttl_ms: float = 600.0
    enable_prefetch: bool = False
    prefetch_lead_ms: float = 40.0
    prefetch_max_pcie_queue_ms: float = 20.0
    use_client_wait_hint: bool = False
    strict_invariants: bool = False

    # v0.3.0 serving-system fidelity controls (all backward-compatible defaults)
    schedule_policy: str = "auto"  # "auto" | "fcfs" | "lpm"
    prefill_priority: str = "decode_first"  # "decode_first" | "prefill_first" | "sarathi_hybrid"
    lpm_starvation_ms: float = 250.0
    pd_disaggregated: bool | None = None  # None -> True for mooncake_kv, else False
    pd_transfer_bw_tokens_per_ms: float = 640.0
    pd_transfer_base_latency_ms: float = 0.35
    proactive_l2_write_through: bool | None = None  # None -> True for mooncake_kv when L2 > 0
    use_native_heap: bool = False
    adaptive_prefetch_gate: bool = True
    # v0.3.1 strict causal ablation controls (defaults preserve 100% v0.3.0 parity)
    use_session_end_hints: bool = True
    idle_session_ttl_ms: float = 0.0

    def __post_init__(self) -> None:
        if self.l1_capacity_blocks <= 0:
            raise ValueError("l1_capacity_blocks must be > 0")
        if self.page_size <= 0:
            raise ValueError("page_size must be > 0")
        if self.max_running_requests <= 0 or self.chunked_prefill_size <= 0 or self.max_tokens_per_step <= 0:
            raise ValueError("scheduler batch/token budgets must be > 0")
        if self.l2_capacity_blocks < 0 or self.l3_capacity_blocks < 0:
            raise ValueError("l2/l3 capacity must be >= 0")
        for field_name, val in (
            ("step_base_ms", self.step_base_ms),
            ("prefill_tokens_per_ms", self.prefill_tokens_per_ms),
            ("decode_tokens_per_ms", self.decode_tokens_per_ms),
            ("kv_read_blocks_per_ms", self.kv_read_blocks_per_ms),
            ("pcie_bw_tokens_per_ms", self.pcie_bw_tokens_per_ms),
            ("nvme_bw_tokens_per_ms", self.nvme_bw_tokens_per_ms),
            ("pd_transfer_bw_tokens_per_ms", self.pd_transfer_bw_tokens_per_ms),
        ):
            if not math.isfinite(val) or val <= 0.0:
                raise ValueError(f"{field_name} must be finite and > 0, got {val}")
        for field_name, val in (
            ("pcie_base_latency_ms", self.pcie_base_latency_ms),
            ("nvme_base_latency_ms", self.nvme_base_latency_ms),
            ("pd_transfer_base_latency_ms", self.pd_transfer_base_latency_ms),
            ("tlru_ttl_ms", self.tlru_ttl_ms),
            ("prefetch_lead_ms", self.prefetch_lead_ms),
            ("prefetch_max_pcie_queue_ms", self.prefetch_max_pcie_queue_ms),
            ("lpm_starvation_ms", self.lpm_starvation_ms),
            ("idle_session_ttl_ms", self.idle_session_ttl_ms),
        ):
            if not math.isfinite(val) or val < 0.0:
                raise ValueError(f"{field_name} must be finite and >= 0, got {val}")
        if not math.isfinite(self.slru_protected_fraction) or not (0.0 <= self.slru_protected_fraction <= 1.0):
            raise ValueError("slru_protected_fraction must be finite and in [0, 1]")
        if self.schedule_policy not in VALID_SCHEDULE_POLICIES:
            raise ValueError(
                f"Unsupported schedule_policy '{self.schedule_policy}'; expected one of {VALID_SCHEDULE_POLICIES}"
            )
        if self.prefill_priority not in VALID_PREFILL_PRIORITIES:
            raise ValueError(
                f"Unsupported prefill_priority '{self.prefill_priority}'; expected one of {VALID_PREFILL_PRIORITIES}"
            )
        if isinstance(self.policy, str) and self.policy not in VALID_HISIM_POLICIES:
            raise ValueError(f"Unsupported policy '{self.policy}'; expected one of {VALID_HISIM_POLICIES}")

    @property
    def resolved_policy(self) -> HiSimPolicy:
        return self.policy if isinstance(self.policy, HiSimPolicy) else HiSimPolicy(self.policy)

    @property
    def resolved_schedule_policy(self) -> str:
        if self.schedule_policy != "auto":
            return self.schedule_policy
        if self.resolved_policy == HiSimPolicy.SGLANG_RADIX:
            return "lpm"
        return "fcfs"

    @property
    def is_pd_disaggregated(self) -> bool:
        if self.pd_disaggregated is not None:
            return self.pd_disaggregated
        return self.resolved_policy == HiSimPolicy.MOONCAKE_KV

    @property
    def is_proactive_l2_write_through(self) -> bool:
        if self.l2_capacity_blocks <= 0:
            return False
        if self.proactive_l2_write_through is not None:
            return self.proactive_l2_write_through
        return self.resolved_policy == HiSimPolicy.MOONCAKE_KV


@dataclass(frozen=True)
class HiSimRequestOutcome:
    """Per-request detailed timing, tiered cache reuse, fragmentation, and preemption telemetry."""

    request_id: str
    session_id: str
    turn_index: int
    submit_ms: float
    admit_ms: float
    first_token_ms: float
    finish_ms: float
    prompt_tokens: int
    output_tokens: int
    l1_cached_tokens: int
    l2_reloaded_tokens: int
    l3_reloaded_tokens: int
    prefetch_saved_tokens: int
    uncached_prefill_tokens: int
    recomputed_tokens: int
    preempt_count: int
    pcie_wait_ms: float
    nvme_wait_ms: float
    ttft_ms: float
    tpot_ms: float
    e2e_ms: float
    shared_wait_tokens: int = 0  # Joined an in-flight page, not a warm hit.
    itl_ms: float = 0.0  # Exact inter-token decode latency: decode_span / (output_tokens - 1) for >1 output.
    pd_transfer_wait_ms: float = 0.0
    prefix_alignment_waste_tokens: int = 0


@dataclass(frozen=True)
class TierStats:
    """Exact 3-tier memory accounting, fragmentation, and interconnect contention counters."""

    l1_capacity_blocks: int
    l2_capacity_blocks: int
    l3_capacity_blocks: int
    page_size: int
    l1_peak_used_blocks: int
    l1_final_used_blocks: int
    l1_final_free_blocks: int
    l2_peak_used_blocks: int
    l2_final_used_blocks: int
    l3_peak_used_blocks: int
    l3_final_used_blocks: int
    l1_evictions: int
    l2_evictions: int
    l3_evictions: int
    l1_to_l2_offloads: int
    l2_to_l3_offloads: int
    l2_reload_blocks: int
    l3_reload_blocks: int
    prefetch_issued_blocks: int
    prefetch_hit_blocks: int
    prefetch_wasted_blocks: int
    pcie_contention_wait_ms: float
    nvme_contention_wait_ms: float
    preemptions: int
    recomputed_tokens: int
    scheduler_iterations: int
    internal_frag_ratio: float = 0.0
    internal_frag_tokens_mean: float = 0.0
    peak_pinned_ratio: float = 0.0
    prefix_alignment_waste_tokens: int = 0
    proactive_l2_write_through_blocks: int = 0
    pd_transfer_wait_ms: float = 0.0
    native_heap_active: bool = False


@dataclass(frozen=True)
class HiSimMetrics:
    """Aggregate serving latency (P50/P95/P99/P99.9), tiered hit-rate, fairness, and throughput summary."""

    total_requests: int
    total_prompt_tokens: int
    total_output_tokens: int
    l1_cached_tokens: int
    l2_reloaded_tokens: int
    l3_reloaded_tokens: int
    prefetch_saved_tokens: int
    l1_hit_rate: float
    effective_hit_rate: float  # (L1 + L2 + L3) / total_prompt_tokens
    ttft_mean_ms: float
    ttft_p50_ms: float
    ttft_p95_ms: float
    ttft_p99_ms: float
    tpot_mean_ms: float
    tpot_p95_ms: float
    e2e_p95_ms: float
    makespan_ms: float
    throughput_tok_per_s: float
    preemption_rate: float
    ttft_p999_ms: float = 0.0
    tpot_p99_ms: float = 0.0
    tpot_p999_ms: float = 0.0
    e2e_p99_ms: float = 0.0
    e2e_p999_ms: float = 0.0
    fairness_jain_hit_rate: float = 1.0
    min_multiturn_session_hit_rate: float = 0.0
    starved_multiturn_sessions: int = 0
    internal_frag_ratio: float = 0.0


@dataclass(frozen=True)
class HiSimResult:
    """Complete deterministic output of one HiSim-Pro simulation run."""

    policy: str
    config: dict[str, Any]
    metrics: HiSimMetrics
    tier_stats: TierStats
    outcomes: tuple[HiSimRequestOutcome, ...]
    summary_sha256: str


def compute_summary_sha256(
    policy: str,
    metrics: HiSimMetrics,
    tier_stats: TierStats,
    outcomes: Sequence[HiSimRequestOutcome],
) -> str:
    """Deterministic cryptographic digest over summary metrics and per-request outcomes."""
    # Exclude runtime backend toggle `native_heap_active` from digest so native C++20 heap
    # and pure-Python heapq produce bit-identical SHA-256 hashes when trajectories match!
    ts_dict = {
        k: round(v, 9) if isinstance(v, float) else v
        for k, v in asdict(tier_stats).items()
        if k != "native_heap_active"
    }
    payload = {
        "policy": policy,
        "metrics": {k: round(v, 9) if isinstance(v, float) else v for k, v in asdict(metrics).items()},
        "tier_stats": ts_dict,
        "outcomes_digest": [
            (
                o.request_id,
                round(o.submit_ms, 6),
                round(o.first_token_ms, 6),
                round(o.finish_ms, 6),
                o.l1_cached_tokens,
                o.l2_reloaded_tokens,
                o.l3_reloaded_tokens,
                o.prefetch_saved_tokens,
                o.recomputed_tokens,
                o.preempt_count,
                round(o.pd_transfer_wait_ms, 6),
            )
            for o in outcomes
        ],
    }
    blob = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


def load_hisim_trace_jsonl(path: str | Path) -> list[HiSimTraceRecord]:
    """Load and validate a HiSim-Pro / SGLang agentic_trace JSONL file."""
    records: list[HiSimTraceRecord] = []
    with Path(path).open("r", encoding="utf-8") as fh:
        for line_no, raw_line in enumerate(fh, start=1):
            stripped = raw_line.strip()
            if not stripped:
                continue
            try:
                obj = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Malformed JSON at line {line_no}: {exc}") from exc
            if not isinstance(obj, dict):
                raise ValueError(f"Expected JSON object at line {line_no}")
            records.append(HiSimTraceRecord.from_dict(obj))
    return records


def save_hisim_trace_jsonl(records: Sequence[HiSimTraceRecord], path: str | Path) -> None:
    """Write HiSim-Pro trace records deterministically to JSONL."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec.to_dict(), sort_keys=True) + "\n")
