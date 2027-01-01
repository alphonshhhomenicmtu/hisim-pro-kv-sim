"""Real-trace production workload calibration, prefix-tree profiler & latency/VRAM Pareto frontier sweep.

Supports any trace ingested via `load_agentic_trace_jsonl` (AgentX Weka/SGLang, Mooncake FAST'25,
BurstGPT, ShareGPT, and vLLM/SGLang OpenAI serving logs — strictly stripping observed server fields)
and provides:
  1. `generate_production_agentic_trace`: deterministic ShareGPT/Mooncake-style bursty multi-turn
     tool-call + RAG shared-prefix production trace fixture (JSONL-serializable, zero leakage).
  2. `analyze_prefix_tree_workload`: builds the exact page-aligned prefix tree of any loaded trace
     to quantify prefix branching factor, theoretical infinite-cache reuse ceiling, arrival burstiness
     (CV), multi-turn think-time quantiles, and data-driven L1 KV capacity recommendations.
  3. `run_pareto_frontier_sweep`: automatic latency/VRAM Pareto frontier sweep across
     `(strategy, l1_capacity_blocks, chunk_size, prefill_priority, kv_offload_tier)` comparing:
       - `fcfs_lru`        (classic FCFS + flat LRU)
       - `vllm_default`    (vLLM PagedAttention APC + FCFS)
       - `sarathi_chunked` (Sarathi-Serve stall-free chunked-prefill piggybacking)
       - `hisim_pro_hybrid`(HiSim-Pro Prefix-Aware S3-Radix + LPM + clean-page offload/prefetch)
     computing exact 3D `(l1_vram_gib, ttft_p99_ms, tpot_p99_ms)` and 2D Pareto frontiers plus
     a deterministic SHA-256 sweep receipt.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
import math
from pathlib import Path
import random
from typing import Any, Sequence

from src.hisim_pro.engine import HiSimProEngine, run_hisim_pro
from src.hisim_pro.hardware import (
    GPU_SPECS,
    MODEL_SPECS,
    PRESET_HARDWARE_PROFILES,
    build_hardware_calibrated_config,
)
from src.hisim_pro.schema import (
    HiSimConfig,
    HiSimPolicy,
    HiSimTraceRecord,
    VALID_PREFILL_PRIORITIES,
    save_hisim_trace_jsonl,
)

VALID_OFFLOAD_TIERS: tuple[str, ...] = ("hbm_only", "l1_l2", "l1_l2_l3")
VALID_PARETO_STRATEGIES: tuple[str, ...] = (
    "fcfs_lru",
    "vllm_default",
    "sarathi_chunked",
    "hisim_pro_hybrid",
)


def _pct(sorted_vals: Sequence[float], pct: float) -> float:
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return float(sorted_vals[0])
    rank = (pct / 100.0) * (len(sorted_vals) - 1)
    lo = int(math.floor(rank))
    hi = int(math.ceil(rank))
    frac = rank - lo
    return float(sorted_vals[lo]) * (1.0 - frac) + float(sorted_vals[hi]) * frac


def _zipf_index(rng: random.Random, n_items: int, alpha: float = 1.25) -> int:
    weights = [1.0 / ((i + 1) ** alpha) for i in range(n_items)]
    target = rng.random() * sum(weights)
    acc = 0.0
    for idx, w in enumerate(weights):
        acc += w
        if target <= acc:
            return idx
    return n_items - 1


def _lognormal_clamped(rng: random.Random, median_ms: float, sigma: float, lo: float, hi: float) -> float:
    v = rng.lognormvariate(math.log(max(1.0, median_ms)), sigma)
    return round(max(lo, min(hi, v)), 2)


def generate_production_agentic_trace(seed: int = 202703) -> list[HiSimTraceRecord]:
    """Generate a realistic ShareGPT/Mooncake-style bursty multi-turn tool-call + RAG prefix trace.

    Mixes four authentic production traffic patterns (198 total requests, paced for realistic
    ~0.65 steady-state utilization punctuated by transient >1.5x burst waves):
      1. 18 multi-turn SWE / tool-calling agent sessions (5 turns each = 90 reqs) sharing
         system tool schemas + Zipfian RAG codebase indexes with log-normal tool think times.
      2. 3 branching orchestrator -> 3 sub-agent fanouts (24 reqs) inheriting parent prefix trunks.
      3. 12 ShareGPT-style 3-turn user dialogues (36 reqs) sharing persona prompts.
      4. 4 Mooncake-style clustered prefill-heavy RAG ingestion burst waves (48 reqs) creating
         acute HBM pressure, chunked-prefill contention, and L1/L2/L3 tier spill/reload pressure.
    """
    rng = random.Random(seed)
    records: list[HiSimTraceRecord] = []

    # 1. Multi-turn tool-calling coding agents with shared system prompt + Zipf RAG corpus trunk
    for s_idx in range(18):
        sid = f"prod-tool-{s_idx:02d}"
        sys_id = f"tool-schema-v{s_idx % 2}"
        rag_id = f"rag-repo-{_zipf_index(rng, 5, 1.25):02d}"
        prompt_tok = 384 + 256 + rng.randint(48, 128)
        base_arr = round(s_idx * 260.0, 2)
        prio = 3 if s_idx % 2 == 0 else 2
        for t in range(5):
            out_tok = rng.randint(24, 56)
            wait_ms = _lognormal_clamped(rng, 340.0, 0.30, 180.0, 680.0) if t < 4 else 0.0
            records.append(
                HiSimTraceRecord(
                    request_id=f"{sid}-t{t}",
                    session_id=sid,
                    turn_index=t,
                    arrival_ms=base_arr if t == 0 else 0.0,
                    prompt_tokens=prompt_tok,
                    output_tokens=out_tok,
                    tool_wait_ms=wait_ms,
                    shared_prefix_id=sys_id,
                    shared_prefix_tokens=384,
                    rag_doc_id=rag_id,
                    rag_doc_tokens=256,
                    priority=prio,
                    session_end=(t == 4),
                    is_closed_loop=True,
                )
            )
            prompt_tok += out_tok + rng.randint(80, 144)

    # 2. Orchestrator -> parallel sub-agent prefix-tree branching fanout (24 reqs)
    for o_idx in range(3):
        orch_sid = f"prod-orch-{o_idx:02d}"
        rag_id = f"rag-repo-{o_idx:02d}"
        orch_arr = round(350.0 + o_idx * 1650.0, 2)
        records.append(
            HiSimTraceRecord(
                request_id=f"{orch_sid}-t0",
                session_id=orch_sid,
                turn_index=0,
                arrival_ms=orch_arr,
                prompt_tokens=896,
                output_tokens=40,
                tool_wait_ms=480.0,
                shared_prefix_id="tool-schema-v0",
                shared_prefix_tokens=384,
                rag_doc_id=rag_id,
                rag_doc_tokens=256,
                priority=4,
                session_end=False,
                is_closed_loop=True,
            )
        )
        records.append(
            HiSimTraceRecord(
                request_id=f"{orch_sid}-t1",
                session_id=orch_sid,
                turn_index=1,
                arrival_ms=0.0,
                prompt_tokens=1120,
                output_tokens=40,
                tool_wait_ms=0.0,
                shared_prefix_id="tool-schema-v0",
                shared_prefix_tokens=384,
                rag_doc_id=rag_id,
                rag_doc_tokens=256,
                priority=4,
                session_end=True,
                is_closed_loop=True,
            )
        )
        for c_idx in range(3):
            csid = f"{orch_sid}-sub-{c_idx}"
            c_arr = round(orch_arr + 120.0 + c_idx * 65.0, 2)
            c_prompt = 896 + rng.randint(64, 128)
            for t in range(2):
                out_tok = rng.randint(20, 44)
                wait_ms = _lognormal_clamped(rng, 240.0, 0.25, 140.0, 420.0) if t == 0 else 0.0
                records.append(
                    HiSimTraceRecord(
                        request_id=f"{csid}-t{t}",
                        session_id=csid,
                        turn_index=t,
                        arrival_ms=c_arr if t == 0 else 0.0,
                        prompt_tokens=c_prompt,
                        output_tokens=out_tok,
                        tool_wait_ms=wait_ms,
                        shared_prefix_id="tool-schema-v0",
                        shared_prefix_tokens=384,
                        parent_session_id=orch_sid,
                        parent_shared_tokens=896,
                        rag_doc_id=rag_id,
                        rag_doc_tokens=256,
                        priority=3,
                        session_end=(t == 1),
                        is_closed_loop=True,
                    )
                )
                c_prompt += out_tok + rng.randint(48, 96)

    # 3. ShareGPT-style heterogeneous 3-turn user dialogues (36 reqs)
    for d_idx in range(12):
        sid = f"prod-sgpt-{d_idx:02d}"
        sys_id = f"chat-persona-{d_idx % 3}"
        prompt_tok = 256 + rng.randint(64, 192)
        base_arr = round(120.0 + d_idx * 390.0, 2)
        for t in range(3):
            out_tok = rng.randint(28, 64)
            wait_ms = _lognormal_clamped(rng, 300.0, 0.30, 160.0, 580.0) if t < 2 else 0.0
            records.append(
                HiSimTraceRecord(
                    request_id=f"{sid}-t{t}",
                    session_id=sid,
                    turn_index=t,
                    arrival_ms=base_arr if t == 0 else 0.0,
                    prompt_tokens=prompt_tok,
                    output_tokens=out_tok,
                    tool_wait_ms=wait_ms,
                    shared_prefix_id=sys_id,
                    shared_prefix_tokens=256,
                    priority=2,
                    session_end=(t == 2),
                    is_closed_loop=True,
                )
            )
            prompt_tok += out_tok + rng.randint(48, 112)

    # 4. Mooncake-style bursty long-context prefill storms (48 reqs, clustered inter-arrivals)
    for w_idx, wave_t in enumerate((520.0, 1780.0, 3120.0, 4480.0)):
        for j in range(12):
            sid = f"prod-burst-w{w_idx}-{j:02d}"
            share_rag = (j % 4 == 0)
            rag_id = f"rag-repo-{_zipf_index(rng, 5, 1.25):02d}" if share_rag else None
            records.append(
                HiSimTraceRecord(
                    request_id=sid,
                    session_id=sid,
                    turn_index=0,
                    arrival_ms=round(wave_t + j * 18.0, 2),
                    prompt_tokens=rng.randint(768, 1408),
                    output_tokens=rng.randint(16, 40),
                    shared_prefix_id="tool-schema-v0" if share_rag else f"burst-uniq-{w_idx}-{j}",
                    shared_prefix_tokens=256 if share_rag else 0,
                    rag_doc_id=rag_id,
                    rag_doc_tokens=256 if share_rag else 0,
                    priority=1,
                    session_end=True,
                    is_closed_loop=False,
                )
            )

    return records


def write_production_sample_trace(path: Path, *, seed: int = 202703) -> list[HiSimTraceRecord]:
    """Generate and persist the canonical ShareGPT/Mooncake-style production trace JSONL fixture."""
    records = generate_production_agentic_trace(seed=seed)
    save_hisim_trace_jsonl(records, path)
    return records


@dataclass(frozen=True)
class PrefixTreeWorkloadProfile:
    """Empirical workload & prefix-tree topology calibration extracted from a loaded trace."""

    total_requests: int
    unique_sessions: int
    multiturn_sessions: int
    max_turns_per_session: int
    multiturn_request_share: float
    page_size: int
    prompt_tokens_mean: float
    prompt_tokens_p50: float
    prompt_tokens_p95: float
    prompt_tokens_p99: float
    output_tokens_mean: float
    output_tokens_p50: float
    output_tokens_p95: float
    output_tokens_p99: float
    inter_arrival_mean_ms: float
    burstiness_cv: float
    think_time_p50_ms: float
    think_time_p95_ms: float
    total_prompt_blocks: int
    unique_prefix_blocks: int
    theoretical_max_prefix_reuse_rate: float
    prefix_tree_nodes: int
    prefix_tree_leaves: int
    max_branching_factor: int
    mean_shared_depth_blocks: float
    max_depth_blocks: int
    recommended_l1_blocks_tight: int
    recommended_l1_blocks_balanced: int
    recommended_l1_blocks_ample: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def analyze_prefix_tree_workload(
    records: Sequence[HiSimTraceRecord],
    *,
    page_size: int = 16,
) -> PrefixTreeWorkloadProfile:
    """Build exact page-aligned prefix tree and workload statistics for any trace."""
    if not records:
        raise ValueError("Cannot analyze an empty trace")
    if page_size <= 0:
        raise ValueError("page_size must be > 0")

    # Materialize deterministic block keys identically to HiSimProEngine
    max_prompt = max(r.prompt_tokens for r in records)
    tmp_cap = max(64, (max_prompt // page_size) + 8)
    helper = HiSimProEngine(HiSimConfig(l1_capacity_blocks=tmp_cap, page_size=page_size))
    try:
        # Order deterministically so parent/prior-turn blocks populate cleanly
        ordered = sorted(records, key=lambda r: (r.turn_index, r.arrival_ms, r.request_id))
        tree_children: dict[int, dict[int, int]] = {0: {}}
        node_refcount: dict[int, int] = {}
        node_depth: dict[int, int] = {0: 0}
        next_nid = 1
        total_blocks = 0
        shared_depths: list[int] = []
        max_depth = 0

        for rec in ordered:
            blocks = helper._materialize_prompt_blocks(rec)
            # Update session latest_block_keys so subsequent turns inherit exact prefix continuity
            sess = helper.sessions.get(rec.session_id)
            if sess is not None:
                sess.latest_block_keys = list(helper._generated_suffix_blocks(rec, blocks, rec.output_tokens))

            total_blocks += len(blocks)
            if len(blocks) > max_depth:
                max_depth = len(blocks)
            cur = 0
            req_shared_depth = 0
            for bk in blocks:
                ch = tree_children[cur]
                nxt = ch.get(bk)
                if nxt is None:
                    nxt = next_nid
                    next_nid += 1
                    ch[bk] = nxt
                    tree_children[nxt] = {}
                    node_depth[nxt] = node_depth[cur] + 1
                    node_refcount[nxt] = 1
                else:
                    node_refcount[nxt] += 1
                    req_shared_depth += 1
                cur = nxt
            shared_depths.append(req_shared_depth)
    finally:
        helper.cache.close()

    unique_nodes = next_nid - 1
    leaves = sum(1 for nid in range(1, next_nid) if not tree_children[nid])
    max_branch = max((len(ch) for ch in tree_children.values()), default=0)
    theo_reuse = max(0.0, 1.0 - (unique_nodes / max(1, total_blocks)))
    mean_shared = (sum(shared_depths) / len(shared_depths)) if shared_depths else 0.0

    # Session and turn structure
    by_sess: dict[str, list[HiSimTraceRecord]] = {}
    for r in records:
        by_sess.setdefault(r.session_id, []).append(r)
    mt_sessions = sum(1 for turns in by_sess.values() if len(turns) >= 2)
    mt_reqs = sum(len(turns) for turns in by_sess.values() if len(turns) >= 2)
    max_turns = max(len(turns) for turns in by_sess.values())

    prompts = sorted(float(r.prompt_tokens) for r in records)
    outputs = sorted(float(r.output_tokens) for r in records)
    thinks = sorted(float(r.tool_wait_ms) for r in records if r.tool_wait_ms > 0.0)

    # Inter-arrival burstiness across root/open-loop arrivals
    arrivals = sorted(r.arrival_ms for r in records if (r.turn_index == 0 or not r.is_closed_loop))
    gaps = [arrivals[i] - arrivals[i - 1] for i in range(1, len(arrivals))]
    if gaps:
        ia_mean = sum(gaps) / len(gaps)
        ia_var = sum((g - ia_mean) ** 2 for g in gaps) / len(gaps)
        burst_cv = (math.sqrt(ia_var) / ia_mean) if ia_mean > 1e-9 else 0.0
    else:
        ia_mean = 0.0
        burst_cv = 0.0

    # Data-driven L1 capacity recommendations (always >= largest single request + decode headroom)
    min_feasible = max(64, max_depth + 16)
    rec_tight = max(min_feasible, int(round(unique_nodes * 0.085)))
    rec_bal = max(rec_tight + 64, int(round(unique_nodes * 0.12)))
    rec_ample = max(rec_bal + 64, int(round(unique_nodes * 0.16)))

    return PrefixTreeWorkloadProfile(
        total_requests=len(records),
        unique_sessions=len(by_sess),
        multiturn_sessions=mt_sessions,
        max_turns_per_session=max_turns,
        multiturn_request_share=round(mt_reqs / len(records), 4),
        page_size=page_size,
        prompt_tokens_mean=round(sum(prompts) / len(prompts), 2),
        prompt_tokens_p50=round(_pct(prompts, 50.0), 2),
        prompt_tokens_p95=round(_pct(prompts, 95.0), 2),
        prompt_tokens_p99=round(_pct(prompts, 99.0), 2),
        output_tokens_mean=round(sum(outputs) / len(outputs), 2),
        output_tokens_p50=round(_pct(outputs, 50.0), 2),
        output_tokens_p95=round(_pct(outputs, 95.0), 2),
        output_tokens_p99=round(_pct(outputs, 99.0), 2),
        inter_arrival_mean_ms=round(ia_mean, 3),
        burstiness_cv=round(burst_cv, 4),
        think_time_p50_ms=round(_pct(thinks, 50.0), 2),
        think_time_p95_ms=round(_pct(thinks, 95.0), 2),
        total_prompt_blocks=total_blocks,
        unique_prefix_blocks=unique_nodes,
        theoretical_max_prefix_reuse_rate=round(theo_reuse, 6),
        prefix_tree_nodes=unique_nodes,
        prefix_tree_leaves=leaves,
        max_branching_factor=max_branch,
        mean_shared_depth_blocks=round(mean_shared, 3),
        max_depth_blocks=max_depth,
        recommended_l1_blocks_tight=rec_tight,
        recommended_l1_blocks_balanced=rec_bal,
        recommended_l1_blocks_ample=rec_ample,
    )


@dataclass(frozen=True)
class ParetoPoint:
    """Single evaluated point in the Latency / VRAM / Throughput Pareto frontier sweep."""

    strategy: str
    policy: str
    schedule_policy: str
    l1_capacity_blocks: int
    l2_capacity_blocks: int
    l3_capacity_blocks: int
    l1_vram_gib: float
    chunk_size: int
    prefill_priority: str
    kv_offload_tier: str
    enable_prefetch: bool
    l1_hit_rate: float
    effective_hit_rate: float
    ttft_mean_ms: float
    ttft_p95_ms: float
    ttft_p99_ms: float
    ttft_p999_ms: float
    tpot_mean_ms: float
    tpot_p99_ms: float
    e2e_p99_ms: float
    throughput_tok_per_s: float
    fairness_jain: float
    preemptions: int
    recomputed_tokens: int
    summary_sha256: str
    pareto_optimal_3d: bool = False  # Non-dominated on (l1_vram_gib, ttft_p99_ms, tpot_p99_ms)
    pareto_optimal_vram_ttft: bool = False  # Non-dominated on (l1_vram_gib, ttft_p99_ms)
    pareto_optimal_ttft_tpot: bool = False  # Non-dominated on (ttft_p99_ms, tpot_p99_ms)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _mark_pareto_flags(points: list[ParetoPoint]) -> list[ParetoPoint]:
    """Compute exact non-dominated Pareto frontiers in O(N^2) with deterministic float rounding."""
    n = len(points)
    opt_3d = [True] * n
    opt_vt = [True] * n
    opt_tt = [True] * n

    obj_3d = [(round(p.l1_vram_gib, 6), round(p.ttft_p99_ms, 4), round(p.tpot_p99_ms, 4)) for p in points]
    obj_vt = [(round(p.l1_vram_gib, 6), round(p.ttft_p99_ms, 4)) for p in points]
    obj_tt = [(round(p.ttft_p99_ms, 4), round(p.tpot_p99_ms, 4)) for p in points]

    for i in range(n):
        a3 = obj_3d[i]
        av = obj_vt[i]
        at = obj_tt[i]
        for j in range(n):
            if i == j:
                continue
            b3 = obj_3d[j]
            if b3[0] <= a3[0] and b3[1] <= a3[1] and b3[2] <= a3[2] and b3 != a3:
                opt_3d[i] = False
            bv = obj_vt[j]
            if bv[0] <= av[0] and bv[1] <= av[1] and bv != av:
                opt_vt[i] = False
            bt = obj_tt[j]
            if bt[0] <= at[0] and bt[1] <= at[1] and bt != at:
                opt_tt[i] = False

    out: list[ParetoPoint] = []
    for idx, p in enumerate(points):
        d = asdict(p)
        d["pareto_optimal_3d"] = opt_3d[idx]
        d["pareto_optimal_vram_ttft"] = opt_vt[idx]
        d["pareto_optimal_ttft_tpot"] = opt_tt[idx]
        out.append(ParetoPoint(**d))
    return out


def _resolve_strategy_params(
    strategy: str,
    prefill_priority: str,
    kv_offload_tier: str,
) -> tuple[HiSimPolicy, str, str, bool]:
    """Map high-level serving archetype to exact (policy, schedule_policy, prefill_priority, enable_prefetch).

    Note: `hisim_pro_hybrid` uses starvation-free FCFS admission paired with prefix-aware S3-Radix
    eviction, clean-page L2/L3 offload, and strictly-causal deadline prefetch so long-context bursts
    never experience LPM head-of-line tail starvation.
    """
    if strategy == "fcfs_lru":
        return HiSimPolicy.LRU, "fcfs", prefill_priority, False
    if strategy == "vllm_default":
        return HiSimPolicy.VLLM_APC, "fcfs", prefill_priority, False
    if strategy == "sarathi_chunked":
        return HiSimPolicy.VLLM_APC, "fcfs", "sarathi_hybrid", False
    if strategy == "hisim_pro_hybrid":
        return HiSimPolicy.S3_RADIX, "fcfs", prefill_priority, (kv_offload_tier != "hbm_only")
    raise ValueError(f"Unsupported strategy '{strategy}'; valid: {VALID_PARETO_STRATEGIES}")


def _tier_capacities(l1_cap: int, tier: str) -> tuple[int, int]:
    if tier == "hbm_only":
        return 0, 0
    if tier == "l1_l2":
        return int(round(l1_cap * 1.5)), 0
    if tier == "l1_l2_l3":
        return int(round(l1_cap * 1.5)), int(round(l1_cap * 3.5))
    raise ValueError(f"Unsupported kv_offload_tier '{tier}'; valid: {VALID_OFFLOAD_TIERS}")


@dataclass(frozen=True)
class ParetoSweepReport:
    """Complete workload calibration + multi-axis latency/VRAM Pareto frontier report."""

    schema_version: str
    hw_profile: str
    kv_bytes_per_block: int
    workload_profile: PrefixTreeWorkloadProfile
    sweep_axes: dict[str, Any]
    points: tuple[ParetoPoint, ...]
    strategy_summary: dict[str, dict[str, Any]]
    head_to_head_tight_vram: dict[str, Any]
    sweep_sha256: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "hw_profile": self.hw_profile,
            "kv_bytes_per_block": self.kv_bytes_per_block,
            "workload_profile": self.workload_profile.to_dict(),
            "sweep_axes": self.sweep_axes,
            "points": [p.to_dict() for p in self.points],
            "pareto_frontier_3d": [p.to_dict() for p in self.points if p.pareto_optimal_3d],
            "pareto_frontier_vram_ttft": [p.to_dict() for p in self.points if p.pareto_optimal_vram_ttft],
            "pareto_frontier_ttft_tpot": [p.to_dict() for p in self.points if p.pareto_optimal_ttft_tpot],
            "strategy_summary": self.strategy_summary,
            "head_to_head_tight_vram": self.head_to_head_tight_vram,
            "sweep_sha256": self.sweep_sha256,
        }


def run_pareto_frontier_sweep(
    records: Sequence[HiSimTraceRecord],
    *,
    hw_profile: str = "h100_qwen7b",
    page_size: int = 16,
    l1_caps: Sequence[int] | None = None,
    chunk_sizes: Sequence[int] = (256, 512, 2048),
    prefill_priorities: Sequence[str] = ("prefill_first", "decode_first", "sarathi_hybrid"),
    offload_tiers: Sequence[str] = ("hbm_only", "l1_l2", "l1_l2_l3"),
    strategies: Sequence[str] = VALID_PARETO_STRATEGIES,
    max_running_requests: int = 24,
    use_native_heap: bool = False,
) -> ParetoSweepReport:
    """Execute a calibrated Latency / VRAM Pareto sweep across serving strategies & scheduling knobs."""
    if not records:
        raise ValueError("records must be non-empty")
    if hw_profile not in PRESET_HARDWARE_PROFILES:
        raise ValueError(f"Unknown hw_profile '{hw_profile}'; valid: {sorted(PRESET_HARDWARE_PROFILES)}")
    for st in strategies:
        if st not in VALID_PARETO_STRATEGIES:
            raise ValueError(f"Unknown strategy '{st}'; valid: {VALID_PARETO_STRATEGIES}")
    for pp in prefill_priorities:
        if pp not in VALID_PREFILL_PRIORITIES:
            raise ValueError(f"Unknown prefill_priority '{pp}'; valid: {VALID_PREFILL_PRIORITIES}")
    for tr in offload_tiers:
        if tr not in VALID_OFFLOAD_TIERS:
            raise ValueError(f"Unknown kv_offload_tier '{tr}'; valid: {VALID_OFFLOAD_TIERS}")
    if not chunk_sizes or any(c <= 0 for c in chunk_sizes):
        raise ValueError("chunk_sizes must contain positive integers")

    profile = analyze_prefix_tree_workload(records, page_size=page_size)
    gpu_name, model_name = PRESET_HARDWARE_PROFILES[hw_profile]
    model_spec = MODEL_SPECS[model_name]
    gpu_spec = GPU_SPECS[gpu_name]
    kv_bpb = model_spec.kv_bytes_per_token * page_size

    caps_resolved = (
        tuple(int(c) for c in l1_caps)
        if l1_caps is not None and len(l1_caps) > 0
        else (
            profile.recommended_l1_blocks_tight,
            profile.recommended_l1_blocks_balanced,
            profile.recommended_l1_blocks_ample,
        )
    )
    min_req_blocks = profile.max_depth_blocks + 2
    for cap in caps_resolved:
        if cap < min_req_blocks:
            raise ValueError(
                f"l1_cap={cap} is smaller than maximum request depth + headroom ({min_req_blocks})"
            )

    raw_points: list[ParetoPoint] = []
    seen_configs: set[tuple[Any, ...]] = set()

    for strategy in strategies:
        # Sarathi-Chunked always uses sarathi_hybrid piggybacking; avoid duplicate identical cells
        eff_prios = ("sarathi_hybrid",) if strategy == "sarathi_chunked" else tuple(prefill_priorities)
        for l1_cap in caps_resolved:
            l1_vram_gib = round((l1_cap * kv_bpb) / float(1024**3), 6)
            for tier in offload_tiers:
                l2_cap, l3_cap = _tier_capacities(l1_cap, tier)
                for chunk_sz in chunk_sizes:
                    for pp in eff_prios:
                        pol, sched_pol, resolved_pp, en_pref = _resolve_strategy_params(strategy, pp, tier)
                        dedup_key = (strategy, l1_cap, l2_cap, l3_cap, chunk_sz, resolved_pp, tier)
                        if dedup_key in seen_configs:
                            continue
                        seen_configs.add(dedup_key)

                        hw_cfg, _ = build_hardware_calibrated_config(
                            gpu_name,
                            model_name,
                            policy=pol,
                            page_size=page_size,
                            l1_capacity_override=l1_cap,
                            enable_prefetch=en_pref,
                            max_running_requests=max_running_requests,
                            schedule_policy=sched_pol,
                        )
                        max_tok_step = max(2048, int(chunk_sz))
                        cfg = HiSimConfig(
                            l1_capacity_blocks=l1_cap,
                            l2_capacity_blocks=l2_cap,
                            l3_capacity_blocks=l3_cap,
                            page_size=page_size,
                            policy=pol,
                            max_running_requests=max_running_requests,
                            chunked_prefill_size=int(chunk_sz),
                            max_tokens_per_step=max_tok_step,
                            step_base_ms=hw_cfg.step_base_ms,
                            prefill_tokens_per_ms=hw_cfg.prefill_tokens_per_ms,
                            decode_tokens_per_ms=hw_cfg.decode_tokens_per_ms,
                            kv_read_blocks_per_ms=hw_cfg.kv_read_blocks_per_ms,
                            pcie_bw_tokens_per_ms=hw_cfg.pcie_bw_tokens_per_ms,
                            pcie_base_latency_ms=hw_cfg.pcie_base_latency_ms,
                            nvme_bw_tokens_per_ms=hw_cfg.nvme_bw_tokens_per_ms,
                            nvme_base_latency_ms=hw_cfg.nvme_base_latency_ms,
                            pd_transfer_bw_tokens_per_ms=hw_cfg.pd_transfer_bw_tokens_per_ms,
                            enable_prefetch=en_pref,
                            schedule_policy=sched_pol,
                            prefill_priority=resolved_pp,
                            use_native_heap=use_native_heap,
                        )
                        res = run_hisim_pro(records, cfg)
                        m, ts = res.metrics, res.tier_stats
                        raw_points.append(
                            ParetoPoint(
                                strategy=strategy,
                                policy=pol.value,
                                schedule_policy=cfg.resolved_schedule_policy,
                                l1_capacity_blocks=l1_cap,
                                l2_capacity_blocks=l2_cap,
                                l3_capacity_blocks=l3_cap,
                                l1_vram_gib=l1_vram_gib,
                                chunk_size=int(chunk_sz),
                                prefill_priority=resolved_pp,
                                kv_offload_tier=tier,
                                enable_prefetch=en_pref,
                                l1_hit_rate=round(m.l1_hit_rate, 6),
                                effective_hit_rate=round(m.effective_hit_rate, 6),
                                ttft_mean_ms=round(m.ttft_mean_ms, 3),
                                ttft_p95_ms=round(m.ttft_p95_ms, 3),
                                ttft_p99_ms=round(m.ttft_p99_ms, 3),
                                ttft_p999_ms=round(m.ttft_p999_ms, 3),
                                tpot_mean_ms=round(m.tpot_mean_ms, 3),
                                tpot_p99_ms=round(m.tpot_p99_ms, 3),
                                e2e_p99_ms=round(m.e2e_p99_ms, 3),
                                throughput_tok_per_s=round(m.throughput_tok_per_s, 2),
                                fairness_jain=round(m.fairness_jain_hit_rate, 4),
                                preemptions=ts.preemptions,
                                recomputed_tokens=ts.recomputed_tokens,
                                summary_sha256=res.summary_sha256,
                            )
                        )

    points = _mark_pareto_flags(raw_points)

    # Aggregate per-strategy summary
    strategy_summary: dict[str, dict[str, Any]] = {}
    for strategy in strategies:
        s_pts = [p for p in points if p.strategy == strategy]
        if not s_pts:
            continue
        best_ttft_p99 = min(s_pts, key=lambda p: (p.ttft_p99_ms, p.tpot_p99_ms, p.l1_vram_gib))
        best_tpot_p99 = min(s_pts, key=lambda p: (p.tpot_p99_ms, p.ttft_p99_ms, p.l1_vram_gib))
        best_l1_hit = max(s_pts, key=lambda p: (p.l1_hit_rate, p.effective_hit_rate, -p.ttft_p99_ms))
        strategy_summary[strategy] = {
            "evaluated_points": len(s_pts),
            "pareto_3d_count": sum(1 for p in s_pts if p.pareto_optimal_3d),
            "pareto_vram_ttft_count": sum(1 for p in s_pts if p.pareto_optimal_vram_ttft),
            "pareto_ttft_tpot_count": sum(1 for p in s_pts if p.pareto_optimal_ttft_tpot),
            "best_ttft_p99_ms": best_ttft_p99.ttft_p99_ms,
            "best_ttft_mean_ms": min(p.ttft_mean_ms for p in s_pts),
            "best_tpot_p99_ms": best_tpot_p99.tpot_p99_ms,
            "best_l1_hit_rate": best_l1_hit.l1_hit_rate,
            "best_effective_hit_rate": max(p.effective_hit_rate for p in s_pts),
            "min_preemptions": min(p.preemptions for p in s_pts),
            "best_ttft_p99_config": {
                "l1_capacity_blocks": best_ttft_p99.l1_capacity_blocks,
                "chunk_size": best_ttft_p99.chunk_size,
                "prefill_priority": best_ttft_p99.prefill_priority,
                "kv_offload_tier": best_ttft_p99.kv_offload_tier,
            },
        }

    # Head-to-head comparison at matched tightest L1 VRAM cap (apples-to-apples AND canonical deployment)
    tight_cap = min(caps_resolved)
    tight_h2h: dict[str, Any] = {
        "l1_capacity_blocks": tight_cap,
        "l1_vram_gib": round((tight_cap * kv_bpb) / float(1024**3), 6),
        "gpu": gpu_spec.name,
        "model": model_spec.name,
        "by_strategy": {},
        "canonical_deployments": {},
        "hisim_pro_deltas": {},
        "hisim_pro_vs_canonical_hbm_deltas": {},
    }
    for strategy in strategies:
        cands = [p for p in points if p.strategy == strategy and p.l1_capacity_blocks == tight_cap]
        if not cands:
            continue
        best = min(cands, key=lambda p: (p.ttft_p99_ms, p.tpot_p99_ms, -p.l1_hit_rate))
        tight_h2h["by_strategy"][strategy] = {
            "l1_hit_rate": best.l1_hit_rate,
            "effective_hit_rate": best.effective_hit_rate,
            "ttft_mean_ms": best.ttft_mean_ms,
            "ttft_p99_ms": best.ttft_p99_ms,
            "tpot_p99_ms": best.tpot_p99_ms,
            "fairness_jain": best.fairness_jain,
            "preemptions": best.preemptions,
            "chunk_size": best.chunk_size,
            "prefill_priority": best.prefill_priority,
            "kv_offload_tier": best.kv_offload_tier,
            "pareto_optimal_3d": best.pareto_optimal_3d,
        }
        # Canonical deployment per serving system: HBM-only baselines vs HiSim-Pro 3-tier hybrid
        if strategy in ("fcfs_lru", "vllm_default"):
            canon_cands = [p for p in cands if p.kv_offload_tier == "hbm_only" and p.prefill_priority == "prefill_first"]
        elif strategy == "sarathi_chunked":
            canon_cands = [p for p in cands if p.kv_offload_tier == "hbm_only"]
        else:
            canon_cands = [p for p in cands if p.kv_offload_tier == "l1_l2_l3"] or cands
        if canon_cands:
            c_best = min(canon_cands, key=lambda p: (p.ttft_p99_ms, p.tpot_p99_ms, -p.l1_hit_rate))
            tight_h2h["canonical_deployments"][strategy] = {
                "l1_hit_rate": c_best.l1_hit_rate,
                "effective_hit_rate": c_best.effective_hit_rate,
                "ttft_mean_ms": c_best.ttft_mean_ms,
                "ttft_p99_ms": c_best.ttft_p99_ms,
                "tpot_p99_ms": c_best.tpot_p99_ms,
                "fairness_jain": c_best.fairness_jain,
                "preemptions": c_best.preemptions,
                "chunk_size": c_best.chunk_size,
                "prefill_priority": c_best.prefill_priority,
                "kv_offload_tier": c_best.kv_offload_tier,
                "pareto_optimal_3d": c_best.pareto_optimal_3d,
            }
    if "hisim_pro_hybrid" in tight_h2h["by_strategy"]:
        hp = tight_h2h["by_strategy"]["hisim_pro_hybrid"]
        for base_name in ("fcfs_lru", "vllm_default", "sarathi_chunked"):
            if base_name in tight_h2h["by_strategy"]:
                bp = tight_h2h["by_strategy"][base_name]
                tight_h2h["hisim_pro_deltas"][f"vs_{base_name}"] = {
                    "l1_hit_pp": round((hp["l1_hit_rate"] - bp["l1_hit_rate"]) * 100.0, 2),
                    "effective_hit_pp": round((hp["effective_hit_rate"] - bp["effective_hit_rate"]) * 100.0, 2),
                    "ttft_mean_reduction_pct": round(
                        (bp["ttft_mean_ms"] - hp["ttft_mean_ms"]) / max(1e-9, bp["ttft_mean_ms"]) * 100.0, 2
                    ),
                    "ttft_p99_reduction_pct": round(
                        (bp["ttft_p99_ms"] - hp["ttft_p99_ms"]) / max(1e-9, bp["ttft_p99_ms"]) * 100.0, 2
                    ),
                    "tpot_p99_reduction_pct": round(
                        (bp["tpot_p99_ms"] - hp["tpot_p99_ms"]) / max(1e-9, bp["tpot_p99_ms"]) * 100.0, 2
                    ),
                }
    if "hisim_pro_hybrid" in tight_h2h["canonical_deployments"]:
        hp_c = tight_h2h["canonical_deployments"]["hisim_pro_hybrid"]
        for base_name in ("fcfs_lru", "vllm_default", "sarathi_chunked"):
            if base_name in tight_h2h["canonical_deployments"]:
                bp_c = tight_h2h["canonical_deployments"][base_name]
                tight_h2h["hisim_pro_vs_canonical_hbm_deltas"][f"vs_{base_name}_hbm"] = {
                    "l1_hit_pp": round((hp_c["l1_hit_rate"] - bp_c["l1_hit_rate"]) * 100.0, 2),
                    "effective_hit_pp": round((hp_c["effective_hit_rate"] - bp_c["effective_hit_rate"]) * 100.0, 2),
                    "ttft_mean_reduction_pct": round(
                        (bp_c["ttft_mean_ms"] - hp_c["ttft_mean_ms"]) / max(1e-9, bp_c["ttft_mean_ms"]) * 100.0, 2
                    ),
                    "ttft_p99_reduction_pct": round(
                        (bp_c["ttft_p99_ms"] - hp_c["ttft_p99_ms"]) / max(1e-9, bp_c["ttft_p99_ms"]) * 100.0, 2
                    ),
                    "tpot_p99_reduction_pct": round(
                        (bp_c["tpot_p99_ms"] - hp_c["tpot_p99_ms"]) / max(1e-9, bp_c["tpot_p99_ms"]) * 100.0, 2
                    ),
                }

    sweep_axes = {
        "l1_caps": list(caps_resolved),
        "chunk_sizes": [int(c) for c in chunk_sizes],
        "prefill_priorities": list(prefill_priorities),
        "offload_tiers": list(offload_tiers),
        "strategies": list(strategies),
        "max_running_requests": max_running_requests,
        "use_native_heap": use_native_heap,
    }
    digest_blob = json.dumps(
        {
            "hw_profile": hw_profile,
            "workload_profile": profile.to_dict(),
            "points": [
                (
                    p.strategy,
                    p.l1_capacity_blocks,
                    p.chunk_size,
                    p.prefill_priority,
                    p.kv_offload_tier,
                    p.summary_sha256,
                )
                for p in points
            ],
        },
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    sweep_sha256 = hashlib.sha256(digest_blob).hexdigest()

    return ParetoSweepReport(
        schema_version="hisim-pro-pareto-v1",
        hw_profile=hw_profile,
        kv_bytes_per_block=kv_bpb,
        workload_profile=profile,
        sweep_axes=sweep_axes,
        points=tuple(points),
        strategy_summary=strategy_summary,
        head_to_head_tight_vram=tight_h2h,
        sweep_sha256=sweep_sha256,
    )
