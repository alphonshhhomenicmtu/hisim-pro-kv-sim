"""Deterministic 6-regime agentic workload generator + 10,000-request scale generator.

Canonical Regimes (v0.2.0 preserved bit-for-bit + 2 realistic v0.3.0 industry regimes):
1. `high_concurrency_chat`: Many concurrent multi-turn user chats sharing system
   prompts + Zipfian RAG document reuse + open-loop one-shot queries.
2. `deep_coding_agent`: Long-context SWE/coding sessions (8-10 turns, growing
   diffs/test outputs) with log-normal tool-call think times + autocomplete noise.
3. `branching_subagent_swarm`: Orchestrator sessions build shared codebase
   prefixes and fan out parallel child sub-agents sharing the exact parent radix
   trunk plus shared RAG doc lookups across multiple waves.
4. `bursty_memory_pressure`: Long-context traffic bursts saturating HBM (forcing
   chunked-prefill queueing, dynamic decode preemption/recompute, and L1->L2->L3
   spill/reload contention) mixed with latency-sensitive interactive agents.
5. `mooncake_burst_toolcall` (v0.3.0): Mooncake FAST'25-style heavy-tailed bimodal
   long-document + tool-call agent waves with shared KB prefixes & burst storms.
6. `sharegpt_multiturn_mix` (v0.3.0): ShareGPT-style heterogeneous 2-8 turn
   dialogues interleaved with BurstGPT-style spiky single-turn API traffic.
"""

from __future__ import annotations

import math
import random
from typing import Literal

from src.hisim_pro.schema import HiSimTraceRecord

RegimeName = Literal[
    "high_concurrency_chat",
    "deep_coding_agent",
    "branching_subagent_swarm",
    "bursty_memory_pressure",
    "mooncake_burst_toolcall",
    "sharegpt_multiturn_mix",
]

CORE_REGIMES: tuple[RegimeName, ...] = (
    "high_concurrency_chat",
    "deep_coding_agent",
    "branching_subagent_swarm",
    "bursty_memory_pressure",
)

ALL_REGIMES: tuple[RegimeName, ...] = (
    "high_concurrency_chat",
    "deep_coding_agent",
    "branching_subagent_swarm",
    "bursty_memory_pressure",
    "mooncake_burst_toolcall",
    "sharegpt_multiturn_mix",
)


def _zipf_pick(rng: random.Random, n_items: int, alpha: float = 1.2) -> int:
    weights = [1.0 / ((i + 1) ** alpha) for i in range(n_items)]
    total = sum(weights)
    r = rng.random() * total
    acc = 0.0
    for idx, w in enumerate(weights):
        acc += w
        if r <= acc:
            return idx
    return n_items - 1


def _lognormal_ms(rng: random.Random, median_ms: float, sigma: float, lo: float, hi: float) -> float:
    val = rng.lognormvariate(math.log(max(1.0, median_ms)), sigma)
    return max(lo, min(hi, val))


def generate_high_concurrency_chat(seed: int = 2027) -> list[HiSimTraceRecord]:
    """Regime 1: High-concurrency multi-turn chat + Zipfian RAG reuse + one-shot queries."""
    rng = random.Random(seed)
    records: list[HiSimTraceRecord] = []

    # 36 concurrent multi-turn interactive chat sessions (4-5 turns) with shared templates & RAG docs
    for s_idx in range(36):
        sid = f"chat-{s_idx:03d}"
        sys_id = f"chat-sys-{s_idx % 3}"
        rag_id = f"rag-kb-{_zipf_pick(rng, 10, 1.3):02d}"
        n_turns = rng.randint(4, 5)
        prompt_tok = 256 + 192 + rng.randint(32, 96)
        base_arr = s_idx * 22.0
        prio = 3 if s_idx % 3 == 0 else 2
        for t in range(n_turns):
            out_tok = rng.randint(16, 40)
            wait_ms = _lognormal_ms(rng, 180.0, 0.35, 80.0, 520.0) if t + 1 < n_turns else 0.0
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
                    rag_doc_id=rag_id,
                    rag_doc_tokens=192,
                    priority=prio,
                    session_end=(t + 1 == n_turns),
                    is_closed_loop=True,
                )
            )
            prompt_tok += out_tok + rng.randint(32, 64)

    # 90 high-rate single-turn distractor queries trying to thrash naive LRU
    for d_idx in range(90):
        sid = f"oneshot-chat-{d_idx:03d}"
        use_rag = rng.random() < 0.35
        rag_id = f"rag-kb-{_zipf_pick(rng, 10, 1.3):02d}" if use_rag else None
        records.append(
            HiSimTraceRecord(
                request_id=sid,
                session_id=sid,
                turn_index=0,
                arrival_ms=40.0 + d_idx * 16.0,
                prompt_tokens=rng.randint(256, 448),
                output_tokens=rng.randint(8, 20),
                shared_prefix_id=f"oneshot-sys-{d_idx}" if not use_rag else "chat-sys-0",
                shared_prefix_tokens=128 if use_rag else 0,
                rag_doc_id=rag_id,
                rag_doc_tokens=192 if use_rag else 0,
                priority=1,
                session_end=True,
                is_closed_loop=False,
            )
        )
    return records


def generate_deep_coding_agent(seed: int = 2028) -> list[HiSimTraceRecord]:
    """Regime 2: Deep multi-turn coding agents (8-10 turns, growing context) + background noise."""
    rng = random.Random(seed)
    records: list[HiSimTraceRecord] = []

    for s_idx in range(16):
        sid = f"coder-{s_idx:03d}"
        sys_id = f"swe-tools-v{s_idx % 2}"
        n_turns = rng.randint(8, 10)
        prompt_tok = 384 + rng.randint(64, 160)
        base_arr = s_idx * 40.0
        for t in range(n_turns):
            out_tok = rng.randint(24, 56)
            # Tool execution latency (pytest / compiler / grep): realistic log-normal around 220ms
            wait_ms = _lognormal_ms(rng, 220.0, 0.35, 90.0, 680.0) if t + 1 < n_turns else 0.0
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
                    priority=3,
                    session_end=(t + 1 == n_turns),
                    is_closed_loop=True,
                )
            )
            # Tool diff / traceback appended every turn
            prompt_tok += out_tok + rng.randint(96, 176)

    # 85 single-turn autocomplete / quick-ask distractors
    for d_idx in range(85):
        sid = f"autocomplete-{d_idx:03d}"
        records.append(
            HiSimTraceRecord(
                request_id=sid,
                session_id=sid,
                turn_index=0,
                arrival_ms=80.0 + d_idx * 42.0,
                prompt_tokens=rng.randint(288, 512),
                output_tokens=rng.randint(8, 16),
                shared_prefix_id=f"ac-{d_idx}",
                shared_prefix_tokens=0,
                priority=1,
                session_end=True,
                is_closed_loop=False,
            )
        )
    return records


def generate_branching_subagent_swarm(seed: int = 2029) -> list[HiSimTraceRecord]:
    """Regime 3: Orchestrators build shared repo prefixes and fan out parallel child sub-agents."""
    rng = random.Random(seed)
    records: list[HiSimTraceRecord] = []

    for orch_idx in range(6):
        orch_sid = f"orch-{orch_idx:02d}"
        sys_id = f"swarm-sys-{orch_idx % 2}"
        rag_id = f"repo-index-{orch_idx % 3}"
        orch_arr = orch_idx * 160.0
        # Orchestrator Turn 0 establishes a large shared prefix trunk (system + repo index + plan)
        records.append(
            HiSimTraceRecord(
                request_id=f"{orch_sid}-t0",
                session_id=orch_sid,
                turn_index=0,
                arrival_ms=orch_arr,
                prompt_tokens=1024,
                output_tokens=48,
                tool_wait_ms=420.0,
                shared_prefix_id=sys_id,
                shared_prefix_tokens=256,
                rag_doc_id=rag_id,
                rag_doc_tokens=384,
                priority=4,
                session_end=False,
                is_closed_loop=True,
            )
        )
        # Orchestrator Turn 1 synthesizes child results later
        records.append(
            HiSimTraceRecord(
                request_id=f"{orch_sid}-t1",
                session_id=orch_sid,
                turn_index=1,
                arrival_ms=0.0,
                prompt_tokens=1280,
                output_tokens=48,
                tool_wait_ms=0.0,
                shared_prefix_id=sys_id,
                shared_prefix_tokens=256,
                rag_doc_id=rag_id,
                rag_doc_tokens=384,
                priority=4,
                session_end=True,
                is_closed_loop=True,
            )
        )

        # 5 parallel child sub-agents fork from the orchestrator's 1024-token prefix, each running 3 turns
        for c_idx in range(5):
            child_sid = f"{orch_sid}-sub-{c_idx}"
            child_arr = orch_arr + 55.0 + c_idx * 18.0
            c_prompt = 1024 + rng.randint(64, 128)
            for t in range(3):
                out_tok = rng.randint(16, 36)
                wait_ms = _lognormal_ms(rng, 140.0, 0.30, 60.0, 340.0) if t < 2 else 0.0
                records.append(
                    HiSimTraceRecord(
                        request_id=f"{child_sid}-t{t}",
                        session_id=child_sid,
                        turn_index=t,
                        arrival_ms=child_arr if t == 0 else 0.0,
                        prompt_tokens=c_prompt,
                        output_tokens=out_tok,
                        tool_wait_ms=wait_ms,
                        shared_prefix_id=sys_id,
                        shared_prefix_tokens=256,
                        parent_session_id=orch_sid,
                        parent_shared_tokens=1024,
                        rag_doc_id=rag_id,
                        rag_doc_tokens=384,
                        priority=3,
                        session_end=(t == 2),
                        is_closed_loop=True,
                    )
                )
                c_prompt += out_tok + rng.randint(48, 96)

    # 70 unshared batch extraction noise requests trying to evict shared parent trunks
    for d_idx in range(70):
        sid = f"swarm-noise-{d_idx:03d}"
        records.append(
            HiSimTraceRecord(
                request_id=sid,
                session_id=sid,
                turn_index=0,
                arrival_ms=60.0 + d_idx * 24.0,
                prompt_tokens=rng.randint(320, 640),
                output_tokens=rng.randint(12, 24),
                shared_prefix_id=f"noise-sys-{d_idx}",
                shared_prefix_tokens=0,
                priority=1,
                session_end=True,
                is_closed_loop=False,
            )
        )
    return records


def generate_bursty_memory_pressure(seed: int = 2030) -> list[HiSimTraceRecord]:
    """Regime 4: Heavy long-context bursts saturating HBM + preemption/recompute + L1->L2->L3 pressure."""
    rng = random.Random(seed)
    records: list[HiSimTraceRecord] = []

    # 14 high-priority interactive multi-turn agents running through burst storms
    for s_idx in range(14):
        sid = f"interactive-{s_idx:02d}"
        sys_id = f"agent-core-{s_idx % 2}"
        prompt_tok = 512 + rng.randint(64, 128)
        base_arr = s_idx * 35.0
        for t in range(5):
            out_tok = rng.randint(24, 48)
            wait_ms = _lognormal_ms(rng, 210.0, 0.30, 100.0, 480.0) if t < 4 else 0.0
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
                    shared_prefix_tokens=320,
                    priority=4,
                    session_end=(t == 4),
                    is_closed_loop=True,
                )
            )
            prompt_tok += out_tok + rng.randint(80, 144)

    # 3 heavy simultaneous long-context burst waves (each wave fires 12 long-context batch jobs!)
    for wave_idx, wave_t in enumerate((180.0, 720.0, 1320.0)):
        for b_idx in range(12):
            sid = f"burst-w{wave_idx}-j{b_idx:02d}"
            records.append(
                HiSimTraceRecord(
                    request_id=sid,
                    session_id=sid,
                    turn_index=0,
                    arrival_ms=wave_t + b_idx * 4.0,
                    prompt_tokens=rng.randint(1024, 1792),
                    output_tokens=rng.randint(48, 96),
                    shared_prefix_id=f"burst-uniq-{wave_idx}-{b_idx}",
                    shared_prefix_tokens=0,
                    priority=1,
                    session_end=True,
                    is_closed_loop=False,
                )
            )

    # Background single-turn low-priority tail queries
    for d_idx in range(36):
        sid = f"bg-tail-{d_idx:03d}"
        records.append(
            HiSimTraceRecord(
                request_id=sid,
                session_id=sid,
                turn_index=0,
                arrival_ms=60.0 + d_idx * 48.0,
                prompt_tokens=rng.randint(384, 640),
                output_tokens=rng.randint(12, 24),
                shared_prefix_id=f"bg-{d_idx}",
                shared_prefix_tokens=0,
                priority=1,
                session_end=True,
                is_closed_loop=False,
            )
        )
    return records


def generate_mooncake_burst_toolcall(seed: int = 2031) -> list[HiSimTraceRecord]:
    """Regime 5: Mooncake FAST'25-style heavy-tailed bimodal long-context + tool-call agent bursts."""
    rng = random.Random(seed)
    records: list[HiSimTraceRecord] = []

    # 18 long-document multi-turn tool-calling analysts (5-7 turns, large shared doc prefix + growing tool logs)
    for s_idx in range(18):
        sid = f"mc-agent-{s_idx:02d}"
        sys_id = f"mc-tool-sys-{s_idx % 2}"
        rag_id = f"mc-corpus-{_zipf_pick(rng, 6, 1.25):02d}"
        n_turns = rng.randint(5, 7)
        prompt_tok = 512 + 384 + rng.randint(64, 192)
        base_arr = s_idx * 28.0
        for t in range(n_turns):
            out_tok = rng.randint(20, 52)
            wait_ms = _lognormal_ms(rng, 240.0, 0.35, 110.0, 620.0) if t + 1 < n_turns else 0.0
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
                    rag_doc_tokens=512,
                    priority=3 if s_idx % 2 == 0 else 2,
                    session_end=(t + 1 == n_turns),
                    is_closed_loop=True,
                )
            )
            prompt_tok += out_tok + rng.randint(96, 160)

    # Spiky Mooncake-style prefill-heavy batch ingestion waves (short outputs, long unshared contexts)
    for w_idx, wave_t in enumerate((140.0, 540.0, 960.0, 1420.0)):
        for j in range(14):
            sid = f"mc-ingest-w{w_idx}-{j:02d}"
            records.append(
                HiSimTraceRecord(
                    request_id=sid,
                    session_id=sid,
                    turn_index=0,
                    arrival_ms=wave_t + j * 5.0,
                    prompt_tokens=rng.randint(768, 1408),
                    output_tokens=rng.randint(12, 28),
                    shared_prefix_id=f"mc-uniq-{w_idx}-{j}",
                    shared_prefix_tokens=0,
                    priority=1,
                    session_end=True,
                    is_closed_loop=False,
                )
            )
    return records


def generate_sharegpt_multiturn_mix(seed: int = 2032) -> list[HiSimTraceRecord]:
    """Regime 6: ShareGPT-style heterogeneous 2-8 turn dialogues + BurstGPT-style spiky API arrivals."""
    rng = random.Random(seed)
    records: list[HiSimTraceRecord] = []

    # 30 heterogeneous multi-turn dialogues (varying depth 2..8, varied think times, mixed system prompts)
    for s_idx in range(30):
        sid = f"sgpt-{s_idx:03d}"
        sys_id = f"sgpt-persona-{s_idx % 4}"
        n_turns = 2 + (s_idx % 7)  # 2 to 8 turns
        prompt_tok = 256 + rng.randint(48, 192)
        base_arr = s_idx * 25.0
        for t in range(n_turns):
            out_tok = rng.randint(24, 64)
            wait_ms = _lognormal_ms(rng, 195.0, 0.40, 75.0, 560.0) if t + 1 < n_turns else 0.0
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
                    priority=3 if n_turns >= 6 else 2,
                    session_end=(t + 1 == n_turns),
                    is_closed_loop=True,
                )
            )
            prompt_tok += out_tok + rng.randint(48, 128)

    # BurstGPT-style clustered single-turn API spikes (Gamma/clustered inter-arrivals)
    cur_t = 30.0
    for d_idx in range(96):
        # Burst cluster every 12 requests
        cur_t += 3.0 if (d_idx % 12) < 6 else 28.0
        sid = f"bgpt-api-{d_idx:03d}"
        shared = d_idx % 4 == 0
        records.append(
            HiSimTraceRecord(
                request_id=sid,
                session_id=sid,
                turn_index=0,
                arrival_ms=cur_t,
                prompt_tokens=rng.randint(256, 576),
                output_tokens=rng.randint(12, 36),
                shared_prefix_id="sgpt-persona-0" if shared else f"bgpt-uniq-{d_idx}",
                shared_prefix_tokens=256 if shared else 0,
                priority=1,
                session_end=True,
                is_closed_loop=False,
            )
        )
    return records


def generate_regime_trace(regime: RegimeName, seed: int = 2027) -> list[HiSimTraceRecord]:
    """Generate a deterministic trace for any of the 6 canonical evaluation regimes."""
    if regime == "high_concurrency_chat":
        return generate_high_concurrency_chat(seed=seed)
    if regime == "deep_coding_agent":
        return generate_deep_coding_agent(seed=seed)
    if regime == "branching_subagent_swarm":
        return generate_branching_subagent_swarm(seed=seed)
    if regime == "bursty_memory_pressure":
        return generate_bursty_memory_pressure(seed=seed)
    if regime == "mooncake_burst_toolcall":
        return generate_mooncake_burst_toolcall(seed=seed)
    if regime == "sharegpt_multiturn_mix":
        return generate_sharegpt_multiturn_mix(seed=seed)
    raise ValueError(f"Unknown regime: {regime}")


def generate_scale_trace(num_requests: int = 10_000, seed: int = 2027) -> list[HiSimTraceRecord]:
    """Build a realistic 10,000+ request multi-turn agentic scale trace for <2s throughput verification."""
    rng = random.Random(seed)
    records: list[HiSimTraceRecord] = []
    turns_per_session = 4
    n_sessions = int(num_requests * 0.70) // turns_per_session
    n_oneshot = num_requests - n_sessions * turns_per_session

    for s_idx in range(n_sessions):
        sid = f"sc-s{s_idx:05d}"
        sys_id = f"sc-sys-{s_idx % 4}"
        rag_id = f"sc-rag-{s_idx % 12}"
        prompt_tok = 256 + rng.randint(32, 96)
        base_arr = s_idx * 3.5
        for t in range(turns_per_session):
            out_tok = rng.randint(12, 28)
            wait_ms = 90.0 + (s_idx % 7) * 25.0 if t + 1 < turns_per_session else 0.0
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
                    shared_prefix_tokens=192,
                    rag_doc_id=rag_id,
                    rag_doc_tokens=64,
                    priority=2 if s_idx % 2 == 0 else 3,
                    session_end=(t + 1 == turns_per_session),
                    is_closed_loop=True,
                )
            )
            prompt_tok += out_tok + 48

    for d_idx in range(n_oneshot):
        sid = f"sc-o{d_idx:05d}"
        records.append(
            HiSimTraceRecord(
                request_id=sid,
                session_id=sid,
                turn_index=0,
                arrival_ms=10.0 + d_idx * 2.2,
                prompt_tokens=rng.randint(192, 320),
                output_tokens=rng.randint(8, 16),
                shared_prefix_id=f"sc-u-{d_idx % 64}",
                shared_prefix_tokens=64 if d_idx % 3 == 0 else 0,
                priority=1,
                session_end=True,
                is_closed_loop=False,
            )
        )
    return records
