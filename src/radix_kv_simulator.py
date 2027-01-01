"""Deterministic pure-CPU radix-tree KV-cache & continuous-batching simulator.

Designed for ModelScope AIHT2027 Track 3.2 (SGLang agentic workload trace replay
and offline CPU KV-cache policy benchmarking) with strict block conservation,
request pinning during prefill/decode, closed-loop multi-turn dependencies, and
optional L3 host-DRAM session-aware prefetch modeling.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
import hashlib
import heapq
import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence


class EvictionPolicy(str, Enum):
    """Supported KV-cache eviction policies."""

    LRU = "lru"
    LFU = "lfu"
    SLRU = "slru"
    TLRU = "tlru"
    PRIORITY = "priority"
    SESSION_AWARE = "session_aware"


VALID_POLICIES: tuple[str, ...] = tuple(p.value for p in EvictionPolicy)


@dataclass(frozen=True)
class AgentTraceRecord:
    """Single turn or standalone request in a multi-turn agentic serving trace."""

    request_id: str
    session_id: str
    turn_index: int
    arrival_ms: float
    prompt_tokens: int
    output_tokens: int
    tool_wait_ms: float = 0.0
    shared_prefix_id: str = "default"
    shared_prefix_tokens: int = 0
    priority: int = 1
    session_end: bool = False
    is_closed_loop: bool = True
    token_ids: tuple[int, ...] | None = None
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
        if self.shared_prefix_tokens < 0:
            raise ValueError("shared_prefix_tokens must be >= 0")
        if self.output_token_ids is not None and len(self.output_token_ids) != self.output_tokens:
            raise ValueError("output_token_ids length must equal output_tokens")
        if self.token_ids is not None and len(self.token_ids) != self.prompt_tokens:
            raise ValueError(
                f"len(token_ids)={len(self.token_ids)} != prompt_tokens={self.prompt_tokens}"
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
        if self.token_ids is not None:
            payload["token_ids"] = list(self.token_ids)
        if self.output_token_ids is not None:
            payload["output_token_ids"] = list(self.output_token_ids)
        return payload

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "AgentTraceRecord":
        raw_tokens = raw.get("token_ids")
        output_ids = raw.get("output_token_ids")
        token_tuple = tuple(int(x) for x in raw_tokens) if raw_tokens is not None else None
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
            priority=int(raw.get("priority", 1)),
            session_end=bool(raw.get("session_end", False)),
            is_closed_loop=bool(raw.get("is_closed_loop", True)),
            token_ids=token_tuple,
        )


@dataclass(frozen=True)
class SimulationConfig:
    """Hardware, cache capacity, eviction policy, and serving-engine parameters."""

    capacity_blocks: int
    page_size: int = 16
    policy: EvictionPolicy | str = EvictionPolicy.LRU
    max_batch_size: int = 8
    prefill_base_ms: float = 4.0
    prefill_tokens_per_ms: float = 36.0
    decode_ms_per_token: float = 12.0
    batch_decode_contention: float = 0.08
    slru_protected_fraction: float = 0.5
    tlru_ttl_ms: float = 600.0
    l3_capacity_blocks: int = 0
    enable_session_prefetch: bool = False
    l3_reload_tokens_per_ms: float = 160.0
    l3_prefetch_lead_ms: float = 60.0

    def __post_init__(self) -> None:
        if self.capacity_blocks <= 0:
            raise ValueError("capacity_blocks must be > 0")
        if self.page_size <= 0:
            raise ValueError("page_size must be > 0")
        if self.max_batch_size <= 0:
            raise ValueError("max_batch_size must be > 0")
        if self.prefill_tokens_per_ms <= 0.0 or self.decode_ms_per_token <= 0.0:
            raise ValueError("token throughput parameters must be > 0")
        if not 0.0 <= self.slru_protected_fraction <= 1.0:
            raise ValueError("slru_protected_fraction must be in [0, 1]")
        if self.tlru_ttl_ms < 0.0 or self.l3_capacity_blocks < 0:
            raise ValueError("tlru_ttl_ms and l3_capacity_blocks must be >= 0")
        if self.l3_reload_tokens_per_ms <= 0.0 or self.l3_prefetch_lead_ms < 0.0:
            raise ValueError("l3 reload/prefetch settings must be valid positive values")
        if isinstance(self.policy, str) and self.policy not in VALID_POLICIES:
            raise ValueError(f"Unsupported policy '{self.policy}'; expected one of {VALID_POLICIES}")

    @property
    def resolved_policy(self) -> EvictionPolicy:
        return self.policy if isinstance(self.policy, EvictionPolicy) else EvictionPolicy(self.policy)


@dataclass(frozen=True)
class RequestOutcome:
    """Per-request timing, prefix reuse, and admission record."""

    request_id: str
    session_id: str
    turn_index: int
    submit_ms: float
    start_ms: float
    first_token_ms: float
    finish_ms: float
    prompt_tokens: int
    output_tokens: int
    prefix_cached_tokens: int
    l3_reloaded_tokens: int
    l3_prefetch_saved_tokens: int
    uncached_prefill_tokens: int
    ttft_ms: float
    tpot_ms: float
    shared_wait_tokens: int = 0  # Joined an in-flight page, not a warm hit.


@dataclass(frozen=True)
class CachePoolStats:
    """Exact HBM + optional L3 cache accounting counters."""

    capacity_blocks: int
    page_size: int
    peak_used_blocks: int
    final_used_blocks: int
    final_free_blocks: int
    evictions: int
    l3_spills: int
    l3_reload_hits: int
    l3_prefetch_hits: int
    l3_prefetch_ops: int


@dataclass(frozen=True)
class LatencyMetrics:
    """Aggregate prefix-cache efficiency and serving latency summary."""

    total_requests: int
    total_prompt_tokens: int
    total_output_tokens: int
    prefix_cached_tokens: int
    prefix_hit_rate: float
    l3_reloaded_tokens: int
    l3_prefetch_saved_tokens: int
    ttft_mean_ms: float
    ttft_p50_ms: float
    ttft_p95_ms: float
    tpot_mean_ms: float
    makespan_ms: float
    throughput_tok_per_s: float


@dataclass(frozen=True)
class SimulationResult:
    """Full deterministic output of one simulation run."""

    policy: str
    config: dict[str, Any]
    metrics: LatencyMetrics
    cache_stats: CachePoolStats
    outcomes: tuple[RequestOutcome, ...]


@dataclass
class _RadixNode:
    """Single page-aligned KV cache block node inside the radix prefix tree."""

    node_id: int
    block_key: tuple[int, ...]
    full_prefix_hash: str
    depth: int
    parent: "_RadixNode | None"
    children: dict[tuple[int, ...], "_RadixNode"] = field(default_factory=dict)
    lock_ref: int = 0
    last_access_ms: float = 0.0
    insert_seq: int = 0
    access_count: int = 1
    slru_protected: bool = False
    owner_session_id: str = ""
    owner_priority: int = 1
    session_refs: set[str] = field(default_factory=set)
    ready_at_ms: float = 0.0  # Residency reserves capacity; readiness gates consumption.
    prefetched: bool = False


@dataclass
class _SessionState:
    """Mutable live status of a multi-turn agentic session."""

    session_id: str
    status: str = "IDLE"  # ACTIVE_IN_ENGINE | WAITING_FOR_TOOL | COMPLETED | IDLE
    last_turn_index: int = -1
    expected_resume_ms: float = math.inf
    last_finish_ms: float = 0.0
    estimated_wait_ms: float = 220.0
    generated_token_stream: list[int] = field(default_factory=list)


@dataclass
class _ActiveRequest:
    """State of a request admitted to the continuous-batching GPU engine."""

    record: AgentTraceRecord
    prompt_tokens_seq: tuple[int, ...]
    submit_ms: float
    start_ms: float
    first_token_ms: float
    pinned_nodes: list[_RadixNode]
    private_tail_blocks: int
    remaining_output: float
    prefill_done: bool = False
    prefix_cached_tokens: int = 0
    l3_reloaded_tokens: int = 0
    l3_prefetch_saved_tokens: int = 0
    shared_wait_tokens: int = 0


def _stable_token_id(tag: str, offset: int) -> int:
    digest = hashlib.blake2b(f"{tag}:{offset}".encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, "little") & 0x7FFF_FFFF


def _percentile(sorted_vals: Sequence[float], pct: float) -> float:
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    rank = (pct / 100.0) * (len(sorted_vals) - 1)
    lo = int(math.floor(rank))
    hi = int(math.ceil(rank))
    frac = rank - lo
    return sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac


class RadixKVSimulator:
    """Event-driven continuous-batching KV-cache simulator with radix prefix sharing."""

    def __init__(self, config: SimulationConfig) -> None:
        self.config = config
        self.policy = config.resolved_policy
        self._root = _RadixNode(
            node_id=0,
            block_key=(),
            full_prefix_hash="root",
            depth=0,
            parent=None,
        )
        self._node_seq = 0
        self._nodes: dict[int, _RadixNode] = {}  # non-root HBM radix nodes
        self._l3_blocks: dict[str, tuple[tuple[int, ...], str, tuple[int, ...]]] = {}
        self._l3_lru_order: dict[str, float] = {}
        self._sessions: dict[str, _SessionState] = {}
        self._materialized_turns: dict[tuple[str, int], tuple[int, ...]] = {}

        # Accounting counters (strictly conserved: used + free == capacity)
        self._active_private_blocks = 0
        self._peak_used_blocks = 0
        self._evictions = 0
        self._l3_spills = 0
        self._l3_reload_hits = 0
        self._l3_prefetch_hits = 0
        self._l3_prefetch_ops = 0

    @property
    def cached_blocks(self) -> int:
        return len(self._nodes)

    @property
    def used_blocks(self) -> int:
        return len(self._nodes) + self._active_private_blocks

    @property
    def free_blocks(self) -> int:
        return self.config.capacity_blocks - self.used_blocks

    def check_invariants(self) -> None:
        """Verify strict HBM capacity and radix-tree ref-count invariants."""
        used = self.used_blocks
        if not (0 <= used <= self.config.capacity_blocks):
            raise AssertionError(
                f"HBM conservation violated: used={used}, cap={self.config.capacity_blocks}"
            )
        if used + self.free_blocks != self.config.capacity_blocks:
            raise AssertionError("used + free != capacity_blocks")
        for node in self._nodes.values():
            if node.lock_ref < 0:
                raise AssertionError(f"Negative lock_ref on node {node.node_id}")
        if self._count_tree_nodes(self._root) != len(self._nodes):
            raise AssertionError("Radix node table out of sync with tree structure")

    def _count_tree_nodes(self, node: _RadixNode) -> int:
        total = 0
        stack = list(node.children.values())
        while stack:
            current = stack.pop()
            total += 1
            stack.extend(current.children.values())
        return total

    def _update_peak(self) -> None:
        used = self.used_blocks
        if used > self._peak_used_blocks:
            self._peak_used_blocks = used

    def _evictable_leaves(self) -> list[_RadixNode]:
        return [
            node
            for node in self._nodes.values()
            if not node.children and node.lock_ref == 0
        ]

    def _protected_cap(self) -> int:
        return int(math.floor(self.config.capacity_blocks * self.config.slru_protected_fraction))

    def _demote_slru_if_needed(self) -> None:
        if self.policy != EvictionPolicy.SLRU:
            return
        cap = self._protected_cap()
        protected = [n for n in self._nodes.values() if n.slru_protected]
        if len(protected) <= cap:
            return
        protected.sort(key=lambda n: (n.last_access_ms, n.insert_seq))
        for victim in protected[: len(protected) - cap]:
            victim.slru_protected = False

    def _eviction_score(self, node: _RadixNode, now_ms: float) -> tuple[Any, ...]:
        if self.policy == EvictionPolicy.LRU:
            return (node.last_access_ms, node.insert_seq)
        if self.policy == EvictionPolicy.LFU:
            return (node.access_count, node.last_access_ms, node.insert_seq)
        if self.policy == EvictionPolicy.SLRU:
            return (1 if node.slru_protected else 0, node.last_access_ms, node.insert_seq)
        if self.policy == EvictionPolicy.TLRU:
            expired = (now_ms - node.last_access_ms) > self.config.tlru_ttl_ms
            # Match HiSim-Pro: expired oldest first, otherwise LFU with LRU ties.
            return (0 if expired else 1, 0 if expired else node.access_count,
                    node.last_access_ms, node.insert_seq)
        if self.policy == EvictionPolicy.PRIORITY:
            return (node.owner_priority, node.last_access_ms, node.insert_seq)

        # SESSION_AWARE:
        # Tier 0: completed / single-turn non-shared blocks -> evict first
        # Tier 1: idle blocks not tied to active/tool-waiting sessions
        # Tier 2: active or tool-waiting session blocks and multi-session shared roots
        # Within Tier 2, prefer keeping multi-session shared roots and soonest-resuming tool agents.
        sess = self._sessions.get(node.owner_session_id)
        shared_count = len(node.session_refs)
        is_shared = shared_count > 1

        if sess is not None and sess.status == "COMPLETED" and not is_shared:
            tier = 0
            cost_rank = -float(node.depth)  # free deepest dead leaves first within Tier 0
        elif is_shared or (
            sess is not None and sess.status in ("ACTIVE_IN_ENGINE", "WAITING_FOR_TOOL")
        ):
            tier = 2
            urgency = max(0.0, sess.expected_resume_ms - now_ms) if sess is not None else 0.0
            prefetch_boost = 50_000.0 if node.prefetched else 0.0
            # Higher score => stronger protection (min() evicts smallest cost_rank first)
            cost_rank = shared_count * 10_000.0 + node.depth * 10.0 - urgency + prefetch_boost
        else:
            tier = 1
            cost_rank = float(node.access_count)

        return (tier, cost_rank, node.last_access_ms, node.insert_seq)

    def _spill_to_l3(self, node: _RadixNode, now_ms: float) -> None:
        if self.config.l3_capacity_blocks <= 0:
            return
        # Only spill blocks that could plausibly be reused (shared prefix or active session)
        sess = self._sessions.get(node.owner_session_id)
        if sess is not None and sess.status == "COMPLETED" and len(node.session_refs) <= 1:
            return
        # Reconstruct path keys along ancestor chain for prefetch reload
        keys: list[tuple[int, ...]] = []
        cur: _RadixNode | None = node
        while cur is not None and cur.depth > 0:
            keys.append(cur.block_key)
            cur = cur.parent
        keys.reverse()
        key_id = node.full_prefix_hash
        if key_id not in self._l3_blocks and len(self._l3_blocks) >= self.config.l3_capacity_blocks:
            oldest_key = min(self._l3_lru_order, key=lambda k: self._l3_lru_order[k])
            self._l3_blocks.pop(oldest_key, None)
            self._l3_lru_order.pop(oldest_key, None)
        if key_id not in self._l3_blocks:
            self._l3_spills += 1
        self._l3_blocks[key_id] = (node.block_key, node.owner_session_id, tuple(len(k) for k in keys))
        self._l3_lru_order[key_id] = now_ms

    def _evict_one_leaf(self, now_ms: float) -> bool:
        leaves = self._evictable_leaves()
        if not leaves:
            return False
        victim = min(leaves, key=lambda n: self._eviction_score(n, now_ms))
        if victim.parent is not None:
            victim.parent.children.pop(victim.block_key, None)
        self._nodes.pop(victim.node_id, None)
        self._evictions += 1
        self._spill_to_l3(victim, now_ms)
        return True

    def _ensure_free_blocks(self, needed: int, now_ms: float) -> bool:
        if needed <= self.free_blocks:
            return True
        while self.free_blocks < needed:
            if not self._evict_one_leaf(now_ms):
                return False
        return True

    @staticmethod
    def _prefix_hash(parent_hash: str, block_key: tuple[int, ...]) -> str:
        h = hashlib.blake2b(digest_size=16)
        h.update(parent_hash.encode("utf-8"))
        h.update(b":")
        for tok in block_key:
            h.update(int(tok).to_bytes(8, "little", signed=False))
        return h.hexdigest()

    def _materialize_prompt_tokens(self, record: AgentTraceRecord) -> tuple[int, ...]:
        """Deterministically expand a trace record into an exact token stream (idempotent per turn)."""
        if record.token_ids is not None:
            return record.token_ids

        cache_key = (record.session_id, record.turn_index)
        cached = self._materialized_turns.get(cache_key)
        if cached is not None:
            return cached

        sess = self._sessions.setdefault(record.session_id, _SessionState(record.session_id))
        tokens: list[int] = []
        sys_len = min(record.shared_prefix_tokens, record.prompt_tokens)
        for i in range(sys_len):
            tokens.append(_stable_token_id(f"sys:{record.shared_prefix_id}", i))

        # Preserve prior session prefix + generated tokens so turn k+1 shares exact prefix pages
        prior_non_sys = sess.generated_token_stream[sys_len:] if len(sess.generated_token_stream) > sys_len else []
        remaining = record.prompt_tokens - len(tokens)
        carry = prior_non_sys[:remaining]
        tokens.extend(carry)

        cur_offset = len(tokens)
        while len(tokens) < record.prompt_tokens:
            tokens.append(_stable_token_id(f"sess:{record.session_id}", cur_offset))
            cur_offset += 1

        result = tuple(tokens)
        self._materialized_turns[cache_key] = result
        return result

    def _split_full_blocks(self, token_seq: tuple[int, ...]) -> tuple[list[tuple[int, ...]], int]:
        ps = self.config.page_size
        full_count = len(token_seq) // ps
        blocks = [token_seq[i * ps : (i + 1) * ps] for i in range(full_count)]
        tail_tokens = len(token_seq) % ps
        return blocks, tail_tokens

    def _match_prefix(self, blocks: Sequence[tuple[int, ...]]) -> tuple[list[_RadixNode], int]:
        matched: list[_RadixNode] = []
        cur = self._root
        for blk in blocks:
            nxt = cur.children.get(blk)
            if nxt is None:
                break
            matched.append(nxt)
            cur = nxt
        return matched, len(matched)

    def _touch_node(self, node: _RadixNode, now_ms: float, session_id: str, priority: int) -> None:
        prev_count = node.access_count
        node.access_count += 1
        node.last_access_ms = now_ms
        node.session_refs.add(session_id)
        if priority > node.owner_priority:
            node.owner_priority = priority
        if self.policy == EvictionPolicy.SLRU and prev_count >= 1 and not node.slru_protected:
            node.slru_protected = True
            self._demote_slru_if_needed()

    def _insert_chain(
        self,
        start_node: _RadixNode,
        missing_blocks: Sequence[tuple[int, ...]],
        now_ms: float,
        session_id: str,
        priority: int,
        pin_new: bool,
    ) -> list[_RadixNode]:
        cur = start_node
        inserted: list[_RadixNode] = []
        for blk in missing_blocks:
            existing = cur.children.get(blk)
            if existing is not None:
                self._touch_node(existing, now_ms, session_id, priority)
                if pin_new:
                    existing.lock_ref += 1
                inserted.append(existing)
                cur = existing
                continue

            self._node_seq += 1
            p_hash = self._prefix_hash(cur.full_prefix_hash, blk)
            node = _RadixNode(
                node_id=self._node_seq,
                block_key=blk,
                full_prefix_hash=p_hash,
                depth=cur.depth + 1,
                parent=cur,
                lock_ref=1 if pin_new else 0,
                last_access_ms=now_ms,
                insert_seq=self._node_seq,
                access_count=1,
                slru_protected=False,
                owner_session_id=session_id,
                owner_priority=priority,
                session_refs={session_id},
            )
            cur.children[blk] = node
            self._nodes[node.node_id] = node
            inserted.append(node)
            cur = node
        self._update_peak()
        return inserted

    def _try_prefetch_session_blocks(
        self,
        session_id: str,
        token_seq: tuple[int, ...],
        trigger_ms: float,
    ) -> None:
        """Asynchronously warm L3-resident prefix blocks for a tool-waiting session."""
        if not self.config.enable_session_prefetch or self.config.l3_capacity_blocks <= 0:
            return
        blocks, _ = self._split_full_blocks(token_seq)
        matched, idx = self._match_prefix(blocks)
        if idx >= len(blocks):
            return
        cur = matched[-1] if matched else self._root
        temp_pinned: list[_RadixNode] = list(matched)
        for node in temp_pinned:
            node.lock_ref += 1
        reload_time_acc = 0.0
        try:
            for blk in blocks[idx:]:
                cand_hash = self._prefix_hash(cur.full_prefix_hash, blk)
                if cand_hash not in self._l3_blocks:
                    break
                if not self._ensure_free_blocks(1, trigger_ms):
                    break
                self._l3_prefetch_ops += 1
                reload_time_acc += self.config.page_size / self.config.l3_reload_tokens_per_ms
                new_nodes = self._insert_chain(
                    cur,
                    [blk],
                    trigger_ms,
                    session_id=session_id,
                    priority=2,
                    pin_new=True,
                )
                cur = new_nodes[-1]
                temp_pinned.append(cur)
                cur.prefetched = True
                cur.ready_at_ms = trigger_ms + reload_time_acc
                self._l3_blocks.pop(cand_hash, None)
                self._l3_lru_order.pop(cand_hash, None)
        finally:
            for node in temp_pinned:
                node.lock_ref -= 1

    def _can_admit_request(
        self,
        record: AgentTraceRecord,
        token_seq: tuple[int, ...],
        now_ms: float,
    ) -> tuple[bool, int, int]:
        blocks, _ = self._split_full_blocks(token_seq)
        matched, hit_count = self._match_prefix(blocks)
        missing_prompt_blocks = len(blocks) - hit_count
        total_seq_len = len(token_seq) + record.output_tokens
        total_post_blocks = math.ceil(total_seq_len / self.config.page_size)
        private_tail = max(0, total_post_blocks - len(blocks))
        needed_blocks = missing_prompt_blocks + private_tail
        if len(blocks) + private_tail > self.config.capacity_blocks:
            raise ValueError(
                f"Request {record.request_id} requires {len(blocks) + private_tail} blocks "
                f"> capacity_blocks={self.config.capacity_blocks}"
            )
        # Protect matched prefix blocks during feasibility eviction so hit_count cannot shrink
        for node in matched:
            node.lock_ref += 1
        try:
            ok = self._ensure_free_blocks(needed_blocks, now_ms)
        finally:
            for node in matched:
                node.lock_ref -= 1
        return ok, needed_blocks, private_tail

    def _admit_request(
        self,
        record: AgentTraceRecord,
        token_seq: tuple[int, ...],
        submit_ms: float,
        now_ms: float,
    ) -> _ActiveRequest:
        blocks, tail_tokens = self._split_full_blocks(token_seq)
        matched, hit_count = self._match_prefix(blocks)

        l3_reloaded_blocks = 0
        l3_prefetched_blocks = 0
        prefix_ready_ms = now_ms
        ready_blocks = 0

        for node in matched:
            self._touch_node(node, now_ms, record.session_id, record.priority)
            node.lock_ref += 1
            prefix_ready_ms = max(prefix_ready_ms, node.ready_at_ms)
            if prefix_ready_ms <= now_ms:
                ready_blocks += 1
                if node.prefetched:
                    l3_prefetched_blocks += 1
                    self._l3_prefetch_hits += 1
            # Consume attribution once. All followers retain the same deadline.
            node.prefetched = False

        # Split remaining missing blocks into L3-resident hits vs true misses
        start_node = matched[-1] if matched else self._root
        remaining = blocks[hit_count:]
        l3_hits: list[tuple[int, ...]] = []
        misses: list[tuple[int, ...]] = []
        if self.config.l3_capacity_blocks > 0 and remaining:
            probe_hash = start_node.full_prefix_hash
            scanning_l3 = True
            for blk in remaining:
                probe_hash = self._prefix_hash(probe_hash, blk)
                if scanning_l3 and probe_hash in self._l3_blocks:
                    l3_hits.append(blk)
                    self._l3_blocks.pop(probe_hash, None)
                    self._l3_lru_order.pop(probe_hash, None)
                    self._l3_reload_hits += 1
                    l3_reloaded_blocks += 1
                else:
                    scanning_l3 = False
                    misses.append(blk)
        else:
            misses = list(remaining)

        total_seq_len = len(token_seq) + record.output_tokens
        total_post_blocks = math.ceil(total_seq_len / self.config.page_size)
        private_tail = max(0, total_post_blocks - len(blocks))

        needed = len(remaining) + private_tail
        if not self._ensure_free_blocks(needed, now_ms):
            for node in matched:
                node.lock_ref -= 1
            raise RuntimeError("Unexpected insufficient free blocks after admission check")

        inserted = self._insert_chain(
            start_node,
            remaining,
            now_ms,
            session_id=record.session_id,
            priority=record.priority,
            pin_new=True,
        )
        self._active_private_blocks += private_tail
        self._update_peak()

        cached_tokens = ready_blocks * self.config.page_size
        shared_wait = (hit_count - ready_blocks) * self.config.page_size
        reloaded_tokens = l3_reloaded_blocks * self.config.page_size
        prefetch_saved_tokens = l3_prefetched_blocks * self.config.page_size
        uncached_tokens = max(0, record.prompt_tokens - cached_tokens - shared_wait - reloaded_tokens)

        l3_stall_ms = (
            reloaded_tokens / self.config.l3_reload_tokens_per_ms
            + (prefix_ready_ms - now_ms)
        )
        prefill_compute_ms = (
            self.config.prefill_base_ms
            + uncached_tokens / self.config.prefill_tokens_per_ms
        )
        first_token_ms = now_ms + prefill_compute_ms + l3_stall_ms
        for i, node in enumerate(inserted):
            node.ready_at_ms = now_ms + l3_stall_ms if i < l3_reloaded_blocks else first_token_ms

        sess = self._sessions.setdefault(record.session_id, _SessionState(record.session_id))
        sess.status = "ACTIVE_IN_ENGINE"
        sess.last_turn_index = record.turn_index

        return _ActiveRequest(
            record=record,
            prompt_tokens_seq=token_seq,
            submit_ms=submit_ms,
            start_ms=now_ms,
            first_token_ms=first_token_ms,
            pinned_nodes=matched + inserted,
            private_tail_blocks=private_tail,
            remaining_output=float(record.output_tokens),
            prefill_done=False,
            prefix_cached_tokens=cached_tokens,
            shared_wait_tokens=shared_wait,
            l3_reloaded_tokens=reloaded_tokens,
            l3_prefetch_saved_tokens=prefetch_saved_tokens,
        )

    def _finalize_request(self, active: _ActiveRequest, finish_ms: float) -> RequestOutcome:
        # Release private transient blocks first, while keeping prefix nodes pinned until tail KV is attached
        self._active_private_blocks -= active.private_tail_blocks
        try:
            # Append generated KV full blocks so Turn k+1 can immediately reuse Turn k's assistant tokens
            output_ids = active.record.output_token_ids
            if output_ids is None:
                output_ids = tuple(
                    _stable_token_id(f"gen:{active.record.session_id}:{active.record.turn_index}", i)
                    for i in range(active.record.output_tokens)
                )
            full_post_seq = active.prompt_tokens_seq + tuple(output_ids)
            all_blocks, _ = self._split_full_blocks(full_post_seq)
            already_cached = len(active.pinned_nodes)
            if len(all_blocks) > already_cached:
                tail_new = all_blocks[already_cached:]
                if self._ensure_free_blocks(len(tail_new), finish_ms):
                    parent = active.pinned_nodes[-1] if active.pinned_nodes else self._root
                    self._insert_chain(
                        parent,
                        tail_new,
                        finish_ms,
                        session_id=active.record.session_id,
                        priority=active.record.priority,
                        pin_new=False,
                    )
        finally:
            for node in active.pinned_nodes:
                node.lock_ref -= 1
                node.last_access_ms = finish_ms

        sess = self._sessions[active.record.session_id]
        sess.generated_token_stream = list(full_post_seq)
        sess.last_finish_ms = finish_ms
        if active.record.session_end:
            sess.status = "COMPLETED"
            sess.expected_resume_ms = math.inf
        elif active.record.is_closed_loop:
            sess.status = "WAITING_FOR_TOOL"
            sess.expected_resume_ms = finish_ms + sess.estimated_wait_ms
        else:
            sess.status = "IDLE"
            sess.expected_resume_ms = math.inf

        ttft = active.first_token_ms - active.submit_ms
        decode_span = max(0.0, finish_ms - active.first_token_ms)
        tpot = decode_span / active.record.output_tokens if active.record.output_tokens > 0 else 0.0
        uncached = max(
            0,
            active.record.prompt_tokens - active.prefix_cached_tokens - active.l3_reloaded_tokens
            - active.shared_wait_tokens,
        )
        return RequestOutcome(
            request_id=active.record.request_id,
            session_id=active.record.session_id,
            turn_index=active.record.turn_index,
            submit_ms=active.submit_ms,
            start_ms=active.start_ms,
            first_token_ms=active.first_token_ms,
            finish_ms=finish_ms,
            prompt_tokens=active.record.prompt_tokens,
            output_tokens=active.record.output_tokens,
            prefix_cached_tokens=active.prefix_cached_tokens,
            shared_wait_tokens=active.shared_wait_tokens,
            l3_reloaded_tokens=active.l3_reloaded_tokens,
            l3_prefetch_saved_tokens=active.l3_prefetch_saved_tokens,
            uncached_prefill_tokens=uncached,
            ttft_ms=ttft,
            tpot_ms=tpot,
        )

    def run(self, trace: Sequence[AgentTraceRecord]) -> SimulationResult:
        """Execute deterministic discrete-event simulation over a multi-turn trace."""
        if not trace:
            raise ValueError("trace must contain at least one record")

        # Group per-session closed-loop turns while keeping open-loop arrivals independent
        by_session: dict[str, list[AgentTraceRecord]] = {}
        open_loop_records: list[AgentTraceRecord] = []
        for rec in trace:
            if rec.is_closed_loop:
                by_session.setdefault(rec.session_id, []).append(rec)
            else:
                open_loop_records.append(rec)

        for sid, turns in by_session.items():
            turns.sort(key=lambda r: (r.turn_index, r.arrival_ms, r.request_id))
            self._sessions.setdefault(sid, _SessionState(sid))

        # Deterministic min-heap events: (time_ms, event_seq, kind, payload)
        heap: list[tuple[float, int, str, Any]] = []
        event_seq = 0

        def push_event(t_ms: float, kind: str, payload: Any) -> None:
            nonlocal event_seq
            event_seq += 1
            heapq.heappush(heap, (t_ms, event_seq, kind, payload))

        for sid in sorted(by_session.keys()):
            first_turn = by_session[sid][0]
            push_event(first_turn.arrival_ms, "ARRIVAL", (first_turn, 0, True))
        for rec in sorted(open_loop_records, key=lambda r: (r.arrival_ms, r.request_id)):
            push_event(rec.arrival_ms, "ARRIVAL", (rec, 0, False))

        waiting_queue: list[tuple[AgentTraceRecord, tuple[int, ...], float]] = []
        active_requests: list[_ActiveRequest] = []
        outcomes: list[RequestOutcome] = []
        last_sim_ms = 0.0
        first_submit_ms = math.inf

        def decoding_batch() -> list[_ActiveRequest]:
            return [req for req in active_requests if req.prefill_done]

        def advance_decoding(dt_ms: float) -> None:
            dec = decoding_batch()
            if not dec or dt_ms <= 0.0:
                return
            tpot = self.config.decode_ms_per_token * (
                1.0 + self.config.batch_decode_contention * (len(dec) - 1)
            )
            step_tokens = dt_ms / tpot
            for req in dec:
                req.remaining_output = max(0.0, req.remaining_output - step_tokens)

        def next_internal_deadline() -> tuple[float, str, _ActiveRequest] | None:
            best: tuple[float, str, _ActiveRequest] | None = None
            for req in active_requests:
                if not req.prefill_done:
                    cand = (req.first_token_ms, "PREFILL_DONE", req)
                    if best is None or cand[0] < best[0]:
                        best = cand
            dec = decoding_batch()
            if dec:
                tpot = self.config.decode_ms_per_token * (
                    1.0 + self.config.batch_decode_contention * (len(dec) - 1)
                )
                for req in dec:
                    finish_est = last_sim_ms + req.remaining_output * tpot
                    cand = (finish_est, "DECODE_DONE", req)
                    if best is None or cand[0] < best[0]:
                        best = cand
            return best

        def admit_waiting(now_ms: float) -> None:
            nonlocal waiting_queue
            still_waiting: list[tuple[AgentTraceRecord, tuple[int, ...], float]] = []
            for rec, tok_seq, sub_ms in waiting_queue:
                if len(active_requests) < self.config.max_batch_size:
                    can_fit, _, _ = self._can_admit_request(rec, tok_seq, now_ms)
                    if can_fit:
                        req = self._admit_request(rec, tok_seq, sub_ms, now_ms)
                        active_requests.append(req)
                        continue
                still_waiting.append((rec, tok_seq, sub_ms))
            waiting_queue = still_waiting

        while heap or active_requests or waiting_queue:
            internal = next_internal_deadline()
            ext_time = heap[0][0] if heap else math.inf
            int_time = internal[0] if internal is not None else math.inf

            if math.isinf(ext_time) and math.isinf(int_time):
                # Waiting items remain only if waiting for admission; safety break avoids infinite loop
                if waiting_queue and not active_requests:
                    admit_waiting(last_sim_ms)
                    if waiting_queue and not active_requests:
                        raise RuntimeError("Deadlock: waiting request cannot be admitted")
                    continue
                break

            def complete_request(target: _ActiveRequest) -> None:
                if target not in active_requests:
                    return
                active_requests.remove(target)
                outcomes.append(self._finalize_request(target, last_sim_ms))
                rec = target.record
                if rec.is_closed_loop and not rec.session_end:
                    sess = self._sessions[rec.session_id]
                    if self.config.enable_session_prefetch:
                        # Only a completed snapshot and waits observed before this turn.
                        pre_t = max(last_sim_ms, sess.expected_resume_ms - self.config.l3_prefetch_lead_ms)
                        snapshot = tuple(sess.generated_token_stream)
                        push_event(pre_t, "PREFETCH", (rec.session_id, rec.turn_index, snapshot))
                    turns = by_session[rec.session_id]
                    cur_idx = turns.index(rec)
                    if cur_idx + 1 < len(turns):
                        nxt_rec = turns[cur_idx + 1]
                        resume_t = last_sim_ms + rec.tool_wait_ms
                        push_event(resume_t, "ARRIVAL", (nxt_rec, cur_idx + 1, True))
                admit_waiting(last_sim_ms)

            if int_time <= ext_time and internal is not None:
                event_t, kind, target_req = internal
                dt = max(0.0, event_t - last_sim_ms)
                advance_decoding(dt)
                last_sim_ms = event_t

                if kind == "PREFILL_DONE":
                    target_req.prefill_done = True
                    if target_req.remaining_output <= 1e-9:
                        complete_request(target_req)
                else:  # DECODE_DONE
                    complete_request(target_req)
            else:
                event_t, _, kind, payload = heapq.heappop(heap)
                dt = max(0.0, event_t - last_sim_ms)
                advance_decoding(dt)
                last_sim_ms = event_t

                if kind == "PREFETCH":
                    sid, turn_index, snapshot = payload
                    sess = self._sessions[sid]
                    if sess.status == "WAITING_FOR_TOOL" and sess.last_turn_index == turn_index:
                        self._try_prefetch_session_blocks(sid, snapshot, last_sim_ms)
                elif kind == "ARRIVAL":
                    rec, _, is_closed = payload
                    first_submit_ms = min(first_submit_ms, last_sim_ms)
                    tok_seq = self._materialize_prompt_tokens(rec)
                    if is_closed:
                        sess = self._sessions[rec.session_id]
                        if sess.status == "WAITING_FOR_TOOL":
                            observed = last_sim_ms - sess.last_finish_ms
                            sess.estimated_wait_ms = 0.5 * (sess.estimated_wait_ms + observed)
                            sess.status = "QUEUED"
                    waiting_queue.append((rec, tok_seq, last_sim_ms))
                    admit_waiting(last_sim_ms)

            self.check_invariants()

        # Re-order outcomes deterministically by (first_token_ms, submit_ms, request_id)
        outcomes.sort(key=lambda o: (o.submit_ms, o.request_id))
        ttfts = sorted(o.ttft_ms for o in outcomes)
        total_prompt = sum(o.prompt_tokens for o in outcomes)
        total_out = sum(o.output_tokens for o in outcomes)
        total_cached = sum(o.prefix_cached_tokens for o in outcomes)
        total_l3_reloaded = sum(o.l3_reloaded_tokens for o in outcomes)
        total_l3_prefetched = sum(o.l3_prefetch_saved_tokens for o in outcomes)
        total_decode_ms = sum(max(0.0, o.finish_ms - o.first_token_ms) for o in outcomes)
        makespan = max(0.0, max(o.finish_ms for o in outcomes) - first_submit_ms)

        metrics = LatencyMetrics(
            total_requests=len(outcomes),
            total_prompt_tokens=total_prompt,
            total_output_tokens=total_out,
            prefix_cached_tokens=total_cached,
            prefix_hit_rate=(total_cached / total_prompt) if total_prompt > 0 else 0.0,
            l3_reloaded_tokens=total_l3_reloaded,
            l3_prefetch_saved_tokens=total_l3_prefetched,
            ttft_mean_ms=sum(ttfts) / len(ttfts),
            ttft_p50_ms=_percentile(ttfts, 50.0),
            ttft_p95_ms=_percentile(ttfts, 95.0),
            tpot_mean_ms=(total_decode_ms / total_out) if total_out > 0 else 0.0,
            makespan_ms=makespan,
            throughput_tok_per_s=((total_prompt + total_out) / (makespan / 1000.0))
            if makespan > 0.0
            else 0.0,
        )
        cache_stats = CachePoolStats(
            capacity_blocks=self.config.capacity_blocks,
            page_size=self.config.page_size,
            peak_used_blocks=self._peak_used_blocks,
            final_used_blocks=self.used_blocks,
            final_free_blocks=self.free_blocks,
            evictions=self._evictions,
            l3_spills=self._l3_spills,
            l3_reload_hits=self._l3_reload_hits,
            l3_prefetch_hits=self._l3_prefetch_hits,
            l3_prefetch_ops=self._l3_prefetch_ops,
        )
        return SimulationResult(
            policy=self.policy.value,
            config={
                "capacity_blocks": self.config.capacity_blocks,
                "page_size": self.config.page_size,
                "policy": self.policy.value,
                "max_batch_size": self.config.max_batch_size,
                "l3_capacity_blocks": self.config.l3_capacity_blocks,
                "enable_session_prefetch": self.config.enable_session_prefetch,
            },
            metrics=metrics,
            cache_stats=cache_stats,
            outcomes=tuple(outcomes),
        )


def run_simulation(
    trace: Sequence[AgentTraceRecord], config: SimulationConfig
) -> SimulationResult:
    """Convenience entry point instantiating a fresh simulator per run."""
    return RadixKVSimulator(config).run(trace)


def load_trace_jsonl(path: str | Path) -> list[AgentTraceRecord]:
    """Read and validate an agentic JSONL trace file."""
    records: list[AgentTraceRecord] = []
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
            records.append(AgentTraceRecord.from_dict(obj))
    return records


def save_trace_jsonl(records: Sequence[AgentTraceRecord], path: str | Path) -> None:
    """Serialize trace records deterministically to JSONL."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec.to_dict(), sort_keys=True) + "\n")
