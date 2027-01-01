"""Fast 3-tier hierarchical Radix KV-cache (L1 HBM -> L2 Host DRAM -> L3 NVMe/SSD).

Implements:
- O(log N) lazy-min-heap eviction for ALL 9 policies (LRU, LFU, SLRU, TLRU,
  Priority, vLLM APC, SGLang Radix, Mooncake KV, and tiered bucketed S3-Radix)
  with O(1) incremental conservation and optional C++20 ABA-safe NativeEvictionHeap
  backend bit-exact with pure Python;
- S3-Radix: Session-Slope & Cost-Aware Radix Eviction using causal online
  inter-turn think-time EWMA, prompt-growth slope, branching multi-session
  prefix sharing, logarithmic depth recomputation cost, priority scaling, and
  abandoned-session decay + adaptive congestion-gated deadline prefetch;
- Mooncake-style proactive write-through to L2 DRAM/RDMA pool;
- Full-duplex PCIe (H2D reload/prefetch vs D2H async offload with cross-link
  contention) and NVMe (L2 <-> L3) batched contiguous DMA pipelines;
- Zero-leakage block reference counting (`lock_ref`) across active requests.
"""

from __future__ import annotations

from collections import OrderedDict, deque
from dataclasses import dataclass, field
import heapq
import math
from typing import Any, Sequence

from src.hisim_pro.schema import HiSimConfig, HiSimPolicy


_MASK64 = 0xFFFF_FFFF_FFFF_FFFF
_LOG2_1P: tuple[float, ...] = tuple(math.log2(1.0 + i) for i in range(4096))
_heappush = heapq.heappush
_heappop = heapq.heappop
_heapify = heapq.heapify
_exp = math.exp
_log1p = math.log1p


def splitmix64(x: int) -> int:
    z = (x + 0x9E3779B97F4A7C15) & _MASK64
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & _MASK64
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & _MASK64
    return (z ^ (z >> 31)) & _MASK64


def stable_str_hash64(text: str) -> int:
    """Deterministic FNV-1a + SplitMix64 64-bit string hash (independent of PYTHONHASHSEED)."""
    h = 0xCBF29CE484222325
    for b in text.encode("utf-8"):
        h = ((h ^ b) * 0x100000001B3) & _MASK64
    return splitmix64(h)


def chain_block_hash(parent_hash: int, block_key: int) -> int:
    """Combine parent prefix hash and current page key into a unique 64-bit prefix hash."""
    return splitmix64((parent_hash * 0xD6E8FEB86659FD93) ^ block_key ^ 0xA0761D6478BD642F)


def hash_token_block(tokens: Sequence[int]) -> int:
    """Deterministic 64-bit hash of a concrete page_size token slice."""
    h = 0x9E3779B97F4A7C15
    for tok in tokens:
        h = splitmix64(h ^ (((int(tok) + 1) * 0xBF58476D1CE4E5B9) & _MASK64))
    return h


@dataclass(slots=True, eq=False)
class SessionTracker:
    """Online causal session telemetry used by S3-Radix (zero future oracle leakage)."""

    session_id: str
    status: str = "IDLE"  # ACTIVE | WAITING_TOOL | COMPLETED | IDLE
    last_finish_ms: float = 0.0
    last_prompt_tokens: int = 0
    prompt_growth_ema: float = 0.0
    think_time_ema_ms: float = 220.0
    think_time_mad_ms: float = 0.0
    think_time_obs: int = 0
    turns_completed: int = 0
    client_wait_hint_ms: float = 0.0
    latest_block_keys: list[int] = field(default_factory=list)
    latest_token_count: int = 0
    child_count: int = 0
    last_prefix_block_count: int = 0


@dataclass(slots=True, eq=False)
class RadixNode:
    """Single page-aligned KV-cache block resident in L1 HBM (identity equality for O(1) checks)."""

    node_id: int
    block_key: int
    prefix_hash: int
    depth: int
    parent: "RadixNode | None"
    children: dict[int, "RadixNode"] = field(default_factory=dict)
    lock_ref: int = 0
    last_access_ms: float = 0.0
    insert_seq: int = 0
    access_count: int = 1
    freq_ema: float = 1.0
    slru_protected: bool = False
    owner_session_id: str = ""
    owner_priority: int = 1
    share_count: int = 1
    _extra_sessions: set[str] | None = None
    version: int = 0
    prefetched: bool = False
    # +inf reserves an uncomputed page. A finite timestamp is the shared
    # publication event for compute or DMA, independent of hit attribution.
    ready_at_ms: float = 0.0


@dataclass(slots=True, eq=False)
class OffloadedBlock:
    """Metadata for a KV page stored in L2 Host DRAM or L3 NVMe/SSD."""

    prefix_hash: int
    parent_hash: int
    block_key: int
    depth: int
    owner_session_id: str
    owner_priority: int
    session_refs_count: int
    last_access_ms: float
    ready_at_ms: float


class InterconnectPipeline:
    """Serialized bandwidth-limited unidirectional DMA channel (e.g., H2D, D2H, NVMe, or RDMA)."""

    __slots__ = ("bw_tokens_per_ms", "base_latency_ms", "busy_until_ms", "total_contention_wait_ms", "total_tokens")

    def __init__(self, bw_tokens_per_ms: float, base_latency_ms: float) -> None:
        self.bw_tokens_per_ms = bw_tokens_per_ms
        self.base_latency_ms = base_latency_ms
        self.busy_until_ms = 0.0
        self.total_contention_wait_ms = 0.0
        self.total_tokens = 0

    def queue_delay_ms(self, now_ms: float) -> float:
        return max(0.0, self.busy_until_ms - now_ms)

    def estimate_transfer_ms(self, now_ms: float, tokens: int, cross_busy: bool = False) -> float:
        if tokens <= 0:
            return 0.0
        eff_bw = self.bw_tokens_per_ms * (0.85 if cross_busy else 1.0)
        return self.queue_delay_ms(now_ms) + self.base_latency_ms + tokens / eff_bw

    def schedule(self, now_ms: float, tokens: int, cross_busy: bool = False) -> tuple[float, float]:
        """Schedule a batched contiguous DMA transfer of `tokens` starting at `now_ms`.

        Models full-duplex cross-direction PCIe interference (15% effective bandwidth
        derating when opposite direction is simultaneously active).
        """
        if tokens <= 0:
            return now_ms, 0.0
        start_ms = self.busy_until_ms if self.busy_until_ms > now_ms else now_ms
        wait_ms = start_ms - now_ms
        eff_bw = self.bw_tokens_per_ms * (0.85 if cross_busy else 1.0)
        tx_ms = self.base_latency_ms + tokens / eff_bw
        ready_ms = start_ms + tx_ms
        self.busy_until_ms = ready_ms
        self.total_contention_wait_ms += wait_ms
        self.total_tokens += tokens
        return ready_ms, wait_ms


class HierarchicalRadixCache:
    """Exact 3-tier KV-cache (L1 HBM -> L2 Host DRAM -> L3 NVMe/SSD) with O(log L) eviction."""

    def __init__(
        self,
        config: HiSimConfig,
        sessions: dict[str, SessionTracker],
    ) -> None:
        self.config = config
        self.policy = config.resolved_policy
        self.sessions = sessions
        self._is_s3 = self.policy == HiSimPolicy.S3_RADIX
        self._is_slru = self.policy == HiSimPolicy.SLRU
        self._is_tlru = self.policy == HiSimPolicy.TLRU
        self._l1_cap = config.l1_capacity_blocks
        self._l2_cap = config.l2_capacity_blocks
        self._l3_cap = config.l3_capacity_blocks
        self._page_size = config.page_size
        self._async_offload = bool(config.async_offload_on_evict and config.l2_capacity_blocks > 0)
        self._use_client_wait_hint = config.use_client_wait_hint

        self.root = RadixNode(
            node_id=0,
            block_key=0,
            prefix_hash=0x123456789ABCDEF0,
            depth=0,
            parent=None,
        )
        self._node_seq = 0
        self.nodes: dict[int, RadixNode] = {}

        # Exact evictable leaf map + O(log L) lazy min-heaps
        self._evictable_leaves: dict[int, RadixNode] = {}
        # O(1) per-session evictable leaf index & L2 dead-session purge index (S3-Radix only)
        self._leaves_by_session: dict[str, dict[int, RadixNode]] = {}
        self._l2_by_session: dict[str, set[int]] = {}
        self._l2_dead_queue: deque[int] = deque()
        self._leaf_heap: list[tuple[Any, ...]] = []
        # Secondary heap for TLRU (primary=_leaf_heap is LRU for O(1) TTL check; secondary is LFU)
        self._tlru_lfu_heap: list[tuple[Any, ...]] = []
        # S3-Radix tiered lazy heaps: Bucket 0 (dead), Bucket 1 (cold), Bucket 2 (hot/shared)
        self._s3_t0_heap: list[tuple[float, float, int, int, int]] = []
        self._s3_t1_heap: list[tuple[float, float, int, int, int]] = []
        self._s3_t2_heap: list[tuple[float, float, int, int, int]] = []
        self._s3_last_refresh_ms: float = -1e9

        # Optional C++20 ABA-safe native eviction heap backend (bit-exact with Python heapq)
        self.native_heap_active = False
        self._native_leaf_heap: Any = None
        self._native_tlru_lfu_heap: Any = None
        self._native_s3_t0: Any = None
        self._native_s3_t1: Any = None
        self._native_s3_t2: Any = None
        if config.use_native_heap:
            from src.hisim_pro.native_accel import NativeEvictionHeap, load_native_kernel

            if load_native_kernel() is not None:
                self.native_heap_active = True
                if self.policy == HiSimPolicy.TLRU:
                    self._native_leaf_heap = NativeEvictionHeap()
                    self._native_tlru_lfu_heap = NativeEvictionHeap()
                elif self.policy == HiSimPolicy.S3_RADIX:
                    self._native_s3_t0 = NativeEvictionHeap()
                    self._native_s3_t1 = NativeEvictionHeap()
                    self._native_s3_t2 = NativeEvictionHeap()
                else:
                    self._native_leaf_heap = NativeEvictionHeap()

        self._slru_protected_count = 0
        self._slru_protected_order: OrderedDict[int, RadixNode] = OrderedDict()

        # L2 Host DRAM / RDMA & L3 NVMe/SSD OrderedDict LRU pools
        self.l2_store: OrderedDict[int, OffloadedBlock] = OrderedDict()
        self.l3_store: OrderedDict[int, OffloadedBlock] = OrderedDict()

        # Full-duplex PCIe (H2D reload/prefetch & D2H async offload) + NVMe channel
        self.pcie_h2d = InterconnectPipeline(config.pcie_bw_tokens_per_ms, config.pcie_base_latency_ms)
        self.pcie_d2h = InterconnectPipeline(config.pcie_bw_tokens_per_ms, config.pcie_base_latency_ms)
        self.nvme = InterconnectPipeline(config.nvme_bw_tokens_per_ms, config.nvme_base_latency_ms)

        # Pending batched offload staging buffers (flushed per eviction batch to model coalesced DMA)
        self._pending_d2h_blocks: list[RadixNode] = []
        self._pending_nvme_blocks: list[OffloadedBlock] = []

        # Accounting counters
        self.active_private_blocks = 0
        self._pinned_nodes_count = 0
        self.l1_peak_used = 0
        self.l1_peak_pinned = 0
        self.l2_peak_used = 0
        self.l3_peak_used = 0
        self.l1_evictions = 0
        self.l2_evictions = 0
        self.l3_evictions = 0
        self.l1_to_l2_offloads = 0
        self.l2_to_l3_offloads = 0
        self.proactive_l2_write_through_blocks = 0
        self.l2_reload_blocks = 0
        self.l3_reload_blocks = 0
        self.prefetch_issued_blocks = 0
        self.prefetch_hit_blocks = 0
        self.prefetch_wasted_blocks = 0

        # Online global session think-time prior for S3-Radix (strictly causal)
        self.global_think_ema_ms = 220.0
        self.global_think_obs = 0

        self._use_static_heap = self.policy in (
            HiSimPolicy.LRU,
            HiSimPolicy.LFU,
            HiSimPolicy.SLRU,
            HiSimPolicy.PRIORITY,
            HiSimPolicy.VLLM_APC,
            HiSimPolicy.SGLANG_RADIX,
            HiSimPolicy.MOONCAKE_KV,
        )

    def close(self) -> None:
        """Release any C++20 native heap handles deterministically."""
        for attr in (
            "_native_leaf_heap",
            "_native_tlru_lfu_heap",
            "_native_s3_t0",
            "_native_s3_t1",
            "_native_s3_t2",
        ):
            h = getattr(self, attr, None)
            if h is not None:
                h.close()
                setattr(self, attr, None)

    @property
    def l1_used_blocks(self) -> int:
        return len(self.nodes) + self.active_private_blocks

    @property
    def l1_free_blocks(self) -> int:
        return self.config.l1_capacity_blocks - self.l1_used_blocks

    @property
    def l1_pinned_blocks(self) -> int:
        return self._pinned_nodes_count + self.active_private_blocks

    @property
    def evictable_leaf_count(self) -> int:
        return len(self._evictable_leaves)

    @property
    def total_pcie_contention_wait_ms(self) -> float:
        return self.pcie_h2d.total_contention_wait_ms + self.pcie_d2h.total_contention_wait_ms

    def update_peaks(self) -> None:
        used = self.l1_used_blocks
        if used > self.l1_peak_used:
            self.l1_peak_used = used
        pinned = self.l1_pinned_blocks
        if pinned > self.l1_peak_pinned:
            self.l1_peak_pinned = pinned
        l2_u = len(self.l2_store)
        if l2_u > self.l2_peak_used:
            self.l2_peak_used = l2_u
        l3_u = len(self.l3_store)
        if l3_u > self.l3_peak_used:
            self.l3_peak_used = l3_u

    def check_invariants(self, full_tree: bool = False) -> None:
        """Verify strict 3-tier capacity conservation and zero-leakage ref counts."""
        used = self.l1_used_blocks
        if not (0 <= used <= self.config.l1_capacity_blocks):
            raise AssertionError(f"L1 HBM overflow/underflow: used={used}, cap={self.config.l1_capacity_blocks}")
        if used + self.l1_free_blocks != self.config.l1_capacity_blocks:
            raise AssertionError("L1 used + free != capacity")
        if self.active_private_blocks < 0:
            raise AssertionError(f"Negative active_private_blocks={self.active_private_blocks}")
        if len(self.l2_store) > self.config.l2_capacity_blocks:
            raise AssertionError(f"L2 DRAM overflow: {len(self.l2_store)} > {self.config.l2_capacity_blocks}")
        if len(self.l3_store) > self.config.l3_capacity_blocks:
            raise AssertionError(f"L3 NVMe overflow: {len(self.l3_store)} > {self.config.l3_capacity_blocks}")
        if full_tree:
            pinned_actual = 0
            for node in self.nodes.values():
                if node.lock_ref < 0:
                    raise AssertionError(f"Negative lock_ref on node {node.node_id}")
                if node.lock_ref > 0:
                    pinned_actual += 1
                is_evictable = (not node.children) and (node.lock_ref == 0)
                if is_evictable != (node.node_id in self._evictable_leaves):
                    raise AssertionError(f"Evictable leaf index drift on node {node.node_id}")
            if pinned_actual != self._pinned_nodes_count:
                raise AssertionError(
                    f"Pinned node counter drift: tracked={self._pinned_nodes_count}, actual={pinned_actual}"
                )
            if self._count_tree(self.root) != len(self.nodes):
                raise AssertionError("Radix tree node count out of sync with node map")

    def _count_tree(self, node: RadixNode) -> int:
        total = 0
        stack = list(node.children.values())
        while stack:
            current = stack.pop()
            total += 1
            stack.extend(current.children.values())
        return total

    def _slru_protected_cap(self) -> int:
        return int(math.floor(self.config.l1_capacity_blocks * self.config.slru_protected_fraction))

    def _static_key_parts(self, node: RadixNode) -> tuple[float, float, int]:
        """Return canonical (primary, secondary, seq) eviction key matching C++20 HeapItem."""
        pol = self.policy
        if pol == HiSimPolicy.LRU or pol == HiSimPolicy.SGLANG_RADIX:
            return (node.last_access_ms, 0.0, node.insert_seq)
        if pol == HiSimPolicy.VLLM_APC:
            # vLLM LRUEvictor (evictor_v2): oldest last_access_ms first; ties break by deepest suffix (-depth).
            return (node.last_access_ms, -float(node.depth), node.insert_seq)
        if pol == HiSimPolicy.LFU:
            return (float(node.access_count), node.last_access_ms, node.insert_seq)
        if pol == HiSimPolicy.SLRU:
            return (1.0 if node.slru_protected else 0.0, node.last_access_ms, node.insert_seq)
        if pol == HiSimPolicy.MOONCAKE_KV:
            # Mooncake L1 pool retention: keep shared/frequently-reused chunks warm while
            # streaming single-use chunks to proactive L2 DRAM/RDMA pool.
            tier_score = float(min(node.access_count, 8)) + (2.0 if node.share_count > 1 else 0.0)
            return (tier_score, node.last_access_ms, node.insert_seq)
        # PRIORITY
        return (float(node.owner_priority), node.last_access_ms, node.insert_seq)

    def _static_heap_key(self, node: RadixNode) -> tuple[float, float, int, int, int]:
        p, s, seq = self._static_key_parts(node)
        return (p, s, seq, node.node_id, node.version)

    def _native_remove_leaf(self, node_id: int) -> None:
        if not self.native_heap_active:
            return
        if self._use_static_heap:
            self._native_leaf_heap.remove(node_id)
        elif self._is_tlru:
            self._native_leaf_heap.remove(node_id)
            self._native_tlru_lfu_heap.remove(node_id)
        else:
            self._native_s3_t0.remove(node_id)
            self._native_s3_t1.remove(node_id)
            self._native_s3_t2.remove(node_id)

    def _push_s3_leaf(self, node: RadixNode, now_ms: float) -> None:
        if node.share_count <= 1:
            sess = self.sessions.get(node.owner_session_id)
            if sess is not None and sess.status == "COMPLETED":
                rank = -float(node.depth)
                if self.native_heap_active:
                    nid = node.node_id
                    self._native_s3_t1.remove(nid)
                    self._native_s3_t2.remove(nid)
                    self._native_s3_t0.upsert(nid, rank, node.last_access_ms, node.insert_seq)
                else:
                    _heappush(self._s3_t0_heap, (rank, node.last_access_ms, node.insert_seq, node.node_id, node.version))
                return
        tier, rank, last_acc, seq = self.s3_radix_score(node, now_ms)
        if self.native_heap_active:
            nid = node.node_id
            if tier == 0:
                self._native_s3_t1.remove(nid)
                self._native_s3_t2.remove(nid)
                self._native_s3_t0.upsert(nid, rank, last_acc, seq)
            elif tier == 1:
                self._native_s3_t0.remove(nid)
                self._native_s3_t2.remove(nid)
                self._native_s3_t1.upsert(nid, rank, last_acc, seq)
            else:
                self._native_s3_t0.remove(nid)
                self._native_s3_t1.remove(nid)
                self._native_s3_t2.upsert(nid, rank, last_acc, seq)
            return
        entry = (rank, last_acc, seq, node.node_id, node.version)
        if tier == 0:
            _heappush(self._s3_t0_heap, entry)
        elif tier == 1:
            _heappush(self._s3_t1_heap, entry)
        else:
            _heappush(self._s3_t2_heap, entry)

    def _sync_leaf_status(self, node: RadixNode, now_ms: float = 0.0) -> None:
        nid = node.node_id
        if nid == 0:
            return
        leaves = self._evictable_leaves
        is_s3 = self._is_s3
        if (not node.children) and (node.lock_ref == 0):
            leaves[nid] = node
            if is_s3:
                sid = node.owner_session_id
                bucket = self._leaves_by_session.get(sid)
                if bucket is None:
                    self._leaves_by_session[sid] = {nid: node}
                else:
                    bucket[nid] = node
            ver = node.version + 1
            node.version = ver
            if self._use_static_heap:
                p, s, seq = self._static_key_parts(node)
                if self.native_heap_active:
                    self._native_leaf_heap.upsert(nid, p, s, seq)
                else:
                    _heappush(self._leaf_heap, (p, s, seq, nid, ver))
            elif self._is_tlru:
                if self.native_heap_active:
                    self._native_leaf_heap.upsert(nid, node.last_access_ms, 0.0, node.insert_seq)
                    self._native_tlru_lfu_heap.upsert(
                        nid, float(node.access_count), node.last_access_ms, node.insert_seq
                    )
                else:
                    _heappush(
                        self._leaf_heap,
                        (node.last_access_ms, 0.0, node.insert_seq, nid, ver),
                    )
                    _heappush(
                        self._tlru_lfu_heap,
                        (float(node.access_count), node.last_access_ms, node.insert_seq, nid, ver),
                    )
            else:  # S3_RADIX
                self._push_s3_leaf(node, now_ms if now_ms > 0.0 else node.last_access_ms)
        else:
            popped = leaves.pop(nid, None)
            if popped is not None:
                if is_s3:
                    bucket = self._leaves_by_session.get(popped.owner_session_id)
                    if bucket is not None:
                        bucket.pop(nid, None)
                if self.native_heap_active:
                    self._native_remove_leaf(nid)

    def notify_session_status_change(self, session_id: str, now_ms: float) -> None:
        """O(1) re-bucket of evictable leaves & L2 dead-session indexing on lifecycle transitions."""
        if not self._is_s3:
            return
        bucket = self._leaves_by_session.get(session_id)
        if bucket:
            push_s3 = self._push_s3_leaf
            for node in bucket.values():
                node.version += 1
                push_s3(node, now_ms)
        sess = self.sessions.get(session_id)
        if sess is not None and sess.status == "COMPLETED":
            if bucket is not None and not bucket:
                self._leaves_by_session.pop(session_id, None)
            dead_hashes = self._l2_by_session.pop(session_id, None)
            if dead_hashes:
                self._l2_dead_queue.extend(dead_hashes)

    def pin_node(self, node: RadixNode) -> None:
        lr = node.lock_ref + 1
        node.lock_ref = lr
        if lr == 1:
            self._pinned_nodes_count += 1
            nid = node.node_id
            popped = self._evictable_leaves.pop(nid, None)
            if popped is not None:
                if self._is_s3:
                    bucket = self._leaves_by_session.get(popped.owner_session_id)
                    if bucket is not None:
                        bucket.pop(nid, None)
                if self.native_heap_active:
                    self._native_remove_leaf(nid)

    def pin_nodes_batch(self, nodes: Sequence[RadixNode]) -> None:
        """Batch-pin a list of matched prefix nodes with minimal per-node overhead."""
        leaves = self._evictable_leaves
        is_s3 = self._is_s3
        by_sess = self._leaves_by_session
        native_on = self.native_heap_active
        pinned_inc = 0
        for node in nodes:
            lr = node.lock_ref + 1
            node.lock_ref = lr
            if lr == 1:
                pinned_inc += 1
                nid = node.node_id
                popped = leaves.pop(nid, None)
                if popped is not None:
                    if is_s3:
                        bucket = by_sess.get(popped.owner_session_id)
                        if bucket is not None:
                            bucket.pop(nid, None)
                    if native_on:
                        self._native_remove_leaf(nid)
        self._pinned_nodes_count += pinned_inc

    def unpin_nodes_batch(self, nodes: Sequence[RadixNode], now_ms: float) -> None:
        """Batch-unpin pinned nodes in reverse (leaf-first) order with minimal Python dispatch."""
        pinned_dec = 0
        is_slru = self._is_slru
        slru_ord = self._slru_protected_order
        sync_fn = self._sync_leaf_status
        for node in reversed(nodes):
            lr = node.lock_ref - 1
            if lr < 0:
                raise AssertionError(f"Underflow lock_ref on node {node.node_id}")
            node.lock_ref = lr
            node.last_access_ms = now_ms
            if is_slru and node.slru_protected and node.node_id in slru_ord:
                slru_ord.move_to_end(node.node_id)
            if lr == 0:
                pinned_dec += 1
                if not node.children:
                    sync_fn(node, now_ms)
        self._pinned_nodes_count -= pinned_dec

    def unpin_node(self, node: RadixNode, now_ms: float) -> None:
        node.lock_ref -= 1
        if node.lock_ref < 0:
            raise AssertionError(f"Underflow lock_ref on node {node.node_id}")
        if node.lock_ref == 0:
            self._pinned_nodes_count -= 1
        node.last_access_ms = now_ms
        if self._is_slru and node.slru_protected and node.node_id in self._slru_protected_order:
            self._slru_protected_order.move_to_end(node.node_id)
        if node.lock_ref == 0 and not node.children:
            self._sync_leaf_status(node, now_ms)

    def touch_node(self, node: RadixNode, now_ms: float, session_id: str, priority: int) -> None:
        prev_count = node.access_count
        node.access_count = prev_count + 1
        dt = now_ms - node.last_access_ms
        if dt < 1.0:
            dt = 1.0
        node.freq_ema = node.freq_ema * _exp(-dt / 800.0) + 1.0
        node.last_access_ms = now_ms
        if session_id != node.owner_session_id:
            ex = node._extra_sessions
            if ex is None:
                node._extra_sessions = {session_id}
                node.share_count = 2
            elif session_id not in ex:
                ex.add(session_id)
                node.share_count += 1
        if priority > node.owner_priority:
            node.owner_priority = priority
        if self._is_slru:
            if node.slru_protected:
                self._slru_protected_order.move_to_end(node.node_id)
            elif prev_count >= 1:
                node.slru_protected = True
                self._slru_protected_order[node.node_id] = node
                self._slru_protected_count += 1
                cap = self._slru_protected_cap()
                while self._slru_protected_count > cap and self._slru_protected_order:
                    _, victim = self._slru_protected_order.popitem(last=False)
                    victim.slru_protected = False
                    self._slru_protected_count -= 1
                    if victim.lock_ref == 0 and victim.node_id in self._evictable_leaves:
                        self._sync_leaf_status(victim, now_ms)
        if node.lock_ref == 0 and node.node_id in self._evictable_leaves:
            self._sync_leaf_status(node, now_ms)

    def touch_pinned_nodes_batch(
        self,
        nodes: Sequence[RadixNode],
        now_ms: float,
        session_id: str,
        priority: int,
    ) -> None:
        """Batch-touch already-pinned matched prefix nodes (skips impossible evictable-leaf checks)."""
        if self._is_slru:
            touch_fn = self.touch_node
            for node in nodes:
                touch_fn(node, now_ms, session_id, priority)
            return
        exp_fn = _exp
        for node in nodes:
            node.access_count += 1
            dt = now_ms - node.last_access_ms
            if dt < 1.0:
                dt = 1.0
            node.freq_ema = node.freq_ema * exp_fn(-dt / 800.0) + 1.0
            node.last_access_ms = now_ms
            if session_id != node.owner_session_id:
                ex = node._extra_sessions
                if ex is None:
                    node._extra_sessions = {session_id}
                    node.share_count = 2
                elif session_id not in ex:
                    ex.add(session_id)
                    node.share_count += 1
            if priority > node.owner_priority:
                node.owner_priority = priority

    def s3_radix_score(self, node: RadixNode, now_ms: float) -> tuple[int, float, float, int]:
        """Principled S3-Radix retention score (min() evicts lowest score first).

        - Tier 0: completed unshared terminal sessions (evict deepest leaf first).
        - Tier 1: idle/stale single-turn or abandoned zombie sessions.
        - Tier 2: active/tool-waiting sessions and multi-session shared radix trunks,
          weighted by online session-slope reuse hazard, branching share count,
          logarithmic depth recomputation cost, and priority.
        """
        sess = self.sessions.get(node.owner_session_id)
        shared_n = node.share_count
        is_shared = shared_n > 1

        # Tier 0: Completed & non-shared terminal session leaves drain immediately (deepest first).
        if sess is not None and sess.status == "COMPLETED" and not is_shared:
            return (0, -float(node.depth), node.last_access_ms, node.insert_seq)

        age_ms = now_ms - node.last_access_ms
        if age_ms < 0.0:
            age_ms = 0.0
        if sess is not None and (sess.status == "WAITING_TOOL" or sess.status == "ACTIVE"):
            if self._use_client_wait_hint and sess.client_wait_hint_ms > 0.0:
                est_wait = sess.client_wait_hint_ms
            elif sess.think_time_obs > 0:
                est_wait = sess.think_time_ema_ms
            else:
                est_wait = self.global_think_ema_ms

            is_waiting = sess.status == "WAITING_TOOL"
            elapsed_wait = (now_ms - sess.last_finish_ms) if is_waiting else 0.0
            if elapsed_wait < 0.0:
                elapsed_wait = 0.0
            # Zombie protection: demote unshared sessions that exceed causal TTL or expected think time
            ttl_override = self.config.idle_session_ttl_ms
            zombie_thresh = ttl_override if ttl_override > 0.0 else (1200.0 if 3.5 * est_wait < 1200.0 else 3.5 * est_wait)
            if is_waiting and not is_shared and elapsed_wait > zombie_thresh:
                denom = 300.0 if est_wait < 300.0 else est_wait
                decay = _exp(-(elapsed_wait - est_wait) / denom)
                return (1, decay * (1.0 + 0.15 * node.freq_ema), node.last_access_ms, node.insert_seq)

            remaining_ms = est_wait - elapsed_wait
            if remaining_ms < 0.0:
                remaining_ms = 0.0
            tau = 160.0 if est_wait < 160.0 else est_wait
            # Bounded unimodal reuse hazard: stays high for live waiting sessions, peaks at deadline
            reuse_prob = (0.40 + 0.60 * _exp(-remaining_ms / tau)) if is_waiting else 1.0

            growth_ratio = sess.prompt_growth_ema / 256.0
            if growth_ratio < 0.0:
                growth_ratio = 0.0
            elif growth_ratio > 1.5:
                growth_ratio = 1.5
            slope_bonus = 1.0 + growth_ratio
            tc = sess.turns_completed
            turn_momentum = 1.0 + 0.14 * (8 if tc > 8 else tc)
            share_mult = 1.0 + 4.0 * (shared_n - 1) + (3.0 * sess.child_count if sess.child_count > 0 else 0.0)
            d = node.depth
            depth_cost = 1.0 + 0.35 * (_LOG2_1P[d] if d < 4096 else math.log2(1.0 + d))
            freq_mult = 1.0 + 0.25 * _log1p(node.freq_ema)
            p_ex = node.owner_priority - 1
            prio_mult = 1.0 + 1.35 * (p_ex if p_ex > 0 else 0)
            prefetch_shield = 8.0 if (node.prefetched and node.ready_at_ms >= now_ms - 80.0) else 0.0

            value = (
                reuse_prob * slope_bonus * turn_momentum * share_mult * depth_cost * freq_mult * prio_mult
                + prefetch_shield
            )
            return (2, value, node.last_access_ms, node.insert_seq)

        # Shared multi-session trunk (system prompt / shared RAG doc / swarm parent trunk)
        if is_shared:
            recency_decay = _exp(-age_ms / 2500.0)
            d = node.depth
            depth_cost = 1.0 + 0.30 * (_LOG2_1P[d] if d < 4096 else math.log2(1.0 + d))
            p_ex = node.owner_priority - 1
            prio_mult = 1.0 + 0.35 * (p_ex if p_ex > 0 else 0)
            value = (
                (3.0 * shared_n) * (0.4 + 0.6 * recency_decay) * depth_cost * prio_mult
                * (1.0 + 0.25 * _log1p(node.freq_ema))
            )
            return (2, value, node.last_access_ms, node.insert_seq)

        # Tier 1: Idle / one-shot unshared blocks
        recency_decay = _exp(-age_ms / 600.0)
        p_ex = node.owner_priority - 1
        value = recency_decay * (1.0 + 0.2 * node.freq_ema) * (1.0 + 0.15 * (p_ex if p_ex > 0 else 0))
        return (1, value, node.last_access_ms, node.insert_seq)

    def _pop_valid_from_heap(self, heap: list[tuple[Any, ...]], pop: bool) -> tuple[RadixNode | None, tuple[Any, ...] | None]:
        leaves = self._evictable_leaves
        while heap:
            entry = heap[0]
            node = leaves.get(entry[-2])
            if node is not None and node.version == entry[-1]:
                if pop:
                    _heappop(heap)
                return node, entry
            _heappop(heap)
        return None, None

    def _pop_valid_from_native(self, nheap: Any, pop: bool) -> RadixNode | None:
        leaves = self._evictable_leaves
        while True:
            nid = nheap.pop_min() if pop else nheap.peek_min()
            if nid < 0:
                return None
            node = leaves.get(nid)
            if node is not None:
                return node
            if not pop:
                nheap.pop_min()

    def _refresh_s3_tier2(self, now_ms: float) -> None:
        """Lazily refresh Tier-2 time-dependent hazard scores at bounded cadence (O(N) heapify)."""
        self._s3_last_refresh_ms = now_ms
        score_fn = self.s3_radix_score
        if self.native_heap_active:
            self._native_s3_t0.clear()
            self._native_s3_t1.clear()
            self._native_s3_t2.clear()
            for node in self._evictable_leaves.values():
                tier, rank, last_acc, seq = score_fn(node, now_ms)
                node.version += 1
                if tier == 0:
                    self._native_s3_t0.upsert(node.node_id, rank, last_acc, seq)
                elif tier == 1:
                    self._native_s3_t1.upsert(node.node_id, rank, last_acc, seq)
                else:
                    self._native_s3_t2.upsert(node.node_id, rank, last_acc, seq)
            return

        t0: list[tuple[float, float, int, int, int]] = []
        t1: list[tuple[float, float, int, int, int]] = []
        t2: list[tuple[float, float, int, int, int]] = []
        for node in self._evictable_leaves.values():
            tier, rank, last_acc, seq = score_fn(node, now_ms)
            ver = node.version + 1
            node.version = ver
            entry = (rank, last_acc, seq, node.node_id, ver)
            if tier == 0:
                t0.append(entry)
            elif tier == 1:
                t1.append(entry)
            else:
                t2.append(entry)
        _heapify(t0)
        _heapify(t1)
        _heapify(t2)
        self._s3_t0_heap = t0
        self._s3_t1_heap = t1
        self._s3_t2_heap = t2

    def _select_victim(self, now_ms: float, pop: bool) -> tuple[RadixNode | None, int]:
        """Select lowest-value evictable leaf in O(log L) amortized time; returns (node, tier)."""
        if not self._evictable_leaves:
            return None, -1

        if self.native_heap_active:
            if self._use_static_heap:
                node = self._pop_valid_from_native(self._native_leaf_heap, pop=pop)
                return node, 1
            if self._is_tlru:
                oldest = self._pop_valid_from_native(self._native_leaf_heap, pop=False)
                if oldest is not None and (now_ms - oldest.last_access_ms) > self.config.tlru_ttl_ms:
                    if pop:
                        self._native_leaf_heap.pop_min()
                        self._native_tlru_lfu_heap.remove(oldest.node_id)
                    return oldest, 0
                lfu_node = self._pop_valid_from_native(self._native_tlru_lfu_heap, pop=pop)
                if lfu_node is not None:
                    if pop:
                        self._native_leaf_heap.remove(lfu_node.node_id)
                    return lfu_node, 1
                node = self._pop_valid_from_native(self._native_leaf_heap, pop=pop)
                return node, 1
            # S3_RADIX native
            node = self._pop_valid_from_native(self._native_s3_t0, pop=pop)
            if node is not None:
                return node, 0
            node = self._pop_valid_from_native(self._native_s3_t1, pop=pop)
            if node is not None:
                return node, 1
            if now_ms - self._s3_last_refresh_ms >= 25.0:
                self._refresh_s3_tier2(now_ms)
                node = self._pop_valid_from_native(self._native_s3_t0, pop=pop)
                if node is not None:
                    return node, 0
                node = self._pop_valid_from_native(self._native_s3_t1, pop=pop)
                if node is not None:
                    return node, 1
            node = self._pop_valid_from_native(self._native_s3_t2, pop=pop)
            if node is not None:
                return node, 2
            self._refresh_s3_tier2(now_ms)
            for tier_idx, nh in ((0, self._native_s3_t0), (1, self._native_s3_t1), (2, self._native_s3_t2)):
                node = self._pop_valid_from_native(nh, pop=pop)
                if node is not None:
                    return node, tier_idx
            return None, -1

        leaves = self._evictable_leaves
        heappop = _heappop
        if self._use_static_heap:
            h = self._leaf_heap
            while h:
                entry = h[0]
                node = leaves.get(entry[-2])
                if node is not None and node.version == entry[-1]:
                    if pop:
                        heappop(h)
                    return node, 1
                heappop(h)
            return None, -1

        if self._is_tlru:
            # Two-heap O(log L) TLRU: check oldest leaf for TTL expiry first, else evict LFU among fresh
            oldest, _ = self._pop_valid_from_heap(self._leaf_heap, pop=False)
            if oldest is not None and (now_ms - oldest.last_access_ms) > self.config.tlru_ttl_ms:
                if pop:
                    heappop(self._leaf_heap)
                return oldest, 0
            lfu_node, _ = self._pop_valid_from_heap(self._tlru_lfu_heap, pop=pop)
            if lfu_node is not None:
                return lfu_node, 1
            node, _ = self._pop_valid_from_heap(self._leaf_heap, pop=pop)
            return node, 1

        # S3_RADIX: O(log L) tiered heap (Tier 0 dead -> Tier 1 cold -> Tier 2 active/shared)
        h0 = self._s3_t0_heap
        while h0:
            entry = h0[0]
            node = leaves.get(entry[3])
            if node is not None and node.version == entry[4]:
                if pop:
                    heappop(h0)
                return node, 0
            heappop(h0)
        h1 = self._s3_t1_heap
        while h1:
            entry = h1[0]
            node = leaves.get(entry[3])
            if node is not None and node.version == entry[4]:
                if pop:
                    heappop(h1)
                return node, 1
            heappop(h1)
        if now_ms - self._s3_last_refresh_ms >= 25.0:
            self._refresh_s3_tier2(now_ms)
            h0 = self._s3_t0_heap
            while h0:
                entry = h0[0]
                node = leaves.get(entry[3])
                if node is not None and node.version == entry[4]:
                    if pop:
                        heappop(h0)
                    return node, 0
                heappop(h0)
            h1 = self._s3_t1_heap
            while h1:
                entry = h1[0]
                node = leaves.get(entry[3])
                if node is not None and node.version == entry[4]:
                    if pop:
                        heappop(h1)
                    return node, 1
                heappop(h1)
        h2 = self._s3_t2_heap
        while h2:
            entry = h2[0]
            node = leaves.get(entry[3])
            if node is not None and node.version == entry[4]:
                if pop:
                    heappop(h2)
                return node, 2
            heappop(h2)
        # Safety fallback if heaps ever emptied while leaves exist
        self._refresh_s3_tier2(now_ms)
        for tier_idx, h in ((0, self._s3_t0_heap), (1, self._s3_t1_heap), (2, self._s3_t2_heap)):
            node, _ = self._pop_valid_from_heap(h, pop=pop)
            if node is not None:
                return node, tier_idx
        return None, -1

    def flush_offloads(self, now_ms: float) -> None:
        """Commit staged evicted/preempted/write-through blocks in one coalesced DMA transfer per tier."""
        d2h_q = self._pending_d2h_blocks
        nvme_q = self._pending_nvme_blocks
        if not d2h_q and not nvme_q:
            return
        if d2h_q:
            l2_store = self.l2_store
            l2_cap = self._l2_cap
            has_l3 = self._l3_cap > 0
            is_s3 = self._is_s3
            l2_dead_q = self._l2_dead_queue
            l2_by_sess = self._l2_by_session
            root_ph = self.root.prefix_hash
            batch_tokens = len(d2h_q) * self._page_size
            cross_busy = self.pcie_h2d.queue_delay_ms(now_ms) > 0.0
            source_ready = now_ms
            for node in d2h_q:
                if node.ready_at_ms > source_ready:
                    source_ready = node.ready_at_ms
            ready_ms, _ = self.pcie_d2h.schedule(source_ready, batch_tokens, cross_busy=cross_busy)
            off_cls = OffloadedBlock
            l2_get = l2_store.get
            l2_pop = l2_store.pop
            l2_move = l2_store.move_to_end
            l2_popitem = l2_store.popitem
            l2_ev = 0
            l1_off = 0
            for node in d2h_q:
                ph = node.prefix_hash
                if ph in l2_store:
                    l2_move(ph)
                    continue
                if len(l2_store) >= l2_cap:
                    purged_dead = False
                    if is_s3 and l2_dead_q:
                        while l2_dead_q:
                            d_ph = l2_dead_q.popleft()
                            d_blk = l2_get(d_ph)
                            if d_blk is not None and d_blk.session_refs_count <= 1:
                                l2_pop(d_ph)
                                l2_ev += 1
                                purged_dead = True
                                break
                    if not purged_dead:
                        _, evicted_l2 = l2_popitem(last=False)
                        l2_ev += 1
                        if has_l3:
                            nvme_q.append(evicted_l2)
                parent = node.parent
                l2_store[ph] = off_cls(
                    ph,
                    parent.prefix_hash if parent is not None else root_ph,
                    node.block_key,
                    node.depth,
                    node.owner_session_id,
                    node.owner_priority,
                    node.share_count,
                    now_ms,
                    ready_ms,
                )
                if is_s3 and node.share_count <= 1:
                    s_set = l2_by_sess.get(node.owner_session_id)
                    if s_set is None:
                        l2_by_sess[node.owner_session_id] = {ph}
                    else:
                        s_set.add(ph)
                l1_off += 1
            self.l2_evictions += l2_ev
            self.l1_to_l2_offloads += l1_off
            d2h_q.clear()

        if nvme_q and self._l3_cap > 0:
            l3_store = self.l3_store
            l3_cap = self._l3_cap
            ps = self._page_size
            # Flush already-ready pages while later D2H batches are still running.
            # Keep LRU insertion order separate from DMA scheduling order.
            batches: dict[float, int] = {}
            for blk in nvme_q:
                start = blk.ready_at_ms if blk.ready_at_ms > now_ms else now_ms
                batches[start] = batches.get(start, 0) + ps
            nvme_sched = self.nvme.schedule
            completion = {t: nvme_sched(t, batches[t])[0] for t in sorted(batches)}
            l3_move = l3_store.move_to_end
            l3_popitem = l3_store.popitem
            l3_ev = 0
            l2_off = 0
            for blk in nvme_q:
                ph = blk.prefix_hash
                if ph in l3_store:
                    l3_move(ph)
                    continue
                if len(l3_store) >= l3_cap:
                    l3_popitem(last=False)
                    l3_ev += 1
                blk.last_access_ms = now_ms
                blk.ready_at_ms = completion[blk.ready_at_ms if blk.ready_at_ms > now_ms else now_ms]
                l3_store[ph] = blk
                l2_off += 1
            self.l3_evictions += l3_ev
            self.l2_to_l3_offloads += l2_off
            nvme_q.clear()

        self.update_peaks()

    def proactive_write_through_to_l2(self, nodes: Sequence[RadixNode], now_ms: float) -> int:
        """Mooncake-style non-thrashing async mirror of ready KV blocks to L2 DRAM/RDMA pool."""
        l2_cap = self.config.l2_capacity_blocks
        if l2_cap <= 0 or not nodes:
            return 0
        staged = 0
        l2_store = self.l2_store
        # Only proactively mirror multi-turn/shared blocks while L2 has ample slack (>=50% free)
        # so proactive mirrors never evict cold reactive-eviction spills from L2.
        free_slack = max(0, (l2_cap // 2) - len(l2_store))
        if free_slack <= 0:
            return 0
        for node in nodes:
            if staged >= free_slack:
                break
            if node.ready_at_ms == math.inf:
                continue
            if node.prefix_hash in l2_store:
                l2_store.move_to_end(node.prefix_hash)
                continue
            self._pending_d2h_blocks.append(node)
            staged += 1
        if staged > 0:
            self.proactive_l2_write_through_blocks += staged
            self.flush_offloads(now_ms)
        return staged

    def cancel_unpublished_leaf(self, node: RadixNode) -> None:
        """Drop a producer's unfinished reservation on preemption, never spill it."""
        assert not node.children and node.lock_ref == 0 and node.ready_at_ms == math.inf
        parent = node.parent
        assert parent is not None
        del parent.children[node.block_key]
        del self.nodes[node.node_id]
        popped = self._evictable_leaves.pop(node.node_id, None)
        if popped is not None:
            if self._is_s3:
                bucket = self._leaves_by_session.get(popped.owner_session_id)
                if bucket is not None:
                    bucket.pop(node.node_id, None)
            if self.native_heap_active:
                self._native_remove_leaf(node.node_id)
        if parent.node_id != 0 and not parent.children and parent.lock_ref == 0:
            self._sync_leaf_status(parent, parent.last_access_ms)

    def stage_offload_to_l2(self, node: RadixNode, force: bool = False) -> None:
        if self.config.l2_capacity_blocks <= 0:
            return
        if not force:
            sess = self.sessions.get(node.owner_session_id)
            if sess is not None and sess.status == "COMPLETED" and node.share_count <= 1:
                return
        self._pending_d2h_blocks.append(node)

    def evict_one_leaf(self, now_ms: float) -> bool:
        victim, _ = self._select_victim(now_ms, pop=True)
        if victim is None:
            return False
        vid = victim.node_id
        self._evictable_leaves.pop(vid, None)
        if self._is_s3:
            bucket = self._leaves_by_session.get(victim.owner_session_id)
            if bucket is not None:
                bucket.pop(vid, None)
        if self.native_heap_active:
            self._native_remove_leaf(vid)
        if victim.prefetched:
            self.prefetch_wasted_blocks += 1
        if victim.slru_protected:
            self._slru_protected_order.pop(vid, None)
            c = self._slru_protected_count - 1
            self._slru_protected_count = c if c > 0 else 0
        parent = victim.parent
        if parent is not None:
            parent.children.pop(victim.block_key, None)
            if parent.node_id != 0 and not parent.children and parent.lock_ref == 0:
                self._sync_leaf_status(parent, now_ms)
        self.nodes.pop(vid, None)
        self.l1_evictions += 1
        if self._async_offload:
            # Clean-page eviction (SGLang HiCache semantics): if an untouched prefetched block
            # still has its clean copy in L2 DRAM, drop from L1 without wasting PCIe D2H writeback!
            if victim.prefetched and victim.prefix_hash in self.l2_store:
                self.l2_store.move_to_end(victim.prefix_hash)
            elif victim.share_count > 1:
                self._pending_d2h_blocks.append(victim)
            else:
                sess = self.sessions.get(victim.owner_session_id)
                if sess is None or sess.status != "COMPLETED":
                    self._pending_d2h_blocks.append(victim)
        return True

    def ensure_free_blocks(self, needed: int, now_ms: float) -> bool:
        cap_avail = self._l1_cap - self.active_private_blocks
        nodes = self.nodes
        if cap_avail - len(nodes) >= needed:
            return True
        evict_fn = self.evict_one_leaf
        while cap_avail - len(nodes) < needed:
            if not evict_fn(now_ms):
                if self._pending_d2h_blocks:
                    self.flush_offloads(now_ms)
                return False
        if self._pending_d2h_blocks:
            self.flush_offloads(now_ms)
        return True

    def match_l1_prefix(self, block_keys: Sequence[int], *, now_ms: float | None = None) -> list[RadixNode]:
        """Find resident reservations, or just the readable prefix when given a clock."""
        matched: list[RadixNode] = []
        cur = self.root
        for bk in block_keys:
            nxt = cur.children.get(bk)
            if nxt is None or (now_ms is not None and nxt.ready_at_ms > now_ms):
                break
            matched.append(nxt)
            cur = nxt
        return matched

    def insert_node(
        self,
        parent: RadixNode,
        block_key: int,
        now_ms: float,
        session_id: str,
        priority: int,
        pin: bool,
        prefetched: bool = False,
        ready_at_ms: float = 0.0,
    ) -> RadixNode:
        existing = parent.children.get(block_key)
        if existing is not None:
            self.touch_node(existing, now_ms, session_id, priority)
            if pin:
                self.pin_node(existing)
            return existing

        if parent.node_id != 0 and not parent.children:
            popped = self._evictable_leaves.pop(parent.node_id, None)
            if popped is not None:
                if self._is_s3:
                    bucket = self._leaves_by_session.get(popped.owner_session_id)
                    if bucket is not None:
                        bucket.pop(parent.node_id, None)
                if self.native_heap_active:
                    self._native_remove_leaf(parent.node_id)

        self._node_seq += 1
        ph = chain_block_hash(parent.prefix_hash, block_key)
        seq = self._node_seq
        node = RadixNode(
            seq,
            block_key,
            ph,
            parent.depth + 1,
            parent,
            {},
            1 if pin else 0,
            now_ms,
            seq,
            1,
            1.0,
            False,
            session_id,
            priority,
            1,
            None,
            0,
            prefetched,
            ready_at_ms,
        )
        parent.children[block_key] = node
        self.nodes[node.node_id] = node
        if pin:
            self._pinned_nodes_count += 1
        else:
            self._sync_leaf_status(node, now_ms)
        return node

    def insert_chain_pinned(
        self,
        start_parent: RadixNode,
        block_keys: Sequence[int],
        now_ms: float,
        session_id: str,
        priority: int,
    ) -> list[RadixNode]:
        """Fast-path batch insertion of contiguous newly pinned prompt KV blocks."""
        out: list[RadixNode] = []
        cur = start_parent
        nodes = self.nodes
        leaves = self._evictable_leaves
        seq = self._node_seq
        mask = _MASK64
        added_pinned = 0
        native_on = self.native_heap_active
        is_s3 = self._is_s3
        by_sess = self._leaves_by_session
        node_cls = RadixNode
        for bk in block_keys:
            existing = cur.children.get(bk)
            if existing is not None:
                self._node_seq = seq
                self._pinned_nodes_count += added_pinned
                added_pinned = 0
                self.touch_node(existing, now_ms, session_id, priority)
                self.pin_node(existing)
                cur = existing
                out.append(existing)
                continue
            if cur.node_id != 0 and not cur.children:
                popped = leaves.pop(cur.node_id, None)
                if popped is not None:
                    if is_s3:
                        bucket = by_sess.get(popped.owner_session_id)
                        if bucket is not None:
                            bucket.pop(cur.node_id, None)
                    if native_on:
                        self._native_remove_leaf(cur.node_id)
            seq += 1
            # Inline bit-exact chain_block_hash(cur.prefix_hash, bk)
            z = (((cur.prefix_hash * 0xD6E8FEB86659FD93) ^ bk ^ 0xA0761D6478BD642F) + 0x9E3779B97F4A7C15) & mask
            z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & mask
            z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & mask
            ph = (z ^ (z >> 31)) & mask
            node = node_cls(
                seq,
                bk,
                ph,
                cur.depth + 1,
                cur,
                {},
                1,
                now_ms,
                seq,
                1,
                1.0,
                False,
                session_id,
                priority,
                1,
                None,
                0,
                False,
                0.0,
            )
            cur.children[bk] = node
            nodes[seq] = node
            added_pinned += 1
            cur = node
            out.append(node)
        self._node_seq = seq
        self._pinned_nodes_count += added_pinned
        return out

    def probe_and_reload_tiers(
        self,
        start_node: RadixNode,
        remaining_keys: Sequence[int],
        now_ms: float,
    ) -> tuple[int, int, float, float]:
        """Inspect contiguous L2/L3 hits and schedule coalesced DMA reloads when faster than recompute."""
        if not remaining_keys or (self.config.l2_capacity_blocks <= 0 and self.config.l3_capacity_blocks <= 0):
            return 0, 0, 0.0, 0.0

        l2_hashes: list[int] = []
        l3_hashes: list[int] = []
        l2_max_ready = now_ms
        l3_max_ready = now_ms
        probe_hash = start_node.prefix_hash

        for bk in remaining_keys:
            probe_hash = chain_block_hash(probe_hash, bk)
            blk_l2 = self.l2_store.get(probe_hash)
            if blk_l2 is not None:
                l2_hashes.append(probe_hash)
                if blk_l2.ready_at_ms > l2_max_ready:
                    l2_max_ready = blk_l2.ready_at_ms
                continue
            blk_l3 = self.l3_store.get(probe_hash)
            if blk_l3 is not None:
                l3_hashes.append(probe_hash)
                if blk_l3.ready_at_ms > l3_max_ready:
                    l3_max_ready = blk_l3.ready_at_ms
                continue
            break

        if not l2_hashes and not l3_hashes:
            return 0, 0, 0.0, 0.0

        ps = self.config.page_size
        cross_busy = self.pcie_d2h.queue_delay_ms(now_ms) > 0.0
        l2_hits = 0
        l3_hits = 0
        pcie_stall_ms = 0.0
        nvme_stall_ms = 0.0

        # Cost-aware L2 reload: coalesce all contiguous L2 hits into ONE H2D DMA burst;
        # bypass L2 reload if PCIe queue congestion exceeds recomputation time.
        if l2_hashes:
            l2_toks = len(l2_hashes) * ps
            est_l2_ms = max(0.0, l2_max_ready - now_ms) + self.pcie_h2d.estimate_transfer_ms(
                max(now_ms, l2_max_ready), l2_toks, cross_busy=cross_busy
            )
            recomp_ms = l2_toks / self.config.prefill_tokens_per_ms
            if est_l2_ms <= recomp_ms * 1.15:
                for h in l2_hashes:
                    self.l2_store.pop(h, None)
                ready_ms, _ = self.pcie_h2d.schedule(max(now_ms, l2_max_ready), l2_toks, cross_busy=cross_busy)
                l2_hits = len(l2_hashes)
                self.l2_reload_blocks += l2_hits
                pcie_stall_ms = max(0.0, ready_ms - now_ms)
            else:
                # If L2 prefix skipped due to congestion, stop contiguous chain here
                return 0, 0, 0.0, 0.0

        # Cost-aware L3 NVMe reload -> L2 DRAM -> L1 HBM (only if net beneficial vs recompute)
        if l3_hashes:
            l3_toks = len(l3_hashes) * ps
            est_nvme = max(0.0, l3_max_ready - now_ms) + self.nvme.estimate_transfer_ms(
                max(now_ms, l3_max_ready), l3_toks
            )
            est_total = est_nvme + self.pcie_h2d.estimate_transfer_ms(now_ms + est_nvme, l3_toks, cross_busy=cross_busy)
            recomp_ms = l3_toks / self.config.prefill_tokens_per_ms
            if est_total <= recomp_ms * 1.25:
                for h in l3_hashes:
                    self.l3_store.pop(h, None)
                l2_ready, _ = self.nvme.schedule(max(now_ms, l3_max_ready), l3_toks)
                l1_ready, _ = self.pcie_h2d.schedule(l2_ready, l3_toks, cross_busy=cross_busy)
                l3_hits = len(l3_hashes)
                self.l3_reload_blocks += l3_hits
                nvme_stall_ms = max(0.0, l2_ready - now_ms)
                pcie_stall_ms = max(pcie_stall_ms, max(0.0, l1_ready - now_ms))

        return l2_hits, l3_hits, pcie_stall_ms, nvme_stall_ms

    def try_deadline_prefetch(
        self,
        session_id: str,
        block_keys: Sequence[int],
        now_ms: float,
        *,
        reserved_decode_blocks: int = 0,
        recent_preemptions: int = 0,
    ) -> int:
        """Value-gated, PCIe-aware coalesced deadline prefetch from L2/L3 into L1 HBM.

        Strictly causal: observes only current HBM occupancy, live running decode headroom,
        current PCIe queue backlog, and past preemption/waste counters.
        """
        if not self.config.enable_prefetch:
            return 0
        if self.config.l2_capacity_blocks <= 0 and self.config.l3_capacity_blocks <= 0:
            return 0
        if self.pcie_h2d.queue_delay_ms(now_ms) > self.config.prefetch_max_pcie_queue_ms:
            return 0

        cap = self.config.l1_capacity_blocks
        # Active-decode headroom guard: reserve room for active running requests' decode growth
        # so speculative prefetch never triggers preemption cascades under memory bursts.
        if self.config.adaptive_prefetch_gate:
            eff_pinned = self.l1_pinned_blocks + max(0, reserved_decode_blocks)
            pinned_frac = 0.62 if recent_preemptions > 0 else 0.78
            if eff_pinned > int(pinned_frac * cap):
                return 0
        else:
            if self.l1_pinned_blocks > int(0.80 * cap):
                return 0

        matched = self.match_l1_prefix(block_keys)
        idx = len(matched)
        if any(node.ready_at_ms > now_ms for node in matched):
            return 0
        if idx >= len(block_keys):
            return 0

        # Scan contiguous L2/L3 prefix candidates first so we issue ONE batched DMA transfer
        cur = matched[-1] if matched else self.root
        cand_list: list[tuple[int, int, bool, OffloadedBlock]] = []  # (bk, hash, from_l2, blk)
        probe_hash = cur.prefix_hash
        for bk in block_keys[idx:]:
            probe_hash = chain_block_hash(probe_hash, bk)
            blk2 = self.l2_store.get(probe_hash)
            if blk2 is not None:
                cand_list.append((bk, probe_hash, True, blk2))
                continue
            blk3 = self.l3_store.get(probe_hash)
            if blk3 is not None:
                cand_list.append((bk, probe_hash, False, blk3))
                continue
            break

        if not cand_list:
            return 0

        # If prefetch requires evicting L1 blocks while D2H PCIe is already congested, skip it
        # (prevents colliding H2D prefetch with burst D2H spill traffic).
        if (
            self.config.adaptive_prefetch_gate
            and self.l1_free_blocks < len(cand_list)
            and self.pcie_d2h.queue_delay_ms(now_ms) > self.config.prefetch_max_pcie_queue_ms
        ):
            return 0

        temp_pinned: list[RadixNode] = []
        for node in matched:
            self.pin_node(node)
            temp_pinned.append(node)

        # Preserve explicit decode headroom when evicting for speculative prefetch
        min_free_keep = max(0, reserved_decode_blocks) if self.config.adaptive_prefetch_gate else 0
        accepted: list[tuple[int, int, bool, OffloadedBlock]] = []
        try:
            for item in cand_list:
                if self.l1_free_blocks <= min_free_keep:
                    victim, tier = self._select_victim(now_ms, pop=False)
                    if victim is None:
                        break
                    # Never thrash Tier-2 active/shared HBM blocks for speculative prefetch
                    if self.policy == HiSimPolicy.S3_RADIX and tier >= 2:
                        break
                    if not self.evict_one_leaf(now_ms):
                        break
                accepted.append(item)
                bk, ph, from_l2, blk = item
                if from_l2:
                    # Retain clean L2 backup so an unused prefetched page can drop without D2H writeback
                    if self.config.adaptive_prefetch_gate:
                        self.l2_store.move_to_end(ph)
                    else:
                        self.l2_store.pop(ph, None)
                else:
                    self.l3_store.pop(ph, None)
                node = self.insert_node(
                    cur,
                    bk,
                    now_ms,
                    session_id=session_id,
                    priority=max(2, blk.owner_priority),
                    pin=True,
                    prefetched=True,
                    ready_at_ms=now_ms,
                )
                cur = node
                temp_pinned.append(node)

            if accepted:
                ps = self.config.page_size
                l2_toks = sum(ps for _, _, f2, _ in accepted if f2)
                l3_toks = sum(ps for _, _, f2, _ in accepted if not f2)
                ready_ms = max(now_ms, max(blk.ready_at_ms for _, _, _, blk in accepted))
                if l3_toks > 0:
                    l2_r, _ = self.nvme.schedule(ready_ms, l3_toks)
                    ready_ms = max(ready_ms, l2_r)
                total_h2d = l2_toks + l3_toks
                if total_h2d > 0:
                    cross_busy = self.pcie_d2h.queue_delay_ms(ready_ms) > 0.0
                    h2d_r, _ = self.pcie_h2d.schedule(ready_ms, total_h2d, cross_busy=cross_busy)
                    ready_ms = h2d_r
                for node in temp_pinned[len(matched) :]:
                    node.ready_at_ms = ready_ms
                self.prefetch_issued_blocks += len(accepted)
                self.update_peaks()
            self.flush_offloads(now_ms)
        finally:
            for node in temp_pinned:
                self.unpin_node(node, now_ms)
        return len(accepted)

    def record_observed_think_time(self, sess: SessionTracker, actual_wait_ms: float) -> None:
        """Update causal online EWMA and MAD think-time estimators."""
        if actual_wait_ms <= 0.0:
            return
        if sess.think_time_obs == 0:
            sess.think_time_ema_ms = actual_wait_ms
            sess.think_time_mad_ms = 0.0
        else:
            err = abs(actual_wait_ms - sess.think_time_ema_ms)
            sess.think_time_mad_ms = 0.65 * sess.think_time_mad_ms + 0.35 * err
            sess.think_time_ema_ms = 0.65 * sess.think_time_ema_ms + 0.35 * actual_wait_ms
        sess.think_time_obs += 1
        if self.global_think_obs == 0:
            self.global_think_ema_ms = actual_wait_ms
        else:
            self.global_think_ema_ms = 0.90 * self.global_think_ema_ms + 0.10 * actual_wait_ms
        self.global_think_obs += 1
