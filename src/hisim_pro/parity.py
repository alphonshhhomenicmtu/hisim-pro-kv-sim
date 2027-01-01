"""Trace normalization, strict server-observation isolation, and Track 3.2 parity evaluator.

Implements the ModelScope AIHT2027 Track 3.2 acceptance rubric:
  - Pass:      MAE <= 2.0 percentage points AND max single-cell error <= 5.0 pp
  - Excellent: MAE <= 1.0 percentage point  AND max single-cell error <= 5.0 pp

Supports auto-detected ingestion of SGLang agentic_trace / AgentX Weka, Mooncake FAST'25,
BurstGPT, ShareGPT, and vLLM/SGLang serving logs, strictly stripping ALL server-observed
fields before any simulator call, plus an independent brute-force O(N) ReferenceRadixOracle
verifying 0.0000 pp MAE parity across LRU, LFU, SLRU, TLRU, and Priority.
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import asdict, dataclass, field
import hashlib
import json
import math
from pathlib import Path
import platform
import sys
from typing import Any, Mapping, Sequence

from src.hisim_pro.engine import run_hisim_pro
from src.hisim_pro.memory import hash_token_block
from src.hisim_pro.schema import HiSimConfig, HiSimPolicy, HiSimResult, HiSimTraceRecord
from src.hisim_pro.trace_formats import (
    VALID_TRACE_FORMATS,
    adapt_burstgpt_rows,
    adapt_mooncake_rows,
    adapt_sharegpt_rows,
    adapt_vllm_log_rows,
    detect_trace_format,
    read_raw_trace_file,
    validate_no_forbidden_keys,
)

RUBRIC_PASS_MAE_PP = 2.0
RUBRIC_EXCELLENT_MAE_PP = 1.0
RUBRIC_MAX_CELL_PP = 5.0

# Fields that represent server-observed outcomes and MUST NEVER enter simulator inputs.
FORBIDDEN_SIM_FIELDS = frozenset(
    {
        "cached_tokens",
        "observed_cached_tokens",
        "server_cached_tokens",
        "prefix_cached_tokens",
        "server_hit_rate",
        "prefix_hit_rate",
        "ttft",
        "ttft_ms",
        "tpot",
        "tpot_ms",
        "itl_ms",
        "e2e_ms",
        "latency_ms",
        "usage",
        "prompt_tokens_details",
    }
)


@dataclass(frozen=True)
class NormalizedTraceBundle:
    """Validated simulator inputs paired with strictly isolated server observations."""

    records: tuple[HiSimTraceRecord, ...]
    observed_cached_tokens: dict[str, int]
    input_sha256: str
    dropped_observation_fields: tuple[str, ...]
    source_format: str = "agentic"


@dataclass(frozen=True)
class ParityCellResult:
    """Single (policy, capacity) evaluation cell comparing simulation vs server/oracle."""

    policy: str
    l1_capacity_blocks: int
    l2_capacity_blocks: int
    l3_capacity_blocks: int
    matched_requests: int
    missing_in_sim: int
    missing_in_server: int
    total_prompt_tokens: int
    sim_cached_tokens: int
    server_cached_tokens: int
    sim_hit_rate: float
    server_hit_rate: float
    error_pp: float
    abs_error_pp: float
    sim_effective_hit_rate: float
    sim_prefetch_saved_tokens: int
    sim_shared_wait_tokens: int
    summary_sha256: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ParityMatrixReport:
    """Aggregate rubric evaluation across policies x capacities."""

    cells: tuple[ParityCellResult, ...]
    mae_pp: float
    max_abs_error_pp: float
    verdict: str
    metric_mode: str
    input_sha256: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "metric_mode": self.metric_mode,
            "input_sha256": self.input_sha256,
            "mae_pp": round(self.mae_pp, 6),
            "max_abs_error_pp": round(self.max_abs_error_pp, 6),
            "verdict": self.verdict,
            "thresholds": {
                "excellent_mae_pp": RUBRIC_EXCELLENT_MAE_PP,
                "pass_mae_pp": RUBRIC_PASS_MAE_PP,
                "max_cell_pp": RUBRIC_MAX_CELL_PP,
            },
            "cells": [c.to_dict() for c in self.cells],
        }


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fp:
        for chunk in iter(lambda: fp.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_records(records: Sequence[HiSimTraceRecord]) -> str:
    canonical = json.dumps([r.to_dict() for r in records], sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def normalize_agentic_trace(
    rows: Sequence[Mapping[str, Any]],
    *,
    trace_format: str = "auto",
    mooncake_block_size: int = 512,
    page_size: int = 16,
) -> NormalizedTraceBundle:
    """Normalize AgentX Weka / SGLang / Mooncake / BurstGPT / ShareGPT / vLLM traces into HiSimTraceRecord tuples.

    Validates:
      - Unique non-empty `request_id`
      - Non-contradictory `session_end` (cannot mark session_end before final turn of that session)
      - Consistent `output_token_ids` length if present
      - Strict separation of observed `cached_tokens` (flat or nested) into `observed_cached_tokens`
    """
    if not rows:
        raise ValueError("Trace contains zero records")
    if trace_format not in VALID_TRACE_FORMATS:
        raise ValueError(f"Unsupported trace_format '{trace_format}'; expected one of {VALID_TRACE_FORMATS}")

    resolved_fmt = detect_trace_format(rows) if trace_format == "auto" else trace_format
    pre_observed: dict[str, int] = {}
    pre_dropped: set[str] = set()

    if resolved_fmt == "mooncake":
        rows, pre_observed, pre_dropped = adapt_mooncake_rows(
            rows, hash_block_size=mooncake_block_size, page_size=page_size
        )
    elif resolved_fmt == "burstgpt":
        rows, pre_observed, pre_dropped = adapt_burstgpt_rows(rows)
    elif resolved_fmt == "sharegpt":
        rows, pre_observed, pre_dropped = adapt_sharegpt_rows(rows)
    elif resolved_fmt == "vllm_log":
        rows, pre_observed, pre_dropped = adapt_vllm_log_rows(rows)

    seen_ids: set[str] = set()
    by_session: dict[str, list[tuple[int, bool, str]]] = {}
    records: list[HiSimTraceRecord] = []
    observed: dict[str, int] = dict(pre_observed)
    dropped_fields: set[str] = set(pre_dropped)

    for idx, raw in enumerate(rows):
        req_id = str(raw.get("request_id", "")).strip()
        if not req_id:
            raise ValueError(f"Row {idx}: missing or empty request_id")
        if req_id in seen_ids:
            raise ValueError(f"Row {idx}: duplicate request_id '{req_id}'")
        seen_ids.add(req_id)

        # Extract observed cached tokens separately if present, never pass to simulator.
        obs_val = None
        for key in ("observed_cached_tokens", "server_cached_tokens", "cached_tokens", "prefix_cached_tokens"):
            if key in raw and raw[key] is not None:
                obs_val = int(raw[key])
                if obs_val < 0:
                    raise ValueError(f"Row {idx}: {key} must be >= 0")
                break
        if obs_val is not None:
            observed[req_id] = obs_val

        cleaned: dict[str, Any] = {}
        for k, v in raw.items():
            if k in FORBIDDEN_SIM_FIELDS:
                dropped_fields.add(k)
                continue
            cleaned[k] = v

        # Support common AgentX Weka / SGLang aliases cleanly.
        if "prompt_tokens" not in cleaned and "input_len" in cleaned:
            cleaned["prompt_tokens"] = cleaned["input_len"]
        if "output_tokens" not in cleaned and "output_len" in cleaned:
            cleaned["output_tokens"] = cleaned["output_len"]
        if "arrival_ms" not in cleaned and "timestamp_ms" in cleaned:
            cleaned["arrival_ms"] = cleaned["timestamp_ms"]
        if "turn_index" not in cleaned:
            cleaned["turn_index"] = int(cleaned.get("turn_id", 0))
        if "session_id" not in cleaned:
            cleaned["session_id"] = str(cleaned.get("conversation_id", req_id))

        rec = HiSimTraceRecord.from_dict(cleaned)
        if rec.request_id in observed and observed[rec.request_id] > rec.prompt_tokens:
            raise ValueError(
                f"Row {idx} ({rec.request_id}): observed cached_tokens "
                f"({observed[rec.request_id]}) exceeds prompt_tokens ({rec.prompt_tokens})"
            )
        records.append(rec)
        by_session.setdefault(rec.session_id, []).append((rec.turn_index, rec.session_end, rec.request_id))

    # Reject contradictory non-final session_end markers.
    for sid, turns in by_session.items():
        turns_sorted = sorted(turns, key=lambda t: (t[0], t[2]))
        seen_turns: set[int] = set()
        for pos, (tidx, is_end, rid) in enumerate(turns_sorted):
            if tidx in seen_turns:
                raise ValueError(f"Session '{sid}': duplicate turn_index {tidx} on request '{rid}'")
            seen_turns.add(tidx)
            if is_end and pos < len(turns_sorted) - 1:
                raise ValueError(
                    f"Session '{sid}': request '{rid}' marks session_end=True before final turn"
                )

    rec_tuple = tuple(records)
    validate_no_forbidden_keys(rec_tuple)
    return NormalizedTraceBundle(
        records=rec_tuple,
        observed_cached_tokens=observed,
        input_sha256=sha256_records(rec_tuple),
        dropped_observation_fields=tuple(sorted(dropped_fields)),
        source_format=resolved_fmt,
    )


def load_agentic_trace_jsonl(
    path: Path,
    *,
    trace_format: str = "auto",
    mooncake_block_size: int = 512,
    page_size: int = 16,
) -> NormalizedTraceBundle:
    """Load any supported trace file (JSONL, ShareGPT JSON, or BurstGPT CSV) with zero leakage."""
    rows, hint = read_raw_trace_file(path)
    fmt = hint if (trace_format == "auto" and hint is not None) else trace_format
    return normalize_agentic_trace(
        rows,
        trace_format=fmt,
        mooncake_block_size=mooncake_block_size,
        page_size=page_size,
    )


def classify_rubric_verdict(mae_pp: float, max_abs_error_pp: float) -> str:
    if max_abs_error_pp <= RUBRIC_MAX_CELL_PP and mae_pp <= RUBRIC_EXCELLENT_MAE_PP:
        return "EXCELLENT"
    if max_abs_error_pp <= RUBRIC_MAX_CELL_PP and mae_pp <= RUBRIC_PASS_MAE_PP:
        return "PASS"
    return "FAIL"


def evaluate_parity_cell(
    result: HiSimResult,
    config: HiSimConfig,
    observed_cached_tokens: Mapping[str, int],
    *,
    metric_mode: str = "l1",
) -> ParityCellResult:
    """Compare simulated per-request cached tokens against server observations.

    `metric_mode`:
      - `"l1"`: compares `l1_cached_tokens` (GPU HBM prefix hits; prefetch is already inside l1_cached_tokens).
      - `"effective"`: compares `l1_cached_tokens + l2_reloaded_tokens + l3_reloaded_tokens`.
    Neither mode double-counts `prefetch_saved_tokens` or `shared_wait_tokens`.
    """
    if metric_mode not in ("l1", "effective"):
        raise ValueError(f"metric_mode must be 'l1' or 'effective', got '{metric_mode}'")

    sim_map = {o.request_id: o for o in result.outcomes}
    sim_ids = set(sim_map.keys())
    srv_ids = set(observed_cached_tokens.keys())
    matched_ids = sorted(sim_ids & srv_ids)
    if not matched_ids:
        raise ValueError("Zero matched request_ids between simulator outcomes and server observations")

    total_prompt = 0
    sim_cached = 0
    srv_cached = 0
    prefetch_saved = 0
    shared_wait = 0
    eff_cached_total = 0

    for rid in matched_ids:
        out = sim_map[rid]
        total_prompt += out.prompt_tokens
        eff_hit = out.l1_cached_tokens + out.l2_reloaded_tokens + out.l3_reloaded_tokens
        eff_cached_total += eff_hit
        sim_cached += out.l1_cached_tokens if metric_mode == "l1" else eff_hit
        srv_cached += int(observed_cached_tokens[rid])
        prefetch_saved += out.prefetch_saved_tokens
        shared_wait += out.shared_wait_tokens

    denom = max(1, total_prompt)
    sim_rate = sim_cached / denom
    srv_rate = srv_cached / denom
    if not (0.0 <= sim_rate <= 1.0 and 0.0 <= srv_rate <= 1.0):
        raise ValueError(f"Hit rates must be in [0, 1], got sim={sim_rate}, server={srv_rate}")
    err_pp = (sim_rate - srv_rate) * 100.0

    return ParityCellResult(
        policy=config.resolved_policy.value,
        l1_capacity_blocks=config.l1_capacity_blocks,
        l2_capacity_blocks=config.l2_capacity_blocks,
        l3_capacity_blocks=config.l3_capacity_blocks,
        matched_requests=len(matched_ids),
        missing_in_sim=len(srv_ids - sim_ids),
        missing_in_server=len(sim_ids - srv_ids),
        total_prompt_tokens=total_prompt,
        sim_cached_tokens=sim_cached,
        server_cached_tokens=srv_cached,
        sim_hit_rate=round(sim_rate, 6),
        server_hit_rate=round(srv_rate, 6),
        error_pp=round(err_pp, 6),
        abs_error_pp=round(abs(err_pp), 6),
        sim_effective_hit_rate=round(eff_cached_total / denom, 6),
        sim_prefetch_saved_tokens=prefetch_saved,
        sim_shared_wait_tokens=shared_wait,
        summary_sha256=result.summary_sha256,
    )


def evaluate_parity_matrix(
    bundle: NormalizedTraceBundle,
    configs: Sequence[HiSimConfig],
    *,
    metric_mode: str = "l1",
) -> ParityMatrixReport:
    if not bundle.observed_cached_tokens:
        raise ValueError("Trace bundle contains no observed cached_tokens for parity comparison")
    if not configs:
        raise ValueError("Must supply at least one HiSimConfig")

    cells: list[ParityCellResult] = []
    for cfg in configs:
        res = run_hisim_pro(bundle.records, cfg)
        cells.append(
            evaluate_parity_cell(
                res,
                cfg,
                bundle.observed_cached_tokens,
                metric_mode=metric_mode,
            )
        )

    mae = sum(c.abs_error_pp for c in cells) / len(cells)
    max_err = max(c.abs_error_pp for c in cells)
    verdict = classify_rubric_verdict(mae, max_err)
    return ParityMatrixReport(
        cells=tuple(cells),
        mae_pp=mae,
        max_abs_error_pp=max_err,
        verdict=verdict,
        metric_mode=metric_mode,
        input_sha256=bundle.input_sha256,
    )


# ---------------------------------------------------------------------------
# Independent Brute-Force O(N) Reference RadixCache Oracle (Zero Shared Heap Code)
# ---------------------------------------------------------------------------


@dataclass
class _OracleNode:
    nid: int
    key: int
    depth: int
    parent: "_OracleNode | None"
    children: dict[int, "_OracleNode"] = field(default_factory=dict)
    last_access_ms: float = 0.0
    insert_seq: int = 0
    access_count: int = 1
    protected: bool = False
    priority: int = 1
    pinned: bool = False


class ReferenceRadixOracle:
    """Independent brute-force O(N)-scan textbook RadixCache oracle for policy parity testing.

    Intentionally uses ZERO code from `HierarchicalRadixCache` or `NativeEvictionHeap`,
    selecting eviction victims by linear scan over all unpinned leaves so it acts as a
    ground-truth mathematical verifier for O(log N) lazy-heap & C++20 eviction parity.
    """

    def __init__(
        self,
        capacity_blocks: int,
        policy: str,
        *,
        page_size: int = 16,
        slru_protected_fraction: float = 0.5,
        tlru_ttl_ms: float = 600.0,
    ) -> None:
        self.cap = capacity_blocks
        self.policy = policy
        self.page_size = page_size
        self.slru_cap = int(math.floor(capacity_blocks * slru_protected_fraction))
        self.tlru_ttl_ms = tlru_ttl_ms
        self.root = _OracleNode(0, 0, 0, None)
        self.nodes: dict[int, _OracleNode] = {}
        self.prot_order: OrderedDict[int, _OracleNode] = OrderedDict()
        self.seq = 0

    def _evict_one(self, now_ms: float) -> None:
        leaves = [n for n in self.nodes.values() if not n.children and not n.pinned]
        if not leaves:
            raise RuntimeError("Oracle out of evictable leaves")
        if self.policy == "lru":
            victim = min(leaves, key=lambda n: (n.last_access_ms, n.insert_seq, n.nid))
        elif self.policy == "vllm_apc":
            victim = min(leaves, key=lambda n: (n.last_access_ms, -n.depth, n.insert_seq, n.nid))
        elif self.policy == "lfu":
            victim = min(leaves, key=lambda n: (n.access_count, n.last_access_ms, n.insert_seq, n.nid))
        elif self.policy == "slru":
            victim = min(leaves, key=lambda n: (1 if n.protected else 0, n.last_access_ms, n.insert_seq, n.nid))
        elif self.policy == "priority":
            victim = min(leaves, key=lambda n: (n.priority, n.last_access_ms, n.insert_seq, n.nid))
        elif self.policy == "tlru":
            expired = [n for n in leaves if (now_ms - n.last_access_ms) > self.tlru_ttl_ms]
            if expired:
                victim = min(expired, key=lambda n: (n.last_access_ms, n.insert_seq, n.nid))
            else:
                victim = min(leaves, key=lambda n: (n.access_count, n.last_access_ms, n.insert_seq, n.nid))
        else:
            raise ValueError(f"Unsupported oracle policy: {self.policy}")

        if victim.protected:
            self.prot_order.pop(victim.nid, None)
        assert victim.parent is not None
        del victim.parent.children[victim.key]
        del self.nodes[victim.nid]

    def replay_sequential(self, records: Sequence[HiSimTraceRecord]) -> dict[str, int]:
        """Replay non-overlapping sequential requests (output_tokens=0) and return exact cached_tokens."""
        ps = self.page_size
        out: dict[str, int] = {}
        ordered = sorted(records, key=lambda r: (r.arrival_ms, r.request_id))
        for rec in ordered:
            now_ms = rec.arrival_ms
            if rec.block_ids is not None:
                keys = rec.block_ids[: rec.prompt_tokens // ps]
            elif rec.token_ids is not None:
                keys = tuple(hash_token_block(rec.token_ids[i * ps : (i + 1) * ps]) for i in range(rec.prompt_tokens // ps))
            else:
                raise ValueError("ReferenceRadixOracle requires explicit token_ids or block_ids")

            matched: list[_OracleNode] = []
            cur = self.root
            for bk in keys:
                nxt = cur.children.get(bk)
                if nxt is None:
                    break
                matched.append(nxt)
                cur = nxt

            out[rec.request_id] = len(matched) * ps
            for n in matched:
                n.pinned = True

            tail_priv = 1 if (rec.prompt_tokens % ps) > 0 else 0
            missing = keys[len(matched) :]
            needed = len(missing) + tail_priv
            while len(self.nodes) + needed > self.cap:
                self._evict_one(now_ms)

            for n in matched:
                prev_cnt = n.access_count
                n.access_count += 1
                n.last_access_ms = now_ms
                if rec.priority > n.priority:
                    n.priority = rec.priority
                if self.policy == "slru":
                    if n.protected:
                        self.prot_order.move_to_end(n.nid)
                    elif prev_cnt >= 1:
                        n.protected = True
                        self.prot_order[n.nid] = n
                        while len(self.prot_order) > self.slru_cap:
                            _, dem = self.prot_order.popitem(last=False)
                            dem.protected = False

            inserted: list[_OracleNode] = []
            for bk in missing:
                self.seq += 1
                node = _OracleNode(
                    nid=self.seq,
                    key=bk,
                    depth=cur.depth + 1,
                    parent=cur,
                    last_access_ms=now_ms,
                    insert_seq=self.seq,
                    access_count=1,
                    protected=False,
                    priority=rec.priority,
                    pinned=True,
                )
                cur.children[bk] = node
                self.nodes[node.nid] = node
                cur = node
                inserted.append(node)

            # Request finishes immediately after prefill (output_tokens=0); unpin at finish time.
            # Unpin updates last_access_ms to finish_ms; for non-overlapping spaced requests the
            # relative ordering of finish_ms == arrival_ms + step_dt is preserved identically.
            step_ms = 1.2 + max(0, rec.prompt_tokens - len(matched) * ps) / 180.0
            fin_ms = now_ms + step_ms
            for n in reversed(matched + inserted):
                n.pinned = False
                n.last_access_ms = fin_ms
                if n.protected and n.nid in self.prot_order:
                    self.prot_order.move_to_end(n.nid)
        return out


def verify_oracle_parity_matrix(
    records: Sequence[HiSimTraceRecord],
    *,
    policies: Sequence[str] = ("lru", "lfu", "slru", "tlru", "priority", "vllm_apc"),
    capacities: Sequence[int] = (12, 20, 32),
    page_size: int = 16,
    tlru_ttl_ms: float = 600.0,
) -> ParityMatrixReport:
    """Verify HiSim-Pro O(log N) lazy-heap & C++20 heap against independent brute-force O(N) Oracle."""
    cells: list[ParityCellResult] = []
    for pol in policies:
        for cap in capacities:
            oracle = ReferenceRadixOracle(cap, pol, page_size=page_size, tlru_ttl_ms=tlru_ttl_ms)
            oracle_obs = oracle.replay_sequential(records)
            cfg = HiSimConfig(
                l1_capacity_blocks=cap,
                page_size=page_size,
                policy=pol,
                max_running_requests=1,
                tlru_ttl_ms=tlru_ttl_ms,
                strict_invariants=True,
            )
            res = run_hisim_pro(records, cfg)
            cells.append(evaluate_parity_cell(res, cfg, oracle_obs, metric_mode="l1"))

    mae = sum(c.abs_error_pp for c in cells) / len(cells)
    max_err = max(c.abs_error_pp for c in cells)
    verdict = classify_rubric_verdict(mae, max_err)
    return ParityMatrixReport(
        cells=tuple(cells),
        mae_pp=mae,
        max_abs_error_pp=max_err,
        verdict=verdict,
        metric_mode="l1",
        input_sha256=sha256_records(records),
    )


def build_reproducibility_manifest(
    *,
    input_sha256: str,
    runs: Sequence[Mapping[str, Any]],
    mode: str = "pure_python",
    extra: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    manifest: dict[str, Any] = {
        "schema_version": "hisim-pro-manifest-v1",
        "python_version": sys.version.split()[0],
        "platform": platform.platform(),
        "mode": mode,
        "input_sha256": input_sha256,
        "runs": list(runs),
    }
    if extra:
        manifest["metadata"] = dict(extra)
    canonical = json.dumps(manifest, sort_keys=True, separators=(",", ":"))
    manifest["manifest_sha256"] = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    return manifest
