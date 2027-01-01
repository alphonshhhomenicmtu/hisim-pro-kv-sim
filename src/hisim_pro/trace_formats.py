"""Real-world LLM serving trace adapters with strict zero-leakage target stripping.

Supported formats (auto-detected or explicitly selected):
  1. `agentic`  — SGLang `agentic_trace` / AgentX Weka JSONL
  2. `mooncake` — Mooncake FAST'25 public trace JSONL (`timestamp`, `input_length`, `output_length`, `hash_ids`)
  3. `burstgpt` — BurstGPT CSV or JSONL (`Timestamp`, `Model`, `Request tokens`, `Response tokens`, `Log Type`)
  4. `sharegpt` — ShareGPT multi-turn conversation JSON or JSONL (`id`, `conversations`)
  5. `vllm_log` — vLLM / SGLang OpenAI-style serving logs (`usage.prompt_tokens`,
                  `usage.completion_tokens`, nested `usage.prompt_tokens_details.cached_tokens`)

Every adapter strips ALL observed server metrics (`cached_tokens`, `ttft`, `tpot`,
`itl_ms`, `e2e_ms`, nested `prompt_tokens_details`, etc.) into a separate ground-truth
observation map before constructing `HiSimTraceRecord` objects.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

from src.hisim_pro.memory import splitmix64, stable_str_hash64
from src.hisim_pro.schema import HiSimTraceRecord

VALID_TRACE_FORMATS: tuple[str, ...] = ("auto", "agentic", "mooncake", "burstgpt", "sharegpt", "vllm_log")


def _extract_observed_cached_tokens(raw: Mapping[str, Any]) -> tuple[int | None, list[str]]:
    """Extract server-observed cached_tokens from flat or nested OpenAI/vLLM/SGLang log rows."""
    dropped: list[str] = []
    obs_val: int | None = None

    for key in ("observed_cached_tokens", "server_cached_tokens", "cached_tokens", "prefix_cached_tokens"):
        if key in raw and raw[key] is not None:
            dropped.append(key)
            if obs_val is None:
                obs_val = int(raw[key])

    usage = raw.get("usage")
    if isinstance(usage, Mapping):
        dropped.append("usage")
        ptd = usage.get("prompt_tokens_details")
        if isinstance(ptd, Mapping) and ptd.get("cached_tokens") is not None:
            dropped.append("usage.prompt_tokens_details.cached_tokens")
            if obs_val is None:
                obs_val = int(ptd["cached_tokens"])
        elif usage.get("cached_tokens") is not None:
            dropped.append("usage.cached_tokens")
            if obs_val is None:
                obs_val = int(usage["cached_tokens"])

    ptd_top = raw.get("prompt_tokens_details")
    if isinstance(ptd_top, Mapping):
        dropped.append("prompt_tokens_details")
        if ptd_top.get("cached_tokens") is not None and obs_val is None:
            obs_val = int(ptd_top["cached_tokens"])

    if obs_val is not None and obs_val < 0:
        raise ValueError(f"Observed cached_tokens must be >= 0, got {obs_val}")
    return obs_val, dropped


def detect_trace_format(rows: Sequence[Mapping[str, Any]]) -> str:
    """Heuristically identify trace format from the first non-empty record."""
    if not rows:
        raise ValueError("Cannot detect trace format on empty input")
    first = rows[0]
    keys = set(first.keys())
    if "conversations" in keys:
        return "sharegpt"
    if "hash_ids" in keys or ("input_length" in keys and "output_length" in keys):
        return "mooncake"
    if "Request tokens" in keys or ("Timestamp" in keys and "Response tokens" in keys):
        return "burstgpt"
    if "usage" in keys or "completion_tokens" in keys or "prompt_tokens_details" in keys:
        return "vllm_log"
    return "agentic"


def expand_mooncake_hash_ids(
    hash_ids: Sequence[int],
    prompt_tokens: int,
    *,
    hash_block_size: int = 512,
    page_size: int = 16,
) -> tuple[int, ...]:
    """Expand coarse Mooncake block hash_ids (typically 512-tok blocks) into page_size sub-blocks.

    Preserves exact prefix identity: two requests sharing the first `k` Mooncake `hash_ids`
    will share the exact first `k * (hash_block_size // page_size)` simulator page keys!
    """
    if hash_block_size <= 0 or page_size <= 0:
        raise ValueError("hash_block_size and page_size must be > 0")
    n_full_pages = prompt_tokens // page_size
    if n_full_pages == 0:
        return ()
    if not hash_ids:
        return ()
    if hash_block_size == page_size:
        return tuple(splitmix64(int(h) + 0x9E3779B97F4A7C15) for h in hash_ids[:n_full_pages])
    sub_per_blk = max(1, hash_block_size // page_size)
    out: list[int] = []
    for hid in hash_ids:
        base = splitmix64(int(hid) ^ 0xA0761D6478BD642F)
        for s in range(sub_per_blk):
            if len(out) >= n_full_pages:
                return tuple(out)
            out.append(splitmix64(base + s * 0xD6E8FEB86659FD93))
    # Pad any remaining full pages deterministically from the last block hash if hash_ids was shorter
    tail_seed = out[-1] if out else 0x123456789ABCDEF0
    idx = 0
    while len(out) < n_full_pages:
        idx += 1
        out.append(splitmix64(tail_seed + idx * 0xBF58476D1CE4E5B9))
    return tuple(out)


def _deterministic_text_to_token_ids(text: str) -> list[int]:
    """Deterministic lightweight pseudo-tokenization (~1 token per word/4 chars) for ShareGPT text."""
    words = text.split()
    if not words:
        return [1]
    toks: list[int] = []
    for w in words:
        # Approximate BPE subword count for long tokens while staying 100% deterministic
        n_sub = max(1, (len(w) + 3) // 4)
        base = stable_str_hash64(w) & 0x3FFFFFFF
        for i in range(n_sub):
            toks.append(((base + i * 31) % 128_000) + 1)
    return toks


def adapt_mooncake_rows(
    rows: Sequence[Mapping[str, Any]],
    *,
    hash_block_size: int = 512,
    page_size: int = 16,
) -> tuple[list[dict[str, Any]], dict[str, int], set[str]]:
    """Convert Mooncake FAST'25 trace rows into canonical agentic dicts + isolated observations."""
    out: list[dict[str, Any]] = []
    obs: dict[str, int] = {}
    dropped: set[str] = set()
    t0: float | None = None
    for idx, raw in enumerate(rows):
        req_id = str(raw.get("request_id", f"mc-{idx:06d}")).strip() or f"mc-{idx:06d}"
        ts = float(raw.get("timestamp", raw.get("arrival_ms", 0.0)))
        if t0 is None:
            t0 = ts
        rel_ms = max(0.0, ts - t0)
        prompt_tok = int(raw.get("input_length", raw.get("prompt_tokens", 0)))
        output_tok = int(raw.get("output_length", raw.get("output_tokens", 0)))
        if prompt_tok <= 0:
            raise ValueError(f"Mooncake row {idx}: input_length must be > 0")
        raw_hashes = raw.get("hash_ids")
        block_ids: list[int] | None = None
        if raw_hashes is not None:
            block_ids = list(
                expand_mooncake_hash_ids(
                    [int(x) for x in raw_hashes],
                    prompt_tok,
                    hash_block_size=hash_block_size,
                    page_size=page_size,
                )
            )
        o_val, o_drop = _extract_observed_cached_tokens(raw)
        dropped.update(o_drop)
        if o_val is not None:
            obs[req_id] = o_val
        sid = str(raw.get("session_id", req_id))
        turn_idx = int(raw.get("turn_index", 0))
        rec: dict[str, Any] = {
            "request_id": req_id,
            "session_id": sid,
            "turn_index": turn_idx,
            "arrival_ms": rel_ms,
            "prompt_tokens": prompt_tok,
            "output_tokens": output_tok,
            "is_closed_loop": bool(raw.get("is_closed_loop", False)),
            "session_end": bool(raw.get("session_end", False)),
            "priority": int(raw.get("priority", 1)),
        }
        if block_ids is not None:
            rec["block_ids"] = block_ids
        out.append(rec)
    return out, obs, dropped


def adapt_burstgpt_rows(
    rows: Sequence[Mapping[str, Any]],
    *,
    timestamp_unit: str = "s",
) -> tuple[list[dict[str, Any]], dict[str, int], set[str]]:
    """Convert BurstGPT CSV/JSONL rows into canonical dicts.

    BurstGPT records timestamps in seconds (default); `Conversation log` entries share
    a conversation model prefix while `API log` entries are single-turn bursts.
    """
    scale = 1000.0 if timestamp_unit == "s" else 1.0
    out: list[dict[str, Any]] = []
    obs: dict[str, int] = {}
    dropped: set[str] = set()
    t0: float | None = None
    for idx, raw in enumerate(rows):
        req_id = str(raw.get("request_id", f"bgpt-{idx:06d}")).strip() or f"bgpt-{idx:06d}"
        ts_raw = float(raw.get("Timestamp", raw.get("timestamp", 0.0)))
        if t0 is None:
            t0 = ts_raw
        rel_ms = max(0.0, (ts_raw - t0) * scale)
        prompt_tok = int(raw.get("Request tokens", raw.get("prompt_tokens", 0)))
        output_tok = int(raw.get("Response tokens", raw.get("output_tokens", 0)))
        if prompt_tok <= 0:
            raise ValueError(f"BurstGPT row {idx}: Request tokens must be > 0")
        model_name = str(raw.get("Model", "default")).strip() or "default"
        log_type = str(raw.get("Log Type", "API log")).strip()
        is_conv = "conversation" in log_type.lower()
        o_val, o_drop = _extract_observed_cached_tokens(raw)
        dropped.update(o_drop)
        if o_val is not None:
            obs[req_id] = o_val
        out.append(
            {
                "request_id": req_id,
                "session_id": str(raw.get("session_id", req_id)),
                "turn_index": 0,
                "arrival_ms": rel_ms,
                "prompt_tokens": prompt_tok,
                "output_tokens": max(0, output_tok),
                "shared_prefix_id": f"burstgpt:{model_name}:{'conv' if is_conv else 'api'}",
                "shared_prefix_tokens": min(prompt_tok, 128 if is_conv else 32),
                "priority": 2 if is_conv else 1,
                "is_closed_loop": False,
                "session_end": True,
            }
        )
    return out, obs, dropped


def adapt_sharegpt_rows(
    rows: Sequence[Mapping[str, Any]],
    *,
    inter_session_ms: float = 35.0,
    default_think_ms: float = 180.0,
) -> tuple[list[dict[str, Any]], dict[str, int], set[str]]:
    """Convert ShareGPT multi-turn conversations into closed-loop traces with exact token_ids + output_token_ids."""
    out: list[dict[str, Any]] = []
    obs: dict[str, int] = {}
    dropped: set[str] = set()
    for s_idx, raw in enumerate(rows):
        sid = str(raw.get("id", raw.get("session_id", f"sharegpt-{s_idx:05d}"))).strip() or f"sharegpt-{s_idx:05d}"
        convs = raw.get("conversations")
        if not isinstance(convs, Sequence) or not convs:
            raise ValueError(f"ShareGPT row {s_idx}: missing non-empty 'conversations' list")

        # Pair human -> gpt turns cumulatively so turn k+1 contains exact prior prompt + assistant token_ids!
        history_tokens: list[int] = []
        turn_pairs: list[tuple[list[int], list[int]]] = []
        i = 0
        while i < len(convs):
            msg = convs[i]
            role = str(msg.get("from", msg.get("role", ""))).lower()
            text = str(msg.get("value", msg.get("content", "")))
            if role in ("system",):
                history_tokens.extend(_deterministic_text_to_token_ids(text))
                i += 1
                continue
            if role in ("human", "user"):
                user_toks = _deterministic_text_to_token_ids(text)
                asst_toks: list[int] = []
                if i + 1 < len(convs):
                    nxt = convs[i + 1]
                    nxt_role = str(nxt.get("from", nxt.get("role", ""))).lower()
                    if nxt_role in ("gpt", "assistant"):
                        asst_toks = _deterministic_text_to_token_ids(str(nxt.get("value", nxt.get("content", ""))))
                        i += 1
                turn_pairs.append((user_toks, asst_toks))
            i += 1

        if not turn_pairs:
            continue
        base_arr = float(raw.get("arrival_ms", s_idx * inter_session_ms))
        for t_idx, (u_toks, a_toks) in enumerate(turn_pairs):
            history_tokens.extend(u_toks)
            prompt_snap = list(history_tokens)
            out.append(
                {
                    "request_id": f"{sid}-t{t_idx}",
                    "session_id": sid,
                    "turn_index": t_idx,
                    "arrival_ms": base_arr if t_idx == 0 else 0.0,
                    "prompt_tokens": len(prompt_snap),
                    "output_tokens": len(a_toks),
                    "tool_wait_ms": default_think_ms if t_idx + 1 < len(turn_pairs) else 0.0,
                    "token_ids": prompt_snap,
                    "output_token_ids": list(a_toks),
                    "priority": 2,
                    "is_closed_loop": True,
                    "session_end": (t_idx + 1 == len(turn_pairs)),
                }
            )
            history_tokens.extend(a_toks)
    return out, obs, dropped


def adapt_vllm_log_rows(
    rows: Sequence[Mapping[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, int], set[str]]:
    """Convert vLLM / SGLang OpenAI-style serving logs, strictly isolating nested cached_tokens."""
    out: list[dict[str, Any]] = []
    obs: dict[str, int] = {}
    dropped: set[str] = set()
    t0: float | None = None
    for idx, raw in enumerate(rows):
        req_id = str(raw.get("request_id", raw.get("id", f"vllm-{idx:06d}"))).strip() or f"vllm-{idx:06d}"
        o_val, o_drop = _extract_observed_cached_tokens(raw)
        dropped.update(o_drop)
        for extra_obs in ("ttft", "ttft_ms", "tpot", "tpot_ms", "itl_ms", "e2e_ms", "latency_ms", "server_hit_rate"):
            if extra_obs in raw:
                dropped.add(extra_obs)
        if o_val is not None:
            obs[req_id] = o_val

        usage = raw.get("usage") if isinstance(raw.get("usage"), Mapping) else {}
        prompt_tok = int(raw.get("prompt_tokens", usage.get("prompt_tokens", raw.get("input_len", 0))))
        output_tok = int(
            raw.get(
                "output_tokens",
                raw.get("completion_tokens", usage.get("completion_tokens", raw.get("output_len", 0))),
            )
        )
        if prompt_tok <= 0:
            raise ValueError(f"vLLM log row {idx}: prompt_tokens must be > 0")

        if "arrival_ms" in raw:
            ts_ms = float(raw["arrival_ms"])
        elif "timestamp_ms" in raw:
            ts_ms = float(raw["timestamp_ms"])
        elif "arrival_time" in raw:
            ts_ms = float(raw["arrival_time"]) * 1000.0
        elif "created" in raw:
            ts_ms = float(raw["created"]) * 1000.0
        else:
            ts_ms = float(idx) * 10.0
        if t0 is None:
            t0 = ts_ms
        rel_ms = max(0.0, ts_ms - t0) if ("created" in raw or "arrival_time" in raw) else max(0.0, ts_ms)

        rec: dict[str, Any] = {
            "request_id": req_id,
            "session_id": str(raw.get("session_id", raw.get("conversation_id", req_id))),
            "turn_index": int(raw.get("turn_index", raw.get("turn_id", 0))),
            "arrival_ms": rel_ms,
            "prompt_tokens": prompt_tok,
            "output_tokens": max(0, output_tok),
            "tool_wait_ms": float(raw.get("tool_wait_ms", 0.0)),
            "shared_prefix_id": str(raw.get("shared_prefix_id", raw.get("model", "default"))),
            "shared_prefix_tokens": int(raw.get("shared_prefix_tokens", 0)),
            "priority": int(raw.get("priority", 1)),
            "is_closed_loop": bool(raw.get("is_closed_loop", False)),
            "session_end": bool(raw.get("session_end", False)),
        }
        if raw.get("token_ids") is not None:
            rec["token_ids"] = list(raw["token_ids"])
        if raw.get("output_token_ids") is not None:
            rec["output_token_ids"] = list(raw["output_token_ids"])
        if raw.get("block_ids") is not None:
            rec["block_ids"] = list(raw["block_ids"])
        out.append(rec)
    return out, obs, dropped


def read_raw_trace_file(path: Path) -> tuple[list[dict[str, Any]], str | None]:
    """Read a JSONL, JSON array, or CSV (BurstGPT) trace file into raw row dicts."""
    suffix = path.suffix.lower()
    if suffix == ".csv":
        with path.open("r", encoding="utf-8", newline="") as fp:
            reader = csv.DictReader(fp)
            return [dict(row) for row in reader], "burstgpt"

    text = path.read_text(encoding="utf-8").strip()
    if not text:
        raise ValueError(f"{path}: file is empty")
    if text.startswith("["):
        data = json.loads(text)
        if not isinstance(data, list) or not all(isinstance(x, dict) for x in data):
            raise ValueError(f"{path}: expected JSON array of objects")
        return data, None

    rows: list[dict[str, Any]] = []
    for line_no, line in enumerate(text.splitlines(), start=1):
        stripped = line.strip()
        if not stripped:
            continue
        try:
            obj = json.loads(stripped)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{path}:{line_no}: invalid JSON ({exc})") from exc
        if not isinstance(obj, dict):
            raise ValueError(f"{path}:{line_no}: expected JSON object")
        rows.append(obj)
    return rows, None


def validate_no_forbidden_keys(records: Sequence[HiSimTraceRecord]) -> None:
    """Assertion helper verifying normalized records contain zero server observation fields."""
    forbidden = {"cached_tokens", "observed_cached_tokens", "server_cached_tokens", "ttft_ms", "tpot_ms", "usage"}
    for rec in records:
        d = rec.to_dict()
        overlap = forbidden.intersection(d.keys())
        if overlap:
            raise AssertionError(f"Leakage detected in normalized trace record {rec.request_id}: {overlap}")
