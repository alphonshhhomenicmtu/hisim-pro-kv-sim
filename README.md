---
license: apache-2.0
language:
  - en
  - zh
tags:
  - aiht2027
  - modelscope
  - sglang
  - kv-cache
  - radix-attention
  - llm-serving
  - simulation
  - cpp20
frameworks:
  - Python
  - C++20
---

[![Open in ModelScope](https://img.shields.io/badge/Open_in-ModelScope-624AFF)](https://modelscope.cn/models/JoeyLee2026/hisim-pro-kv-sim)
[![GitHub Repository](https://img.shields.io/badge/GitHub-hisim--pro--kv--sim-181717?logo=github)](https://github.com/alphonshhhomenicmtu/hisim-pro-kv-sim)
[![CI](https://github.com/alphonshhhomenicmtu/hisim-pro-kv-sim/actions/workflows/ci.yml/badge.svg)](https://github.com/alphonshhhomenicmtu/hisim-pro-kv-sim/actions/workflows/ci.yml)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](LICENSE)

> **Dual Open-Source Mirror (AIHT2027 Track 3.2)**:
> - GitHub: `https://github.com/alphonshhhomenicmtu/hisim-pro-kv-sim`
> - ModelScope: `https://modelscope.cn/models/JoeyLee2026/hisim-pro-kv-sim`
> - Contest Portal: `https://modelscope.cn/active/AIHT2027`

# AIHT2027 Track 3.2 — HiSim-Pro Pure-CPU Agentic Radix KV-Cache Simulator (`v0.3.1`)

Offline, deterministic pure-CPU radix-tree KV-cache & continuous-batching serving simulator built for **ModelScope MS-455 AIHT2027 Track 3.2** (*Agentic 负载的 trace 集、回放器与离线 KV 缓存仿真器*).

## What's New in `v0.3.1` / `v0.3.0`

- **Strict Causal No-`session_end` TTL Ablation (`v0.3.1`, `use_session_end_hints=False`, `idle_session_ttl_ms`)**:
  - Adds strict zero-leakage lifecycle ablation controls (`benchmarks/hisim_pro_v031_no_hint_ablation.json`) proving via bit-identical `summary_sha256` (zeroing all `rec.session_end` flags) how much of `s3_radix`'s gain comes from pure causal eviction vs explicit client session-termination callbacks (`SGLang` / OpenAI connection-close hooks).
- **Production-Schema Trace Calibration, Prefix-Tree Profiler & Latency/VRAM Pareto Sweep (`src/hisim_pro/calibration.py`, `hisim-pro pareto`)**:
  - Ingests any real trace via `--trace <jsonl>` (auto-detecting AgentX Weka, Mooncake FAST'25, BurstGPT, ShareGPT, or OpenAI/vLLM logs) and ships a reproducible 198-request **synthetic-calibrated** ShareGPT/Mooncake-schema multi-turn tool-call + RAG shared-prefix fixture (`benchmarks/sample_production_agentic_trace.jsonl` — production-schema synthetic fixture, not live SGLang GPU telemetry: `90` sessions, `42` multi-turn, `burst_cv=1.27`, prefix tree `4,265` nodes / `84` leaves / max branch `41` / `63.24%` theoretical max reuse ceiling).
  - Sweeps `(strategy, L1 VRAM, chunk_size, prefill_priority, kv_offload_tier)` across **`fcfs_lru`**, **`vllm_default`**, **`sarathi_chunked`** (Sarathi-Serve stall-free `N_d + N_p <= B_chunk` piggybacking), and **`hisim_pro_hybrid`** (`S3-Radix` + clean-page offload/prefetch + starvation-free FCFS), computing exact 3D `(VRAM, P99 TTFT, P99 TPOT)` & 2D Pareto frontiers with deterministic `sweep_sha256` receipts (`benchmarks/hisim_pro_v030_pareto_report.json`).
- **Head-to-Head Industry Serving Baselines (9 Policies Total)**:
  - **`vllm_apc`** — vLLM PagedAttention Automatic Prefix Caching (`LRUEvictor` deepest-suffix `-depth` tie-breaker, FCFS scheduling, exact PagedAttention internal fragmentation accounting).
  - **`sglang_radix`** — SGLang RadixAttention leaf-LRU + **LPM (Longest Prefix Match)** cache-aware waiting-queue scheduling with bounded `O(min(Q, 64))` window and starvation-free aging (`lpm_starvation_ms=250.0`).
  - **`mooncake_kv`** — Mooncake FAST'25-style **Disaggregated Prefill-Decode** (parallel P/D step timing, explicit RDMA PD KV transfer pipeline, and non-thrashing proactive L2 DRAM/RDMA pool write-through).
  - **`s3_radix`** — Upgraded with **clean-page eviction** (SGLang HiCache semantics: untouched prefetched pages drop from L1 without redundant PCIe D2H writeback), **O(1) dead-session L2 DRAM purging**, and recency-bounded strictly-causal active-decode headroom gating (`250 ms` post-preemption cooldown).
  - Preserves all core baselines: **`lru`**, **`lfu`**, **`slru`**, **`tlru`**, and **`priority`**.
- **5 Real-World LLM Serving Trace Adapters (`src/hisim_pro/trace_formats.py`)**:
  - Auto-detects and normalizes **SGLang `agentic_trace` / AgentX Weka** JSONL, **Mooncake FAST'25** JSONL (`hash_ids` 512-tok -> `page_size` sub-block expansion), **BurstGPT** CSV/JSONL, **ShareGPT** multi-turn JSON/JSONL, and **vLLM / SGLang OpenAI serving logs** (strictly stripping flat and nested `usage.prompt_tokens_details.cached_tokens`, `ttft`, `tpot`, `itl_ms`, `e2e_ms` into isolated ground-truth observations).
- **Hardware-Calibrated Roofline Profiles & Analytical Parity (`src/hisim_pro/hardware.py`)**:
  - First-principles GPU × Model parameter derivation for **`H100-80GB-SXM5`**, **`A100-80GB-SXM4`**, **`H20-96GB`**, and **`L40S-48GB`** × **`Qwen2.5-7B`**, **`Qwen2.5-32B`**, **`Llama-3.1-8B`**, and **`DeepSeek-V3-MLA-TP8`**.
  - Verified **`max_err = 8.99e-15 ms`** closed-form analytical parity across prefill TTFT, decode HBM-bandwidth ITL, and full-duplex PCIe L2 reload across 4 GPU+Model profiles.
- **Independent Brute-Force `ReferenceRadixOracle` (`0.0000 pp` MAE across 18 Cells)**:
  - Independent `O(N)` linear-scan textbook RadixCache oracle sharing zero heap/cache code with `HierarchicalRadixCache`, proving **`EXCELLENT` (`MAE = 0.000000 pp`, `max = 0.000000 pp`)** across 6 policies × 3 cache capacities.
- **Hardened C++20 Kernel (`-std=c++20 -O3 -Wall -Wextra -Werror -Wconversion -Wshadow` + ASan/UBSan)**:
  - Replaced per-node hash-table allocations with an **O(1) cache-resident sparse-set** (`dense_pos`/`dense_items` for `0 <= id < 2^20`, automatic sparse fallback for arbitrary/negative IDs), globally monotonic `uint64_t next_version` (ABA-safe), null-handle guards, NaN-safe strict weak ordering, lazy heap compaction, and batch `hisim_hash_token_blocks`.
  - Passes **50,000-op C++20 ASan + UBSan stress verification** (`0` warnings, `0` leaks, `0` UB) AND drives **9/9 policies bit-identically** (`use_native_heap=True` matches pure-Python `summary_sha256` on every policy!).
- **Memory Fragmentation, Multi-Turn Jain Fairness & Tail-Latency P99/P99.9 Calibration**:
  - Exact MLPerf/SGLang **TPOT / ITL** (`decode_span / (output_tokens - 1)` for `output_tokens > 1`), **P50/P95/P99/P99.9** TTFT/TPOT/E2E percentiles, bit-exact PagedAttention internal fragmentation (`0.0%` at `page_size=1`, exact parity between coalesced and single-step decode), partial-page prefix alignment waste, and multi-turn **Jain's Fairness Index**.

## Verified `v0.3.1` Results (`benchmarks/hisim_pro_v030_6regime_report_20261223.json`, `benchmarks/hisim_pro_v030_pareto_report.json` & `benchmarks/hisim_pro_v031_no_hint_ablation.json`)

> Tested locally on Apple Silicon CPU and Linux ARM64 GCC 11.4 Docker (**`132/132` pytest PASS** across 60 test functions, C++20 ASan/UBSan `CLEAN`, Native Heap `9/9` SHA-256 bit-exact, Hardware Analytical Roofline `4/4` PASS at `8.99e-15 ms`, Independent Oracle `18/18` cells `EXCELLENT` at `0.0000 pp` MAE). All workload benchmarks below are **pure-CPU offline simulations** on deterministic multi-turn agentic & synthetic production-schema traces; live SGLang GPU server parity on held-out AgentX Weka / Mooncake traces runs via `hisim-pro parity --format auto`.

### 1. Apples-to-Apples Head-to-Head 6-Regime Benchmark (`S3-Radix 3T+Prefetch` vs Industry Baselines)

| Regime | Reqs | vs `LRU 3T` (L1 / TTFT) | vs `vLLM APC` (L1 / TTFT) | vs `SGLang Radix+LPM 3T` (L1 / P99 TTFT) | vs `Mooncake KV 3T` (L1 / TTFT) | S3 Jain Fairness |
|---|---:|---|---|---|---|---:|
| `high_concurrency_chat` | 255 | `+8.18 pp` / `-16.37%` | `+8.66 pp` / **`-42.05%`** | `+8.19 pp` / **`-41.42%` P99** | `+5.16 pp` / `-23.79%` | `0.998` |
| `deep_coding_agent` | 223 | `+11.33 pp` / `-14.79%` | `+11.68 pp` / **`-44.40%`** | `+11.26 pp` / **`-49.74%` P99** | `+7.24 pp` / `-27.32%` | `0.996` |
| `branching_subagent_swarm` | 172 | `+2.19 pp` / `-1.39%` | `+2.19 pp` / `-6.42%` | `+2.19 pp` / **`-11.96%` P99** | `+2.23 pp` / `-18.74%` | `0.995` |
| `bursty_memory_pressure` | 142 | `+6.95 pp` / `-0.77%` | `+7.03 pp` / `-6.51%` | `+8.84 pp` / **`-21.19%` P99** | `+6.33 pp` / `-2.36%` | `0.990` |
| `mooncake_burst_toolcall` | 161 | `+4.86 pp` / `-2.29%` | `+4.96 pp` / **`-13.80%`** | `+1.84 pp` / **`-53.31%` P99** | `+3.87 pp` / `-4.38%` | `0.994` |
| `sharegpt_multiturn_mix` | 241 | `+12.76 pp` / `-9.71%` | `+12.28 pp` / **`-26.35%`** | `+12.76 pp` / **`-20.73%` P99** | `+11.16 pp` / `-20.58%` | `0.996` |

> *Tradeoff transparency (`mooncake_burst_toolcall`):* `sglang_radix_3tier` achieves slightly lower Mean TTFT (`33.35 ms` vs `36.59 ms`) and higher L1+L2 Effective Hit (`59.66%` vs `56.49%`) via aggressive LPM reordering, while `s3_radix_3tier_prefetch` wins on L1 Hit (`37.33%` vs `35.49%`) and cuts tail P99 TTFT in half (`116.05 ms` vs `248.57 ms`, `-53.31%`). Total preemptions drop **`12 -> 5 (-58%)`** across the 6 regimes.

### 2. Strict Causal No-`session_end` TTL Ablation (`v0.3.1`, `benchmarks/hisim_pro_v031_no_hint_ablation.json`)

To isolate the impact of explicit session-close lifecycle signals (`rec.session_end`) from pure causal eviction, `use_session_end_hints=False` + `idle_session_ttl_ms=900.0` ignores both `rec.session_end` and future-turn knowledge (verified via bit-identical `summary_sha256` on `6/6` regimes when all `rec.session_end` flags are stripped):

| Regime | `SGLang Radix 3T` L1 / P99 | `S3-Radix` **No-Hint Causal TTL** L1 / P99 | No-Hint vs `SGLang 3T` | `S3-Radix` Full (`+session_end`+Prefetch) L1 / P99 |
|---|---|---|---|---|
| `high_concurrency_chat` | `47.82%` / `19.6 ms` | **`51.64%`** / `22.2 ms` | **`+3.81 pp` L1** / `+13.0%` P99 | **`56.01%`** / **`11.5 ms`** |
| `deep_coding_agent` | `30.97%` / `36.2 ms` | **`37.72%`** / `44.3 ms` | **`+6.75 pp` L1** / `+22.2%` P99 | **`42.22%`** / **`18.2 ms`** |
| `branching_subagent_swarm` | `66.27%` / `9.8 ms` | **`66.96%`** / **`8.6 ms`** | **`+0.69 pp` L1** / **`-12.2%` P99** | **`68.46%`** / **`8.7 ms`** |
| `bursty_memory_pressure` | `13.29%` / `343.7 ms` | **`15.78%`** / **`272.6 ms`** | **`+2.49 pp` L1** / **`-20.7%` P99** | **`22.14%`** / **`270.9 ms`** |
| `mooncake_burst_toolcall` | `35.49%` / `248.6 ms` | `30.41%` / **`116.4 ms`** | `-5.08 pp` L1 / **`-53.2%` P99** | **`37.33%`** / **`116.1 ms`** |
| `sharegpt_multiturn_mix` | `33.87%` / `12.5 ms` | **`40.38%`** / `14.1 ms` | **`+6.52 pp` L1** / `+13.0%` P99 | **`46.63%`** / **`9.9 ms`** |

- **Takeaway**: Pure causal `S3-Radix` (`0` session-end signals) still outperforms `SGLang Radix 3T` on L1 hit in **`5/6` regimes (`+0.69` to `+6.75 pp`)** and cuts P99 TTFT by **`-12.2%` to `-53.2%`** on burst/branching regimes, while candidly quantifying that exposing explicit session-close hooks unlocks the remaining `+3.8` to `+6.3 pp` L1 and `-41%` to `-50%` chat/coding P99 reductions by avoiding `900 ms` TTL residence of finished session tails.

### 3. Production-Schema Calibration & Latency/VRAM Pareto Sweep (`H100-80GB-SXM5` × `Qwen2.5-7B`, `270` Configs)

Loaded via `hisim-pro pareto --trace benchmarks/sample_production_agentic_trace.jsonl --hw-profile h100_qwen7b --l1-caps 384,512,640 --use-native-heap`:
- **Prefix-Tree Topology**: `198` requests (`90` sessions, `42` multi-turn, `burst_cv=1.27`), `4,265` unique prefix nodes, `84` leaves, max branching factor `41`, theoretical infinite-cache reuse ceiling `63.24%`.
- **Pareto Frontier Leadership**: `hisim_pro_hybrid` leads with **`30` 3D Pareto-optimal points** (vs `28` `vllm_default`, `26` `fcfs_lru`, `10` `sarathi_chunked`), **`8` 2D VRAM×TTFT-P99 frontier points** (`2×` nearest baseline), peak L1 Hit **`56.02%`** (vs `52.02%`), lowest Mean TTFT (`63.39 ms`), and lowest P99 TTFT (`242.58 ms`).
- **Apples-to-Apples Same-Tier Comparisons**:
  - **Same-Tier HBM-Only (`L1=640`)**: `hisim_pro_hybrid` strictly beats `vllm_default` on **L1 Hit (`+2.51 pp`), P99 TTFT (`-8.26%`), and P99 TPOT (`-22.61%`)**.
  - **Same-Tier 3-Tier (`L1=384 = 0.328 GiB`, `chunk=2048`)**: `hisim_pro_hybrid` (`l1_l2_l3`) vs `vllm_default` (`l1_l2`) improves **L1 Hit `+6.35 pp` (`47.38%` vs `41.02%`)** and **P99 TTFT `-1.09%` (`307.07` vs `310.45 ms`)**, while trading `-0.27%` Mean TTFT (`82.89` vs `82.67 ms`) and `-3.07%` P99 TPOT (`6.79` vs `6.59 ms`) under `decode_first` (or cutting P99 TPOT to `5.92 ms` at `chunk=256`).
  - **End-to-End System Gain (3-Tier Offload + Policy vs Canonical `hbm_only` `vllm_default` at `L1=384`)**: Cuts Mean TTFT **`-49.79%`** (`165.09 -> 82.89 ms`), P99 TTFT **`-36.06%`** (`480.23 -> 307.07 ms`), and P99 TPOT **`-10.72%`** (`-22.1%` at `chunk=256`) — and strictly beats `hbm_only` `vllm_default` even when `vllm_default` receives **`1.67×` more HBM VRAM** (`L1=640`: `96.45 ms` Mean / `385.26 ms` P99 TTFT / `11.41 ms` P99 TPOT).

| Strategy (Tight `L1=384` = `0.328 GiB` VRAM) | Tier / Chunk / Prio | L1 Hit | Eff Hit | Mean TTFT | P99 TTFT | P99 TPOT | Jain | 3D Pareto |
|---|---|---:|---:|---:|---:|---:|---:|:---:|
| `fcfs_lru` (canonical HBM) | `hbm_only` / `512` / `prefill_first` | `38.75%` | `38.75%` | `165.91 ms` | `480.32 ms` | `7.60 ms` | `0.736` | No |
| `vllm_default` (canonical HBM) | `hbm_only` / `512` / `prefill_first` | `38.89%` | `38.89%` | `165.09 ms` | `480.23 ms` | `7.60 ms` | `0.736` | No |
| `sarathi_chunked` (canonical HBM) | `hbm_only` / `512` / `sarathi_hybrid` | `38.89%` | `38.89%` | `165.13 ms` | `479.44 ms` | `7.61 ms` | `0.736` | No |
| `vllm_default` (apples-to-apples 3T) | `l1_l2` / `2048` / `prefill_first` | `41.02%` | `61.82%` | **`82.67 ms`** | `310.45 ms` | `6.59 ms` | `0.996` | Yes |
| **`hisim_pro_hybrid` (TTFT-opt, 3T)** | `l1_l2_l3` / `2048` / `decode_first` | **`47.38%`** | **`61.95%`** | `82.89 ms` | **`307.07 ms`** | `6.79 ms` | `0.986` | **Yes** |
| **`hisim_pro_hybrid` (TPOT-opt, 3T)** | `l1_l2_l3` / `256` / `decode_first` | **`45.96%`** | `61.76%` | `89.37 ms` | `321.88 ms` | **`5.92 ms`** | `0.986` | **Yes** |

### 10,000-Request Scale & SHA-256 Determinism (`DET=True` on all 5 systems)

| Policy | CPU (s) | Wall (s) | Throughput (CPU) | L1 Hit | Eff Hit | TTFT Mean | TTFT P99 | Jain | SHA-256 Prefix |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `lru` | `1.268s` | `1.279s` | `7,889 req/s` | `48.17%` | `49.22%` | `2797.57 ms` | `5218.25 ms` | `0.992` | `2bceb46de8a881f3` |
| `vllm_apc` | `1.320s` | `1.323s` | `7,576 req/s` | `48.16%` | `49.18%` | `2798.54 ms` | `5225.37 ms` | `0.992` | `1ccdc45e35ac2799` |
| `sglang_radix` | `1.167s` | `1.175s` | `8,566 req/s` | `48.16%` | `49.40%` | `2848.67 ms` | `5320.27 ms` | `0.989` | `6b4bb23dd79ecae5` |
| `mooncake_kv` | `1.188s` | `1.221s` | `8,415 req/s` | `48.19%` | `49.31%` | **`2618.60 ms`** | **`4892.88 ms`** | `0.991` | `851f01b93905ecd9` |
| `s3_radix` | `1.286s` | `1.306s` | **`7,777 req/s`** | **`48.92%`** | **`49.95%`** | `2751.70 ms` | `5177.14 ms` | `0.985` | `1395cf95279288a1` |

## Quick Start

```sh
# 1. Install (optional dev dependency for tests)
pip install -e ".[dev]"

# 2. Run full 132-test verification suite (MVP, HiSim-Pro, Astra P0/P1, C++20 ASan/UBSan, Oracle, HW, Trace formats, Calibration/Pareto, Causal No-Hint Ablation)
pytest -q tests

# 3. Run single-command verification audit (C++20 ASan/UBSan + 9-policy Native Heap + 4-GPU Roofline + 18-cell Oracle)
python3 -m src.hisim_pro.cli audit

# 4. Run real-trace prefix-tree calibration & Latency/VRAM Pareto frontier sweep
python3 -m src.hisim_pro.cli pareto \
  --trace benchmarks/sample_production_agentic_trace.jsonl \
  --format auto --hw-profile h100_qwen7b --l1-caps 384,512,640 \
  --use-native-heap --json-out benchmarks/pareto_out.json

# 5. Reproduce 6-regime x 9-policy ablation + 10k scale benchmark
python3 -m src.hisim_pro.cli benchmark --json-out benchmarks/run_out.json

# 6. Generate self-contained offline interactive HTML dashboard (zero CDN links)
python3 -m src.hisim_pro.cli demo --report benchmarks/run_out.json --out demo/hisim_dashboard.html

# 7. Replay Mooncake / BurstGPT / ShareGPT / vLLM / AgentX Weka traces with hardware profile & scheduling knobs
python3 -m src.hisim_pro.cli run --trace your_trace.jsonl --format auto --hw-profile h100_qwen7b --chunk-size 256 --prefill-priority sarathi_hybrid --use-native-heap

# 8. Evaluate live server parity (observed cached_tokens stripped from policy inputs)
python3 -m src.hisim_pro.cli parity --trace your_weka.jsonl --format auto --policies lru,slru,tlru,priority --l1-caps 64,128 --json-out benchmarks/parity_out.json
```

## License

Apache-2.0 (`LICENSE`; code, tests, benchmarks, demo). Documentation/spec notes CC-BY-4.0.
