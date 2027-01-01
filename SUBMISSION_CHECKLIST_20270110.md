# MS-455 AIHT2027 Track 3.2 — Jan 10, 2027 Submission Checklist (`v0.3.0`)

> **Deadline**: `2027-01-10 18:00 CST` (Rolling registration & screening cutoff)  
> **Primary Track Registered**: **Track 3.2** — Agentic Workload Trace Set, Replayer & Offline KV-Cache Simulator (`SGLang` Mentors)  
> **Registration Status**: Submitted `2026-12-14 20:26 CST` (pending organizer review; backup tracks `7.1 / 3.5 / 6.3 / 5.2 / 8.1`)  
> **Mode**: 100% locally staged release artifact (`0` remote pushes, `0` uploads performed by this agent)

---

## 1. Local Release Verification Checklist (Done — `v0.3.0`)

- [x] **Source & Test Integrity (`46/46` pytest PASS)**: Pure-Python stdlib + hardened C++20 `-std=c++20 -O3 -Wall -Wextra -Werror -Wconversion -Wshadow` kernel (`Apache-2.0` `LICENSE` included).
- [x] **C++20 Kernel Audit & ASan/UBSan Hardening (`v0.3.0`)**:
  - [x] Fixed ABA stale-version eviction bug in `radix_heap.cpp` via globally monotonic `uint64_t next_version`.
  - [x] Added null-handle guards, NaN-safe strict weak ordering, lazy compaction, and `hisim_hash_token_blocks`.
  - [x] Verified 50,000-op C++20 **ASan + UBSan** stress suite (`0` warnings, `0` errors, `0` leaks).
  - [x] Verified **`9/9` policies** bit-exact SHA-256 simulation parity between `use_native_heap=True` and pure-Python `heapq`.
- [x] **GPT-6.3-Astra P0/P1 Causality Fixes Preserved (`5/5` regressions PASS)**:
  - [x] Shared in-flight page production & DMA readiness gating, non-clairvoyant closed-loop prefetch, recorded `output_token_ids`, unified TLRU (`tlru_ttl_ms=600.0`), and iterative explicit-stack traversal (1,200+ pages).
- [x] **Industry Serving Baselines & Empirical Calibration (`v0.3.0`)**:
  - [x] Head-to-head 9-policy suite: `lru`, `lfu`, `slru`, `tlru`, `priority`, **`vllm_apc`**, **`sglang_radix`** (bounded LPM + starvation aging), **`mooncake_kv`** (disaggregated PD + RDMA transfer + non-thrashing proactive L2 write-through), and **`s3_radix`** (clean-page eviction + causal decode-headroom gating).
  - [x] 5 real-world trace adapters (`src/hisim_pro/trace_formats.py`): AgentX Weka/SGLang, Mooncake FAST'25 (`hash_ids` sub-block expansion), BurstGPT CSV/JSONL, ShareGPT multi-turn JSON/JSONL, and vLLM/SGLang OpenAI logs (strips nested `usage.prompt_tokens_details.cached_tokens`).
  - [x] 4 hardware-calibrated GPU×Model roofline profiles (`src/hisim_pro/hardware.py`: H100/Qwen7B, A100/Qwen7B, H20/Qwen32B, H20/DeepSeek-V3-MLA) verified at `max_err = 8.99e-15 ms`.
  - [x] Independent brute-force `O(N)` `ReferenceRadixOracle` verified across 18 cells (6 policies × 3 capacities) at **`0.000000 pp` MAE (`EXCELLENT`)**.
  - [x] Exact MLPerf/SGLang TPOT/ITL, P50/P95/P99/P99.9 tail latencies, bit-exact PagedAttention internal fragmentation accounting, and multi-turn Jain fairness index.
- [x] **Benchmarks, CLI & Offline Zero-CDN Demo (`v0.3.0`)**:
  - [x] `benchmarks/hisim_pro_v030_6regime_report_20261223.json`: Full 6-regime × 9-policy ablation + audit + 10k-request 5-system scale benchmark.
  - [x] `demo/hisim_dashboard.html`: Refreshed self-contained zero-CDN offline HTML dashboard.
  - [x] `hisim-pro audit` one-command verification gate + `run`/`parity`/`benchmark`/`demo` CLI.
- [x] **Clean Release Packaging (`v0.3.0`)**:
  - [x] Excludes internal `GEMINI_WEB_*.md` drafts, `.pytest_cache`, `__pycache__`, and temp directories.
  - [x] Unpacked archive verified independently with `pytest -q` (`46/46` PASS) and `gitleaks detect --no-git` (**0 leaks**).

---

## 2. Human Actions Required Before / At Kickoff (`2027-01-10 18:00 CST`)

1. **Check ModelScope Registration Review Status**:
   - Visit `https://modelscope.cn/events/455/signup` and verify review status moves from *pending* to *approved*.
2. **Confirm Official Cash Prize & Compute Allocation**:
   - Confirm per-track Best Team RMB award and whether organizer provides GPU credits / AgentX Weka traces for live SGLang calibration.
3. **Upload Clean Dual-Hosted Release (Only After Approval)**:
   - Publish unpacked `release/aiht2027-track32-hisim-pro-v0.3.0/` to **both GitHub and ModelScope** (`Apache-2.0` code, `CC-BY-4.0` docs) with mutual cross-links.
   - Verify no internal `GEMINI_WEB_*.md` drafts or local absolute paths are committed.
4. **Live SGLang Checkpoint 1 & 2 Calibration (Post-Kickoff)**:
   - Obtain official AgentX Weka / Mooncake traces and live SGLang server output logs (`cached_tokens` kept strictly outside policy input).
   - Run:
     ```sh
     python3 -m src.hisim_pro.cli parity \
       --trace /path/to/agentx_weka_eval.jsonl \
       --format auto \
       --policies lru,slru,tlru,priority \
       --l1-caps 256,512,1024 \
       --json-out benchmarks/sglang_parity_report.json
     ```
   - Verify `MAE <= 2.0 pp` (target `<= 1.0 pp`) and `max_abs_error_pp <= 5.0 pp` before submitting Checkpoint 2.
5. **Final Defense Package**:
   - Attach `demo/hisim_dashboard.html`, `benchmarks/hisim_pro_v030_6regime_report_20261223.json`, `benchmarks/sglang_parity_report.json`, and `README.md`.

---

## 3. Honest Claims Guardrail

- **Proven locally today (`v0.3.0`)**: Deterministic pure-CPU simulation across 9 policies (`lru`, `lfu`, `slru`, `tlru`, `priority`, `vllm_apc`, `sglang_radix`, `mooncake_kv`, `s3_radix`), 3-tier `L1/L2/L3` hierarchy + clean-page causal prefetch, ASan/UBSan-clean C++20 `-Werror` kernel with `9/9` native heap SHA-256 parity, `4/4` GPU hardware roofline analytical parity (`8.99e-15 ms`), `18/18` ReferenceRadixOracle parity (`0.0000 pp` MAE), 5 trace format adapters with strict zero-leakage stripping, 10k-request idle CPU replay in `1.17–1.32s` (`7,576–8,566 req/s`, `S3-Radix` `7,777 req/s`), `46/46` pytest PASS across macOS ARM64 & Linux ARM64 Docker, and offline zero-CDN dashboard.
- **Not yet claimed (pending live kickoff data)**: Actual error pp against a live SGLang GPU server on held-out AgentX Weka traces. Never claim live-server parity until `sglang_parity_report.json` is measured on real server logs.
