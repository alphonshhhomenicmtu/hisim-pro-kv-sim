# Track 3.2 (`hisim-pro` v0.3.1) — Maintainer Brief & Dual-OS Launch Card

- **Target Maintainers**: Zhangheng Huang (`SGLang` KV Cache Lead) & Yichi Zhang (`RadixArk` / `SGLang` Maintainer)
- **Upstream Alignment**: `sgl-project/sglang` (HiSim offline KV-cache simulator & `sglang.benchmark.datasets.agentic_trace`)
- **Suggested Dual-OS Repo Slug**: `hisim-pro-kv-sim`
- **License**: `Apache-2.0` (verbatim `11,357 B` `LICENSE`) / `CC-BY-4.0` (docs)
- **Certified Release Artifact**: `domestic/modelscope-aiht2027-kv-sim/release/aiht2027-track32-hisim-pro-v0.3.0.tar.gz` (`191,502 B`, `36` members, SHA-256 `14d195b5435681c6db617ba4497ba60c1e72e2bbb47277254493c2cec2e03367`)

---

## 1. ModelScope Repo Card YAML Frontmatter (Copy-Paste to ModelScope `README.md`)

```yaml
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
```

## 2. Reciprocal GitHub <-> ModelScope Cross-Link Block

```markdown
[![Open in ModelScope](https://img.shields.io/badge/Open_in-ModelScope-624AFF)](https://modelscope.cn/models/JoeyLee2026/hisim-pro-kv-sim)
[![GitHub Repository](https://img.shields.io/badge/GitHub-hisim--pro--kv--sim-181717?logo=github)](https://github.com/alphonshhhomenicmtu/hisim-pro-kv-sim)
[![CI](https://github.com/alphonshhhomenicmtu/hisim-pro-kv-sim/actions/workflows/ci.yml/badge.svg)](https://github.com/alphonshhhomenicmtu/hisim-pro-kv-sim/actions/workflows/ci.yml)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](LICENSE)

> **Dual Open-Source Mirror (AIHT2027 Track 3.2)**:
> - GitHub: `https://github.com/alphonshhhomenicmtu/hisim-pro-kv-sim`
> - ModelScope: `https://modelscope.cn/models/JoeyLee2026/hisim-pro-kv-sim`
> - Contest Portal: `https://modelscope.cn/active/AIHT2027`
```

---

## 3. Maintainer Pitch & Verified Technical Summary (EN)

`hisim-pro` is a deterministic, pure-CPU offline radix-tree KV-cache and continuous-batching simulator designed for multi-turn Agentic LLM serving workloads (long context, inter-turn tool-call wait gaps, shared system/RAG prefixes, and multi-tier HBM/DRAM/SSD offload).

- **9 Eviction & Scheduling Policies in One Harness**: `lru`, `lfu`, `slru`, `tlru`, `priority`, `vllm_apc`, `sglang_radix` (bounded LPM + starvation aging), `mooncake_kv` (PD disaggregation + RDMA pipeline), and `s3_radix` (clean-page eviction + O(1) dead-session L2 purge + 250 ms cooldown causal decode-headroom prefetch).
- **5 External Trace Adapters with Leakage Hygiene**: AgentX Weka/SGLang, Mooncake FAST'25, BurstGPT, ShareGPT, and OpenAI/vLLM/SGLang logs (`hisim-pro parity --format auto`), stripping nested `cached_tokens` fields to prevent accidental hint leakage.
- **Hardened C++20 Sparse-Set Radix Heap (`src/hisim_pro/native/radix_heap.cpp`)**: Compiled with `-std=c++20 -Wall -Wextra -Werror -Wconversion -Wshadow` and verified clean across 50,000 ASan+UBSan stress operations (`radix_heap_san_test.cpp`). Achieves SHA-256 bit-exact parity across all `9/9` policies against the pure-Python engine, `MAE = 0.000000 pp` on an independent 18-cell `ReferenceRadixOracle`, and `max_err = 8.99e-15 ms` on 4 GPUxModel analytical roofline checks.
- **Verified Benchmarks (`132/132` pytest PASS on macOS ARM64 Clang 21 & Linux ARM64 GCC 11.4)**:
  - **Apples-to-Apples 6 Agentic Regimes (Same-Tier 3T)**: `s3_radix` cuts Mean TTFT by **`-6.42%` to `-44.40%`** vs `vllm_apc`, cuts P99 TTFT by **`-11.96%` to `-53.31%`** vs `sglang_radix` (3-tier), and reduces total preemptions **`12 -> 5 (-58%)`**.
  - **Strict Causal No-`session_end` TTL Ablation (`v0.3.1`, `use_session_end_hints=False`, `idle_session_ttl_ms=900 ms`, bit-identical `summary_sha256` zero-leakage proof on `6/6` regimes)**: Pure causal `s3_radix` still beats `sglang_radix 3T` on L1 hit in **`5/6` regimes (`+0.69` to `+6.75 pp`)** and cuts P99 TTFT **`-12.2%` to `-53.2%`** on burst/branching workloads, while explicitly quantifying the extra P99 TTFT gain unlocked when serving runtimes emit session-close hooks.
  - **270-Config Production-Schema Synthetic Trace 3D Pareto Sweep** (`hisim-pro pareto --trace benchmarks/sample_production_agentic_trace.jsonl`, 198 synthetic-calibrated requests, 4,265 prefix nodes, `burst_cv = 1.27`, H100 x Qwen2.5-7B): `hisim_pro_hybrid` leads with **`30` 3D Pareto points** (peak L1 `56.02%`). **Apples-to-apples**: on `L1=640` HBM-only it cuts P99 TTFT **`-8.26%`** & P99 TPOT **`-22.61%`** (`+2.51 pp` L1); on `L1=384` (`0.328 GiB`) 3-tier vs 3-tier `vllm_default` it lifts L1 **`+6.35 pp`** (`47.38%` vs `41.02%`) and P99 TTFT **`-1.09%`** (`307.07` vs `310.45 ms`) with a `-0.27%` Mean TTFT / `-3.07%` P99 TPOT tradeoff (`5.92 ms` TPOT at `chunk=256`). **End-to-end 3-tier offload + policy vs canonical `hbm_only` `vllm_default`** at `0.328 GiB` cuts Mean TTFT **`-49.79%`**, P99 TTFT **`-36.06%`**, and P99 TPOT **`-10.72%`** (`-22.1%` at `chunk=256`).
  - **10k-Request Pure-CPU Throughput**: `7,576–8,566 req/s` (`s3_radix`: `7,777 req/s`, `DET=True`).

---

## 4. 开源维护者评审要点与验证摘要（中文）

`hisim-pro` 是面向多轮 Agentic 大模型负载的纯 CPU 确定性 Radix KV-Cache 与连续批处理离线仿真器，直接对标 SGLang HiSim 与多轮工具调用/RAG 前缀树场景：

- **9 大策略同台可复现对比**：涵盖 `lru / lfu / slru / tlru / priority / vllm_apc / sglang_radix`（有界 LPM + 饥饿老化）、`mooncake_kv`（PD 分离 + RDMA 管道）以及 `s3_radix`（洁净页驱逐 + O(1) 终结会话 L2 清理 + 250 ms 冷却因果余量预取）。
- **5 类真实 Trace 适配器与防泄露约束**：支持 AgentX Weka/SGLang、Mooncake FAST'25、BurstGPT、ShareGPT 与 OpenAI 服务日志，严格剥离嵌套 `cached_tokens` 字段。
- **加固 C++20 稀疏集内核与独立 Oracle 校验**：`-Werror -Wconversion -Wshadow` 零告警编译，50,000 次 ASan/UBSan 压测零越界；`9/9` 策略与 Python 参考实现 SHA-256 逐位一致；18 单元 `ReferenceRadixOracle` 误差 `0.000000 pp`；4 组 GPUxModel Roofline 误差 `8.99e-15 ms`。
- **实测性能（纯 CPU 离线仿真；macOS ARM64 与 Linux ARM64 Docker 均 `132/132` pytest 全绿）**：同层对比下，6 场景 `s3_radix` 较 `vllm_apc` 降 Mean TTFT **`6.42%–44.40%`**，较 3 层 `sglang_radix` 降 P99 TTFT **`11.96%–53.31%`**，抢占由 `12` 降至 `5 (-58%)`；`v0.3.1` 严格无 `session_end` 提示因果 TTL 消融（`6/6` 场景 SHA-256 零泄露证明）仍在 `5/6` 场景提升 L1 命中 **`+0.69–+6.75 pp`** 并在突发/分支场景降 P99 **`12.2%–53.2%`**；270 配置合成生产格式 Trace 3D Pareto 中，同层 HBM `L1=640` 降 P99 TTFT `8.26%` / P99 TPOT `22.61%`，同层 3T `L1=384` 升 L1 `+6.35 pp`、降 P99 TTFT `1.09%`（Mean TTFT `82.89 vs 82.67 ms`），端到端 3 层卸载+策略较纯 HBM `vllm_default` 降 Mean TTFT **`49.79%`**、P99 TTFT **`36.06%`**；10,000 请求纯 CPU 回放达 **`7,576–8,566 req/s`**。

---

## 5. Upstream Integration Roadmap & Honest Scope Caveats

- **Upstream PR Seams**:
  1. `src/hisim_pro/trace_formats.py` -> clean standalone adapter candidate for `sglang.benchmark.datasets.agentic_trace` with strict leakage stripping.
  2. `src/hisim_pro/memory.py` + `src/hisim_pro/native/radix_heap.cpp` -> drop-in O(1) sparse-set eviction queue + clean-page / dead-session L2 purge hooks for offline HiSim parameter sweeps.
  3. Checkpoint-1 parity hook: `hisim-pro parity --trace <official_weka.jsonl> --format auto` ready to execute immediately upon receiving organizer GPU SGLang server logs.
- **Honest Caveats**:
  - Live GPU SGLang server hit-rate calibration awaits official kickoff AgentX Weka server logs (offline calibration fixture is synthetic-calibrated, not live GPU telemetry).
  - On `mooncake_burst_toolcall`, 3-tier `sglang_radix` achieves slightly lower Mean TTFT (`33.35 ms` vs `36.59 ms`) while `s3_radix` wins L1 hit (`37.33%`) and cuts P99 TTFT by `-53.31%` (`248.57 -> 116.05 ms`).

## 6. One-Command Reproducibility

```bash
tar -xzf aiht2027-track32-hisim-pro-v0.3.0.tar.gz && cd aiht2027-track32-hisim-pro-v0.3.0
bash verify_all.sh
```
