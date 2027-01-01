# ModelScope MS-455 AIHT2027 — Track 3.2 & Track 4.1 Spec + Signup Guide

> **Source**: Read-only fetch of `https://modelscope.cn/active/AIHT2027` and `https://modelscope.cn/api/v1/competitions?PageNumber=1&PageSize=50` (`Race Id = 455`) on `2026-12-13`.
> **Mode**: Strictly local specification & MVP staging (`0` external registrations, `0` submissions, `0` git pushes).

---

## 1. Competition Overview (`Race Id = 455`: 魔搭 AI 公开赛 2027)

- **Official URL**: `https://modelscope.cn/active/AIHT2027`
- **Live Registrants (`PlayerNum`)**: **`24` total** across all **25 active tracks** (`8` directions; `hideSignUpEntry: false`, `enableSignUp: true`, `requiresReview: true`)
- **Team Size & Eligibility**: **`1–3` members** (`MemberLimit: 3`, `RegistrationType: both`), **1-person solo explicitly allowed**; global open-source builders, domestic China RMB eligible (`0%` overseas KYC barrier)
- **Incentives**:
  - Official cash prize pool (`BonusDesc: "0"` in API metadata; microsite specifies Best Team per track + Grand Finale cash awards)
  - Compute / Token support (`ModelScope` + `AMD` + `平头哥 T-Head` + `Qoder`)
  - ZhenFund fast-track (`真格合伙人 1v1` + competition for **RMB 50,000 Token Grant** + future investment review)
- **Key Schedule (`UTC+8`)**:
  - **Rolling Registration & Screening**: `2026-12-11` (`1796918400`) to **`2027-01-10 18:00 CST`** (`1799575200`)
  - **Kickoff – Early March 2027**: Mentor office hours, two progress checkpoints, unified early-March open-source delivery (GitHub + ModelScope dual hosting with mutual cross-links)
  - **Mid-March 2027**: Stage 1 Judging (`1` Best Team per track)
  - **Late March 2027**: Stage 2 Grand Finale live defense
- **Two-Stage Judging & Integrity Rules**:
  - Dual open-source hosting required (`Apache-2.0` for code, `CC BY 4.0` for datasets/docs, clear install + tests + one-command reproduction script).
  - Track `3.2` additionally targets upstream `SGLang HiSim` & `sglang.benchmark.datasets.agentic_trace` integration / PRs.
  - Strict anti-leakage / deterministic reproduction gate: un-reproducible metrics or held-out leakage triggers disqualification.

---

## 2. Official Signup Form (`CustomForm` Schema Verified via API)

All **required** fields when submitting via the ModelScope competition page (`requiresReview: true` organizer approval):

1. **`realName`** (`string`, max 30): Full legal name matching ID document (for finale check-in verification).
2. **`phone`** (`phone`, max 20): Contact mobile number.
3. **`f_mxfrwyny_8`** (`string`): WeChat ID.
4. **`f_mxfrz21q_12`** (`string`): Affiliation (School / Company / Independent Studio).
5. **`f_mxfrxjl2_10`** (`string`): Title / Role (e.g., Independent Systems & AI Infrastructure Developer).
6. **`f_mxfs0uyf_16`** (`url`): Personal homepage URL (ModelScope / GitHub profile showing technical background & OSS repos).
7. **`f_mxfs1l28_18`** (`radio`, 25 tracks): **Primary Track** — recommend **`3.2 Agentic 负载的 trace 集、回放器与离线 KV 缓存仿真器`**.
8. **`f_mxfs2qjq_21`** (`checkbox`, optional): **Backup Track(s)** — can optionally list **`3.1`** / **`3.5`** / **`5.1`** / **`7.3`** (avoid `4.1` unless teaming with continuum mechanics / engineering physics specialists).
9. **`f_mxfs3yoc_24`** (`textarea`): **"为什么选择这个课题？"** — engineering motivation, preliminary solution architecture, prior open-source links, and concrete reproduction plan.

---

## 3. Track 3.2 Official Specification (`SGLang` Pure-CPU KV-Cache Simulator)

- **Title**: `课题 3.2: Agentic 负载的 trace 集、回放器与离线 KV 缓存仿真器` (Direction 3 · Inference Economics)
- **Mentors**: Zhangheng Huang (`SGLang Maintainer`, SGLang KV Cache Lead) & Yichi Zhang (`RadixArk MTS`, SGLang Maintainer)
- **Problem Statement**: Tuning KV-cache eviction/orchestration currently ties up live GPU servers. A deterministic pure-CPU offline simulator aligned with SGLang's radix cache lets developers benchmark eviction policies and capacity sizing on a laptop over realistic multi-turn Agentic traces (long context, multi-turn history, inter-turn tool-call wait gaps, page alignment, concurrent prefix sharing, eviction timing).
- **Mandatory Engineering Deliverables**:
  1. **Trace Dataset & Schema**: Normalized & expanded from public `AgentX Weka` traces, compatible with `sglang/benchmark/datasets/agentic_trace.py`, recording arrival timestamps, tool-call intervals, `session_id`, and sanitized/redistributable additions.
  2. **Closed-Loop Replayer**: Wait-for-previous-turn closed-loop request driver (`cached_tokens` / recorded assistant turns preserved so simulator and live server observe identical prefix token sequences).
  3. **Pure-CPU Offline KV-Cache Simulator**: Accepts trace JSONL + cache configuration, outputs prefix hit rate & latency metrics, supporting at least **`lru`**, **`slru`**, **`tlru`**, and **`priority`** (plus cost-aware / session-aware prefetch extensions matching Track 3.1/3.2 synergy; designed to extend `SGLang HiSim`), packaged as a `pip install`-ready repo (`Apache-2.0`).
  4. **Checkpoints**:
     - Kickoff: trace schema extensions & simulation scope.
     - Checkpoint 1: working closed-loop replayer + single-policy `lru` parity against SGLang server.
     - Checkpoint 2: all 4+ eviction policies + simulator-vs-server discrepancy error analysis.
- **Quantitative Acceptance Rubric (Held-Out Traces, Undisclosed Before Eval)**:
  - Evaluate `|sim_hit_rate - server_hit_rate|` across `4+ policies x multiple cache capacities` on held-out traces:
    - **Pass**: mean absolute error **`<= 2.0` percentage points**, max single cell **`<= 5.0` percentage points**.
    - **Excellent / Target**: mean absolute error **`<= 1.0` percentage point** (benchmarked against SHARDS `<= 1 pp` and layered KV modeling `1.23 pp`), ranked by lowest mean error.
- **Fit Assessment**: **STRONG GO (100% local Apple Silicon CPU feasible during architecture/MVP phase; only needs temporary GPU / ModelScope compute at late calibration stage)**.

---

## 4. Track 4.1 Official Specification (`LlamaFactory` Engineering RSI — Reference Audit)

- **Title**: `课题 4.1: 工程推理评测集构建与基于 RSI 的能力提升探索` (Direction 4 · Recursive Self-Improvement)
- **Mentor**: 郑耀威 (`LlamaFactory` Maintainer)
- **Core Scope**:
  - Build **8 physics/engineering domains x 24 multi-step tasks** grounded in recent `JMPS` / `PRX` papers (first reproduce paper simulations, then extract initial/intermediate/final quantities and unseen operating regimes).
  - Programmatic **SymPy symbolic + NumPy/SciPy numerical** process grading (strictly no pure LLM-as-judge), strict information isolation (tested models barred from source paper body/appendices).
  - Controlled **3-round RSI** experiments (no-update vs feedback-ablated vs persistent update across `>= 3` model configs incl. Qwen baselines) evaluated on untouched held-out tests.
- **Fit Assessment vs Track 3.2**: **LOWER PRIORITY / SKIP AS PRIMARY** — Track 4.1 explicitly recommends `2–3` members with continuum mechanics / JMPS physics domain expertise and cross-author problem auditing (`24` bespoke research simulations before early March), whereas **Track 3.2** is pure Python/Rust systems simulation, runs deterministically on local CPU, aligns directly with our software/infra strengths, and shares direct tooling synergy with Track 3.1 (`SGLang` session-aware KV cache).

---

## 5. Why-Choose-Track-3.2 Registration Pitch Outline (Ready to Adapt)

- **Angle**: Present a clean, page-aligned pure-CPU radix-tree event simulator & closed-loop `agentic-trace` JSONL replayer with exact block-size prefix sharing, side-by-side policy ablation (`lru`, `slru`, `tlru`, `lfu`, `priority` / session-aware cost eviction + prefetch), explicit continuous-batching TTFT/TPOT estimation, and deterministic conservation invariants (`Apache-2.0`, 100% reproducible tests & benchmarks before kickoff).
