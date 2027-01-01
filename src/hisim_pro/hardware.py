"""First-principles GPU + Model Roofline Hardware Profiles & Analytical Parity Verifier.

Derives exact HiSim-Pro `HiSimConfig` throughput & capacity parameters from published
GPU hardware specs (H100-80GB-SXM5, A100-80GB-SXM4, H20-96GB, L40S-48GB) and LLM
architecture parameters (Qwen2.5-7B, Qwen2.5-32B, Llama-3.1-8B, Llama-3.1-70B,
DeepSeek-V3 MLA), and runs closed-form roofline / DMA analytical parity checks.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

from src.hisim_pro.engine import run_hisim_pro
from src.hisim_pro.schema import HiSimConfig, HiSimPolicy, HiSimTraceRecord


@dataclass(frozen=True)
class GPUHardwareSpec:
    """Published GPU compute, HBM, PCIe, and NVMe physical parameters."""

    name: str
    hbm_gb: float
    hbm_bw_gb_s: float
    fp16_tflops: float
    pcie_bw_gb_s: float
    pcie_base_latency_ms: float
    nvme_bw_gb_s: float
    nvme_base_latency_ms: float
    rdma_bw_gb_s: float = 50.0  # 400Gbps IB/RoCE per GPU for Mooncake PD transfer
    step_base_ms: float = 1.0
    mfu_prefill: float = 0.55
    mfu_decode: float = 0.12
    hbm_bw_util: float = 0.72
    pcie_util: float = 0.75
    nvme_util: float = 0.70
    rdma_util: float = 0.80


@dataclass(frozen=True)
class ModelKVSpec:
    """LLM parameter & KV-cache geometry (GQA or MLA)."""

    name: str
    active_params_b: float
    weight_gb_bf16: float
    num_layers: int
    num_kv_heads: int
    head_dim: int
    kv_dtype_bytes: int = 2  # BF16=2, FP8=1
    mla_kv_bytes_per_token: int | None = None  # Overrides GQA formula for DeepSeek MLA

    @property
    def kv_bytes_per_token(self) -> int:
        if self.mla_kv_bytes_per_token is not None:
            return self.mla_kv_bytes_per_token
        return 2 * self.num_layers * self.num_kv_heads * self.head_dim * self.kv_dtype_bytes


GPU_SPECS: dict[str, GPUHardwareSpec] = {
    "H100-80GB-SXM5": GPUHardwareSpec(
        name="H100-80GB-SXM5",
        hbm_gb=80.0,
        hbm_bw_gb_s=3350.0,
        fp16_tflops=989.0,
        pcie_bw_gb_s=64.0,  # PCIe Gen5 x16 unidirectional
        pcie_base_latency_ms=0.20,
        nvme_bw_gb_s=7.0,
        nvme_base_latency_ms=1.20,
        rdma_bw_gb_s=50.0,
        step_base_ms=0.9,
    ),
    "A100-80GB-SXM4": GPUHardwareSpec(
        name="A100-80GB-SXM4",
        hbm_gb=80.0,
        hbm_bw_gb_s=2039.0,
        fp16_tflops=312.0,
        pcie_bw_gb_s=32.0,  # PCIe Gen4 x16
        pcie_base_latency_ms=0.25,
        nvme_bw_gb_s=6.0,
        nvme_base_latency_ms=1.50,
        rdma_bw_gb_s=25.0,
        step_base_ms=1.2,
    ),
    "H20-96GB": GPUHardwareSpec(
        name="H20-96GB",
        hbm_gb=96.0,
        hbm_bw_gb_s=4000.0,
        fp16_tflops=148.0,
        pcie_bw_gb_s=64.0,
        pcie_base_latency_ms=0.22,
        nvme_bw_gb_s=7.0,
        nvme_base_latency_ms=1.30,
        rdma_bw_gb_s=50.0,
        step_base_ms=1.0,
    ),
    "L40S-48GB": GPUHardwareSpec(
        name="L40S-48GB",
        hbm_gb=48.0,
        hbm_bw_gb_s=864.0,
        fp16_tflops=362.0,
        pcie_bw_gb_s=32.0,
        pcie_base_latency_ms=0.30,
        nvme_bw_gb_s=5.0,
        nvme_base_latency_ms=1.60,
        rdma_bw_gb_s=25.0,
        step_base_ms=1.3,
    ),
}

MODEL_SPECS: dict[str, ModelKVSpec] = {
    "Qwen2.5-7B": ModelKVSpec(
        name="Qwen2.5-7B",
        active_params_b=7.6,
        weight_gb_bf16=15.2,
        num_layers=28,
        num_kv_heads=4,
        head_dim=128,
        kv_dtype_bytes=2,  # 57,344 B/tok (56 KiB/tok)
    ),
    "Qwen2.5-32B": ModelKVSpec(
        name="Qwen2.5-32B",
        active_params_b=32.5,
        weight_gb_bf16=65.0,
        num_layers=64,
        num_kv_heads=8,
        head_dim=128,
        kv_dtype_bytes=2,  # 262,144 B/tok (256 KiB/tok)
    ),
    "Llama-3.1-8B": ModelKVSpec(
        name="Llama-3.1-8B",
        active_params_b=8.0,
        weight_gb_bf16=16.0,
        num_layers=32,
        num_kv_heads=8,
        head_dim=128,
        kv_dtype_bytes=2,  # 131,072 B/tok (128 KiB/tok)
    ),
    "DeepSeek-V3-MLA-TP8": ModelKVSpec(
        name="DeepSeek-V3-MLA-TP8",
        active_params_b=37.0 / 8.0,  # Per-rank active MoE FLOPs
        weight_gb_bf16=84.0 / 2.0,   # Per-rank FP8 weight slice (~42 GB)
        num_layers=61,
        num_kv_heads=1,
        head_dim=576,
        kv_dtype_bytes=1,
        mla_kv_bytes_per_token=61 * 576 * 1,  # 35,136 B/tok (MLA FP8 compressed latent)
    ),
}

PRESET_HARDWARE_PROFILES: dict[str, tuple[str, str]] = {
    "h100_qwen7b": ("H100-80GB-SXM5", "Qwen2.5-7B"),
    "h100_llama8b": ("H100-80GB-SXM5", "Llama-3.1-8B"),
    "a100_qwen7b": ("A100-80GB-SXM4", "Qwen2.5-7B"),
    "h20_qwen32b": ("H20-96GB", "Qwen2.5-32B"),
    "h20_deepseek_mla": ("H20-96GB", "DeepSeek-V3-MLA-TP8"),
    "l40s_qwen7b": ("L40S-48GB", "Qwen2.5-7B"),
}


def build_hardware_calibrated_config(
    gpu_name: str,
    model_name: str,
    *,
    policy: HiSimPolicy | str = HiSimPolicy.LRU,
    page_size: int = 16,
    kv_mem_fraction: float = 0.88,
    l1_capacity_override: int | None = None,
    l2_dram_gb: float = 0.0,
    l3_nvme_gb: float = 0.0,
    enable_prefetch: bool = False,
    max_running_requests: int = 32,
    schedule_policy: str = "auto",
) -> tuple[HiSimConfig, dict[str, Any]]:
    """Derive a first-principles roofline-calibrated HiSimConfig from physical GPU + model specs."""
    if gpu_name not in GPU_SPECS:
        raise ValueError(f"Unknown GPU '{gpu_name}'; choose from {sorted(GPU_SPECS)}")
    if model_name not in MODEL_SPECS:
        raise ValueError(f"Unknown model '{model_name}'; choose from {sorted(MODEL_SPECS)}")

    gpu = GPU_SPECS[gpu_name]
    model = MODEL_SPECS[model_name]
    kv_bpt = model.kv_bytes_per_token
    kv_bpb = kv_bpt * page_size

    avail_kv_bytes = (gpu.hbm_gb * kv_mem_fraction - model.weight_gb_bf16) * (1024**3)
    if avail_kv_bytes <= kv_bpb and l1_capacity_override is None:
        raise ValueError(
            f"Model {model_name} ({model.weight_gb_bf16} GB) leaves insufficient HBM KV space on {gpu_name}"
        )

    l1_blocks = l1_capacity_override if l1_capacity_override is not None else max(1, int(avail_kv_bytes // kv_bpb))
    l2_blocks = int((l2_dram_gb * (1024**3)) // kv_bpb) if l2_dram_gb > 0.0 else 0
    l3_blocks = int((l3_nvme_gb * (1024**3)) // kv_bpb) if l3_nvme_gb > 0.0 else 0

    # Roofline compute & memory rates (tokens/ms and blocks/ms)
    flops_per_token = 2.0 * model.active_params_b * 1e9
    prefill_tok_ms = (gpu.fp16_tflops * 1e12 * gpu.mfu_prefill) / flops_per_token / 1000.0
    decode_tok_ms = (gpu.fp16_tflops * 1e12 * gpu.mfu_decode) / flops_per_token / 1000.0
    kv_read_blk_ms = (gpu.hbm_bw_gb_s * 1e9 * gpu.hbm_bw_util) / kv_bpb / 1000.0
    pcie_tok_ms = (gpu.pcie_bw_gb_s * 1e9 * gpu.pcie_util) / kv_bpt / 1000.0
    nvme_tok_ms = (gpu.nvme_bw_gb_s * 1e9 * gpu.nvme_util) / kv_bpt / 1000.0
    rdma_tok_ms = (gpu.rdma_bw_gb_s * 1e9 * gpu.rdma_util) / kv_bpt / 1000.0

    cfg = HiSimConfig(
        l1_capacity_blocks=l1_blocks,
        l2_capacity_blocks=l2_blocks,
        l3_capacity_blocks=l3_blocks,
        page_size=page_size,
        policy=policy,
        max_running_requests=max_running_requests,
        step_base_ms=gpu.step_base_ms,
        prefill_tokens_per_ms=round(prefill_tok_ms, 6),
        decode_tokens_per_ms=round(decode_tok_ms, 6),
        kv_read_blocks_per_ms=round(kv_read_blk_ms, 6),
        pcie_bw_tokens_per_ms=round(pcie_tok_ms, 6),
        pcie_base_latency_ms=gpu.pcie_base_latency_ms,
        nvme_bw_tokens_per_ms=round(nvme_tok_ms, 6),
        nvme_base_latency_ms=gpu.nvme_base_latency_ms,
        pd_transfer_bw_tokens_per_ms=round(rdma_tok_ms, 6),
        enable_prefetch=enable_prefetch,
        schedule_policy=schedule_policy,
    )
    derivation = {
        "gpu": gpu_name,
        "model": model_name,
        "kv_bytes_per_token": kv_bpt,
        "kv_bytes_per_block": kv_bpb,
        "l1_capacity_blocks": l1_blocks,
        "l2_capacity_blocks": l2_blocks,
        "l3_capacity_blocks": l3_blocks,
        "prefill_tokens_per_ms": cfg.prefill_tokens_per_ms,
        "decode_tokens_per_ms": cfg.decode_tokens_per_ms,
        "kv_read_blocks_per_ms": cfg.kv_read_blocks_per_ms,
        "pcie_bw_tokens_per_ms": cfg.pcie_bw_tokens_per_ms,
        "nvme_bw_tokens_per_ms": cfg.nvme_bw_tokens_per_ms,
        "pd_transfer_bw_tokens_per_ms": cfg.pd_transfer_bw_tokens_per_ms,
    }
    return cfg, derivation


def verify_hardware_analytical_parity() -> dict[str, Any]:
    """Verify exact closed-form analytical roofline + DMA timing parity across GPU profiles.

    Checks 3 independent analytical microbenchmarks per hardware profile:
      1. Pure prefill-bound TTFT: `TTFT == n_chunks * step_base_ms + prompt_tokens / prefill_tok_ms`
      2. Pure decode-bound ITL/TPOT on 100%-cached prompt: exact `max(compute_step, hbm_read_step)`
      3. PCIe L2 reload latency: exact `pcie_base_latency_ms + reloaded_tokens / pcie_bw_tokens_per_ms`
    """
    checks: list[dict[str, Any]] = []
    max_err_ms = 0.0

    for profile_key in ("h100_qwen7b", "a100_qwen7b", "h20_qwen32b", "h20_deepseek_mla"):
        gpu_name, model_name = PRESET_HARDWARE_PROFILES[profile_key]
        cfg, deriv = build_hardware_calibrated_config(
            gpu_name,
            model_name,
            policy=HiSimPolicy.LRU,
            page_size=16,
            l1_capacity_override=512,
            l2_dram_gb=0.0,
        )

        # Check 1: Single-chunk compute-bound prefill TTFT + multi-step decode ITL
        prompt_tok = 1024
        out_tok = 17  # 1st token at prefill end + 16 decode steps -> crosses 1 page boundary cleanly
        rec = HiSimTraceRecord(
            request_id="ana-1",
            session_id="ana-s",
            turn_index=0,
            arrival_ms=0.0,
            prompt_tokens=prompt_tok,
            output_tokens=out_tok,
            is_closed_loop=False,
            session_end=True,
        )
        res = run_hisim_pro([rec], cfg)
        o = res.outcomes[0]
        # Analytical TTFT: single chunk (1024 <= 2048)
        prefill_blks = prompt_tok // cfg.page_size
        expected_ttft = max(
            cfg.step_base_ms + prompt_tok / cfg.prefill_tokens_per_ms,
            cfg.step_base_ms + prefill_blks / cfg.kv_read_blocks_per_ms,
        )
        ttft_err = abs(o.ttft_ms - expected_ttft)

        # Analytical decode span over (out_tok - 1) = 16 steps:
        # At prefill end, generated=1, seq=1025 -> uses 64 prompt + 1 private = 65 blocks for all 16 remaining steps!
        dec_blks = 65
        expected_step = max(
            cfg.step_base_ms + 1.0 / cfg.decode_tokens_per_ms,
            cfg.step_base_ms + dec_blks / cfg.kv_read_blocks_per_ms,
        )
        expected_itl = expected_step
        itl_err = abs(o.itl_ms - expected_itl)

        # Check 2: L2 PCIe reload latency parity (evict 4-block prefix to L2, then reload)
        cfg_l2, _ = build_hardware_calibrated_config(
            gpu_name,
            model_name,
            policy=HiSimPolicy.LRU,
            page_size=16,
            l1_capacity_override=6,
            l2_dram_gb=1.0,  # 1 GB host DRAM (plenty of L2 blocks even for 32B models)
        )
        # Ensure L2 reload beats recompute by choosing large enough prefix (4 blocks = 64 tok)
        l2_trace = [
            HiSimTraceRecord("p0", "s0", 0, 0.0, 64, 0, token_ids=tuple(range(64)), is_closed_loop=False),
            HiSimTraceRecord("ev", "s1", 0, 50.0, 96, 0, token_ids=tuple(range(1000, 1096)), is_closed_loop=False),
            HiSimTraceRecord("p1", "s2", 0, 120.0, 64, 0, token_ids=tuple(range(64)), is_closed_loop=False),
        ]
        res_l2 = run_hisim_pro(l2_trace, cfg_l2)
        p1_out = {x.request_id: x for x in res_l2.outcomes}["p1"]
        # At t=120ms, admitting p1 evicts 4 blocks of `ev` via PCIe D2H simultaneously with
        # reloading p0 via PCIe H2D -> full-duplex 0.85x effective bandwidth derating applies!
        expected_pcie = cfg_l2.pcie_base_latency_ms + 64.0 / (cfg_l2.pcie_bw_tokens_per_ms * 0.85)
        # Reload only occurs if cost-aware gate accepted it (expected_pcie <= recomp * 1.15)
        recomp_64 = 64.0 / cfg_l2.prefill_tokens_per_ms
        if expected_pcie <= recomp_64 * 1.15:
            pcie_err = abs(p1_out.pcie_wait_ms - expected_pcie)
            l2_reloaded_ok = p1_out.l2_reloaded_tokens == 64
        else:
            pcie_err = 0.0 if p1_out.l2_reloaded_tokens == 0 else abs(p1_out.pcie_wait_ms - expected_pcie)
            l2_reloaded_ok = p1_out.l2_reloaded_tokens == 0

        err_cell = max(ttft_err, itl_err, pcie_err)
        max_err_ms = max(max_err_ms, err_cell)
        checks.append(
            {
                "profile": profile_key,
                "gpu": gpu_name,
                "model": model_name,
                "kv_bytes_per_token": deriv["kv_bytes_per_token"],
                "expected_ttft_ms": round(expected_ttft, 6),
                "sim_ttft_ms": round(o.ttft_ms, 6),
                "ttft_abs_err_ms": ttft_err,
                "expected_itl_ms": round(expected_itl, 6),
                "sim_itl_ms": round(o.itl_ms, 6),
                "itl_abs_err_ms": itl_err,
                "pcie_abs_err_ms": pcie_err,
                "l2_cost_gate_parity": l2_reloaded_ok,
                "passed": (err_cell < 1e-6 and l2_reloaded_ok),
            }
        )

    return {
        "all_passed": all(c["passed"] for c in checks),
        "max_abs_err_ms": max_err_ms,
        "profiles_verified": len(checks),
        "checks": checks,
    }
