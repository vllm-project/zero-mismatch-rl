# SPDX-License-Identifier: Apache-2.0
"""Dual-track cross-vendor (VLLM_XVENDOR_BI=1) and cross-arch (VLLM_BI_CROSS_ARCH=1)
forward dispatch helpers for mLite DeepSeek-V4.1-Flash (impl=vllm).

Keeps 100% of mLite's native VJP + STE backward untouched (adding clean PyTorch
fallbacks only when TransformerEngine or cuDNN DSA backward are absent, e.g. on
H200 inference-base containers), while matching vLLM Rollout forward bit-for-bit
across:
  - Track B (VLLM_XVENDOR_BI=1): AMD MI350X <-> NVIDIA H200 via dsv41_xvendor_C V2.5
  - Track A (VLLM_BI_CROSS_ARCH=1): NVIDIA GB200 <-> NVIDIA H200 via vllm BI XARCH
"""
from __future__ import annotations

import importlib
import importlib.util
import math
import os
from typing import Any

import numpy as np
import torch

_XV_EXT: Any | None = None
_HAS_TE: bool | None = None
_HAS_CSA_BWD: bool | None = None
_ROPE_CACHE: dict[tuple[Any, ...], torch.Tensor] = {}
_MOE_EP_CHUNK_M = 1024


def is_xvendor_mode() -> bool:
    return os.environ.get("VLLM_XVENDOR_BI", "0") == "1"


def is_xarch_mode() -> bool:
    return os.environ.get("VLLM_BI_CROSS_ARCH", "0") == "1"


def get_xv() -> Any:
    global _XV_EXT
    if _XV_EXT is not None:
        return _XV_EXT
    so_path = os.environ.get("VLLM_XVENDOR_EXT_SO", "").strip()
    if so_path:
        if not os.path.isfile(so_path):
            raise FileNotFoundError(f"VLLM_XVENDOR_EXT_SO missing: {so_path}")
        spec = importlib.util.spec_from_file_location("dsv41_xvendor_C", so_path)
        if spec is None or spec.loader is None:
            raise RuntimeError(f"Failed to load module spec from {so_path}")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        _XV_EXT = mod
        return mod
    mod = importlib.import_module("dsv41_xvendor_C")
    _XV_EXT = mod
    return mod


def has_te() -> bool:
    global _HAS_TE
    if _HAS_TE is None:
        try:
            import transformer_engine.pytorch.cpp_extensions  # noqa: F401

            _HAS_TE = True
        except Exception:
            _HAS_TE = False
    return _HAS_TE


def has_csa_bwd() -> bool:
    global _HAS_CSA_BWD
    if _HAS_CSA_BWD is None:
        try:
            from megatron.core.transformer.experimental_attention_variant.csa_utils import (
                fused_sparse_attention as sparse,
            )

            sparse._ensure_dsa_namespace()
            _HAS_CSA_BWD = True
        except Exception:
            _HAS_CSA_BWD = False
    return _HAS_CSA_BWD


@torch.no_grad()
def canonical_fp8_block(weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact 3-step idempotent (32, 32) E8M0 block-FP8 quantization matching export.to_release."""
    from megatron.lite.primitive.ckpt.hf_weights import _dequantize_block_scaled_tensor
    from megatron.lite.primitive.quantization.block_fp8 import quantize_block_fp8

    t = weight.detach()
    codes, scale = quantize_block_fp8(t, (32, 32), scale_format="e8m0")
    for _ in range(3):
        decoded = _dequantize_block_scaled_tensor(codes, scale, t.shape).bfloat16()
        again, descale = quantize_block_fp8(decoded, (32, 32), scale_format="e8m0")
        if torch.equal(scale.view(torch.uint8), descale.view(torch.uint8)) and torch.equal(
            codes.view(torch.uint8), again.view(torch.uint8)
        ):
            return codes.contiguous(), scale.contiguous()
        codes, scale = again, descale
    return codes.contiguous(), scale.contiguous()


@torch.no_grad()
def canonical_mxfp4(weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact 3-step idempotent MXFP4 quantization matching export.to_release."""
    from megatron.lite.primitive.ckpt.hf_weights import _dequantize_block_scaled_tensor
    from megatron.lite.primitive.quantization.mxfp4 import quantize_mxfp4

    t = weight.detach()
    codes, scale = quantize_mxfp4(t)
    for _ in range(3):
        decoded = _dequantize_block_scaled_tensor(codes, scale, t.shape).bfloat16()
        again, descale = quantize_mxfp4(decoded)
        if torch.equal(scale.view(torch.uint8), descale.view(torch.uint8)) and torch.equal(
            codes.view(torch.uint8), again.view(torch.uint8)
        ):
            return codes.contiguous(), scale.contiguous()
        codes, scale = again, descale
    return codes.contiguous(), scale.contiguous()


@torch.no_grad()
def canonical_expert_mxfp4_batch(weights: list[torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
    """Canonicalized [E_loc, N, K/2] uint8 codes and [E_loc, N, K/32] uint8 UE8M0 scales."""
    codes_list = []
    scales_list = []
    for w in weights:
        c, s = canonical_mxfp4(w)
        codes_list.append(c.view(torch.uint8))
        scales_list.append(s.view(torch.uint8))
    return torch.stack(codes_list, dim=0).contiguous(), torch.stack(scales_list, dim=0).contiguous()


def _yarn_find_correction_dim_f64(
    num_rotations: float,
    dim: int,
    base: float,
    max_position_embeddings: int,
) -> float:
    return (dim * math.log(max_position_embeddings / (num_rotations * 2.0 * math.pi))) / (
        2.0 * math.log(base)
    )


def _yarn_find_correction_range_f64(
    low_rot: float,
    high_rot: float,
    dim: int,
    base: float,
    max_position_embeddings: int,
) -> tuple[int, int]:
    low = math.floor(_yarn_find_correction_dim_f64(low_rot, dim, base, max_position_embeddings))
    high = math.ceil(_yarn_find_correction_dim_f64(high_rot, dim, base, max_position_embeddings))
    return max(low, 0), min(high, dim - 1)


def build_exact_dsv4_cos_sin_cache_mlite(
    release: Any,
    compress_ratio: int,
    device: torch.device,
    *,
    max_pos_override: int | None = None,
) -> torch.Tensor:
    """Bit-identical CPU float64 -> float32 RoPE cache matching vLLM xvendor loader."""
    rotary_dim = int(release.qk_rope_head_dim)
    if compress_ratio and int(compress_ratio) > 0:
        base = float(release.compress_rope_theta)
        scaling_factor = float(release.rotary_scaling_factor)
        max_pos_orig = int(release.original_max_position_embeddings)
        beta_fast = float(release.beta_fast)
        beta_slow = float(release.beta_slow)
        mscale_all_dim = float(getattr(release, "mscale_all_dim", 0.0) or 0.0)
        mscale_cfg = float(getattr(release, "mscale", 1.0) or 1.0)
        if scaling_factor <= 1.0:
            mscale = 1.0
        elif mscale_all_dim > 0.0:
            mscale = float(0.1 * mscale_all_dim * math.log(scaling_factor) + 1.0)
        else:
            mscale = mscale_cfg
        total_pos = int(max_pos_override or release.max_position_embeddings)
    else:
        base = float(release.rope_theta)
        scaling_factor = 1.0
        max_pos_orig = int(release.original_max_position_embeddings)
        beta_fast = 32.0
        beta_slow = 1.0
        mscale = 1.0
        total_pos = int(max_pos_override or release.max_position_embeddings)

    key = (
        rotary_dim,
        base,
        scaling_factor,
        max_pos_orig,
        total_pos,
        beta_fast,
        beta_slow,
        mscale,
        str(device),
    )
    cached = _ROPE_CACHE.get(key)
    if cached is not None:
        return cached

    half_dim = rotary_dim // 2
    idx = np.arange(0, rotary_dim, 2, dtype=np.float64)
    pos_freqs = np.power(base, idx / float(rotary_dim))
    inv_freq_extrap = 1.0 / pos_freqs
    if scaling_factor == 1.0:
        inv_freq = inv_freq_extrap
    else:
        inv_freq_interp = 1.0 / (scaling_factor * pos_freqs)
        low, high = _yarn_find_correction_range_f64(
            beta_fast, beta_slow, rotary_dim, base, max_pos_orig
        )
        high_f = float(high) + 0.001 if low == high else float(high)
        linear = (np.arange(half_dim, dtype=np.float64) - float(low)) / (high_f - float(low))
        ramp = np.clip(linear, 0.0, 1.0)
        inv_freq_mask = 1.0 - ramp
        inv_freq = inv_freq_interp * (1.0 - inv_freq_mask) + inv_freq_extrap * inv_freq_mask

    t = np.arange(total_pos, dtype=np.float64)
    freqs = np.outer(t, inv_freq)
    cos = (np.cos(freqs) * mscale).astype(np.float32)
    sin = (np.sin(freqs) * mscale).astype(np.float32)
    cache_np = np.concatenate([cos, sin], axis=-1)
    cache_np[cache_np == 0.0] = 0.0
    cache_t = torch.from_numpy(cache_np).to(device=device, dtype=torch.float32)
    _ROPE_CACHE[key] = cache_t
    return cache_t


def build_exact_mhc_broadcast_weight_mlite(
    fn: torch.Tensor, copies: int, width: int
) -> torch.Tensor:
    w_cpu = fn.detach().cpu().to(torch.float64)
    bcast = w_cpu.view(-1, copies, width).sum(dim=1).to(torch.float32)
    return bcast.to(device=fn.device).contiguous()


def xv_dense_linear_bf16(
    x_bf16: torch.Tensor,
    w_u8: torch.Tensor,
    ws_u8: torch.Tensor,
    w_scale_rows: int = 32,
) -> torch.Tensor:
    xv = get_xv()
    return xv.mxfp8_linear_bf16_raw_v2(
        x_bf16.contiguous(),
        w_u8.view(torch.uint8).contiguous(),
        ws_u8.view(torch.uint8).contiguous(),
        int(w_scale_rows),
    )


def xv_grouped_wo_a_forward(
    attn_out: torch.Tensor,
    w_u8: torch.Tensor,
    ws_u8: torch.Tensor,
    positions: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    n_heads: int,
    n_groups: int,
) -> torch.Tensor:
    xv = get_xv()
    M = int(attn_out.shape[0])
    head_dim = int(attn_out.shape[-1])
    padded_heads = 64 if n_heads <= 64 else 128
    if attn_out.shape[1] < padded_heads:
        ao_pad = torch.nn.functional.pad(
            attn_out.bfloat16(), (0, 0, 0, padded_heads - attn_out.shape[1])
        ).contiguous()
    else:
        ao_pad = attn_out.bfloat16().contiguous()
    o_grp = xv.inv_rope_grouped_bf16_exact(
        ao_pad, positions.to(torch.int64).contiguous(), cos_sin_cache, int(n_heads), int(n_groups)
    )
    N_tot, K = int(w_u8.shape[0]), int(w_u8.shape[1])
    gN = N_tot // n_groups
    gsN = int(ws_u8.shape[0]) // n_groups
    w_g = w_u8.view(torch.uint8).contiguous().view(n_groups, gN, K)
    ws_g = ws_u8.view(torch.uint8).contiguous().view(n_groups, gsN, K // 32)
    z_flat = xv.mxfp8_linear_bf16_grouped_raw_v2(o_grp, w_g, ws_g, 32)
    return z_flat.view(M, n_groups, gN)


def xv_moe_forward_exact(
    x: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    w13_u8: torch.Tensor,
    w13_s: torch.Tensor,
    w2_u8: torch.Tensor,
    w2_s: torch.Tensor,
    s1_u8: torch.Tensor | None,
    s1_s: torch.Tensor | None,
    s2_u8: torch.Tensor | None,
    s2_s: torch.Tensor | None,
    limit: float | None,
    ep_group: Any,
) -> torch.Tensor:
    """Bit-identical V2.5 dsv41_xvendor_C MoE forward matching vLLM xvendor_moe_forward."""
    xv = get_xv()
    x_bf16 = x.bfloat16().contiguous()
    M_local, H = int(x_bf16.shape[0]), int(x_bf16.shape[1])
    device = x_bf16.device
    topk = int(topk_ids.shape[1])
    swiglu_limit = float(limit) if limit is not None else 0.0
    ti = topk_ids.to(torch.int32).contiguous()
    tw = topk_weights.to(torch.float32).contiguous()

    # 1. Shared expert (exact 7+7+4 raw-E4M3 -> clamped SwiGLU -> 7+7+4 raw-E4M3)
    if s1_u8 is not None and s2_u8 is not None and M_local > 0:
        gu = xv.mxfp8_linear_bf16_raw_v2(x_bf16, s1_u8, s1_s, 32)
        act = xv.silu_mul_clamped_exact(gu, swiglu_limit)
        shared_out = xv.mxfp8_linear_bf16_raw_v2(act, s2_u8, s2_s, 32)
    else:
        shared_out = torch.zeros_like(x_bf16)

    # 2. Routed MXFP4 experts (EP=1 or EP>1 pure-byte chunked AllGather + AllToAll)
    E_loc = int(w13_u8.shape[0])
    ep_size = int(ep_group.size()) if ep_group is not None else 1
    ep_rank = int(ep_group.rank()) if ep_group is not None else 0
    e_start = ep_rank * E_loc

    if ep_size == 1:
        if M_local == 0:
            return shared_out
        routed_out = torch.empty((M_local, H), dtype=torch.bfloat16, device=device)
        for off in range(0, M_local, _MOE_EP_CHUNK_M):
            end = min(off + _MOE_EP_CHUNK_M, M_local)
            xc = x_bf16[off:end]
            tic = ti[off:end]
            twc = tw[off:end]
            offsets, sorted_slots, slot_to_sorted = xv.moe_build_schedule(tic, 0, E_loc)
            A_u8, As = xv.moe_gather_mxfp8_raw_v2(xc, sorted_slots, offsets, topk)
            h13 = xv.moe_mxfp4_grouped_mm_raw_v2(A_u8, As, w13_u8, w13_s, offsets, ep_size, False)
            M_u8, Ms = xv.moe_silu_mul_clamped_mxfp8_raw_v2(h13, offsets, swiglu_limit)
            h2 = xv.moe_mxfp4_grouped_mm_raw_v2(M_u8, Ms, w2_u8, w2_s, offsets, ep_size, False)
            routed_out[off:end] = xv.moe_finalize_bf16(h2, twc, slot_to_sorted, end - off, topk)
        return xv.bf16_add_exact(shared_out, routed_out)

    # EP > 1: uniform slot across EP ranks
    slot_t = torch.tensor([M_local], dtype=torch.int64, device=device)
    torch.distributed.all_reduce(slot_t, op=torch.distributed.ReduceOp.MAX, group=ep_group)
    slot = int(slot_t.item())
    if slot == 0:
        return shared_out

    if M_local < slot:
        x_pad = torch.cat(
            [x_bf16, torch.zeros((slot - M_local, H), dtype=torch.bfloat16, device=device)], dim=0
        )
        ti_pad = torch.cat(
            [ti, torch.full((slot - M_local, topk), -1, dtype=torch.int32, device=device)], dim=0
        )
        tw_pad = torch.cat(
            [tw, torch.zeros((slot - M_local, topk), dtype=torch.float32, device=device)], dim=0
        )
    else:
        x_pad, ti_pad, tw_pad = x_bf16, ti, tw

    routed_pad = torch.empty((slot, H), dtype=torch.bfloat16, device=device)
    for off in range(0, slot, _MOE_EP_CHUNK_M):
        end = min(off + _MOE_EP_CHUNK_M, slot)
        c_m = end - off
        xc = x_pad[off:end].contiguous()
        tic = ti_pad[off:end].contiguous()
        twc = tw_pad[off:end].contiguous()

        all_x = torch.empty((ep_size * c_m, H), dtype=torch.bfloat16, device=device)
        torch.distributed.all_gather_into_tensor(all_x, xc, group=ep_group)
        all_ti = torch.empty((ep_size * c_m, topk), dtype=torch.int32, device=device)
        torch.distributed.all_gather_into_tensor(all_ti, tic, group=ep_group)

        offsets, sorted_slots, slot_to_sorted = xv.moe_build_schedule(all_ti, e_start, E_loc)
        A_u8, As = xv.moe_gather_mxfp8_raw_v2(all_x, sorted_slots, offsets, topk)
        h13 = xv.moe_mxfp4_grouped_mm_raw_v2(A_u8, As, w13_u8, w13_s, offsets, ep_size, False)
        M_u8, Ms = xv.moe_silu_mul_clamped_mxfp8_raw_v2(h13, offsets, swiglu_limit)
        h2 = xv.moe_mxfp4_grouped_mm_raw_v2(M_u8, Ms, w2_u8, w2_s, offsets, ep_size, False)

        send_buf = xv.moe_ep_pack_send_bf16(h2, slot_to_sorted, ep_size, c_m, topk)
        recv_buf = torch.empty_like(send_buf)
        torch.distributed.all_to_all_single(recv_buf, send_buf, group=ep_group)
        routed_pad[off:end] = xv.moe_ep_finalize_bf16(recv_buf, twc, tic, E_loc)

    return xv.bf16_add_exact(shared_out, routed_pad[:M_local])


_B32_MXFP4_EXT = None


def _get_b32_mxfp4_ext():
    global _B32_MXFP4_EXT
    if _B32_MXFP4_EXT is None:
        import importlib

        for _name in ("vllm.block32_mxfp4_grouped_mm_sm100", "vllm.block32_mxfp4_grouped_mm_sm90"):
            try:
                _B32_MXFP4_EXT = importlib.import_module(_name)
                break
            except ImportError:
                pass
        if _B32_MXFP4_EXT is None:
            raise ImportError("block32_mxfp4_grouped_mm extension not found")
    return _B32_MXFP4_EXT


def xarch_moe_forward_exact(
    x: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    w13_codes: torch.Tensor,
    w13_scales: torch.Tensor,
    w2_codes: torch.Tensor,
    w2_scales: torch.Tensor,
    s1_codes: torch.Tensor | None,
    s1_scales: torch.Tensor | None,
    s2_codes: torch.Tensor | None,
    s2_scales: torch.Tensor | None,
    limit: float | None,
    ep_group: Any,
) -> torch.Tensor:
    """Cross-arch (SM90 <-> SM100) BI MoE forward matching vLLM VLLM_BI_CROSS_ARCH=1."""
    from vllm.model_executor.kernels.batch_invariant import (
        block32_scaled_mm,
        silu_mul_bf16,
    )
    from vllm.model_executor.layers.quantization.utils.mxfp8_utils import mxfp8_e4m3_quantize

    ext = _get_b32_mxfp4_ext()
    x_bf16 = x.bfloat16().contiguous()
    M_local, H = int(x_bf16.shape[0]), int(x_bf16.shape[1])
    device = x_bf16.device
    topk = int(topk_ids.shape[1])
    E_loc = int(w13_codes.shape[0])
    ep_size = int(ep_group.size()) if ep_group is not None else 1
    ep_rank = int(ep_group.rank()) if ep_group is not None else 0
    e_start = ep_rank * E_loc

    # 1. Shared expert matching DeepseekV4MLP (block32_scaled_mm + SiluAndMulWithClamp + mxfp8)
    if s1_codes is not None and s2_codes is not None and M_local > 0:
        a_q, a_s = mxfp8_e4m3_quantize(x_bf16, is_sf_swizzled_layout=False)
        gu = block32_scaled_mm(
            a_q,
            a_s,
            s1_codes.view(torch.float8_e4m3fn),
            s1_scales.view(torch.uint8),
            torch.bfloat16,
            weight_scale_group_rows=32,
        )
        if limit is not None and hasattr(torch.ops, "_C") and hasattr(torch.ops._C, "silu_and_mul_with_clamp"):
            mid = torch.empty((M_local, gu.shape[-1] // 2), dtype=gu.dtype, device=device)
            torch.ops._C.silu_and_mul_with_clamp(mid, gu, float(limit), 1.0, 0.0)
        else:
            mid = silu_mul_bf16(gu, clamp_limit=limit)
        m_q, m_s = mxfp8_e4m3_quantize(mid, is_sf_swizzled_layout=False)
        shared_out = block32_scaled_mm(
            m_q,
            m_s,
            s2_codes.view(torch.float8_e4m3fn),
            s2_scales.view(torch.uint8),
            torch.bfloat16,
            weight_scale_group_rows=32,
        )
    else:
        shared_out = torch.zeros_like(x_bf16)

    # 2. Routed experts via pure-byte EP AllGather + Block32Mxfp4GroupedExperts exact sequence
    slot_t = torch.tensor([M_local], dtype=torch.int64, device=device)
    if ep_size > 1:
        torch.distributed.all_reduce(slot_t, op=torch.distributed.ReduceOp.MAX, group=ep_group)
    slot = int(slot_t.item())
    if slot == 0:
        return shared_out

    ti = topk_ids.to(torch.int32).contiguous()
    tw = topk_weights.to(torch.float32).contiguous()
    if M_local < slot:
        x_pad = torch.cat(
            [x_bf16, torch.zeros((slot - M_local, H), dtype=torch.bfloat16, device=device)], dim=0
        )
        ti_pad = torch.cat(
            [ti, torch.full((slot - M_local, topk), -1, dtype=torch.int32, device=device)], dim=0
        )
        tw_pad = torch.cat(
            [tw, torch.zeros((slot - M_local, topk), dtype=torch.float32, device=device)], dim=0
        )
    else:
        x_pad, ti_pad, tw_pad = x_bf16, ti, tw

    if ep_size > 1:
        all_x = torch.empty((ep_size * slot, H), dtype=torch.bfloat16, device=device)
        torch.distributed.all_gather_into_tensor(all_x, x_pad, group=ep_group)
        all_ti = torch.empty((ep_size * slot, topk), dtype=torch.int32, device=device)
        torch.distributed.all_gather_into_tensor(all_ti, ti_pad, group=ep_group)
        all_tw = torch.empty((ep_size * slot, topk), dtype=torch.float32, device=device)
        torch.distributed.all_gather_into_tensor(all_tw, tw_pad, group=ep_group)
    else:
        all_x, all_ti, all_tw = x_pad, ti_pad, tw_pad

    num_all_toks = ep_size * slot
    total_slots = num_all_toks * topk
    expert_map = torch.full((ep_size * E_loc,), -1, dtype=torch.int32, device=device)
    expert_map[e_start : e_start + E_loc] = torch.arange(E_loc, dtype=torch.int32, device=device)

    use_bm32 = (
        hasattr(ext, "block32_route_and_schedule_v4")
        and hasattr(ext, "block32_mxfp4_grouped_mm_v4")
        and (H % 256 == 0)
        and ((w13_codes.shape[1] // 2) % 256 == 0)
    )
    tile_m = 32 if use_bm32 else 16
    max_tiles = min(total_slots, E_loc) + (total_slots // tile_m)

    if use_bm32:
        (
            expert_offsets,
            tile_expert,
            tile_m_local,
            slot_to_packed,
            packed_to_slot,
        ) = ext.block32_route_and_schedule_v4(all_ti, expert_map, E_loc, max_tiles, tile_m)
    else:
        (
            expert_offsets,
            tile_expert,
            tile_m_local,
            slot_to_packed,
            packed_to_slot,
        ) = ext.block32_route_and_schedule(all_ti, expert_map, E_loc, max_tiles)

    tok_q, tok_s = mxfp8_e4m3_quantize(all_x, is_sf_swizzled_layout=False)
    a1_q, a1_s = ext.block32_gather_mxfp8(
        tok_q, tok_s, packed_to_slot, expert_offsets, E_loc, topk
    )
    if use_bm32:
        mm1 = ext.block32_mxfp4_grouped_mm_v4(
            a1_q,
            a1_s.view(torch.uint8),
            w13_codes.view(torch.uint8),
            w13_scales.view(torch.uint8),
            expert_offsets,
            tile_expert,
            tile_m_local,
            tile_m,
        )
    else:
        mm1 = ext.block32_mxfp4_grouped_mm(
            a1_q,
            a1_s.view(torch.uint8),
            w13_codes.view(torch.uint8),
            w13_scales.view(torch.uint8),
            expert_offsets,
            tile_expert,
            tile_m_local,
        )
    a2_q, a2_s = ext.block32_silu_mul_mxfp8_quant(mm1, expert_offsets, E_loc, limit)
    if use_bm32:
        mm2 = ext.block32_mxfp4_grouped_mm_v4(
            a2_q,
            a2_s.view(torch.uint8),
            w2_codes.view(torch.uint8),
            w2_scales.view(torch.uint8),
            expert_offsets,
            tile_expert,
            tile_m_local,
            tile_m,
        )
    else:
        mm2 = ext.block32_mxfp4_grouped_mm(
            a2_q,
            a2_s.view(torch.uint8),
            w2_codes.view(torch.uint8),
            w2_scales.view(torch.uint8),
            expert_offsets,
            tile_expert,
            tile_m_local,
        )

    # Exact bit-for-bit replica of vLLM AgRsAll2AllManager + block32_mxfp4_finalize + fixed_rank_sum_into:
    # 1. Each rank finalizes its own local experts into BF16 partial sums [ep_size * slot, H].
    local_out = torch.empty((num_all_toks, H), dtype=torch.bfloat16, device=device)
    ext.block32_mxfp4_finalize(mm2, slot_to_packed, all_tw, local_out, False)

    # 2. Pure-byte AllToAll routes rank r's partial sum for dest rank d -> recv_buf[r] on rank d.
    send_buf = local_out.view(ep_size, slot, H)
    if ep_size > 1:
        recv_buf = torch.empty_like(send_buf)
        torch.distributed.all_to_all_single(recv_buf, send_buf, group=ep_group)
        # 3. Strict rank-order (r = 0..ep_size-1) FP32 sum -> BF16 (matches _vllm_fixed_rank_sum_C bit-for-bit).
        acc = recv_buf[0, :M_local].float()
        for r in range(1, ep_size):
            acc = acc + recv_buf[r, :M_local].float()
        routed_out = acc.bfloat16()
    else:
        routed_out = send_buf[0, :M_local]
    return shared_out + routed_out


def xv_build_v4_584b_swa_cache(
    kv: torch.Tensor,
    positions: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    plan: Any,
    layout: Any,
) -> torch.Tensor:
    """Pack SWA KV into real 584B V4 uint8 pages via xv.kv_rope_insert_v4_exact."""
    xv = get_xv()
    cache = torch.zeros((plan.swa_blocks, 64, 584), dtype=torch.uint8, device=kv.device)
    xv.kv_rope_insert_v4_exact(
        kv.bfloat16().contiguous(),
        positions.to(torch.int64).contiguous(),
        plan.swa_slots[: kv.shape[0]].to(torch.int64).contiguous(),
        cos_sin_cache,
        cache,
        1,
        64,
    )
    return cache


def xv_build_v4_584b_comp_cache(
    latent: torch.Tensor,
    positions: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    plan: Any,
    comp_slots: torch.Tensor,
    ratio: int,
) -> torch.Tensor:
    """Pack compressed KV latent into real 584B V4 uint8 pages via xv.kv_rope_insert_v4_exact."""
    xv = get_xv()
    cache = torch.zeros((plan.comp_blocks, 64, 584), dtype=torch.uint8, device=latent.device)
    xv.kv_rope_insert_v4_exact(
        latent.bfloat16().contiguous(),
        positions.to(torch.int64).contiguous(),
        comp_slots.to(torch.int64).contiguous(),
        cos_sin_cache,
        cache,
        int(ratio),
        64,
    )
    return cache


def xv_unpack_v4_584b_pages_to_rows(pages_584: torch.Tensor, n_rows: int) -> torch.Tensor:
    """Convert segregated V4 584B pages [B, 64, 584] -> flat per-row [n_rows, 584] (576B body + 8B scales)."""
    if n_rows == 0:
        return torch.empty((0, 584), dtype=torch.uint8, device=pages_584.device)
    flat = pages_584.view(pages_584.shape[0], -1)
    bs = int(pages_584.shape[1])
    body = flat[:, : bs * 576].reshape(-1, 576)[:n_rows]
    scales = flat[:, bs * 576 :].reshape(-1, 8)[:n_rows]
    return torch.cat([body, scales], dim=-1).contiguous()


def xv_scatter_v4_584b_rows_to_pages(
    dst_pages_584: torch.Tensor, dst_slots: torch.Tensor, src_rows_584: torch.Tensor
) -> None:
    """Scatter flat per-row [N, 584] (576B body + 8B scales) into segregated V4 584B pages [B, 64, 584]."""
    if src_rows_584.shape[0] == 0:
        return
    bs = int(dst_pages_584.shape[1])
    flat = dst_pages_584.view(dst_pages_584.shape[0], -1)
    blks = (dst_slots // bs).long()
    offs = (dst_slots % bs).long()
    body_view = flat[:, : bs * 576].view(-1, bs, 576)
    scale_view = flat[:, bs * 576 :].view(-1, bs, 8)
    body_view[blks, offs] = src_rows_584[:, :576]
    scale_view[blks, offs] = src_rows_584[:, 576:]


def xv_paged_sparse_mla_attend(
    q_padded: torch.Tensor,
    swa_cache_584: torch.Tensor,
    comp_cache_584: torch.Tensor | None,
    topk: torch.Tensor,
    ratio: int,
    sink: torch.Tensor,
    scale: float,
    layout: Any,
    plan: Any,
    n_heads: int,
    window: int,
) -> torch.Tensor:
    """Exact V2.5 Sparse MLA + SWA attention matching vLLM xvendor_attention_forward."""
    xv = get_xv()
    rows = int(q_padded.shape[0])
    head_dim = int(q_padded.shape[-1])
    padded = int(q_padded.shape[1])
    attn_out = torch.zeros((rows, padded, head_dim), dtype=torch.bfloat16, device=q_padded.device)
    topk_k = int(topk.shape[1]) if ratio > 0 and topk is not None else 0
    xv.sparse_mla_swa_v4_exact(
        q_padded.bfloat16().contiguous(),
        comp_cache_584 if ratio > 0 else None,
        plan.comp_table if ratio > 0 else None,
        topk.to(torch.int32).contiguous() if ratio > 0 else None,
        swa_cache_584,
        plan.swa_table,
        plan.token_to_req.to(torch.int32).contiguous(),
        layout.positions.to(torch.int64).contiguous(),
        plan.replay_start.to(torch.int32).contiguous(),
        plan.is_valid.to(torch.bool).contiguous(),
        sink.float().contiguous(),
        attn_out,
        int(n_heads),
        int(topk_k),
        int(ratio),
        int(window),
        float(scale),
    )
    return attn_out[:, :n_heads].contiguous()
