# SPDX-License-Identifier: Apache-2.0
"""Cross-arch SM90 <-> SM100 0-bit-diff MXFP4 x MXFP8 Grouped MoE Experts."""
from __future__ import annotations

import torch
import torch.nn.functional as F

import vllm.model_executor.layers.fused_moe.modular_kernel as mk
from vllm import envs
from vllm.logger import init_logger
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.config import (
    FusedMoEConfig,
    FusedMoEParallelConfig,
    FusedMoEQuantConfig,
)
from vllm.model_executor.layers.fused_moe.topk_weight_and_reduce import (
    TopKWeightAndReduceNoOP,
)
from vllm.model_executor.layers.quantization.utils.mxfp8_utils import (
    mxfp8_e4m3_quantize,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    QuantKey,
    kMxfp4Static,
    kMxfp8Dynamic,
)
from vllm.platforms import current_platform

logger = init_logger(__name__)

_EXT_MOD = None


def _get_b32_mxfp4_ext():
    global _EXT_MOD
    if _EXT_MOD is None:
        import importlib
        for _name in ("vllm.block32_mxfp4_grouped_mm_sm90", "vllm.block32_mxfp4_grouped_mm_sm100"):
            try:
                _EXT_MOD = importlib.import_module(_name)
                break
            except ImportError:
                pass
        if _EXT_MOD is None:
            raise ImportError("block32_mxfp4_grouped_mm extension not found")
    return _EXT_MOD


class Block32Mxfp4GroupedExperts(mk.FusedMoEExpertsModular):
    """Cross-arch SM90<->SM100 strict 0-bit-diff MXFP4xMXFP8 grouped MoE backend.

    Uses `block32_mxfp4_grouped_mm` (4-stage cp.async + branchless PRMT.B32
    lossless E2M1->E4M3 + mma.sync.m16n8k32 + IEEE-754 .rn UE8M0 scaling),
    producing bit-for-bit identical BF16 outputs across H200 (SM90) and
    GB200 (SM100) with zero weight shuffling.
    """

    @staticmethod
    def activation_format() -> mk.FusedMoEActivationFormat:
        return mk.FusedMoEActivationFormat.Standard

    @staticmethod
    def _supports_current_device() -> bool:
        p = current_platform
        if not (
            p.is_cuda()
            and (p.is_device_capability_family(90) or p.is_device_capability_family(100))
        ):
            return False
        try:
            _get_b32_mxfp4_ext()
            return True
        except Exception:
            return False

    @staticmethod
    def _supports_batch_invariance() -> bool:
        return True

    @staticmethod
    def _supports_no_act_and_mul() -> bool:
        return False

    @staticmethod
    def _supports_quant_scheme(
        weight_key: QuantKey | None,
        activation_key: QuantKey | None,
    ) -> bool:
        return (weight_key, activation_key) in (
            (kMxfp4Static, None),
            (kMxfp4Static, kMxfp8Dynamic),
        )

    @staticmethod
    def _supports_activation(activation: MoEActivation) -> bool:
        return activation == MoEActivation.SILU

    @staticmethod
    def _supports_parallel_config(moe_parallel_config: FusedMoEParallelConfig) -> bool:
        return True

    def supports_expert_map(self) -> bool:
        return True

    def finalize_weight_and_reduce_impl(self) -> mk.TopKWeightAndReduce:
        return TopKWeightAndReduceNoOP()

    def workspace_shapes(
        self,
        M: int,
        N: int,
        K: int,
        topk: int,
        global_num_experts: int,
        local_num_experts: int,
        expert_tokens_meta: mk.ExpertTokensMetadata | None,
        activation: MoEActivation,
    ) -> tuple[tuple[int, int], tuple[int, int], tuple[int, int]]:
        return (1, 1), (1, 1), (M, K)

    def apply(
        self,
        output: torch.Tensor,
        hidden_states: torch.Tensor,
        w1: torch.Tensor,
        w2: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        activation: MoEActivation,
        global_num_experts: int,
        expert_map: torch.Tensor | None,
        a1q_scale: torch.Tensor | None,
        a2_scale: torch.Tensor | None,
        workspace13: torch.Tensor,
        workspace2: torch.Tensor,
        expert_tokens_meta: mk.ExpertTokensMetadata | None,
        apply_router_weight_on_input: bool,
    ) -> None:
        ext = _get_b32_mxfp4_ext()
        num_tokens, H = hidden_states.shape
        topk = topk_ids.shape[1]
        E = w1.shape[0]
        dev = hidden_states.device

        if num_tokens == 0:
            return

        w1_scale = self.w1_scale
        w2_scale = self.w2_scale
        assert w1_scale is not None and w2_scale is not None

        clamp_limit = self.quant_config.gemm1_clamp_limit
        if clamp_limit is None and self.moe_config is not None:
            clamp_limit = self.moe_config.swiglu_limit

        total_slots = num_tokens * topk
        use_fast_v7 = (
            hasattr(ext, "block32_route_and_schedule_v4")
            and hasattr(ext, "block32_mxfp4_grouped_mm_v4")
            and (H % 256 == 0)
            and ((w1.shape[1] // 2) % 256 == 0)
        )
        if use_fast_v7:
            # Decode bs=8 (total_slots <= 1024): almost every expert has <=8 tokens ->
            # tile_m=8 launches SM90 v14c_bm8 / SM100 tcgen05 v10c_bm8 (LB=3).
            # Decode bs=32..64 (total_slots < 12288): tile_m=16 launches SM90 v14c_bm16 /
            # SM100 tcgen05 v10c_bm16 (LB=3, STACK=0) so active expert weights are read once!
            # Prefill (total_slots >= 12288, incl. M=2048 topk=6): tile_m=32 launches
            # SM90 v14c_bm32 / SM100 tcgen05 v10b_bm32!
            if total_slots <= 1024:
                tile_m = 8
            elif total_slots < 12288:
                tile_m = 16
            else:
                tile_m = 32
        else:
            tile_m = 16
        # Static upper bound on tile_m-row tiles across E experts (zero host sync).
        max_tiles = min(total_slots, E) + (total_slots // tile_m)
        if (
            hasattr(ext, "block32_route_and_schedule")
            and hasattr(ext, "block32_gather_mxfp8")
            and hasattr(ext, "block32_gather_mul_mxfp8_quant")
            and hasattr(ext, "block32_silu_mul_mxfp8_quant")
            and hasattr(ext, "block32_mxfp4_finalize")
            and w1.shape[1] % 64 == 0
        ):
            if use_fast_v7:
                (
                    expert_offsets,
                    tile_expert,
                    tile_m_local,
                    slot_to_packed,
                    packed_to_slot,
                ) = ext.block32_route_and_schedule_v4(
                    topk_ids, expert_map, E, max_tiles, tile_m
                )
            else:
                (
                    expert_offsets,
                    tile_expert,
                    tile_m_local,
                    slot_to_packed,
                    packed_to_slot,
                ) = ext.block32_route_and_schedule(topk_ids, expert_map, E, max_tiles)
            if hidden_states.dtype == torch.float8_e4m3fn and a1q_scale is not None:
                a1_q, a1_s = ext.block32_gather_mxfp8(
                    hidden_states, a1q_scale, packed_to_slot, expert_offsets, E, topk
                )
            elif apply_router_weight_on_input:
                a1_q, a1_s = ext.block32_gather_mul_mxfp8_quant(
                    hidden_states, topk_weights, packed_to_slot, expert_offsets, E, topk
                )
            else:
                tok_q, tok_s = mxfp8_e4m3_quantize(
                    hidden_states, is_sf_swizzled_layout=False
                )
                a1_q, a1_s = ext.block32_gather_mxfp8(
                    tok_q, tok_s, packed_to_slot, expert_offsets, E, topk
                )
            if use_fast_v7:
                mm1 = ext.block32_mxfp4_grouped_mm_v4(
                    a1_q,
                    a1_s.view(torch.uint8),
                    w1,
                    w1_scale.view(torch.uint8),
                    expert_offsets,
                    tile_expert,
                    tile_m_local,
                    tile_m,
                )
            else:
                mm1 = ext.block32_mxfp4_grouped_mm(
                    a1_q,
                    a1_s.view(torch.uint8),
                    w1,
                    w1_scale.view(torch.uint8),
                    expert_offsets,
                    tile_expert,
                    tile_m_local,
                )
            a2_q, a2_s = ext.block32_silu_mul_mxfp8_quant(
                mm1, expert_offsets, E, clamp_limit
            )
            if use_fast_v7:
                mm2 = ext.block32_mxfp4_grouped_mm_v4(
                    a2_q,
                    a2_s.view(torch.uint8),
                    w2,
                    w2_scale.view(torch.uint8),
                    expert_offsets,
                    tile_expert,
                    tile_m_local,
                    tile_m,
                )
            else:
                mm2 = ext.block32_mxfp4_grouped_mm(
                    a2_q,
                    a2_s.view(torch.uint8),
                    w2,
                    w2_scale.view(torch.uint8),
                    expert_offsets,
                    tile_expert,
                    tile_m_local,
                )
            ext.block32_mxfp4_finalize(
                mm2, slot_to_packed, topk_weights, output, apply_router_weight_on_input
            )
            return

        from vllm.model_executor.kernels.batch_invariant import silu_mul_bf16

        flat_ids = topk_ids.reshape(-1).to(torch.int64)
        total_slots = flat_ids.numel()
        if expert_map is not None:
            safe_ids = flat_ids.clamp(0, expert_map.numel() - 1)
            local_ids = torch.where(
                flat_ids >= 0,
                expert_map[safe_ids].to(torch.int64),
                torch.full_like(flat_ids, -1),
            )
        else:
            local_ids = flat_ids
        valid_mask = (local_ids >= 0) & (local_ids < E)

        # Zero-sync, CUDA-Graph-capturable deterministic sort:
        # Map non-local slots to sentinel expert E so valid slots pack into [0, m_valid)
        # in strict (local_expert_id, original_slot_idx) ascending order without nonzero().
        eff_ids = torch.where(valid_mask, local_ids, torch.full_like(local_ids, E))
        slot_arange = torch.arange(total_slots, device=dev, dtype=torch.int64)
        sort_key = eff_ids * (total_slots + 1) + slot_arange
        order = torch.argsort(sort_key, stable=True)
        sorted_experts = eff_ids.index_select(0, order)

        tok_idx = torch.div(order, topk, rounding_mode="floor")
        if hidden_states.dtype == torch.float8_e4m3fn and a1q_scale is not None:
            a1_q = hidden_states.index_select(0, tok_idx).contiguous()
            a1_s = a1q_scale.index_select(0, tok_idx).contiguous()
        else:
            a_perm = hidden_states.index_select(0, tok_idx).contiguous()
            if apply_router_weight_on_input:
                w_slot = topk_weights.reshape(-1).index_select(0, order).unsqueeze(-1)
                a_perm = (a_perm.float() * w_slot.float()).to(hidden_states.dtype)
            a1_q, a1_s = mxfp8_e4m3_quantize(a_perm, is_sf_swizzled_layout=False)

        # Static upper bound on 16-row tiles across E experts (depends only on shapes, zero sync).
        max_tiles = min(total_slots, E) + (total_slots // 16)
        if hasattr(ext, "block32_build_schedule_from_sorted") and hasattr(ext, "block32_mxfp4_finalize"):
            expert_offsets, tile_expert, tile_m_local, slot_to_packed = (
                ext.block32_build_schedule_from_sorted(sorted_experts, order, E, max_tiles)
            )
            mm1 = ext.block32_mxfp4_grouped_mm(
                a1_q, a1_s.view(torch.uint8), w1, w1_scale.view(torch.uint8),
                expert_offsets, tile_expert, tile_m_local,
            )
            mid = silu_mul_bf16(mm1, clamp_limit=clamp_limit)
            a2_q, a2_s = mxfp8_e4m3_quantize(mid, is_sf_swizzled_layout=False)
            mm2 = ext.block32_mxfp4_grouped_mm(
                a2_q, a2_s.view(torch.uint8), w2, w2_scale.view(torch.uint8),
                expert_offsets, tile_expert, tile_m_local,
            )
            ext.block32_mxfp4_finalize(
                mm2, slot_to_packed, topk_weights, output, apply_router_weight_on_input
            )
            return

        # Legacy fallback when older .so without zero-sync schedule/finalize is loaded
        valid_slots = torch.nonzero(valid_mask, as_tuple=False).squeeze(-1)
        if valid_slots.numel() == 0:
            output.zero_()
            return
        valid_experts = local_ids[valid_slots]
        sort_key_leg = valid_experts * (total_slots + 1) + valid_slots
        order_leg = torch.argsort(sort_key_leg, stable=True)
        sorted_slots = valid_slots[order_leg]
        sorted_experts_leg = valid_experts[order_leg]
        tok_idx_leg = torch.div(sorted_slots, topk, rounding_mode="floor")
        if hidden_states.dtype == torch.float8_e4m3fn and a1q_scale is not None:
            a1_q = hidden_states.index_select(0, tok_idx_leg).contiguous()
            a1_s = a1q_scale.index_select(0, tok_idx_leg).contiguous()
        else:
            a_perm = hidden_states.index_select(0, tok_idx_leg).contiguous()
            if apply_router_weight_on_input:
                w_slot = topk_weights.reshape(-1).index_select(0, sorted_slots).unsqueeze(-1)
                a_perm = (a_perm.float() * w_slot.float()).to(hidden_states.dtype)
            a1_q, a1_s = mxfp8_e4m3_quantize(a_perm, is_sf_swizzled_layout=False)

        counts = torch.bincount(sorted_experts_leg, minlength=E)
        expert_offsets = F.pad(counts.cumsum(0, dtype=torch.int32), (1, 0))
        tiles_per_e = ((counts + 15) // 16).to(torch.int32)
        tile_expert = torch.repeat_interleave(
            torch.arange(E, device=dev, dtype=torch.int32), tiles_per_e
        )
        tile_starts = F.pad(tiles_per_e.cumsum(0, dtype=torch.int32), (1, 0))[:-1]
        tile_base = torch.repeat_interleave(tile_starts, tiles_per_e)
        tile_m_local = (
            torch.arange(tile_expert.numel(), device=dev, dtype=torch.int32) - tile_base
        ) * 16

        mm1 = ext.block32_mxfp4_grouped_mm(
            a1_q, a1_s.view(torch.uint8), w1, w1_scale.view(torch.uint8),
            expert_offsets, tile_expert, tile_m_local,
        )
        mid = silu_mul_bf16(mm1, clamp_limit=clamp_limit)
        a2_q, a2_s = mxfp8_e4m3_quantize(mid, is_sf_swizzled_layout=False)
        mm2 = ext.block32_mxfp4_grouped_mm(
            a2_q, a2_s.view(torch.uint8), w2, w2_scale.view(torch.uint8),
            expert_offsets, tile_expert, tile_m_local,
        )
        unperm = torch.zeros((num_tokens * topk, H), dtype=mm2.dtype, device=dev)
        unperm.index_copy_(0, sorted_slots, mm2)
        unperm = unperm.view(num_tokens, topk, H)
        if apply_router_weight_on_input:
            acc = unperm[:, 0, :].float()
            for k in range(1, topk):
                acc = acc + unperm[:, k, :].float()
        else:
            acc = unperm[:, 0, :].float() * topk_weights[:, 0:1].float()
            for k in range(1, topk):
                acc = acc + unperm[:, k, :].float() * topk_weights[:, k : k + 1].float()
        output.copy_(acc.to(output.dtype))
