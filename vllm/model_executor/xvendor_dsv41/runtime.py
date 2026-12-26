# SPDX-License-Identifier: Apache-2.0
# Unified Cross-Vendor Deterministic Forward Runtime for DeepSeek-V4.1-Flash.
# Runs identically on NVIDIA H200 (sm_90a) and AMD MI350X (gfx950) with:
#   - 0 bit quantization/truncation loss (exact 7+7+4 CSR + s64/FP64 recon)
#   - 0 bit diff across H200 <-> MI350X, batch/order, prefill <-> decode
#   - Pure-byte chunked EP AllGather + AllToAll (0 FP math on wire, bounded VRAM)
from __future__ import annotations

import hashlib
import os
from itertools import islice
from typing import Any

import torch

from vllm.distributed import (
    get_ep_group,
    get_pp_group,
    get_tensor_model_parallel_world_size,
)
from vllm.forward_context import get_forward_context, is_forward_context_available

from .loader import get_trace_recorder, load_xvendor_ext

# Chunk size (tokens per DP rank) for EP MoE AllToAll combine.
# At chunk_m=1024 and EP=8: single chunk covers all decode bs<=64 & medium prefills cleanly!
_MOE_EP_CHUNK_M = 1024
_LOGPROB_CHUNK_M = 256


def _resolve_attn_metadata() -> dict[str, Any] | None:
    if not is_forward_context_available():
        return None
    meta = get_forward_context().attn_metadata
    if isinstance(meta, list):
        from vllm.v1.worker.ubatching import dbo_current_ubatch_id

        meta = meta[dbo_current_ubatch_id()]
    return meta if isinstance(meta, dict) else None


def _get_dp_slot(num_local_tokens: int) -> int:
    if is_forward_context_available():
        dp_meta = get_forward_context().dp_metadata
        if dp_meta is not None:
            slot = int(dp_meta.num_tokens_across_dp_cpu.max())
            return max(slot, num_local_tokens)
    return num_local_tokens


def _get_moe_padding_mask_safe(num_tokens: int) -> torch.Tensor | None:
    if not is_forward_context_available():
        return None
    try:
        from vllm.model_executor.layers.fused_moe.router.base_router import (
            get_moe_padding_mask,
        )

        return get_moe_padding_mask(num_tokens)
    except Exception:
        return None


def xvendor_engram_forward(
    engram: Any,
    hidden_states: torch.Tensor,
    hash_ids: torch.Tensor,
    token_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Lossless deterministic Engram forward (shared across H200 & MI350X)."""
    xv = load_xvendor_ext()
    emb = engram.embed(hash_ids).flatten(-2)
    kv = engram.wkv._xv_dense.linear_bf16(emb)
    return xv.engram_post_wkv_exact(
        hidden_states,
        kv,
        engram.q_weight,
        engram.k_weight,
        token_mask,
        int(hash_ids.shape[0]),
        float(engram.eps),
        float(engram.clamp_value),
    )


def xvendor_attention_forward(
    attn: Any,
    positions: torch.Tensor,
    hidden_states: torch.Tensor,
    llama_4_scaling: torch.Tensor | None = None,
) -> torch.Tensor:
    """Unified cross-vendor DeepSeek-V4.1 Sparse MLA + SWA + Compressor + Indexer."""
    del llama_4_scaling
    xv = load_xvendor_ext()
    M = int(hidden_states.shape[0])
    device = hidden_states.device
    if M == 0:
        return torch.empty_like(hidden_states)

    attn_metadata = _resolve_attn_metadata()

    # 1. fused_wqa_wkv -> split -> exact q_norm & kv_norm
    qr_kv = attn.fused_wqa_wkv._xv_dense.linear_bf16(hidden_states)
    qr_raw, kv_raw = qr_kv.split([attn.q_lora_rank, attn.head_dim], dim=-1)
    qr = xv.rmsnorm_exact(qr_raw, attn.q_norm.weight, float(attn.eps))
    kv = xv.rmsnorm_exact(kv_raw, attn.kv_norm.weight, float(attn.eps))

    # 2. wq_b -> exact GPT-J Q RoPE + head padding
    q_raw = attn.wq_b._xv_dense.linear_bf16(qr).view(
        M, attn.n_local_heads, attn.head_dim
    )
    q = xv.q_rope_pad_exact(
        q_raw, positions, attn.rotary_emb.cos_sin_cache, int(attn.padded_heads)
    )

    attn_out = torch.zeros(
        (M, attn.padded_heads, attn.head_dim), dtype=torch.bfloat16, device=device
    )

    if attn_metadata is not None:
        swa_meta = attn_metadata[attn.swa_cache_layer.prefix]
        swa_cache = attn.swa_cache_layer.kv_cache
        assert swa_cache.dtype == torch.uint8 and swa_cache.shape[-1] == 584, (
            f"Expected V4 584B uint8 SWA cache, got {swa_cache.dtype} {tuple(swa_cache.shape)}"
        )

        # 3. SWA 584B V4 KV insert (compress_ratio=1)
        xv.kv_rope_insert_v4_exact(
            kv,
            positions,
            swa_meta.slot_mapping,
            attn.rotary_emb.cos_sin_cache,
            swa_cache,
            1,
            int(swa_cache.shape[1]),
        )

        # 4. Compressor (kv-source layers: L2, L8, L14, L20)
        latent: torch.Tensor | None = None
        if attn.compressor is not None:
            comp = attn.compressor
            kv_score = xv.bf16_linear_exact(
                hidden_states, comp.fused_wkv_wgate.weight, True
            )
            latent = torch.empty(
                (M, attn.head_dim), dtype=torch.bfloat16, device=device
            )
            if comp.state_cache is not None:
                st_meta = attn_metadata[comp.state_cache.prefix]
                xv.compressor_pool_norm_exact(
                    kv_score,
                    positions,
                    comp.state_cache.kv_cache,
                    st_meta.slot_mapping,
                    st_meta.query_start_loc,
                    st_meta.token_to_req_indices,
                    comp.norm.weight,
                    float(comp.rms_norm_eps),
                    int(comp.compress_ratio),
                    latent,
                )
            else:
                main_slots = attn_metadata[comp.k_cache_prefix].slot_mapping
                xv.compressor_pool_norm_exact(
                    kv_score,
                    positions,
                    None,
                    main_slots,
                    None,
                    None,
                    comp.norm.weight,
                    float(comp.rms_norm_eps),
                    int(comp.compress_ratio),
                    latent,
                )
            comp_cache = attn._compressed_kv_cache()
            comp_meta = attn_metadata[attn.compressed_cache_prefix]
            assert comp_cache.dtype == torch.uint8 and comp_cache.shape[-1] == 584, (
                f"Expected V4 584B compressed cache, got {comp_cache.dtype} {tuple(comp_cache.shape)}"
            )
            xv.kv_rope_insert_v4_exact(
                latent,
                positions,
                comp_meta.slot_mapping,
                attn.rotary_emb.cos_sin_cache,
                comp_cache,
                int(attn.compress_ratio),
                int(comp_cache.shape[1]),
            )

        t2r = swa_meta.token_to_req_indices
        M_eff = min(M, int(t2r.numel())) if t2r is not None else M

        # 5. Indexer (index-source layers: L2, L8, L14, L20, L24, L28, L32, L36)
        if attn.indexer is not None:
            idx = attn.indexer
            idx_meta = attn_metadata[idx.k_cache.prefix]
            if idx.owns_k and latent is not None:
                k_pre = xv.bf16_linear_exact(latent, idx.wk.weight, False)
                xv.indexer_k_norm_rope_store_exact(
                    k_pre,
                    positions,
                    attn.indexer_rotary_emb.cos_sin_cache,
                    idx.k_norm.weight,
                    float(idx.k_norm.variance_epsilon),
                    idx.k_cache.kv_cache,
                    idx_meta.slot_mapping,
                    int(idx.compress_ratio),
                    bool(idx.use_fp4_kv),
                )

            idx_w = xv.bf16_linear_exact(
                hidden_states[:M_eff], idx.weights_proj.weight, False
            )
            idx_q_raw = idx.wq_b._xv_dense.linear_bf16(qr[:M_eff]).view(
                M_eff, idx.n_head, idx.head_dim
            )
            idx_q_fp8, idx_w_f32 = xv.indexer_q_rope_quant_exact(
                idx_q_raw,
                positions[:M_eff],
                attn.indexer_rotary_emb.cos_sin_cache,
                idx_w,
                float(idx.softmax_scale),
                float(idx.n_head**-0.5),
            )
            comp_meta = attn_metadata[attn.compressed_cache_prefix]
            idx_bt = (
                idx_meta.block_table
                if getattr(idx_meta, "block_table", None) is not None
                else comp_meta.block_table
            )
            bt_max_keys = max(
                1, int(idx_bt.shape[1]) * int(idx.k_cache.kv_cache.shape[1])
            )
            if torch.cuda.is_current_stream_capturing() or M_eff <= 64:
                # Inside CUDA/HIP Graph capture (FULL or PIECEWISE), idx_meta.max_seq_len
                # is a dummy capture-time value; allocate the full block-table key capacity
                # so graph replay at 8K+ never dereferences a null scores buffer!
                max_keys = bt_max_keys
            else:
                max_keys = min(
                    bt_max_keys,
                    max(
                        1,
                        (int(idx_meta.max_seq_len) + int(idx.compress_ratio) - 1)
                        // int(idx.compress_ratio),
                    ),
                )
            xv.indexer_score_topk_exact(
                idx_q_fp8,
                idx_w_f32,
                idx.k_cache.kv_cache,
                idx_bt,
                t2r[:M_eff],
                positions[:M_eff],
                attn.topk_indices_buffer[:M_eff],
                max_keys,
                int(idx.topk_tokens),
                int(idx.compress_ratio),
                bool(idx.use_fp4_kv),
            )

        # 6. Unified Direct-584B Sparse MLA + SWA Attention
        comp_cache_opt = attn._compressed_kv_cache() if attn.compress_ratio > 0 else None
        comp_bt_opt = (
            attn_metadata[attn.compressed_cache_prefix].block_table
            if attn.compress_ratio > 0
            else None
        )
        topk_opt = (
            attn.topk_indices_buffer[:M_eff] if attn.compress_ratio > 0 else None
        )
        topk_k = (
            int(attn.topk_indices_buffer.shape[-1])
            if attn.compress_ratio > 0 and attn.topk_indices_buffer is not None
            else 0
        )
        is_valid_opt = (
            swa_meta.is_valid_token[:M_eff]
            if swa_meta.is_valid_token is not None
            else None
        )
        xv.sparse_mla_swa_v4_exact(
            q[:M_eff],
            comp_cache_opt,
            comp_bt_opt,
            topk_opt,
            swa_cache,
            swa_meta.block_table,
            t2r[:M_eff],
            positions[:M_eff],
            swa_meta.replay_start,
            is_valid_opt,
            attn.attn_sink,
            attn_out[:M_eff],
            int(attn.n_local_heads),
            topk_k,
            int(attn.compress_ratio),
            int(attn.window_size),
            float(attn.scale),
        )

    # 7. Exact Inverse RoPE -> Single-Launch Batched Grouped wo_a (G=8) -> wo_b
    o_grp = xv.inv_rope_grouped_bf16_exact(
        attn_out,
        positions,
        attn.rotary_emb.cos_sin_cache,
        int(attn.n_local_heads),
        int(attn.n_local_groups),
    )
    z = attn.wo_a._xv_grouped_dense.linear_bf16_grouped(o_grp)
    if getattr(attn, "_xv_rl_capture_wo_b", False):
        attn._xv_rl_last_wo_b_in = z.detach()
    return attn.wo_b._xv_dense.linear_bf16(z)


def _get_routed_weights(
    ffn: Any,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    cont = getattr(ffn.experts, "routed_experts", ffn.experts)
    return (
        cont.w13_weight,
        cont.w13_weight_scale,
        cont.w2_weight,
        cont.w2_weight_scale,
    )


def xvendor_moe_forward(
    ffn: Any,
    hidden_states: torch.Tensor,
    input_ids: torch.Tensor | None = None,
    mega_gate_metadata: Any = None,
) -> torch.Tensor:
    """Lossless deterministic DeepSeek-V4.1 MoE with pure-byte chunked EP combine."""
    del mega_gate_metadata
    xv = load_xvendor_ext()
    org_shape = hidden_states.shape
    x = hidden_states.reshape(-1, hidden_states.shape[-1])
    M_local, H = int(x.shape[0]), int(x.shape[1])
    device = x.device
    topk = int(ffn.n_activated_experts)
    swiglu_limit = float(ffn.swiglu_limit) if ffn.swiglu_limit is not None else 0.0

    # 1. Exact Gate Linear (FP32) + 0-SFU sqrtsoftplus Top-K Routing
    router_logits = xv.bf16_linear_exact(x, ffn.gate.weight, True)
    bias = getattr(ffn.gate, "e_score_correction_bias", None)
    bias_vl = getattr(ffn.gate, "bias_vl", None)
    is_padding = _get_moe_padding_mask_safe(M_local)
    img_lo = int(getattr(ffn, "image_sentinel_lo", 0)) if bias_vl is not None else 0
    topk_weights, topk_ids = xv.moe_route_sqrtsoftplus_topk(
        router_logits,
        bias,
        bias_vl,
        input_ids.reshape(-1) if input_ids is not None else None,
        is_padding,
        topk,
        float(ffn.routed_scaling_factor),
        img_lo,
    )

    # 2. Exact Shared Expert (MXFP8 7+7+4 CSR -> Clamped SwiGLU -> MXFP8 7+7+4 CSR)
    shared = ffn.shared_experts
    if shared is not None and M_local > 0:
        gu = shared.gate_up_proj._xv_dense.linear_bf16(x)
        act = xv.silu_mul_clamped_exact(gu, swiglu_limit)
        shared_out = shared.down_proj._xv_dense.linear_bf16(act)
        if getattr(ffn, "_xv_rl_capture_mid", False):
            ffn._xv_rl_last_shared_mid = act.detach()
            ffn._xv_rl_last_shared_out = shared_out.detach()
            ffn._xv_rl_last_topk_ids = topk_ids.detach()
            ffn._xv_rl_last_topk_weights = topk_weights.detach()
    else:
        shared_out = torch.zeros_like(x)

    # 3. Routed MXFP4 Experts (EP=1 local OR EP>1 pure-byte chunked AllGather+AllToAll)
    w13, w13_s, w2, w2_s = _get_routed_weights(ffn)
    E_loc = int(w13.shape[0])
    ep_group = get_ep_group()
    ep_size = int(ep_group.world_size)
    ep_rank = int(ep_group.rank_in_group)
    e_start = ep_rank * E_loc

    if ep_size == 1:
        if M_local == 0:
            return shared_out.view(org_shape)
        routed_out = torch.empty((M_local, H), dtype=torch.bfloat16, device=device)
        for off in range(0, M_local, _MOE_EP_CHUNK_M):
            end = min(off + _MOE_EP_CHUNK_M, M_local)
            xc = x[off:end]
            tic = topk_ids[off:end]
            twc = topk_weights[off:end]
            offsets, sorted_slots, slot_to_sorted = xv.moe_build_schedule(
                tic, 0, E_loc
            )
            A_u8, As = xv.moe_gather_mxfp8_raw_v2(
                xc, sorted_slots, offsets, topk
            )
            h13 = xv.moe_mxfp4_grouped_mm_raw_v2(
                A_u8, As, w13, w13_s, offsets, 1, False
            )
            M_u8, Ms = xv.moe_silu_mul_clamped_mxfp8_raw_v2(
                h13, offsets, swiglu_limit
            )
            h2 = xv.moe_mxfp4_grouped_mm_raw_v2(
                M_u8, Ms, w2, w2_s, offsets, 1, False
            )
            routed_out[off:end] = xv.moe_finalize_bf16(
                h2, twc, slot_to_sorted, end - off, topk
            )
        return xv.bf16_add_exact(shared_out, routed_out).view(org_shape)

    # EP > 1 (e.g. DEP8: DP=8, EP=8, TP=1):
    # Pad local inputs to uniform DP slot, then chunked pure-byte AllGather + AllToAll
    slot = _get_dp_slot(M_local)
    if slot == 0:
        return shared_out.view(org_shape)

    if M_local < slot:
        x_pad = torch.cat(
            [x, torch.zeros((slot - M_local, H), dtype=torch.bfloat16, device=device)],
            dim=0,
        )
        ti_pad = torch.cat(
            [
                topk_ids,
                torch.full(
                    (slot - M_local, topk), -1, dtype=torch.int32, device=device
                ),
            ],
            dim=0,
        )
        tw_pad = torch.cat(
            [
                topk_weights,
                torch.zeros(
                    (slot - M_local, topk), dtype=torch.float32, device=device
                ),
            ],
            dim=0,
        )
    else:
        x_pad = x
        ti_pad = topk_ids
        tw_pad = topk_weights

    routed_pad = torch.empty((slot, H), dtype=torch.bfloat16, device=device)
    for off in range(0, slot, _MOE_EP_CHUNK_M):
        end = min(off + _MOE_EP_CHUNK_M, slot)
        c_m = end - off
        xc = x_pad[off:end].contiguous()
        tic = ti_pad[off:end].contiguous()
        twc = tw_pad[off:end].contiguous()

        # Pure-byte AllGather across EP ranks (0 FP ops on wire)
        all_x = ep_group.all_gather(xc, dim=0)  # [ep_size * c_m, H]
        all_ti = ep_group.all_gather(tic, dim=0)  # [ep_size * c_m, topk]

        offsets, sorted_slots, slot_to_sorted = xv.moe_build_schedule(
            all_ti, e_start, E_loc
        )
        A_u8, As = xv.moe_gather_mxfp8_raw_v2(
            all_x, sorted_slots, offsets, topk
        )
        h13 = xv.moe_mxfp4_grouped_mm_raw_v2(
            A_u8, As, w13, w13_s, offsets, ep_size, False
        )
        M_u8, Ms = xv.moe_silu_mul_clamped_mxfp8_raw_v2(
            h13, offsets, swiglu_limit
        )
        h2 = xv.moe_mxfp4_grouped_mm_raw_v2(
            M_u8, Ms, w2, w2_s, offsets, ep_size, False
        )

        # Fused zero-sync vectorized EP pack + pure-byte AllToAll + fused canonical EP finalize!
        send_buf = xv.moe_ep_pack_send_bf16(h2, slot_to_sorted, ep_size, c_m, topk)
        recv_buf = torch.empty_like(send_buf)
        torch.distributed.all_to_all_single(
            recv_buf, send_buf, group=ep_group.device_group
        )
        routed_pad[off:end] = xv.moe_ep_finalize_bf16(
            recv_buf, twc, tic, E_loc
        )

    routed_out = routed_pad[:M_local]
    if getattr(ffn, "_xv_rl_capture_mid", False):
        ffn._xv_rl_last_routed_out = routed_out.detach()
    return xv.bf16_add_exact(shared_out, routed_out).view(org_shape)


def _prepare_engram_hashes_xvendor(
    model: Any,
    input_ids: torch.Tensor | None,
    positions: torch.Tensor,
    lookback_token_ids: torch.Tensor | None,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    engram_hash = getattr(model, "engram_hash", None)
    if engram_hash is None or input_ids is None or not is_forward_context_available():
        return None, None

    from vllm.models.deepseek_v41.common.engram import gather_engram_hashes
    from vllm.models.deepseek_v41.common.mm_preprocess import image_sentinel_mask

    attn_metadata = _resolve_attn_metadata()
    if (
        isinstance(attn_metadata, dict)
        and engram_hash.ensure_cache()
        and lookback_token_ids is not None
    ):
        swa_meta = attn_metadata[model.engram_swa_prefix]
        image_mask = image_sentinel_mask(input_ids)
        engram_mask = ~image_mask
        takes_slot = getattr(engram_hash, "_xv_takes_slot_table", None)
        if takes_slot is None:
            import inspect

            takes_slot = "slot_mapping" in inspect.signature(engram_hash.forward).parameters
            engram_hash._xv_takes_slot_table = takes_slot
        if takes_slot:
            engram_hashes = engram_hash(
                input_ids,
                positions,
                swa_meta.query_start_loc,
                image_mask,
                lookback_token_ids,
                image_sentinel_mask(lookback_token_ids),
                swa_meta.slot_mapping,
                swa_meta.block_table,
            )
        else:
            engram_hashes = engram_hash(
                input_ids,
                positions,
                swa_meta.query_start_loc,
                image_mask,
                lookback_token_ids,
                image_sentinel_mask(lookback_token_ids),
            )
    else:
        engram_hashes, engram_mask = engram_hash.dummy_hashes(input_ids)

    if engram_hashes is not None:
        dp_shm = bool(getattr(model, "engram_dp_shared_memory", False))
        gathered = gather_engram_hashes(engram_hashes, dp_shared_memory=dp_shm)
        for layer in islice(model.layers, model.start_layer, model.end_layer):
            engram = getattr(layer, "engram", None)
            if engram is not None:
                engram.prepare_embeddings(gathered[:, engram.layer_hash_index])
    return engram_hashes, engram_mask


def xvendor_model_forward(
    self: Any,
    input_ids: torch.Tensor,
    positions: torch.Tensor,
    intermediate_tensors: Any = None,
    inputs_embeds: torch.Tensor | None = None,
    lookback_token_ids: torch.Tensor | None = None,
    decode_step: Any = None,
) -> torch.Tensor:
    """Unified cross-vendor DeepseekV4Model.forward (all 40 layers, H200 == MI350X)."""
    del decode_step, intermediate_tensors
    xv = load_xvendor_ext()
    assert get_tensor_model_parallel_world_size() == 1, (
        "Cross-vendor DS4.1 runtime expects TP=1 (e.g. DEP8: DP=8, EP=8, TP=1)."
    )
    assert get_pp_group().world_size == 1, (
        "Cross-vendor DS4.1 runtime expects PP=1."
    )

    has_real_meta = _resolve_attn_metadata() is not None
    self._xv_last_attn_meta_real = has_real_meta
    trace = get_trace_recorder()
    if trace is not None and has_real_meta:
        trace.start_step(int(positions.shape[0]), positions)
    else:
        trace = None

    if inputs_embeds is not None:
        x = inputs_embeds
    else:
        x = self.embed_input_ids(input_ids)

    if trace is not None:
        trace.record("embed", x)

    engram_hashes, engram_mask = _prepare_engram_hashes_xvendor(
        self, input_ids, positions, lookback_token_ids
    )

    residual: torch.Tensor | None = None
    post_mix: torch.Tensor | None = None
    res_mix: torch.Tensor | None = None
    pre_mix: torch.Tensor | None = None

    for idx in range(self.start_layer, self.end_layer):
        layer = self.layers[idx]

        # 1. Pre-Attention mHC (+ Engram on L1, L14)
        if residual is None:
            residual = x.unsqueeze(1).expand(-1, layer.hc_mult, -1).contiguous()
            post_mix, res_mix, attn_in, attn_pre = xv.mhc_pre_delayed_exact(
                residual,
                layer.hc_attn_fn_broadcast,
                layer.hc_attn_scale,
                layer.hc_attn_base,
                float(layer.rms_norm_eps),
                float(layer.hc_eps),
                float(layer.hc_eps),
                float(layer.hc_post_alpha),
                int(layer.hc_sinkhorn_iters),
                None,
                x,
                layer.attn_norm.weight,
                float(layer.attn_norm.variance_epsilon),
            )
        else:
            residual = xv.mhc_post_exact(x, residual, post_mix, res_mix)
            if layer.engram is not None and engram_hashes is not None:
                residual = xvendor_engram_forward(
                    layer.engram,
                    residual,
                    engram_hashes[:, layer.engram.layer_hash_index],
                    engram_mask,
                )
                if trace is not None:
                    trace.record(f"L{idx}.engram", residual)
            post_mix, res_mix, attn_in, attn_pre = xv.mhc_pre_delayed_exact(
                residual,
                layer.hc_attn_fn,
                layer.hc_attn_scale,
                layer.hc_attn_base,
                float(layer.rms_norm_eps),
                float(layer.hc_eps),
                float(layer.hc_eps),
                float(layer.hc_post_alpha),
                int(layer.hc_sinkhorn_iters),
                pre_mix,
                None,
                layer.attn_norm.weight,
                float(layer.attn_norm.variance_epsilon),
            )

        if trace is not None:
            trace.record(f"L{idx}.attn_in", attn_in)

        # 2. Sparse MLA + SWA Attention
        attn_out = xvendor_attention_forward(layer.attn, positions, attn_in, None)
        if trace is not None:
            trace.record(f"L{idx}.attn_out", attn_out)

        # 3. Post-Attention + Pre-FFN mHC
        residual = xv.mhc_post_exact(attn_out, residual, post_mix, res_mix)
        post_mix, res_mix, ffn_in, pre_mix = xv.mhc_pre_delayed_exact(
            residual,
            layer.hc_ffn_fn,
            layer.hc_ffn_scale,
            layer.hc_ffn_base,
            float(layer.rms_norm_eps),
            float(layer.hc_eps),
            float(layer.hc_eps),
            float(layer.hc_post_alpha),
            int(layer.hc_sinkhorn_iters),
            attn_pre,
            None,
            layer.ffn_norm.weight,
            float(layer.ffn_norm.variance_epsilon),
        )
        if trace is not None:
            trace.record(f"L{idx}.ffn_in", ffn_in)

        # 4. Shared + Routed MXFP4 MoE
        x = xvendor_moe_forward(layer.ffn, ffn_in, input_ids)
        if trace is not None:
            trace.record(f"L{idx}.ffn_out", x)

        if (
            idx == self.end_layer - 1
            and getattr(self, "_xv_rl_capture_enabled", False)
            and has_real_meta
            and input_ids is not None
            and int(input_ids.shape[0]) > 1
            and getattr(layer.attn, "_xv_rl_last_wo_b_in", None) is not None
            and getattr(layer.ffn, "_xv_rl_last_shared_mid", None) is not None
            and getattr(layer.ffn, "_xv_rl_last_routed_out", None) is not None
        ):
            self._xv_rl_captures.append(
                {
                    "input_ids": input_ids.detach().cpu(),
                    "positions": positions.detach().cpu(),
                    "wo_b_in": layer.attn._xv_rl_last_wo_b_in.cpu(),
                    "attn_out": attn_out.detach().cpu(),
                    "ffn_in": ffn_in.detach().cpu(),
                    "shared_mid": layer.ffn._xv_rl_last_shared_mid.cpu(),
                    "shared_out": layer.ffn._xv_rl_last_shared_out.cpu(),
                    "routed_out": layer.ffn._xv_rl_last_routed_out.cpu(),
                    "residual_pre_ffn": residual.detach().cpu(),
                    "post_mix": post_mix.detach().cpu(),
                    "res_mix": res_mix.detach().cpu(),
                    "pre_mix": pre_mix.detach().cpu(),
                    "topk_ids": layer.ffn._xv_rl_last_topk_ids.cpu(),
                    "topk_weights": layer.ffn._xv_rl_last_topk_weights.cpu(),
                }
            )

    # 5. Final mHC Post + Collapse + Final RMSNorm
    assert residual is not None and post_mix is not None
    assert res_mix is not None and pre_mix is not None
    hidden_states = xv.mhc_post_exact(x, residual, post_mix, res_mix)
    hidden_states = xv.hc_collapse_exact(hidden_states, pre_mix)
    hidden_states = xv.rmsnorm_exact(
        hidden_states, self.norm.weight, float(self.rms_norm_eps)
    )

    if trace is not None:
        trace.record("final_norm", hidden_states)
        trace.end_step()

    return hidden_states


_DUMP_LOGITS_COUNT = 0


def xvendor_compute_logits(
    self: Any,
    hidden_states: torch.Tensor,
) -> torch.Tensor:
    """Exact BF16->FP32 lm_head projection (canonical 32-lane fma_rn)."""
    global _DUMP_LOGITS_COUNT
    xv = load_xvendor_ext()
    logits = xv.bf16_linear_exact(hidden_states, self.lm_head.weight, True)

    dump_dir = os.environ.get("VLLM_XVENDOR_DUMP_LOGITS_DIR", "").strip()
    if dump_dir and _DUMP_LOGITS_COUNT < int(
        os.environ.get("VLLM_XVENDOR_DUMP_LOGITS_MAX", "4")
    ):
        max_dump_m = int(os.environ.get("VLLM_XVENDOR_DUMP_LOGITS_MAX_M", "64"))
        trigger_file = os.path.join(dump_dir, ".dump_active")
        if (
            os.path.isfile(trigger_file)
            and getattr(self.model, "_xv_last_attn_meta_real", False)
            and 0 < int(logits.shape[0]) <= max_dump_m
            and not torch.cuda.is_current_stream_capturing()
        ):
            try:
                from vllm.distributed import get_dp_group

                rank = int(get_dp_group().rank_in_group)
            except Exception:
                rank = 0
            os.makedirs(dump_dir, exist_ok=True)
            arr = logits.detach().contiguous().cpu()
            raw = arr.view(torch.uint8).numpy().tobytes()
            sha = hashlib.sha256(raw).hexdigest()
            out_bin = os.path.join(
                dump_dir, f"logits_rank{rank}_call{_DUMP_LOGITS_COUNT}.f32.bin"
            )
            with open(out_bin, "wb") as f:
                f.write(raw)
            meta_p = os.path.join(
                dump_dir, f"logits_rank{rank}_call{_DUMP_LOGITS_COUNT}.json"
            )
            import json

            with open(meta_p, "w", encoding="utf-8", newline="\n") as f:
                json.dump(
                    {
                        "rank": rank,
                        "call": _DUMP_LOGITS_COUNT,
                        "shape": list(arr.shape),
                        "dtype": "float32",
                        "sha256": sha,
                    },
                    f,
                )
            _DUMP_LOGITS_COUNT += 1
    return logits


def xvendor_compute_token_logprobs(
    logits: torch.Tensor, token_ids: torch.Tensor
) -> torch.Tensor:
    """Exact 0-SFU log_softmax token logprobs (H200 == MI350X, 0 bit diff)."""
    xv = load_xvendor_ext()
    M = int(logits.shape[0])
    ids = token_ids.to(torch.int64)
    out = torch.empty(ids.shape, dtype=torch.float32, device=logits.device)
    if M == 0:
        return out
    for off in range(0, M, _LOGPROB_CHUNK_M):
        end = min(off + _LOGPROB_CHUNK_M, M)
        _, _, full_lp = xv.log_softmax_topk_exact(logits[off:end], 0, True)
        out[off:end] = full_lp.gather(-1, ids[off:end])
    return out


def xvendor_greedy_argmax(logits: torch.Tensor) -> torch.Tensor:
    """Exact deterministic greedy argmax (smallest-ID tie-break, NaN-safe)."""
    xv = load_xvendor_ext()
    if logits.ndim == 2 and logits.is_cuda and logits.shape[0] > 0:
        _, ids, _ = xv.log_softmax_topk_exact(logits, 1, False)
        return ids.squeeze(-1).to(torch.int64)
    return logits.masked_fill(logits.isnan(), float("-inf")).argmax(dim=-1)


def xvendor_compute_topk_scores(
    logits: torch.Tensor,
    num_logprobs: int,
    sampled_token_ids: torch.Tensor,
    cu_num_logits: Any = None,
    logprob_token_ids_state: Any = None,
    expanded_idx_mapping: Any = None,
    max_per_req_token_ids: int = 0,
    logits_mode: bool = False,
) -> Any:
    """Exact 0-SFU top-K logprobs with deterministic smallest-token-ID tie-break."""
    from vllm.v1.outputs import LogprobsTensors

    xv = load_xvendor_ext()
    assert num_logprobs >= 0
    M, V = int(logits.shape[0]), int(logits.shape[1])
    sampled_i64 = sampled_token_ids.to(torch.int64)

    if max_per_req_token_ids == 0 and num_logprobs <= 32 and not logits_mode:
        if M == 0:
            logprob_token_ids = torch.empty(
                (0, 1 + num_logprobs), dtype=torch.int64, device=logits.device
            )
            scores = torch.empty(
                (0, 1 + num_logprobs), dtype=torch.float32, device=logits.device
            )
            token_ranks = torch.empty((0,), dtype=torch.int64, device=logits.device)
        else:
            logprob_token_ids = torch.empty(
                (M, 1 + num_logprobs), dtype=torch.int64, device=logits.device
            )
            scores = torch.empty(
                (M, 1 + num_logprobs), dtype=torch.float32, device=logits.device
            )
            token_ranks = torch.empty((M,), dtype=torch.int64, device=logits.device)
            logprob_token_ids[:, 0] = sampled_i64
            for off in range(0, M, _LOGPROB_CHUNK_M):
                end = min(off + _LOGPROB_CHUNK_M, M)
                lg_c = logits[off:end].to(torch.float32)
                topk_vals, topk_ids, full_lp = xv.log_softmax_topk_exact(
                    lg_c, num_logprobs, True
                )
                s_ids = sampled_i64[off:end]
                scores[off:end, 0] = full_lp.gather(-1, s_ids.unsqueeze(-1)).squeeze(-1)
                if num_logprobs > 0:
                    logprob_token_ids[off:end, 1:] = topk_ids.to(torch.int64)
                    scores[off:end, 1:] = topk_vals
                # Exact rank: count of vocab entries with logit >= sampled logit
                s_lg = lg_c.gather(-1, s_ids.unsqueeze(-1))
                token_ranks[off:end] = (lg_c >= s_lg).sum(dim=-1, dtype=torch.int64)
        is_tensor = isinstance(cu_num_logits, torch.Tensor)
        return LogprobsTensors(
            logprob_token_ids=logprob_token_ids,
            logprobs=scores,
            selected_token_ranks=token_ranks,
            cu_num_generated_tokens=None if is_tensor else cu_num_logits,
            cu_num_generated_tokens_tensor=cu_num_logits if is_tensor else None,
        )

    # Fallback for custom logprob_token_ids or num_logprobs > 32: still use exact logprobs!
    from vllm.v1.worker.gpu.sample import logprob as _lp_mod

    return _lp_mod._orig_compute_topk_scores(
        logits,
        num_logprobs,
        sampled_token_ids,
        cu_num_logits=cu_num_logits,
        logprob_token_ids_state=logprob_token_ids_state,
        expanded_idx_mapping=expanded_idx_mapping,
        max_per_req_token_ids=max_per_req_token_ids,
        logits_mode=logits_mode,
    )
