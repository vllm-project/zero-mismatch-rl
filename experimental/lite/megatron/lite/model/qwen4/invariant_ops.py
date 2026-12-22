"""Single-pass 0-ULP SM100 operators for Qwen4-35B-A3B via Invariant-kernel (DP/EP/CP)."""
from __future__ import annotations

import torch
import torch.distributed as dist
import torch.nn.functional as F

from .cp_ops import cp_all_gather, cp_all_to_all, cp_halo_prepend

_IK_AVAILABLE: bool | None = None
_QSA_STEP_CACHE: dict[tuple, tuple] = {}


def is_single_pass_bi_available() -> bool:
    global _IK_AVAILABLE
    if _IK_AVAILABLE is None:
        try:
            if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 10:
                _IK_AVAILABLE = False
            else:
                import invariant_kernel  # noqa: F401
                _IK_AVAILABLE = True
        except Exception:
            _IK_AVAILABLE = False
    return _IK_AVAILABLE


class _IKLinear(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        from invariant_kernel.kernels.qwen38.linear import qwen38_bf16_linear_forward
        x_2d, w_2d = x.reshape(-1, x.shape[-1]).contiguous(), weight.contiguous()
        ctx.save_for_backward(x_2d, w_2d)
        ctx.x_shape = x.shape
        return qwen38_bf16_linear_forward(x_2d, w_2d).view(*x.shape[:-1], w_2d.shape[0])

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        x_2d, w_2d = ctx.saved_tensors
        dy_2d = grad_out.reshape(-1, w_2d.shape[0]).contiguous()
        dx = torch.mm(dy_2d, w_2d).view(ctx.x_shape) if ctx.needs_input_grad[0] else None
        dw = torch.mm(dy_2d.t(), x_2d).to(w_2d.dtype) if ctx.needs_input_grad[1] else None
        return dx, dw


def ik_linear(x: torch.Tensor, weight: torch.Tensor, lora=None) -> torch.Tensor:
    y = _IKLinear.apply(x, weight)
    if lora is not None and not getattr(lora, "merged", False):
        y = y + lora(x)
    return y


def ik_hc_combine(hs: torch.Tensor, blk: torch.Tensor, pinj: torch.Tensor) -> torch.Tensor:
    from invariant_kernel.integrations.transformers.qwen3_8.gated_residual import _Qwen38GrInjectCombine
    return _Qwen38GrInjectCombine.apply(hs.unsqueeze(0), blk.unsqueeze(0), pinj.unsqueeze(0)).squeeze(0)


def ik_hc_block(
    hs: torch.Tensor,
    w_norm: torch.Tensor,
    w_down: torch.Tensor,
    w_inj: torch.Tensor | None,
    w_up: torch.Tensor,
    eps: float = 1e-6,
    blk: torch.Tensor | None = None,
    pinj: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    from invariant_kernel.integrations.transformers.qwen3_8.gated_residual import (
        _Qwen38GatedResidualBlock,
        _Qwen38GrInjectCombineAndBlock,
    )
    if blk is not None:
        assert pinj is not None
        out = _Qwen38GrInjectCombineAndBlock.apply(
            hs.unsqueeze(0), blk.unsqueeze(0), pinj.unsqueeze(0), w_norm, w_down, w_up, w_inj, float(eps)
        )
    else:
        out = _Qwen38GatedResidualBlock.apply(hs.unsqueeze(0), w_norm, w_down, w_up, w_inj, float(eps))
    if w_inj is None:
        return hs, out.squeeze(0), None
    blk_in, hs_new, inj = out
    return hs_new.squeeze(0), blk_in.squeeze(0), inj.squeeze(0)


class _IKCompleteMoE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w_gate, w13, w2, wsg, wsu, wsd, wseg) -> torch.Tensor:
        from invariant_kernel.integrations.transformers.qwen3_8.modeling import (
            _qwen38_complete_moe_forward_with_state,
        )
        x_c = x.contiguous()
        out, _, _, ids, state = _qwen38_complete_moe_forward_with_state(
            x_c, w_gate, w13, w2, wsg, wsu, wsd, wseg, max_tokens=524800, ep_tree_leaves=0,
        )
        ctx.expert_offset = state[10]
        ctx.save_for_backward(x_c, w_gate, w13, w2, wsg, wsu, wsd, wseg, ids, *state[:10])
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        from invariant_kernel.integrations.transformers.qwen3_8.modeling import _qwen38_sm100_moe_vjp_from_state
        s = ctx.saved_tensors
        return tuple(_qwen38_sm100_moe_vjp_from_state(
            s[:8], ctx.needs_input_grad, grad_out.contiguous(), s[8], (*s[9:], ctx.expert_offset)
        ))


def ik_moe_op(
    x, w_gate, w13, w2, wsg, wsu, wsd, wseg,
    *, ep_group: dist.ProcessGroup | None = None,
    lora_sg=None, lora_su=None, lora_sd=None, lora_seg=None,
) -> torch.Tensor:
    has_shared_lora = any(
        l is not None and not getattr(l, "merged", False) for l in (lora_sg, lora_su, lora_sd, lora_seg)
    )
    is_ep = ep_group is not None and dist.get_world_size(ep_group) > 1
    if not is_ep and not has_shared_lora:
        return _IKCompleteMoE.apply(x, w_gate, w13, w2, wsg, wsu, wsd, wseg)
    from invariant_kernel.kernels.common.moe.ep_all2all import ep_all2all_moe
    from invariant_kernel.kernels.qwen38.moe_complete import qwen38_moe_linear, qwen38_route, qwen38_shared_local
    from invariant_kernel.integrations.transformers.qwen3_8.modeling import _ZeroUlpRouterBridge, _ZeroUlpSharedBridge

    x_c = x.contiguous()
    with torch.no_grad():
        _, weights_0ulp, ids = qwen38_route(x_c, w_gate)
    need_grad = torch.is_grad_enabled()
    router_grad = need_grad and (x_c.requires_grad or w_gate.requires_grad)
    weights_for_experts = _ZeroUlpRouterBridge.apply(x_c, w_gate, ids, weights_0ulp) if router_grad else weights_0ulp
    routed_out = ep_all2all_moe(
        x_c, w13.contiguous(), w2.contiguous(), weights_for_experts, ids,
        ep_group=ep_group if is_ep else None, use_symm_p2p=is_ep, ep_tree_leaves=0, shared_leaves=None,
    )
    if has_shared_lora:
        class _IKMoELin(torch.autograd.Function):
            @staticmethod
            def forward(ctx, inp, w):
                ctx.save_for_backward(inp, w)
                return qwen38_moe_linear(inp, w)
            @staticmethod
            def backward(ctx, dy):
                inp, w = ctx.saved_tensors
                dy_c = dy.contiguous()
                dx = torch.mm(dy_c, w) if ctx.needs_input_grad[0] else None
                dw = torch.mm(dy_c.t(), inp).to(w.dtype) if ctx.needs_input_grad[1] else None
                return dx, dw
        def _mlin(inp, w, l):
            y = _IKMoELin.apply(inp, w)
            return y + l(inp) if (l is not None and not getattr(l, "merged", False)) else y
        sh_act = (F.silu(_mlin(x_c, wsg, lora_sg).float()) * _mlin(x_c, wsu, lora_su).float()).to(x_c.dtype)
        sh_out = (_mlin(sh_act, wsd, lora_sd).float() * torch.sigmoid(_mlin(x_c, wseg, lora_seg).float())).to(x_c.dtype)
        return routed_out + sh_out
    with torch.no_grad():
        scalar_act = torch.sigmoid(qwen38_moe_linear(x_c, wseg))
        shared_0ulp = qwen38_shared_local(x_c, wsg, wsu, wsd, scalar_act)
    shared_grad = need_grad and (
        x_c.requires_grad or wsg.requires_grad or wsu.requires_grad or wsd.requires_grad or wseg.requires_grad
    )
    combined = routed_out + shared_0ulp
    return _ZeroUlpSharedBridge.apply(combined, x_c, wsg, wsu, wsd, wseg) if shared_grad else combined


def ik_gdn_op(
    x, w_qkv, w_z, w_b, w_a, w_conv, A_log, dt_bias, w_norm, w_out, cu_seqlens,
    *, num_k_heads: int = 16, num_v_heads: int = 32, head_v_dim: int = 128, rms_norm_eps: float = 1e-6,
    cp_group: dist.ProcessGroup | None = None, cp_meta: dict | None = None,
    l_qkv=None, l_z=None, l_b=None, l_a=None, l_out=None,
) -> torch.Tensor:
    from invariant_kernel.ops.gdn import causal_conv1d, causal_wy_gdn
    from invariant_kernel.integrations.transformers.qwen3_8.attention import _GdnSigmoidNorm

    t = x.shape[0]
    w_conv_2d = w_conv.squeeze(1) if w_conv.ndim == 3 else w_conv
    if cp_group is None or dist.get_world_size(cp_group) == 1:
        cu_i32 = cu_seqlens.to(torch.int32).contiguous()
        mixed_conv = causal_conv1d(ik_linear(x, w_qkv, l_qkv), w_conv_2d, cu_seqlens=cu_i32)
        core_out = causal_wy_gdn(
            mixed_conv, ik_linear(x, w_a, l_a), ik_linear(x, w_b, l_b), A_log, dt_bias,
            Hk=num_k_heads, Hv=num_v_heads, cu_seqlens=cu_i32,
        )
    else:
        assert cp_meta is not None
        cp_rank, cp_size = dist.get_rank(cp_group), dist.get_world_size(cp_group)
        assert num_k_heads % cp_size == 0 and num_v_heads % cp_size == 0
        hk_l, hv_l = num_k_heads // cp_size, num_v_heads // cp_size
        k_dim = num_k_heads * head_v_dim
        v_dim = num_v_heads * head_v_dim
        qkv_h = cp_halo_prepend(ik_linear(x, w_qkv, l_qkv), cp_group, halo=3)
        mixed_conv = causal_conv1d(qkv_h, w_conv_2d, cu_seqlens=cp_meta["halo3_cu"])[3:].contiguous()
        q_l, k_l, v_l = mixed_conv.split((k_dim, k_dim, v_dim), dim=-1)
        q_u = cp_all_to_all(q_l.view(t, num_k_heads, head_v_dim), cp_group, scatter_dim=1, gather_dim=0)
        k_u = cp_all_to_all(k_l.view(t, num_k_heads, head_v_dim), cp_group, scatter_dim=1, gather_dim=0)
        v_u = cp_all_to_all(v_l.view(t, num_v_heads, head_v_dim), cp_group, scatter_dim=1, gather_dim=0)
        a_u = cp_all_to_all(ik_linear(x, w_a, l_a), cp_group, scatter_dim=1, gather_dim=0)
        b_u = cp_all_to_all(ik_linear(x, w_b, l_b), cp_group, scatter_dim=1, gather_dim=0)
        t_full = q_u.shape[0]
        s_v, e_v = cp_rank * hv_l, (cp_rank + 1) * hv_l
        core_u = causal_wy_gdn(
            q_u.contiguous(), a_u.contiguous(), b_u.contiguous(), A_log[s_v:e_v].contiguous(), dt_bias[s_v:e_v].contiguous(),
            k=k_u.contiguous(), v=v_u.contiguous(),
            Hk=hk_l, Hv=hv_l, cu_seqlens=cp_meta["full_cu"],
        )
        core_out = cp_all_to_all(core_u.reshape(t_full, hv_l, head_v_dim), cp_group, scatter_dim=0, gather_dim=1)
    z = ik_linear(x, w_z, l_z)
    norm_out = _GdnSigmoidNorm.apply(
        core_out.reshape(t, num_v_heads, head_v_dim), z.reshape(t, num_v_heads, head_v_dim),
        w_norm, float(rms_norm_eps),
    ).reshape(t, num_v_heads * head_v_dim)
    return ik_linear(norm_out, w_out, l_out)


def _get_qsa_step_meta(positions: torch.Tensor, cu_seqlens: torch.Tensor, cos_sin_cache: torch.Tensor):
    key = (positions.data_ptr(), cu_seqlens.data_ptr(), cos_sin_cache.data_ptr(), positions.shape[0], cu_seqlens.numel())
    hit = _QSA_STEP_CACHE.get(key)
    if hit is not None:
        return hit
    t, dev = positions.shape[0], positions.device
    cu_i32 = cu_seqlens.to(torch.int32).contiguous()
    num_reqs = cu_i32.numel() - 1
    seq_starts = cu_i32[:-1].to(torch.int64).contiguous()
    seq_lengths = (cu_i32[1:] - cu_i32[:-1]).to(torch.int32).contiguous()
    if num_reqs == 1:
        token_to_req = torch.zeros(t, dtype=torch.int32, device=dev)
        query_positions = torch.arange(t, dtype=torch.int64, device=dev)
    else:
        token_to_req = torch.repeat_interleave(torch.arange(num_reqs, dtype=torch.int32, device=dev), seq_lengths)
        query_positions = (torch.arange(t, dtype=torch.int64, device=dev) - cu_i32[token_to_req].to(torch.int64)).contiguous()
    cs_pos = cos_sin_cache.index_select(0, positions)
    half = cs_pos.shape[-1] // 2
    cos_32, sin_32 = cs_pos[:, :half].to(torch.bfloat16), cs_pos[:, half:].to(torch.bfloat16)
    cos = torch.cat([cos_32, cos_32], dim=-1).unsqueeze(0).contiguous()
    sin = torch.cat([sin_32, sin_32], dim=-1).unsqueeze(0).contiguous()
    res = (cu_i32, num_reqs, seq_starts, seq_lengths, token_to_req, query_positions, cos, sin)
    _QSA_STEP_CACHE.clear()
    _QSA_STEP_CACHE[key] = res
    return res


def ik_qsa_op(
    x, w_q, w_k, w_v, w_idx_qk, w_qn, w_kn, w_iqn, w_ikn, w_o,
    *, positions: torch.Tensor, cu_seqlens: torch.Tensor, cos_sin_cache: torch.Tensor, rms_norm_eps: float = 1e-6,
    cp_group: dist.ProcessGroup | None = None, cp_meta: dict | None = None,
    l_q=None, l_k=None, l_v=None, l_o=None,
) -> torch.Tensor:
    from invariant_kernel.kernels.qwen38.qsa.contiguous import (
        qwen38_qsa_contiguous_pre_indexer,
        qwen38_qsa_select_contiguous_tokens,
    )
    from invariant_kernel.integrations.transformers.qwen3_8.qsa_backward import SavedQsaBody

    t = x.shape[0]
    if cp_group is None or dist.get_world_size(cp_group) == 1:
        cu_i32, num_reqs, seq_starts, seq_lengths, token_to_req, query_positions, cos, sin = _get_qsa_step_meta(
            positions, cu_seqlens, cos_sin_cache
        )
        with torch.no_grad():
            idx_proj = ik_linear(x, w_idx_qk)
            idx_k_w = w_ikn.shape[0]
            proj_iq, raw_ik = idx_proj.split((idx_proj.shape[-1] - idx_k_w, idx_k_w), dim=-1)
            index_q, compressed_k = qwen38_qsa_contiguous_pre_indexer(
                proj_iq.unsqueeze(0), raw_ik.unsqueeze(0), cos, sin, w_iqn, w_ikn,
                seq_lengths, eps=float(rms_norm_eps), cu_seqlens=cu_i32 if num_reqs > 1 else None,
            )
            selected = qwen38_qsa_select_contiguous_tokens(index_q, compressed_k, token_to_req, query_positions, seq_lengths)
        gated = SavedQsaBody.apply(
            ik_linear(x, w_q, l_q).unsqueeze(0), ik_linear(x, w_k, l_k).unsqueeze(0), ik_linear(x, w_v, l_v).unsqueeze(0),
            cos, sin, w_qn, w_kn, selected.reshape(1, t, -1), None, seq_starts, seq_lengths, token_to_req,
            float(rms_norm_eps),
        )
        return ik_linear(gated.squeeze(0), w_o, l_o)

    assert cp_meta is not None
    cp_rank, cp_size = dist.get_rank(cp_group), dist.get_world_size(cp_group)
    q_heads, kv_heads = w_q.shape[0] // 512, w_k.shape[0] // 256
    assert q_heads % cp_size == 0 and q_heads == 16 and kv_heads == 2
    hq_l = q_heads // cp_size
    cu_i32, num_reqs, seq_starts, seq_lengths, token_to_req, query_positions, cos, sin = _get_qsa_step_meta(
        cp_meta["full_pos"], cp_meta["full_cu"], cos_sin_cache
    )
    t_full = cp_meta["full_pos"].shape[0]
    with torch.no_grad():
        idx_full = cp_all_gather(ik_linear(x, w_idx_qk), cp_group)
        idx_k_w = w_ikn.shape[0]
        proj_iq, raw_ik = idx_full.split((idx_full.shape[-1] - idx_k_w, idx_k_w), dim=-1)
        index_q, compressed_k = qwen38_qsa_contiguous_pre_indexer(
            proj_iq.unsqueeze(0), raw_ik.unsqueeze(0), cos, sin, w_iqn, w_ikn,
            seq_lengths, eps=float(rms_norm_eps), cu_seqlens=cu_i32 if num_reqs > 1 else None,
        )
        selected = qwen38_qsa_select_contiguous_tokens(index_q, compressed_k, token_to_req, query_positions, seq_lengths)

    q_u = cp_all_to_all(ik_linear(x, w_q, l_q).view(t, q_heads, 512), cp_group, scatter_dim=1, gather_dim=0)
    k_full = cp_all_gather(ik_linear(x, w_k, l_k), cp_group)
    v_full = cp_all_gather(ik_linear(x, w_v, l_v), cp_group)
    kv_idx = (cp_rank * hq_l) // (q_heads // kv_heads)
    k_h = k_full[:, kv_idx * 256 : (kv_idx + 1) * 256].contiguous()
    v_h = v_full[:, kv_idx * 256 : (kv_idx + 1) * 256].contiguous()
    q_in = F.pad(q_u, (0, 0, 0, 8 - hq_l)) if hq_l < 8 else q_u
    gated_u = SavedQsaBody.apply(
        q_in.reshape(1, t_full, 8 * 512), k_h.unsqueeze(0), v_h.unsqueeze(0),
        cos, sin, w_qn, w_kn, selected.reshape(1, t_full, -1), None, seq_starts, seq_lengths, token_to_req,
        float(rms_norm_eps),
    )
    gated_u = gated_u.view(t_full, 8, 256)[:, :hq_l, :].contiguous()
    gated_l = cp_all_to_all(gated_u, cp_group, scatter_dim=0, gather_dim=1).reshape(t, q_heads * 256)
    return ik_linear(gated_l, w_o, l_o)


class _IKFusedSelectedHead(torch.autograd.Function):
    @staticmethod
    def forward(ctx, hidden: torch.Tensor, lm_head_weight: torch.Tensor, target_ids: torch.Tensor, chunk_size: int):
        from invariant_kernel.integrations.transformers.qwen3_8.chunked_output import qwen38_fused_selected_head_forward
        h_c, w_c, tgt_c = hidden.contiguous(), lm_head_weight.contiguous(), target_ids.to(torch.int64).contiguous()
        ctx.save_for_backward(h_c, w_c, tgt_c)
        ctx.chunk_size = int(chunk_size)
        return qwen38_fused_selected_head_forward(h_c, w_c, tgt_c, chunk_size=chunk_size)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        from invariant_kernel.integrations.transformers.qwen3_8.chunked_output import qwen38_fused_selected_head_backward
        h_c, w_c, tgt_c = ctx.saved_tensors
        dh, dw = qwen38_fused_selected_head_backward(
            h_c, w_c, tgt_c, grad_out.contiguous(),
            chunk_size=ctx.chunk_size, need_h=ctx.needs_input_grad[0], need_w=ctx.needs_input_grad[1],
        )
        return dh, dw, None, None


def ik_chunked_logprobs(
    hidden: torch.Tensor, lm_head_weight: torch.Tensor, target_ids: torch.Tensor,
    *, temperature: float = 1.0, chunk_size: int = 4096, compute_entropy: bool = False, entropy_requires_grad: bool = True,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    if temperature == 1.0 and not compute_entropy and lm_head_weight.shape[0] == 248_320:
        return _IKFusedSelectedHead.apply(hidden, lm_head_weight, target_ids, min(int(chunk_size), 4096)), None
    t, inv_temp = hidden.shape[0], (1.0 / float(temperature) if temperature != 1.0 else None)
    lp_chunks, ent_chunks = [], []
    for s in range(0, t, chunk_size):
        e = min(s + chunk_size, t)
        logits = ik_linear(hidden[s:e], lm_head_weight).float()
        if inv_temp is not None:
            logits = logits * inv_temp
        lse = torch.logsumexp(logits, dim=-1)
        lp_chunks.append(logits.gather(-1, target_ids[s:e].to(torch.int64).unsqueeze(-1)).squeeze(-1) - lse)
        if compute_entropy:
            with torch.set_grad_enabled(entropy_requires_grad and torch.is_grad_enabled()):
                log_p = logits - lse.unsqueeze(-1)
                ent_chunks.append(-(log_p.exp() * log_p).sum(dim=-1))
    return torch.cat(lp_chunks, dim=0), (torch.cat(ent_chunks, dim=0) if compute_entropy else None)
