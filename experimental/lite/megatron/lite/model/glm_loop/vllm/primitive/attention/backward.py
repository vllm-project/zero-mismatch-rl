# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Attention autograd: forward = the rollout's vLLM kernels (bitwise), backward = a VJP.

* q / kv norm + RoPE, query concat, absorbed ``W_UV``: closed-form fp32 VJPs;
* KV records: identity STE from the FP8 latent to the normed ``kv_c`` (records dequantize to BF16);
* sparse MLA: cuDNN DSA backward on the dequantized records, with output and LSE replayed by the BF16
  ``flash_mla_sparse_fwd`` on the same KV and indices; a later-cycle slot is one softmax over
  [prefix bank || window bank], so its backward is the per-bank adjoint with the *merged* output and LSE;
* indexer and top-k lists: no gradient.
Forward functions never write their inputs; in-place vLLM ops run on clones.
"""
from __future__ import annotations

import math
import os

import torch

from ..dense import pin_vllm_stream, rms_vjp

_LSE_BASE: dict = {}

# Run-to-run determinism of the cuDNN DSA backward (no atomics). Backward run-to-run determinism is not
# required: default off.
DSA_DETERMINISTIC = os.environ.get("MLITE_GLM_DSA_DETERMINISTIC", "0") == "1"

# Fixed row block of the later-cycle backward's fp32 elementwise steps (bank merge, dq sum). Every step is per
# element (no reduction), so the result does not depend on the block: bitwise the full-tensor expression, without
# full-length fp32 temporaries ([T, 64, 576] fp32 is 19 GiB at T = 139264).
BANK_ROWS = 8192


def _row_blocks(n: int):
    return (slice(s, min(s + BANK_ROWS, n)) for s in range(0, n, BANK_ROWS))


# -- elementwise helpers --------------------------------------------------------------
def rotate_vjp(grad: torch.Tensor, rope: torch.Tensor) -> torch.Tensor:
    """Adjoint of vLLM's interleaved (GPT-J) RoPE: rotate ``grad`` by ``-theta``.

    ``rope`` rows are ``[cos | sin]`` per token; ``grad`` is ``[T, ..., 2 * half]``."""
    half = rope.shape[-1] // 2
    cos, sin = rope[:, :half].float(), rope[:, half:].float()
    while cos.ndim < grad.ndim:
        cos, sin = cos.unsqueeze(1), sin.unsqueeze(1)
    g = grad.float().unflatten(-1, (half, 2))
    a, b = g[..., 0], g[..., 1]
    out = torch.stack((a * cos + b * sin, b * cos - a * sin), -1).flatten(-2)
    return out


# -- MLA pieces ---------------------------------------------------------------------------
class _NormRope(torch.autograd.Function):
    """``norm_rope_quant``: q/kv RMSNorm + k_pe RoPE + record / indexer-K writes."""

    @staticmethod
    def forward(ctx, q_c, kv_c, k_pe, attn, kwargs):
        from vllm.models.glm_loop.common.ops.kernels import norm_rope_quant

        kv_c_out = torch.empty_like(kv_c)
        k_pe_out = torch.empty_like(k_pe)
        q_out, _ = norm_rope_quant(kwargs["positions"], q_c, attn.q_a_layernorm.weight,
                                   attn.q_a_layernorm.variance_epsilon, kv_c, attn.kv_a_layernorm.weight,
                                   attn.kv_a_layernorm.variance_epsilon, k_pe, kwargs["rope"], kwargs["topk"],
                                   kv_c_out, k_pe_out, **kwargs["kw"])
        ctx.save_for_backward(q_c, kv_c, kwargs["rope"])
        ctx.attn = attn
        return q_out, kv_c_out, k_pe_out

    @staticmethod
    def backward(ctx, dq, dkv, dpe):
        q_c, kv_c, rope = ctx.saved_tensors
        a = ctx.attn
        gq = rms_vjp(q_c, a.q_a_layernorm.weight, a.q_a_layernorm.variance_epsilon, dq).to(q_c.dtype) \
            if dq is not None else None
        gkv = rms_vjp(kv_c, a.kv_a_layernorm.weight, a.kv_a_layernorm.variance_epsilon, dkv).to(kv_c.dtype) \
            if dkv is not None else None
        gpe = rotate_vjp(dpe, rope).to(q_c.dtype) if dpe is not None else None
        return gq, gkv, gpe, None, None


class _QRope(torch.autograd.Function):
    """``fused_q`` (bf16 MQA path): q_pe RoPE; indexer q quant / head weights (no grad)."""

    @staticmethod
    def forward(ctx, q_pe, args, kwargs):
        from vllm.models.deepseek_v32.common.kernels import fused_q

        positions, rope = args[0], args[1]
        index_q_fp8, index_w, q_pe_roped = fused_q(positions, q_pe, rope, *args[2:], **kwargs)
        ctx.mark_non_differentiable(index_q_fp8, index_w)
        ctx.save_for_backward(rope)
        return index_q_fp8, index_w, q_pe_roped

    @staticmethod
    def backward(ctx, _a, _b, g):
        (rope,) = ctx.saved_tensors
        return rotate_vjp(g, rope).to(g.dtype), None, None


class _ConcatQ(torch.autograd.Function):
    @staticmethod
    def forward(ctx, ql_nope, q_pe):
        from vllm import _custom_ops as ops

        T, H, r = ql_nope.shape
        query = torch.empty((T, H, r + q_pe.shape[-1]), dtype=torch.bfloat16, device=q_pe.device)
        ops.concat_mla_q(ql_nope, q_pe, query)
        ctx.r = r
        return query

    @staticmethod
    def backward(ctx, g):
        return g[..., : ctx.r], g[..., ctx.r :]


class _UVProj(torch.autograd.Function):
    """``bmm(latent^T, W_UV, out=[T, H*v] view)`` exactly as the rollout writes it."""

    @staticmethod
    def forward(ctx, latent, w_uv, heads, v_dim):
        T = latent.shape[0]
        out = torch.empty((T, heads * v_dim), dtype=latent.dtype, device=latent.device)
        torch.bmm(latent.reshape(T, heads, -1).transpose(0, 1), w_uv,
                  out=out.view(T, heads, v_dim).transpose(0, 1))
        ctx.save_for_backward(latent if ctx.needs_input_grad[1] else None, w_uv)
        ctx.shape = (T, heads, v_dim)
        return out

    @staticmethod
    def backward(ctx, g):
        latent, w_uv = ctx.saved_tensors
        T, H, v = ctx.shape
        gh = g.reshape(T, H, v).transpose(0, 1)
        d = torch.bmm(gh, w_uv.transpose(1, 2))
        dw = None
        if ctx.needs_input_grad[1]:  # W_UV carries the kv_b masters (full-weight mode)
            dw = torch.bmm(latent.reshape(T, H, -1).permute(1, 2, 0), gh)
        return d.transpose(0, 1).contiguous(), dw, None, None


# -- sparse attention ---------------------------------------------------------------------
def dequant_records(cache: torch.Tensor) -> torch.Tensor:
    """fp8_ds_mla records [blocks, 64, 656] -> BF16 KV rows [blocks*64, 576]."""
    flat = cache.view(torch.uint8).reshape(-1, cache.shape[-1])
    codes = flat[:, :512].contiguous().view(torch.float8_e4m3fn).float().view(-1, 4, 128)
    scales = flat[:, 512:528].contiguous().view(torch.float32)
    rope = flat[:, 528:656].contiguous().view(torch.bfloat16)
    latent = (codes * scales.unsqueeze(-1)).reshape(-1, 512).to(torch.bfloat16)
    return torch.cat((latent, rope), -1).contiguous()


def _replay(query, kv, idx, scale):
    from vllm.v1.attention.ops.flashmla import flash_mla_sparse_fwd

    out, _, lse = flash_mla_sparse_fwd(q=query, kv=kv[:, None], indices=idx[:, None], sm_scale=scale)
    return out, lse


def _to_natural(lse_replay: torch.Tensor) -> torch.Tensor:
    return lse_replay * math.log(2) if _LSE_BASE["base"] == "2" else lse_replay


def _find_lse_base(lse_fp8: torch.Tensor, *lse_replay: torch.Tensor) -> None:
    """Whether the replay's LSEs are log2 or natural: the base whose merged LSE is the forward kernel's natural one
    in the median (the replay reads BF16-rounded records, so single rows deviate)."""
    if "base" in _LSE_BASE:
        return
    ok = torch.isfinite(lse_fp8)
    gap = {}
    for base, unit in (("e", 1.0), ("2", math.log(2))):
        merged = torch.stack([t.float() * unit for t in lse_replay]).logsumexp(0)
        gap[base] = float((merged[ok] - lse_fp8[ok]).abs().median())
    best = min(gap, key=gap.get)
    if not gap[best] < 0.1:
        raise RuntimeError(f"cannot match flash_mla_sparse_fwd LSE to the forward kernel LSE: {gap}")
    _LSE_BASE["base"] = best


def _to_replay_base(lse_nat: torch.Tensor) -> torch.Tensor:
    return lse_nat / math.log(2) if _LSE_BASE.get("base") == "2" else lse_nat


def _bank_backward(query, kv, idx, out, dout, lse, scale):
    from cudnn import DSA

    heads = query.shape[1]
    sink = torch.full((heads,), -torch.inf, dtype=torch.float32, device=query.device)
    res = DSA.sparse_attention_backward_wrapper(
        query.contiguous(), kv.contiguous(), out.contiguous(), dout.contiguous(), lse.contiguous(), sink,
        idx.contiguous(), softmax_scale=scale, topk_length=None, deterministic=DSA_DETERMINISTIC,
    )
    return res["dq"], res["dkv"]  # cuDNN's dtype; any fp32 arithmetic on them is done by the caller


def _split_dkv(dkv_rows, slot_mapping, kv_rank):
    rows = dkv_rows[slot_mapping]
    return rows[:, :kv_rank], rows[:, kv_rank:]


class _SparseMLA(torch.autograd.Function):
    """Own-bank sparse MLA. ``kv_c``/``k_pe`` are the autograd handles of the records."""

    @staticmethod
    def forward(ctx, query, kv_c, k_pe, run, cache, phys_idx, scale, slot_mapping):
        latent, lse = run((cache, phys_idx))
        ctx.save_for_backward(query, cache, phys_idx, lse, slot_mapping)
        ctx.scale = scale
        ctx.kv_rank = kv_c.shape[-1]
        return latent

    @staticmethod
    def backward(ctx, g):
        pin_vllm_stream()
        query, cache, idx, lse_fp8, slot_mapping = ctx.saved_tensors
        kv = dequant_records(cache)
        out, lse_r = _replay(query, kv, idx, ctx.scale)
        _find_lse_base(lse_fp8, lse_r)
        if _BANK_HOOK.get("bank_backward"):
            dq, dkv = _BANK_HOOK["bank_backward"](query, kv, idx, out, g, lse_r, ctx.scale)
        else:
            dq, dkv = _bank_backward(query, kv, idx, out, g, lse_r, ctx.scale)
        dc, dpe = _split_dkv(dkv, slot_mapping, ctx.kv_rank)
        return dq.to(query.dtype), dc.to(torch.bfloat16), dpe.to(torch.bfloat16), None, None, None, None, None


_BANK_HOOK: dict = {}  # harness-only: replace the per-bank adjoint (discrimination checks)


class _DualBankMLA(torch.autograd.Function):
    """Later-cycle slot: prefix bank (paired cycle-0 records at the group top-k) and
    window bank (own records) as one softmax over the union."""

    @staticmethod
    def forward(ctx, query, kv_c, k_pe, src_c, src_pe, run, own_cache, src_cache,
                prefix_idx, window_idx, scale, slot_mapping):
        latent, lse = run((src_cache, prefix_idx), (own_cache, window_idx))
        ctx.save_for_backward(query, own_cache, src_cache, prefix_idx, window_idx, lse, slot_mapping)
        ctx.scale = scale
        ctx.kv_rank = kv_c.shape[-1]
        return latent

    @staticmethod
    def backward(ctx, g):
        pin_vllm_stream()
        query, own_cache, src_cache, p_idx, w_idx, lse_fp8, slot_mapping = ctx.saved_tensors
        kv_src, kv_own = dequant_records(src_cache), dequant_records(own_cache)
        p_out, p_lse = _replay(query, kv_src, p_idx, ctx.scale)
        w_out, w_lse = _replay(query, kv_own, w_idx, ctx.scale)
        _find_lse_base(lse_fp8, p_lse, w_lse)
        p_lse, w_lse = _to_natural(p_lse), _to_natural(w_lse)
        m = torch.maximum(p_lse, w_lse)
        pe, we = torch.exp(p_lse - m), torch.exp(w_lse - m)
        lse = m + torch.log(pe + we)
        a, b = (pe / (pe + we)).unsqueeze(-1), (we / (pe + we)).unsqueeze(-1)
        out = torch.empty(p_out.shape, dtype=torch.bfloat16, device=p_out.device)
        for r in _row_blocks(out.shape[0]):
            out[r] = ((p_out[r].float() * a[r]) + (w_out[r].float() * b[r])).to(torch.bfloat16)
        del p_out, w_out, a, b  # the bank adjoints read the merged output only
        lse_r = _to_replay_base(lse).contiguous()
        bank = _BANK_HOOK.get("bank_backward", _bank_backward)
        dq_p, dkv_p = bank(query, kv_src, p_idx, out, g, lse_r, ctx.scale)
        dq_w, dkv_w = bank(query, kv_own, w_idx, out, g, lse_r, ctx.scale)
        if _BANK_HOOK.get("drop_prefix_dkv"):
            dkv_p = torch.zeros_like(dkv_p)
        dc, dpe = _split_dkv(dkv_w, slot_mapping, ctx.kv_rank)
        sc, spe = _split_dkv(dkv_p, slot_mapping, ctx.kv_rank)
        bf = torch.bfloat16
        del dkv_p, dkv_w
        for r in _row_blocks(dq_p.shape[0]):  # fp32 sum of the two banks' dq, stored back in place
            dq_p[r] = (dq_p[r].float() + dq_w[r].float()).to(dq_p.dtype)
        del dq_w
        return (dq_p.to(query.dtype), dc.to(bf), dpe.to(bf), sc.to(bf), spe.to(bf),
                None, None, None, None, None, None, None)
