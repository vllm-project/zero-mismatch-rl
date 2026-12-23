# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Dense autograd wrappers: RMSNorm (fused residual add), SiLU-mul and the batch-invariant GEMM.

Forward = the rollout's vLLM kernel (bitwise), backward = a closed-form fp32 VJP.
"""
from __future__ import annotations

import torch


def pin_vllm_stream() -> None:
    """Bind vLLM's thread-local current stream to torch's current stream on this thread.

    Backward (and checkpoint recompute) runs on the autograd engine's thread, on the
    forward op's stream. vLLM keeps its current stream in a thread-local and, finding none
    on that thread, would create and switch to a fresh stream, so vLLM kernels and torch
    ops of the same backward would race (illegal memory access). Call before any vLLM op
    in a backward."""
    from vllm.utils import torch_utils

    torch_utils._current_stream_tls.value = torch.cuda.current_stream()


def rms_vjp(x: torch.Tensor, weight: torch.Tensor | None, eps: float, grad: torch.Tensor) -> torch.Tensor:
    x = x.float()
    g = grad.float()
    inv = torch.rsqrt(x.square().mean(-1, keepdim=True) + eps)
    gw = g * weight.float() if weight is not None else g
    return inv * (gw - x * inv.square() * (gw * x).mean(-1, keepdim=True))


# -- RMSNorm (BI Triton / fused add) ------------------------------------------------------
class _RMSNorm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, norm):
        ctx.save_for_backward(x)
        ctx.norm = norm
        return norm.forward_cuda(x)

    @staticmethod
    def backward(ctx, g):
        (x,) = ctx.saved_tensors
        n = ctx.norm
        return rms_vjp(x, n.weight, n.variance_epsilon, g).to(x.dtype), None


class _EmbedRMSNorm(torch.autograd.Function):
    """The first slot's input norm: ``fused_embed_norm``'s kernel over embedded rows. It sums and rounds
    differently from ``RMSNorm.forward_cuda``; the rollout uses it under
    ``language_model_only=True`` (it feeds token ids, not ``inputs_embeds``)."""

    @staticmethod
    def forward(ctx, x, norm):
        from vllm.model_executor.layers.fused_embed_norm import fused_embed_norm

        ctx.save_for_backward(x)
        ctx.norm = norm
        rows = torch.arange(x.shape[0], device=x.device)
        return fused_embed_norm(rows, x, chain_weight=norm.weight, eps=norm.variance_epsilon)[1]

    backward = _RMSNorm.backward


class _AddRMSNorm(torch.autograd.Function):
    """``fused_add_rms_norm`` (in place in vLLM) on clones: returns (normed, x + residual)."""

    @staticmethod
    def forward(ctx, x, residual, norm):
        out, res = norm.forward_cuda(x.clone(), residual.clone())
        ctx.save_for_backward(res)
        ctx.norm = norm
        return out, res

    @staticmethod
    def backward(ctx, g_out, g_res):
        (s,) = ctx.saved_tensors
        n = ctx.norm
        ds = rms_vjp(s, n.weight, n.variance_epsilon, g_out) if g_out is not None else torch.zeros_like(s, dtype=torch.float32)
        if g_res is not None:
            ds = ds + g_res.float()
        ds = ds.to(s.dtype)
        return ds, ds, None


def rms_norm(norm, x, residual=None):
    if residual is None:
        return _RMSNorm.apply(x, norm)
    return _AddRMSNorm.apply(x, residual, norm)


def embed_rms_norm(norm, x):
    return _EmbedRMSNorm.apply(x, norm)


# -- SiLU and mul ---------------------------------------------------------------------
# Fixed token-row block of the SiLU-mul backward. Every step is per element, so the result does not depend on the
# block: bitwise the full-tensor expression, without full-length fp32 temporaries ([T, 2 * 12288] fp32 is 12.75 GiB
# at T = 139264).
SILU_ROWS = 8192


class _SiluMul(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, act):
        ctx.save_for_backward(x)
        return act(x)

    @staticmethod
    def backward(ctx, g):
        (x,) = ctx.saved_tensors
        dx = torch.empty_like(x)
        half = x.shape[-1] // 2
        for start in range(0, x.shape[0], SILU_ROWS):
            r = slice(start, start + SILU_ROWS)
            gate, up = x[r].float().chunk(2, -1)
            s = torch.sigmoid(gate)
            gf = g[r].float()
            dx[r][..., :half] = (gf * up * s * (1 + gate * (1 - s))).to(x.dtype)
            dx[r][..., half:] = (gf * gate * s).to(x.dtype)
        return dx, None


class SiluAndMul(torch.nn.Module):
    def __init__(self, act):
        super().__init__()
        self._act = [act]

    def forward(self, x):
        return _SiluMul.apply(x, self._act[0])


# -- damp gate GEMM, head -----------------------------------------------------------------
class _BIMatmul(torch.autograd.Function):
    @staticmethod
    def forward(ctx, a, b, bias):
        from vllm.model_executor.determinism.batch_invariant import mm_batch_invariant

        ctx.save_for_backward(b)
        return mm_batch_invariant(a, b, bias=bias)

    @staticmethod
    def backward(ctx, g):
        (b,) = ctx.saved_tensors
        return (g.float() @ b.float().t()).to(g.dtype), None, None


def bi_mm(a, b, bias=None):
    return _BIMatmul.apply(a, b, bias)
