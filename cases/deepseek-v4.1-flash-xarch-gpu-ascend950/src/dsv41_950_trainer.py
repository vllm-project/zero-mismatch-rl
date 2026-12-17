"""Standalone Pure-PyTorch Ascend 950DT Full-40-Layer GRPO LoRA Trainer for DeepSeek-V4.1-Flash-1017.

Runs directly on `torch` + `torch_npu` with ZERO `vLLM` / `vLLM-Ascend` runtime dependency on the
training side, and enforces strict train-inference bitwise alignment (`train_lp == rollout_lp`,
`train_vs_rollout_bit_diffs == 0`, `ratio == 1.0`) directly inside the training forward pass:

  - Forward pass (`torch.no_grad()`, layers `0..39` + `lm_head` + `log_softmax_xarch`):
    Executes the exact same ragged-batched Packed FP4/FP8 canonical XArch forward as GPU `vLLM`
    (3-slice Ozaki-I INT8->INT32 GEMM, 0-SFU nonlinear primitives, vectorized `sparse_attn_xarch`,
    zero-copy mmap Engram at layers 1 & 14, packed `lm_head`, `log_softmax_xarch`) across all 40
    layers with live `self.lora_params`, caching only per-layer `(h_in, pre_mix_in)` on CPU RAM
    and lightweight `(compress_kv, topk_idxs_raw)` CPU references at source layers.
  - Backward pass (explicit reverse-order single-NPU execution, `head -> Layer 39 -> ... -> Layer 0`):
    Chunked analytical softmax + `lm_head` backward on `devices[-1]`, followed by reverse-order
    layer-by-layer recomputed native-BF16 autograd backward (`_FrozenFP4Linear` / `_FrozenFP8Linear`,
    1 trajectory at a time). Each `torch.autograd.grad` runs 100% on a single NPU (`set_device(dev)`),
    eliminating cross-NPU autograd deadlocks and keeping peak HBM flat (~40-42 GiB/NPU across 8 NPUs).
  - Optimizer:
    Global gradient norm clipping followed by per-device FP32 `AdamW` step (mathematically identical
    to a single global AdamW, with zero cross-NPU optimizer ops).

Trainable adapters (160 LoRA pairs = 4,935,680 FP32 params, r=4, alpha=16, scale=4.0):
  - layers.{0..39}.wq_a : (5120 -> 1280)
  - layers.{0..39}.wkv  : (5120 -> 512)
  - layers.{0..39}.wo_b : (8192 -> 5120)
  - layers.{0..39}.gate : (5120 -> 384)
"""

from __future__ import annotations

import hashlib
import math
import struct
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import save_file

import dsv41_xarch_ops as xo
from dsv41_xarch_model import (
    LORA_ALPHA,
    LORA_LAYERS,
    LORA_RANK,
    LORA_SCALE,
    LORA_TARGETS,
    XArchDeepSeekV41Model,
    XArchLayer,
)


def _f32_u32(val: float) -> int:
    return struct.unpack("<I", struct.pack("<f", float(val)))[0]


def _set_device_if_npu(dev: torch.device) -> None:
    if dev.type == "npu":
        torch.npu.set_device(dev)


def _empty_cache_if_npu(dev: torch.device) -> None:
    if dev.type == "npu":
        torch.npu.set_device(dev)
        torch.npu.empty_cache()


def _rmsnorm_diff(x: torch.Tensor, w: torch.Tensor, eps: float = 1e-20) -> torch.Tensor:
    xf = x.float()
    rsqrt = torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + eps)
    return (w.float() * (xf * rsqrt)).to(x.dtype)


def _rope_diff(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, inverse: bool = False) -> torch.Tensor:
    # Adjacent-pair complex rotation matching ref_inference/model.py
    # x: [B, S, D] or [B, S, H, D]; cos/sin: [S, D//2]
    orig = x.dtype
    xf = x.float()
    x0 = xf[..., 0::2]
    x1 = xf[..., 1::2]
    if x0.ndim == 4:
        c = cos[None, :, None, :]
        s = sin[None, :, None, :]
    elif x0.ndim == 3:
        c = cos[None, :, :]
        s = sin[None, :, :]
    else:
        c, s = cos, sin
    if inverse:
        y0 = x0 * c + x1 * s
        y1 = x1 * c - x0 * s
    else:
        y0 = x0 * c - x1 * s
        y1 = x1 * c + x0 * s
    return torch.stack([y0, y1], dim=-1).flatten(-2).to(orig)


def _hc_mixes_diff(layer: XArchLayer, x: torch.Tensor, kind: str) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    xf = x.flatten(2).float()
    rsqrt = torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + layer.norm_eps)
    mixes = F.linear(xf, layer.w[f"hc_{kind}_fn"]) * rsqrt
    hc = layer.hc_mult
    scale = layer.w[f"hc_{kind}_scale"]
    base = layer.w[f"hc_{kind}_base"]
    pre = torch.sigmoid(mixes[..., :hc] * scale[0] + base[:hc])
    post = 2.0 * torch.sigmoid(mixes[..., hc : 2 * hc] * scale[1] + base[hc : 2 * hc])
    comb_raw = (mixes[..., 2 * hc :] * scale[2] + base[2 * hc :]).unflatten(-1, (hc, hc))
    comb = torch.exp(comb_raw - comb_raw.amax(dim=-1, keepdim=True))
    eps = layer.hc_eps
    for _ in range(layer.hc_sinkhorn_iters):
        comb = comb / (comb.sum(dim=-1, keepdim=True) + eps)
        comb = comb / (comb.sum(dim=-2, keepdim=True) + eps)
    return pre, post, comb


def _engram_forward_diff(layer: XArchLayer, h: torch.Tensor, engram_emb_bf16: torch.Tensor) -> torch.Tensor:
    """Differentiable in `h`; `engram.wkv(engram_emb)` is constant w.r.t. `h` and trainable LoRA."""
    dev = layer.device
    with torch.no_grad():
        kv = layer.w["engram.wkv"](engram_emb_bf16.contiguous().to(dev), out_dtype=torch.bfloat16)
        key, value = kv.split([layer.hc_mult * layer.dim, layer.dim], dim=-1)
        key_f = key.float().unflatten(-1, (layer.hc_mult, layer.dim))
        val_f = value.float()
        weight = layer.w["engram.q_weight"].float() * layer.w["engram.k_weight"].float()
        k_rstd = torch.rsqrt((key_f * key_f).mean(dim=-1) + layer.norm_eps)
    hf = h.float()
    h_rstd = torch.rsqrt((hf * hf).mean(dim=-1) + layer.norm_eps)
    dot = (hf * weight * key_f).sum(dim=-1) * (h_rstd * k_rstd) * (layer.dim ** -0.5)
    abs_d = dot.abs().clamp_min(1e-6)
    sqrt_d = torch.sqrt(abs_d)
    signed_sqrt = torch.where(dot < 0.0, -sqrt_d, sqrt_d)
    gate = torch.sigmoid(signed_sqrt)
    return (hf + gate.unsqueeze(-1) * val_f.unsqueeze(-2)).to(h.dtype)


class _FrozenFP8Linear(torch.autograd.Function):
    """Differentiable in x, saves 0 extra HBM bytes (keeps reference to compact uint8 FP8 weight + UE8M0 scale)."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, w_u8: torch.Tensor, s_u8: torch.Tensor, block_size: int) -> torch.Tensor:
        ctx.save_for_backward(w_u8, s_u8)
        ctx.block_size = block_size
        w_bf16 = xo.dequant_fp8_e4m3_ue8m0_to_bf16(w_u8, s_u8, block_size)
        return F.linear(x, w_bf16)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        w_u8, s_u8 = ctx.saved_tensors
        w_bf16 = xo.dequant_fp8_e4m3_ue8m0_to_bf16(w_u8, s_u8, ctx.block_size)
        grad_x = torch.matmul(grad_out.to(torch.bfloat16), w_bf16)
        return grad_x.to(grad_out.dtype), None, None, None


class _FrozenFP4Linear(torch.autograd.Function):
    """Differentiable in x, saves 0 extra HBM bytes (keeps reference to compact uint8 FP4 weight + UE8M0 scale)."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, w_u8: torch.Tensor, s_u8: torch.Tensor) -> torch.Tensor:
        ctx.save_for_backward(w_u8, s_u8)
        w_bf16 = xo.dequant_fp4_e2m1_ue8m0_to_bf16(w_u8, s_u8, 32)
        return F.linear(x, w_bf16)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        w_u8, s_u8 = ctx.saved_tensors
        w_bf16 = xo.dequant_fp4_e2m1_ue8m0_to_bf16(w_u8, s_u8, 32)
        grad_x = torch.matmul(grad_out.to(torch.bfloat16), w_bf16)
        return grad_x.to(grad_out.dtype), None, None


def _fp8_linear(x: torch.Tensor, qlin) -> torch.Tensor:
    return _FrozenFP8Linear.apply(x, qlin.w_u8, qlin.s_u8, qlin.block_size)


def _fp4_linear(x: torch.Tensor, w_u8: torch.Tensor, s_u8: torch.Tensor) -> torch.Tensor:
    return _FrozenFP4Linear.apply(x, w_u8, s_u8)


def _dequant_fp8_nograd(qlin) -> torch.Tensor:
    with torch.no_grad():
        return xo.dequant_fp8_e4m3_ue8m0_to_bf16(qlin.w_u8, qlin.s_u8, qlin.block_size)


def _sync_live_lora_to_layer(layer: XArchLayer, lora_8: tuple[torch.Tensor, ...]) -> None:
    """Sync live FP32 LoRA parameters into layer.lora via CPU BF16 cast (matching safetensors export bit-for-bit)."""
    for idx_t, name in enumerate(LORA_TARGETS):
        a_bf16 = lora_8[2 * idx_t].detach().cpu().to(torch.bfloat16).contiguous().to(layer.device)
        b_bf16 = lora_8[2 * idx_t + 1].detach().cpu().to(torch.bfloat16).contiguous().to(layer.device)
        if int(torch.count_nonzero(b_bf16).item()) == 0:
            layer.lora.pop(name, None)
        else:
            layer.lora[name] = (a_bf16, b_bf16)


def _head_forward_canonical(
    model: XArchDeepSeekV41Model,
    h: torch.Tensor,
    pre_mix: torch.Tensor,
    gen_pos_indices: torch.Tensor,
    target_ids: torch.Tensor,
) -> torch.Tensor:
    """Exact canonical final_norm + packed Ozaki lm_head + 0-SFU log_softmax_xarch -> [N_gen] FP32."""
    with torch.no_grad():
        h_final = XArchLayer._hc_pre(h, pre_mix)
        h_norm = xo.rmsnorm_xarch(h_final, model.final_norm_weight, model.norm_eps)
        h_gen = h_norm[0].index_select(0, gen_pos_indices)
        logits = xo.ozaki_matmul_packed(h_gen, model.head_packed, out_dtype=torch.float32)
        log_probs = xo.log_softmax_xarch(logits)
        return log_probs.gather(1, target_ids.unsqueeze(-1)).squeeze(-1)


def _head_backward_single_device(
    model: XArchDeepSeekV41Model,
    h: torch.Tensor,
    pre_mix: torch.Tensor,
    gen_pos_indices: torch.Tensor,
    target_ids: torch.Tensor,
    grad_chosen_lp: torch.Tensor,
    needs_h: bool = True,
    needs_pm: bool = True,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    """Chunked analytical softmax + lm_head backward + autograd final_norm & HC pre-mix on one device."""
    if not (needs_h or needs_pm):
        return None, None

    with torch.no_grad():
        h_final_ng = XArchLayer._hc_pre(h, pre_mix)
        h_norm_ng = xo.rmsnorm_xarch(h_final_ng, model.final_norm_weight, model.norm_eps)
        h_gen_ng = h_norm_ng[0].index_select(0, gen_pos_indices)
        n_gen = int(h_gen_ng.shape[0])
        grad_h_gen = torch.empty_like(h_gen_ng)
        chunk = 128
        for c0 in range(0, n_gen, chunk):
            c1 = min(n_gen, c0 + chunk)
            logits_c = F.linear(h_gen_ng[c0:c1], model.head_weight).float()
            probs_c = torch.softmax(logits_c, dim=-1)
            g_c = grad_chosen_lp[c0:c1].float()
            d_logits_c = -g_c.unsqueeze(-1) * probs_c
            d_logits_c.scatter_add_(1, target_ids[c0:c1].unsqueeze(-1), g_c.unsqueeze(-1))
            grad_h_gen[c0:c1] = torch.matmul(d_logits_c.to(torch.bfloat16), model.head_weight)

    h_sel = h[0].index_select(0, gen_pos_indices).detach().requires_grad_(needs_h)
    pm_sel = pre_mix[0].index_select(0, gen_pos_indices).detach().requires_grad_(needs_pm)
    with torch.enable_grad():
        h_final_d = (pm_sel.unsqueeze(-1) * h_sel.float()).sum(dim=1).to(torch.bfloat16)
        h_norm_d = _rmsnorm_diff(h_final_d, model.final_norm_weight, model.norm_eps)

    inputs = []
    if needs_h:
        inputs.append(h_sel)
    if needs_pm:
        inputs.append(pm_sel)
    grads = torch.autograd.grad(
        outputs=(h_norm_d,),
        inputs=inputs,
        grad_outputs=(grad_h_gen,),
        allow_unused=True,
    )

    cursor = 0
    grad_h = None
    grad_pm = None
    if needs_h:
        grad_h = torch.zeros_like(h)
        gh_sel = grads[cursor]
        cursor += 1
        if gh_sel is not None:
            grad_h[0].index_add_(0, gen_pos_indices, gh_sel.to(grad_h.dtype))
    if needs_pm:
        grad_pm = torch.zeros_like(pre_mix)
        gpm_sel = grads[cursor]
        if gpm_sel is not None:
            grad_pm[0].index_add_(0, gen_pos_indices, gpm_sel.to(grad_pm.dtype))

    return grad_h, grad_pm


class _CanonicalHeadLogprobAutograd(torch.autograd.Function):
    """Autograd wrapper around canonical head forward + single-device chunked backward."""

    @staticmethod
    def forward(
        ctx,
        h: torch.Tensor,
        pre_mix: torch.Tensor,
        model: XArchDeepSeekV41Model,
        gen_pos_indices: torch.Tensor,
        target_ids: torch.Tensor,
    ) -> torch.Tensor:
        chosen_lp = _head_forward_canonical(model, h, pre_mix, gen_pos_indices, target_ids)
        ctx.save_for_backward(h, pre_mix, gen_pos_indices, target_ids)
        ctx.model = model
        return chosen_lp

    @staticmethod
    def backward(ctx, grad_chosen_lp: torch.Tensor):
        h, pre_mix, gen_pos_indices, target_ids = ctx.saved_tensors
        grad_h, grad_pm = _head_backward_single_device(
            ctx.model,
            h,
            pre_mix,
            gen_pos_indices,
            target_ids,
            grad_chosen_lp,
            needs_h=ctx.needs_input_grad[0],
            needs_pm=ctx.needs_input_grad[1],
        )
        return grad_h, grad_pm, None, None, None


class DSV41Full40LayerGRPOTrainer:
    """Standalone Pure-PyTorch Full-40-Layer Canonical-Forward / Single-NPU-Reverse-Backward GRPO Trainer."""

    def __init__(
        self,
        xarch_model: XArchDeepSeekV41Model,
        lr: float = 1.5e-4,
        clip_eps: float = 0.2,
        grad_clip: float = 0.5,
        seed: int = 42,
        train_micro_batch: int = 8,
        lora_layers: tuple[int, ...] | None = None,
    ) -> None:
        self.model = xarch_model
        self.clip_eps = clip_eps
        self.grad_clip = grad_clip
        self.train_micro_batch = max(1, int(train_micro_batch))
        self.lora_layers = (
            tuple(lora_layers)
            if lora_layers is not None
            else tuple(lid for lid in LORA_LAYERS if lid < self.model.n_layers)
        )

        # Build FP32 master LoRA parameters on the exact device owning each layer (0..39)
        self.lora_params = nn.ParameterDict()
        g = torch.Generator(device="cpu").manual_seed(seed)
        dims = {
            "wq_a": (1280, 5120),
            "wkv": (512, 5120),
            "wo_b": (5120, 8192),
            "gate": (384, 5120),
        }
        params_by_dev: dict[torch.device, list[nn.Parameter]] = defaultdict(list)
        for lid in self.lora_layers:
            dev = self.model.layers[lid].device
            _set_device_if_npu(dev)
            for name in LORA_TARGETS:
                out_d, in_d = dims[name]
                # Standard Kaiming init for A, exact zero for B -> Step 0 matches base model identically
                a_init = torch.empty((LORA_RANK, in_d), dtype=torch.float32)
                nn.init.kaiming_uniform_(a_init, a=math.sqrt(5), generator=g)
                b_init = torch.zeros((out_d, LORA_RANK), dtype=torch.float32)
                pa = nn.Parameter(a_init.to(dev))
                pb = nn.Parameter(b_init.to(dev))
                self.lora_params[f"l{lid}_{name}_A"] = pa
                self.lora_params[f"l{lid}_{name}_B"] = pb
                params_by_dev[dev].extend([pa, pb])

        # Per-device AdamW optimizers (mathematically identical to global AdamW, zero cross-NPU ops)
        self.optimizers: list[tuple[torch.device, torch.optim.AdamW]] = []
        for dev, plist in params_by_dev.items():
            _set_device_if_npu(dev)
            opt = torch.optim.AdamW(
                plist,
                lr=lr,
                betas=(0.9, 0.999),
                eps=1e-8,
                weight_decay=0.0,
            )
            self.optimizers.append((dev, opt))
        _set_device_if_npu(self.model.devices[0])

        n_params = sum(p.numel() for p in self.lora_params.parameters())
        print(
            f"[950-PyTorch-GRPO-Trainer] Initialized {len(self.lora_params)//2} LoRA pairs ({n_params:,} params) "
            f"across layers {self.lora_layers[0]}..{self.lora_layers[-1]} ({len(self.lora_layers)} layers) "
            f"| mode=pure-pytorch-canonical-fwd+single-npu-reverse-bwd | train_mb={self.train_micro_batch}",
            flush=True,
        )

    def _layer_lora_tuple(self, lid: int) -> tuple[torch.Tensor, ...]:
        return (
            self.lora_params[f"l{lid}_wq_a_A"],
            self.lora_params[f"l{lid}_wq_a_B"],
            self.lora_params[f"l{lid}_wkv_A"],
            self.lora_params[f"l{lid}_wkv_B"],
            self.lora_params[f"l{lid}_wo_b_A"],
            self.lora_params[f"l{lid}_wo_b_B"],
            self.lora_params[f"l{lid}_gate_A"],
            self.lora_params[f"l{lid}_gate_B"],
        )

    @staticmethod
    def _lora_delta_from_pair(a_p: torch.Tensor, b_p: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        a = a_p.to(x.dtype)
        b = b_p.to(x.dtype)
        return F.linear(F.linear(x, a), b).float() * LORA_SCALE

    def _forward_layer_diff_with_lora(
        self,
        layer: XArchLayer,
        h: torch.Tensor,
        pre_mix: torch.Tensor,
        shared: dict[str, Any],
        lora_8: list[torch.Tensor],
        engram_emb_r: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Single-trajectory differentiable native-BF16 layer forward used during reverse-order backward."""
        dev = layer.device
        bsz, seqlen = h.shape[0], h.shape[1]
        rd = layer.rope_head_dim
        pos = torch.arange(seqlen, device=dev)
        cos_q, sin_q = layer.rope_cos[pos], layer.rope_sin[pos]
        wq_a_A, wq_a_B, wkv_A, wkv_B, wo_b_A, wo_b_B, gate_A, gate_B = lora_8

        if engram_emb_r is not None:
            h = _engram_forward_diff(layer, h, engram_emb_r)

        # --- Attention block ---
        residual = h
        attn_pre, attn_post, attn_comb = _hc_mixes_diff(layer, h, "attn")
        x = (pre_mix.unsqueeze(-1) * h.float()).sum(dim=2).to(torch.bfloat16)
        x = _rmsnorm_diff(x, layer.w["attn_norm"], layer.norm_eps)

        qr_lin = (_fp8_linear(x, layer.w["attn.wq_a"]).float() + self._lora_delta_from_pair(wq_a_A, wq_a_B, x)).to(
            torch.bfloat16
        )
        qr = _rmsnorm_diff(qr_lin, layer.w["attn.q_norm"], layer.norm_eps)
        q = _fp8_linear(qr, layer.w["attn.wq_b"]).unflatten(-1, (layer.n_heads, layer.head_dim))
        q = torch.cat([q[..., :-rd], _rope_diff(q[..., -rd:], cos_q, sin_q, False)], dim=-1)

        kv_lin = (_fp8_linear(x, layer.w["attn.wkv"]).float() + self._lora_delta_from_pair(wkv_A, wkv_B, x)).to(
            torch.bfloat16
        )
        kv = _rmsnorm_diff(kv_lin, layer.w["attn.kv_norm"], layer.norm_eps)
        kv = torch.cat([kv[..., :-rd], _rope_diff(kv[..., -rd:], cos_q, sin_q, False)], dim=-1)

        # Exact visibility mask: sliding window + optional compressed KV (supports compress_ratio=0, 2, 1)
        ti = torch.arange(seqlen, device=dev).unsqueeze(1)
        kj_w = torch.arange(seqlen, device=dev).unsqueeze(0)
        win_mask = (kj_w <= ti) & (kj_w >= (ti - layer.window_size + 1))

        comp_kv_raw = shared.get("compress_kv")
        if layer.compress_ratio > 0 and comp_kv_raw is not None and int(comp_kv_raw.shape[1]) > 0:
            comp_kv = comp_kv_raw.contiguous().to(dev)
            comp_len = int(comp_kv.shape[1])
            kv_cat = torch.cat([kv, comp_kv], dim=1)
            topk_raw = shared.get("topk_idxs_raw")
            if topk_raw is not None and int(topk_raw.shape[-1]) > 0:
                comp_mask = torch.zeros((seqlen, comp_len), dtype=torch.bool, device=dev)
                idx_r = topk_raw[0].to(dev).to(torch.int64)
                valid = idx_r >= 0
                safe_idx = torch.where(valid, idx_r, torch.zeros_like(idx_r))
                comp_mask.scatter_(1, safe_idx, valid)
            else:
                kj_c = torch.arange(comp_len, device=dev).unsqueeze(0)
                comp_mask = kj_c < ((ti + 1) // layer.compress_ratio)
            full_mask = torch.cat([win_mask, comp_mask], dim=1)
        else:
            kv_cat = kv
            full_mask = win_mask

        q_h = q.transpose(1, 2).float()
        k_t = kv_cat.float().transpose(1, 2)
        scores = torch.matmul(q_h, k_t.unsqueeze(1)) * layer.softmax_scale
        scores = scores.masked_fill(~full_mask[None, None, :, :], -1e9)

        sink = layer.w["attn.attn_sink"].view(1, layer.n_heads, 1, 1).expand(bsz, layer.n_heads, seqlen, 1)
        scores_aug = torch.cat([scores, sink], dim=-1)
        probs = torch.softmax(scores_aug, dim=-1)[..., :-1]
        o = torch.matmul(probs, kv_cat.float().unsqueeze(1)).transpose(1, 2).to(torch.bfloat16)
        o = torch.cat([o[..., :-rd], _rope_diff(o[..., -rd:], cos_q, sin_q, True)], dim=-1)

        wo_a = _dequant_fp8_nograd(layer.w["attn.wo_a"]).view(layer.o_groups, layer.o_lora_rank, -1)
        o_grp = o.reshape(bsz, seqlen, layer.o_groups, -1)
        o_flat = torch.cat([F.linear(o_grp[:, :, g, :], wo_a[g]) for g in range(layer.o_groups)], dim=-1)
        attn_out = (_fp8_linear(o_flat, layer.w["attn.wo_b"]).float() + self._lora_delta_from_pair(wo_b_A, wo_b_B, o_flat)).to(
            torch.bfloat16
        )
        h = (
            attn_post.unsqueeze(-1) * attn_out.float().unsqueeze(-2)
            + (attn_comb.unsqueeze(-1) * residual.float().unsqueeze(-2)).sum(dim=2)
        ).to(torch.bfloat16)

        # --- MoE FFN block ---
        residual = h
        ffn_pre, ffn_post, ffn_comb = _hc_mixes_diff(layer, h, "ffn")
        x = (attn_pre.unsqueeze(-1) * h.float()).sum(dim=2).to(torch.bfloat16)
        x = _rmsnorm_diff(x, layer.w["ffn_norm"], layer.norm_eps)
        x_flat = x.reshape(-1, layer.dim)

        g_logits = F.linear(x_flat, layer.w["ffn.gate.weight"]).float() + self._lora_delta_from_pair(gate_A, gate_B, x_flat)
        scores_g = torch.sqrt(F.softplus(g_logits).clamp_min(1e-20))
        with torch.no_grad():
            indices = (scores_g + layer.w["ffn.gate.bias"]).topk(layer.topk, dim=-1).indices
        weights = scores_g.gather(1, indices)
        weights = (weights / (weights.sum(dim=-1, keepdim=True) + 1e-20)) * layer.route_scale

        routed_sum = torch.zeros_like(x_flat, dtype=torch.float32)
        idx_np = indices.detach().cpu().numpy()
        groups: dict[int, tuple[list[int], list[int]]] = {}
        for t_i in range(idx_np.shape[0]):
            row = idx_np[t_i]
            for s_i in range(layer.topk):
                eid = int(row[s_i])
                g = groups.get(eid)
                if g is None:
                    groups[eid] = ([t_i], [s_i])
                else:
                    g[0].append(t_i)
                    g[1].append(s_i)
        for eid in sorted(groups.keys()):
            t_list, s_list = groups[eid]
            tok_idx = torch.tensor(t_list, dtype=torch.int64, device=dev)
            slot_idx = torch.tensor(s_list, dtype=torch.int64, device=dev)
            xt = x_flat.index_select(0, tok_idx)
            gate_e = _fp4_linear(xt, layer.exp_w1_u8[eid], layer.exp_w1_s[eid]).float().clamp(max=layer.swiglu_limit)
            up_e = _fp4_linear(xt, layer.exp_w3_u8[eid], layer.exp_w3_s[eid]).float().clamp(
                min=-layer.swiglu_limit, max=layer.swiglu_limit
            )
            act_e = (F.silu(gate_e) * up_e) * weights[tok_idx, slot_idx].unsqueeze(-1)
            e_out = _fp4_linear(act_e.to(torch.bfloat16), layer.exp_w2_u8[eid], layer.exp_w2_s[eid]).float()
            routed_sum = routed_sum.index_add(0, tok_idx, e_out)

        sg = _fp8_linear(x_flat, layer.w["ffn.shared.w1"]).float().clamp(max=layer.swiglu_limit)
        su = _fp8_linear(x_flat, layer.w["ffn.shared.w3"]).float().clamp(min=-layer.swiglu_limit, max=layer.swiglu_limit)
        shared_out = _fp8_linear((F.silu(sg) * su).to(torch.bfloat16), layer.w["ffn.shared.w2"]).float()

        moe_out = (routed_sum + shared_out).to(torch.bfloat16).reshape(x.shape)
        h = (
            ffn_post.unsqueeze(-1) * moe_out.float().unsqueeze(-2)
            + (ffn_comb.unsqueeze(-1) * residual.float().unsqueeze(-2)).sum(dim=2)
        ).to(torch.bfloat16)
        return h, ffn_pre

    def _run_microbatch_forward_and_backward(
        self,
        mb_trajs: list[dict[str, Any]],
        total_tokens: int,
    ) -> dict[str, Any]:
        """Execute pure-PyTorch 40-layer canonical forward + single-NPU reverse backward for 1 micro-batch."""
        model = self.model
        n_reqs = len(mb_trajs)

        # 1. Build flat ragged inputs, spans, Engram hashes, and completion logprob targets on CPU
        t_fwd0 = time.time()
        ids_cpu_list: list[torch.Tensor] = []
        pos_parts: list[torch.Tensor] = []
        eng_hash_parts: list[torch.Tensor] = []
        spans: list[tuple[int, int, int]] = []
        gen_pos_list: list[int] = []
        target_id_list: list[int] = []
        traj_gen_slices: list[tuple[int, int]] = []

        cur = 0
        g_cur = 0
        for tr in mb_trajs:
            p_ids = [int(t) for t in tr["prompt_token_ids"]]
            g_ids = [int(t) for t in tr["gen_token_ids"]]
            p_len = len(p_ids)
            g_len = len(g_ids)
            full_ids = torch.tensor(p_ids + g_ids, dtype=torch.int64)
            seqlen = p_len + g_len

            ids_cpu_list.append(full_ids)
            pos_parts.append(torch.arange(0, seqlen, dtype=torch.int64))
            spans.append((cur, cur + seqlen, 0))

            if model.engram_hash is not None:
                model.engram_hash.cache[0].zero_()
                eh_r = model.engram_hash(full_ids.unsqueeze(0), 0, None)
                eng_hash_parts.append(eh_r)

            for k in range(g_len):
                gen_pos_list.append(cur + p_len - 1 + k)
                target_id_list.append(g_ids[k])
            traj_gen_slices.append((g_cur, g_cur + g_len))
            cur += seqlen
            g_cur += g_len

        t_total = cur
        all_ids_cpu = torch.cat(ids_cpu_list, dim=0)
        all_pos_cpu = torch.cat(pos_parts, dim=0)
        engram_hashes = torch.cat(eng_hash_parts, dim=1) if eng_hash_parts else None

        # 2. Pure-PyTorch Canonical 40-Layer Forward (torch.no_grad(), saving per-layer CPU inputs)
        saved_h_in: dict[int, torch.Tensor] = {}
        saved_pm_in: dict[int, torch.Tensor] = {}
        saved_engram_emb: dict[int, torch.Tensor] = {}
        saved_layer_attn_ctx: dict[int, list[tuple[torch.Tensor | None, torch.Tensor | None]]] = {}

        cur_comp_kv_cpu: list[torch.Tensor | None] = [None] * n_reqs
        cur_topk_raw_cpu: list[torch.Tensor | None] = [None] * n_reqs
        req_shareds: list[dict[str, Any]] = [{} for _ in range(n_reqs)]
        pos_by_dev: dict[torch.device, torch.Tensor] = {}

        with torch.no_grad():
            dev0 = model.devices[0]
            _set_device_if_npu(dev0)
            h = F.embedding(all_ids_cpu.to(dev0), model.embed_weight).unsqueeze(0)
            h = h.unsqueeze(2).repeat(1, 1, model.hc_mult, 1)
            pre_mix = torch.zeros((1, t_total, model.hc_mult), dtype=torch.float32, device=dev0)
            pre_mix[:, :, 0] = 1.0

            for lid in range(model.n_layers):
                layer = model.layers[lid]
                dev = layer.device
                _set_device_if_npu(dev)
                if h.device != dev:
                    h = h.contiguous().to(dev)
                    pre_mix = pre_mix.contiguous().to(dev)
                all_pos_dev = pos_by_dev.get(dev)
                if all_pos_dev is None:
                    all_pos_dev = all_pos_cpu.to(dev)
                    pos_by_dev[dev] = all_pos_dev

                if lid in self.lora_layers:
                    _sync_live_lora_to_layer(layer, self._layer_lora_tuple(lid))

                saved_h_in[lid] = h.detach().cpu()
                saved_pm_in[lid] = pre_mix.detach().cpu()

                eng_emb = None
                if layer.has_engram and engram_hashes is not None:
                    hidx = model.engram_layout.layer_ids.index(lid)
                    eng_emb = model.engram_tables[lid].lookup_bf16(engram_hashes[:, :, hidx, :])
                    saved_engram_emb[lid] = eng_emb

                req_l_states = [{} for _ in range(n_reqs)]
                h, pre_mix = layer.forward_batch(
                    h, pre_mix, all_pos_dev, spans, req_l_states, req_shareds, engram_emb_bf16=eng_emb
                )
                req_l_states.clear()

                if layer.compress_ratio > 0:
                    if layer.is_kv_source:
                        for r in range(n_reqs):
                            v = req_shareds[r].get("compress_kv")
                            cur_comp_kv_cpu[r] = v.detach().cpu() if v is not None else None
                    if layer.is_index_source:
                        for r in range(n_reqs):
                            v = req_shareds[r].get("topk_idxs_raw")
                            cur_topk_raw_cpu[r] = v.detach().cpu() if v is not None else None
                    saved_layer_attn_ctx[lid] = [
                        (cur_comp_kv_cpu[r], cur_topk_raw_cpu[r]) for r in range(n_reqs)
                    ]
                else:
                    saved_layer_attn_ctx[lid] = [(None, None) for _ in range(n_reqs)]

            dev_last = model.devices[-1]
            _set_device_if_npu(dev_last)
            if h.device != dev_last:
                h = h.contiguous().to(dev_last)
                pre_mix = pre_mix.contiguous().to(dev_last)

            gen_pos_t = torch.tensor(gen_pos_list, dtype=torch.int64, device=dev_last)
            target_t = torch.tensor(target_id_list, dtype=torch.int64, device=dev_last)
            chosen_lp = _head_forward_canonical(model, h, pre_mix, gen_pos_t, target_t)

        req_shareds.clear()
        pos_by_dev.clear()
        fwd_s = time.time() - t_fwd0

        # 3. Bitwise audit of trainer's own 40-layer forward logprobs against GPU vLLM rollout_logprobs
        rollout_lp_list: list[float] = []
        adv_list: list[float] = []
        bit_diffs = 0
        max_abs = 0.0
        prob_max = 0.0
        kl_sum = 0.0
        ratio_max_err = 0.0
        clipped_tokens = 0
        audited_tokens = 0
        per_traj_audit: list[dict[str, Any]] = []

        chosen_cpu = chosen_lp.detach().cpu().tolist()
        for tr, (gs, ge) in zip(mb_trajs, traj_gen_slices):
            g_len = ge - gs
            r_lps = [float(v) for v in tr["rollout_logprobs"]]
            assert len(r_lps) == g_len, f"rollout_logprobs len {len(r_lps)} != gen_len {g_len}"
            rollout_lp_list.extend(r_lps)
            adv_list.extend([float(tr["advantage"])] * g_len)

            new_slice = chosen_cpu[gs:ge]
            new_u32 = [_f32_u32(v) for v in new_slice]
            r_u32 = [int(v) for v in tr["rollout_logprobs_u32"]]
            t_bits = sum(a != b for a, b in zip(new_u32, r_u32))
            t_max = 0.0
            for a, b in zip(new_slice, r_lps):
                diff = a - b
                ad = abs(diff)
                if ad > t_max:
                    t_max = ad
                if ad > max_abs:
                    max_abs = ad
                pd = abs(math.exp(a) - math.exp(b))
                if pd > prob_max:
                    prob_max = pd
                kl_sum += math.exp(diff) - diff - 1.0
                r_err = abs(math.exp(max(-10.0, min(10.0, diff))) - 1.0)
                if r_err > ratio_max_err:
                    ratio_max_err = r_err
                if r_err > self.clip_eps:
                    clipped_tokens += 1
            bit_diffs += t_bits
            audited_tokens += g_len
            per_traj_audit.append({
                "traj_idx": int(tr.get("traj_idx", -1)),
                "prompt_len": len(tr["prompt_token_ids"]),
                "gen_len": g_len,
                "bit_diffs": t_bits,
                "max_abs_diff": t_max,
            })

        # 4. GRPO clipped surrogate objective & scalar gradient dLoss / d(chosen_lp)
        t_bwd0 = time.time()
        _set_device_if_npu(dev_last)
        rollout_lp_t = torch.tensor(rollout_lp_list, dtype=torch.float32, device=dev_last)
        adv_t = torch.tensor(adv_list, dtype=torch.float32, device=dev_last)
        chosen_lp_leaf = chosen_lp.detach().clone().requires_grad_(True)
        with torch.enable_grad():
            log_ratio = (chosen_lp_leaf - rollout_lp_t).clamp(-10.0, 10.0)
            ratio = torch.exp(log_ratio)
            surr1 = ratio * adv_t
            surr2 = torch.clamp(ratio, 1.0 - self.clip_eps, 1.0 + self.clip_eps) * adv_t
            loss_mb = -torch.minimum(surr1, surr2).sum() / float(max(1, total_tokens))
            (grad_chosen_lp,) = torch.autograd.grad(loss_mb, (chosen_lp_leaf,))
        loss_val = float(loss_mb.detach().cpu().item())

        # 5. Explicit single-NPU Head backward
        grad_h, grad_pm = _head_backward_single_device(
            model, h, pre_mix, gen_pos_t, target_t, grad_chosen_lp, needs_h=True, needs_pm=True
        )
        del h, pre_mix, gen_pos_t, target_t, chosen_lp, chosen_lp_leaf, rollout_lp_t, adv_t, grad_chosen_lp, loss_mb

        # 6. Explicit reverse-order single-NPU layer backward: Layer 39 -> Layer 38 -> ... -> Layer 0
        min_lora_layer = min(self.lora_layers)
        prev_bwd_dev = dev_last
        for lid in range(model.n_layers - 1, min_lora_layer - 1, -1):
            layer = model.layers[lid]
            dev = layer.device
            if dev != prev_bwd_dev:
                _empty_cache_if_npu(prev_bwd_dev)
                prev_bwd_dev = dev
            _set_device_if_npu(dev)

            grad_h_out = grad_h.contiguous().to(dev)
            grad_pm_out = grad_pm.contiguous().to(dev)
            del grad_h, grad_pm

            h_in_cpu = saved_h_in.pop(lid)
            pm_in_cpu = saved_pm_in.pop(lid)
            eng_emb_cpu = saved_engram_emb.pop(lid, None)
            attn_ctx_list = saved_layer_attn_ctx.pop(lid)

            needs_h = lid > min_lora_layer
            needs_pm = lid > min_lora_layer
            grad_h_in = torch.zeros_like(h_in_cpu, device=dev) if needs_h else None
            grad_pm_in = torch.zeros_like(pm_in_cpu, device=dev) if needs_pm else None

            has_lora = lid in self.lora_layers
            lora_params_l = self._layer_lora_tuple(lid) if has_lora else ()
            grad_lora_acc = [torch.zeros_like(p) for p in lora_params_l]

            for r, (qs, qe, _sp) in enumerate(spans):
                h_r = h_in_cpu[:, qs:qe].to(dev).detach().requires_grad_(needs_h)
                pm_r = pm_in_cpu[:, qs:qe].to(dev).detach().requires_grad_(needs_pm)
                eng_r = eng_emb_cpu[:, qs:qe] if eng_emb_cpu is not None else None
                comp_kv_r, topk_raw_r = attn_ctx_list[r]
                shared_r = {"compress_kv": comp_kv_r, "topk_idxs_raw": topk_raw_r}
                lora_r = [p.detach().requires_grad_(True) for p in lora_params_l]

                with torch.enable_grad():
                    h_d, pm_d = self._forward_layer_diff_with_lora(
                        layer, h_r, pm_r, shared_r, lora_r, engram_emb_r=eng_r
                    )

                inputs_to_grad: list[torch.Tensor] = []
                if needs_h:
                    inputs_to_grad.append(h_r)
                if needs_pm:
                    inputs_to_grad.append(pm_r)
                inputs_to_grad.extend(lora_r)

                out_tensors: list[torch.Tensor] = []
                out_grads: list[torch.Tensor] = []
                if h_d.requires_grad:
                    out_tensors.append(h_d)
                    out_grads.append(grad_h_out[:, qs:qe].to(h_d.dtype))
                if pm_d.requires_grad:
                    out_tensors.append(pm_d)
                    out_grads.append(grad_pm_out[:, qs:qe].to(pm_d.dtype))
                if out_tensors:
                    grads = torch.autograd.grad(
                        outputs=tuple(out_tensors),
                        inputs=inputs_to_grad,
                        grad_outputs=tuple(out_grads),
                        allow_unused=True,
                    )
                else:
                    grads = tuple(None for _ in inputs_to_grad)

                cursor = 0
                if needs_h:
                    gh = grads[cursor]
                    cursor += 1
                    if gh is not None and grad_h_in is not None:
                        grad_h_in[:, qs:qe] = gh.to(grad_h_in.dtype)
                if needs_pm:
                    gpm = grads[cursor]
                    cursor += 1
                    if gpm is not None and grad_pm_in is not None:
                        grad_pm_in[:, qs:qe] = gpm.to(grad_pm_in.dtype)
                for k in range(len(lora_params_l)):
                    gl = grads[cursor + k]
                    if gl is not None:
                        grad_lora_acc[k].add_(gl.to(grad_lora_acc[k].dtype))

                del h_r, pm_r, h_d, pm_d, grads, lora_r

            for p, g_acc in zip(lora_params_l, grad_lora_acc):
                if p.grad is None:
                    p.grad = g_acc
                else:
                    p.grad.add_(g_acc)

            del grad_h_out, grad_pm_out, h_in_cpu, pm_in_cpu, eng_emb_cpu, attn_ctx_list
            grad_h = grad_h_in
            grad_pm = grad_pm_in

        _empty_cache_if_npu(prev_bwd_dev)
        bwd_s = time.time() - t_bwd0

        return {
            "loss_val": loss_val,
            "fwd_s": fwd_s,
            "bwd_s": bwd_s,
            "bit_diffs": bit_diffs,
            "max_abs": max_abs,
            "prob_max": prob_max,
            "kl_sum": kl_sum,
            "ratio_max_err": ratio_max_err,
            "clipped_tokens": clipped_tokens,
            "audited_tokens": audited_tokens,
            "per_traj_audit": per_traj_audit,
        }

    def train_grpo_step(
        self,
        trajectories: list[dict[str, Any]],
        out_lora_path: str | Path,
    ) -> dict[str, Any]:
        """Run 1 strictly-aligned full-40-layer GRPO step, export BF16 LoRA safetensors, return metrics."""
        t0 = time.time()
        try:
            return self._train_grpo_step_impl(trajectories, out_lora_path, t0)
        finally:
            _set_device_if_npu(self.model.devices[0])

    def _train_grpo_step_impl(
        self,
        trajectories: list[dict[str, Any]],
        out_lora_path: str | Path,
        t0: float,
    ) -> dict[str, Any]:
        for dev, opt in self.optimizers:
            _set_device_if_npu(dev)
            opt.zero_grad(set_to_none=True)

        active_list = [tr for tr in trajectories if len(tr["gen_token_ids"]) > 0]
        total_tokens = sum(len(tr["gen_token_ids"]) for tr in active_list)
        total_loss_val = 0.0
        total_fwd_s = 0.0
        total_bwd_s = 0.0

        train_vs_rollout_bit_diffs = 0
        train_vs_rollout_max_abs = 0.0
        train_vs_rollout_prob_max = 0.0
        train_vs_rollout_kl_sum = 0.0
        train_pre_update_ratio_max_err = 0.0
        train_pre_update_clipped_tokens = 0
        audited_tokens = 0
        per_traj_audit: list[dict[str, Any]] = []

        mb = self.train_micro_batch
        n_mbs = (len(active_list) + mb - 1) // mb
        for mb_idx, mb0 in enumerate(range(0, len(active_list), mb)):
            mb_trajs = active_list[mb0 : mb0 + mb]
            res_mb = self._run_microbatch_forward_and_backward(mb_trajs, total_tokens)
            total_loss_val += res_mb["loss_val"]
            total_fwd_s += res_mb["fwd_s"]
            total_bwd_s += res_mb["bwd_s"]
            train_vs_rollout_bit_diffs += res_mb["bit_diffs"]
            train_vs_rollout_max_abs = max(train_vs_rollout_max_abs, res_mb["max_abs"])
            train_vs_rollout_prob_max = max(train_vs_rollout_prob_max, res_mb["prob_max"])
            train_vs_rollout_kl_sum += res_mb["kl_sum"]
            train_pre_update_ratio_max_err = max(train_pre_update_ratio_max_err, res_mb["ratio_max_err"])
            train_pre_update_clipped_tokens += res_mb["clipped_tokens"]
            audited_tokens += res_mb["audited_tokens"]
            per_traj_audit.extend(res_mb["per_traj_audit"])
            print(
                f"  [950-PyTorch micro-batch {mb_idx+1}/{n_mbs} ({len(mb_trajs)} trajs, {res_mb['audited_tokens']} toks)] "
                f"bit_diffs={res_mb['bit_diffs']} max_abs={res_mb['max_abs']:.3e} "
                f"fwd={res_mb['fwd_s']:.1f}s bwd={res_mb['bwd_s']:.1f}s",
                flush=True,
            )

        # Hard parity gate on the trainer's actual 40-layer training forward pass!
        assert train_vs_rollout_bit_diffs == 0, (
            f"Trainer 40-layer canonical forward diverged from GPU rollout! "
            f"bit_diffs={train_vs_rollout_bit_diffs}, max_abs={train_vs_rollout_max_abs}"
        )

        # Global gradient norm + per-layer gradient coverage telemetry across all 40 layers
        sq_sum = 0.0
        layer_grad_norms: dict[str, float] = {}
        layers_with_nonzero_grad = 0
        for lid in self.lora_layers:
            dev = self.model.layers[lid].device
            _set_device_if_npu(dev)
            l_sq = 0.0
            for name in LORA_TARGETS:
                for ab in ("A", "B"):
                    p = self.lora_params[f"l{lid}_{name}_{ab}"]
                    if p.grad is not None:
                        l_sq += float(p.grad.detach().float().square().sum().cpu().item())
            l_norm = math.sqrt(l_sq)
            layer_grad_norms[f"layer_{lid:02d}"] = round(l_norm, 6)
            if l_norm > 0.0:
                layers_with_nonzero_grad += 1
            sq_sum += l_sq

        grad_norm = math.sqrt(sq_sum)
        if grad_norm > self.grad_clip and grad_norm > 0.0:
            scale_g = self.grad_clip / (grad_norm + 1e-6)
            for dev, opt in self.optimizers:
                _set_device_if_npu(dev)
                for grp in opt.param_groups:
                    for p in grp["params"]:
                        if p.grad is not None:
                            p.grad.mul_(scale_g)

        for dev, opt in self.optimizers:
            _set_device_if_npu(dev)
            opt.step()
            opt.zero_grad(set_to_none=True)

        # Export canonical BF16 LoRA safetensors + deterministic SHA-256
        sd: dict[str, torch.Tensor] = {}
        h_sha = hashlib.sha256()
        for lid in self.lora_layers:
            for name in LORA_TARGETS:
                ak = f"layers.{lid}.{name}.lora_A"
                bk = f"layers.{lid}.{name}.lora_B"
                sd[ak] = self.lora_params[f"l{lid}_{name}_A"].detach().cpu().to(torch.bfloat16).contiguous()
                sd[bk] = self.lora_params[f"l{lid}_{name}_B"].detach().cpu().to(torch.bfloat16).contiguous()
        for k in sorted(sd.keys()):
            h_sha.update(k.encode("utf-8"))
            h_sha.update(sd[k].view(torch.uint8).numpy().tobytes())
        out_path = Path(out_lora_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        save_file(sd, str(out_path))

        b_l2 = math.sqrt(
            sum(float(sd[k].float().square().sum().item()) for k in sd if k.endswith(".lora_B"))
        )
        layers_with_nonzero_lora_b = sum(
            1
            for lid in self.lora_layers
            if any(int(torch.count_nonzero(sd[f"layers.{lid}.{name}.lora_B"]).item()) > 0 for name in LORA_TARGETS)
        )
        return {
            "trainer_runtime": "pure-pytorch-torch_npu",
            "lora_num_layers": len(self.lora_layers),
            "lora_num_pairs": len(self.lora_params) // 2,
            "lora_num_params": sum(p.numel() for p in self.lora_params.parameters()),
            "grpo_loss": round(total_loss_val, 6),
            "grad_norm": round(grad_norm, 6),
            "layers_with_nonzero_grad": layers_with_nonzero_grad,
            "layers_with_nonzero_lora_b": layers_with_nonzero_lora_b,
            "layer_grad_norms": layer_grad_norms,
            "lora_B_l2_norm": round(b_l2, 6),
            "lora_sha256": h_sha.hexdigest(),
            "active_trajs": len(active_list),
            "total_tokens": total_tokens,
            "train_vs_rollout_bit_diffs": train_vs_rollout_bit_diffs,
            "train_vs_rollout_logp_max_abs_diff": train_vs_rollout_max_abs,
            "train_vs_rollout_rollout_probs_diff_max": train_vs_rollout_prob_max,
            "train_vs_rollout_ppo_kl": train_vs_rollout_kl_sum / float(max(1, audited_tokens)),
            "train_pre_update_ratio_max_abs_err": train_pre_update_ratio_max_err,
            "train_pre_update_clip_frac": float(train_pre_update_clipped_tokens) / float(max(1, audited_tokens)),
            "fwd_s": round(total_fwd_s, 2),
            "bwd_s": round(total_bwd_s, 2),
            "train_s": round(time.time() - t0, 2),
            "per_traj_audit": per_traj_audit,
        }


# Backward-compatible alias
DSV41TopLayersGRPOTrainer = DSV41Full40LayerGRPOTrainer
