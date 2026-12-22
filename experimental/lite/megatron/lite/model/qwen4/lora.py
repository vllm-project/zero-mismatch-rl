"""Minimal 0-ULP LoRA support for Qwen4-35B-A3B mLite (PEFT/vLLM compatible, DP/EP/CP safe)."""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable

import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _bi_mm_kernel(
    a_ptr, b_ptr, c_ptr,
    M, N, K,
    stride_am, stride_ak,
    stride_bk, stride_bn,
    stride_cm, stride_cn,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k0 in range(0, K, BLOCK_K):
        offs_k = k0 + tl.arange(0, BLOCK_K)
        a = tl.load(a_ptr + offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak,
                    mask=(offs_m[:, None] < M) & (offs_k[None, :] < K), other=0.0)
        b = tl.load(b_ptr + offs_k[:, None] * stride_bk + offs_n[None, :] * stride_bn,
                    mask=(offs_k[:, None] < K) & (offs_n[None, :] < N), other=0.0)
        acc += tl.dot(a, b, out_dtype=tl.float32)
    c = acc.to(c_ptr.dtype.element_ty)
    tl.store(c_ptr + offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn,
             c, mask=(offs_m[:, None] < M) & (offs_n[None, :] < N))


class _BILoRAMM(torch.autograd.Function):
    """Fixed-K-tile, zero-split-K Triton matmul: guaranteed 0-ULP batch-invariant for all M and skinny ranks."""

    @staticmethod
    def forward(ctx, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        a_c, b_c = a.contiguous(), b.contiguous()
        M, K = a_c.shape
        _, N = b_c.shape
        out = torch.empty((M, N), device=a_c.device, dtype=a_c.dtype)
        BLOCK_M = 64
        BLOCK_N = 16 if N <= 16 else (32 if N <= 32 else 64)
        BLOCK_K = 16 if K <= 16 else (32 if K <= 32 else 64)
        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
        _bi_mm_kernel[grid](
            a_c, b_c, out, M, N, K,
            a_c.stride(0), a_c.stride(1),
            b_c.stride(0), b_c.stride(1),
            out.stride(0), out.stride(1),
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K,
        )
        ctx.save_for_backward(a_c, b_c)
        return out

    @staticmethod
    def backward(ctx, dy: torch.Tensor):
        a_c, b_c = ctx.saved_tensors
        dy_c = dy.contiguous()
        da = torch.mm(dy_c, b_c.t()) if ctx.needs_input_grad[0] else None
        db = torch.mm(a_c.t(), dy_c).to(b_c.dtype) if ctx.needs_input_grad[1] else None
        return da, db

DEFAULT_QWEN4_LORA_TARGETS: tuple[str, ...] = (
    "q_proj", "k_proj", "v_proj", "o_proj",
    "in_proj_qkv", "in_proj_z", "in_proj_a", "in_proj_b", "out_proj",
    "gate_proj", "up_proj", "down_proj",
    "key_proj", "value_proj",
)


@dataclass(frozen=True)
class Qwen4LoraConfig:
    rank: int = 16
    alpha: float = 32.0
    dropout: float = 0.0
    target_modules: tuple[str, ...] = DEFAULT_QWEN4_LORA_TARGETS
    freeze_base: bool = True

    @property
    def scale(self) -> float:
        return float(self.alpha) / float(self.rank)


class LinearLoRA(nn.Module):
    """0-ULP batch-invariant LoRA branch attached to a _WeightHolder linear weight."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        rank: int,
        alpha: float = 32.0,
        dropout: float = 0.0,
        *,
        device: torch.device | None = None,
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        super().__init__()
        assert rank > 0
        self.in_features, self.out_features, self.rank = int(in_features), int(out_features), int(rank)
        self.alpha, self.scale = float(alpha), float(alpha) / float(rank)
        self.dropout = float(dropout)
        self.merged = False
        self.lora_A = nn.Parameter(torch.empty((rank, in_features), device=device, dtype=dtype))
        self.lora_B = nn.Parameter(torch.zeros((out_features, rank), device=device, dtype=dtype))
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.merged:
            return x.new_zeros((*x.shape[:-1], self.out_features))
        x_2d = x.reshape(-1, self.in_features)
        if self.dropout > 0.0 and self.training:
            x_2d = F.dropout(x_2d, p=self.dropout, training=True)
        h = _BILoRAMM.apply(x_2d, self.lora_A.t())
        out = _BILoRAMM.apply(h, self.lora_B.t())
        if self.scale != 1.0:
            out = out * self.scale
        return out.view(*x.shape[:-1], self.out_features)

    @torch.no_grad()
    def merge_into(self, base_weight: torch.Tensor) -> None:
        if not self.merged:
            delta = (self.lora_B.float() @ self.lora_A.float()) * self.scale
            base_weight.add_(delta.to(base_weight.dtype))
            self.merged = True

    @torch.no_grad()
    def unmerge_from(self, base_weight: torch.Tensor) -> None:
        if self.merged:
            delta = (self.lora_B.float() @ self.lora_A.float()) * self.scale
            base_weight.sub_(delta.to(base_weight.dtype))
            self.merged = False


def apply_qwen4_lora(
    model: nn.Module,
    *,
    rank: int = 16,
    alpha: float = 32.0,
    dropout: float = 0.0,
    target_modules: Iterable[str] = DEFAULT_QWEN4_LORA_TARGETS,
    freeze_base: bool = True,
) -> dict[str, int]:
    """Attach 0-ULP LinearLoRA adapters to targeted _WeightHolder modules and optionally freeze base."""
    targets = set(target_modules)
    attached = 0
    for name, mod in model.named_modules():
        leaf = name.rsplit(".", 1)[-1]
        if leaf in targets and hasattr(mod, "weight") and mod.weight.ndim == 2 and hasattr(mod, "lora"):
            out_f, in_f = int(mod.weight.shape[0]), int(mod.weight.shape[1])
            mod.lora = LinearLoRA(
                in_f, out_f, rank, alpha=alpha, dropout=dropout,
                device=mod.weight.device, dtype=mod.weight.dtype,
            )
            attached += 1
    lora_numel = frozen_numel = 0
    for name, p in model.named_parameters():
        if ".lora.lora_" in name:
            p.requires_grad_(True)
            lora_numel += p.numel()
        elif freeze_base:
            p.requires_grad_(False)
            frozen_numel += p.numel()
    return {"attached_modules": attached, "lora_numel": lora_numel, "frozen_numel": frozen_numel}


def merge_qwen4_lora(model: nn.Module) -> int:
    n = 0
    for mod in model.modules():
        lora = getattr(mod, "lora", None)
        if isinstance(lora, LinearLoRA) and not lora.merged:
            lora.merge_into(mod.weight)
            n += 1
    return n


def unmerge_qwen4_lora(model: nn.Module) -> int:
    n = 0
    for mod in model.modules():
        lora = getattr(mod, "lora", None)
        if isinstance(lora, LinearLoRA) and lora.merged:
            lora.unmerge_from(mod.weight)
            n += 1
    return n


def export_qwen4_lora_state_dict(model: nn.Module, *, peft_prefix: str = "base_model.model.") -> dict[str, torch.Tensor]:
    """Export PEFT / vLLM-compatible LoRA adapter state dict (lora_A.weight / lora_B.weight)."""
    out: dict[str, torch.Tensor] = {}
    for name, mod in model.named_modules():
        lora = getattr(mod, "lora", None)
        if isinstance(lora, LinearLoRA):
            base = f"{peft_prefix}{name}"
            a = lora.lora_A.full_tensor() if hasattr(lora.lora_A, "full_tensor") else lora.lora_A
            b = lora.lora_B.full_tensor() if hasattr(lora.lora_B, "full_tensor") else lora.lora_B
            out[f"{base}.lora_A.weight"] = a.detach().cpu().contiguous()
            out[f"{base}.lora_B.weight"] = b.detach().cpu().contiguous()
    return out
