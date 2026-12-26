# SPDX-License-Identifier: Apache-2.0
# Extension loader, 7+7+4 CSR weight container, CPU float64 RoPE/mHC builders,
# and optional per-layer SHA-256 activation trace recorder.
from __future__ import annotations

import hashlib
import importlib
import importlib.util
import json
import math
import os
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

_EXT_CACHE: Any | None = None
_ROPE_CACHE: dict[tuple[Any, ...], torch.Tensor] = {}
_TRACE_SINGLETON: TraceRecorder | None = None
_TRACE_INIT = False


def load_xvendor_ext() -> Any:
    """Load the compiled dsv41_xvendor_C PyTorch C++/CUDA/HIP extension."""
    global _EXT_CACHE
    if _EXT_CACHE is not None:
        return _EXT_CACHE

    so_path = os.environ.get("VLLM_XVENDOR_EXT_SO", "").strip()
    if so_path:
        if not os.path.isfile(so_path):
            raise FileNotFoundError(
                f"VLLM_XVENDOR_EXT_SO points to missing file: {so_path}"
            )
        spec = importlib.util.spec_from_file_location("dsv41_xvendor_C", so_path)
        if spec is None or spec.loader is None:
            raise RuntimeError(f"Failed to create module spec for {so_path}")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        _EXT_CACHE = mod
        return mod

    try:
        mod = importlib.import_module("dsv41_xvendor_C")
        _EXT_CACHE = mod
        return mod
    except ImportError as exc:
        raise ImportError(
            "Could not import dsv41_xvendor_C. Set VLLM_XVENDOR_EXT_SO to the "
            "compiled .so path or add its directory to PYTHONPATH."
        ) from exc


@dataclass
class XVendorDenseWeight:
    """Lossless V2.5 raw 1-byte E4M3 weight container (1.00x HBM, zero CSR pre-encode!)."""

    W_u8: torch.Tensor
    Ws: torch.Tensor
    w_scale_rows: int
    N: int
    K: int

    @classmethod
    def from_raw(
        cls,
        W: torch.Tensor,
        Ws: torch.Tensor,
        w_scale_rows: int = 32,
    ) -> XVendorDenseWeight:
        W_u8 = W.detach().contiguous().view(torch.uint8)
        Ws_u8 = Ws.detach().contiguous().view(torch.uint8)
        N, K = int(W_u8.shape[0]), int(W_u8.shape[1])
        return cls(
            W_u8=W_u8,
            Ws=Ws_u8,
            w_scale_rows=int(w_scale_rows),
            N=N,
            K=K,
        )

    def reencode_inplace(self, W: torch.Tensor, Ws: torch.Tensor) -> None:
        """Update raw MXFP8 weight + 32x32 UE8M0 scale in-place after an RL step (instant!)."""
        W_u8 = W.detach().to(device=self.W_u8.device).contiguous().view(torch.uint8)
        Ws_u8 = Ws.detach().to(device=self.W_u8.device).contiguous().view(torch.uint8)
        if self.w_scale_rows == 1 and int(Ws_u8.shape[0]) * 32 == self.N:
            Ws_u8 = Ws_u8.repeat_interleave(32, dim=0).contiguous()
        assert tuple(W_u8.shape) == (self.N, self.K), (
            f"Expected W shape {(self.N, self.K)}, got {tuple(W_u8.shape)}"
        )
        self.W_u8.copy_(W_u8)
        self.Ws.copy_(Ws_u8)

    def linear_bf16(self, X_bf16: torch.Tensor) -> torch.Tensor:
        xv = load_xvendor_ext()
        return xv.mxfp8_linear_bf16_raw_v2(
            X_bf16,
            self.W_u8,
            self.Ws,
            self.w_scale_rows,
        )


@dataclass
class XVendorGroupedDenseWeight:
    """Lossless V2.5 batched G-group raw 1-byte E4M3 weight (single-launch wo_a!)."""

    W_g_u8: torch.Tensor  # [G, gN, K] uint8
    Ws_g: torch.Tensor    # [G, gN_sc, K/32] uint8
    w_scale_rows: int
    G: int
    gN: int
    K: int

    @classmethod
    def from_raw(
        cls,
        W: torch.Tensor,
        Ws: torch.Tensor,
        n_groups: int = 8,
        w_scale_rows: int = 32,
    ) -> XVendorGroupedDenseWeight:
        W_u8 = W.detach().contiguous().view(torch.uint8)
        Ws_u8 = Ws.detach().contiguous().view(torch.uint8)
        N, K = int(W_u8.shape[0]), int(W_u8.shape[1])
        assert N % n_groups == 0 and int(Ws_u8.shape[0]) % n_groups == 0
        gN = N // n_groups
        gsN = int(Ws_u8.shape[0]) // n_groups
        W_g = W_u8.view(n_groups, gN, K).contiguous()
        Ws_g = Ws_u8.view(n_groups, gsN, K // 32).contiguous()
        return cls(
            W_g_u8=W_g,
            Ws_g=Ws_g,
            w_scale_rows=int(w_scale_rows),
            G=int(n_groups),
            gN=gN,
            K=K,
        )

    def reencode_inplace(self, W: torch.Tensor, Ws: torch.Tensor) -> None:
        W_u8 = W.detach().to(device=self.W_g_u8.device).contiguous().view(torch.uint8)
        Ws_u8 = Ws.detach().to(device=self.W_g_u8.device).contiguous().view(torch.uint8)
        if self.w_scale_rows == 1 and int(Ws_u8.shape[0]) * 32 == self.G * self.gN:
            Ws_u8 = Ws_u8.repeat_interleave(32, dim=0).contiguous()
        self.W_g_u8.copy_(W_u8.view(self.G, self.gN, self.K))
        self.Ws_g.copy_(Ws_u8.view(self.G, -1, self.K // 32))

    def linear_bf16_grouped(self, X_g_bf16: torch.Tensor) -> torch.Tensor:
        xv = load_xvendor_ext()
        return xv.mxfp8_linear_bf16_grouped_raw_v2(
            X_g_bf16,
            self.W_g_u8,
            self.Ws_g,
            self.w_scale_rows,
        )


def extract_mxfp8_weight_and_scale(
    mod: torch.nn.Module,
) -> tuple[torch.Tensor, torch.Tensor, int] | None:
    """Extract raw (W_u8, Ws_u8, w_scale_rows) from a loaded MXFP8 linear module."""
    W = getattr(mod, "weight", None)
    if W is None or W.ndim != 2:
        return None
    if W.dtype not in (torch.float8_e4m3fn, torch.uint8):
        return None

    Ws = getattr(mod, "weight_scale", None)
    if Ws is None:
        Ws = getattr(mod, "weight_scale_inv", None)
    if Ws is None or Ws.ndim != 2:
        return None
    if Ws.dtype not in (torch.float8_e8m0fnu, torch.uint8):
        return None

    N, K = int(W.shape[0]), int(W.shape[1])
    sN, sK = int(Ws.shape[0]), int(Ws.shape[1])
    if K % 32 != 0 or sK != K // 32:
        return None
    if sN == N // 32 and N % 32 == 0:
        w_scale_rows = 32
    elif sN == N:
        w_scale_rows = 1
    else:
        return None
    return W, Ws, w_scale_rows


def _yarn_find_correction_dim_f64(
    num_rotations: float,
    dim: int,
    base: float,
    max_position_embeddings: int,
) -> float:
    return (
        dim * math.log(max_position_embeddings / (num_rotations * 2.0 * math.pi))
    ) / (2.0 * math.log(base))


def _yarn_find_correction_range_f64(
    low_rot: float,
    high_rot: float,
    dim: int,
    base: float,
    max_position_embeddings: int,
) -> tuple[int, int]:
    low = math.floor(
        _yarn_find_correction_dim_f64(low_rot, dim, base, max_position_embeddings)
    )
    high = math.ceil(
        _yarn_find_correction_dim_f64(high_rot, dim, base, max_position_embeddings)
    )
    return max(low, 0), min(high, dim - 1)


def build_exact_dsv4_cos_sin_cache(
    rotary_emb: torch.nn.Module,
    device: torch.device,
) -> torch.Tensor:
    """Compute bit-identical DeepSeek-V4 cos_sin_cache on CPU in float64 -> float32.

    Eliminates CUDA vs ROCm libm/sinf/cosf ULP drift across all 1M positions.
    Cached by parameter tuple so the 40 layers compute only 2 tables total.
    """
    rotary_dim = int(getattr(rotary_emb, "rotary_dim", 64))
    base = float(getattr(rotary_emb, "base", 10000.0))
    scaling_factor = float(getattr(rotary_emb, "scaling_factor", 1.0))
    max_pos_orig = int(getattr(rotary_emb, "max_position_embeddings", 1048576))
    beta_fast = float(getattr(rotary_emb, "beta_fast", 32.0))
    beta_slow = float(getattr(rotary_emb, "beta_slow", 1.0))
    mscale = float(getattr(rotary_emb, "mscale", 1.0))

    existing = getattr(rotary_emb, "cos_sin_cache", None)
    if existing is not None and existing.ndim == 2:
        total_pos = int(existing.shape[0])
    else:
        total_pos = int(round(max_pos_orig * scaling_factor))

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
        if low == high:
            high_f = float(high) + 0.001
        else:
            high_f = float(high)
        linear = (np.arange(half_dim, dtype=np.float64) - float(low)) / (
            high_f - float(low)
        )
        ramp = np.clip(linear, 0.0, 1.0)
        inv_freq_mask = 1.0 - ramp
        inv_freq = (
            inv_freq_interp * (1.0 - inv_freq_mask) + inv_freq_extrap * inv_freq_mask
        )

    t = np.arange(total_pos, dtype=np.float64)
    freqs = np.outer(t, inv_freq)
    cos = (np.cos(freqs) * mscale).astype(np.float32)
    sin = (np.sin(freqs) * mscale).astype(np.float32)
    cache_np = np.concatenate([cos, sin], axis=-1)
    # Canonicalize -0.0 to +0.0
    cache_np[cache_np == 0.0] = 0.0
    cache_t = torch.from_numpy(cache_np).to(device=device, dtype=torch.float32)
    _ROPE_CACHE[key] = cache_t
    return cache_t


def build_exact_mhc_broadcast_weight(
    hc_attn_fn: torch.Tensor,
    hc_mult: int,
    hidden_size: int,
) -> torch.Tensor:
    """Compute Layer-0 hc_attn_fn_broadcast on CPU float64 -> float32."""
    w_cpu = hc_attn_fn.detach().cpu().to(torch.float64)
    bcast = w_cpu.view(-1, hc_mult, hidden_size).sum(dim=1).to(torch.float32)
    return bcast.to(device=hc_attn_fn.device).contiguous()


class TraceRecorder:
    """Optional per-layer activation SHA-256 recorder (VLLM_XVENDOR_TRACE_PATH)."""

    def __init__(self, path: str, max_steps: int = 8) -> None:
        self.base_path = path
        self.max_steps = max_steps
        self.step = 0
        self._cur: dict[str, Any] = {}
        self._dp_rank: int | None = None

    def _get_rank(self) -> int:
        if self._dp_rank is None:
            try:
                from vllm.distributed import get_dp_group

                self._dp_rank = int(get_dp_group().rank_in_group)
            except Exception:
                self._dp_rank = 0
        return self._dp_rank

    def start_step(self, num_tokens: int, positions: torch.Tensor) -> None:
        if self.step >= self.max_steps:
            self._cur = {}
            return
        pos_list = positions[: min(8, positions.numel())].detach().cpu().tolist()
        self._cur = {
            "step": self.step,
            "rank": self._get_rank(),
            "num_tokens": int(num_tokens),
            "pos_head": pos_list,
            "layers": {},
        }

    def record(self, name: str, tensor: torch.Tensor | None) -> None:
        if not self._cur or tensor is None:
            return
        t = tensor.detach().contiguous()
        raw = t.view(torch.uint8).cpu().numpy().tobytes()
        digest = hashlib.sha256(raw).hexdigest()
        f = t.float()
        self._cur["layers"][name] = {
            "sha256": digest,
            "shape": list(t.shape),
            "dtype": str(t.dtype),
            "nan": int(torch.isnan(f).sum().item()),
            "min": float(f.min().item()) if f.numel() > 0 else 0.0,
            "max": float(f.max().item()) if f.numel() > 0 else 0.0,
        }

    def end_step(self) -> None:
        if not self._cur:
            return
        rank = self._get_rank()
        out_path = f"{self.base_path}.rank{rank}.jsonl"
        os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
        with open(out_path, "a", encoding="utf-8", newline="\n") as f:
            f.write(json.dumps(self._cur) + "\n")
        self._cur = {}
        self.step += 1


def get_trace_recorder() -> TraceRecorder | None:
    global _TRACE_SINGLETON, _TRACE_INIT
    if _TRACE_INIT:
        return _TRACE_SINGLETON
    _TRACE_INIT = True
    path = os.environ.get("VLLM_XVENDOR_TRACE_PATH", "").strip()
    if not path:
        return None
    max_steps = int(os.environ.get("VLLM_XVENDOR_TRACE_STEPS", "8"))
    _TRACE_SINGLETON = TraceRecorder(path, max_steps=max_steps)
    return _TRACE_SINGLETON
