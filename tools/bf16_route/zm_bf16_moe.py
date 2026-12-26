# SPDX-License-Identifier: Apache-2.0
"""zm_bf16_moe: the routed-expert GEMMs on pinned matmul_ogs (target A), one module for
rollout and trainer. MOE_ROUTE_VERSION = 1 (any change to the arithmetic bumps it).

It replaces ONLY dsv41_xvendor_C's moe_mxfp4_grouped_mm_raw_v2 (the gate_up and down
GEMMs). Everything around it stays on the INT8 route: router, gather/MXFP8 quantization
of the inputs (moe_gather_mxfp8_raw_v2, moe_silu_mul_clamped_mxfp8_raw_v2), and the
fixed-order combine xv.moe_finalize_bf16 / moe_ep_finalize_bf16 (top-k slots in order,
FP32 FMA, one BF16 rounding). vLLM's index_add_ combine is never used.

Stable API
  h = prepare(W_u8, Ws_u8)
      W_u8 [E, N, K/2] E2M1 bytes (low nibble = even k), Ws_u8 [E, N, K/32] E8M0 bytes,
      the INT8 route's layout (= the checkpoint's) -> handle with the matmul_ogs copy
      (vLLM's _swizzle_mxfp4, CDNA4 scale swizzle OFF on every chip: strided layout).
  refresh(h, W_u8, Ws_u8)       re-swizzle into the handle's existing storage (RL reload;
                                 captured graphs keep their pointers)
  y = moe_gemm(A_u8, As_u8, h, offsets, zero_unused=True)
      A_u8 [T, K] E4M3 codes and As_u8 [T, K/32] E8M0 of rows already sorted by expert,
      offsets [E+1] int32 -> y [T, N] BF16. The activation rows are folded to their exact
      BF16 values (same values as the INT8 route's input) and multiplied by the pinned
      matmul_ogs (block_m 32, block_n 64, block_k 256, split_k 1). Rows >= offsets[E]:
      zero if zero_unused, else unspecified (computed on padding as the last expert).
      No host sync (offsets stay on the GPU), so it can be captured in a graph.
  y = moe_gemm_bf16(A_bf16, h, offsets, zero_unused)   the same with BF16 rows (trainer).
Arithmetic: BF16 values (exact) x MXFP4 weight decoded to BF16 in matmul_ogs, FP32
accumulation, MFMA 16x16x32_bf16 on gfx950 (measured; gfx942 pending), batch invariant
(run_bf16 fb2f61aa: prefix/alone/shuffled, even/uneven routing, 0- and 1-row experts).
"""
import torch
import triton
import triton.language as tl

MOE_ROUTE_VERSION = 1
OGS_FLAGS = {"block_m": 32, "block_n": 64, "block_k": 256, "split_k": 1}
_READY = {"done": False}
STATS = {"handles": 0, "bytes": 0}


def _setup():
    """Import triton_kernels 3.8 + vLLM helpers once; pin flags; same scale layout on all chips."""
    if _READY["done"]:
        return _READY
    from vllm.utils.import_utils import get_triton_kernels_version
    ver = get_triton_kernels_version()
    if ver != "3.8":
        raise RuntimeError(f"zm_bf16_moe needs triton_kernels 3.8, found {ver}")
    import vllm.model_executor.layers.quantization.utils.mxfp4_utils as mu
    mu.should_use_cdna4_mx_scale_swizzle = lambda: False
    import vllm.model_executor.layers.fused_moe.experts.gpt_oss_triton_kernels_moe  # noqa: F401  (its import-time flags first)
    from triton_kernels.matmul import FlexCtx, PrecisionConfig, matmul
    from triton_kernels.matmul_details.opt_flags import update_opt_flags_constraints
    from triton_kernels.tensor import make_ragged_tensor_metadata
    update_opt_flags_constraints(dict(OGS_FLAGS))
    _READY.update(done=True, mu=mu, FlexCtx=FlexCtx, PrecisionConfig=PrecisionConfig, matmul=matmul,
                  ragged=make_ragged_tensor_metadata, update=update_opt_flags_constraints)
    return _READY


class Handle:
    __slots__ = ("w", "pc", "N", "K", "E", "_flex", "_scale")


def _tensor_bytes(x):
    t = getattr(x, "storage", None)
    data = getattr(t, "data", None) if t is not None else None
    if isinstance(data, torch.Tensor):
        return data.numel() * data.element_size()
    return x.numel() * x.element_size() if isinstance(x, torch.Tensor) else 0


def prepare(W_u8, Ws_u8):
    r = _setup()
    E, N, Kh = W_u8.shape
    w, flex, scale = r["mu"]._swizzle_mxfp4(W_u8.view(torch.uint8), Ws_u8.view(torch.uint8))
    h = Handle()
    h.w, h._flex, h._scale = w, flex, scale
    h.pc = r["PrecisionConfig"](**r["mu"].mx_scale_kwargs(scale), flex_ctx=r["FlexCtx"](rhs_data=flex))
    h.N, h.K, h.E = N, 2 * Kh, E
    STATS["handles"] += 1
    STATS["bytes"] += _tensor_bytes(w) + _tensor_bytes(scale)
    return h


def _data(x):
    t = getattr(x, "storage", None)
    d = getattr(t, "data", None) if t is not None else None
    return d if isinstance(d, torch.Tensor) else x


def refresh(h, W_u8, Ws_u8):
    """RL reload: new bytes into the existing swizzled storage (same pointers)."""
    r = _setup()
    w, _, scale = r["mu"]._swizzle_mxfp4(W_u8.view(torch.uint8), Ws_u8.view(torch.uint8))
    _data(h.w).copy_(_data(w))
    _data(h._scale).copy_(_data(scale))


@triton.jit
def _fold_rows_kernel(Q, S, Y, n_blocks, BLOCKS: tl.constexpr):
    """E4M3 code * 2^(s-127) -> BF16 (exact for s in [3, 246]; s 255 or a NaN code -> NaN;
    s 0 -> 2^-127, as dsv41_xvendor_C's decode_ue8m0)."""
    pid = tl.program_id(0)
    rb = pid * BLOCKS + tl.arange(0, BLOCKS)
    m = rb < n_blocks
    offs = rb[:, None] * 32 + tl.arange(0, 32)[None, :]
    c = tl.load(Q + offs, mask=m[:, None], other=0).to(tl.int32)
    s = tl.load(S + rb, mask=m, other=127).to(tl.int32)
    e = (c >> 3) & 15
    mm = c & 7
    sub = mm.to(tl.float32) * (1.0 / 512.0)                                 # e == 0: m * 2^-9
    nrm = ((e + 120) << 23 | (mm << 20)).to(tl.float32, bitcast=True)        # (1 + m/8) * 2^(e-7)
    v = tl.where(e == 0, sub, nrm)
    v = tl.where((c & 0x80) != 0, -v, v)
    v = tl.where((c & 0x7F) == 0x7F, float("nan"), v)
    sb = tl.where(s == 0, 0x00400000, s << 23)
    sc = tl.where(s == 255, float("nan"), sb.to(tl.float32, bitcast=True))
    tl.store(Y + offs, (v * sc[:, None]).to(tl.bfloat16), mask=m[:, None])


def fold_rows(A_u8, As_u8):
    T, K = A_u8.shape
    y = torch.empty((T, K), dtype=torch.bfloat16, device=A_u8.device)
    nb = T * (K // 32)
    if nb:
        _fold_rows_kernel[(triton.cdiv(nb, 64),)](A_u8.contiguous().view(torch.uint8),
                                                  As_u8.contiguous().view(torch.uint8), y, nb, BLOCKS=64, num_warps=4)
    return y


def moe_gemm_bf16(A_bf16, h, offsets, zero_unused=True):
    r = _setup()
    T = A_bf16.shape[0]
    off = offsets.to(torch.int32)
    col = (off[1:] - off[:-1]).clone()
    col[-1] += T - off[-1]                       # padding rows (>= offsets[E]) ride on the last expert
    ragged = r["ragged"](col, T)                 # T is a host int: no sync
    y = r["matmul"](A_bf16.contiguous(), h.w, None, ragged, None, None, None, h.pc)
    if zero_unused:
        rows = torch.arange(T, device=A_bf16.device)
        y = torch.where((rows < off[-1])[:, None], y, torch.zeros((), dtype=y.dtype, device=y.device))
    return y


def moe_gemm(A_u8, As_u8, h, offsets, zero_unused=True):
    return moe_gemm_bf16(fold_rows(A_u8, As_u8), h, offsets, zero_unused)
