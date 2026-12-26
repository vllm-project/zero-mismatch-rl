# SPDX-License-Identifier: Apache-2.0
"""zm_bf16_dense: the BF16 dense route (target A), one module for rollout and trainer.

Stable API (version DENSE_ROUTE_VERSION; any change to the arithmetic bumps it):
  fold_weight(W_u8, Ws_u8, w_scale_rows) -> W_bf16 [N, K]
      MXFP8 weight (E4M3 codes + E8M0 per w_scale_rows x 32) folded to BF16, exact;
      raises ValueError if a scale is outside [3, 246] (fold would not be exact).
  quant_fold(x_bf16 [M, K]) -> BF16 [M, K]
      the BF16 value of dsv41_xvendor_C's MXFP8 quantization of x (bit-equal to
      fold(xv.mxfp8_quantize_raw_v2(x)), contract in run_bf16.py).
  dense_forward(x_bf16 [M, K], w_bf16 [N, K], out_dtype=bf16, small_max_m=None) -> [M, N]
      quant_fold then the pinned GEMM; DENSE_CFG for M > small_max_m, DENSE_CFG_SMALL
      ["s16x64k128"] for M <= small_max_m (bit-equal for every M: run_bf16.py contract),
      default small_max_m from $ZM_BF16_SMALL_MAX_M (64).
  DenseFn: torch.autograd.Function for the trainer: forward = dense_forward (the
      rollout's exact bits); backward in plain BF16 torch.mm (grads are not part of
      the bit contract).
Arithmetic: products of folded BF16 values (exact), FP32 accumulation in vLLM's
matmul_kernel_persistent, K in order, no split-K, one config per chip-independent
tile; same bits on gfx942 and gfx950 (measured: run_bf16 d3eb7ed8, 18/18 hashes).
"""
import os

import torch
import triton
import triton.language as tl

DENSE_ROUTE_VERSION = 1

# ----------------------------------------------------------------- folding (exact)
# E4M3 code -> FP32 value table (OCP; 0x7F/0xFF NaN). E8M0 byte -> 2^(s-127), with
# the INT8 route's convention 0 -> 2^-127 (FP32 subnormal) and 255 -> NaN.
def e4m3_table():
    t = torch.empty(256, dtype=torch.float64)
    for b in range(256):
        e, m = (b >> 3) & 15, b & 7
        if (b & 0x7F) == 0x7F:
            v = float("nan")
        elif e == 0:
            v = m * 2.0 ** -9
        else:
            v = (1 + m / 8) * 2.0 ** (e - 7)
        t[b] = -v if b & 0x80 else v
    return t


E4M3 = e4m3_table()


def e8m0(s):
    s = s.to(torch.float64)
    return torch.where(s == 255, torch.full_like(s, float("nan")), torch.exp2(s - 127))


def fold(codes, scales, rows_per_scale=1):
    """codes [R, K] uint8, scales [R/rows_per_scale, K/32] uint8 -> BF16 [R, K].
    Exact for scales in [3, 246] (checked by the caller for weights); computed in
    FP64 and rounded once to BF16, so it is the exact value whenever representable."""
    v = E4M3.to(codes.device)[codes.long()]
    s = e8m0(scales).repeat_interleave(32, dim=1).repeat_interleave(rows_per_scale, dim=0)[: codes.shape[0]]
    return (v * s).to(torch.bfloat16)


def check_weight_scales(ws, name):
    lo, hi = int(ws.min()), int(ws.max())
    if lo < 3 or hi > 246:
        raise ValueError(f"{name}: E8M0 weight scale range [{lo}, {hi}] outside [3, 246]: BF16 fold not exact")


# --------------------------------------------- fused MXFP8 quantize + fold (item 4)
# One kernel: x (BF16) -> the BF16 value of xvendor's MXFP8 quantization of x, i.e.
# fold(xv.mxfp8_quantize_raw_v2(x)) without the uint8 round trip. It mirrors
# k_mxfp8_quantize_raw_v2 (dsv41_xvendor_v2_kernels.cuh:623-650) step by step:
#   amax = max|x| over the 32-block, NaN-propagating (fmax_det); NaN -> scale 255,
#     every element NaN; amax == 0 -> scale 127 (all zeros);
#   ue8m0_from_amax: amax floored at 1e-30, r = amax * (1/448) (FP32 RN),
#     e = exponent(r) + (mantissa(r) != 0), inf -> 254, enc = clamp(e + 127, 0, 254),
#     inv_s = 2^(127 - enc) from bits (254 -> 2^-127 subnormal);
#   y = x * inv_s (FP32 RN); f32_to_e4m3_rn(y): |y| >= 448 or inf -> +-448;
#     |y| < 2^-6: RNE onto multiples of 2^-9; else RNE of the mantissa to 3 bits;
#     a zero result is +0;
#   value = e4m3(y) * 2^(enc - 127) (exact), cast to BF16 (exact for enc in [3, 246];
#     enc 254 with |y| = 448 overflows to inf, as the two-step fold does).
# The contract is bit equality with fold(xv.mxfp8_quantize_raw_v2(x)) on many inputs.
@triton.jit
def _quant_fold_kernel(X, Y, n_blocks, BLOCKS: tl.constexpr):
    pid = tl.program_id(0)
    rb = pid * BLOCKS + tl.arange(0, BLOCKS)
    offs = rb[:, None] * 32 + tl.arange(0, 32)[None, :]
    m = rb[:, None] < n_blocks
    x = tl.load(X + offs, mask=m, other=0.0).to(tl.float32)
    isnan = x != x
    ax = tl.abs(x)
    blk_nan = tl.max(isnan.to(tl.int32), axis=1) > 0
    amax = tl.max(tl.where(isnan, 0.0, ax), axis=1)
    amax_f = tl.maximum(amax, 1e-30)
    r = amax_f * (1.0 / 448.0)
    ru = r.to(tl.int32, bitcast=True)
    e = ((ru >> 23) & 0xFF) - 127 + ((ru & 0x7FFFFF) != 0).to(tl.int32)
    e = tl.where(ru == 0x7F800000, 254 - 127, e)
    enc = tl.minimum(tl.maximum(e + 127, 0), 254)
    enc = tl.where(amax == 0.0, 127, enc)
    inv_bits = tl.where(enc == 254, 0x00400000, (254 - enc) << 23)
    inv_s = inv_bits.to(tl.float32, bitcast=True)
    y = x * inv_s[:, None]
    yu = y.to(tl.int32, bitcast=True)
    neg = yu < 0
    a = yu & 0x7FFFFFFF
    ay = a.to(tl.float32, bitcast=True)
    # subnormal E4M3 (|y| < 2^-6): RNE of |y|*512 to an integer (exact via +2^23 trick)
    q = (ay * 512.0 + 8388608.0) - 8388608.0
    sub_val = q * (1.0 / 512.0)
    # normal: RNE of the FP32 mantissa to 3 bits
    nrm_bits = (a + 0x7FFFF + ((a >> 20) & 1)) & -1048576    # & 0xFFF00000
    nrm_val = nrm_bits.to(tl.float32, bitcast=True)
    e4 = (a >> 23) - 120
    mag = tl.where(e4 <= 0, sub_val, nrm_val)
    mag = tl.where(a >= 0x43E00000, 448.0, mag)             # >= 448 or inf: saturate
    mag = tl.where(a == 0, 0.0, mag)
    val = tl.where(neg, -mag, mag)
    val = tl.where(mag == 0.0, 0.0, val)                    # zero results are +0
    s_bits = tl.where(enc == 0, 0x00400000, enc << 23)
    S = s_bits.to(tl.float32, bitcast=True)
    out = val * S[:, None]
    out = tl.where(blk_nan[:, None], float("nan"), out)
    tl.store(Y + offs, out.to(tl.bfloat16), mask=m)


def quant_fold(x):
    """Fused option (a): BF16 x [M, K] -> BF16 of its MXFP8 value (xvendor rules)."""
    M, K = x.shape
    y = torch.empty_like(x)
    nb = M * (K // 32)
    BLOCKS = 64
    _quant_fold_kernel[(triton.cdiv(nb, BLOCKS),)](x.contiguous(), y, nb, BLOCKS=BLOCKS, num_warps=4)
    return y


# ------------------------------------------------------------------- dense GEMM
DENSE_CFG = {"BLOCK_SIZE_M": 64, "BLOCK_SIZE_N": 128, "BLOCK_SIZE_K": 64,
             "GROUP_SIZE_M": 8, "num_stages": 2, "num_warps": 4}   # one config, both chips


# small-M candidates (item 5): used for M <= 64 only if their bits equal DENSE_CFG's for every M
DENSE_CFG_SMALL = {
    "s16x32": {"BLOCK_SIZE_M": 16, "BLOCK_SIZE_N": 32, "BLOCK_SIZE_K": 64, "GROUP_SIZE_M": 8, "num_stages": 2, "num_warps": 4},
    "s16x16": {"BLOCK_SIZE_M": 16, "BLOCK_SIZE_N": 16, "BLOCK_SIZE_K": 64, "GROUP_SIZE_M": 8, "num_stages": 2, "num_warps": 2},
    "s16x64k128": {"BLOCK_SIZE_M": 16, "BLOCK_SIZE_N": 64, "BLOCK_SIZE_K": 128, "GROUP_SIZE_M": 8, "num_stages": 2, "num_warps": 4},
}



# --- vendored copy of vLLM v0.33.0 vllm/model_executor/determinism/batch_invariant.py:38-138
# (_compute_pid, matmul_kernel_persistent), text unchanged except the profiling-only
# launch_metadata argument. Used only when vLLM is not importable (trainer image);
# the rollout uses vLLM's own. Bits equal iff the Triton version is the same.
@triton.jit
def _compute_pid(tile_id, num_pid_in_group, num_pid_m, GROUP_SIZE_M):
    group_id = tile_id // num_pid_in_group
    first_pid_m = group_id * GROUP_SIZE_M
    group_size_m = min(num_pid_m - first_pid_m, GROUP_SIZE_M)
    pid_m = first_pid_m + (tile_id % group_size_m)
    pid_n = (tile_id % num_pid_in_group) // group_size_m
    return pid_m, pid_n


@triton.jit
def matmul_kernel_persistent(
    a_ptr,
    b_ptr,
    c_ptr,  #
    bias_ptr,
    M,
    N,
    K,  #
    stride_am,
    stride_ak,
    stride_bk,
    stride_bn,
    stride_cm,
    stride_cn,
    stride_bias,
    BLOCK_SIZE_M: tl.constexpr,  #
    BLOCK_SIZE_N: tl.constexpr,  #
    BLOCK_SIZE_K: tl.constexpr,  #
    GROUP_SIZE_M: tl.constexpr,  #
    NUM_SMS: tl.constexpr,  #
    A_LARGE: tl.constexpr,
    B_LARGE: tl.constexpr,
    C_LARGE: tl.constexpr,
    HAS_BIAS: tl.constexpr,
):
    start_pid = tl.program_id(axis=0)
    num_pid_m = tl.cdiv(M, BLOCK_SIZE_M)
    num_pid_n = tl.cdiv(N, BLOCK_SIZE_N)
    k_tiles = tl.cdiv(K, BLOCK_SIZE_K)
    num_tiles = num_pid_m * num_pid_n

    tile_id_c = start_pid - NUM_SMS

    offs_k_for_mask = tl.arange(0, BLOCK_SIZE_K)
    num_pid_in_group = GROUP_SIZE_M * num_pid_n

    for tile_id in tl.range(start_pid, num_tiles, NUM_SMS, flatten=True):
        pid_m, pid_n = _compute_pid(tile_id, num_pid_in_group, num_pid_m, GROUP_SIZE_M)
        start_m = pid_m * BLOCK_SIZE_M
        start_n = pid_n * BLOCK_SIZE_N
        offs_am = start_m + tl.arange(0, BLOCK_SIZE_M)
        offs_bn = start_n + tl.arange(0, BLOCK_SIZE_N)
        if A_LARGE:
            offs_am = offs_am.to(tl.int64)
        if B_LARGE:
            offs_bn = offs_bn.to(tl.int64)
        offs_am = tl.where(offs_am < M, offs_am, 0)
        offs_bn = tl.where(offs_bn < N, offs_bn, 0)
        offs_am = tl.max_contiguous(tl.multiple_of(offs_am, BLOCK_SIZE_M), BLOCK_SIZE_M)
        offs_bn = tl.max_contiguous(tl.multiple_of(offs_bn, BLOCK_SIZE_N), BLOCK_SIZE_N)

        accumulator = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)
        for ki in range(k_tiles):
            if A_LARGE or B_LARGE:
                offs_k = ki * BLOCK_SIZE_K + tl.arange(0, BLOCK_SIZE_K).to(tl.int64)
            else:
                offs_k = ki * BLOCK_SIZE_K + tl.arange(0, BLOCK_SIZE_K)
            a_ptrs = a_ptr + (
                offs_am[:, None] * stride_am + offs_k[None, :] * stride_ak
            )
            b_ptrs = b_ptr + (
                offs_k[:, None] * stride_bk + offs_bn[None, :] * stride_bn
            )

            a = tl.load(
                a_ptrs, mask=offs_k_for_mask[None, :] < K - ki * BLOCK_SIZE_K, other=0.0
            )
            b = tl.load(
                b_ptrs, mask=offs_k_for_mask[:, None] < K - ki * BLOCK_SIZE_K, other=0.0
            )
            accumulator = tl.dot(a, b, accumulator)

        tile_id_c += NUM_SMS
        pid_m, pid_n = _compute_pid(
            tile_id_c, num_pid_in_group, num_pid_m, GROUP_SIZE_M
        )
        offs_cm = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
        offs_cn = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
        if C_LARGE:
            offs_cm = offs_cm.to(tl.int64)
            offs_cn = offs_cn.to(tl.int64)
        c_ptrs = c_ptr + stride_cm * offs_cm[:, None] + stride_cn * offs_cn[None, :]
        c_mask = (offs_cm[:, None] < M) & (offs_cn[None, :] < N)
        if HAS_BIAS:
            bias_ptrs = bias_ptr + offs_cn * stride_bias
            bias = tl.load(bias_ptrs, mask=offs_cn < N, other=0.0).to(tl.float32)
            accumulator += bias
        c = accumulator.to(c_ptr.dtype.element_ty)
        tl.store(c_ptrs, c, mask=c_mask)



def _gemm_kernel():
    try:
        from vllm.model_executor.determinism.batch_invariant import matmul_kernel_persistent as k
        return k, "vllm"
    except Exception:  # noqa: BLE001
        return matmul_kernel_persistent, "vendored"


def _num_cus(dev_index):
    return torch.cuda.get_device_properties(dev_index).multi_processor_count

def bf16_gemm(a, w_kn, out_dtype=torch.bfloat16, cfg=None):
    """C = a @ w_kn with vLLM's matmul_kernel_persistent and the pinned config.
    a [M, K] bf16, w_kn [K, N] bf16 (a strided view of W [N, K] is fine)."""
    kern, _src = _gemm_kernel()
    M, K = a.shape
    N = w_kn.shape[1]
    cfg = cfg or DENSE_CFG
    c = torch.empty((M, N), device=a.device, dtype=out_dtype)
    nsm = _num_cus(a.device.index)
    grid = (min(nsm, triton.cdiv(M, cfg["BLOCK_SIZE_M"]) * triton.cdiv(N, cfg["BLOCK_SIZE_N"])),)
    kern[grid](
        a, w_kn, c, None, M, N, K,
        a.stride(0), a.stride(1), w_kn.stride(0), w_kn.stride(1), c.stride(0), c.stride(1), 1,
        NUM_SMS=nsm, A_LARGE=a.numel() > 2 ** 31, B_LARGE=w_kn.numel() > 2 ** 31,
        C_LARGE=c.numel() > 2 ** 31, HAS_BIAS=False, **cfg)
    return c




def fold_weight(W_u8, Ws_u8, w_scale_rows=32):
    """MXFP8 weight -> BF16 [N, K] (exact; raises outside [3, 246])."""
    check_weight_scales(Ws_u8, "weight")
    return fold(W_u8.view(torch.uint8), Ws_u8.view(torch.uint8), int(w_scale_rows)).contiguous()


def _small_max_m():
    return int(os.environ.get("ZM_BF16_SMALL_MAX_M", "64"))


def dense_forward(x, w_bf16, out_dtype=torch.bfloat16, small_max_m=None):
    """x [M, K] BF16, w_bf16 [N, K] BF16 (from fold_weight) -> [M, N]."""
    M = x.shape[0]
    a = quant_fold(x.contiguous())
    lim = _small_max_m() if small_max_m is None else small_max_m
    cfg = DENSE_CFG_SMALL["s16x64k128"] if M <= lim else DENSE_CFG
    return bf16_gemm(a, w_bf16.t(), out_dtype, cfg)


class DenseFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w_bf16):
        ctx.save_for_backward(x, w_bf16)
        return dense_forward(x, w_bf16)

    @staticmethod
    def backward(ctx, gy):
        x, w = ctx.saved_tensors
        gx = gy.to(w.dtype) @ w
        gw = gy.t().to(x.dtype) @ x
        return gx, gw
