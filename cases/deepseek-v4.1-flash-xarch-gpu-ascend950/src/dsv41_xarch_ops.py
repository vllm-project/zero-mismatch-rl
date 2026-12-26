"""Canonical Cross-Architecture 0-Bit-Diff Operator Library for DeepSeek-V4.1-Flash-1017
(NVIDIA GPU sm_90 <-> Huawei Ascend Ascend 950DT).

Extends the proven 0-SFU / 0-div / 0-sqrt / Ozaki-I INT8->INT32 contract with:
  1. Bit-exact FP8 E4M3fn + UE8M0 block-[32,32] dequantization (0-ULP exact to BF16)
  2. Bit-exact FP4 E2M1fn (int8 packed x2) + UE8M0 block-[1,32] dequantization (0-ULP exact to BF16)
  3. Bit-exact FP8 E4M3fn / FP4 E2M1fn activation quant-dequant (pure IEEE-754 bit-ops, 0-SFU)
  4. Exact 0-SFU sqrt_pos_rn, sigmoid_rn, softplus_rn, silu_rn, rmsnorm, log_softmax
  5. Exact 0-SFU Hyper-Connections Sinkhorn (hc_mult=4, 20 iters)
  6. Exact 0-SFU Sparse Attention with attn_sink (Prefill == Decode, GPU == Ascend 950DT)
"""

from __future__ import annotations

import math
import torch
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# 1. Exact IEEE-754 0-SFU, 0-Div, 0-Sqrt Primitives
# ---------------------------------------------------------------------------

def canonicalize_zero_f32(x: torch.Tensor) -> torch.Tensor:
    return x + 0.0


def _ldexp_pow2_f32(exp_i32: torch.Tensor) -> torch.Tensor:
    """Exact 2^exp_i32 as float32 via exponent bits (Vector-Core fast on NPU: * 8388608)."""
    e = torch.clamp(exp_i32, min=-126, max=127)
    bits = (e + 127) * 8388608
    return bits.view(torch.float32)


def rcp_pos_rn(y: torch.Tensor) -> torch.Tensor:
    """0-SFU, 0-div reciprocal 1.0 / y for strictly positive FP32 y > 0."""
    bits = y.contiguous().view(torch.int32)
    exp_i = ((bits >> 23) & 0xFF) - 127
    m_bits = (bits & 0x007FFFFF) | 0x3F800000
    m = m_bits.view(torch.float32)  # [1.0, 2.0)

    r = 1.4117647409439087 - 0.47058823704719543 * m
    r = r * (2.0 - m * r)
    r = r * (2.0 - m * r)
    r = r * (2.0 - m * r)
    r = r * (2.0 - m * r)
    return r * _ldexp_pow2_f32(-exp_i)


def rsqrt_pos_rn(y: torch.Tensor) -> torch.Tensor:
    """0-SFU, 0-sqrt inverse square root 1.0 / sqrt(y) for strictly positive FP32 y > 0."""
    bits = y.contiguous().view(torch.int32)
    exp_i = ((bits >> 23) & 0xFF) - 127
    m_bits = (bits & 0x007FFFFF) | 0x3F800000
    m = m_bits.view(torch.float32)

    is_odd = (exp_i & 1) != 0
    m = torch.where(is_odd, m * 2.0, m)
    half_exp = (exp_i - is_odd.to(torch.int32)) >> 1

    r = (0x5F3759DF - (m.view(torch.int32) >> 1)).view(torch.float32)
    half_m = 0.5 * m
    for _ in range(5):
        r = r * (1.5 - half_m * (r * r))
    return r * _ldexp_pow2_f32(-half_exp)


def sqrt_pos_rn(y: torch.Tensor) -> torch.Tensor:
    """0-SFU, 0-sqrt square root sqrt(y) for FP32 y >= 0."""
    safe = torch.where(y > 0.0, y, torch.ones_like(y))
    res = safe * rsqrt_pos_rn(safe)
    return torch.where(y > 0.0, res, torch.zeros_like(y))


def exp2_rn(x: torch.Tensor) -> torch.Tensor:
    x = torch.clamp(x, min=-126.0, max=127.0)
    k_f = torch.floor(x + 0.5)
    f = x - k_f
    p = f * 1.535336188319500e-4
    p = p + 1.339887440266574e-3
    p = p * f
    p = p + 9.618384764526367e-3
    p = p * f
    p = p + 5.550410866482158e-2
    p = p * f
    p = p + 2.402265069591007e-1
    p = p * f
    p = p + 6.931471805599453e-1
    p = p * f
    p = p + 1.0
    return p * _ldexp_pow2_f32(k_f.to(torch.int32))


def exp_rn(x: torch.Tensor) -> torch.Tensor:
    x_clamped = torch.clamp(x, min=-87.0, max=88.0)
    return exp2_rn(x_clamped * 1.4426950408889634)


def log_rn(x: torch.Tensor) -> torch.Tensor:
    bits = x.contiguous().view(torch.int32)
    exp_i = ((bits >> 23) & 0xFF) - 127
    m_bits = (bits & 0x007FFFFF) | 0x3F800000
    m = m_bits.view(torch.float32)

    gt = m > 1.4142135623730951
    m = torch.where(gt, m * 0.5, m)
    exp_i = torch.where(gt, exp_i + 1, exp_i)

    t = (m - 1.0) * rcp_pos_rn(m + 1.0)
    t2 = t * t
    p = t2 * 0.1111111119389534
    p = p + 0.1428571492433548
    p = p * t2
    p = p + 0.20000000298023224
    p = p * t2
    p = p + 0.3333333432674408
    p = p * t2
    p = p + 1.0
    ln_m = (2.0 * t) * p
    return exp_i.to(torch.float32) * 0.6931471805599453 + ln_m


def sigmoid_rn(x: torch.Tensor) -> torch.Tensor:
    neg = x < 0.0
    x_safe = torch.where(neg, x, -x)
    e = exp_rn(x_safe)
    denom_inv = rcp_pos_rn(1.0 + e)
    return torch.where(neg, e * denom_inv, denom_inv)


def silu_rn(x: torch.Tensor) -> torch.Tensor:
    return x * sigmoid_rn(x)


def softplus_rn(x: torch.Tensor) -> torch.Tensor:
    """0-SFU softplus(x) = ln(1 + exp(x)) in FP32, overflow-safe."""
    # For x > 20, softplus(x) == x to FP32 precision; for x < -20, softplus(x) == exp(x)
    pos = x > 0.0
    abs_x = torch.where(pos, x, -x)
    # ln(1 + exp(-|x|)) + max(x, 0)
    e_neg = exp_rn(-abs_x)
    base = torch.where(abs_x > 20.0, torch.where(pos, x, e_neg), log_rn(1.0 + e_neg) + torch.where(pos, x, torch.zeros_like(x)))
    return base


# ---------------------------------------------------------------------------
# 2. Fixed-Order Pairwise Binary Tree Reductions
# ---------------------------------------------------------------------------

def tree_sum(x: torch.Tensor, dim: int = -1, keepdim: bool = False) -> torch.Tensor:
    if dim < 0:
        dim = x.ndim + dim
    orig_last = (dim == x.ndim - 1)
    y = x if orig_last else x.movedim(dim, -1)
    y = y.contiguous()
    while y.shape[-1] > 1:
        n = y.shape[-1]
        if n & 1:
            y = F.pad(y, (0, 1), value=0.0)
            n += 1
        y = y.view(*y.shape[:-1], n // 2, 2)
        y = y[..., 0] + y[..., 1]
    if not keepdim:
        y = y.squeeze(-1)
    elif not orig_last:
        y = y.movedim(-1, dim)
    return y


def tree_max(x: torch.Tensor, dim: int = -1, keepdim: bool = False) -> torch.Tensor:
    if dim < 0:
        dim = x.ndim + dim
    orig_last = (dim == x.ndim - 1)
    y = x if orig_last else x.movedim(dim, -1)
    y = y.contiguous()
    while y.shape[-1] > 1:
        n = y.shape[-1]
        if n & 1:
            y = torch.cat([y, y[..., -1:]], dim=-1)
            n += 1
        y = y.view(*y.shape[:-1], n // 2, 2)
        y = torch.maximum(y[..., 0], y[..., 1])
    if not keepdim:
        y = y.squeeze(-1)
    elif not orig_last:
        y = y.movedim(-1, dim)
    return y


def rmsnorm_xarch(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-20) -> torch.Tensor:
    orig_dtype = x.dtype
    xf = x.to(torch.float32)
    inv_d = 1.0 / float(xf.shape[-1])
    mean_sq = tree_sum(xf * xf, dim=-1, keepdim=True) * inv_d
    inv_rms = rsqrt_pos_rn(mean_sq + eps)
    # Match DeepSeek-V4.1 reference model.py: (self.weight * x).to(dtype) with weight in f32
    y = (weight.to(torch.float32) * (xf * inv_rms)).to(orig_dtype)
    return y


def log_softmax_xarch(logits_f32: torch.Tensor) -> torch.Tensor:
    m = tree_max(logits_f32, dim=-1, keepdim=True)
    shifted = logits_f32 - m
    exps = exp_rn(shifted)
    lse = log_rn(tree_sum(exps, dim=-1, keepdim=True))
    return shifted - lse


# ---------------------------------------------------------------------------
# 3. Exact INT8 -> INT32 Engine & Ozaki-I BF16 / NonNeg-FP32 GEMM
# ---------------------------------------------------------------------------

_NPU_SCALE_ONE_CACHE: dict[int, torch.Tensor] = {}


def int8_mm_exact(a_i8: torch.Tensor, b_i8_t: torch.Tensor) -> torch.Tensor:
    dev = a_i8.device
    m, k = a_i8.shape
    k2, n = b_i8_t.shape
    assert k == k2, f"K mismatch: {k} != {k2}"
    if dev.type == "cuda":
        m_pad = max(32, ((m + 7) // 8) * 8)
        k_pad = max(32, ((k + 31) // 32) * 32)
        n_pad = max(32, ((n + 7) // 8) * 8)
        a_p = a_i8
        b_p = b_i8_t
        if m_pad != m or k_pad != k:
            a_p = torch.zeros((m_pad, k_pad), dtype=torch.int8, device=dev)
            a_p[:m, :k] = a_i8
        if k_pad != k or n_pad != n:
            b_p = torch.zeros((k_pad, n_pad), dtype=torch.int8, device=dev)
            b_p[:k, :n] = b_i8_t
        b_p = b_p.t().contiguous().t()
        return torch._int_mm(a_p, b_p)[:m, :n]
    elif dev.type == "npu":
        import torch_npu
        dev_idx = 0 if dev.index is None else int(dev.index)
        scale_one = _NPU_SCALE_ONE_CACHE.get(dev_idx)
        if scale_one is None:
            scale_one = torch.ones(1, dtype=torch.float32, device=dev)
            _NPU_SCALE_ONE_CACHE[dev_idx] = scale_one
        a_c = a_i8.contiguous()
        max_n = 32768
        if n <= max_n:
            return torch_npu.npu_quant_matmul(
                a_c, b_i8_t.contiguous(), scale=scale_one, output_dtype=torch.int32
            )
        chunks = []
        for n0 in range(0, n, max_n):
            n1 = min(n, n0 + max_n)
            chunks.append(
                torch_npu.npu_quant_matmul(
                    a_c, b_i8_t[:, n0:n1].contiguous(), scale=scale_one, output_dtype=torch.int32
                )
            )
        return torch.cat(chunks, dim=-1)
    else:
        return (a_i8.to(torch.int64) @ b_i8_t.to(torch.int64)).to(torch.int32)


def _i32_to_f32_exact_parts(v_i32: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    lo = v_i32 & 0x7FFF
    return (v_i32 - lo).to(torch.float32), lo.to(torch.float32)


def _slice_bf16_ozaki3(x_bf16: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    max_abs_bf16 = x_bf16.abs().max(dim=-1, keepdim=True).values
    mu16 = max_abs_bf16.contiguous().view(torch.uint16).to(torch.int32)
    mexp = (mu16 >> 7) & 0xFF
    mfrac = mu16 & 0x7F
    e_max = torch.where(mexp > 0, mexp, (mfrac > 0).to(torch.int32))

    e_s = 147 - e_max
    e1 = torch.floor(e_s.to(torch.float32) * 0.5).to(torch.int32)
    e2 = e_s - e1
    s1_scale = _ldexp_pow2_f32(e1)
    s2_scale = _ldexp_pow2_f32(e2)

    xf = x_bf16.to(torch.float32)
    aligned_f = torch.floor((xf.abs() * s1_scale) * s2_scale)

    s0_f = torch.floor(aligned_f * 6.103515625e-05)
    rem1 = aligned_f - s0_f * 16384.0
    s1_f = torch.floor(rem1 * 0.0078125)
    s2_f = rem1 - s1_f * 128.0

    neg_mask = xf < 0.0
    s0 = torch.where(neg_mask, -s0_f, s0_f).to(torch.int8)
    s1 = torch.where(neg_mask, -s1_f, s1_f).to(torch.int8)
    s2 = torch.where(neg_mask, -s2_f, s2_f).to(torch.int8)
    return s0, s1, s2, e_max.squeeze(-1)


def _slice_f32_nonneg_ozaki3(p_f32: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    p_norm = torch.where(p_f32 >= 1.1754943508222875e-38, p_f32, torch.zeros_like(p_f32))
    max_p = p_norm.max(dim=-1, keepdim=True).values
    e_max = (max_p.contiguous().view(torch.int32) >> 23) & 0xFF

    e_s = 147 - e_max
    e1 = torch.floor(e_s.to(torch.float32) * 0.5).to(torch.int32)
    e2 = e_s - e1
    s1_scale = _ldexp_pow2_f32(e1)
    s2_scale = _ldexp_pow2_f32(e2)

    aligned_f = torch.floor((p_norm * s1_scale) * s2_scale)
    s0_f = torch.floor(aligned_f * 6.103515625e-05)
    rem1 = aligned_f - s0_f * 16384.0
    s1_f = torch.floor(rem1 * 0.0078125)
    s2_f = rem1 - s1_f * 128.0
    return s0_f.to(torch.int8), s1_f.to(torch.int8), s2_f.to(torch.int8), e_max.squeeze(-1)


# Optional CUDA Triton fast-path (zero-FMA IEEE-754 PTX, 100% bit-identical to PyTorch/NPU)
_HAS_CUDA_TRITON_OZAKI = False
if torch.cuda.is_available():
    try:
        import triton
        import triton.language as tl

        @triton.jit
        def _ptx_fadd_rn(a, b):
            return tl.inline_asm_elementwise(
                "add.rn.f32 $0, $1, $2;",
                "=f,f,f",
                [a, b],
                dtype=tl.float32,
                is_pure=True,
                pack=1,
            )

        @triton.jit
        def _ptx_fmul_rn(a, b):
            return tl.inline_asm_elementwise(
                "mul.rn.f32 $0, $1, $2;",
                "=f,f,f",
                [a, b],
                dtype=tl.float32,
                is_pure=True,
                pack=1,
            )

        @triton.jit
        def _ozaki3_slice_kernel(
            x_ptr, a_cat_ptr, ea_ptr,
            M, K,
            BLOCK_K: tl.constexpr,
        ):
            row = tl.program_id(0)
            e_max = tl.zeros((), dtype=tl.int32)
            for k0 in range(0, K, BLOCK_K):
                offs = k0 + tl.arange(0, BLOCK_K)
                mask = offs < K
                u16 = tl.load(x_ptr + row * K + offs, mask=mask, other=0).to(tl.int32)
                exp = (u16 >> 7) & 0xFF
                frac = u16 & 0x7F
                e = tl.where(exp > 0, exp, tl.where(frac > 0, 1, 0))
                e = tl.where(mask, e, 0)
                e_max = tl.maximum(e_max, tl.max(e, axis=0))
            tl.store(ea_ptr + row, e_max)

            for k0 in range(0, K, BLOCK_K):
                offs = k0 + tl.arange(0, BLOCK_K)
                mask = offs < K
                u16 = tl.load(x_ptr + row * K + offs, mask=mask, other=0).to(tl.int32)
                sign = (u16 >> 15) & 1
                exp = (u16 >> 7) & 0xFF
                frac = u16 & 0x7F
                is_norm = exp > 0
                e = tl.where(is_norm, exp, tl.where(frac > 0, 1, 0))
                m_u8 = tl.where(is_norm, 128 | frac, frac)
                d = e_max - e
                d_c = tl.minimum(tl.maximum(d, 0), 30)
                aligned = tl.where(d < 22, (m_u8 << 13) >> d_c, 0)
                s0_u = (aligned >> 14) & 0x7F
                s1_u = (aligned >> 7) & 0x7F
                s2_u = aligned & 0x7F
                neg = sign != 0
                s0 = tl.where(neg, -s0_u, s0_u).to(tl.int8)
                s1 = tl.where(neg, -s1_u, s1_u).to(tl.int8)
                s2 = tl.where(neg, -s2_u, s2_u).to(tl.int8)
                tl.store(a_cat_ptr + row * K + offs, s0, mask=mask)
                tl.store(a_cat_ptr + (M + row) * K + offs, s1, mask=mask)
                tl.store(a_cat_ptr + (2 * M + row) * K + offs, s2, mask=mask)

        @triton.jit
        def _ozaki3_reconstruct_kernel(
            c_ptr, ea_ptr, eb_ptr, out_ptr,
            M, N, stride_cm,
            OUT_BF16: tl.constexpr,
            BLOCK_N: tl.constexpr,
        ):
            row = tl.program_id(0)
            col_blk = tl.program_id(1)
            cols = col_blk * BLOCK_N + tl.arange(0, BLOCK_N)
            mask = cols < N

            ea = tl.load(ea_ptr + row)
            eb = tl.load(eb_ptr + cols, mask=mask, other=0)

            r0 = row * stride_cm
            r1 = (M + row) * stride_cm
            r2 = (2 * M + row) * stride_cm

            p0 = tl.load(c_ptr + r0 + cols, mask=mask, other=0)
            p1 = tl.load(c_ptr + r0 + N + cols, mask=mask, other=0) + tl.load(c_ptr + r1 + cols, mask=mask, other=0)
            p2 = (
                tl.load(c_ptr + r0 + 2 * N + cols, mask=mask, other=0)
                + tl.load(c_ptr + r1 + N + cols, mask=mask, other=0)
            ) + tl.load(c_ptr + r2 + cols, mask=mask, other=0)

            c32768 = tl.full((BLOCK_N,), 32768.0, dtype=tl.float32)
            inv128 = tl.full((BLOCK_N,), 0.0078125, dtype=tl.float32)
            inv16384 = tl.full((BLOCK_N,), 6.103515625e-05, dtype=tl.float32)
            zero_f = tl.zeros((BLOCK_N,), dtype=tl.float32)

            p0_lo = (p0 & 0x7FFF).to(tl.float32)
            p0_hi = _ptx_fmul_rn(((p0 - (p0 & 0x7FFF)) >> 15).to(tl.float32), c32768)
            p1_lo = (p1 & 0x7FFF).to(tl.float32)
            p1_hi = _ptx_fmul_rn(((p1 - (p1 & 0x7FFF)) >> 15).to(tl.float32), c32768)
            p2_lo = (p2 & 0x7FFF).to(tl.float32)
            p2_hi = _ptx_fmul_rn(((p2 - (p2 & 0x7FFF)) >> 15).to(tl.float32), c32768)

            acc = _ptx_fadd_rn(p0_hi, p0_lo)
            acc = _ptx_fadd_rn(acc, _ptx_fmul_rn(p1_hi, inv128))
            acc = _ptx_fadd_rn(acc, _ptx_fmul_rn(p1_lo, inv128))
            acc = _ptx_fadd_rn(acc, _ptx_fmul_rn(p2_hi, inv16384))
            acc = _ptx_fadd_rn(acc, _ptx_fmul_rn(p2_lo, inv16384))

            e_tot = ea + eb - 266
            e1 = e_tot >> 1
            e2 = e_tot - e1
            e1c = tl.minimum(tl.maximum(e1, -126), 127)
            e2c = tl.minimum(tl.maximum(e2, -126), 127)
            s1 = ((e1c + 127) << 23).to(tl.float32, bitcast=True)
            s2 = ((e2c + 127) << 23).to(tl.float32, bitcast=True)

            y = _ptx_fmul_rn(_ptx_fmul_rn(acc, s1), s2)
            y = _ptx_fadd_rn(y, zero_f)
            if OUT_BF16:
                tl.store(out_ptr + row * N + cols, y.to(tl.bfloat16), mask=mask)
            else:
                tl.store(out_ptr + row * N + cols, y, mask=mask)

        @triton.jit
        def _fp4_to_ozaki3_bcat_t_kernel(
            w_ptr, s_ptr, b_cat_t_ptr, eb_ptr,
            N, K, half_K, num_blocks_K,
            BLOCK_K: tl.constexpr,
        ):
            """Fused FP4-E2M1 + UE8M0 -> Ozaki-I 3-slice [3*N, K] int8 + [N] int32 eb (0 bit diff)."""
            row = tl.program_id(0)
            e_max = tl.zeros((), dtype=tl.int32)
            # Pass 1: find row e_max across K
            for k0 in range(0, K, BLOCK_K):
                offs = k0 + tl.arange(0, BLOCK_K)
                mask = offs < K
                byte_idx = offs >> 1
                is_hi = (offs & 1) != 0
                raw_b = tl.load(w_ptr + row * half_K + byte_idx, mask=mask, other=0).to(tl.int32)
                nib = tl.where(is_hi, (raw_b >> 4) & 0xF, raw_b & 0xF)
                mag = nib & 0x7
                s_b = tl.load(s_ptr + row * num_blocks_K + (offs >> 5), mask=mask, other=0).to(tl.int32)
                # Exact FP4 magnitude value in f32
                val_f = tl.where(
                    mag == 0, 0.0,
                    tl.where(mag == 1, 0.5,
                    tl.where(mag == 2, 1.0,
                    tl.where(mag == 3, 1.5,
                    tl.where(mag == 4, 2.0,
                    tl.where(mag == 5, 3.0,
                    tl.where(mag == 6, 4.0, 6.0))))))
                )
                scale_f = tl.where(s_b == 0, 0x00400000, s_b << 23).to(tl.float32, bitcast=True)
                bf = (val_f * scale_f).to(tl.bfloat16)
                u16 = bf.to(tl.uint16, bitcast=True).to(tl.int32)
                exp = (u16 >> 7) & 0xFF
                frac = u16 & 0x7F
                e = tl.where(exp > 0, exp, tl.where(frac > 0, 1, 0))
                e = tl.where(mask, e, 0)
                e_max = tl.maximum(e_max, tl.max(e, axis=0))
            tl.store(eb_ptr + row, e_max)

            # Pass 2: align & emit 3 signed int8 slices directly into row-major [3*N, K]
            for k0 in range(0, K, BLOCK_K):
                offs = k0 + tl.arange(0, BLOCK_K)
                mask = offs < K
                byte_idx = offs >> 1
                is_hi = (offs & 1) != 0
                raw_b = tl.load(w_ptr + row * half_K + byte_idx, mask=mask, other=0).to(tl.int32)
                nib = tl.where(is_hi, (raw_b >> 4) & 0xF, raw_b & 0xF)
                sign = (nib >> 3) & 1
                mag = nib & 0x7
                s_b = tl.load(s_ptr + row * num_blocks_K + (offs >> 5), mask=mask, other=0).to(tl.int32)
                val_f = tl.where(
                    mag == 0, 0.0,
                    tl.where(mag == 1, 0.5,
                    tl.where(mag == 2, 1.0,
                    tl.where(mag == 3, 1.5,
                    tl.where(mag == 4, 2.0,
                    tl.where(mag == 5, 3.0,
                    tl.where(mag == 6, 4.0, 6.0))))))
                )
                scale_f = tl.where(s_b == 0, 0x00400000, s_b << 23).to(tl.float32, bitcast=True)
                bf = (val_f * scale_f).to(tl.bfloat16)
                u16 = bf.to(tl.uint16, bitcast=True).to(tl.int32)
                exp = (u16 >> 7) & 0xFF
                frac = u16 & 0x7F
                is_norm = exp > 0
                e = tl.where(is_norm, exp, tl.where(frac > 0, 1, 0))
                m_u8 = tl.where(is_norm, 128 | frac, frac)
                d = e_max - e
                d_c = tl.minimum(tl.maximum(d, 0), 30)
                aligned = tl.where(d < 22, (m_u8 << 13) >> d_c, 0)
                s0_u = (aligned >> 14) & 0x7F
                s1_u = (aligned >> 7) & 0x7F
                s2_u = aligned & 0x7F
                neg = sign != 0
                s0 = tl.where(neg, -s0_u, s0_u).to(tl.int8)
                s1 = tl.where(neg, -s1_u, s1_u).to(tl.int8)
                s2 = tl.where(neg, -s2_u, s2_u).to(tl.int8)
                tl.store(b_cat_t_ptr + row * K + offs, s0, mask=mask)
                tl.store(b_cat_t_ptr + (N + row) * K + offs, s1, mask=mask)
                tl.store(b_cat_t_ptr + (2 * N + row) * K + offs, s2, mask=mask)

        def _cuda_triton_pack_fp4_ozaki3(
            w_u8: torch.Tensor, s_u8: torch.Tensor
        ) -> tuple[torch.Tensor, torch.Tensor]:
            with torch.cuda.device(w_u8.device):
                n, half_k = w_u8.shape
                k = half_k * 2
                num_blocks_k = s_u8.shape[1]
                b_cat_t = torch.empty((3 * n, k), dtype=torch.int8, device=w_u8.device)
                eb = torch.empty((n,), dtype=torch.int32, device=w_u8.device)
                block_k = 1024 if k >= 1024 else 256
                _fp4_to_ozaki3_bcat_t_kernel[(n,)](
                    w_u8.contiguous(), s_u8.contiguous(), b_cat_t, eb,
                    n, k, half_k, num_blocks_k, BLOCK_K=block_k,
                )
                return b_cat_t.t(), eb

        def _cuda_triton_slice_bf16_ozaki3(ac: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            with torch.cuda.device(ac.device):
                m, k = ac.shape
                a_cat = torch.empty((3 * m, k), dtype=torch.int8, device=ac.device)
                ea = torch.empty((m,), dtype=torch.int32, device=ac.device)
                block_k = 1024 if k >= 1024 else (256 if k >= 256 else 128)
                _ozaki3_slice_kernel[(m,)](ac.view(torch.uint16), a_cat, ea, m, k, BLOCK_K=block_k)
                return a_cat, ea

        def _cuda_triton_reconstruct_ozaki3(
            c_cat: torch.Tensor, ea: torch.Tensor, eb: torch.Tensor, m: int, n: int, out_bf16: bool
        ) -> torch.Tensor:
            with torch.cuda.device(c_cat.device):
                out = torch.empty((m, n), dtype=(torch.bfloat16 if out_bf16 else torch.float32), device=c_cat.device)
                block_n = 256
                grid = (m, (n + block_n - 1) // block_n)
                _ozaki3_reconstruct_kernel[grid](
                    c_cat, ea, eb, out, m, n, c_cat.stride(0), OUT_BF16=out_bf16, BLOCK_N=block_n
                )
                return out

        _HAS_CUDA_TRITON_OZAKI = True
    except Exception:
        _HAS_CUDA_TRITON_OZAKI = False


def _slice_bf16_to_cat(ac: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    if ac.device.type == "cuda" and _HAS_CUDA_TRITON_OZAKI:
        return _cuda_triton_slice_bf16_ozaki3(ac)
    a0, a1, a2, ea = _slice_bf16_ozaki3(ac)
    return torch.cat([a0, a1, a2], dim=0).contiguous(), ea


def ozaki_pack_weight(w_bf16: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    w_c = w_bf16.contiguous()
    if w_c.device.type == "cuda" and _HAS_CUDA_TRITON_OZAKI:
        w_cat, eb = _cuda_triton_slice_bf16_ozaki3(w_c)  # [3*N, K] contiguous
        # Transpose view [K, 3*N] has contiguous .t() -> zero copy inside int8_mm_exact!
        return w_cat.t(), eb.contiguous()
    b0, b1, b2, eb = _slice_bf16_ozaki3(w_c)
    b_cat = torch.cat([b0.transpose(0, 1), b1.transpose(0, 1), b2.transpose(0, 1)], dim=1).contiguous()
    return b_cat, eb.contiguous()


def ozaki_pack_weight_chunked(
    w_bf16: torch.Tensor, max_n_chunk: int = 16384
) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """Pre-pack static BF16 weight [N, K] into Ozaki-I int8 chunks (0 bit diff vs ozaki_matmul_bf16)."""
    n_total = w_bf16.shape[0]
    chunks: list[tuple[torch.Tensor, torch.Tensor]] = []
    for n0 in range(0, n_total, max_n_chunk):
        n1 = min(n_total, n0 + max_n_chunk)
        chunks.append(ozaki_pack_weight(w_bf16[n0:n1].contiguous()))
    return chunks


def _reconstruct_ozaki3(
    c_cat: torch.Tensor,
    ea: torch.Tensor,
    eb: torch.Tensor,
    m: int,
    n: int,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    if c_cat.device.type == "cuda" and _HAS_CUDA_TRITON_OZAKI:
        return _cuda_triton_reconstruct_ozaki3(c_cat, ea, eb, m, n, out_dtype == torch.bfloat16)

    inv128 = 0.0078125
    inv16384 = 6.103515625e-05

    p0 = c_cat[0:m, 0:n]
    p1 = c_cat[0:m, n : 2 * n] + c_cat[m : 2 * m, 0:n]
    p2 = (c_cat[0:m, 2 * n : 3 * n] + c_cat[m : 2 * m, n : 2 * n]) + c_cat[2 * m : 3 * m, 0:n]

    p0_hi, p0_lo = _i32_to_f32_exact_parts(p0)
    p1_hi, p1_lo = _i32_to_f32_exact_parts(p1)
    p2_hi, p2_lo = _i32_to_f32_exact_parts(p2)

    acc = p0_hi + p0_lo
    acc = acc + (p1_hi * inv128)
    acc = acc + (p1_lo * inv128)
    acc = acc + (p2_hi * inv16384)
    acc = acc + (p2_lo * inv16384)

    e_tot = ea[:, None] + eb[None, :] - 266
    e1 = torch.floor(e_tot.to(torch.float32) * 0.5).to(torch.int32)
    e2 = e_tot - e1
    y = (acc * _ldexp_pow2_f32(e1)) * _ldexp_pow2_f32(e2)
    y = canonicalize_zero_f32(y)
    if out_dtype == torch.bfloat16:
        y = y.to(torch.bfloat16)
    return y


def ozaki_matmul_packed(
    a_bf16: torch.Tensor,
    packed_chunks: list[tuple[torch.Tensor, torch.Tensor]],
    out_dtype: torch.dtype = torch.bfloat16,
    max_m_chunk: int = 2048,
) -> torch.Tensor:
    """Bit-exact Ozaki-I GEMM using pre-packed weight chunks (slices activations once per M-chunk)."""
    orig_shape = a_bf16.shape[:-1]
    k = a_bf16.shape[-1]
    n_total = sum(eb.shape[0] for _, eb in packed_chunks)
    a2d = a_bf16.reshape(-1, k)
    m_total = a2d.shape[0]
    if m_total == 0:
        return torch.empty((*orig_shape, n_total), dtype=out_dtype, device=a_bf16.device)

    out_m_chunks = []
    for m0 in range(0, m_total, max_m_chunk):
        m1 = min(m_total, m0 + max_m_chunk)
        ac = a2d[m0:m1].contiguous()
        m = ac.shape[0]
        a_cat, ea = _slice_bf16_to_cat(ac)
        if len(packed_chunks) == 1:
            b_cat, eb = packed_chunks[0]
            c_cat = int8_mm_exact(a_cat, b_cat)
            out_m_chunks.append(_reconstruct_ozaki3(c_cat, ea, eb, m, eb.shape[0], out_dtype))
        else:
            n_parts = []
            for b_cat, eb in packed_chunks:
                c_cat = int8_mm_exact(a_cat, b_cat)
                n_parts.append(_reconstruct_ozaki3(c_cat, ea, eb, m, eb.shape[0], out_dtype))
            out_m_chunks.append(torch.cat(n_parts, dim=-1))

    out = out_m_chunks[0] if len(out_m_chunks) == 1 else torch.cat(out_m_chunks, dim=0)
    return out.reshape(*orig_shape, n_total)


def ozaki_matmul_bf16(
    a_bf16: torch.Tensor,
    b_bf16: torch.Tensor,
    out_dtype: torch.dtype = torch.bfloat16,
    max_m_chunk: int = 2048,
    max_n_chunk: int = 16384,
) -> torch.Tensor:
    """Bit-exact a_bf16 [..., K] @ b_bf16 [N, K]^T via Ozaki-I INT8->INT32."""
    orig_shape = a_bf16.shape[:-1]
    k = a_bf16.shape[-1]
    n_total = b_bf16.shape[0]
    a2d = a_bf16.reshape(-1, k)
    m_total = a2d.shape[0]
    if m_total == 0:
        return torch.empty((*orig_shape, n_total), dtype=out_dtype, device=a_bf16.device)

    out_n_chunks = []
    for n0 in range(0, n_total, max_n_chunk):
        n1 = min(n_total, n0 + max_n_chunk)
        b_cat, eb = ozaki_pack_weight(b_bf16[n0:n1].contiguous())
        n = n1 - n0
        out_m_chunks = []
        for m0 in range(0, m_total, max_m_chunk):
            m1 = min(m_total, m0 + max_m_chunk)
            ac = a2d[m0:m1].contiguous()
            m = ac.shape[0]
            a_cat, ea = _slice_bf16_to_cat(ac)
            c_cat = int8_mm_exact(a_cat, b_cat)
            out_m_chunks.append(_reconstruct_ozaki3(c_cat, ea, eb, m, n, out_dtype))
        out_n_chunks.append(out_m_chunks[0] if len(out_m_chunks) == 1 else torch.cat(out_m_chunks, dim=0))

    out = out_n_chunks[0] if len(out_n_chunks) == 1 else torch.cat(out_n_chunks, dim=-1)
    return out.reshape(*orig_shape, n_total)


def ozaki_matmul_f32_nonneg(p_f32: torch.Tensor, v_bf16: torch.Tensor) -> torch.Tensor:
    """Bit-exact non-negative FP32 [M, K] @ v_bf16 [N, K]^T -> FP32 [M, N]."""
    m, k = p_f32.shape
    n = v_bf16.shape[0]
    if m == 0:
        return torch.empty((0, n), dtype=torch.float32, device=p_f32.device)
    b_cat, eb = ozaki_pack_weight(v_bf16.contiguous())
    a0, a1, a2, ea = _slice_f32_nonneg_ozaki3(p_f32.contiguous())
    a_cat = torch.cat([a0, a1, a2], dim=0).contiguous()
    c_cat = int8_mm_exact(a_cat, b_cat)
    return _reconstruct_ozaki3(c_cat, ea, eb, m, n, torch.float32)


def exact_linear_f32_tree(x_f32: torch.Tensor, w_f32: torch.Tensor, chunk_m: int = 32) -> torch.Tensor:
    """Bit-exact full-FP32 linear x_f32 [..., K] @ w_f32 [N, K]^T via tree_sum.

    Used for small-N FP32 projections like hc_attn_fn / hc_ffn_fn (N=24, K=20480).
    """
    orig = x_f32.shape[:-1]
    k = x_f32.shape[-1]
    n = w_f32.shape[0]
    x2 = x_f32.reshape(-1, k)
    outs = []
    for m0 in range(0, x2.shape[0], chunk_m):
        m1 = min(x2.shape[0], m0 + chunk_m)
        prod = x2[m0:m1, None, :] * w_f32[None, :, :]  # [cm, N, K]
        outs.append(tree_sum(prod, dim=-1))
    return torch.cat(outs, dim=0).reshape(*orig, n)


# ---------------------------------------------------------------------------
# 4. Exact Packed FP4/FP8 FP8 E4M3fn / FP4 E2M1fn / UE8M0 Quant & Dequant Primitives
# ---------------------------------------------------------------------------

def _build_fp8_e4m3fn_lut_cpu() -> torch.Tensor:
    vals = []
    for b in range(256):
        s = -1.0 if (b & 0x80) else 1.0
        e = (b >> 3) & 0xF
        m = b & 0x7
        if e == 0:
            v = s * (m / 8.0) * (2.0 ** -6)
        elif e == 15 and m == 7:
            v = float("nan")
        else:
            v = s * (1.0 + m / 8.0) * (2.0 ** (e - 7))
        vals.append(v)
    return torch.tensor(vals, dtype=torch.float32)


def _build_e8m0_lut_cpu() -> torch.Tensor:
    vals = []
    for e in range(256):
        if e == 255:
            vals.append(float("nan"))
        else:
            vals.append(float(2.0 ** (e - 127)))
    return torch.tensor(vals, dtype=torch.float32)


def _build_fp4_e2m1_lut_cpu() -> torch.Tensor:
    return torch.tensor(
        [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
        dtype=torch.float32,
    )


_LUT_CACHE: dict[tuple[str, int], tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}


def get_quant_luts(device: torch.device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    key = (device.type, -1 if device.index is None else int(device.index))
    cached = _LUT_CACHE.get(key)
    if cached is None:
        cached = (
            _build_fp8_e4m3fn_lut_cpu().to(device),
            _build_e8m0_lut_cpu().to(device),
            _build_fp4_e2m1_lut_cpu().to(device),
        )
        _LUT_CACHE[key] = cached
    return cached


def dequant_fp8_e4m3_ue8m0_to_bf16(
    w_u8: torch.Tensor,
    s_u8: torch.Tensor,
    block_size: int = 32,
) -> torch.Tensor:
    """0-ULP exact dequant of FP8 E4M3fn [N, K] (stored as uint8) with UE8M0 [N//B, K//B] scale -> BF16."""
    fp8_lut, e8m0_lut, _ = get_quant_luts(w_u8.device)
    n, k = w_u8.shape
    bn, bk = s_u8.shape
    assert bn * block_size == n and bk * block_size == k, (w_u8.shape, s_u8.shape, block_size)
    w_f32 = fp8_lut[w_u8.to(torch.int32)]  # [N, K]
    s_f32 = e8m0_lut[s_u8.to(torch.int32)]  # [bn, bk]
    w_f32 = w_f32.view(bn, block_size, bk, block_size) * s_f32[:, None, :, None]
    return w_f32.reshape(n, k).to(torch.bfloat16)


def dequant_fp4_e2m1_ue8m0_to_bf16(
    w_u8: torch.Tensor,
    s_u8: torch.Tensor,
    block_size: int = 32,
) -> torch.Tensor:
    """0-ULP exact dequant of packed FP4 E2M1fn [N, K//2] (uint8) with UE8M0 [N, K//32] scale -> BF16."""
    _, e8m0_lut, fp4_lut = get_quant_luts(w_u8.device)
    n, half_k = w_u8.shape
    k = half_k * 2
    assert s_u8.shape == (n, k // block_size), (w_u8.shape, s_u8.shape)
    wu = w_u8.to(torch.int32)
    low = wu & 0x0F
    high = (wu >> 4) & 0x0F
    # Pack [N, K//2, 2] -> [N, K]
    vals = torch.stack([fp4_lut[low], fp4_lut[high]], dim=-1).reshape(n, k // block_size, block_size)
    scales = e8m0_lut[s_u8.to(torch.int32)].unsqueeze(-1)  # [N, K//32, 1]
    return (vals * scales).reshape(n, k).to(torch.bfloat16)


def _fast_log2_ceil_xarch(x_pos: torch.Tensor) -> torch.Tensor:
    """Exact ceil(log2(x)) for strictly positive normal FP32 x via int32 bit-ops (matches kernel.py)."""
    bits = x_pos.contiguous().view(torch.int32)
    exp_x = (bits >> 23) & 0xFF
    man = bits & 0x007FFFFF
    return (exp_x - 127) + (man != 0).to(torch.int32)


def round_to_fp8_e4m3fn_xarch(v_f32: torch.Tensor) -> torch.Tensor:
    """0-SFU, 100% bit-exact IEEE-754 RNE rounding of FP32 tensor (in [-448, 448]) to FP8 E4M3fn values (as FP32).

    Matches float8_e4m3fn (bias=7, 3 mantissa bits, subnormals with step 2^-9, max 448.0).
    """
    v = torch.clamp(v_f32, min=-448.0, max=448.0)
    sign_neg = v < 0.0
    av = v.abs()

    # Subnormal regime: av < 2^-6 = 0.015625 -> quantize to multiples of 2^-9 = 1/512 with RNE!
    # Wait: if av >= 0.015625 - 0.0009765625 (midpoint to 2^-6), it rounds up to 2^-6 (normal).
    # For RNE to multiples of 2^-9: scaled = av * 512.0 in [0, 8.0]; RNE integer = round_rne(scaled) * (1/512)
    sub_scaled = av * 512.0
    sub_fl = torch.floor(sub_scaled)
    sub_frac = sub_scaled - sub_fl
    sub_odd = (sub_fl.to(torch.int32) & 1) != 0
    sub_up = (sub_frac > 0.5) | ((sub_frac == 0.5) & sub_odd)
    sub_q = (sub_fl + sub_up.to(torch.float32)) * 0.001953125  # * 2^-9 exact

    # Normal regime: av >= 2^-6 -> FP32 has 23 mantissa bits, FP8 E4M3 has 3 mantissa bits -> drop bottom 20 bits with RNE!
    # Round bit = bit 19 (0x80000), sticky = bits 18..0 (0x7FFFF), lsb = bit 20 (0x100000)
    # Standard RNE trick: add (0x7FFFF + ((bits >> 20) & 1)), then mask & ~0xFFFFF!
    safe_av = torch.where(av >= 0.015625, av, torch.full_like(av, 1.0))
    bits = safe_av.contiguous().view(torch.int32)
    lsb = (bits >> 20) & 1
    rounded_bits = (bits + 0x7FFFF + lsb) & (-1048576)  # ~0xFFFFF == -1048576
    norm_q = torch.clamp(rounded_bits.view(torch.float32), max=448.0)

    q_abs = torch.where(av < 0.015625, sub_q, norm_q)
    return canonicalize_zero_f32(torch.where(sign_neg, -q_abs, q_abs))


def round_to_fp4_e2m1_xarch(v_f32: torch.Tensor) -> torch.Tensor:
    """0-SFU, 100% bit-exact IEEE-754 RNE rounding of FP32 tensor to FP4 E2M1 values (as FP32).

    Representable magnitudes: {0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0}.
    Midpoints with ties-to-even:
      0.25 -> 0.0 (even, code 0)    0.75 -> 1.0 (even, code 2)
      1.25 -> 1.0 (even, code 2)    1.75 -> 2.0 (even, code 4)
      2.50 -> 2.0 (even, code 4)    3.50 -> 4.0 (even, code 6)
      5.00 -> 4.0 (even, code 6)
    """
    sign_neg = v_f32 < 0.0
    av = v_f32.abs()
    q = torch.zeros_like(av)
    q = torch.where(av > 0.25, torch.full_like(av, 0.5), q)
    q = torch.where(av >= 0.75, torch.full_like(av, 1.0), q)
    q = torch.where(av > 1.25, torch.full_like(av, 1.5), q)
    q = torch.where(av >= 1.75, torch.full_like(av, 2.0), q)
    q = torch.where(av > 2.50, torch.full_like(av, 3.0), q)
    q = torch.where(av >= 3.50, torch.full_like(av, 4.0), q)
    q = torch.where(av > 5.00, torch.full_like(av, 6.0), q)
    return canonicalize_zero_f32(torch.where(sign_neg, -q, q))


def act_quant_fp8_ue8m0_xarch(x_bf16: torch.Tensor, block_size: int = 32) -> torch.Tensor:
    """Exact Packed FP4/FP8 block-32 FP8-E4M3fn + UE8M0 activation quant+dequant -> BF16 (matches kernel.py act_quant)."""
    orig = x_bf16.shape
    n = orig[-1]
    assert n % block_size == 0
    xf = x_bf16.to(torch.float32).reshape(-1, n // block_size, block_size)
    amax = xf.abs().amax(dim=-1, keepdim=True)
    amax = torch.clamp(amax, min=1e-4)
    # 1.0 / 448.0 as exact FP32 literal matching TileLang fp8_max_inv = 1 / 448.0
    e = _fast_log2_ceil_xarch(amax * 0.002232142857142857)
    inv_s = _ldexp_pow2_f32(-e)
    s = _ldexp_pow2_f32(e)
    q = round_to_fp8_e4m3fn_xarch(torch.clamp(xf * inv_s, min=-448.0, max=448.0))
    return (q * s).reshape(orig).to(torch.bfloat16)


def fp4_act_quant_xarch(
    x_bf16: torch.Tensor,
    block_size: int = 32,
    scale_fmt: str = "e8m0",
) -> torch.Tensor:
    """Exact Packed FP4/FP8 FP4-E2M1 activation quant+dequant -> BF16 (matches kernel.py fp4_act_quant)."""
    orig = x_bf16.shape
    n = orig[-1]
    assert n % block_size == 0
    xf = x_bf16.to(torch.float32).reshape(-1, n // block_size, block_size)
    amax = xf.abs().amax(dim=-1, keepdim=True)
    if scale_fmt == "e8m0":
        amax = torch.clamp(amax, min=6.0 * (2.0 ** -126))
        e = _fast_log2_ceil_xarch(amax * 0.1666666716337204)  # float32(1.0 / 6.0)
        inv_s = _ldexp_pow2_f32(-e)
        s = _ldexp_pow2_f32(e)
        q = round_to_fp4_e2m1_xarch(torch.clamp(xf * inv_s, min=-6.0, max=6.0))
        return (q * s).reshape(orig).to(torch.bfloat16)
    elif scale_fmt == "e4m3":
        amax = torch.clamp(amax, min=6.0 * (2.0 ** -9))
        s = round_to_fp8_e4m3fn_xarch(amax * 0.1666666716337204)
        inv_s = rcp_pos_rn(s)
        q = round_to_fp4_e2m1_xarch(torch.clamp(xf * inv_s, min=-6.0, max=6.0))
        return (q * s).reshape(orig).to(torch.bfloat16)
    else:
        raise ValueError(f"Unsupported scale_fmt: {scale_fmt}")


def linear_fp8_xarch(
    x_bf16: torch.Tensor,
    w_u8: torch.Tensor,
    s_u8: torch.Tensor,
    out_dtype: torch.dtype = torch.bfloat16,
    block_size: int = 32,
) -> torch.Tensor:
    """Packed FP4/FP8 FP8xFP8 linear: exact FP8-UE8M0 act quant + exact FP8-UE8M0 weight dequant + Ozaki-I GEMM."""
    xq = act_quant_fp8_ue8m0_xarch(x_bf16, block_size=block_size)
    w_bf16 = dequant_fp8_e4m3_ue8m0_to_bf16(w_u8, s_u8, block_size=block_size)
    return ozaki_matmul_bf16(xq, w_bf16, out_dtype=out_dtype)


def linear_fp4_xarch(
    x_bf16: torch.Tensor,
    w_u8: torch.Tensor,
    s_u8: torch.Tensor,
    out_dtype: torch.dtype = torch.bfloat16,
    block_size: int = 32,
) -> torch.Tensor:
    """Packed FP4/FP8 FP8xFP4 expert linear: exact FP8-UE8M0 act quant + exact FP4-UE8M0 -> Ozaki-I GEMM."""
    xq = act_quant_fp8_ue8m0_xarch(x_bf16, block_size=block_size)
    if xq.device.type == "cuda" and _HAS_CUDA_TRITON_OZAKI and block_size == 32:
        b_cat, eb = _cuda_triton_pack_fp4_ozaki3(w_u8, s_u8)
        return ozaki_matmul_packed(xq, [(b_cat, eb)], out_dtype=out_dtype)
    w_bf16 = dequant_fp4_e2m1_ue8m0_to_bf16(w_u8, s_u8, block_size=block_size)
    return ozaki_matmul_bf16(xq, w_bf16, out_dtype=out_dtype)


def linear_fp4_gate_up_xarch(
    x_bf16: torch.Tensor,
    w1_u8: torch.Tensor,
    w1_s: torch.Tensor,
    w3_u8: torch.Tensor,
    w3_s: torch.Tensor,
    out_dtype: torch.dtype = torch.float32,
    block_size: int = 32,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused Packed FP4/FP8 FP8xFP4 gate+up expert projection (0 bit diff vs separate linear_fp4_xarch calls)."""
    xq = act_quant_fp8_ue8m0_xarch(x_bf16, block_size=block_size)
    n1 = w1_u8.shape[0]
    if xq.device.type == "cuda" and _HAS_CUDA_TRITON_OZAKI and block_size == 32:
        b1_cat, eb1 = _cuda_triton_pack_fp4_ozaki3(w1_u8, w1_s)
        b3_cat, eb3 = _cuda_triton_pack_fp4_ozaki3(w3_u8, w3_s)
        y13 = ozaki_matmul_packed(xq, [(b1_cat, eb1), (b3_cat, eb3)], out_dtype=out_dtype)
        return y13[..., :n1], y13[..., n1:]
    w1_bf16 = dequant_fp4_e2m1_ue8m0_to_bf16(w1_u8, w1_s, block_size=block_size)
    w3_bf16 = dequant_fp4_e2m1_ue8m0_to_bf16(w3_u8, w3_s, block_size=block_size)
    w13 = torch.cat([w1_bf16, w3_bf16], dim=0)
    y13 = ozaki_matmul_bf16(xq, w13, out_dtype=out_dtype)
    return y13[..., :n1], y13[..., n1:]


# ---------------------------------------------------------------------------
# 5. DeepSeek-V4.1-Flash Specific Canonical Ops (RoPE, HC Sinkhorn, SparseAttn)
# ---------------------------------------------------------------------------

def precompute_rope_cos_sin_cpu(
    dim: int,
    seqlen: int,
    original_seq_len: int,
    base: float,
    factor: float,
    beta_fast: float,
    beta_slow: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Precompute RoPE cos/sin on CPU in FP64 -> FP32 so constants are 100% bit-identical everywhere."""
    inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2, dtype=torch.float64) / float(dim)))
    if original_seq_len > 0:
        def corrected_dim(rotations: float) -> float:
            return dim * math.log(original_seq_len / (rotations * 2.0 * math.pi)) / (2.0 * math.log(base))

        low = max(math.floor(corrected_dim(beta_fast)), 0)
        high = min(math.ceil(corrected_dim(beta_slow)), dim - 1)
        ramp = ((torch.arange(dim // 2, dtype=torch.float64) - low) / max(high - low, 1e-3)).clamp(0.0, 1.0)
        smooth = 1.0 - ramp
        inv_freq = inv_freq / factor * (1.0 - smooth) + inv_freq * smooth

    freqs = torch.outer(torch.arange(seqlen, dtype=torch.float64), inv_freq)
    return torch.cos(freqs).to(torch.float32), torch.sin(freqs).to(torch.float32)


def apply_rotary_emb_xarch(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    inverse: bool = False,
) -> torch.Tensor:
    """Exact adjacent-pair complex RoPE in FP32 (non-in-place, 0-SFU, 100% bit-identical)."""
    orig_dtype = x.dtype
    xf = x.to(torch.float32)
    x0 = xf[..., 0::2]
    x1 = xf[..., 1::2]
    if xf.ndim == 3:
        c = cos.unsqueeze(0)
        s = sin.unsqueeze(0)
    else:
        c = cos.unsqueeze(0).unsqueeze(2)
        s = sin.unsqueeze(0).unsqueeze(2)
    if inverse:
        y0 = (x0 * c) + (x1 * s)
        y1 = (x1 * c) - (x0 * s)
    else:
        y0 = (x0 * c) - (x1 * s)
        y1 = (x0 * s) + (x1 * c)
    out = torch.stack([y0, y1], dim=-1).flatten(-2)
    return out.to(orig_dtype)


def hc_split_sinkhorn_xarch(
    mixes: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    hc_mult: int = 4,
    sinkhorn_iters: int = 20,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """0-SFU, 0-div exact Hyper-Connections Sinkhorn matching kernel.py lines 407-461."""
    b, s, _ = mixes.shape
    s0 = hc_scale[0]
    s1 = hc_scale[1]
    s2 = hc_scale[2]

    pre = sigmoid_rn(mixes[..., :hc_mult] * s0 + hc_base[:hc_mult]) + eps
    post = 2.0 * sigmoid_rn(mixes[..., hc_mult : 2 * hc_mult] * s1 + hc_base[hc_mult : 2 * hc_mult])
    comb = (
        mixes[..., 2 * hc_mult :] * s2 + hc_base[2 * hc_mult :]
    ).reshape(b, s, hc_mult, hc_mult)

    # Initial softmax along dim=-1 + eps
    row_max = tree_max(comb, dim=-1, keepdim=True)
    comb = exp_rn(comb - row_max)
    row_sum = tree_sum(comb, dim=-1, keepdim=True)
    comb = comb * rcp_pos_rn(row_sum) + eps

    # First column norm
    col_sum = tree_sum(comb, dim=-2, keepdim=True)
    comb = comb * rcp_pos_rn(col_sum + eps)

    # Remaining (sinkhorn_iters - 1) row+col Sinkhorn iterations
    for _ in range(sinkhorn_iters - 1):
        row_sum = tree_sum(comb, dim=-1, keepdim=True)
        comb = comb * rcp_pos_rn(row_sum + eps)
        col_sum = tree_sum(comb, dim=-2, keepdim=True)
        comb = comb * rcp_pos_rn(col_sum + eps)

    return pre, post, comb


def sparse_attn_xarch(
    q: torch.Tensor,
    kv: torch.Tensor,
    attn_sink: torch.Tensor,
    topk_idxs: torch.Tensor,
    softmax_scale: float,
    chunk_t: int = 8,
) -> torch.Tensor:
    """Fast vectorized 0-SFU, 0-div, Prefill==Decode & GPU==Ascend950DT bit-exact Sparse Attention.

    Uses:
      1. ONE Ozaki-I INT8->INT32 Q@K^T GEMM over all queries in each sequence (row/col independent -> 0 bit diff).
      2. Deterministic tie-free left-packing of valid (>=0) indices + exact IEEE-754 +0.0 invariance of tree_sum
         and -1e30 invariance of tree_max -> eliminates per-token Python loop completely!
      3. Chunked vectorized tree_sum(probs * V) -> peak temp memory < 350 MB even at S=2048, K_sel=640!

    q:         [B, S, H, D] BF16
    kv:        [B, N_kv, D] BF16
    attn_sink: [H] FP32
    topk_idxs: [B, S, K_sel] int32 (-1 = masked / unreachable)
    returns:   [B, S, H, D] BF16
    """
    bsz, seqlen, n_heads, head_dim = q.shape
    k_sel = topk_idxs.shape[-1]
    dev = q.device
    out = torch.empty((bsz, seqlen, n_heads, head_dim), dtype=torch.bfloat16, device=dev)
    if k_sel == 0 or seqlen == 0:
        out.zero_()
        return out

    sink_f32 = attn_sink.to(torch.float32).view(1, n_heads, 1)  # [1, H, 1]
    k_arange = torch.arange(k_sel, device=dev, dtype=torch.int32)
    neg_large = -1.0e30

    for b in range(bsz):
        kv_b = kv[b]  # [N_kv, D] BF16
        # Pack valid indices strictly to the left in original ascending order (zero ties: keys in [0 .. 2*K_sel-1])
        idxs_b = topk_idxs[b]  # [S, K_sel] int32
        valid_raw = idxs_b >= 0
        # Fast-path: check if all indices are valid (common during decode & post-window prefill)
        if bool(valid_raw.all().item()):
            packed_idxs = idxs_b
            packed_valid = None
        else:
            sort_key = torch.where(valid_raw, k_arange.unsqueeze(0), (k_sel + k_arange).unsqueeze(0))
            perm = sort_key.to(torch.float32).argsort(dim=-1)
            packed_idxs = idxs_b.gather(-1, perm)
            packed_valid = packed_idxs >= 0

        # For decode (seqlen == 1), only score the K_sel active keys instead of all N_kv!
        if seqlen == 1:
            if packed_valid is None:
                v_idx = packed_idxs[0].to(torch.long)
            else:
                v_idx = packed_idxs[0][packed_valid[0]].to(torch.long)
            if v_idx.numel() == 0:
                out[b, 0].zero_()
                continue
            kv_sel = kv_b.index_select(0, v_idx)  # [K_v, D] BF16
            scores = ozaki_matmul_bf16(q[b, 0], kv_sel, out_dtype=torch.float32) * softmax_scale  # [H, K_v]
            m = torch.maximum(tree_max(scores, dim=-1, keepdim=True), sink_f32[0])
            exp_s = exp_rn(scores - m)
            denom = tree_sum(exp_s, dim=-1, keepdim=True) + exp_rn(sink_f32[0] - m)
            probs = exp_s * rcp_pos_rn(denom)  # [H, K_v]
            terms = canonicalize_zero_f32(probs.unsqueeze(-1) * kv_sel.to(torch.float32).unsqueeze(0))  # [H, K_v, D]
            out[b, 0] = tree_sum(terms, dim=1).to(torch.bfloat16)
            continue

        # Prefill (seqlen > 1): compute ALL Q@K^T scores in ONE Ozaki-I GEMM (chunked over Q if very long)
        n_kv = kv_b.shape[0]
        # Pre-pack kv_b ONCE for this sequence so chunked Q@K^T never repacks kv_b!
        kv_packed = ozaki_pack_weight_chunked(kv_b, max_n_chunk=16384)
        kv_f32 = kv_b.to(torch.float32)

        for t0 in range(0, seqlen, chunk_t):
            t1 = min(seqlen, t0 + chunk_t)
            ct = t1 - t0
            q_blk = q[b, t0:t1].reshape(ct * n_heads, head_dim)
            scores_full = (
                ozaki_matmul_packed(q_blk, kv_packed, out_dtype=torch.float32).view(ct, n_heads, n_kv)
                * softmax_scale
            )  # [ct, H, N_kv]

            p_idx = packed_idxs[t0:t1]  # [ct, K_sel]
            safe_idx = p_idx.clamp_min(0).to(torch.long)  # [ct, K_sel]
            # Gather scores at safe_idx -> [ct, H, K_sel]
            scores_sel = scores_full.gather(2, safe_idx.unsqueeze(1).expand(ct, n_heads, k_sel))
            if packed_valid is not None:
                v_mask = packed_valid[t0:t1].unsqueeze(1)  # [ct, 1, K_sel]
                scores_sel = torch.where(v_mask, scores_sel, torch.full_like(scores_sel, neg_large))
            else:
                v_mask = None

            m_kv = tree_max(scores_sel, dim=-1, keepdim=True)  # [ct, H, 1]
            m = torch.maximum(m_kv, sink_f32)
            exp_s = exp_rn(scores_sel - m)
            if v_mask is not None:
                exp_s = torch.where(v_mask, exp_s, torch.zeros_like(exp_s))
            exp_sink = exp_rn(sink_f32 - m)
            denom = tree_sum(exp_s, dim=-1, keepdim=True) + exp_sink
            probs = exp_s * rcp_pos_rn(denom)  # [ct, H, K_sel] (exact +0.0 where masked!)

            # Gather selected V -> [ct, K_sel, D] FP32 -> weighted tree_sum along K_sel (dim=2)
            v_sel = kv_f32.index_select(0, safe_idx.reshape(-1)).view(ct, k_sel, head_dim)
            terms = canonicalize_zero_f32(probs.unsqueeze(-1) * v_sel.unsqueeze(1))  # [ct, H, K_sel, D]
            if v_mask is not None:
                terms = torch.where(v_mask.unsqueeze(-1), terms, torch.zeros_like(terms))
            o_blk = tree_sum(terms, dim=2)  # [ct, H, D] FP32
            out[b, t0:t1] = o_blk.to(torch.bfloat16)

    return out
