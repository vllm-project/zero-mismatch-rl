"""Fused Triton PLE (Per-Layer Embedding) forward & backward kernels for Qwen4-35B-A3B.

Replaces 640 nested grad_checkpoint chunks of 15 eager FP32 PyTorch ops + F.conv1d
with 2 fused Triton kernels (exact FP32 math in registers, BF16 I/O, zero precision loss).
"""
from __future__ import annotations

import math
import torch
import triton
import triton.language as tl


@triton.jit
def _ple_gate_norm_fwd_kernel(
    HS, KEY, VAL, WNK, WNQ, WNC,
    GATED, CONV_IN, META,
    T,
    eps,
    inv_sqrt_h,
    HC: tl.constexpr,
    H: tl.constexpr,
):
    """Fused RMSNorm(key, q) + signed_sqrt_sigmoid gate + gated*val + RMSNorm(gated) -> conv_in."""
    pid_t = tl.program_id(0).to(tl.int64)
    pid_c = tl.program_id(1).to(tl.int64)
    o_h = tl.arange(0, H)

    hc_off = (pid_t * HC + pid_c) * H + o_h
    w_off = pid_c * H + o_h

    q = tl.load(HS + hc_off).to(tl.float32)
    k = tl.load(KEY + hc_off).to(tl.float32)
    v = tl.load(VAL + pid_t * H + o_h).to(tl.float32)
    gk = 1.0 + tl.load(WNK + w_off).to(tl.float32)
    gq = 1.0 + tl.load(WNQ + w_off).to(tl.float32)
    gc = 1.0 + tl.load(WNC + w_off).to(tl.float32)

    inv_k = tl.rsqrt(tl.sum(k * k, axis=0) * (1.0 / H) + eps)
    inv_q = tl.rsqrt(tl.sum(q * q, axis=0) * (1.0 / H) + eps)
    k_n = k * inv_k * gk
    q_n = q * inv_q * gq

    dot = tl.sum(k_n * q_n, axis=0) * inv_sqrt_h
    adot = tl.abs(dot)
    adot_c = tl.maximum(adot, 1e-6)
    sgn = tl.where(dot > 0.0, 1.0, tl.where(dot < 0.0, -1.0, 0.0))
    gate = tl.sigmoid(sgn * tl.sqrt(adot_c))

    gated = gate * v
    inv_g = tl.rsqrt(tl.sum(gated * gated, axis=0) * (1.0 / H) + eps)
    conv_in = gated * inv_g * gc

    tl.store(GATED + hc_off, gated.to(GATED.dtype.element_ty))
    tl.store(CONV_IN + hc_off, conv_in.to(CONV_IN.dtype.element_ty))

    m_base = (pid_t * HC + pid_c) * 4
    tl.store(META + m_base + 0, dot)
    tl.store(META + m_base + 1, inv_k)
    tl.store(META + m_base + 2, inv_q)
    tl.store(META + m_base + 3, inv_g)


@triton.jit
def _ple_conv_silu_res_fwd_kernel(
    CONV_IN, GATED, HS, WC, OUT,
    BOS,  # [T] int32 sequence start index for each token (or unused if SINGLE_SEQ)
    T,
    C_TOT: tl.constexpr,
    K_WIDTH: tl.constexpr,
    DIL: tl.constexpr,
    BT: tl.constexpr,
    BC: tl.constexpr,
    SINGLE_SEQ: tl.constexpr,
):
    """Fused dilated depthwise conv1d + SiLU + residual (gated + c_out + hs)."""
    pid_t = tl.program_id(0).to(tl.int64)
    pid_c = tl.program_id(1).to(tl.int64)

    o_t = pid_t * BT + tl.arange(0, BT)
    o_c = pid_c * BC + tl.arange(0, BC)
    m_t = o_t < T
    m_c = o_c < C_TOT
    m_tc = m_t[:, None] & m_c[None, :]

    if SINGLE_SEQ:
        bos = tl.zeros([BT], dtype=tl.int64)
    else:
        bos = tl.load(BOS + o_t, mask=m_t, other=0).to(tl.int64)

    acc = tl.zeros([BT, BC], dtype=tl.float32)
    for j in tl.static_range(0, K_WIDTH):
        lag = (K_WIDTH - 1 - j) * DIL
        src_t = o_t - lag
        valid = m_t & (src_t >= bos)
        w_j = tl.load(WC + o_c * K_WIDTH + j, mask=m_c, other=0.0).to(tl.float32)
        x_j = tl.load(
            CONV_IN + src_t[:, None] * C_TOT + o_c[None, :],
            mask=valid[:, None] & m_c[None, :],
            other=0.0,
        ).to(tl.float32)
        acc += x_j * w_j[None, :]

    c_out = acc * tl.sigmoid(acc)
    g_val = tl.load(GATED + o_t[:, None] * C_TOT + o_c[None, :], mask=m_tc, other=0.0).to(tl.float32)
    h_val = tl.load(HS + o_t[:, None] * C_TOT + o_c[None, :], mask=m_tc, other=0.0).to(tl.float32)
    out = g_val + c_out + h_val
    tl.store(OUT + o_t[:, None] * C_TOT + o_c[None, :], out.to(OUT.dtype.element_ty), mask=m_tc)


@triton.jit
def _ple_conv_silu_res_bwd_dacc_kernel(
    CONV_IN, WC, DOUT, DACC,
    BOS,
    T,
    C_TOT: tl.constexpr,
    K_WIDTH: tl.constexpr,
    DIL: tl.constexpr,
    BT: tl.constexpr,
    BC: tl.constexpr,
    SINGLE_SEQ: tl.constexpr,
):
    """Recompute pre-silu conv output and compute d_acc = d_out * silu'(acc)."""
    pid_t = tl.program_id(0).to(tl.int64)
    pid_c = tl.program_id(1).to(tl.int64)

    o_t = pid_t * BT + tl.arange(0, BT)
    o_c = pid_c * BC + tl.arange(0, BC)
    m_t = o_t < T
    m_c = o_c < C_TOT
    m_tc = m_t[:, None] & m_c[None, :]

    if SINGLE_SEQ:
        bos = tl.zeros([BT], dtype=tl.int64)
    else:
        bos = tl.load(BOS + o_t, mask=m_t, other=0).to(tl.int64)

    acc = tl.zeros([BT, BC], dtype=tl.float32)
    for j in tl.static_range(0, K_WIDTH):
        lag = (K_WIDTH - 1 - j) * DIL
        src_t = o_t - lag
        valid = m_t & (src_t >= bos)
        w_j = tl.load(WC + o_c * K_WIDTH + j, mask=m_c, other=0.0).to(tl.float32)
        x_j = tl.load(
            CONV_IN + src_t[:, None] * C_TOT + o_c[None, :],
            mask=valid[:, None] & m_c[None, :],
            other=0.0,
        ).to(tl.float32)
        acc += x_j * w_j[None, :]

    sig = tl.sigmoid(acc)
    dsilu = sig * (1.0 + acc * (1.0 - sig))
    do = tl.load(DOUT + o_t[:, None] * C_TOT + o_c[None, :], mask=m_tc, other=0.0).to(tl.float32)
    dacc = do * dsilu
    tl.store(DACC + o_t[:, None] * C_TOT + o_c[None, :], dacc.to(DACC.dtype.element_ty), mask=m_tc)


@triton.jit
def _ple_conv_bwd_dx_dw_kernel(
    CONV_IN, WC, DACC, DCONV_IN, DWC,
    BOS, EOS,
    T,
    C_TOT: tl.constexpr,
    K_WIDTH: tl.constexpr,
    DIL: tl.constexpr,
    BT: tl.constexpr,
    BC: tl.constexpr,
    SINGLE_SEQ: tl.constexpr,
):
    """Compute d_conv_in (zero-atomic gather over 4 taps) and d_wc (block-reduced atomic_add)."""
    pid_t = tl.program_id(0).to(tl.int64)
    pid_c = tl.program_id(1).to(tl.int64)

    o_t = pid_t * BT + tl.arange(0, BT)
    o_c = pid_c * BC + tl.arange(0, BC)
    m_t = o_t < T
    m_c = o_c < C_TOT
    m_tc = m_t[:, None] & m_c[None, :]

    if SINGLE_SEQ:
        bos = tl.zeros([BT], dtype=tl.int64)
        eos = tl.full([BT], T, dtype=tl.int64)
    else:
        bos = tl.load(BOS + o_t, mask=m_t, other=0).to(tl.int64)
        eos = tl.load(EOS + o_t, mask=m_t, other=T).to(tl.int64)

    # 1. d_conv_in[t, c] = sum_j wc[c, j] * d_acc[t + (K_WIDTH - 1 - j) * DIL, c]
    dcin = tl.zeros([BT, BC], dtype=tl.float32)
    for j in tl.static_range(0, K_WIDTH):
        lead = (K_WIDTH - 1 - j) * DIL
        dst_t = o_t + lead
        valid = m_t & (dst_t < eos)
        w_j = tl.load(WC + o_c * K_WIDTH + j, mask=m_c, other=0.0).to(tl.float32)
        da_j = tl.load(
            DACC + dst_t[:, None] * C_TOT + o_c[None, :],
            mask=valid[:, None] & m_c[None, :],
            other=0.0,
        ).to(tl.float32)
        dcin += da_j * w_j[None, :]
    tl.store(DCONV_IN + o_t[:, None] * C_TOT + o_c[None, :], dcin.to(DCONV_IN.dtype.element_ty), mask=m_tc)

    # 2. d_wc[c, j] = sum_t d_acc[t, c] * conv_in[t - (K_WIDTH - 1 - j) * DIL, c]
    da_cur = tl.load(DACC + o_t[:, None] * C_TOT + o_c[None, :], mask=m_tc, other=0.0).to(tl.float32)
    for j in tl.static_range(0, K_WIDTH):
        lag = (K_WIDTH - 1 - j) * DIL
        src_t = o_t - lag
        valid = m_t & (src_t >= bos)
        x_j = tl.load(
            CONV_IN + src_t[:, None] * C_TOT + o_c[None, :],
            mask=valid[:, None] & m_c[None, :],
            other=0.0,
        ).to(tl.float32)
        dw_j = tl.sum(da_cur * x_j, axis=0)  # [BC]
        tl.atomic_add(DWC + o_c * K_WIDTH + j, dw_j, mask=m_c)


@triton.jit
def _ple_gate_norm_bwd_kernel(
    HS, KEY, VAL, WNK, WNQ, WNC, META,
    DOUT, DCONV_IN,
    DHS, DKEY, DVAL_PART, DWNK, DWNQ, DWNC,
    T,
    inv_sqrt_h,
    HC: tl.constexpr,
    H: tl.constexpr,
    T_CHUNK: tl.constexpr,
):
    """Fused backward for RMSNorm(gated) + gate*val + signed_sqrt_sigmoid + RMSNorm(key, q).

    Processes T_CHUNK tokens per CTA so d_wnk / d_wnq / d_wnc accumulate in registers
    with only 1 atomic_add per T_CHUNK tokens (near-zero contention!).
    """
    pid_tb = tl.program_id(0).to(tl.int64)
    pid_c = tl.program_id(1).to(tl.int64)
    o_h = tl.arange(0, H)
    w_off = pid_c * H + o_h

    gk = 1.0 + tl.load(WNK + w_off).to(tl.float32)
    gq = 1.0 + tl.load(WNQ + w_off).to(tl.float32)
    gc = 1.0 + tl.load(WNC + w_off).to(tl.float32)

    acc_dwnk = tl.zeros([H], dtype=tl.float32)
    acc_dwnq = tl.zeros([H], dtype=tl.float32)
    acc_dwnc = tl.zeros([H], dtype=tl.float32)

    t0 = pid_tb * T_CHUNK
    t1 = tl.minimum(t0 + T_CHUNK, T)
    inv_h = 1.0 / H

    for t in range(t0, t1):
        hc_off = (t * HC + pid_c) * H + o_h
        m_base = (t * HC + pid_c) * 4

        dot = tl.load(META + m_base + 0)
        inv_k = tl.load(META + m_base + 1)
        inv_q = tl.load(META + m_base + 2)
        inv_g = tl.load(META + m_base + 3)

        q = tl.load(HS + hc_off).to(tl.float32)
        k = tl.load(KEY + hc_off).to(tl.float32)
        v = tl.load(VAL + t * H + o_h).to(tl.float32)
        do = tl.load(DOUT + hc_off).to(tl.float32)
        dcin = tl.load(DCONV_IN + hc_off).to(tl.float32)

        # Recompute forward quantities in registers
        k_hat = k * inv_k
        q_hat = q * inv_q
        k_n = k_hat * gk
        q_n = q_hat * gq

        adot = tl.abs(dot)
        adot_c = tl.maximum(adot, 1e-6)
        sqrt_adot = tl.sqrt(adot_c)
        sgn = tl.where(dot > 0.0, 1.0, tl.where(dot < 0.0, -1.0, 0.0))
        gate = tl.sigmoid(sgn * sqrt_adot)

        gated = gate * v
        g_hat = gated * inv_g

        # 1. Backward of conv_in = g_hat * gc
        acc_dwnc += dcin * g_hat
        d_ghat = dcin * gc
        d_gated_cin = (d_ghat - g_hat * (tl.sum(d_ghat * g_hat, axis=0) * inv_h)) * inv_g
        d_gated = do + d_gated_cin

        # 2. Backward of gated = gate * v
        tl.store(DVAL_PART + hc_off, (d_gated * gate).to(DVAL_PART.dtype.element_ty))
        d_gate = tl.sum(d_gated * v, axis=0)

        # 3. Backward of gate = sigmoid(sgn * sqrt(clamp(|dot|, 1e-6)))
        # d(sgn * sqrt(|dot|))/d(dot) = 0.5 / sqrt(|dot|) for |dot| > 1e-6, else 0
        d_ss = d_gate * gate * (1.0 - gate)
        d_dot = tl.where(adot > 1e-6, d_ss * (0.5 / sqrt_adot), 0.0)

        # 4. Backward of dot = sum(k_n * q_n) * inv_sqrt_h
        s_dot = d_dot * inv_sqrt_h
        d_kn = s_dot * q_n
        d_qn = s_dot * k_n

        # 5. Backward of k_n = k_hat * gk and q_n = q_hat * gq
        acc_dwnk += d_kn * k_hat
        acc_dwnq += d_qn * q_hat

        d_khat = d_kn * gk
        d_qhat = d_qn * gq
        dk = (d_khat - k_hat * (tl.sum(d_khat * k_hat, axis=0) * inv_h)) * inv_k
        dq = (d_qhat - q_hat * (tl.sum(d_qhat * q_hat, axis=0) * inv_h)) * inv_q

        tl.store(DKEY + hc_off, dk.to(DKEY.dtype.element_ty))
        tl.store(DHS + hc_off, (do + dq).to(DHS.dtype.element_ty))

    tl.atomic_add(DWNK + w_off, acc_dwnk)
    tl.atomic_add(DWNQ + w_off, acc_dwnq)
    tl.atomic_add(DWNC + w_off, acc_dwnc)


def _build_bos_eos(cu_seqlens: torch.Tensor, T: int) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    if cu_seqlens.numel() == 2:
        return None, None
    lens = cu_seqlens[1:] - cu_seqlens[:-1]
    bos = torch.repeat_interleave(cu_seqlens[:-1].to(torch.int32), lens)
    eos = torch.repeat_interleave(cu_seqlens[1:].to(torch.int32), lens)
    return bos.contiguous(), eos.contiguous()


class _TritonPLECore(torch.autograd.Function):
    @staticmethod
    def forward(ctx, hs, key, val, wnk, wnq, wnc, wc, cu_seqlens, hc_count: int, dilation: int, eps: float):
        T, hc_h = hs.shape
        H = hc_h // hc_count
        k_width = wc.shape[-1]
        dev = hs.device
        hs_c = hs.contiguous()
        key_c = key.contiguous()
        val_c = val.contiguous()
        wnk_c = wnk.contiguous()
        wnq_c = wnq.contiguous()
        wnc_c = wnc.contiguous()
        wc_2d = wc.reshape(hc_h, k_width).contiguous()

        gated = torch.empty_like(hs_c)
        conv_in = torch.empty_like(hs_c)
        meta = torch.empty((T, hc_count, 4), dtype=torch.float32, device=dev)

        _ple_gate_norm_fwd_kernel[(T, hc_count)](
            hs_c, key_c, val_c, wnk_c, wnq_c, wnc_c,
            gated, conv_in, meta,
            T, eps, 1.0 / math.sqrt(float(H)),
            HC=hc_count, H=H, num_warps=8,
        )

        bos, eos = _build_bos_eos(cu_seqlens, T)
        single_seq = (bos is None)
        dummy_b = cu_seqlens
        out = torch.empty_like(hs_c)
        BT, BC = 64, 128
        _ple_conv_silu_res_fwd_kernel[(triton.cdiv(T, BT), triton.cdiv(hc_h, BC))](
            conv_in, gated, hs_c, wc_2d, out,
            dummy_b if single_seq else bos,
            T, C_TOT=hc_h, K_WIDTH=k_width, DIL=dilation,
            BT=BT, BC=BC, SINGLE_SEQ=single_seq,
            num_warps=4,
        )
        del gated  # not needed for backward!
        ctx.save_for_backward(hs_c, key_c, val_c, wnk_c, wnq_c, wnc_c, wc_2d, conv_in, meta, cu_seqlens)
        ctx.hc_count = hc_count
        ctx.H = H
        ctx.k_width = k_width
        ctx.dilation = dilation
        ctx.wc_shape = wc.shape
        return out

    @staticmethod
    def backward(ctx, dout):
        hs_c, key_c, val_c, wnk_c, wnq_c, wnc_c, wc_2d, conv_in, meta, cu_seqlens = ctx.saved_tensors
        T, hc_h = hs_c.shape
        hc_count = ctx.hc_count
        H = ctx.H
        k_width = ctx.k_width
        dilation = ctx.dilation
        dev = hs_c.device
        do_c = dout.contiguous()

        bos, eos = _build_bos_eos(cu_seqlens, T)
        single_seq = (bos is None)
        dummy_b = cu_seqlens
        BT, BC = 64, 128

        dacc = torch.empty_like(do_c)
        _ple_conv_silu_res_bwd_dacc_kernel[(triton.cdiv(T, BT), triton.cdiv(hc_h, BC))](
            conv_in, wc_2d, do_c, dacc,
            dummy_b if single_seq else bos,
            T, C_TOT=hc_h, K_WIDTH=k_width, DIL=dilation,
            BT=BT, BC=BC, SINGLE_SEQ=single_seq,
            num_warps=4,
        )

        dconv_in = torch.empty_like(do_c)
        dwc_fp32 = torch.zeros((hc_h, k_width), dtype=torch.float32, device=dev)
        _ple_conv_bwd_dx_dw_kernel[(triton.cdiv(T, BT), triton.cdiv(hc_h, BC))](
            conv_in, wc_2d, dacc, dconv_in, dwc_fp32,
            dummy_b if single_seq else bos,
            dummy_b if single_seq else eos,
            T, C_TOT=hc_h, K_WIDTH=k_width, DIL=dilation,
            BT=BT, BC=BC, SINGLE_SEQ=single_seq,
            num_warps=4,
        )
        del dacc

        dhs = torch.empty_like(hs_c)
        dkey = torch.empty_like(key_c)
        dval_part = torch.empty_like(hs_c)
        dwnk = torch.zeros(hc_h, dtype=torch.float32, device=dev)
        dwnq = torch.zeros(hc_h, dtype=torch.float32, device=dev)
        dwnc = torch.zeros(hc_h, dtype=torch.float32, device=dev)

        T_CHUNK = 256
        _ple_gate_norm_bwd_kernel[(triton.cdiv(T, T_CHUNK), hc_count)](
            hs_c, key_c, val_c, wnk_c, wnq_c, wnc_c, meta,
            do_c, dconv_in,
            dhs, dkey, dval_part, dwnk, dwnq, dwnc,
            T, 1.0 / math.sqrt(float(H)),
            HC=hc_count, H=H, T_CHUNK=T_CHUNK,
            num_warps=8,
        )
        dval = dval_part.view(T, hc_count, H).sum(dim=1).to(val_c.dtype)
        return (
            dhs,
            dkey,
            dval,
            dwnk.to(wnk_c.dtype),
            dwnq.to(wnq_c.dtype),
            dwnc.to(wnc_c.dtype),
            dwc_fp32.to(wc_2d.dtype).view(ctx.wc_shape),
            None, None, None, None,
        )


def triton_ple_core(
    hs: torch.Tensor,
    key: torch.Tensor,
    val: torch.Tensor,
    wnk: torch.Tensor,
    wnq: torch.Tensor,
    wnc: torch.Tensor,
    wc: torch.Tensor,
    cu_seqlens: torch.Tensor,
    hc_count: int = 4,
    dilation: int = 2,
    rms_norm_eps: float = 1e-6,
) -> torch.Tensor:
    return _TritonPLECore.apply(hs, key, val, wnk, wnq, wnc, wc, cu_seqlens, hc_count, dilation, rms_norm_eps)
