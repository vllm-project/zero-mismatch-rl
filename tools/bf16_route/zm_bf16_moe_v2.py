# SPDX-License-Identifier: Apache-2.0
"""zm_bf16_moe_v2: faster implementation of zm_bf16_moe, same arithmetic and output bits.

MOE_ROUTE_VERSION = 1 (unchanged: the bits of every valid row equal zm_bf16_moe v1's;
contract tests/run_moe_route_v4.py). MOE_IMPL = 2 (logged).

What changed against v1 (speed only):
  (a) no padding rows: the ragged metadata gets the TRUE per-expert row counts and
      nrows = T only as a host bound, so matmul_ogs schedules blocks for valid rows
      and never touches rows >= offsets[E] (v1 hung them all on the last expert:
      about 7/8 of the rows in the EP path). Rows >= offsets[E] of the result are
      left unwritten (garbage) unless zero_unused.
  (b) fold_rows reads offsets[E] on the device and skips blocks of rows >= offsets[E]
      (no host sync; those output rows are never read).
  (c) the ragged metadata is built once per (offsets object, T) and reused by the next
      call with the same offsets object (gate_up then down of one layer; the runtime
      passes the same tensor to both). A strong reference to the last offsets object is
      kept, so its id cannot be reused by another tensor meanwhile.
  (d) optional small-T flags, OFF unless ZM_MOE_SMALL_T_MAX > 0; only to be enabled after
      tests/run_moe_route_v4.py shows bits equal to the pinned flags for every T on both chips.

Requires triton_kernels 3.8 (checked); sum(col_sum) < nrows is checked by the contract.
"""
import os

import torch
import triton
import triton.language as tl

import zm_bf16_moe as v1

MOE_ROUTE_VERSION = v1.MOE_ROUTE_VERSION
MOE_IMPL = 2
OGS_FLAGS = v1.OGS_FLAGS
SMALL_T_FLAGS = {"block_m": 16, "block_n": 64, "block_k": 256, "split_k": 1}   # candidate (d)
STATS = v1.STATS
prepare = v1.prepare
refresh = v1.refresh
_LAST = {"off": None, "T": None, "ragged": None}


def _small_t_max():
    return int(os.environ.get("ZM_MOE_SMALL_T_MAX", "0"))


@triton.jit
def _fold_rows_bounded_kernel(Q, S, Y, OFF, E, n_blocks, NB_PER_ROW, BLOCKS: tl.constexpr):
    """As zm_bf16_moe._fold_rows_kernel, but blocks of rows >= OFF[E] are skipped."""
    pid = tl.program_id(0)
    n_valid = tl.load(OFF + E)
    rb = pid * BLOCKS + tl.arange(0, BLOCKS)
    m = (rb < n_blocks) & (rb // NB_PER_ROW < n_valid)
    offs = rb[:, None] * 32 + tl.arange(0, 32)[None, :]
    c = tl.load(Q + offs, mask=m[:, None], other=0).to(tl.int32)
    s = tl.load(S + rb, mask=m, other=127).to(tl.int32)
    e = (c >> 3) & 15
    mm = c & 7
    sub = mm.to(tl.float32) * (1.0 / 512.0)
    nrm = ((e + 120) << 23 | (mm << 20)).to(tl.float32, bitcast=True)
    v = tl.where(e == 0, sub, nrm)
    v = tl.where((c & 0x80) != 0, -v, v)
    v = tl.where((c & 0x7F) == 0x7F, float("nan"), v)
    sb = tl.where(s == 0, 0x00400000, s << 23)
    sc = tl.where(s == 255, float("nan"), sb.to(tl.float32, bitcast=True))
    tl.store(Y + offs, (v * sc[:, None]).to(tl.bfloat16), mask=m[:, None])


def fold_rows_bounded(A_u8, As_u8, offsets):
    T, K = A_u8.shape
    y = torch.empty((T, K), dtype=torch.bfloat16, device=A_u8.device)
    nb = T * (K // 32)
    if nb:
        off = offsets.to(torch.int32).contiguous()
        _fold_rows_bounded_kernel[(triton.cdiv(nb, 64),)](
            A_u8.contiguous().view(torch.uint8), As_u8.contiguous().view(torch.uint8), y, off,
            off.numel() - 1, nb, K // 32, BLOCKS=64, num_warps=4)
    return y


def ragged_for(offsets, T):
    """True per-expert counts; nrows = T is only a host bound. Cached for the next call
    with the same offsets object and T."""
    if _LAST["off"] is offsets and _LAST["T"] == T:
        return _LAST["ragged"]
    r = v1._setup()
    off = offsets.to(torch.int32)
    col = (off[1:] - off[:-1]).contiguous()
    rag = r["ragged"](col, T)
    _LAST.update(off=offsets, T=T, ragged=rag)
    return rag


def _flags_for(T):
    lim = _small_t_max()
    return SMALL_T_FLAGS if (lim > 0 and T <= lim) else OGS_FLAGS


_CUR = {"flags": None}


def _set_flags(flags):
    if _CUR["flags"] is not flags:
        v1._setup()["update"](dict(flags))
        _CUR["flags"] = flags


def moe_gemm_bf16(A_bf16, h, offsets, zero_unused=True, flags=None):
    r = v1._setup()
    T = A_bf16.shape[0]
    _set_flags(flags or _flags_for(T))
    y = r["matmul"](A_bf16.contiguous(), h.w, None, ragged_for(offsets, T), None, None, None, h.pc)
    if zero_unused:
        rows = torch.arange(T, device=A_bf16.device)
        y = torch.where((rows < offsets.to(torch.int32)[-1])[:, None], y,
                        torch.zeros((), dtype=y.dtype, device=y.device))
    return y


def moe_gemm(A_u8, As_u8, h, offsets, zero_unused=True, flags=None):
    return moe_gemm_bf16(fold_rows_bounded(A_u8, As_u8, offsets), h, offsets, zero_unused, flags)
