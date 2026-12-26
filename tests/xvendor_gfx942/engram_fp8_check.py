#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""One-GPU check of the only FP8 decode on the xvendor path that is NOT in
dsv41_xvendor_C: vLLM's Engram lookup kernel (models/deepseek_v41/common/
engram.py `_engram_lookup_kernel`).

On ROCm, `current_platform.has_device_capability(89)` is true for gfx942
(9.4) and gfx950 (9.5), so the kernel loads the table as `tl.float8e4nv`
(OCP E4M3) and lets Triton convert it to fp32 (`values.to(tl.float32)`),
then computes `(decoded * 2**(scale-127)).to(bfloat16)`. gfx950 has native OCP
FP8 conversions; gfx942 does not, so Triton lowers this differently per chip.

This script runs the same three operations in a tiny Triton kernel over all
256 E4M3 bytes x a spread of E8M0 scales and compares the bits with an exact
CPU decode. Exit 0 = identical. It does not need the model.
"""
import sys

import numpy as np
import torch
import triton
import triton.language as tl


@triton.jit
def _k(w_ptr, s_ptr, out_ptr, N: tl.constexpr):
    i = tl.arange(0, N)
    v = tl.load(w_ptr.to(tl.pointer_type(tl.float8e4nv)) + i)
    s = tl.load(s_ptr + i)
    scale = (s.to(tl.int32) << 23).to(tl.float32, bitcast=True)
    tl.store(out_ptr + i, (v.to(tl.float32) * scale).to(tl.bfloat16))


def cpu_ref(codes, scales):
    """Exact CPU model of the kernel's own arithmetic (not of the E8M0 spec):
    scale = bitcast<f32>(byte << 23), so byte 0 -> +0.0 (spec: 2^-127),
    byte 255 -> +inf (spec: NaN), 254 -> 2^127; then an IEEE fp32 multiply
    with subnormals kept (no flush-to-zero) and fp32 -> bf16 RNE."""
    out = np.empty(codes.shape, dtype=np.uint16)
    with np.errstate(all="ignore"):
        for j, (c, s) in enumerate(zip(codes.tolist(), scales.tolist())):
            sign = -1.0 if c & 0x80 else 1.0
            e, m = (c >> 3) & 0xF, c & 7
            if (c & 0x7F) == 0x7F:
                f = np.float32(np.nan)
            elif e == 0:
                f = np.float32(sign * m * 2.0 ** -9)
            else:
                f = np.float32(sign * (1 + m / 8.0) * 2.0 ** (e - 7))
            scale = np.array([s << 23], dtype=np.uint32).view(np.float32)[0]
            out[j] = f32_to_bf16_rne(np.float32(f * scale))
    return out


def f32_to_bf16_rne(f):
    u = int(np.array([f], dtype=np.float32).view(np.uint32)[0])
    if (u & 0x7F800000) == 0x7F800000 and (u & 0x7FFFFF):
        return 0x7FC0 | ((u >> 16) & 0x8000)
    return ((u + 0x7FFF + ((u >> 16) & 1)) >> 16) & 0xFFFF


def main():
    print("device", torch.cuda.get_device_name(0), "triton", triton.__version__)
    # 127 = 2^0; 100/120/126/128/134/150 ordinary; 0, 1, 2 exercise fp32
    # subnormal products (FTZ would show here); 254 overflows bf16 for |v|>=2;
    # 255 is +inf in the kernel (0 * inf = NaN). See RUN.md section 3.3 for
    # whether the checkpoint can hold 0/1/254/255 at all.
    scales = [127, 100, 120, 126, 128, 134, 150, 0, 1, 2, 254, 255]
    codes = np.tile(np.arange(256, dtype=np.uint8), len(scales))
    sc = np.repeat(np.array(scales, dtype=np.uint8), 256)
    N = codes.size  # 3072
    n_pad = triton.next_power_of_2(N)
    w = torch.zeros(n_pad, dtype=torch.uint8, device="cuda")
    s = torch.full((n_pad,), 127, dtype=torch.uint8, device="cuda")
    w[:N] = torch.from_numpy(codes).cuda()
    s[:N] = torch.from_numpy(sc).cuda()
    o = torch.empty(n_pad, dtype=torch.bfloat16, device="cuda")
    _k[(1,)](w, s, o, N=n_pad)
    got = o[:N].view(torch.int16).cpu().numpy().astype(np.uint16)
    ref = cpu_ref(codes, sc)
    nan_got = (got & 0x7F80) == 0x7F80
    nan_ref = (ref & 0x7F80) == 0x7F80
    # NaN payloads are not meaningful; compare NaN-ness there, bits elsewhere.
    both_nan = nan_got & nan_ref & ((got & 0x7F) != 0) & ((ref & 0x7F) != 0)
    diff = np.nonzero((got != ref) & ~both_nan)[0]
    if len(sys.argv) > 1:  # dump raw bits for a chip-to-chip compare
        np.save(sys.argv[1], got)
    for j in diff[:40]:
        print(f"  byte=0x{codes[j]:02x} scale={sc[j]} got=0x{got[j]:04x} ref=0x{ref[j]:04x}")
    print(f"ENGRAM_FP8_DECODE diffs={len(diff)}/{N}")
    ordinary = sc != 0
    ordinary &= (sc != 1) & (sc != 2) & (sc != 254) & (sc != 255)
    print(f"  of which at ordinary scales: {int(ordinary[diff].sum())}")
    return 0 if len(diff) == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
