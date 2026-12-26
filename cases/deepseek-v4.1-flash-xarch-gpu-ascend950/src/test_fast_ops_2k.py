"""Verify 0-bit-diff parity & speed of upgraded fast ops (packed Ozaki, Triton zero-FMA, fused FP4 gate+up,
and vectorized 2K sparse_attn_xarch with S=700 > index_topk=512) on GPU vs Ascend 950DT!"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch

import dsv41_xarch_ops as xo


def _sha(t: torch.Tensor) -> str:
    c = t.detach().cpu().contiguous()
    raw = c.view(torch.uint8).numpy().tobytes()
    return hashlib.sha256(raw).hexdigest()


def _det_bf16(shape: tuple[int, ...], seed: int, dev: torch.device) -> torch.Tensor:
    n = 1
    for s in shape:
        n *= s
    idx = np.arange(n, dtype=np.int64)
    val = ((idx * 1103515245 + seed * 12345) & 0xFFFF).astype(np.float32) / 32768.0 - 1.0
    return torch.from_numpy(val.reshape(shape)).to(torch.bfloat16).to(dev)


def _det_u8(shape: tuple[int, ...], lo: int, hi: int, seed: int, dev: torch.device) -> torch.Tensor:
    n = 1
    for s in shape:
        n *= s
    idx = np.arange(n, dtype=np.int64)
    val = (lo + ((idx * 2654435761 + seed * 97) % (hi - lo))).astype(np.uint8)
    return torch.from_numpy(val.reshape(shape)).to(dev)


def _sync(dev: torch.device) -> None:
    if dev.type == "cuda":
        torch.cuda.synchronize()
    elif dev.type == "npu":
        torch.npu.synchronize()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", choices=["cuda", "npu"], required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    if args.backend == "npu":
        import torch_npu  # noqa: F401
        dev = torch.device("npu:0")
        torch.npu.set_device(dev)
    else:
        dev = torch.device("cuda:0")
        torch.cuda.set_device(dev)

    res = {"backend": args.backend, "has_cuda_triton": xo._HAS_CUDA_TRITON_OZAKI, "hashes": {}, "timings_ms": {}}

    # 1. Packed Ozaki vs ozaki_matmul_bf16 (M=32 decode, K=5120, N=8192)
    a32 = _det_bf16((32, 5120), 11, dev)
    w_dense = _det_bf16((8192, 5120), 22, dev)
    y_ref = xo.ozaki_matmul_bf16(a32, w_dense, out_dtype=torch.bfloat16)
    packed = xo.ozaki_pack_weight_chunked(w_dense, max_n_chunk=16384)
    y_pack = xo.ozaki_matmul_packed(a32, packed, out_dtype=torch.bfloat16)
    assert _sha(y_ref) == _sha(y_pack), "ozaki_matmul_packed != ozaki_matmul_bf16!"
    # Batch invariance: B=32 vs B=1
    y_b1 = xo.ozaki_matmul_packed(a32[17:18], packed, out_dtype=torch.bfloat16)
    assert _sha(y_b1) == _sha(y_pack[17:18]), "Batch invariance failed!"
    res["hashes"]["packed_ozaki_b32"] = _sha(y_pack)

    _sync(dev)
    t0 = time.time()
    for _ in range(10):
        xo.ozaki_matmul_packed(a32, packed, out_dtype=torch.bfloat16)
    _sync(dev)
    res["timings_ms"]["packed_ozaki_32x5120x8192"] = round((time.time() - t0) * 100.0, 2)

    # 2. Fused FP4 gate+up vs separate
    x_e = _det_bf16((8, 5120), 33, dev)
    w1_u8 = _det_u8((2304, 2560), 0, 255, 44, dev)
    w1_s = _det_u8((2304, 160), 118, 126, 45, dev)
    w3_u8 = _det_u8((2304, 2560), 0, 255, 46, dev)
    w3_s = _det_u8((2304, 160), 118, 126, 47, dev)
    g_sep = xo.linear_fp4_xarch(x_e, w1_u8, w1_s, out_dtype=torch.float32)
    u_sep = xo.linear_fp4_xarch(x_e, w3_u8, w3_s, out_dtype=torch.float32)
    g_fus, u_fus = xo.linear_fp4_gate_up_xarch(x_e, w1_u8, w1_s, w3_u8, w3_s, out_dtype=torch.float32)
    assert _sha(g_sep) == _sha(g_fus) and _sha(u_sep) == _sha(u_fus), "fused gate+up mismatch!"
    res["hashes"]["fused_fp4_gate"] = _sha(g_fus)
    res["hashes"]["fused_fp4_up"] = _sha(u_fus)

    _sync(dev)
    t0 = time.time()
    for _ in range(10):
        xo.linear_fp4_gate_up_xarch(x_e, w1_u8, w1_s, w3_u8, w3_s, out_dtype=torch.float32)
    _sync(dev)
    res["timings_ms"]["fused_fp4_gate_up_8x5120x4608"] = round((time.time() - t0) * 100.0, 2)

    # 3. Vectorized sparse_attn_xarch at S=700 (>512!) — Prefill vs Decode bit-exactness & speed
    S = 700
    H, D = 64, 512
    q_p = _det_bf16((1, S, H, D), 55, dev)
    kv_win = _det_bf16((1, S, D), 56, dev)
    kv_comp = _det_bf16((1, S, D), 57, dev)
    kv_cat = torch.cat([kv_win, kv_comp], dim=1)  # [1, 1400, 512]
    sink = torch.linspace(-2.0, 2.0, H, dtype=torch.float32, device=dev)

    # Build window (128) + compressed top-512 indices with mixed -1s (testing t=0, t=50, t=699!)
    win_idxs = torch.full((1, S, 128), -1, dtype=torch.int32, device=dev)
    comp_idxs = torch.full((1, S, 512), -1, dtype=torch.int32, device=dev)
    for t in range(S):
        lo = max(0, t - 127)
        cnt = t - lo + 1
        win_idxs[0, t, :cnt] = torch.arange(lo, t + 1, dtype=torch.int32, device=dev)
        c_cnt = min(t + 1, 512)
        comp_idxs[0, t, :c_cnt] = S + torch.arange(0, c_cnt, dtype=torch.int32, device=dev)
    topk_idxs = torch.cat([win_idxs, comp_idxs], dim=-1)  # [1, 700, 640]

    _sync(dev)
    t0 = time.time()
    o_prefill = xo.sparse_attn_xarch(q_p, kv_cat, sink, topk_idxs, D ** -0.5, chunk_t=4)
    _sync(dev)
    res["timings_ms"]["sparse_attn_prefill_S700_K640"] = round((time.time() - t0) * 1000.0, 2)
    res["hashes"]["sparse_attn_S700"] = _sha(o_prefill)

    # Compare decode at t=0, t=50, t=699 against prefill!
    for t_chk in [0, 50, 699]:
        o_dec = xo.sparse_attn_xarch(
            q_p[:, t_chk : t_chk + 1], kv_cat, sink, topk_idxs[:, t_chk : t_chk + 1], D ** -0.5, chunk_t=4
        )
        assert _sha(o_dec[0, 0]) == _sha(o_prefill[0, t_chk]), f"Prefill != Decode at t={t_chk}!"
    res["prefill_decode_S700_exact"] = True

    _sync(dev)
    t0 = time.time()
    for _ in range(32):
        xo.sparse_attn_xarch(q_p[:, 699:700], kv_cat, sink, topk_idxs[:, 699:700], D ** -0.5, chunk_t=4)
    _sync(dev)
    res["timings_ms"]["sparse_attn_decode_B32_K640"] = round((time.time() - t0) * 1000.0, 2)

    Path(args.out).write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2), flush=True)


if __name__ == "__main__":
    main()
