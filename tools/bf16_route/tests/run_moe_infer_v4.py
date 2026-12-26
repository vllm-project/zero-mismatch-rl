#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""One-GPU contracts for zm_bf16_moe_v4 the way vLLM runs it: under torch.inference_mode(),
offsets created inside it, through the overlay op torch.ops.zmbf16.moe_ogs
(tools/bf16_route/overlay/xv_moe_ogs_switch.py), eager and in captured graphs.

  PYTHONPATH=$REPO/tools/bf16_route/overlay:$REPO/tools/bf16_route \
  python3 run_moe_infer_v4.py --xv $XV_SO --out out/moe_infer_v4_<arch>.json

Reference: zm_bf16_moe v1 (no cache) in normal mode on the same inputs, valid rows.
  i0 v3 under inference mode with inference offsets raises exactly
     "Inference tensors do not track version counter" (the failure that v4 fixes; run only if zm_bf16_moe_v3.py is importable)
  i1 v4 via the op, gate_up then down (same offsets object, as runtime.py): right bits;
     no cache entry is left; the rebuild counter grew by 2
  i2 offsets changed in place inside inference mode between the two calls: right bits
  i3 offsets changed by a custom kernel (Triton copy) between the two calls: right bits
     (the v3 hole is closed for inference tensors)
  i4 two graphs captured inside inference mode (two op calls each), replayed alternately:
     each its own counts; then new routing copied into g1's static buffers: new counts
  i5 eager op calls between graph replays: right bits
  i6 handle made in inference mode; refresh() with new weights called OUTSIDE inference
     mode (as an RL reload RPC may be): no error, and output equals a fresh prepare
  i7 normal (non-inference) offsets still use the v3 cache path (one entry, dropped after
     its second use): unchanged behaviour
"""
import argparse
import importlib.util
import json
import sys

import torch
import triton
import triton.language as tl

import zm_bf16_moe as v1
try:
    import zm_bf16_moe_v3 as v3        # earlier version, optional (only for i0)
except ImportError:
    v3 = None
import zm_bf16_moe_v4 as v4
import xv_moe_ogs_switch as sw          # registers torch.ops.zmbf16.moe_ogs (imports zm_bf16_moe_v4)

DEV = torch.device("cuda")
E, H, I = 48, 5120, 2304
CHECKS, INFO = {}, {}


def check(name, ok, note=""):
    CHECKS[name] = {"ok": bool(ok), "note": note}
    print(f"[{'PASS' if ok else 'FAIL'}] {name} {note}", flush=True)


def eqbits(x, y):
    if x.shape != y.shape:
        return False
    return bool(((x.view(torch.int16) == y.view(torch.int16)) | (torch.isnan(x) & torch.isnan(y))).all())


@triton.jit
def _copy_i32(S, D, n, B: tl.constexpr):
    o = tl.arange(0, B)
    tl.store(D + o, tl.load(S + o, mask=o < n), mask=o < n)


def make(R, kind, g, xv):
    """Built on the CPU generator, moved to the GPU in whatever mode the caller is in."""
    T = 8 * max(R, 1)
    if kind == "even":
        cnt = torch.bincount(torch.randint(0, E, (R,), generator=g), minlength=E)
    else:
        cnt = torch.zeros(E, dtype=torch.long)
        cnt[int(torch.randint(0, E, (1,), generator=g))] = R
    off = torch.cat([torch.zeros(1, dtype=torch.long), cnt.cumsum(0)]).to(torch.int32).to(DEV)
    X = (torch.randn(T, H, generator=g) * 0.5).to(torch.bfloat16).to(DEV)
    A, As = xv.mxfp8_quantize_raw_v2(X)
    return A.contiguous(), As.contiguous(), off


def ref(A, As, h, off):
    with torch.inference_mode(False):
        A, As, off = A.clone(), As.clone(), off.clone()
        n = int(off[-1])
        return v1.moe_gemm(A, As, h, off, False)[:n].clone()


def op(A, As, W, Ws, off):
    return torch.ops.zmbf16.moe_ogs(A, As, W, Ws, off, False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--xv", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    spec = importlib.util.spec_from_file_location("dsv41_xvendor_C", args.xv)
    xv = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(xv)
    v1._setup()
    INFO.update(device=torch.cuda.get_device_name(0), arch=torch.cuda.get_device_properties(0).gcnArchName,
                moe_route_version=v4.MOE_ROUTE_VERSION, moe_impl=v4.MOE_IMPL, torch=torch.__version__)
    g = torch.Generator().manual_seed(9)
    w = torch.randint(0, 256, (E, 2 * I, H // 2), generator=g, dtype=torch.uint8).to(DEV)
    ws = torch.randint(118, 128, (E, 2 * I, H // 32), generator=g, dtype=torch.uint8).to(DEV)
    h_ref = v1.prepare(w, ws)          # normal-mode handle for the references
    R = 48

    with torch.inference_mode():
        # i0: the v3 failure, reproduced
        A, As, off = make(R, "even", g, xv)
        assert off.is_inference()
        hv3 = v1.prepare(w, ws)
        if v3 is None:
            INFO["i0"] = "skipped: zm_bf16_moe_v3 not present"
        else:
            try:
                v3.clear_cache()
                v3.moe_gemm(A, As, hv3, off, False)
                check("i0_v3_raises_on_inference_offsets", False, "no error raised")
            except RuntimeError as e:
                msg = str(e)
                check("i0_v3_raises_on_inference_offsets", "Inference tensors do not track version counter" in msg, msg[:120])

        # i1: the op, gate_up then down with the same offsets object
        v4.clear_cache()
        c0 = v4.STATS_V4["rebuilds_inference"]
        y1 = op(A, As, w, ws, off)
        y2 = op(A, As, w, ws, off)
        n = int(off[-1])
        r = ref(A, As, h_ref, off)
        check("i1_op_inference_right_bits_no_cache",
              eqbits(y1[:n], r) and eqbits(y2[:n], r) and v4._ENTRY["ragged"] is None
              and v4.STATS_V4["rebuilds_inference"] - c0 == 2)

        # i2: in-place change inside inference mode between the two calls
        A2, As2, off2 = make(R, "one", g, xv)
        op(A, As, w, ws, off)
        off.copy_(off2)
        y = op(A2, As2, w, ws, off)
        check("i2_inplace_change_in_inference_right_bits", eqbits(y[: int(off2[-1])], ref(A2, As2, h_ref, off2)))

        # i3: custom-kernel write between the two calls
        A, As, off = make(R, "even", g, xv)
        op(A, As, w, ws, off)
        _copy_i32[(1,)](off2, off, off.numel(), B=64)
        y = op(A2, As2, w, ws, off)
        check("i3_custom_kernel_write_right_bits", eqbits(y[: int(off2[-1])], ref(A2, As2, h_ref, off2)))

        # i4/i5: graphs captured inside inference mode
        bufs, outs, graphs = [], [], []
        for kind in ("even", "one"):
            bufs.append(list(make(R, kind, g, xv)))
        for b in bufs:
            s = torch.cuda.Stream()
            s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s):
                for _ in range(2):
                    op(b[0], b[1], w, ws, b[2])
                    op(b[0], b[1], w, ws, b[2])
            torch.cuda.current_stream().wait_stream(s)
            gr = torch.cuda.CUDAGraph()
            with torch.cuda.graph(gr):
                o1 = op(b[0], b[1], w, ws, b[2])
                o2 = op(b[0], b[1], w, ws, b[2])
            graphs.append(gr)
            outs.append((o1, o2))
        refs = [ref(b[0], b[1], h_ref, b[2]) for b in bufs]
        ok = True
        for k in (0, 1, 0, 1):
            graphs[k].replay()
            torch.cuda.synchronize()
            n = int(bufs[k][2][-1])
            ok &= eqbits(outs[k][0][:n], refs[k]) and eqbits(outs[k][1][:n], refs[k])
        check("i4_two_graphs_in_inference_alternating", ok)
        A3, As3, off3 = make(R, "one", g, xv)
        bufs[0][0].copy_(A3)
        bufs[0][1].copy_(As3)
        bufs[0][2].copy_(off3)
        graphs[0].replay()
        torch.cuda.synchronize()
        n = int(off3[-1])
        r3 = ref(A3, As3, h_ref, off3)
        check("i4_replay_uses_new_counts", eqbits(outs[0][0][:n], r3) and eqbits(outs[0][1][:n], r3))
        ok = True
        for k in (0, 1):
            graphs[1 - k].replay()
            e1 = op(bufs[k][0], bufs[k][1], w, ws, bufs[k][2])
            graphs[1 - k].replay()
            e2 = op(bufs[k][0], bufs[k][1], w, ws, bufs[k][2])
            torch.cuda.synchronize()
            n = int(bufs[k][2][-1])
            rk = ref(bufs[k][0], bufs[k][1], h_ref, bufs[k][2])
            ok &= eqbits(e1[:n], rk) and eqbits(e2[:n], rk)
        check("i5_eager_between_replays", ok)

        # i6 part 1: a handle made in inference mode (as the overlay makes it in vLLM's profiling run)
        hinf = v4.prepare(w, ws)
        INFO["handle_is_inference"] = bool(v1._data(hinf.w).is_inference())

    # i6 part 2: refresh outside inference mode with new weights
    w_new = torch.randint(0, 256, w.shape, generator=g, dtype=torch.uint8).to(DEV)
    ws_new = torch.randint(118, 128, ws.shape, generator=g, dtype=torch.uint8).to(DEV)
    try:
        v4.refresh(hinf, w_new, ws_new)
        A, As, off = make(R, "even", g, xv)
        n = int(off[-1])
        y = v4.moe_gemm(A, As, hinf, off, False)[:n]
        r = v1.moe_gemm(A, As, v1.prepare(w_new, ws_new), off, False)[:n]
        check("i6_refresh_outside_inference_mode", eqbits(y, r), f"handle inference={INFO['handle_is_inference']}")
    except RuntimeError as e:
        check("i6_refresh_outside_inference_mode", False, str(e)[:120])
    try:
        v3_err = None
        v1.refresh(hinf, w_new, ws_new)
    except RuntimeError as e:
        v3_err = str(e)[:120]
    INFO["v1_refresh_outside_inference_error"] = v3_err

    # i7: normal tensors keep the v3 cache behaviour
    A, As, off = make(R, "even", g, xv)
    v4.clear_cache()
    v4.moe_gemm(A, As, h_ref, off, False)
    one = v4._ENTRY["uses"] == 1 and v4._ENTRY["ragged"] is not None
    y = v4.moe_gemm(A, As, h_ref, off, False)
    n = int(off[-1])
    check("i7_normal_mode_v3_cache_unchanged", one and v4._ENTRY["ragged"] is None
          and eqbits(y[:n], v1.moe_gemm(A, As, h_ref, off, False)[:n]))

    nf = sum(not c["ok"] for c in CHECKS.values())
    json.dump({"info": INFO, "checks": CHECKS, "checks_failed": nf}, open(args.out, "w"), indent=2)
    print(f"=== {nf} checks failed on {INFO['device']} ({INFO['arch']}) ===")
    return 1 if nf else 0


if __name__ == "__main__":
    sys.exit(main())
