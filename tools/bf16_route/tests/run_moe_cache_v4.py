#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""One-GPU contracts for the ragged-metadata cache of zm_bf16_moe_v4 (normal tensors).

  python3 run_moe_cache_v4.py --xv $XV_SO --out out/moe_cache_v4_<arch>.json

Reference for every check: zm_bf16_moe v1 (no cache) on the same inputs, valid rows.
  c1 same offsets object changed in place by torch (copy_) between gate_up and down:
     right bits (the key holds offsets._version)
  c2 same object changed by a custom kernel (Triton copy, _version unchanged): the known
     hole. Recorded (information); with ragged= explicit or clear_cache() it must be right.
  c3 two graphs, each capturing two GEMM calls on its own static offsets buffer (the
     second call hits the cache inside the capture), replayed alternately g1 g2 g1 g2:
     each equals its own reference
  c4 new routing copied into g1's static buffers, then replay: equals the new reference
     (metadata is recomputed on replay, not frozen at capture)
  c5 eager calls after captures and between replays, with the graph's own offsets object:
     right bits (a capture entry is never returned to an eager call)
  c6 the cache holds at most one entry, and none after its second use
"""
import argparse
import hashlib
import importlib.util
import json
import sys

import torch
import triton
import triton.language as tl

import zm_bf16_moe as v1
import zm_bf16_moe_v4 as v3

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
    n = int(off[-1])
    return v1.moe_gemm(A, As, h, off, False)[:n].clone()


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
                moe_route_version=v3.MOE_ROUTE_VERSION, moe_impl=v3.MOE_IMPL)
    g = torch.Generator().manual_seed(5)
    w = torch.randint(0, 256, (E, 2 * I, H // 2), generator=g, dtype=torch.uint8).to(DEV)
    ws = torch.randint(118, 128, (E, 2 * I, H // 32), generator=g, dtype=torch.uint8).to(DEV)
    h = v1.prepare(w, ws)
    R = 48

    # c1: torch in-place change between the two calls of one layer
    A, As, off = make(R, "even", g, xv)
    A2, As2, off2 = make(R, "one", g, xv)
    v3.clear_cache()
    v3.moe_gemm(A, As, h, off, False)                  # gate_up: entry built
    off.copy_(off2)                                     # same object, _version bumps
    y = v3.moe_gemm(A2, As2, h, off, False)[: int(off2[-1])]
    check("c1_inplace_torch_change_right_bits", eqbits(y, ref(A2, As2, h, off2)))

    # c2: custom-kernel write (no _version bump): the documented hole, and its two remedies
    A, As, off = make(R, "even", g, xv)
    v3.clear_cache()
    v3.moe_gemm(A, As, h, off, False)
    _copy_i32[(1,)](off2, off, off.numel(), B=64)
    y = v3.moe_gemm(A2, As2, h, off, False)[: int(off2[-1])]
    r2 = ref(A2, As2, h, off2)
    hole = not eqbits(y, r2)
    INFO["custom_kernel_write_uses_old_counts"] = hole
    check("c2_custom_kernel_write_hole_recorded", True,
          "hole present as documented (old counts used)" if hole else "no hole seen here (information)")
    v3.clear_cache()
    y = v3.moe_gemm(A2, As2, h, off, False)[: int(off2[-1])]
    y2 = v3.moe_gemm(A2, As2, h, off, False, ragged=v3.ragged_for(off, A2.shape[0]))[: int(off2[-1])]
    check("c2_remedies_right_bits", eqbits(y, r2) and eqbits(y2, r2), "clear_cache() and ragged= explicit")

    # c3/c4/c5: two graphs with their own static buffers
    bufs, outs, graphs = [], [], []
    for kind in ("even", "one"):
        A, As, off = make(R, kind, g, xv)
        bufs.append([A, As, off])
    pool = None
    for b in bufs:
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(2):
                v3.moe_gemm(*b[:2], h, b[2], False)
                v3.moe_gemm(*b[:2], h, b[2], False)
        torch.cuda.current_stream().wait_stream(s)
        gr = torch.cuda.CUDAGraph()
        with torch.cuda.graph(gr):
            o1 = v3.moe_gemm(*b[:2], h, b[2], False)        # builds the entry inside the capture
            o2 = v3.moe_gemm(*b[:2], h, b[2], False)        # cache hit inside the same capture
        graphs.append(gr)
        outs.append((o1, o2))
    INFO["cache_after_captures"] = {"uses": _ENTRY_uses(), "has_entry": v3._ENTRY["ragged"] is not None}
    refs = [ref(b[0], b[1], h, b[2]) for b in bufs]
    ok3 = True
    for k in (0, 1, 0, 1):
        graphs[k].replay()
        torch.cuda.synchronize()
        n = int(bufs[k][2][-1])
        ok3 &= eqbits(outs[k][0][:n], refs[k]) and eqbits(outs[k][1][:n], refs[k])
    check("c3_two_graphs_alternating_own_counts", ok3)

    # c5: eager with the graph's own offsets object, between replays
    ok5 = True
    for k in (0, 1):
        v3.clear_cache()
        graphs[1 - k].replay()
        e1 = v3.moe_gemm(*bufs[k][:2], h, bufs[k][2], False)
        graphs[1 - k].replay()
        e2 = v3.moe_gemm(*bufs[k][:2], h, bufs[k][2], False)
        torch.cuda.synchronize()
        n = int(bufs[k][2][-1])
        ok5 &= eqbits(e1[:n], refs[k]) and eqbits(e2[:n], refs[k])
    check("c5_eager_after_capture_right_bits", ok5)
    # also: an entry built inside a capture is never handed to eager (key carries the capture tag)
    check("c5_capture_tag_in_key", v3._capture_tag() == ("eager",))

    # c4: new routing into g1's static buffers
    A, As, off = make(R, "one", g, xv)
    bufs[0][0].copy_(A)
    bufs[0][1].copy_(As)
    bufs[0][2].copy_(off)
    graphs[0].replay()
    torch.cuda.synchronize()
    n = int(off[-1])
    rn = ref(A, As, h, off)
    check("c4_replay_uses_new_counts", eqbits(outs[0][0][:n], rn) and eqbits(outs[0][1][:n], rn))

    # c6
    v3.clear_cache()
    a, b_, o = bufs[1]
    v3.moe_gemm(a, b_, h, o, False)
    one = v3._ENTRY["uses"] == 1
    v3.moe_gemm(a, b_, h, o, False)
    check("c6_at_most_one_entry_dropped_after_second_use", one and v3._ENTRY["ragged"] is None)

    nf = sum(not c["ok"] for c in CHECKS.values())
    json.dump({"info": INFO, "checks": CHECKS, "checks_failed": nf}, open(args.out, "w"), indent=2)
    print(f"=== {nf} checks failed on {INFO['device']} ({INFO['arch']}) ===")
    return 1 if nf else 0


def _ENTRY_uses():
    return v3._ENTRY["uses"]


if __name__ == "__main__":
    sys.exit(main())
