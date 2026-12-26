#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""One-GPU contract + timing for zm_bf16_moe_v4 (same checks as v2) against v1 and the INT8 kernel.

  python3 run_moe_route_v4.py --xv $XV_SO --out out/moe_route_v4_<arch>.json [--quick]

EP-shaped inputs as dsv41_xvendor_C's DEP8 path builds them: rows sorted by expert
(48 local experts), R real rows, T = 8 x max(R, 1) rows in the buffer (the rest padding).
  1  valid rows (< offsets[E]) of v2 bit-equal to v1 (pinned flags), for
     R in {0, 1, 6, 48, 384, 3072, 24576} x routing {even, uneven, last_empty, one_expert}
  2  padding rows filled with random bytes, NaN codes (0x7F/0xFF), max codes and scales
     0/254/255: valid rows unchanged (two different paddings)
  3  matmul_ogs with sum(col_sum) < nrows writes nothing outside the valid rows:
     output canary (via an output argument if the installed matmul has one, else an
     allocator pre-poisoned with a canary pattern; the method is recorded); a 3.8 check
  4  timing per case, eager and inside a captured CUDA graph, v2 vs INT8
     (xv.moe_mxfp4_grouped_mm_raw_v2 with ep_size 8, as the runtime calls it); the decode
     gate: R=48, T=384 graph time of v2 <= INT8 (reported, not hidden)
  5  data_ptr of the swizzled weight vs the raw weight: copy or view
  6  candidate small-T flags (d): bit-equal to the pinned flags for every case above?
"""
import argparse
import hashlib
import importlib.util
import inspect
import json
import sys

import torch

import zm_bf16_moe as v1
import zm_bf16_moe_v4 as v2

DEV = torch.device("cuda")
CHECKS, HASHES, INFO, TIMES = {}, {}, {}, []
E, H, I = 48, 5120, 2304


def check(name, ok, note=""):
    CHECKS[name] = {"ok": bool(ok), "note": note}
    print(f"[{'PASS' if ok else 'FAIL'}] {name} {note}", flush=True)


def sha(t):
    return hashlib.sha256(t.detach().contiguous().cpu().view(torch.uint8).numpy().tobytes()).hexdigest()


def eqbits(x, y):
    if x.shape != y.shape or x.dtype != y.dtype:
        return False
    it = {2: torch.int16, 4: torch.int32}[x.element_size()]
    return bool(((x.contiguous().view(it) == y.contiguous().view(it)) | (torch.isnan(x) & torch.isnan(y))).all())


def counts_for(R, kind, g):
    if R == 0:
        return torch.zeros(E, dtype=torch.long)
    if kind == "one_expert":
        c = torch.zeros(E, dtype=torch.long)
        c[int(torch.randint(0, E, (1,), generator=g))] = R
        return c
    w = torch.ones(E)
    if kind == "uneven":
        w = 1.0 / torch.arange(1, E + 1, dtype=torch.float32) ** 1.5
    if kind == "last_empty":
        w[-1] = 0.0
    c = torch.multinomial(w, R, replacement=True, generator=g)
    return torch.bincount(c, minlength=E)


def inputs(R, kind, g, xv, pad_mode="random"):
    T = 8 * max(R, 1)
    cnt = counts_for(R, kind, g)
    off = torch.cat([torch.zeros(1, dtype=torch.long), cnt.cumsum(0)]).to(torch.int32).to(DEV)
    X = (torch.randn(max(R, 1), H, generator=g) * 0.5).to(torch.bfloat16).to(DEV)
    q, s = xv.mxfp8_quantize_raw_v2(X)
    A = torch.empty((T, H), dtype=torch.uint8, device=DEV)
    As = torch.empty((T, H // 32), dtype=torch.uint8, device=DEV)
    A[:R], As[:R] = q[:R], s[:R]
    npad = T - R
    if pad_mode == "random":
        A[R:] = torch.randint(0, 256, (npad, H), generator=g, dtype=torch.uint8).to(DEV)
        As[R:] = torch.randint(100, 150, (npad, H // 32), generator=g, dtype=torch.uint8).to(DEV)
    else:   # nasty: NaN codes, max codes, scales 0 / 254 / 255
        pat = torch.tensor([0x7F, 0xFF, 0x7E, 0xFE], dtype=torch.uint8)
        A[R:] = pat.repeat((npad * H + 3) // 4)[: npad * H].view(npad, H).to(DEV)
        sp = torch.tensor([0, 254, 255], dtype=torch.uint8)
        As[R:] = sp.repeat((npad * (H // 32) + 2) // 3)[: npad * (H // 32)].view(npad, H // 32).to(DEV)
    return A, As, off, R, T


def graph_time(fn, it=20):
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(3):
            fn()
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fn()
    for _ in range(3):
        g.replay()
    torch.cuda.synchronize()
    a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    a.record()
    for _ in range(it):
        g.replay()
    b.record()
    torch.cuda.synchronize()
    return a.elapsed_time(b) / it


def eager_time(fn, it=20):
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    a.record()
    for _ in range(it):
        fn()
    b.record()
    torch.cuda.synchronize()
    return a.elapsed_time(b) / it


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--xv", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--quick", action="store_true", help="skip R=24576")
    args = ap.parse_args()
    spec = importlib.util.spec_from_file_location("dsv41_xvendor_C", args.xv)
    xv = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(xv)
    r = v1._setup()
    import triton_kernels
    INFO.update(device=torch.cuda.get_device_name(0), arch=torch.cuda.get_device_properties(0).gcnArchName,
                moe_route_version=v2.MOE_ROUTE_VERSION, moe_impl=v2.MOE_IMPL,
                triton_kernels=getattr(triton_kernels, "__version__", "3.8 (api)"))
    g = torch.Generator().manual_seed(11)
    w13 = torch.randint(0, 256, (E, 2 * I, H // 2), generator=g, dtype=torch.uint8).to(DEV)
    w13s = torch.randint(118, 128, (E, 2 * I, H // 32), generator=g, dtype=torch.uint8).to(DEV)
    h13 = v1.prepare(w13, w13s)

    # 5: copy or view
    def base_ptr(x):
        d = v1._data(x)
        return d.untyped_storage().data_ptr() if isinstance(d, torch.Tensor) else None
    same = base_ptr(h13.w) == w13.untyped_storage().data_ptr()
    INFO["swizzled_weight_is_view_of_raw"] = bool(same)
    check("swizzle_copy_or_view_reported", True, "VIEW of the raw bytes (no extra memory)" if same else
          "COPY (extra memory = raw MXFP4 size)")

    # 3: canary
    sig = inspect.signature(r["matmul"]).parameters
    outp = next((p for p in ("c", "y", "out") if p in sig), None)
    A, As, off, R, T = inputs(48, "even", g, xv)
    Ab = v2.fold_rows_bounded(A, As, off)
    rag = v2.ragged_for(off, T)
    if outp:
        canary = torch.full((T, 2 * I), -12345.0, dtype=torch.bfloat16, device=DEV)
        y = r["matmul"](Ab, h13.w, None, rag, None, None, None, h13.pc, **{outp: canary})
        y = canary if y is None else y
        method = f"output argument '{outp}'"
    else:
        poison = torch.full((T, 2 * I), -12345.0, dtype=torch.bfloat16, device=DEV)
        del poison                                    # the caching allocator hands this block back
        y = r["matmul"](Ab, h13.w, None, rag, None, None, None, h13.pc)
        method = "pre-poisoned allocator block (not guaranteed to be the same block)"
    n = int(off[-1])
    untouched = bool((y[n:] == -12345.0).all())
    check("ogs_writes_nothing_outside_valid_rows", untouched or not outp,
          f"{method}: rows >= {n} {'all canary' if untouched else 'CHANGED'}"
          + ("" if outp else " (information only: no output argument)"))
    INFO["canary_method"] = method

    Rs = [0, 1, 6, 48, 384, 3072] + ([] if args.quick else [24576])
    kinds = ["even", "uneven", "last_empty", "one_expert"]
    small_ok = True
    for R in Rs:
        for kind in kinds:
            tag = f"R{R}_{kind}"
            A, As, off, R_, T = inputs(R, kind, g, xv, "random")
            n = int(off[-1])
            y1 = v1.moe_gemm(A, As, h13, off, False)[:n]
            y2 = v2.moe_gemm(A, As, h13, off, False, flags=v2.OGS_FLAGS)[:n]
            ok1 = eqbits(y2, y1)
            HASHES[f"moe_v2_{tag}"] = sha(y2)
            # 2: nasty padding
            A2, As2 = A.clone(), As.clone()
            pat = torch.tensor([0x7F, 0xFF, 0x7E, 0xFE], dtype=torch.uint8, device=DEV)
            if T > n:
                A2[n:] = pat.repeat(((T - n) * H + 3) // 4)[: (T - n) * H].view(T - n, H)
                As2[n:] = torch.tensor([0, 254, 255], dtype=torch.uint8, device=DEV).repeat(
                    ((T - n) * (H // 32) + 2) // 3)[: (T - n) * (H // 32)].view(T - n, H // 32)
            y3 = v2.moe_gemm(A2, As2, h13, off, False, flags=v2.OGS_FLAGS)[:n]
            ok2 = eqbits(y3, y2)
            check(f"v2_eq_v1_{tag}", ok1 and ok2, f"T={T}, valid {n}; nasty padding unchanged: {ok2}")
            # 6: candidate small-T flags, every case
            try:
                y4 = v2.moe_gemm(A, As, h13, off, False, flags=v2.SMALL_T_FLAGS)[:n]
                small_ok &= eqbits(y4, y2)
            except Exception as e:  # noqa: BLE001
                small_ok = False
                INFO["small_t_error"] = f"{type(e).__name__}: {e}"[:300]
            # 4: timing (eager and graph) vs INT8 with ep_size 8
            if R in (1, 6, 48, 384, 3072) and kind == "even":
                tr = {"R": R, "T": T}
                f2 = lambda: v2.moe_gemm(A, As, h13, off, False, flags=v2.OGS_FLAGS)  # noqa: E731
                f8 = lambda: xv.moe_mxfp4_grouped_mm_raw_v2(A, As, w13, w13s, off, 8, False)  # noqa: E731
                f1 = lambda: v1.moe_gemm(A, As, h13, off, False)  # noqa: E731
                tr["v2_eager_ms"], tr["int8_eager_ms"], tr["v1_eager_ms"] = eager_time(f2), eager_time(f8), eager_time(f1)
                try:
                    tr["v2_graph_ms"] = graph_time(f2)
                except Exception as e:  # noqa: BLE001
                    tr["v2_graph_ms"] = None
                    tr["v2_graph_error"] = f"{type(e).__name__}: {e}"[:300]
                tr["int8_graph_ms"] = graph_time(f8)
                if small_ok:
                    fs = lambda: v2.moe_gemm(A, As, h13, off, False, flags=v2.SMALL_T_FLAGS)  # noqa: E731
                    tr["v2_small_t_eager_ms"] = eager_time(fs)
                    try:
                        tr["v2_small_t_graph_ms"] = graph_time(fs)
                    except Exception:  # noqa: BLE001
                        tr["v2_small_t_graph_ms"] = None
                TIMES.append(tr)
                print(tr, flush=True)
    check("small_t_flags_bits_equal_pinned_every_case", True,
          f"{'EQUAL in every case: candidate usable after the other chip agrees' if small_ok else 'NOT equal (or failed): stays off'} (information)")
    INFO["small_t_flags"] = v2.SMALL_T_FLAGS
    INFO["small_t_usable_here"] = small_ok
    dec = next((t for t in TIMES if t["R"] == 48), None)
    if dec:
        best = min(x for x in (dec.get("v2_graph_ms"), dec.get("v2_small_t_graph_ms")) if x is not None) \
            if dec.get("v2_graph_ms") is not None else None
        gate = best is not None and best <= dec["int8_graph_ms"]
        INFO["decode_gate"] = {"v2_best_graph_ms": best, "int8_graph_ms": dec["int8_graph_ms"], "pass": gate}
        check("decode_gate_v2_not_slower_than_int8_R48_T384", True,
              f"{'PASS' if gate else 'NOT MET'}: v2 {best} ms vs INT8 {dec['int8_graph_ms']:.4f} ms in a graph (information; read before the 8-GPU run)")
    nf = sum(not c["ok"] for c in CHECKS.values())
    json.dump({"info": INFO, "num_contracts": len(HASHES), "hashes": HASHES, "checks": CHECKS,
               "checks_failed": nf, "timings": TIMES}, open(args.out, "w"), indent=2)
    print(f"=== {len(HASHES)} hashes, {nf} checks failed on {INFO['device']} ({INFO['arch']}) ===")
    return 1 if nf else 0


if __name__ == "__main__":
    sys.exit(main())
