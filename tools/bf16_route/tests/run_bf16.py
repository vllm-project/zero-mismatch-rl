#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""BF16 route (target A): contracts, instruction dump and timing, one GPU, inside
the vLLM v0.33 image with the INT8 extension dsv41_xvendor_C.

  python3 run_bf16.py --xv $XV_SO --out out/bf16_<arch>.json [--parts dense,ogs]

Dense (part "dense"): MXFP8 weights folded to BF16 once at load (exact), activations
quantized with the INT8 route's own quantizer (xv.mxfp8_quantize_raw_v2) and folded
to BF16 (exact) -- option (a) -- then ONE pinned config of vLLM's batch-invariant
Triton kernel matmul_kernel_persistent (no hipBLASLt). Option (b) skips the
activation quantization (timing only, information).

MoE (part "ogs"): vLLM's TRITON_UNFUSED backend (triton_kernels matmul_ogs,
MXFP4 weights, BF16 activations) through vllm's own triton_kernel_moe_forward, with
pinned opt_flags and the same (strided) scale layout on both chips. Probe grade:
the triton_kernels API differs between 3.5.1 / 3.6 / 3.8; errors are recorded.

Both parts: output hashes (compare across chips with tests/xvendor_gfx942/compare.py on
the "hashes" object), batch-invariance checks, tolerance vs an exact reference,
planted faults that must be caught, the MFMA instructions of every Triton kernel
compiled in this run (from a fresh TRITON_CACHE_DIR), and timings.
"""
import argparse
import glob
import hashlib
import json
import os
import re
import sys
import tempfile
import time

# a fresh Triton cache so the instruction dump sees exactly this run's kernels
os.environ["TRITON_CACHE_DIR"] = tempfile.mkdtemp(prefix="zm_triton_cache_")

import importlib.util  # noqa: E402

import torch  # noqa: E402
import triton  # noqa: E402
import triton.language as tl  # noqa: E402

DEV = torch.device("cuda")
U = 2.0 ** -24
CHECKS, HASHES, INFO, TIMES = {}, {}, {}, []


def check(name, ok, note=""):
    CHECKS[name] = {"ok": bool(ok), "note": note}
    print(f"[{'PASS' if ok else 'FAIL'}] {name} {note}", flush=True)


def sha(t):
    t = t.detach().contiguous().cpu()
    return hashlib.sha256(t.view(torch.uint8).numpy().tobytes()).hexdigest()


def load_xv(path):
    spec = importlib.util.spec_from_file_location("dsv41_xvendor_C", path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def timeit(fn, it=20):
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


from zm_bf16_dense import (E4M3, e8m0, fold, check_weight_scales, _quant_fold_kernel, quant_fold,  # noqa: E402,F401
                          DENSE_CFG, DENSE_CFG_SMALL, bf16_gemm, e4m3_table)


def quant_fold_contract(xv, g):
    """Bit equality of quant_fold(x) with fold(xv.mxfp8_quantize_raw_v2(x))."""
    cases = {}
    K = 4096
    cases["realistic"] = gen_act(512, K, "realistic", g)
    cases["adversarial"] = gen_act(512, K, "adversarial", g)
    x = torch.randn(64, K, generator=g)
    blk = x.view(64, K // 32, 32)
    blk[0] = 0.0                                                   # zero blocks
    blk[1, :, 5] = float("nan")                                    # NaN in every block of row 1
    blk[2, :, 7] = float("inf")                                    # +inf
    blk[3, :, 9] = float("-inf")                                   # -inf
    blk[4] *= 1e-35                                                # below the 1e-30 floor
    blk[5] *= 1e-38                                                # BF16 subnormals
    blk[6] *= 3e38                                                 # near the top
    vals = torch.tensor([448.0, 447.0, 464.0, 480.0, 2.0 ** -6, 2.0 ** -7, 2.0 ** -9, 2.0 ** -10,
                         1.5 * 2.0 ** -10, 3 * 2.0 ** -11, 1.0625, 1.1875, -0.0, 0.0])
    blk[7, :, :len(vals)] = vals                                   # rounding ties and boundaries
    blk[7, :, -1] = 448.0                                          # keep amax = 448 (scale 2^0... per rule)
    cases["specials"] = x.to(torch.bfloat16).to(DEV)
    allbits = torch.arange(65536, dtype=torch.int32).to(torch.int16).view(torch.bfloat16)
    cases["all_bf16"] = allbits.view(-1, K).to(DEV)                # every BF16 bit pattern
    tot_bad = 0
    for name, xx in cases.items():
        aq, as_ = xv.mxfp8_quantize_raw_v2(xx)
        ref = fold(aq, as_)
        got = quant_fold(xx)
        e, d, n = eqbits(got.float(), ref.float())
        tot_bad += d + n
        check(f"quant_fold_bits_{name}", e, f"{d} value diffs, {n} NaN-position diffs of {xx.numel()}")
    return tot_bad


def gen_dense(N, K, mode, g):
    """MXFP8 weights (codes + 32x32 scales) and BF16 activations.
    mode realistic: scales 110..130, Student-t activations.
    mode adversarial: weight scales alternating per 32x32 block between 105..112
    and 128..135 (2^16..2^30 apart), activations with per-block magnitudes
    2^-40..2^20 and zero blocks, and exact cancellation: dense_part mirrors the
    first c columns of W into the next c and negates the activations there, so
    those 2c terms cancel exactly in every output. Sums stay inside FP32, so the
    tolerance is checked on (nearly) every output. The extreme scales [3, 19] and
    [230, 246] are tested by the fold-exactness check alone (dense_fold_extremes)."""
    codes = torch.randint(0, 256, (N, K), generator=g, dtype=torch.int32)
    codes = torch.where((codes & 0x7F) == 0x7F, codes & 0xF0, codes).to(torch.uint8)
    nb = K // 32
    if mode == "realistic":
        ws = torch.randint(110, 131, ((N + 31) // 32, nb), generator=g, dtype=torch.int32)
    else:
        lo, hi = (3, 20), (230, 247)
        if mode == "adversarial":
            lo, hi = (105, 113), (128, 136)
        ws = torch.where(torch.rand(((N + 31) // 32, nb), generator=g) < 0.5,
                         torch.randint(lo[0], lo[1], ((N + 31) // 32, nb), generator=g),
                         torch.randint(hi[0], hi[1], ((N + 31) // 32, nb), generator=g))
    return codes.to(DEV), ws.to(torch.uint8).to(DEV)


def mirror_cols(K):
    """Columns [0, c) are mirrored into [c, 2c) for exact cancellation; c is a multiple of 32."""
    return min(256, (K // 2) // 32 * 32)


def eqbits(x, y):
    """Bitwise equality with NaN payloads canonicalized (positions must match).
    Returns (equal, number of differing non-NaN elements, NaN-position mismatches)."""
    if x.shape != y.shape:
        return False, -1, -1
    if x.dtype != y.dtype:
        return False, -1, -1
    it = {1: torch.int8, 2: torch.int16, 4: torch.int32, 8: torch.int64}[x.element_size()]   # same-width view: shape kept
    xi, yi = x.contiguous().view(it), y.contiguous().view(it)
    xn, yn = torch.isnan(x), torch.isnan(y)
    nanpos = int((xn != yn).sum())
    diff = int(((xi != yi) & ~xn & ~yn).sum())
    return diff == 0 and nanpos == 0, diff, nanpos


def gen_act(M, K, mode, g):
    z = torch.randn(M, K, generator=g)
    if mode == "realistic":   # Student-t, 4 dof, from the seeded generator: z / sqrt(chi2_4 / 4)
        chi2 = (torch.randn(4, M, K, generator=g) ** 2).sum(0)
        x = z / torch.sqrt(chi2 / 4)
    else:
        x = z
    if mode == "adversarial":
        blk = x.view(M, K // 32, 32)
        mag = torch.exp2(torch.randint(-40, 21, (M, K // 32, 1), generator=g).float())
        blk.mul_(mag)
        blk[:, 3::7] = 0.0                                  # zero blocks (not in the mirrored range)
        c = mirror_cols(K)
        x[:, c:2 * c] = -x[:, 0:c]                          # cancellation (W mirrored in dense_part)
    return x.to(torch.bfloat16).to(DEV)


def dense_part(xv):
    g = torch.Generator().manual_seed(1234)
    shapes = [(4096, 5120), (5120, 4096), (300, 2048), (33, 96)]
    Ms = [1, 2, 7, 31, 63, 64, 65, 127, 128, 129, 255, 256, 257, 511, 513, 1023, 1025, 2047, 2049, 4095, 4096]
    # planted: the load-time range check rejects 2 and 247
    for bad in (2, 247):
        try:
            check_weight_scales(torch.tensor([[bad]], dtype=torch.uint8), "planted")
            check(f"dense_planted_scale_{bad}_rejected", False)
        except ValueError:
            check(f"dense_planted_scale_{bad}_rejected", True)
    quant_fold_contract(xv, g)
    small_ok = {k: True for k in DENSE_CFG_SMALL}
    # fold exactness at the extreme scales [3, 19] and [230, 246] (no GEMM: sums overflow there)
    Wc, Ws = gen_dense(256, 1024, "extremes", g)
    check_weight_scales(Ws, "extremes")
    W = fold(Wc, Ws, 32)
    wv = (E4M3.to(DEV)[Wc.long()] * e8m0(Ws).repeat_interleave(32, 1).repeat_interleave(32, 0)[:256])
    check("dense_fold_extremes_exact", bool((W.double() == wv).all()), f"scales {int(Ws.min())}..{int(Ws.max())}")
    for (N, K) in shapes:
        for mode in ("realistic", "adversarial"):
            tag = f"dense_n{N}_k{K}_{mode}"
            Wc, Ws = gen_dense(N, K, mode, g)
            if mode == "adversarial":       # mirror columns [0, c) into [c, 2c) (codes and scale blocks)
                c = mirror_cols(K)
                Wc[:, c:2 * c] = Wc[:, 0:c]
                Ws[:, c // 32:2 * c // 32] = Ws[:, 0:c // 32]
            check_weight_scales(Ws, tag)
            W = fold(Wc, Ws, 32)                                       # [N, K] bf16, exact
            # fold exactness (weights): bf16 value == fp64 value for every element
            wv = (E4M3.to(DEV)[Wc.long()] * e8m0(Ws).repeat_interleave(32, 1).repeat_interleave(32, 0)[:N])
            check(f"{tag}_weight_fold_exact", bool((W.double() == wv).all()))
            Mmax = 4096 if N >= 300 else 257
            X = gen_act(Mmax, K, mode, g)
            Aq, As = xv.mxfp8_quantize_raw_v2(X)                       # INT8 route's quantizer
            A = fold(Aq, As)                                           # exact (scales >= 19 from the quantizer floor)
            av = E4M3.to(DEV)[Aq.long()] * e8m0(As).repeat_interleave(32, 1)
            finite = torch.isfinite(av)
            same = bool((A.double()[finite] == av[finite]).all())
            nan_ok = bool(torch.isnan(A.double()[~finite]).all()) if (~finite).any() else True
            check(f"{tag}_act_fold_exact", same and nan_ok, f"act scales {int(As.min())}..{int(As.max())}")
            Wkn = W.t()
            full32 = bf16_gemm(A, Wkn, torch.float32)
            full16 = bf16_gemm(A, Wkn, torch.bfloat16)
            HASHES[tag + "_bf16"] = sha(full16)
            HASHES[tag + "_f32"] = sha(full32)
            # tolerance vs exact (fp64), derived bound: any order/grouping of the MFMA
            # accumulation with RNE or truncation onto 2^(P-24) gives per K-term error
            # <= 2u * sum|a w|; K terms: |err| <= 2K u sum|a w| (+ fp64 reference error)
            exact = A.double() @ W.double().t()
            sabs = A.double().abs() @ W.double().abs().t()
            bound = 2 * K * U * sabs + K * 2.0 ** -52 * sabs + K * 2.0 ** -149
            # FP32 overflow is legitimate behaviour, not an error: compare where the
            # exact sum and every partial (<= sum|a w|) fit in FP32
            ok_rows = torch.isfinite(exact) & (sabs < 3.0e38)
            INFO[f"{tag}_outputs_beyond_fp32"] = int((~ok_rows).sum())
            err = (full32.double() - exact).abs()
            bad = int(((err > bound) & ok_rows).sum())
            frac = float((err[ok_rows] / bound[ok_rows].clamp_min(1e-300)).max()) if ok_rows.any() else 0.0
            checked = int(ok_rows.sum())
            canc = float(((exact.abs() / sabs.clamp_min(1e-300))[ok_rows & (sabs > 0)]).median()) if checked else 1.0
            INFO[f"{tag}_median_abs_sum_over_sum_abs"] = canc       # << 1 means heavy cancellation
            check(f"{tag}_tolerance", bad == 0 and checked >= 0.5 * exact.numel(),
                  f"bad {bad}/{checked} checked of {exact.numel()}, worst err/bound {frac:.3g}, median |sum|/sum|aw| {canc:.3g}")
            # planted fault: drop the largest product of the checked output with the largest sum|aw|
            idx = int(torch.where(ok_rows, sabs, torch.full_like(sabs, -1.0)).argmax())
            i0, j = idx // N, idx % N
            k = int((A[i0].double().abs() * W[j].double().abs()).argmax())
            fault = float(A[i0, k].double() * W[j, k].double())
            caught = abs((full32[i0, j].double() - fault) - exact[i0, j]) > bound[i0, j]
            big = abs(fault) > 2 * float(bound[i0, j])
            check(f"{tag}_planted_product_fault_caught", bool(caught and big),
                  f"output ({i0},{j}): |fault| {abs(fault):.3g} vs bound {float(bound[i0, j]):.3g}")
            # batch invariance: prefixes over every tile boundary, single rows, shuffled rows
            ok, ndiff, nnan, where = True, 0, 0, []
            def cmpb(a_, b_, lab):
                nonlocal ok, ndiff, nnan
                e, d, n = eqbits(a_, b_)
                ok &= e; ndiff += max(d, 0); nnan += max(n, 0)
                if not e:
                    where.append(lab)
            for M in [m for m in Ms if m <= Mmax]:
                cmpb(bf16_gemm(A[:M].contiguous(), Wkn, torch.float32), full32[:M], f"M{M}")
            for r in (0, Mmax // 2, Mmax - 1):
                cmpb(bf16_gemm(A[r:r + 1].contiguous(), Wkn, torch.float32), full32[r:r + 1], f"row{r}")
            perm = torch.randperm(Mmax, generator=g).to(DEV)
            cmpb(bf16_gemm(A[perm].contiguous(), Wkn, torch.float32), full32[perm], "shuffled")
            # small-M configs: bits must equal DENSE_CFG's for every M (all tile boundaries)
            for cname, cfg in DENSE_CFG_SMALL.items():
                if small_ok[cname] is not True:
                    continue
                try:
                    for M in [m for m in Ms if m <= Mmax]:
                        if not eqbits(bf16_gemm(A[:M].contiguous(), Wkn, torch.float32, cfg), full32[:M])[0]:
                            small_ok[cname] = f"differs at {tag} M={M}"
                            break
                except Exception as e:  # noqa: BLE001  a config that does not compile is not usable
                    small_ok[cname] = f"{type(e).__name__}: {e}"[:200]
            nan_out = int(torch.isnan(full32).sum())
            check(f"{tag}_alone_prefix_shuffled_eq_batched", ok,
                  f"bitwise (NaN payloads canonical); non-NaN diffs {ndiff}, NaN-position diffs {nnan}, NaN outputs {nan_out}; "
                  f"failing {where[:6]}; M in {[m for m in Ms if m <= Mmax]}")
            # planted order fault: the same pinned kernel with the K order reversed (same
            # values, different accumulation order) must change some FP32 output, or the
            # bitwise checks above could not see an order change
            rev = torch.arange(K - 1, -1, -1, device=DEV)
            other = bf16_gemm(A[:, rev].contiguous(), W[:, rev].t(), torch.float32)
            e, d, n = eqbits(other, full32)
            check(f"{tag}_planted_order_fault_visible", not e, f"K reversed: {d} FP32 outputs differ")
    for cname, ok in small_ok.items():
        check(f"dense_small_config_{cname}_bits_equal_big", True,
              f"{'EQUAL for every M, shape and mode: usable for M <= 64' if ok is True else 'not usable: ' + str(ok)} (information)")
        INFO[f"dense_small_config_{cname}_usable"] = ok is True
    # timing beside INT8 and torch.mm, bench_vs shapes
    for (N, K) in [(4096, 5120), (5120, 4096)]:
        Wc, Ws = gen_dense(N, K, "realistic", g)
        W = fold(Wc, Ws, 32)
        Wkn = W.t()
        for M in [1, 8, 64, 512, 4096]:
            X = gen_act(M, K, "realistic", g)
            r = {"op": f"dense_n{N}_k{K}", "M": M}
            r["int8_ms"] = timeit(lambda: xv.mxfp8_linear_bf16_raw_v2(X, Wc, Ws, 32))
            r["torch_mm_ms"] = timeit(lambda: torch.mm(X, Wkn))
            r["quant_ms"] = timeit(lambda: xv.mxfp8_quantize_raw_v2(X))
            Aq, As = xv.mxfp8_quantize_raw_v2(X)
            r["fold_torch_ms"] = timeit(lambda: fold(Aq, As))
            A = fold(Aq, As)
            r["gemm_pinned_ms"] = timeit(lambda: bf16_gemm(A, Wkn))
            r["a_quant_fold_gemm_ms"] = r["quant_ms"] + r["fold_torch_ms"] + r["gemm_pinned_ms"]
            r["quant_fold_fused_ms"] = timeit(lambda: quant_fold(X))
            r["a_fused_total_ms"] = r["quant_fold_fused_ms"] + r["gemm_pinned_ms"]
            if M <= 64:
                for cname, cfg in DENSE_CFG_SMALL.items():
                    if small_ok.get(cname) is True:
                        r[f"gemm_{cname}_ms"] = timeit(lambda: bf16_gemm(A, Wkn, torch.bfloat16, cfg))
            r["b_gemm_on_raw_x_ms"] = timeit(lambda: bf16_gemm(X, Wkn))
            TIMES.append(r)
            print(r, flush=True)


# --------------------------------------------------------------------- matmul_ogs
OGS_FLAGS = {"block_m": 32, "block_n": 64, "block_k": 256, "split_k": 1}   # = vLLM's own gfx950 pin (gpt_oss_triton_kernels_moe.py:489-497), used on both chips


def ogs_part(xv):
    """The two routed GEMMs of vLLM's TRITON_UNFUSED backend, called the way
    UnfusedOAITritonExperts.apply does for triton_kernels 3.8 (R v0.33.0
    experts/gpt_oss_triton_kernels_moe.py:1265-1340): make_routing_data(topk_ids,
    topk_weights, E) from the model's own top-k (DeepSeek-V4 routes with its own
    router, so triton_kernels.topk -- which needs a power-of-2 top-k -- is never
    used), then matmul(x, w1, ragged, gather) and matmul(act, w2, ragged). The
    activation is plain torch SiLU*up here (row-local, deterministic). vLLM's
    combine (index_add_ of the top-k rows) is NOT used: it adds with atomics, so its
    order is not fixed; the GEMM outputs are compared per (token, slot) instead,
    unscattered with the routing's own stable order."""
    from vllm.utils.import_utils import get_triton_kernels_version
    ver = get_triton_kernels_version()
    INFO["triton_kernels_version"] = ver
    if ver != "3.8":
        check("ogs_supported_triton_kernels_version", False, f"version {ver}: only the 3.8 call path is written")
        return
    import vllm.model_executor.layers.quantization.utils.mxfp4_utils as mu
    mu.should_use_cdna4_mx_scale_swizzle = lambda: False      # same (strided) scale layout on both chips
    from triton_kernels.matmul import FlexCtx, PrecisionConfig, matmul
    from triton_kernels.matmul_details.opt_flags import update_opt_flags_constraints
    import vllm.model_executor.layers.fused_moe.experts.gpt_oss_triton_kernels_moe as gk
    update_opt_flags_constraints(dict(OGS_FLAGS))              # after gk's import-time constraints
    INFO["ogs_opt_flags"] = OGS_FLAGS
    g = torch.Generator().manual_seed(99)
    E, H, I, topk = 48, 5120, 2304, 6
    w13 = torch.randint(0, 256, (E, 2 * I, H // 2), generator=g, dtype=torch.uint8).to(DEV)
    w13s = torch.randint(118, 128, (E, 2 * I, H // 32), generator=g, dtype=torch.uint8).to(DEV)
    w2 = torch.randint(0, 256, (E, H, I // 2), generator=g, dtype=torch.uint8).to(DEV)
    w2s = torch.randint(118, 128, (E, H, I // 32), generator=g, dtype=torch.uint8).to(DEV)
    a, af, asc = mu._swizzle_mxfp4(w13, w13s)
    b, bf, bsc = mu._swizzle_mxfp4(w2, w2s)
    pc13 = PrecisionConfig(**mu.mx_scale_kwargs(asc), flex_ctx=FlexCtx(rhs_data=af))
    pc2 = PrecisionConfig(**mu.mx_scale_kwargs(bsc), flex_ctx=FlexCtx(rhs_data=bf))

    INFO["ogs_weight_shapes"] = {"w13": list(getattr(a, "shape", [])), "w2": list(getattr(b, "shape", [])),
                                 "w13_raw": list(w13.shape), "w2_raw": list(w2.shape)}
    print("ogs weight shapes", INFO["ogs_weight_shapes"], flush=True)

    def gemms(x, ids, wts):
        rd, _, _ = gk.make_routing_data(ids, wts, E)
        inter = matmul(x, a, None, rd.ragged, None, rd.gather_tok, None, pc13)
        INFO.setdefault("ogs_inter_shape", list(inter.shape))
        gate, up = inter[:, :I], inter[:, I:]
        act = (torch.nn.functional.silu(gate.float()) * up.float()).to(torch.bfloat16)
        down = matmul(act, b, None, rd.ragged, None, None, None, pc2)
        # unscatter rows to (token, slot) order: row i belongs to flat slot order[i]
        order = torch.sort(ids.reshape(-1).clamp(min=0), stable=True)[1]
        out_i = torch.empty((ids.numel(), inter.shape[1]), dtype=inter.dtype, device=x.device)
        out_d = torch.empty((ids.numel(), down.shape[1]), dtype=down.dtype, device=x.device)
        out_i[order] = inter
        out_d[order] = down
        return out_i.view(ids.shape[0], topk, -1), out_d.view(ids.shape[0], topk, -1)

    def route(T, gg, kind="even"):
        """Top-6 ids from fixed logits. kind:
        even   : random logits;
        uneven : Zipf-like expert popularity (logit bias -1.5*log(rank)), so a few
                 experts get most rows; expert 5 never chosen (0 rows) and expert 7
                 chosen by exactly one (token, slot)."""
        logits = torch.randn(T, E, generator=gg)
        if kind == "uneven":
            logits += -1.5 * torch.log(torch.arange(1, E + 1, dtype=torch.float32))[None, :]
            logits[:, 5] = -1e9
            logits[:, 7] = -1e9
        w, ids = torch.topk(torch.softmax(logits, -1), topk, dim=-1)
        if kind == "uneven":
            ids[T // 2, topk - 1] = 7                                    # exactly one row for expert 7
        return ids.to(torch.int32).to(DEV), (w / w.sum(-1, keepdim=True)).to(DEV)

    T = 1024
    X = (torch.randn(T, H, generator=g) * 0.5).to(torch.bfloat16).to(DEV)
    ids, wts = route(T, g)
    fi, fd = gemms(X, ids, wts)
    def inv_checks(Xr, idr, wr, tagr):
        fi_, fd_ = gemms(Xr, idr, wr)
        HASHES[f"ogs_gate_up_{tagr}"] = sha(fi_)
        HASHES[f"ogs_down_{tagr}"] = sha(fd_)
        ok, where = True, []
        Tn = Xr.shape[0]
        for M in [m for m in (1, 2, 31, 32, 33, 63, 64, 65, 255, 513) if m <= Tn]:
            i2, d2 = gemms(Xr[:M].contiguous(), idr[:M].contiguous(), wr[:M].contiguous())
            e1, e2 = eqbits(i2, fi_[:M])[0], eqbits(d2, fd_[:M])[0]
            ok &= e1 and e2
            if not (e1 and e2):
                where.append(M)
        for r_ in (0, Tn // 2, Tn - 1):            # single rows alone (Tn//2 holds expert 7's only row when uneven)
            i2, d2 = gemms(Xr[r_:r_ + 1].contiguous(), idr[r_:r_ + 1].contiguous(), wr[r_:r_ + 1].contiguous())
            e = eqbits(i2, fi_[r_:r_ + 1])[0] and eqbits(d2, fd_[r_:r_ + 1])[0]
            ok &= e
            if not e:
                where.append(f"row{r_}")
        perm = torch.randperm(Tn, generator=g).to(DEV)
        i3, d3 = gemms(Xr[perm].contiguous(), idr[perm].contiguous(), wr[perm].contiguous())
        e = eqbits(i3, fi_[perm])[0] and eqbits(d3, fd_[perm])[0]
        ok &= e
        if not e:
            where.append("shuffled")
        cnt = torch.bincount(idr.reshape(-1).long(), minlength=E)
        check(f"ogs_{tagr}_alone_prefix_shuffled_eq_batched", ok,
              f"bitwise per (token, slot); failing {where}; rows per expert min {int(cnt.min())} max {int(cnt.max())}, "
              f"experts with 0 rows {int((cnt == 0).sum())}, with 1 row {int((cnt == 1).sum())}")
        return fi_, fd_

    inv_checks(X, ids, wts, "even_T1024")
    idu, wtu = route(T, g, "uneven")
    inv_checks(X, idu, wtu, "uneven_T1024")
    update_opt_flags_constraints({"block_m": 64, "block_n": 64, "block_k": 128, "split_k": 1})
    oi, od = gemms(X, ids, wts)
    INFO["ogs_other_config_changes_bits"] = not (eqbits(oi, fi)[0] and eqbits(od, fd)[0])
    update_opt_flags_constraints(dict(OGS_FLAGS))
    for tok in (8, 64, 512, 4096):
        Xt = (torch.randn(tok, H, generator=g) * 0.5).to(torch.bfloat16).to(DEV)
        it, wt = route(tok, g)
        rd, _, _ = gk.make_routing_data(it, wt, E)
        r = {"op": "moe_ogs_two_gemms", "tokens": tok, "experts_local": E}
        r["gate_up_ms"] = timeit(lambda: matmul(Xt, a, None, rd.ragged, None, rd.gather_tok, None, pc13))
        act = torch.zeros((tok * topk, I), dtype=torch.bfloat16, device=DEV)
        r["down_ms"] = timeit(lambda: matmul(act, b, None, rd.ragged, None, None, None, pc2))
        # the real INT8 kernel on the same routed rows, experts and weight bytes
        flat = it.reshape(-1).long()
        order = torch.sort(flat, stable=True)[1]
        cnt = torch.bincount(flat, minlength=E)
        off = torch.cat([torch.zeros(1, dtype=torch.long, device=DEV), cnt.cumsum(0)]).to(torch.int32)
        Ag = Xt[(order // topk)].contiguous()
        Aq, As = xv.mxfp8_quantize_raw_v2(Ag)
        r["int8_gate_up_ms"] = timeit(lambda: xv.moe_mxfp4_grouped_mm_raw_v2(Aq, As, w13, w13s, off, 1, False))
        Mq, Ms = xv.mxfp8_quantize_raw_v2(act)
        r["int8_down_ms"] = timeit(lambda: xv.moe_mxfp4_grouped_mm_raw_v2(Mq, Ms, w2, w2s, off, 1, False))
        TIMES.append(r)
        print(r, flush=True)
    INFO["ogs_note"] = ("tokens here route over all 48 experts (no EP); compare gate_up_ms/down_ms with "
                        "bench_vs.py's INT8 gate_up/down at the same token counts (it puts ~tokens*6/8 rows on 48 experts)")


# ------------------------------------------------------------ instruction dump
def mfma_dump():
    out = {}
    for f in glob.glob(os.path.join(os.environ["TRITON_CACHE_DIR"], "**", "*.amdgcn"), recursive=True):
        txt = open(f, errors="replace").read()
        name = os.path.basename(f)[:-7]
        mf = sorted(set(re.findall(r"\bv_mfma_\w+", txt)))
        scaled = [m for m in mf if any(s in m for s in ("scale", "f8f6f4", "fp8", "bf8", "i8"))]
        out[name] = {"mfma": mf, "non_bf16_mfma": scaled}
    INFO["triton_kernels_mfma"] = out
    bad = {k: v["non_bf16_mfma"] for k, v in out.items() if v["non_bf16_mfma"]}
    check("all_triton_mfma_are_bf16", not bad, json.dumps(bad)[:300] if bad else f"{len(out)} kernels")
    for k, v in out.items():
        print(f"  {k}: {v['mfma']}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--xv", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--parts", default="dense,ogs")
    args = ap.parse_args()
    xv = load_xv(args.xv)
    prop = torch.cuda.get_device_properties(0)
    INFO.update({"device": torch.cuda.get_device_name(0), "arch": prop.gcnArchName,
                 "torch": torch.__version__, "triton": triton.__version__, "dense_config": DENSE_CFG})
    for part in args.parts.split(","):
        t0 = time.time()
        try:
            {"dense": dense_part, "ogs": ogs_part}[part](xv)
        except Exception as e:  # noqa: BLE001  record and continue: one part failing must not hide the other
            import traceback
            tb = traceback.format_exc()
            INFO[f"{part}_traceback"] = tb[-3000:]
            print(tb, flush=True)
            check(f"{part}_part_ran", False, f"{type(e).__name__}: {e}"[:400])
        else:
            check(f"{part}_part_ran", True, f"{time.time() - t0:.0f}s")
    mfma_dump()
    nf = sum(not c["ok"] for c in CHECKS.values())
    json.dump({"info": INFO, "num_contracts": len(HASHES), "hashes": HASHES, "checks": CHECKS,
               "checks_failed": nf, "timings": TIMES}, open(args.out, "w"), indent=2)
    print(f"=== {len(HASHES)} hashes, {nf} checks failed on {INFO['device']} ({INFO['arch']}) ===")
    return 1 if nf else 0


if __name__ == "__main__":
    sys.exit(main())
