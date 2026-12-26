#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""DS4.1 RoPE cos/sin table with correctly rounded math, next to the numpy builder the repo uses today.

Why: `build_exact_dsv4_cos_sin_cache(_mlite)` (rl/zero-mismatch-rl, vllm/model_executor/xvendor_dsv41/loader.py and
integrations/mlite/vllm_overlay/xvendor_dispatch.py) calls np.power, math.log, np.cos, np.sin. Their last bits come from the
host's libm or from numpy's SIMD kernels (AVX-512 SVML), so two hosts can build different FP32 tables.

What this script defines ("CR table"): same formula, same float64 inputs and float64 IEEE operations (+, -, *, /, clip,
which are bit-exact everywhere), but the three libm calls are replaced by correctly rounded results:
  pos_freq[j] = RN64(base ** (2j/dim))                      (mpmath, 300 bits)
  YaRN low/high = floor/ceil of the exact logarithm formula  (mpmath)
  x = t * inv_freq[j]                                        (one float64 IEEE multiply, as numpy does)
  cos/sin = RN32(cos(x)), RN32(sin(x))  of the float64 value x, rounded ONCE (no float64 detour)
then -0.0 -> +0.0 (mscale is 1.0 for V4.1; the script refuses any other value).

Usage:
  rope_cr.py check  [--positions N] [--procs P]     CR vs numpy (this host, default SIMD), both tables, prints counts + sha256
  rope_cr.py simd   [--positions N]                 numpy default vs numpy with AVX-512 dispatch disabled (a stand-in for another host)
  rope_cr.py dump   --out DIR [--positions N]       write CR tables (.npy float32 [N,64]) to DIR
No torch needed. CPU only.
"""
import argparse, hashlib, json, math, os, subprocess, sys, time
from multiprocessing import Pool

import numpy as np
from mpmath import mp
from mpmath.libmp import from_float, mpf_cos_sin, mpf_sub, mpf_sign, mpf_abs, round_nearest, to_float

DIM = 64
FACTOR, ORIG, BETA_FAST, BETA_SLOW = 16.0, 65536, 32.0, 1.0
TABLES = {  # name -> (base, scaling_factor); ratio-0 layers: plain theta 10000; compressed layers: theta 160000 + YaRN
    "plain_theta1e4": (10000.0, 1.0),
    "yarn_theta1.6e5": (160000.0, FACTOR),
}
MSCALE = 1.0
GUARD = 90  # bits for cos/sin evaluation


def rn64(x):
    return to_float(x._mpf_, rnd=round_nearest)


# ---------- the repo's builder, verbatim (loader.py:217-290), parameters passed in ----------
def _corr_dim_f64(num_rot, dim, base, maxpos):
    return (dim * math.log(maxpos / (num_rot * 2.0 * math.pi))) / (2.0 * math.log(base))


def _corr_range_f64(low_rot, high_rot, dim, base, maxpos):
    low = math.floor(_corr_dim_f64(low_rot, dim, base, maxpos))
    high = math.ceil(_corr_dim_f64(high_rot, dim, base, maxpos))
    return max(low, 0), min(high, dim - 1)


def inv_freq_numpy(base, scaling):
    idx = np.arange(0, DIM, 2, dtype=np.float64)
    pos_freqs = np.power(base, idx / float(DIM))
    return _finish_inv_freq(pos_freqs, base, scaling, _corr_range_f64(BETA_FAST, BETA_SLOW, DIM, base, ORIG))


def _finish_inv_freq(pos_freqs, base, scaling, rng):
    inv_freq_extrap = 1.0 / pos_freqs
    if scaling == 1.0:
        return inv_freq_extrap
    inv_freq_interp = 1.0 / (scaling * pos_freqs)
    low, high = rng
    high_f = float(high) + 0.001 if low == high else float(high)
    linear = (np.arange(DIM // 2, dtype=np.float64) - float(low)) / (high_f - float(low))
    ramp = np.clip(linear, 0.0, 1.0)
    mask = 1.0 - ramp
    return inv_freq_interp * (1.0 - mask) + inv_freq_extrap * mask


def numpy_rows(inv_freq, t0, t1):
    t = np.arange(t0, t1, dtype=np.float64)
    freqs = np.outer(t, inv_freq)
    cs = np.concatenate([(np.cos(freqs) * MSCALE).astype(np.float32), (np.sin(freqs) * MSCALE).astype(np.float32)], -1)
    cs[cs == 0.0] = 0.0
    return cs


# ---------- correctly rounded version ----------
def inv_freq_cr(base, scaling):
    mp.prec = 300
    idx = [float(i) for i in range(0, DIM, 2)]
    pos = np.array([rn64(mp.power(mp.mpf(base), mp.mpf(i) / DIM)) for i in idx], dtype=np.float64)

    def corr_dim(num_rot):
        return (DIM * mp.log(mp.mpf(ORIG) / (num_rot * 2 * mp.pi))) / (2 * mp.log(mp.mpf(base)))

    rng = (max(int(mp.floor(corr_dim(BETA_FAST))), 0), min(int(mp.ceil(corr_dim(BETA_SLOW))), DIM - 1))
    return _finish_inv_freq(pos, base, scaling, rng), pos, rng


def _rn32_pair(mpf_val, d64):
    """float32 nearest to the exact value; d64 = RN64(exact). Double rounding only matters if d64 is an exact float32 midpoint."""
    f = np.float32(d64)
    bits = np.float64(d64).view(np.uint64)
    if (int(bits) & 0x1FFFFFFF) == 0x10000000:  # d64 sits exactly on a float32 midpoint: decide with the exact value
        lo_hi = (np.nextafter(f, np.float32(0)), f) if abs(float(f)) > abs(d64) else (f, np.nextafter(f, np.float32(np.inf if d64 > 0 else -np.inf)))
        mag_lo, mag_hi = sorted(lo_hi, key=lambda v: abs(float(v)))
        mid = from_float(float(d64))
        above = mpf_sign(mpf_sub(mpf_abs(mpf_val), mpf_abs(mid), GUARD)) > 0
        return mag_hi if above else mag_lo, 1
    return f, 0


def cr_rows(args):
    inv_freq, t0, t1 = args
    mp.prec = GUARD
    n = t1 - t0
    out = np.empty((n, DIM), dtype=np.float32)
    ties = 0
    for i in range(n):
        t = float(t0 + i)
        for j in range(DIM // 2):
            x = t * float(inv_freq[j])  # float64 IEEE product, same as np.outer
            c, s = mpf_cos_sin(from_float(x), GUARD)
            for k, v in ((j, c), (DIM // 2 + j, s)):
                d = to_float(v, rnd=round_nearest)
                f, tie = _rn32_pair(v, d)
                ties += tie
                out[i, k] = f
    out[out == 0.0] = 0.0
    return out, ties


def chunks(n, step):
    return [(a, min(a + step, n)) for a in range(0, n, step)]


def compare(positions, procs):
    report = {}
    for name, (base, scaling) in TABLES.items():
        t_start = time.time()
        inv_np = inv_freq_numpy(base, scaling)
        inv_cr, pos_cr, rng = inv_freq_cr(base, scaling)
        pos_np = np.power(base, np.arange(0, DIM, 2, dtype=np.float64) / float(DIM))
        rng_np = _corr_range_f64(BETA_FAST, BETA_SLOW, DIM, base, ORIG)
        entry = {
            "pow_entries_differ": int((pos_np != pos_cr).sum()),
            "inv_freq_entries_differ": int((inv_np != inv_cr).sum()),
            "yarn_range_numpy": list(rng_np), "yarn_range_exact": list(rng),
        }
        h_np, h_cr = hashlib.sha256(), hashlib.sha256()
        diff = 0  # numpy-builder table vs CR table
        diff_cos_only = 0  # numpy cos/sin with the CR inv_freq vs CR table (isolates cos/sin)
        ties = 0
        first = []
        step = 2048
        with Pool(procs) as pool:
            for (a, b), (cr, tie) in zip(chunks(positions, step), pool.imap(cr_rows, [(inv_cr, a, b) for a, b in chunks(positions, step)])):
                ref = numpy_rows(inv_np, a, b)
                alt = numpy_rows(inv_cr, a, b)
                h_np.update(ref.tobytes()); h_cr.update(cr.tobytes())
                bad = ref != cr
                diff += int(bad.sum()); diff_cos_only += int((alt != cr).sum()); ties += tie
                if bad.any() and len(first) < 5:
                    for r, c in zip(*np.nonzero(bad)):
                        if len(first) < 5:
                            first.append({"pos": a + int(r), "col": int(c), "numpy": float(ref[r, c]), "cr": float(cr[r, c])})
        entry.update({
            "positions": positions, "entries": positions * DIM,
            "entries_differ_numpy_builder_vs_CR": diff,
            "entries_differ_numpy_cossin_only_vs_CR": diff_cos_only,
            "float32_midpoint_ties_resolved_with_exact_value": ties,
            "sha256_numpy_builder": h_np.hexdigest(), "sha256_CR": h_cr.hexdigest(),
            "first_differences": first, "seconds": round(time.time() - t_start, 1),
        })
        report[name] = entry
    return report


def dump_numpy(out, positions, name):
    base, scaling = TABLES[name]
    inv = inv_freq_numpy(base, scaling)
    arr = np.concatenate([numpy_rows(inv, a, b) for a, b in chunks(positions, 1 << 16)])
    np.save(out, arr)


def simd_compare(positions):
    here = os.path.dirname(os.path.abspath(__file__))
    tmp = os.path.join(here, "_rope_tmp"); os.makedirs(tmp, exist_ok=True)
    off = "AVX512F AVX512CD AVX512_SKX AVX512_CLX AVX512_CNL AVX512_ICL AVX512_SPR AVX512_KNL AVX512_KNM AVX2 FMA3 AVX"
    rep = {}
    for name in TABLES:
        files = {}
        for tag, env in (("default", {}), ("no_avx", {"NPY_DISABLE_CPU_FEATURES": off})):
            f = os.path.join(tmp, f"{name}_{tag}.npy"); files[tag] = f
            subprocess.run([sys.executable, __file__, "_dump_numpy", "--out", f, "--positions", str(positions), "--table", name],
                           env={**os.environ, **env}, check=True)
        a, b = np.load(files["default"], mmap_mode="r"), np.load(files["no_avx"], mmap_mode="r")
        rep[name] = {"entries": int(a.size), "entries_differ_default_vs_avx_disabled": int((a != b).sum())}
        for f in files.values(): os.remove(f)
    os.rmdir(tmp)
    return rep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["check", "simd", "dump", "_dump_numpy"])
    ap.add_argument("--positions", type=int, default=1 << 20)
    ap.add_argument("--procs", type=int, default=32)
    ap.add_argument("--out"); ap.add_argument("--table")
    a = ap.parse_args()
    if a.cmd == "check":
        print(json.dumps(compare(a.positions, a.procs), indent=1))
    elif a.cmd == "simd":
        print(json.dumps(simd_compare(a.positions), indent=1))
    elif a.cmd == "_dump_numpy":
        dump_numpy(a.out, a.positions, a.table)
    elif a.cmd == "dump":
        os.makedirs(a.out, exist_ok=True)
        for name, (base, scaling) in TABLES.items():
            inv, _, _ = inv_freq_cr(base, scaling)
            with Pool(a.procs) as pool:
                parts = [r[0] for r in pool.imap(cr_rows, [(inv, x, y) for x, y in chunks(a.positions, 2048)])]
            np.save(os.path.join(a.out, f"rope_cr_{name}.npy"), np.concatenate(parts))


if __name__ == "__main__":
    main()
