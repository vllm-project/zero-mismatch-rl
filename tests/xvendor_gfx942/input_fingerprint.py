#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""CPU-only fingerprint of the host-side input generators the contract test uses.

The test draws every input from numpy default_rng(20261208) (one stream, in
order) and builds the RoPE table with numpy cos/sin in float64. A different
numpy (Generator algorithms are not version-stable, NEP 19) or a different
libm/SIMD path for cos/sin would change inputs, and so digests, without any
kernel being wrong. This prints hashes of those generators so two hosts can
be compared. It does not replay the exact draw sequence of the test.
"""
import hashlib
import platform

import numpy as np


def h(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()[:16]


rng = np.random.default_rng(20261208)
codes = np.array([b for b in range(256) if (b & 0x7F) != 0x7F], dtype=np.uint8)
out = {
    "numpy": np.__version__,
    "python": platform.python_version(),
    "machine": platform.machine(),
    "rng_choice": h(rng.choice(codes, size=(64, 1024)).astype(np.uint8)),
    "rng_integers": h(rng.integers(123, 132, size=(64, 32), dtype=np.uint8)),
    "rng_normal_f32": h(rng.normal(0.0, 0.5, size=(4096,)).astype(np.float32)),
    "rng_uniform_f32": h(rng.uniform(0.5, 1.5, size=(4096,)).astype(np.float32)),
}
L = 600
ang = np.outer(np.arange(L + 16), 1.0 / (160000.0 ** (np.arange(0, 64, 2) / 64.0)))
out["cos_sin_f32"] = h(np.concatenate([np.cos(ang), np.sin(ang)], axis=1).astype(np.float32))
for k, v in out.items():
    print(f"{k:16s} {v}")
