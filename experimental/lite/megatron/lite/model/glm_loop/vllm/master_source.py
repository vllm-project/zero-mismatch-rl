# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Master source of the full-weight export: the fp32 ``W0`` of every merged LoRA target, made from the checkpoint's
e4m3 codes and UE8M0 scale bytes (1x32). The export serves ``Qk(W0 + Δ)``; ``θ0 := Qk(W0)`` must be the checkpoint bytes.

- ``grid``: ``W0 = DQ = code · S``.
- ``jitter``: ``W0 = q0·S + j·S`` with ``j`` fixed per element inside the code's rounding cell (units of the
  scale): ``j = ((lo - q0) + u·(hi - lo))·SHRINK``, ``u`` in [0, 1) from a keyed hash of the flat element index
  (key: seed and a 64-bit hash of the tensor name), so the bytes are the same on CPU and GPU and are regenerated,
  never stored. Cells reach half-way
  to the neighbouring codes; +0 owns [0, up), -0 owns (dn, 0]; ±448 have no outward half, so ``W0`` never reaches
  the 464 rescale rule.
"""
from __future__ import annotations

import hashlib

import torch

SHRINK = 0.9998  # fixed: every accepted value must keep W0 strictly inside its cell in fp32
_CHUNK = 1 << 22  # elements per generation step (bounds the int64 and fp32 temporaries)
_M64 = (1 << 64) - 1


def _signed(v: int) -> int:
    v &= _M64
    return v - (1 << 64) if v >> 63 else v


_MIX = tuple(_signed(v) for v in (0x9E3779B97F4A7C15, 0xBF58476D1CE4E5B9, 0x94D049BB133111EB))


def _shr(z: torch.Tensor, k: int) -> torch.Tensor:
    return (z >> k) & ((1 << (64 - k)) - 1)  # logical shift of int64 lanes


def _splitmix64(x: torch.Tensor) -> torch.Tensor:
    z = x + _MIX[0]
    z = (z ^ _shr(z, 30)) * _MIX[1]
    z = (z ^ _shr(z, 27)) * _MIX[2]
    return z ^ _shr(z, 31)


def _cells() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Per e4m3 code (index = byte): value q0 and jitter cell [lo, hi] in scale units."""
    vals = torch.arange(256, dtype=torch.uint8).view(torch.float8_e4m3fn).float()
    finite = torch.isfinite(vals)
    grid = torch.unique(vals[finite])  # sorted; +0 and -0 are one entry
    i = torch.searchsorted(grid, torch.where(finite, vals, 0.0))
    up, dn = grid[(i + 1).clamp(max=len(grid) - 1)], grid[(i - 1).clamp(min=0)]  # ±448: itself (no outward half)
    hi = torch.where(finite, (vals + up) / 2, vals)
    lo = torch.where(finite, (vals + dn) / 2, vals)
    lo[0x00] = 0.0  # +0
    hi[0x80] = 0.0  # -0
    return vals, lo, hi


_CELLS = _cells()
_UNIFORM = None


def _uniform_impl(start: torch.Tensor, n: int, key: torch.Tensor) -> torch.Tensor:
    """``start`` and ``key``: 0-d int64 tensors (data, not compile-time constants: one graph for every tensor name
    and chunk, dynamic only in ``n``)."""
    idx = torch.arange(n, dtype=torch.int64, device=key.device) + start
    z = _splitmix64(_splitmix64(idx) ^ key)
    return _shr(z, 40).to(torch.float32) * 2.0**-24


class GridMaster:
    name = "grid"

    def base(self, name: str, codes: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
        from .payload import expand_scale

        return codes.float() * expand_scale(scale)

    def provenance(self) -> dict:
        return {"source": self.name}


class JitterMaster:
    name = "jitter"

    def __init__(self, seed: int):
        if isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed < 1 << 63:
            raise ValueError(f"jitter master seed must be an int in [0, 2**63); got {seed!r}")
        self.seed = seed

    def key(self, name: str) -> int:
        """Stream key of tensor ``name``: 8-byte blake2b of the name keyed by the seed."""
        h = hashlib.blake2b(name.encode(), key=self.seed.to_bytes(8, "little"), digest_size=8).digest()
        return _signed(int.from_bytes(h, "little"))

    def uniform(self, name: str, start: int, n: int, device) -> torch.Tensor:
        """u in [0, 1) (24 bits, exact in fp32) of the elements ``start .. start + n - 1`` of tensor ``name``:
        top 24 bits of splitmix64(splitmix64(index) ^ key). On GPU the integer hash is one compiled kernel (integer
        ops and an exact int -> fp32 conversion: the same bytes as the eager path); once per process the compiled
        kernel is checked against the eager one on the device, and a difference is fail-stop."""
        global _UNIFORM
        key = torch.tensor(self.key(name), dtype=torch.int64, device=device)
        first = torch.tensor(start, dtype=torch.int64, device=device)
        if key.device.type != "cuda":
            return _uniform_impl(first, n, key)
        if _UNIFORM is None:
            compiled = torch.compile(_uniform_impl, dynamic=True, fullgraph=True)
            big, neg = torch.tensor((1 << 62) + 3, device=key.device), torch.tensor(-(1 << 63) + 5, device=key.device)
            probe = (big, 4099, neg)
            for args in ((first, n, key), probe):
                if not torch.equal(compiled(*args), _uniform_impl(*args)):
                    raise RuntimeError("the compiled jitter hash differs from the eager hash on this platform")
            _UNIFORM = compiled
        return _UNIFORM(first, n, key)

    def base(self, name: str, codes: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
        from .payload import expand_scale

        rows, cols = codes.shape
        dev = codes.device
        vals, lo, hi = (t.to(dev) for t in _CELLS)
        shrink = torch.tensor(SHRINK, dtype=torch.float32, device=dev)
        b = codes.view(torch.uint8)
        out = torch.empty((rows, cols), dtype=torch.float32, device=dev)
        step = max(1, _CHUNK // max(cols, 1))
        for r0 in range(0, rows, step):
            cc = b[r0:r0 + step].long()
            s = expand_scale(scale[r0:r0 + step])
            q0, low = vals[cc], lo[cc]
            u = self.uniform(name, r0 * cols, cc.numel(), dev).view(cc.shape)
            j = ((low - q0) + u * (hi[cc] - low)) * shrink
            out[r0:r0 + step] = q0 * s + j * s
        return out

    def provenance(self) -> dict:
        return {"source": self.name, "seed": self.seed, "shrink": SHRINK, "generator": "blake2b-splitmix64-v3",
                "cells": "e4m3-half-v1"}


def make_master(source: str, seed: int | None = None):
    if source == "grid":
        if seed is not None:
            raise ValueError("the grid master takes no seed")
        return GridMaster()
    if source == "jitter":
        if seed is None:
            raise ValueError("the jitter master needs master_seed")
        return JitterMaster(seed)
    raise ValueError(f"master_source must be 'grid' or 'jitter'; got {source!r}")


def theta0_mismatches(master, tensors, device) -> dict:
    """``Qk(W0)`` against the checkpoint codes for ``(name, codes, scale)`` triples, through the export's own
    quantizer. Returns the counts and the first mismatching tensor (None if all match)."""
    from .payload import requantize_keep

    out = {"tensors": 0, "codes": 0, "mismatched": 0, "first": None}
    for name, codes, scale in tensors:
        codes, scale = codes.to(device), scale.to(device)
        q, s = requantize_keep(master.base(name, codes, scale), scale)
        bad = int((q.view(torch.uint8) != codes.view(torch.uint8)).sum()) + int(not torch.equal(s, scale))
        out["tensors"] += 1
        out["codes"] += codes.numel()
        out["mismatched"] += bad
        if bad and out["first"] is None:
            out["first"] = name
    return out
