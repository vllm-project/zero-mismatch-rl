# SPDX-License-Identifier: Apache-2.0
"""Shared RoPE tables on the rollout side (decision 3: both sides load the same verified files).

The overlay (xvendor_dsv41) builds the cos/sin cache on the host with numpy in `loader.build_exact_dsv4_cos_sin_cache(rotary_emb,
device)`, and `patch.py` imports that function BY NAME (`from .loader import ... build_exact_dsv4_cos_sin_cache`), so both module
attributes must be replaced. install() does that, and keeps the original function as a self-check: on first use per parameter set it
builds the original table and requires its first `selfcheck_rows` rows (default 8,192 = the 8K cap) to equal the file table, so a
different YaRN parameter (e.g. max_position_embeddings 65,536 vs 1,048,576) or a different table cannot slip in silently.

Use (before the overlay installs, e.g. from a sitecustomize that runs after the overlay's own):
    import rope_rollout; rope_rollout.install("/path/to/rope")
Files: rope_cr_plain_theta1e4.npy, rope_cr_yarn_theta1.6e5.npy, ROPE_SHA256.json (made by tools/rope_cr.py dump; SHA-256 checked here).
CPU only to test; on the server it returns a float32 tensor on the requested device.
"""
import importlib
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import zm_rl_lib as Z  # noqa: E402

PACKAGES = ("vllm.model_executor.xvendor_dsv41", "xvendor_dsv41")
KINDS = {(10000.0, 1.0): "plain", (160000.0, 16.0): "yarn"}


def make_builder(orig, tables, selfcheck_rows=8192, log=print):
    checked = set()

    def build(rotary_emb, device):
        base = float(getattr(rotary_emb, "base", 10000.0))
        scaling = float(getattr(rotary_emb, "scaling_factor", 1.0))
        dim = int(getattr(rotary_emb, "rotary_dim", 64))
        kind = KINDS.get((base, scaling))
        if kind is None or dim != 64:
            raise RuntimeError(f"[zm rope] no shared table for base={base} scaling={scaling} dim={dim}")
        if (float(getattr(rotary_emb, "beta_fast", 32.0)), float(getattr(rotary_emb, "beta_slow", 1.0)),
                float(getattr(rotary_emb, "mscale", 1.0))) != (32.0, 1.0, 1.0):
            raise RuntimeError("[zm rope] beta_fast/beta_slow/mscale differ from the table's (32, 1, 1)")
        max_pos_orig = int(getattr(rotary_emb, "max_position_embeddings", 1048576))
        existing = getattr(rotary_emb, "cos_sin_cache", None)
        total = int(existing.shape[0]) if existing is not None and existing.ndim == 2 else int(round(max_pos_orig * scaling))
        table = tables[kind]
        if total > table.shape[0]:
            raise RuntimeError(f"[zm rope] cache of {total} positions is longer than the table ({table.shape[0]})")
        key = (kind, max_pos_orig)
        if key not in checked:
            ref = orig(rotary_emb, torch.device("cpu"))
            n = min(selfcheck_rows, total, ref.shape[0])
            bad = int((ref[:n].numpy() != np.asarray(table[:n])).sum())
            if bad:
                raise RuntimeError(f"[zm rope] original builder and the file table differ in {bad} entries over the first {n} "
                                   f"positions for {kind} (max_position_embeddings={max_pos_orig}): refusing")
            checked.add(key)
            log(f"[zm rope] {kind} table verified against the original builder over {n} positions")
        return torch.from_numpy(np.ascontiguousarray(table[:total])).to(device=device, dtype=torch.float32)

    return build


def install(rope_dir, selfcheck_rows=8192, log=print):
    tables = Z.load_rope_tables(rope_dir)             # SHA-256 of both files checked here
    done = 0
    for pkg in PACKAGES:
        try:
            loader = importlib.import_module(pkg + ".loader")
        except ImportError:
            continue
        orig = getattr(loader, "_zm_orig_build", None) or loader.build_exact_dsv4_cos_sin_cache
        new = make_builder(orig, tables, selfcheck_rows, log)
        loader._zm_orig_build = orig
        loader.build_exact_dsv4_cos_sin_cache = new
        try:
            patch = importlib.import_module(pkg + ".patch")
            patch.build_exact_dsv4_cos_sin_cache = new   # imported by name there
        except ImportError:
            pass
        done += 1
    if not done:
        raise RuntimeError("[zm rope] xvendor_dsv41 not importable: install after the overlay package is on PYTHONPATH")
    return done
