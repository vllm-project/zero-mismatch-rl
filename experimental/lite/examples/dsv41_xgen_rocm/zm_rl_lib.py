# SPDX-License-Identifier: Apache-2.0
"""zm_rl_lib: the pieces of the AMD RL driver that can be tested without a GPU.

Used by run_zm_rl.py. Needs only torch (CPU is enough), safetensors, zstandard; sparse_delta.py is the unchanged
codec (vllm#373 sparse_disk/2), unchanged.

Contents
  1. trainable-set selection            select_trainable()
  2. AdamW with FP32 master/m/v         ZmAdamW  (dense params: states sharded over ranks, ZeRO-1 style; experts: local)
  3. GRPO loss, global token mean       grpo_token_loss(), grpo_loss(), group_advantages()
  4. sequence sharding / micro-batches  shard_sequences(), make_microbatches(), cap check
  5. delta chain                        DeltaChain (export follows the previous export), replay_chain() (what a rollout does)
  6. RoPE table files                   load_rope_tables(), rope_table_for()
  7. AMD patches                        install_amd_patches()
Labels in comments: R = read in code, G = guess.
"""
from __future__ import annotations

import hashlib
import re
import json
import math
import os
import struct
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable

import torch

# ----------------------------------------------------------------------------------------------------------------
# 0. small helpers
# ----------------------------------------------------------------------------------------------------------------
SEQ_CAP_TOKENS = 8192  # the candidate-block pass is not implemented, so sequences are capped at 8K tokens


def u32h(v: float) -> str:
    return f"0x{struct.unpack('<I', struct.pack('<f', float(v)))[0]:08x}"


def h2f32(h: str) -> float:
    return struct.unpack("<f", struct.pack("<I", int(h, 16)))[0]


def f32_bits(t: torch.Tensor) -> list[str]:
    return [u32h(v) for v in t.detach().float().cpu().tolist()]


def is_expert_name(full_name: str) -> bool:
    return ".ffn.experts." in full_name  # same test as run_mlite_full552b_rl.py:exact_adamw_update_module


# ----------------------------------------------------------------------------------------------------------------
# 1. trainable set
# ----------------------------------------------------------------------------------------------------------------
@dataclass
class TrainableSpec:
    last_k_experts: int = 2        # routed experts of the last K layers are trained; 0 = dense only
    freeze_head: bool = True       # head frozen by default (also turns on chunked head replay, V/head.py:139)
    freeze_embed: bool = False


def iter_named_params(model) -> Iterable[tuple[str, torch.nn.Parameter]]:
    """Full release-style names, same prefixes the original driver used for its per-module updates."""
    for key, block in model.layers.items():
        for n, p in block.named_parameters():
            yield f"layers.{int(key)}.{n}", p
    for rname in ("embed", "norm", "head"):
        mod = getattr(model, rname, None)
        if mod is not None:
            for n, p in mod.named_parameters():
                yield f"{rname}.{n}", p
    for ekey, emod in getattr(model, "engrams", {}).items():
        for n, p in emod.named_parameters():
            yield f"engrams.{ekey}.{n}", p


def select_trainable(model, spec: TrainableSpec) -> dict[str, list[str]]:
    """Set requires_grad per the spec. Returns names by kind. Engram *tables* stay frozen (they are buffers/frozen already)."""
    layer_ids = sorted(int(k) for k in model.layers.keys())
    last = set(layer_ids[len(layer_ids) - spec.last_k_experts:]) if spec.last_k_experts > 0 else set()
    out = {"dense": [], "expert": [], "frozen": []}
    for name, p in iter_named_params(model):
        expert = is_expert_name(name)
        if expert:
            layer = int(name.split(".")[1])
            on = layer in last
        elif name.startswith("head."):
            on = not spec.freeze_head
        elif name.startswith("embed."):
            on = not spec.freeze_embed
        else:
            on = True
        if name.startswith("engrams.") and ".embed" in name:
            on = False  # frozen tables
        p.requires_grad_(bool(on))
        out["expert" if (on and expert) else "dense" if on else "frozen"].append(name)
    return out


# ----------------------------------------------------------------------------------------------------------------
# 2. AdamW with FP32 master / m / v
# ----------------------------------------------------------------------------------------------------------------
def adamw_update_(master: torch.Tensor, m: torch.Tensor, v: torch.Tensor, grad: torch.Tensor, step: int, *,
                  lr: float, beta1: float, beta2: float, eps: float, weight_decay: float) -> None:
    """In-place AdamW on FP32 tensors; same operation order as torch.optim.AdamW (single-tensor, non-capturable),
    so it matches that reference bit for bit on CPU."""
    master.mul_(1 - lr * weight_decay)
    m.lerp_(grad, 1 - beta1)
    v.mul_(beta2).addcmul_(grad, grad, value=1 - beta2)
    bc1 = 1 - beta1 ** step
    bc2 = 1 - beta2 ** step
    step_size = lr / bc1
    denom = (v.sqrt() / (bc2 ** 0.5)).add_(eps)
    master.addcdiv_(m, denom, value=-step_size)


class NonFiniteGradient(RuntimeError):
    """Raised by ZmAdamW.step before any update when the global gradient norm is NaN or inf."""


class Comm:
    """Collectives the optimizer needs. TorchComm wraps torch.distributed; LoopbackComm is world size 1."""
    world = 1
    rank = 0

    def reduce_scatter_sum(self, flat: torch.Tensor) -> torch.Tensor:  # flat length divisible by world
        return flat

    def all_gather(self, piece: torch.Tensor) -> torch.Tensor:
        return piece

    def all_reduce_sum(self, x: torch.Tensor) -> torch.Tensor:
        return x


class TorchComm(Comm):
    def __init__(self, group=None):
        import torch.distributed as dist
        self.dist, self.group = dist, group
        self.world = dist.get_world_size(group)
        self.rank = dist.get_rank(group)

    def reduce_scatter_sum(self, flat):
        out = flat.new_empty(flat.numel() // self.world)
        self.dist.reduce_scatter_tensor(out, flat, op=self.dist.ReduceOp.SUM, group=self.group)
        return out

    def all_gather(self, piece):
        out = piece.new_empty(piece.numel() * self.world)
        self.dist.all_gather_into_tensor(out, piece.contiguous(), group=self.group)
        return out

    def all_reduce_sum(self, x):
        self.dist.all_reduce(x, op=self.dist.ReduceOp.SUM, group=self.group)
        return x


@dataclass
class _Bucket:
    names: list[str]
    params: list[torch.nn.Parameter]
    numel: int          # unpadded
    padded: int
    master: torch.Tensor | None = None   # this rank's slice, FP32, on state_device
    m: torch.Tensor | None = None
    v: torch.Tensor | None = None


@dataclass
class _Local:
    name: str
    param: torch.nn.Parameter
    master: torch.Tensor | None = None
    m: torch.Tensor | None = None
    v: torch.Tensor | None = None


class ZmAdamW:
    """AdamW, FP32 master + m + v, for the trainable set.

    dense params (identical on every rank): gradients are SUM-reduce-scattered, each rank keeps master/m/v of 1/world of
        every bucket (12 B/param / world), updates its slice, and the new working values are all-gathered.
        The loss is normalised by the GLOBAL token count, so the right reduction is SUM, not AVG (see grpo_loss).
    expert params (each rank owns different experts): local states, no communication. Their gradient already holds the
        contribution of every rank's tokens through the EP all-to-all in the backward.
    global-norm clipping uses one all_reduce of (dense slice norm^2 + expert norm^2): the two sets partition the model.
    The working copy (p.data) is master rounded to the parameter dtype (RNE), as `.to(dtype)` does.
    """

    def __init__(self, named_params: Iterable[tuple[str, torch.nn.Parameter]], comm: Comm | None = None, *,
                 beta1=0.9, beta2=0.95, eps=1e-8, weight_decay=0.0, max_grad_norm: float | None = 1.0,
                 bucket_elems: int = 1 << 27, chunk_elems: int = 1 << 26, state_device="cpu", compute_device=None,
                 is_expert: Callable[[str], bool] = is_expert_name):
        self.comm = comm or Comm()
        self.hp = dict(beta1=beta1, beta2=beta2, eps=eps, weight_decay=weight_decay)
        self.max_grad_norm, self.chunk, self.state_device = max_grad_norm, chunk_elems, torch.device(state_device)
        self.compute_device = None if compute_device is None else torch.device(compute_device)
        self.step_count = 0
        items = [(n, p) for n, p in named_params if p.requires_grad]
        dense = sorted((x for x in items if not is_expert(x[0])), key=lambda x: x[0])  # identical order on all ranks
        self.local = [_Local(n, p) for n, p in items if is_expert(n)]
        self.buckets: list[_Bucket] = []
        cur: list[tuple[str, torch.nn.Parameter]] = []
        n_cur = 0
        for n, p in dense:
            cur.append((n, p)); n_cur += p.numel()
            if n_cur >= bucket_elems:
                self.buckets.append(self._mk_bucket(cur, n_cur)); cur, n_cur = [], 0
        if cur:
            self.buckets.append(self._mk_bucket(cur, n_cur))

    def _mk_bucket(self, cur, n):
        w = self.comm.world
        return _Bucket([x[0] for x in cur], [x[1] for x in cur], n, (n + w - 1) // w * w)

    # ---- memory accounting (host bytes of optimizer state on this rank)
    def state_bytes(self) -> int:
        dense = sum(b.padded // self.comm.world for b in self.buckets) * 12
        local = sum(l.param.numel() for l in self.local) * 12
        return dense + local

    # ---- helpers
    def _dev(self, t: torch.Tensor) -> torch.device:
        return self.compute_device or t.device

    def _flat_params(self, b: _Bucket) -> torch.Tensor:
        flat = torch.zeros(b.padded, dtype=torch.float32, device=self.state_device)
        o = 0
        for p in b.params:
            flat[o:o + p.numel()] = p.detach().reshape(-1).to(self.state_device, torch.float32)
            o += p.numel()
        return flat

    def _flat_grads(self, b: _Bucket, dev) -> torch.Tensor:
        flat = torch.zeros(b.padded, dtype=torch.float32, device=dev)
        o = 0
        for p in b.params:
            if p.grad is not None:
                flat[o:o + p.numel()] = p.grad.detach().reshape(-1).to(dev, torch.float32)
            o += p.numel()
        return flat

    def _init_bucket(self, b: _Bucket):
        if b.master is None:
            piece = b.padded // self.comm.world
            lo = self.comm.rank * piece
            b.master = self._flat_params(b)[lo:lo + piece].clone()
            b.m, b.v = torch.zeros_like(b.master), torch.zeros_like(b.master)

    def _init_local(self, l: _Local):
        if l.master is None:
            l.master = l.param.detach().reshape(-1).to(self.state_device, torch.float32).clone()
            l.m, l.v = torch.zeros_like(l.master), torch.zeros_like(l.master)

    def _update(self, master, m, v, grad, step, lr, dev):
        """Chunked: move state slices to `dev`, update, move back (state lives on host for the big sets)."""
        for lo in range(0, master.numel(), self.chunk):
            hi = min(lo + self.chunk, master.numel())
            a, b_, c = (x[lo:hi].to(dev, non_blocking=False) for x in (master, m, v))
            g = grad[lo:hi].to(dev)
            adamw_update_(a, b_, c, g, step, lr=lr, **self.hp)
            master[lo:hi].copy_(a.to(master.device)); m[lo:hi].copy_(b_.to(m.device)); v[lo:hi].copy_(c.to(v.device))

    # ---- one optimizer step
    @torch.no_grad()
    def step(self, lr: float) -> dict[str, float]:
        self.step_count += 1
        t = self.step_count
        # 1. dense grads: SUM-reduce-scatter per bucket
        dense_slices, sq = [], torch.zeros((), dtype=torch.float64)
        for b in self.buckets:
            self._init_bucket(b)
            dev = self.compute_device or (b.params[0].device if b.params else torch.device("cpu"))
            g = self.comm.reduce_scatter_sum(self._flat_grads(b, dev))
            dense_slices.append(g)
            sq += g.double().pow(2).sum().cpu()
        # 2. expert grads: local
        for l in self.local:
            self._init_local(l)
            if l.param.grad is not None:
                sq += l.param.grad.double().pow(2).sum().cpu()
        total = self.comm.all_reduce_sum(sq.to(dev_for(self.comm, self.buckets, self.local)).clone()).cpu()
        gnorm = float(total.sqrt())
        if not math.isfinite(gnorm):          # fail BEFORE any state or parameter is touched; all ranks see the same NaN
            self.step_count -= 1
            raise NonFiniteGradient(f"global gradient norm is {gnorm}")
        coef = 1.0 if (self.max_grad_norm is None or gnorm <= self.max_grad_norm) else self.max_grad_norm / (gnorm + 1e-6)
        # 3. update + write back
        for b, g in zip(self.buckets, dense_slices):
            dev = g.device
            if coef != 1.0:
                g = g * coef
            self._update(b.master, b.m, b.v, g, t, lr, dev)
            full = self.comm.all_gather(b.master.to(dev))
            o = 0
            for p in b.params:
                p.data.copy_(full[o:o + p.numel()].reshape(p.shape).to(p.device, p.dtype))
                p.grad = None
                o += p.numel()
        for l in self.local:
            if l.param.grad is None:
                continue
            g = l.param.grad.detach().reshape(-1)
            dev = self._dev(l.param)
            g = g.to(dev, torch.float32) * (coef if coef != 1.0 else 1.0)
            self._update(l.master, l.m, l.v, g, t, lr, dev)
            l.param.data.copy_(l.master.reshape(l.param.shape).to(l.param.device, l.param.dtype))
            l.param.grad = None
        return {"grad_norm": gnorm, "clip_coef": coef, "step": t, "lr": lr}


def dev_for(comm: Comm, buckets, local) -> torch.device:
    """Device for the one scalar all_reduce: backend decides (nccl needs cuda); loopback/gloo use cpu."""
    if isinstance(comm, TorchComm) and comm.dist.get_backend(comm.group) == "nccl":
        return torch.device("cuda", torch.cuda.current_device())
    return torch.device("cpu")


# ----------------------------------------------------------------------------------------------------------------
# 3. GRPO loss with a global token mean
# ----------------------------------------------------------------------------------------------------------------
def group_advantages(rewards: list[float], groups: list[Any], norm_std: bool = False, eps: float = 1e-6) -> list[float]:
    """GRPO: advantage = reward - mean(reward of the same prompt group); optionally / std. Our recipe: norm_adv_by_std False.
    A group of one sample gets advantage 0."""
    by: dict[Any, list[int]] = {}
    for i, g in enumerate(groups):
        by.setdefault(g, []).append(i)
    adv = [0.0] * len(rewards)
    for idx in by.values():
        r = torch.tensor([rewards[i] for i in idx], dtype=torch.float64)
        a = r - r.mean() if len(idx) > 1 else torch.zeros_like(r)
        if norm_std and len(idx) > 1:
            a = a / (r.std(unbiased=True) + eps)
        for i, x in zip(idx, a.tolist()):
            adv[i] = x
    return adv


def grpo_token_loss(logp: torch.Tensor, old_logp: torch.Tensor, adv: torch.Tensor, *, clip_low=0.2, clip_high=0.28,
                    clip_c=10.0) -> torch.Tensor:
    """Per-token PPO loss ("vanilla" loss_mode of our recipe: clip 0.2/0.28, dual-clip c=10 for negative advantages)."""
    ratio = torch.exp(logp - old_logp)
    pg1 = -adv * ratio
    pg2 = -adv * torch.clamp(ratio, 1 - clip_low, 1 + clip_high)
    clipped = torch.maximum(pg1, pg2)
    dual = torch.minimum(clipped, -adv * clip_c)
    return torch.where(adv < 0, dual, clipped)


def grpo_loss(logp: torch.Tensor, old_logp: torch.Tensor, adv: torch.Tensor, mask: torch.Tensor, n_global: float, *,
              clip_low=0.2, clip_high=0.28, clip_c=10.0) -> tuple[torch.Tensor, dict[str, float]]:
    """loss_rank = sum_over_local_tokens(per-token loss * mask) / N_global.
    Summing the per-rank losses (and, for dense parameters, SUM-reducing gradients) equals the single-process token mean
    over all ranks' tokens, whatever the split. Dividing by the local token count instead would weight ranks unequally."""
    tok = grpo_token_loss(logp, old_logp, adv, clip_low=clip_low, clip_high=clip_high, clip_c=clip_c)
    loss = (tok * mask).sum() / n_global
    with torch.no_grad():
        m = mask > 0
        ratio = torch.exp(logp - old_logp)[m]
        stats = {
            "tokens": float(m.sum()),
            "ratio_max_abs_dev": float((ratio - 1).abs().max()) if ratio.numel() else 0.0,
            "logp_max_abs_gap": float((logp - old_logp)[m].abs().max()) if ratio.numel() else 0.0,
            "clipfrac": float(((ratio < 1 - clip_low) | (ratio > 1 + clip_high)).float().mean()) if ratio.numel() else 0.0,
        }
    return loss, stats


# ----------------------------------------------------------------------------------------------------------------
# 4. sharding and micro-batches
# ----------------------------------------------------------------------------------------------------------------
def check_cap(lengths: list[int], cap: int = SEQ_CAP_TOKENS) -> None:
    bad = [(i, n) for i, n in enumerate(lengths) if n > cap]
    if bad:
        raise ValueError(f"sequences over the {cap}-token cap (candidate-block pass is not implemented): {bad[:5]}")


def shard_sequences(lengths: list[int], world: int) -> list[list[int]]:
    """Longest-first greedy balance of sequences over ranks. Deterministic (ties by index). Each sequence goes to exactly
    one rank. A rank may end up empty: the caller must give it a dummy sequence (EP collectives need every rank)."""
    order = sorted(range(len(lengths)), key=lambda i: (-lengths[i], i))
    load = [0] * world
    out: list[list[int]] = [[] for _ in range(world)]
    for i in order:
        r = min(range(world), key=lambda r: (load[r], r))
        out[r].append(i)
        load[r] += lengths[i]
    return [sorted(x) for x in out]


def make_microbatches(idx: list[int], lengths: list[int], max_tokens: int) -> list[list[int]]:
    """Split one rank's sequences into micro-batches of at most max_tokens (first-fit in order); never splits a sequence."""
    mbs: list[list[int]] = []
    cur: list[int] = []
    n = 0
    for i in idx:
        if cur and n + lengths[i] > max_tokens:
            mbs.append(cur); cur, n = [], 0
        cur.append(i); n += lengths[i]
    if cur:
        mbs.append(cur)
    return mbs


def equalize_microbatch_count(per_rank: list[list[list[int]]]) -> list[list[list[int]]]:
    """All ranks must run the same number of forward/backward passes: pad with empty micro-batches (= dummy sequence)."""
    n = max((len(x) for x in per_rank), default=0)
    n = max(n, 1)
    return [x + [[] for _ in range(n - len(x))] for x in per_rank]


# ----------------------------------------------------------------------------------------------------------------
# 5. delta chain: every export is relative to the previous export
# ----------------------------------------------------------------------------------------------------------------
class DeltaChain:
    """Trainer side. `base(name)` is the last exported value of a tensor, else the release tensor. export_step() writes the
    sparse_disk/2 patch of (base -> new) and moves the base forward. The rollout does the same in replay_chain()."""

    def __init__(self, release_dir: str | Path, rank: int = 0):
        from sparse_delta import HFShardReader
        self.reader = HFShardReader(release_dir)
        self.rank = rank
        self.current: dict[str, torch.Tensor] = {}   # tensors changed since the release (small: trainable set only)
        self.step = 0

    def base(self, name: str) -> torch.Tensor:
        t = self.current.get(name)
        return t if t is not None else self.reader.get_tensor(name)

    def export_step(self, new: dict[str, torch.Tensor], out_dir: str | Path, *, tag: str = "", compression: str = "zstd",
                    frozen_prefixes=("engram.embed",), step: int | None = None) -> dict[str, Any]:
        """Write the patch of (base -> new). `step` lets several calls (one per layer) belong to the same step; the
        tensor names of those calls must be disjoint. Without `step` each call is the next step."""
        from sparse_delta import encode_sparse_delta_iter, save_sparse_delta_file
        self.step = self.step + 1 if step is None else step
        out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
        pairs = ((k, self.base(k), v) for k, v in new.items())
        patches, b_sha, t_sha, st = encode_sparse_delta_iter(pairs, mode="xor", block_bytes=32,
                                                             frozen_prefixes=frozen_prefixes, dense_fallback=True)
        info = {"step": self.step, "files": [], "compressed_bytes": 0, "stats": st, "tensors": {}}
        if patches:
            path = out_dir / f"patch_s{self.step:04d}_{tag or 'rank%d' % self.rank}.sdz"
            assert not path.exists(), f"refusing to overwrite {path}"
            fi = save_sparse_delta_file(patches, path, mode="xor", compression=compression, compress_level=3,
                                        base_sha256=b_sha, target_sha256=t_sha)
            info["files"].append(path.name); info["compressed_bytes"] = int(fi["compressed_disk_bytes"])
        for k in t_sha:  # changed tensors only (unchanged are skipped by the encoder)
            info["tensors"][k] = {"base_sha256": b_sha[k], "sha256": t_sha[k], "dtype": str(new[k].dtype),
                                  "shape": list(new[k].shape)}
            self.current[k] = new[k].detach().cpu().contiguous().clone()
        return info


def manifest_sha(tensors: dict[str, dict[str, str]]) -> str:
    h = hashlib.sha256()
    for k in sorted(tensors):
        h.update(f"{k}:{tensors[k]['sha256']}\n".encode())
    return h.hexdigest()


def replay_chain(release_dir: str | Path, step_dirs: list[str | Path], state: dict[str, torch.Tensor] | None = None
                 ) -> dict[str, torch.Tensor]:
    """What a rollout host does: apply step 1..k in order, base = its current copy of the tensor (else the release),
    verifying base and target SHA-256 for every tensor, fail closed. Returns the changed tensors."""
    from sparse_delta import (FORMAT_V1, FORMAT_V2, HFShardReader, apply_patch_entry, list_sparse_delta_files,
                              open_sparse_delta_file)
    state = {} if state is None else state
    with HFShardReader(release_dir) as reader:
        for d in step_dirs:
            for fp in list_sparse_delta_files(d):
                with open_sparse_delta_file(fp) as sf:
                    meta = sf.metadata() or {}
                    if meta.get("format") not in (FORMAT_V1, FORMAT_V2):
                        raise ValueError(f"{fp}: unsupported format {meta.get('format')!r}")
                    mode = meta.get("mode", "replace")
                    entries = json.loads(meta.get("patches", "[]"))
                    base_shas = json.loads(meta.get("base_sha256", "{}"))
                    target_shas = json.loads(meta.get("target_sha256", "{}"))
                    offs: dict[int, int] = {}
                    for e in entries:
                        g_off = 0
                        if not e.get("dense", False):
                            g = int(e["group"]); g_off = offs.get(g, 0); offs[g] = g_off + int(e["count"])
                        name = e["name"]
                        base = state[name] if name in state else reader.get_tensor(name)
                        state[name] = apply_patch_entry(name, base, e, sf, g_off, mode=mode,
                                                        expected_base_sha=base_shas.get(name),
                                                        expected_target_sha=target_shas.get(name), verify_sha256=True)
    return state


# ----------------------------------------------------------------------------------------------------------------
# 6. RoPE tables from files (correctly rounded; both sides load them and check SHA-256)
# ----------------------------------------------------------------------------------------------------------------
ROPE_FILES = {"plain": "rope_cr_plain_theta1e4.npy", "yarn": "rope_cr_yarn_theta1.6e5.npy"}


def file_sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(1 << 24), b""):
            h.update(blk)
    return h.hexdigest()


def load_rope_tables(rope_dir: str | Path, expected: dict[str, str] | None = None) -> dict[str, "Any"]:
    """Load the two tables (np.memmap), verifying file SHA-256 against ROPE_SHA256.json (or `expected`). Fail closed."""
    import numpy as np
    rope_dir = Path(rope_dir)
    exp = expected or json.loads((rope_dir / "ROPE_SHA256.json").read_text())
    out = {}
    for k, fn in ROPE_FILES.items():
        got = file_sha256(rope_dir / fn)
        if got != exp[fn]:
            raise ValueError(f"RoPE table {fn}: sha256 {got} != expected {exp[fn]}")
        arr = np.load(rope_dir / fn, mmap_mode="r")
        if arr.dtype != np.float32 or arr.ndim != 2 or arr.shape[1] != 64:
            raise ValueError(f"RoPE table {fn}: bad dtype/shape {arr.dtype} {arr.shape}")
        out[k] = arr
    return out


def rope_table_for(tables, compress_ratio: int, max_pos: int | None = None):
    arr = tables["yarn" if compress_ratio and int(compress_ratio) > 0 else "plain"]
    return arr if max_pos is None else arr[:max_pos]


# ----------------------------------------------------------------------------------------------------------------
# 7. AMD patches (run on the MI355X trainer; not testable without the stack)
# ----------------------------------------------------------------------------------------------------------------
def install_amd_patches(rope_dir: str | None, *, log=print) -> dict[str, Any]:
    """1) Hadamard guard: exact mode never uses a Hadamard; core_config() would raise without the CUDA
       package fast_hadamard_transform. 2) TE import report. 3) mm/bmm out_dtype: probe; if the GPU build does not
       support out_dtype, wrap torch.mm/bmm so out_dtype= means FP32 accumulate of exact BF16 products (slow, correct).
       4) RoPE tables from verified files."""
    report: dict[str, Any] = {}
    import importlib
    cfg = importlib.import_module("megatron.lite.model.deepseek_v41.lite.components.config")
    cfg.require_native_hadamard = lambda: None
    report["hadamard_guard"] = "bypassed"
    try:
        import transformer_engine.pytorch as te  # noqa: F401
        from transformer_engine.pytorch.cpp_extensions import general_grouped_gemm  # noqa: F401
        report["te"] = "ok (general_grouped_gemm present)"
    except Exception as e:  # has_te() in the overlay falls back to torch loops; report it, do not fail
        report["te"] = f"missing: {type(e).__name__}: {str(e)[:120]} (overlay uses per-expert torch GEMMs)"
    if torch.cuda.is_available():
        a = torch.randn(8, 16, device="cuda").bfloat16()
        b = torch.randn(16, 8, device="cuda").bfloat16()
        try:
            r = torch.mm(a, b, out_dtype=torch.float32)
            ok = r.dtype == torch.float32 and torch.equal(r, torch.mm(a.float(), b.float()))
            report["mm_out_dtype"] = "native, equals fp32 reference" if ok else "native but DIFFERS from fp32 reference"
        except Exception as e:
            report["mm_out_dtype"] = f"unsupported ({type(e).__name__}); installing fp32 fallback"
            _install_out_dtype_fallback()
    rep = None
    if rope_dir:
        tables = load_rope_tables(rope_dir)
        xd = importlib.import_module("megatron.lite.model.deepseek_v41.vllm.xvendor_dispatch")

        def _from_file(release, compress_ratio, device, *, max_pos_override=None):
            arr = rope_table_for(tables, compress_ratio, max_pos_override or int(release.max_position_embeddings))
            return torch.from_numpy(arr.copy()).to(device=device, dtype=torch.float32)
        xd.build_exact_dsv4_cos_sin_cache_mlite = _from_file
        rep = "file tables, sha256 verified"
    report["rope"] = rep or "numpy builder (host dependent, see tools/rope_cr.py)"
    for k, v in report.items():
        log(f"[zm patch] {k}: {v}")
    return report


def _install_out_dtype_fallback():
    orig_mm, orig_bmm = torch.mm, torch.bmm

    def mm(a, b, *args, out_dtype=None, **kw):
        if out_dtype is None:
            return orig_mm(a, b, *args, **kw)
        return orig_mm(a.to(out_dtype), b.to(out_dtype), *args, **kw)  # BF16 products are exact in FP32; FP32 accumulate

    def bmm(a, b, *args, out_dtype=None, **kw):
        if out_dtype is None:
            return orig_bmm(a, b, *args, **kw)
        return orig_bmm(a.to(out_dtype), b.to(out_dtype), *args, **kw)
    torch.mm, torch.bmm = mm, bmm
    torch.backends.cuda.matmul.allow_tf32 = False


# ----------------------------------------------------------------------------------------------------------------
# 8. layer cut (first-hour checks, small gates)
# ----------------------------------------------------------------------------------------------------------------
def make_cut_config(cfg, n_layers: int):
    """Prefix cut of the V4.1 config: layers 0..n-1 of the release (so weights map 1:1), source/engram/candidate ids trimmed.
    `cfg` is a DeepseekV41Config; returns a copy. Validated by megatron.lite...topology.layer_sources in the tests."""
    import copy
    c = copy.copy(cfg)
    n = int(n_layers)
    c.num_hidden_layers = n
    c.compress_ratios = list(cfg.compress_ratios[:n])
    c.kv_source_layer_ids = tuple(i for i in cfg.kv_source_layer_ids if i < n)
    c.index_source_layer_ids = tuple(i for i in cfg.index_source_layer_ids if i < n)
    keep = [j for j, i in enumerate(cfg.engram_layer_ids) if i < n]
    c.engram_layer_ids = tuple(cfg.engram_layer_ids[j] for j in keep)
    c.engram_num_embeddings = tuple(cfg.engram_num_embeddings[j] for j in keep)
    c.candidate_source_layer_id = cfg.candidate_source_layer_id if cfg.candidate_source_layer_id < n else -1
    # ratio-1 layers need a candidate publisher (topology.py); a prefix cut ends before layer 20, so n <= 20 has none
    if any(r == 1 for r in c.compress_ratios) and c.candidate_source_layer_id < 0:
        raise ValueError("a cut that contains ratio-1 layers must contain layer 20 (the candidate publisher)")
    return c


# ----------------------------------------------------------------------------------------------------------------
# 9. per-step verdicts (each returns a list of problems; empty = pass) and identity helpers
# ----------------------------------------------------------------------------------------------------------------
def release_id(snapshot_dir: str | Path) -> str:
    """Identity of the starting weights: sha256 over the sha256 of config.json and of the safetensors index."""
    d = Path(snapshot_dir)
    return hashlib.sha256((file_sha256(d / "config.json") + file_sha256(d / "model.safetensors.index.json")).encode()).hexdigest()


def chain_id(prev_id: str, manifest: str) -> str:
    """Identity of the weights after one more delta: depends on the whole chain, in order."""
    return hashlib.sha256(f"{prev_id}\n{manifest}".encode()).hexdigest()


def check_batch_identity(obj: dict[str, Any], expect_version: int, expect_id: str) -> list[str]:
    """A batch must have been sampled with exactly the weights the trainer holds."""
    problems = []
    if obj.get("weights_version") != expect_version:
        problems.append(f"batch weights_version {obj.get('weights_version')!r} != trainer version {expect_version}")
    if obj.get("weights_id") != expect_id:
        problems.append(f"batch weights_id {str(obj.get('weights_id'))[:16]!r} != trainer weights id {expect_id[:16]!r}")
    return problems


def gate_verdict(allev: dict[str, dict[str, Any]], batch: list[dict[str, Any]], n_global: float) -> tuple[list[str], dict[str, int]]:
    """The gate passes only if EVERY sequence of the batch was checked, token for token, and no bit differs.
    Counts are recomputed here from the bits; the per-sequence `diffs` field is only cross-checked."""
    problems: list[str] = []
    ids = [s["id"] for s in batch]
    if len(set(ids)) != len(ids):
        problems.append("duplicate sequence ids in the batch")
    checked = diffs = 0
    for s in batch:
        ev = allev.get(s["id"])
        if ev is None:
            problems.append(f"sequence {s['id']} was not evaluated")
            continue
        tu = ev.get("trainer_u32", [])
        if len(tu) != s["n_gen"] or ev.get("n") != s["n_gen"]:
            problems.append(f"sequence {s['id']}: {len(tu)} trainer log-probs / n={ev.get('n')} for {s['n_gen']} generated tokens")
            continue
        d = sum(a != b for a, b in zip(tu, s["u32"]))
        if ev.get("diffs") != d:
            problems.append(f"sequence {s['id']}: reported {ev.get('diffs')} differences, recount {d}")
        checked += len(tu); diffs += d
    extra = sorted(set(allev) - set(ids))
    if extra:
        problems.append(f"unexpected evaluated sequences {extra[:3]}")
    if checked != int(round(n_global)):
        problems.append(f"tokens checked {checked} != tokens in the batch {int(round(n_global))}")
    if diffs:
        problems.append(f"{diffs} log-prob bit differences vs the rollout")
    return problems, {"checked": checked, "diffs": diffs}


def train_verdict(loss_sum: float, tokens_sum: float, bit_diffs_sum: float, n_global: float) -> list[str]:
    """Checked after the backward and BEFORE the optimizer step, on values already summed over ranks."""
    problems = []
    if not math.isfinite(loss_sum):
        problems.append(f"loss is {loss_sum}")
    if int(round(tokens_sum)) != int(round(n_global)):
        problems.append(f"trained on {int(round(tokens_sum))} tokens, batch has {int(round(n_global))}")
    if int(round(bit_diffs_sum)) != 0:
        problems.append(f"training-forward log-probs differ from the rollout's in {int(round(bit_diffs_sum))} tokens")
    return problems


def count_changes(tensors: dict[str, dict[str, Any]]) -> dict[str, int]:
    """Release tensors that changed in a step, by kind: FP4 expert codes (int8 *.experts.*.weight), the matching expert scales,
    and dense (everything else)."""
    c = {"fp4_expert_codes": 0, "expert_other": 0, "dense": 0, "total": 0}
    for name, m in tensors.items():
        c["total"] += 1
        if ".experts." in name:
            c["fp4_expert_codes" if (name.endswith(".weight") and "int8" in str(m.get("dtype", ""))) else "expert_other"] += 1
        else:
            c["dense"] += 1
    return c


def change_verdict(counts: dict[str, int]) -> list[str]:
    """A step in which no release tensor changed proves nothing (every later bit check passes trivially)."""
    return [] if counts["total"] > 0 else ["no release tensor changed in this step: the update did not reach the release grid"]


def stale_verdict(diffs: int, tokens: int) -> list[str]:
    """Negative control: the OLD rollout's bits must differ from the UPDATED trainer's, otherwise the gate cannot see an update."""
    return [] if (tokens > 0 and diffs > 0) else [f"stale-weights control: only {diffs}/{tokens} tokens differ between the old rollout and "
                                                  "the updated trainer; the next gate could not tell updated from stale weights"]


def tensor_checksum(t: torch.Tensor, chunk: int = 1 << 24) -> tuple[int, int]:
    """Order-sensitive 2 x int64 checksum over the raw bytes of a tensor (wraps modulo 2^64). Not cryptographic: it detects
    divergence between ranks (a changed element, a swapped pair), cheap enough to run on the GPU over 16 GB."""
    flat = t.detach().reshape(-1).contiguous()
    view = {1: torch.uint8, 2: torch.int16, 4: torch.int32, 8: torch.int64}[flat.element_size()]
    flat = flat.view(view)
    s1 = s2 = 0
    for lo in range(0, flat.numel(), chunk):
        x = flat[lo:lo + chunk].to(torch.int64)
        w = torch.arange(lo, lo + x.numel(), dtype=torch.int64, device=x.device) * 2654435761 + 1
        s1 += int(x.sum()); s2 += int((x * w).sum())
    mask = (1 << 64) - 1
    return s1 & mask, s2 & mask


def dense_digest(named_params: Iterable[tuple[str, torch.Tensor]], device=None) -> str:
    """Digest of all dense (replicated) parameters, in name order: the ranks must agree on it."""
    h = hashlib.sha256()
    for name, p in sorted(named_params, key=lambda x: x[0]):
        a, b = tensor_checksum(p if device is None else p.detach().to(device))
        h.update(f"{name}:{tuple(p.shape)}:{p.dtype}:{a}:{b}\n".encode())
    return h.hexdigest()


def digests_agree(per_rank: list[str]) -> list[str]:
    return [] if len(set(per_rank)) == 1 else [f"dense parameters differ between ranks: {sorted(set(d[:12] for d in per_rank))}"]


def dense_named_params(model) -> list[tuple[str, torch.Tensor]]:
    """Every replicated parameter (not an expert, not the frozen Engram table)."""
    return [(n, p) for n, p in iter_named_params(model)
            if not is_expert_name(n) and not (n.startswith("engrams.") and ".embed" in n)]


# ---------------------------------------------------------------- host RAM (peak per load mode)
def offload_block_at_build(low_host_mem: bool) -> bool:
    """Original driver copies every built block to the host (8 ranks x 142 GiB at once). Low-host-mem keeps it where it was built."""
    return not low_host_mem


def in_turn(rank: int, world: int, fn, barrier, log=lambda m: None) -> None:
    """Run fn on one rank at a time, in rank order. Every rank calls barrier() exactly `world` times, so the
    ranks stay in step; fn must not use collectives (load_hf_weights does not). An exception in fn propagates
    on that rank (the others then time out at the barrier, which is the intended stop)."""
    for turn in range(world):
        if turn == rank:
            log(f"load turn {turn + 1}/{world} start")
            fn()
            log(f"load turn {turn + 1}/{world} done")
        barrier()


def host_rss_gib() -> float:
    try:
        with open("/proc/self/status") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) / 1048576
    except OSError:
        pass
    return float("nan")


def host_peak_gib(mode: str, ranks: int = 8, block_gib: float = 142.1, engram_total_gib: float = 189.1,
                  opt_gib_per_rank: float = 49.5, chain_gib: float = 2 * 7 + 9, overhead_gib_per_rank: float = 0.0) -> dict:
    """Peak host RAM for the node (GiB), load phase and steady phase, from per-rank sizes (BF16 model, Engram shard, optimizer state)."""
    eng = engram_total_gib / ranks
    o = overhead_gib_per_rank * ranks
    if mode == "original":          # every rank holds its BF16 model on the host at the same time
        load = ranks * (block_gib + eng) + o
    elif mode == "in_turn":         # one rank's BF16 model at a time; the others keep only their Engram shard
        load = block_gib + ranks * eng + o
    elif mode == "gpu_direct":      # blocks never on the host (built and loaded on the GPU): Engram shards only
        load = ranks * eng + o
    else:
        raise ValueError(mode)
    steady = engram_total_gib + ranks * opt_gib_per_rank + chain_gib + o
    return {"load": load, "steady": steady, "peak": max(load, steady)}


def mem_available_gib(path: str = "/proc/meminfo") -> float:
    with open(path) as f:
        for line in f:
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) / 1048576
    raise RuntimeError("no MemAvailable in " + path)


def low_mem_preload_verdict(avail_gib: float, rss_gib: float, block_gib: float = 142.1, margin_gib: float = 64.0) -> list[str]:
    """Before the first load turn: enough host RAM for one rank's BF16 model + margin, and the build did not already
    put the blocks in host RAM (if it did, low-host-mem saves nothing and the load would run the host out of memory)."""
    p = []
    if rss_gib > block_gib / 2:
        p.append(f"host RSS {rss_gib:.1f} GiB after build: the blocks are already in host RAM, low-host-mem cannot help")
    if avail_gib < block_gib + margin_gib:
        p.append(f"MemAvailable {avail_gib:.0f} GiB < {block_gib + margin_gib:.0f} GiB needed for one load turn")
    return p


# ---------------------------------------------------------------- all-zero gradients: name them, fail on unexpected ones
_EXPERT_IDX = re.compile(r"\.ffn\.experts\..*?(\d+)$")
_LAYER_IDX = re.compile(r"(?:^|\.)layers\.(\d+)\.")
# Non-expert tensors whose gradient may legitimately be all zero, with the reason. Empty until a run shows one AND we
# can explain it from the code: anything else is a failure.
EXPECTED_ZERO_DENSE: dict[str, str] = {}


def classify_zero_grads(zero: list[str], present: list[str], routed: dict[int, list[int]] | None):
    """zero: trainable tensors whose grad is all zero; present: all trainable tensors with a grad;
    routed: layer -> tokens per local expert in the training forward (None = not recorded).
    Returns (expected: [(name, reason)], unexpected: [(name, reason)])."""
    exp, bad = [], []
    zs = set(zero)
    for n in zero:
        m, lm = _EXPERT_IDX.search(n), _LAYER_IDX.search(n)
        if m and lm:
            layer, e = int(lm.group(1)), int(m.group(1))
            if routed is None or layer not in routed:
                bad.append((n, "expert tensor with zero grad, but routing counts were not recorded"))
            elif e >= len(routed[layer]):
                bad.append((n, f"expert index {e} outside {len(routed[layer])} local experts"))
            elif routed[layer][e] == 0:
                exp.append((n, f"expert {e} of layer {layer} received 0 tokens"))
            else:
                bad.append((n, f"expert {e} of layer {layer} received {routed[layer][e]} tokens but its grad is zero"))
            continue
        why = next((r for pat, r in EXPECTED_ZERO_DENSE.items() if re.search(pat, n)), None)
        (exp if why else bad).append((n, why or "non-expert tensor with all-zero grad (no known reason)"))
    if routed:   # reverse: an expert that got no token must not have a non-zero grad
        for n in present:
            m, lm = _EXPERT_IDX.search(n), _LAYER_IDX.search(n)
            if m and lm and n not in zs:
                layer, e = int(lm.group(1)), int(m.group(1))
                if layer in routed and e < len(routed[layer]) and routed[layer][e] == 0:
                    bad.append((n, f"expert {e} of layer {layer} received 0 tokens but has a non-zero grad"))
    return exp, bad


# ---------------------------------------------------------------- tokens per routed expert (first-hour c6)
class RoutingRecorder:
    """Wraps the MoE forward the training path really calls (xvendor_dispatch.xv_moe_forward_exact(x, topk_weights,
    topk_ids, w13_u8, ...)) and counts tokens per local expert for every call."""

    def __init__(self, ids_arg: int = 2, experts_arg: int = 3):
        self.calls: list[list[int]] = []
        self.ids_arg, self.experts_arg = ids_arg, experts_arg

    def wrap(self, fn):
        def _rec(*args, **kw):
            ids, n = args[self.ids_arg], int(args[self.experts_arg].shape[0])
            flat = ids.reshape(-1)
            flat = flat[flat >= 0].long() % n
            self.calls.append(torch.bincount(flat, minlength=n).cpu().tolist())
            return fn(*args, **kw)
        return _rec

    def by_layer(self, moe_layers: list[int]) -> tuple[dict[int, list[int]] | None, list[str]]:
        """Forward calls come in layer order; a full-recompute backward replays each layer once more (any order).
        Valid: exactly L or 2L calls for one training forward, and the replays repeat the forward's counts."""
        L, n = len(moe_layers), len(self.calls)
        if L == 0:
            return None, ["no MoE layers"]
        if n not in (L, 2 * L):
            return None, [f"{n} routing calls recorded, expected {L} (forward) or {2 * L} (forward + recompute) for {L} MoE layers"]
        fwd = self.calls[:L]
        if n == 2 * L and sorted(map(tuple, self.calls[L:])) != sorted(map(tuple, fwd)):
            return None, ["recompute routing differs from the forward's"]
        return dict(zip(moe_layers, fwd)), []


def expert_sets_match(names: list[str]) -> list[str]:
    """fc1 and fc2 of one expert get a gradient together or not at all; returns problems."""
    sets: dict[tuple, set] = {}
    for n in names:
        m = re.search(r"layers\.(\d+)\.ffn\.experts\.linear_fc([12])\.weight(\d+)$", n)
        if m:
            sets.setdefault((int(m.group(1)), m.group(2)), set()).add(int(m.group(3)))
    out = []
    for layer in sorted({k[0] for k in sets}):
        a, b = sets.get((layer, "1"), set()), sets.get((layer, "2"), set())
        if a != b:
            out.append(f"layer {layer}: zero-grad experts differ between fc1 and fc2 (only fc1 {sorted(a - b)[:8]}, only fc2 {sorted(b - a)[:8]})")
    return out


# Trainable tensors that legitimately get NO gradient, with the reason read in the code (#257 @5f14c7ef6 + patch).
EXPECTED_NO_GRAD: dict[str, str] = {
    r"\.indexer\.": "indexer: keys under torch.no_grad (compressed.py:463), q/weights under torch.no_grad (:513); "
                    "its only output is the int32 top-k selection, so no gradient path exists",
    r"\.index_(q|weights|key)\.": "ratio-1 indexer (core.index_q/index_weights/index_key): same no_grad paths (compressed.py:508-520)",
}


def classify_no_grad(names: list[str]) -> tuple[list[tuple[str, str]], list[str]]:
    exp, bad = [], []
    for n in names:
        why = next((r for pat, r in EXPECTED_NO_GRAD.items() if re.search(pat, n)), None)
        (exp.append((n, why)) if why else bad.append(n))
    return exp, bad
