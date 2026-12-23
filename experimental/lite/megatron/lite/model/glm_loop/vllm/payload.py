# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Full-weight payload of one rank in checkpoint format (HF names, MXFP8: e4m3 codes + one UE8M0 byte per 1x32).

For every LoRA target t: ``Qk(where(Δ != 0, W0_t + Δ, W0_t), S_t)`` with ``Δ = s·B@A`` in fp32 (TF32 off), ``S_t``
from the checkpoint bytes and ``W0_t`` from the master source (``master_source.py``; default ``DQ(W_t)``); Qk keeps
the checkpoint scale bytes and gives a 1x32 group vLLM's codes and scale (the power of two at or above
``max|x| / 448``) only when some ``|x| / S`` exceeds 464. Every other tensor is the checkpoint bytes. Rank r of ``ep_size`` sends the non-expert
tensors and experts ``[r·E/ep, (r+1)·E/ep)``; MTP layers are never sent.
"""
from __future__ import annotations

import contextlib
import hashlib
import json
import os
import re
import time

import torch

GROUP = 32
OVERFLOW_AT = 464.0
_LAYER = re.compile(r"^model\.language_model\.layers\.(\d+)\.(.+)\.weight$")
_EXPERT = re.compile(r"\.mlp\.experts\.(\d+)\.")


def scale_fp32(scale: torch.Tensor) -> torch.Tensor:
    """fp32 values of checkpoint scales (``uint8`` UE8M0 exponent bytes)."""
    if scale.dtype != torch.uint8:
        raise TypeError(f"MXFP8 scales are uint8 UE8M0 bytes; got {scale.dtype}")
    return scale.view(torch.float8_e8m0fnu).float()


def expand_scale(scale: torch.Tensor) -> torch.Tensor:
    """``[rows, cols / 32]`` scale bytes -> fp32 ``[rows, cols]``."""
    return scale_fp32(scale).repeat_interleave(GROUP, 1)


def _requant_begin(x: torch.Tensor, scale: torch.Tensor):
    """The fast path of ``requantize_keep`` without its host check: (codes on the kept scales, per-group overflow
    mask). ``bad.any()`` is the matrix's predicate; ``_requant_finish`` completes it."""
    q = x.float() / expand_scale(scale)
    return q.to(torch.float8_e4m3fn), q.abs().unflatten(1, (-1, GROUP)).amax(-1) > OVERFLOW_AT


def _requant_finish(x, codes, scale, bad, any_bad: bool) -> tuple[torch.Tensor, torch.Tensor]:
    """``requantize_keep``'s result given its predicate ``any_bad`` (= ``bool(bad.any())``)."""
    if not any_bad:
        return codes, scale.clone()
    from megatron.lite.primitive.quantization.block_fp8 import quantize_block_fp8

    new_codes, new_scale = quantize_block_fp8(x, (1, GROUP), scale_format="e8m0")
    wide = bad.repeat_interleave(GROUP, 1)
    codes = torch.where(wide, new_codes.view(torch.uint8), codes.view(torch.uint8)).view(torch.float8_e4m3fn)
    return codes, torch.where(bad, new_scale.view(torch.uint8), scale)


def requantize_keep(x: torch.Tensor, scale: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """(codes, scale bytes) of fp32 ``x`` on the checkpoint's own scales; only a group whose ``|x| / S`` exceeds
    ``OVERFLOW_AT`` gets a new scale. Scales are powers of two, so ``x / S`` is exact on every device."""
    codes, bad = _requant_begin(x, scale)
    return _requant_finish(x, codes, scale, bad, bool(bad.any()))


def _merged_input(codes: torch.Tensor, scale: torch.Tensor, a: torch.Tensor, b: torch.Tensor, s: float,
                  w0: torch.Tensor | None = None) -> torch.Tensor:
    deq = codes.float() * expand_scale(scale) if w0 is None else w0
    tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        delta = s * (b.float() @ a.float())
    finally:
        torch.backends.cuda.matmul.allow_tf32 = tf32
    return torch.where(delta != 0, deq + delta, deq)


def merge_target(codes: torch.Tensor, scale: torch.Tensor, a: torch.Tensor, b: torch.Tensor, s: float,
                 w0: torch.Tensor | None = None):
    return requantize_keep(_merged_input(codes, scale, a, b, s, w0), scale)


# The overflow predicates of one decoder layer's merges are read with one host copy (a group is also closed once its
# kept merge inputs exceed MLITE_MERGE_BATCH_BYTES, default 2 GiB); a matrix whose own predicate is true takes
# requantize_keep's fallback on its own kept input, so every output byte is requantize_keep's.
# VERL_SYNC_FIX_H3="<first>-<last>": on for those exports only (0 = the first export of the process); unset: on.
_H3_ENV = "VERL_SYNC_FIX_H3"


def _h3_enabled(export: int) -> bool:
    spec = os.environ.get(_H3_ENV)
    if not spec:
        return True
    first, _, last = spec.partition("-")
    return int(first) <= export <= int(last or first)


def lora_key(name: str) -> str | None:
    """HF tensor name -> the adapter key ``"<physical>.<path>"`` (None if not a layer weight)."""
    m = _LAYER.match(name)
    return None if m is None else f"{m[1]}.{m[2]}"


_RESIDENT: dict = {}


def _rank_names(base_path: str, rank: int, ep_size: int) -> list[str]:
    """Checkpoint names of rank ``rank``'s payload (non-expert + own experts, no MTP layers), sorted."""
    cfg = json.load(open(os.path.join(base_path, "config.json")))
    text = cfg.get("text_config", cfg)
    per = text["n_routed_experts"] // ep_size
    weight_map = json.load(open(os.path.join(base_path, "model.safetensors.index.json")))["weight_map"]
    out = []
    for name in sorted(weight_map):
        layer = re.match(r"^model\.language_model\.layers\.(\d+)\.", name)
        if layer is not None and int(layer[1]) >= text["num_hidden_layers"]:
            continue
        expert = _EXPERT.search(name)
        if expert is not None and not rank * per <= int(expert[1]) < (rank + 1) * per:
            continue
        out.append(name)
    return out


def resident_base(base_path: str, rank: int, ep_size: int, stats=None) -> dict[str, torch.Tensor]:
    """Rank ``rank``'s checkpoint tensors ``W_base`` in one pinned host buffer on the current GPU's socket
    (``load_pinned``), read from disk once per process and never written (every sync copies from it). Pinned, so the
    driver cannot migrate it into HBM."""
    from megatron.lite.primitive.ckpt.pinned_host import load_pinned

    key = (os.path.realpath(base_path), rank, ep_size)
    if key not in _RESIDENT:
        t0 = time.perf_counter()
        weight_map = json.load(open(os.path.join(base_path, "model.safetensors.index.json")))["weight_map"]
        by_file: dict[str, list[str]] = {}
        for name in _rank_names(base_path, rank, ep_size):
            by_file.setdefault(os.path.join(base_path, weight_map[name]), []).append(name)
        _RESIDENT[key] = loaded = load_pinned(dict(sorted(by_file.items())))
        if stats is not None:
            stats["disk_read_s"] = time.perf_counter() - t0
            stats["disk_read_gib"] = sum(t.nbytes for t in loaded.tensors.values()) / 2**30
            stats["numa_node"], stats["page_nodes"] = loaded.numa_node, loaded.page_nodes
    return _RESIDENT[key].tensors


def base_identity(base_path: str) -> str:
    """Content identity of the checkpoint ``W_base``: sha256 of its config and safetensors index."""
    h = hashlib.sha256()
    for f in ("config.json", "model.safetensors.index.json"):
        h.update(open(os.path.join(base_path, f), "rb").read())
    return h.hexdigest()


def _factors(adapter, name: str):
    """The adapter's (A, B) of checkpoint tensor ``name`` (None: not a merged target)."""
    key = lora_key(name)
    return None if adapter is None or key is None else adapter.factors(key)


def _scale_name(name: str) -> str:
    return name[: -len("weight")] + "weight_scale_inv"


def check_theta0(base_path: str, adapter, master, rank: int, ep_size: int, device="cuda", stats=None) -> dict:
    """``Qk(W0) == checkpoint codes`` for ``master`` on every target rank ``rank`` merges; raises otherwise."""
    from .master_source import theta0_mismatches

    base = resident_base(base_path, rank, ep_size, stats)
    names = [n for n in _rank_names(base_path, rank, ep_size) if _factors(adapter, n) is not None]
    report = theta0_mismatches(master, ((n, base[n], base[_scale_name(n)]) for n in names), device)
    if not report["tensors"] and master.name != "grid":
        raise RuntimeError(f"master source {master.provenance()}: no merged target on rank {rank} to check")
    if report["mismatched"]:
        raise RuntimeError(f"master source {master.provenance()}: Qk(W0) differs from the checkpoint on "
                           f"{report['mismatched']} codes (first: {report['first']})")
    return {**report, **master.provenance(), "rank": rank}


def _nvtx(name: str):
    """NVTX range around an export phase when ``VERL_SYNC_PROFILE`` is set (host-only, no device sync)."""
    if os.environ.get("VERL_SYNC_PROFILE", "").strip():
        return torch.cuda.nvtx.range(name)
    return contextlib.nullcontext()


def iter_rank_payload(base_path: str, adapter, rank: int, ep_size: int, device="cuda", stats=None, master=None):
    """Yield ``(HF name, tensor on device)`` of rank ``rank``'s payload, merged from ``W_base`` (``resident_base``)
    and ``adapter`` on the master source ``master`` (None: ``DQ``). With ``stats``, ``stats["timing"]`` sums the host
    time of the copies and the merges."""
    base = resident_base(base_path, rank, ep_size, stats)
    timing = {} if stats is None else stats.setdefault("timing", {})
    clock = time.perf_counter

    def get(name):
        t0 = clock()
        with _nvtx("export/h2d"):
            out = base[name].to(device, copy=True)
        timing["h2d"] = timing.get("h2d", 0.0) + clock() - t0
        return out

    def master_base(name, codes, scale):
        if master is None:
            return None
        sync = torch.cuda.synchronize if stats is not None and codes.is_cuda else lambda: None
        sync()
        t0 = clock()
        w0 = master.base(name, codes, scale)
        sync()
        if stats is not None:
            stats["master_s"] = stats.get("master_s", 0.0) + clock() - t0
        return w0

    merged_scales = set()
    batched = _h3_enabled(-1 if stats is None else stats.get("export", -1))
    cap = int(os.environ.get("MLITE_MERGE_BATCH_BYTES", str(2 << 30)))
    pending = []  # in stream order: ("p", name, tensor) or ("m", name, x, codes, scale, bad)
    kept = 0

    def flush():
        merges = [e for e in pending if e[0] == "m"]
        t0 = clock()
        with _nvtx("export/merge"):
            flags = iter(torch.stack([e[5].any() for e in merges]).tolist() if merges else [])
            done = []
            for e in pending:
                if e[0] == "p":
                    done.append((e[1], e[2]))
                else:
                    codes, scale = _requant_finish(*e[2:], next(flags))
                    done += [(e[1], codes), (_scale_name(e[1]), scale)]
        timing["merge"] = timing.get("merge", 0.0) + clock() - t0
        timing["merge_flushes"] = timing.get("merge_flushes", 0) + 1
        pending.clear()
        return done

    layer = None
    for name in _rank_names(base_path, rank, ep_size):
        if name in merged_scales:
            continue
        if batched:
            m = _LAYER.match(name)
            this = None if m is None else int(m[1])
            if pending and (this != layer or kept > cap):
                yield from flush()
                kept = 0
            layer = this
        fac = _factors(adapter, name)
        if fac is not None:
            codes, scale = get(name), get(_scale_name(name))
            w0 = master_base(name, codes, scale)
            t0 = clock()
            with _nvtx("export/merge"):
                x = _merged_input(codes, scale, fac[0].detach(), fac[1].detach(), adapter.scale, w0)
                if batched:
                    new, bad = _requant_begin(x, scale)
                    pending.append(("m", name, x, new, scale, bad))
                    kept += x.nbytes
                else:
                    codes, scale = requantize_keep(x, scale)
            del w0, x  # not held across the yields
            timing["merge"] = timing.get("merge", 0.0) + clock() - t0
            timing["merged"] = timing.get("merged", 0) + 1
            merged_scales.add(_scale_name(name))
            if not batched:
                yield name, codes
                yield _scale_name(name), scale
        elif batched:
            pending.append(("p", name, get(name)))
        else:
            yield name, get(name)
    if pending:
        yield from flush()


def by_layer(stream, prefix: str):
    """``(layer, tensors)`` for consecutive runs of one decoder layer's ``(name, tensor)`` pairs in ``stream`` (names
    ``<prefix>layers.<i>.``); any other pair comes alone with layer None. Stream order is kept."""
    run, key = [], None
    pattern = re.compile(re.escape(prefix) + r"layers\.(\d+)\.")
    for name, tensor in stream:
        m = pattern.match(name)
        k = None if m is None else int(m[1])
        if run and k != key:
            yield key, run
            run = []
        if k is None:
            yield None, [(name, tensor)]
        else:
            run.append((name, tensor))
            key = k
    if run:
        yield key, run


def _shared_first(items):
    """MegaMoE takes the shared expert's weights when the layer's routed experts finish loading."""
    return sorted(items, key=lambda item: ".mlp.experts." in item[0])


_EXPORTS = 0  # exports of this process so far (the merge-batch switch index)


def export_rank_payload(model, rank: int):
    """``iter_rank_payload`` for the trainer's own model, which loads every yielded tensor into its served-form
    weights as it goes (vLLM's layerwise reload, one load_weights call per decoder layer, then the head-weight
    split): after the stream ends the trainer
    forward reads ``P(payload)``, the bytes the rollout holds after the same update. A stream that stops early
    still restores the wrappers and drops the derived caches (the job then restarts from its checkpoint).

    Always layerwise: vLLM's load plan needs direct reload, which refuses MegaMoE (its weights live outside the module
    tree). ``VERL_SYNC_TIMING=1`` adds a per-phase host time split to the PAYLOAD_EXPORT line."""
    global _EXPORTS
    if os.environ.get("MLITE_EXPORT_LOAD_PLAN") == "1":
        raise RuntimeError("MLITE_EXPORT_LOAD_PLAN=1: vLLM's load plan does not support MegaMoE experts")
    t0, stats = time.perf_counter(), {"export": _EXPORTS}
    _EXPORTS += 1
    if os.environ.get(_H3_ENV):
        print(f"PAYLOAD_EXPORT_SWITCH export={stats['export']} h3={int(_h3_enabled(stats['export']))}", flush=True)
    timing, clock = stats.setdefault("timing", {}), time.perf_counter
    master = getattr(model, "master", None)
    checked = model.__dict__.setdefault("theta0", {})  # (rank, base, master) -> report; checked before any load
    key = None if master is None else (rank, model.ep_size, os.path.realpath(model.base_path),
                                       json.dumps(master.provenance()))
    if master is not None and key not in checked:
        checked[key] = check_theta0(model.base_path, model.lora, master, rank, model.ep_size, stats=stats)
        print(f"PAYLOAD_THETA0 {checked[key]} check_s={time.perf_counter() - t0:.2f}", flush=True)
    from vllm.config import set_current_vllm_config
    from vllm.model_executor.model_loader.reload import finish_reload, start_reload
    from vllm.models.deepseek_v32.nvidia.model import DeepseekV32Model
    from vllm.models.glm_loop.common.mxfp8 import remap_mxfp8_scales

    from .primitive.lora import LinearWithLoRA

    w, vc = model.weights, model.vllm_config
    # The reload addresses the vLLM linears by their checkpoint-time names: unwrap the trainer's wrappers meanwhile.
    wrapped = [(parent, name, child) for parent in w.modules() for name, child in parent.named_children()
               if isinstance(child, LinearWithLoRA)]
    prefix = "model.language_model."
    top = {prefix + "embed_tokens.weight": w.embed_tokens, prefix + "norm.weight": w.norm.weight,
           "lm_head.weight": w.lm_head}
    for c, gate in enumerate(w.loop_damp_gates):
        top[f"loop_region_gate_1_{c}.weight"], top[f"loop_region_gate_1_{c}.bias"] = gate.weight, gate.bias
    for parent, name, child in wrapped:
        setattr(parent, name, child.base)
    try:
        with set_current_vllm_config(vc), _nvtx("export/start_reload"):
            start_reload(w)
        stream = iter_rank_payload(model.base_path, model.lora, rank, model.ep_size, stats=stats, master=master)
        for layer, items in by_layer(stream, prefix):
            if layer is not None:  # one call per layer: load_weights rebuilds its parameter and expert maps per call
                local = [(name[len(prefix):], tensor) for name, tensor in _shared_first(items)]
                t1 = clock()
                with set_current_vllm_config(vc), _nvtx("export/load"):
                    DeepseekV32Model.load_weights(w, remap_mxfp8_scales(local, vc.quant_config))
                timing["load"] = timing.get("load", 0.0) + clock() - t1
                del local
            for name, tensor in items:
                if layer is None and name in top:
                    with torch.no_grad():
                        top[name].copy_(tensor)
                yield name, tensor
            del items, name, tensor  # release this run before the next one is collected
        t1 = clock()
        with set_current_vllm_config(vc), _nvtx("export/finish_reload"):
            finish_reload(w, vc.model_config, torch.device("cuda"))
        t2 = clock()
        with _nvtx("export/derive"):
            for block in w.layers:
                block.self_attn.derive_head_weights()
        timing.update(finish_reload=t2 - t1, derive=clock() - t2)
    finally:
        for parent, name, child in wrapped:
            setattr(parent, name, child)
        for module in model.modules():
            module.__dict__.pop("_glm_loop_wdeq", None)
    print(f"PAYLOAD_EXPORT rank={rank} disk_read_s={stats.get('disk_read_s', 0.0):.2f} "
          f"disk_read_gib={stats.get('disk_read_gib', 0.0):.2f} master_s={stats.get('master_s', 0.0):.2f} "
          f"total_s={time.perf_counter() - t0:.2f}"
          + (f" numa_node={stats['numa_node']} page_nodes={stats['page_nodes']}" if "page_nodes" in stats else "")
          + (f" timing={json.dumps(timing, sort_keys=True)}" if os.environ.get("VERL_SYNC_TIMING") == "1" else ""),
          flush=True)


def served_digests(model, digest) -> dict[str, str]:
    """``digest`` of every trainer weight under the rollout model's parameter name. After ``export_rank_payload``
    these are the bytes ``P(payload)`` the rollout must hold."""
    layout = model.cfg.layout
    top = {"embed_tokens": "language_model.model.embed_tokens.weight", "lm_head": "language_model.lm_head.weight",
           "norm.weight": "language_model.model.norm.weight"}
    out = {}
    w = model.weights
    for name, t in [*w.named_parameters(remove_duplicate=False), *w.named_buffers(remove_duplicate=False)]:
        name = name.replace(".base.", ".")  # the trainer's LoRA wrappers hold the vLLM linear as .base
        if name.startswith("layers."):
            phys, rest = name.split(".", 2)[1:]
            slot = int(phys) if int(phys) < layout.first_loop_end else int(phys) + layout.coda_shift
            out[f"language_model.model.layers.{slot}.{rest}"] = digest(t)
        elif name.startswith("loop_damp_gates."):
            out[f"language_model.model.{name}"] = digest(t)
        else:
            out[top[name]] = digest(t)
    for mega in w.mega_experts():  # not a submodule of the MoE, on either side
        for name, t in mega.named_parameters():
            out[f"{mega.prefix}.{name}"] = digest(t)
    for slot in range(layout.effective_layers):  # derived MLA head weights: every slot holds its own copy
        attn = w.layers[layout.physical(slot)].self_attn
        for attr in ("W_UK_T", "W_UV"):
            out[f"language_model.model.layers.{slot}.self_attn.{attr}"] = digest(getattr(attn, attr))
    return out
