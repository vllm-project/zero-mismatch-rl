"""Trainer side of the BF16 dense route (VLLM_XVENDOR_DENSE=bf16; off by default).

Where the trainer computes the rollout overlay's dense modules (READ, #257 @5f14c7ef6 + mlite_xvendor.patch):
every one reaches ONE of two dsv41_xvendor_C ops, which is why this patches those two ops and nothing else:

  overlay module (xv_dense_switch.py)      trainer call site                              extension op
  attn.fused_wqa_wkv                       attention.py:555  linear(fp8) -> _MXFP8Linear   mxfp8_linear_bf16_raw_v2 (w_scale_rows 32)
  attn.wq_b                  DIFFERENT ->  attention.py:567/577 linear(fp8, row_perm)      mxfp8_linear_bf16_raw_v2 (rows permuted, w_scale_rows 1)
  attn.wo_a (grouped, G=8)                 attention.py:375  xv_grouped_wo_a_forward      mxfp8_linear_bf16_grouped_raw_v2
  attn.wo_b                                attention.py:958/1120 linear(fp8)               mxfp8_linear_bf16_raw_v2
  attn.indexer.wq_b                        compressed.py:517/523 linear(fp8)               mxfp8_linear_bf16_raw_v2
  engram.wkv                               engram.py:96 linear(fp8)                        mxfp8_linear_bf16_raw_v2
  ffn.shared_experts.gate_up / down DIFFERENT -> inside xv_moe_forward_exact (moe.py:428), not a separate module   mxfp8_linear_bf16_raw_v2
The two ops are called nowhere else (xvendor_dispatch.py:249, 284, 315, 317), so lm_head, router, compressor, indexer wk,
routed experts and attention stay on the INT8/exact route, as in the overlay.
Differences that c7 checks: wq_b folds row-permuted codes with per-row scales (fold_weight(w_scale_rows=1)); each output
element must not depend on its column position. Shared experts: same op, same weights, only the caller differs.

Weights: the trainer re-quantizes its masters every model forward (weights.encoded, canonical_fp8_block == to_release),
so the codes handed to the op are the bytes the rollout loads. The fold is cached per codes OBJECT and tagged with the
optimizer step; new_step(k) after every optimizer step clears the cache, and any lookup that finds a fold from an
older step, or codes/scales modified in place since the fold, raises StaleFold.
Backward: unchanged (the trainer's own dequantize + BF16 vjp). Bit equality is a forward contract.
"""
from __future__ import annotations

import hashlib
import os
import weakref
from typing import Any

import torch

SWITCH = "VLLM_XVENDOR_DENSE"
_STATE: dict[str, Any] = {"step": 0, "cache": {}, "calls": {"dense": 0, "grouped": 0}, "folds": 0, "installed": False}


class StaleFold(RuntimeError):
    pass


def enabled() -> bool:
    v = os.environ.get(SWITCH, "").strip().lower()
    if v not in ("", "bf16", "int8", "exact"):
        raise ValueError(f"{SWITCH}={v!r}: only bf16 or unset")
    return v == "bf16"


def new_step(step: int) -> None:
    """Call after every optimizer step: every fold is made again from the re-quantized codes."""
    if step <= _STATE["step"]:
        raise ValueError(f"new_step({step}) after step {_STATE['step']}")
    _STATE["step"] = step
    _STATE["cache"].clear()


def _ver(t):
    return (t.data_ptr(), tuple(t.shape), t._version)


def get_fold(zd, codes: torch.Tensor, scales: torch.Tensor, w_scale_rows: int) -> torch.Tensor:
    key = (id(codes), id(scales), int(w_scale_rows))
    e = _STATE["cache"].get(key)
    if e is not None and (e["codes"]() is not codes or e["scales"]() is not scales):
        e = None                                     # id reused by another object: not ours
    if e is not None:
        if e["step"] != _STATE["step"]:
            raise StaleFold(f"fold made at step {e['step']} used at step {_STATE['step']}")
        if (_ver(codes), _ver(scales)) != e["ver"]:
            raise StaleFold("codes or scales changed in place since they were folded")
        return e["w"]
    w = zd.fold_weight(codes, scales, w_scale_rows)
    _STATE["cache"][key] = {"codes": weakref.ref(codes), "scales": weakref.ref(scales), "step": _STATE["step"],
                            "ver": (_ver(codes), _ver(scales)), "w": w}
    _STATE["folds"] += 1
    return w


class _XvProxy:
    """dsv41_xvendor_C with its two dense MXFP8 ops routed to zm_bf16_dense; every other attribute is the real one."""

    def __init__(self, real, zd):
        self._real, self._zd = real, zd

    def __getattr__(self, name):
        return getattr(self._real, name)

    def mxfp8_linear_bf16_raw_v2(self, x, w_u8, ws_u8, w_scale_rows):
        _STATE["calls"]["dense"] += 1
        w = get_fold(self._zd, w_u8, ws_u8, int(w_scale_rows))
        return self._zd.dense_forward(x.contiguous(), w)

    def mxfp8_linear_bf16_grouped_raw_v2(self, x_g, w_g, ws_g, w_scale_rows):
        # same as the overlay: dense_forward per group on X_g[g], concatenated group-major along columns
        _STATE["calls"]["grouped"] += 1
        outs = [self._zd.dense_forward(x_g[g].contiguous(), get_fold(self._zd, w_g[g], ws_g[g], int(w_scale_rows)))
                for g in range(int(w_g.shape[0]))]
        return torch.cat(outs, dim=1)


def route_info(zd=None) -> dict:
    """What must be equal on trainer and rollout: switch, DENSE_ROUTE_VERSION, Triton version, GEMM kernel source and
    the sha256 of zm_bf16_dense.py."""
    if not enabled():
        return {"dense": "int8"}
    if zd is None:
        zd = _STATE.get("zd")
    if zd is None:
        import zm_bf16_dense as zd
    import triton
    src = getattr(zd, "__file__", None)
    return {"dense": "bf16", "dense_route_version": int(zd.DENSE_ROUTE_VERSION), "triton": triton.__version__,
            "gemm": zd._gemm_kernel()[1],
            "module_sha256": hashlib.sha256(open(src, "rb").read()).hexdigest() if src else None}


def compare_route(trainer: dict, rollout: dict | None) -> list[str]:
    """[] if equal. A batch without the record is accepted only when both sides are on the default INT8 route."""
    if rollout is None:
        return [] if trainer.get("dense") == "int8" else ["batch has no dense_route record but the trainer runs bf16"]
    keys = sorted(set(trainer) | set(rollout))
    return [f"dense_route.{k}: trainer {trainer.get(k)!r} != rollout {rollout.get(k)!r}" for k in keys
            if trainer.get(k) != rollout.get(k)]


def install(xd=None, zd=None, log=print) -> dict:
    """Route the two ops through the BF16 path (only when VLLM_XVENDOR_DENSE=bf16). Returns route_info()."""
    if not enabled():
        return route_info()
    if zd is None:
        import zm_bf16_dense as zd
    if xd is None:
        import importlib
        xd = importlib.import_module("megatron.lite.model.deepseek_v41.vllm.xvendor_dispatch")
    real = xd.get_xv()
    if not isinstance(real, _XvProxy):
        xd._XV_EXT = _XvProxy(real, zd)
    _STATE["installed"] = True
    _STATE["zd"] = zd
    info = route_info(zd)
    log(f"[zm dense] {SWITCH}=bf16: {info}")
    return info


def stats() -> dict:
    return {"step": _STATE["step"], "folds": _STATE["folds"], "calls": dict(_STATE["calls"]), "installed": _STATE["installed"]}
