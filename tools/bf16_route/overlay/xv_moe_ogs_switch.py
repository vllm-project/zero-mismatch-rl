# SPDX-License-Identifier: Apache-2.0
"""VLLM_XVENDOR_MOE=ogs: dsv41_xvendor_C's routed-expert GEMMs (moe_mxfp4_grouped_mm_raw_v2,
gate_up and down, EP and non-EP) go to zm_bf16_moe (pinned matmul_ogs). Router, input
quantization/gather, SiLU-clamp quantization and the fixed-order combine
(moe_finalize_bf16 / moe_ep_finalize_bf16) stay on the INT8 route; vLLM's index_add_
combine is never used.

Weights: the INT8 route's raw MXFP4 bytes (routed.w13_weight / w2_weight + scales, the
checkpoint layout [E, N, K/2] / [E, N, K/32]) are KEPT (RL reload writes them, hash
checks read them). A matmul_ogs copy (strided layout, same E2M1 bytes transposed; scales
transposed) is ADDED per tensor, made lazily on the first call (vLLM's profiling run,
before graph capture) and refreshed in place after every RL weight reload.
"""
import os

import torch

_CACHE = {}          # W data_ptr -> (handle, W, Ws)
_STATE = {"announced": False}


def _zm():
    import zm_bf16_moe_v4 as z
    return z


def _announce():
    if not _STATE["announced"]:
        _STATE["announced"] = True
        z = _zm()
        print(f"[fast_bf16] moe -> ogs (zm_bf16_moe_v4 route v{z.MOE_ROUTE_VERSION} impl {z.MOE_IMPL}, small-T max {z._small_t_max()}, flags {z.OGS_FLAGS}, pid {os.getpid()})", flush=True)


def _handle(W, Ws):
    key = W.data_ptr()
    ent = _CACHE.get(key)
    if ent is None:
        _announce()
        z = _zm()
        ent = (z.prepare(W, Ws), W, Ws)
        _CACHE[key] = ent
        if len(_CACHE) % 20 == 0:
            print(f"[fast_bf16] moe ogs copies {len(_CACHE)}, {z.STATS['bytes'] / 2**30:.2f} GiB (pid {os.getpid()})", flush=True)
    return ent[0]


@torch.library.custom_op("zmbf16::moe_ogs", mutates_args=())
def moe_ogs(A_u8: torch.Tensor, As_u8: torch.Tensor, W: torch.Tensor, Ws: torch.Tensor,
            offsets: torch.Tensor, zero_unused: bool) -> torch.Tensor:
    return _zm().moe_gemm(A_u8, As_u8, _handle(W, Ws), offsets, zero_unused)


@moe_ogs.register_fake
def _(A_u8, As_u8, W, Ws, offsets, zero_unused):
    return A_u8.new_empty((A_u8.shape[0], W.shape[1]), dtype=torch.bfloat16)


def refresh_all():
    z = _zm()
    for h, W, Ws in _CACHE.values():
        z.refresh(h, W, Ws)
    print(f"[fast_bf16] moe ogs refreshed {len(_CACHE)} copies after weight reload (pid {os.getpid()})", flush=True)


def install(xv_module):
    if getattr(xv_module, "_zm_moe_ogs", False):
        return

    def mm(A_u8, As_u8, W_mxfp4, Ws_u8, offsets, ep_size=1, zero_unused=True):
        return torch.ops.zmbf16.moe_ogs(A_u8, As_u8, W_mxfp4, Ws_u8, offsets, bool(zero_unused))

    xv_module.moe_mxfp4_grouped_mm_raw_v2 = mm
    xv_module._zm_moe_ogs = True


def check():
    z = _zm()
    for name in ("prepare", "refresh", "moe_gemm", "moe_gemm_bf16", "MOE_ROUTE_VERSION", "MOE_IMPL"):
        getattr(z, name)


def patch():
    try:
        from vllm.model_executor.xvendor_dsv41 import loader, patch as xpatch, runtime as rt
    except ImportError:
        from xvendor_dsv41 import loader, patch as xpatch, runtime as rt
    orig = loader.load_xvendor_ext

    def wrapped():
        m = orig()
        install(m)
        return m

    loader.load_xvendor_ext = wrapped
    rt.load_xvendor_ext = wrapped
    # RL weight reload: refresh the ogs copies after the raw bytes changed (fail closed: both hooks must exist)
    o_delta = xpatch._apply_xvendor_sparse_delta

    def delta(*a, **k):
        out = o_delta(*a, **k)
        if _CACHE:
            refresh_all()
        return out

    xpatch._apply_xvendor_sparse_delta = delta
    import vllm.v1.worker.gpu_worker as gw
    o_reload = gw.Worker.xvendor_rl_reload_weights

    def reload(self, *a, **k):
        out = o_reload(self, *a, **k)
        refresh_all()
        return out

    gw.Worker.xvendor_rl_reload_weights = reload
