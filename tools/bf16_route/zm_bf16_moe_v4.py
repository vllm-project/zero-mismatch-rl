# SPDX-License-Identifier: Apache-2.0
"""zm_bf16_moe_v4: the routed-expert BF16 route used by the overlay (v3, made safe for inference tensors). Same arithmetic.

MOE_ROUTE_VERSION = 1 (valid-row bits equal v1, v2, v3). MOE_IMPL = 4 (logged).
Change against v3 (not shipped; it failed in vLLM: its cache key reads offsets._version, and
tensors created under torch.inference_mode() raise "Inference tensors do not track
version counter"):
  * offsets.is_inference(): the implicit cache is never read or written; the ragged
    metadata is rebuilt on every call (the cache is also cleared). Nothing else is used
    as a substitute key, so old counts can never be reused. ragged= explicit still works.
  * refresh(): the copy into the matmul_ogs weight copy runs under inference_mode when
    that copy is an inference tensor (made during vLLM's profiling run), so an RL reload
    called outside inference mode does not raise "Inplace update to inference tensor".
Normal tensors: exactly v3's behaviour (below).
Fold kernel, flags and small-T candidate (d) are v2's (imported, unchanged).

Ragged metadata sharing (the only change against v2):
  * Explicit: meta = ragged_for(offsets, T) and moe_gemm(..., ragged=meta) for both GEMMs
    of a layer. Nothing is cached on that path.
  * Implicit (ragged=None, as the overlay calls it): one entry is cached and used AT MOST
    ONCE more, then dropped (gate_up builds it, down uses it). Key: offsets object
    identity, offsets._version, data_ptr, T, and the capture state. A third call always
    rebuilds.
  * offsets._version changes on torch in-place ops (copy_, +=, index_put_, ...). It does
    NOT change when a custom kernel (Triton, HIP extension, a graph replay) writes into
    the tensor. A caller that refills one offsets buffer that way between gate_up and down
    must pass ragged= explicitly or call clear_cache(). Between layers the entry is gone
    anyway after its second use.
  * Capture: an entry built while a CUDA/HIP graph is capturing is only returned to the
    same capture (same capture stream and still capturing), never to an eager call or to
    another capture. Its tensors live in that graph's memory pool; each replay recomputes
    them from that graph's own offsets buffer, so alternating graphs each use their own
    counts. The cache holds at most one entry, and drops it after its second use or at the
    next miss, so it can keep at most one pool block alive between calls; it never reads
    it after the capture ended.
"""
import torch

import zm_bf16_moe as v1
import zm_bf16_moe_v2 as v2

MOE_ROUTE_VERSION = v1.MOE_ROUTE_VERSION
MOE_IMPL = 4
OGS_FLAGS = v2.OGS_FLAGS
SMALL_T_FLAGS = v2.SMALL_T_FLAGS
STATS = v1.STATS
prepare = v1.prepare
fold_rows_bounded = v2.fold_rows_bounded
_small_t_max = v2._small_t_max
STATS_V4 = {"rebuilds_inference": 0}
_ENTRY = {"key": None, "ragged": None, "uses": 0, "off": None}


def clear_cache():
    _ENTRY.update(key=None, ragged=None, uses=0, off=None)


def _capture_tag():
    if torch.cuda.is_current_stream_capturing():
        return ("capture", torch.cuda.current_stream().cuda_stream)
    return ("eager",)


def ragged_for(offsets, T):
    """Build the ragged metadata: true per-expert counts, nrows = T as a host bound. Not cached."""
    off = offsets.to(torch.int32)
    col = (off[1:] - off[:-1]).contiguous()
    return v1._setup()["ragged"](col, T)


def refresh(h, W_u8, Ws_u8):
    """v1.refresh, run in inference mode when the target storage is an inference tensor."""
    inf = bool(v1._data(h.w).is_inference() or v1._data(h._scale).is_inference())
    with torch.inference_mode(inf):
        v1.refresh(h, W_u8, Ws_u8)


def _cached_ragged(offsets, T):
    if offsets.is_inference():
        clear_cache()
        STATS_V4["rebuilds_inference"] += 1
        return ragged_for(offsets, T)
    key = (id(offsets), offsets._version, offsets.data_ptr(), T, _capture_tag())
    if _ENTRY["key"] == key and _ENTRY["uses"] == 1:
        rag = _ENTRY["ragged"]
        clear_cache()                       # second use: drop it
        return rag
    rag = ragged_for(offsets, T)
    _ENTRY.update(key=key, ragged=rag, uses=1)
    _ENTRY["off"] = offsets                 # strong ref: the id cannot be reused meanwhile
    return rag


def moe_gemm_bf16(A_bf16, h, offsets, zero_unused=True, flags=None, ragged=None):
    r = v1._setup()
    T = A_bf16.shape[0]
    v2._set_flags(flags or v2._flags_for(T))
    rag = ragged if ragged is not None else _cached_ragged(offsets, T)
    y = r["matmul"](A_bf16.contiguous(), h.w, None, rag, None, None, None, h.pc)
    if zero_unused:
        rows = torch.arange(T, device=A_bf16.device)
        y = torch.where((rows < offsets.to(torch.int32)[-1])[:, None], y,
                        torch.zeros((), dtype=y.dtype, device=y.device))
    return y


def moe_gemm(A_u8, As_u8, h, offsets, zero_unused=True, flags=None, ragged=None):
    return moe_gemm_bf16(fold_rows_bounded(A_u8, As_u8, offsets), h, offsets, zero_unused, flags, ragged)
