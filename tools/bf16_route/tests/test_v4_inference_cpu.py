# SPDX-License-Identifier: Apache-2.0
"""CPU check of zm_bf16_moe_v4's cache logic under torch.inference_mode (no GPU, no triton).

Stubs: triton, zm_bf16_moe (v1) and zm_bf16_moe_v2 are replaced by fakes whose "ragged
metadata" is just the per-expert counts, and whose GEMM returns the counts it was given.
Real: torch and the zm_bf16_moe_v4 source file (and zm_bf16_moe_v3 if present, to show its failure).
  python3 tests/test_v4_inference_cpu.py   (exit 0 = all as expected)
"""
import importlib.util
import pathlib
import sys
import types

import torch

HERE = pathlib.Path(__file__).resolve().parents[1]   # the directory holding zm_bf16_moe_v4.py
fails = 0


def ok(name, cond, note=""):
    global fails
    print(("ok    " if cond else "WRONG ") + name, note)
    fails += not cond


tri = types.ModuleType("triton")
tri.jit = lambda f: f
tri.cdiv = lambda a, b: -(-a // b)
tl = types.ModuleType("triton.language")
tl.constexpr = int
tri.language = tl
sys.modules["triton"], sys.modules["triton.language"] = tri, tl

BUILDS = {"n": 0}


class H:
    def __init__(self):
        self.w = torch.zeros(4)
        self._scale = torch.zeros(4)
        self.pc = None


v1 = types.ModuleType("zm_bf16_moe")
v1.MOE_ROUTE_VERSION = 1
v1.OGS_FLAGS = {}
v1.STATS = {"bytes": 0}
v1.prepare = lambda W, Ws: H()


def _refresh(h, W, Ws):
    h.w.copy_(W)
    h._scale.copy_(Ws)


v1.refresh = _refresh
v1._data = lambda x: x


def _ragged(col, T):
    BUILDS["n"] += 1
    return ("rag", col.clone(), T)


v1._setup = lambda: {"ragged": _ragged, "matmul": lambda A, w, b, rag, *a: rag[1].to(torch.float32).repeat(A.shape[0], 1),
                     "update": lambda f: None}
v2 = types.ModuleType("zm_bf16_moe_v2")
v2.OGS_FLAGS, v2.SMALL_T_FLAGS = {}, {}
v2._small_t_max = lambda: 0
v2.fold_rows_bounded = lambda A, As, off: A
v2._set_flags = lambda f: None
v2._flags_for = lambda T: {}
sys.modules["zm_bf16_moe"], sys.modules["zm_bf16_moe_v2"] = v1, v2


def load(name):
    spec = importlib.util.spec_from_file_location(name, HERE / f"{name}.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


torch.cuda.is_current_stream_capturing = lambda: False   # CPU-only torch build
v4 = load("zm_bf16_moe_v4")
v3 = load("zm_bf16_moe_v3") if (HERE / "zm_bf16_moe_v3.py").exists() else None
ok("v4_impl_4_route_1", v4.MOE_IMPL == 4 and v4.MOE_ROUTE_VERSION == 1)
A = torch.zeros(8, 2)
h = H()
c_a = torch.tensor([0, 2, 5, 5], dtype=torch.int32)
c_b = torch.tensor([0, 5, 5, 5], dtype=torch.int32)

with torch.inference_mode():
    off = c_a.clone()
    if v3 is not None:
        try:
            v3.clear_cache()
            v3.moe_gemm(A, A, h, off, False)
            ok("v3_raises_on_inference_offsets", False, "no error")
        except RuntimeError as e:
            ok("v3_raises_on_inference_offsets", "Inference tensors do not track version counter" in str(e), str(e)[:80])
    v4.clear_cache()
    n0 = BUILDS["n"]
    y1 = v4.moe_gemm(A, A, h, off, False)
    off.copy_(c_b)                          # in place, between gate_up and down
    y2 = v4.moe_gemm(A, A, h, off, False)
    ok("v4_inference_no_error_rebuilds_each_call", BUILDS["n"] - n0 == 2 and v4._ENTRY["ragged"] is None)
    ok("v4_inference_uses_current_counts", y1[0].tolist() == [2, 3, 0] and y2[0].tolist() == [5, 0, 0])
    hi = v4.prepare(None, None)             # handle made in inference mode
    ok("handle_is_inference", hi.w.is_inference())

try:
    v4.refresh(hi, torch.ones(4), torch.ones(4))
    ok("v4_refresh_outside_inference_mode", bool((hi.w == 1).all()))
except RuntimeError as e:
    ok("v4_refresh_outside_inference_mode", False, str(e)[:80])
try:
    v1.refresh(hi, torch.ones(4), torch.ones(4))
    ok("v1_refresh_outside_inference_raises (shows the hazard)", False, "no error")
except RuntimeError as e:
    ok("v1_refresh_outside_inference_raises (shows the hazard)", "nference" in str(e), str(e)[:80])

off = c_a.clone()                           # normal tensors: v3 behaviour
v4.clear_cache()
n0 = BUILDS["n"]
v4.moe_gemm(A, A, h, off, False)
v4.moe_gemm(A, A, h, off, False)
ok("v4_normal_mode_one_build_shared", BUILDS["n"] - n0 == 1 and v4._ENTRY["ragged"] is None)
v4.moe_gemm(A, A, h, off, False)
off.copy_(c_b)
y = v4.moe_gemm(A, A, h, off, False)
ok("v4_normal_mode_inplace_rebuilds", y[0].tolist() == [5, 0, 0])
print("cases wrong:", fails)
sys.exit(fails)
