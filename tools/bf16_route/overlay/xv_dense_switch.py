# SPDX-License-Identifier: Apache-2.0
"""Dense switch. Reencode copies run in inference mode when the BF16 copy is an inference tensor.
VLLM_XVENDOR_DENSE=bf16: run every dsv41_xvendor_C dense MXFP8 linear through the
BF16 dense route (zm_bf16_dense: exact fold of the weights, fused MXFP8 quantize+fold
of the activations, pinned GEMM). Everything else stays on the INT8/exact route.

Covered (R xvendor_dsv41/patch.py:59-113 and runtime.py; per backbone layer, 40):
  attn.fused_wqa_wkv, attn.wq_b, attn.wo_a (grouped, G=8), attn.wo_b,
  attn.indexer.wq_b (index-source layers), engram.wkv (layers 1, 14),
  ffn.shared_experts.gate_up_proj, ffn.shared_experts.down_proj
i.e. every module whose forward goes through XVendorDenseWeight.linear_bf16 or
XVendorGroupedDenseWeight.linear_bf16_grouped. Not covered: lm_head, router gate,
compressor wkv/wgate, indexer wk/weights_proj (BF16 weights through
xv.bf16_linear_exact), routed experts (INT8 MoE), attention, norms.

Weights are folded lazily on the first call of each module (vLLM's profiling run,
before graph capture) and kept next to the FP8 bytes, which the RL reload and
hash checks still read; reencode_inplace refolds in place (same storage, so
captured graphs see the new weights). Extra memory: the BF16 copy, 2 bytes per
weight; the running total per rank is logged.
Switch point: M <= $ZM_BF16_SMALL_MAX_M (default 64) uses the small config; the
bits are equal for every M (run_bf16.py contract), so this choice is speed only.
"""
import os

import torch

_STATE = {"bytes": 0, "folds": 0, "announced": False}


def _zm():
    import zm_bf16_dense as z
    return z


@torch.library.custom_op("zmbf16::dense", mutates_args=())
def dense_op(x: torch.Tensor, w_bf16: torch.Tensor) -> torch.Tensor:
    return _zm().dense_forward(x, w_bf16)


@dense_op.register_fake
def _(x, w_bf16):
    return x.new_empty((x.shape[0], w_bf16.shape[0]), dtype=torch.bfloat16)


def _announce():
    # printed once per process on the first dense call, i.e. only in model-runner
    # processes (8 lines for DP8), not in every Python process that imports the hook
    if not _STATE["announced"]:
        _STATE["announced"] = True
        z = _zm()
        print(f"[fast_bf16] dense -> bf16 (zm_bf16_dense v{z.DENSE_ROUTE_VERSION}, "
              f"small_max_m={os.environ.get('ZM_BF16_SMALL_MAX_M', '64')}, gemm={z._gemm_kernel()[1]}, pid {os.getpid()})",
              flush=True)


def _note_fold(t):
    _announce()
    _STATE["bytes"] += t.numel() * t.element_size()
    _STATE["folds"] += 1
    if _STATE["folds"] % 50 == 0:
        print(f"[fast_bf16] dense bf16 folded {_STATE['folds']} weights, {_STATE['bytes'] / 2**30:.2f} GiB (pid {os.getpid()})", flush=True)


def install(loader_mod):
    z = _zm()
    D, G = loader_mod.XVendorDenseWeight, loader_mod.XVendorGroupedDenseWeight
    if getattr(D, "_zm_bf16", False):
        return
    d_reenc, g_reenc = D.reencode_inplace, G.reencode_inplace

    def d_lin(self, X):
        if getattr(self, "_bf16", None) is None:
            self._bf16 = z.fold_weight(self.W_u8, self.Ws, self.w_scale_rows)
            _note_fold(self._bf16)
        return torch.ops.zmbf16.dense(X.reshape(-1, X.shape[-1]), self._bf16).view(*X.shape[:-1], self.N)

    def d_reencode(self, W, Ws):
        d_reenc(self, W, Ws)
        if getattr(self, "_bf16", None) is not None:
            with torch.inference_mode(self._bf16.is_inference()):   # made in vLLM's profiling run
                self._bf16.copy_(z.fold_weight(self.W_u8, self.Ws, self.w_scale_rows))

    def g_lin(self, X_g):
        if getattr(self, "_bf16", None) is None:
            self._bf16 = torch.stack([z.fold_weight(self.W_g_u8[g], self.Ws_g[g], self.w_scale_rows)
                                      for g in range(self.G)])
            _note_fold(self._bf16)
        outs = [torch.ops.zmbf16.dense(X_g[g], self._bf16[g]) for g in range(self.G)]
        return torch.cat(outs, dim=1)        # [M, G*gN], group-major columns as the INT8 kernel

    def g_reencode(self, W, Ws):
        g_reenc(self, W, Ws)
        if getattr(self, "_bf16", None) is not None:
            with torch.inference_mode(self._bf16.is_inference()):
                self._bf16.copy_(torch.stack([z.fold_weight(self.W_g_u8[g], self.Ws_g[g], self.w_scale_rows)
                                              for g in range(self.G)]))

    D.linear_bf16, D.reencode_inplace = d_lin, d_reencode
    G.linear_bf16_grouped, G.reencode_inplace = g_lin, g_reencode
    D._zm_bf16 = True


def check():
    """Fail now if the module cannot be imported."""
    z = _zm()
    for name in ("fold_weight", "quant_fold", "dense_forward", "DENSE_ROUTE_VERSION"):
        getattr(z, name)


def patch():
    try:
        from vllm.model_executor.xvendor_dsv41 import loader
    except ImportError:
        from xvendor_dsv41 import loader
    install(loader)
