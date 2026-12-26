# BF16 routes for the exact DeepSeek-V4.1-Flash path (dense and routed experts)

Two optional, faster replacements for parts of `dsv41_xvendor_C`, with the same
output bits on MI300X (gfx942) and MI350X (gfx950):

- **Dense** (`zm_bf16_dense.py`, `VLLM_XVENDOR_DENSE=bf16`): each MXFP8 weight is
  folded once into BF16 (E4M3 code x 2^(scale-127) is exact in BF16 for scales
  3..246, checked at load); activations keep the route's MXFP8 quantization and
  are folded the same way by one fused Triton kernel. The GEMM is vLLM's
  persistent Triton matmul with one pinned config (plus a small-M config that
  gives the same bits for every M). Products are exact; sums are FP32.
- **Routed experts** (`zm_bf16_moe_v4.py`, `VLLM_XVENDOR_MOE=ogs`): the two
  grouped GEMMs per MoE layer go to triton_kernels' `matmul_ogs` with pinned flags
  (block_m 32, block_n 64, block_k 256, split_k 1), on true per-expert row counts
  (no padding rows). Router, gather/quantization, activation and the fixed-order
  combine stay on the INT8 route. The raw MXFP4 weights are kept; a strided copy
  for `matmul_ogs` is added and refreshed after every RL weight reload.

The BF16 routes give different bits from the INT8 route (FP32 sums are rounded
differently), but the same bits on both chips and for every batch composition.

## Files

| File | What |
|---|---|
| `zm_bf16_dense.py` | dense route (stable API: `fold_weight`, `quant_fold`, `dense_forward`, `DenseFn`) |
| `zm_bf16_moe.py` | routed-expert route, base: `prepare`, `refresh`, fold kernel, `matmul_ogs` setup |
| `zm_bf16_moe_v2.py` | no padding rows, bounded fold, optional small-T flags (off) |
| `zm_bf16_moe_v4.py` | what the overlay uses: v2 plus a guarded metadata cache that is never used for inference tensors (vLLM runs under `torch.inference_mode()`), and an inference-safe `refresh` |
| `overlay/` | `sitecustomize.py` (fail-closed switches), `xv_dense_switch.py`, `xv_moe_ogs_switch.py` (custom ops `zmbf16::dense`, `zmbf16::moe_ogs`, RL reload hooks) |
| `tests/` | GPU contracts (`run_gpu_tests.sh`), CPU tests (`test_v4_inference_cpu.py`, `test_sitecustomize.sh`) |

The MoE files keep their version numbers (v1 base, v2, v4; `MOE_ROUTE_VERSION` 1,
`MOE_IMPL` 4 in the log) because each imports the one before; their code is the
code that was run on both chips.

## One GPU (each chip)

```bash
REPO=$PWD XV_SO=/path/to/dsv41_xvendor_C.so OUT=/tmp/bf16_out bash tools/bf16_route/tests/run_gpu_tests.sh 0
python3 tests/xvendor_gfx942/compare.py $OUT_A/bf16_gfx942.json $OUT_B/bf16_gfx950.json
python3 tests/xvendor_gfx942/compare.py $OUT_A/moe_route_v4_gfx942.json $OUT_B/moe_route_v4_gfx950.json
```

It runs the dense and `matmul_ogs` contracts (hashes, adversarial inputs, small-M
config, timings), the MoE route against the INT8 kernel's shapes with padding,
the metadata-cache contracts, and the inference-mode contracts through the
overlay op with graph capture and replay.

CPU only: `python3 tools/bf16_route/tests/test_v4_inference_cpu.py` (needs torch)
and `bash tools/bf16_route/tests/test_sitecustomize.sh`.

## 180,496-token cross-chip check with both routes on

Use `tests/cross_chip/` as described in its README, with the server started with
these changes (8 GPUs, each chip):

```bash
  -e VLLM_XVENDOR_DENSE=bf16 -e VLLM_XVENDOR_MOE=ogs -e ZM_BF16_SMALL_MAX_M=64 \
  -e PYTHONPATH=/repo/tools/bf16_route/overlay:/repo/tools/bf16_route:/repo/vllm/model_executor/xvendor_dsv41:/repo/vllm/model_executor \
```

(instead of the README's `PYTHONPATH`; everything else as there: exact route
variables, 0.80 memory, prefix caching off). The server log must hold
`[fast_bf16] dense -> bf16` and `[fast_bf16] moe -> ogs (zm_bf16_moe_v4 route v1 impl 4`
once per rank (8 each) and no `[fast_bf16 sitecustomize] FATAL`. Then run gen,
shuffle, reverse, alone, replay and the cross-chip compares with
`--expect-requests 260 --expect-tokens 180496`. The INT8 route's results are
not a reference here (different bits by design); compare BF16 runs with BF16 runs.

Measured (8 GPUs, `vllm bench serve` 1024 in / 256 out, 512 prompts,
concurrency 64): output tokens/s MI300X 678 (INT8 route 430, dense only 602),
MI350X 1,081 (INT8 route 622, dense only 669); 0 of 180,496 tokens differ
between the chips, and shuffle, alone and replay give 0 differences on each.

## Not tested yet

- The packaged `overlay/sitecustomize.py` has only run on the CPU
  (`tests/test_sitecustomize.sh`). The full-model result above came from a
  version with one more switch (for a separate HIP library that is not part of
  this tree); the dense and expert switch logic is the same.
- Reloading RL weights with the BF16 routes on has not been run on the full
  model. The 3-step RL run used the INT8 route on both sides; the reload hooks
  here are covered only by the one-GPU refresh contract (experts) and a CPU test
  (dense).
- The MI350X INT8 route figure (622 tokens/s) was measured with the default
  memory limit, not `--gpu-memory-utilization 0.80`.
