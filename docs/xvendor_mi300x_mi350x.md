# DeepSeek-V4.1-Flash exact INT8 route on AMD MI300X (gfx942) and MI350X (gfx950)

This branch holds the files needed to run the cross-vendor exact route
(`xvendor_dsv41` + the `dsv41_xvendor_C` extension) on vLLM **v0.33.0**, so
that MI300X and MI350X give the same log-prob bits for the same tokens.

## Commits

1. Upstream snapshot: the vLLM v0.33.0 files that the overlay hooks at run time
   (`vllm-project/vllm@4ba787ec`), unmodified.
2. Ao Shen's files from `ef45e17` (V4.8), byte-equal. Their own branch is based
   on vLLM 0.35.0rc1 (`vllm@203b1554d0`); **that combination has not been run on
   MI300X**. What was run is these files on the v0.33.0 image (this branch).
3. Our additions: this document, `tools/zm_rollout/`, `tests/xvendor_gfx942/`,
   `tests/cross_chip/`, `CHANGED.txt`. No file of commits 1-2 is changed.

## How it runs

The overlay is not installed into the vLLM package: it goes on `PYTHONPATH` of
the official ROCm image `vllm/vllm-openai-rocm:v0.33.0` with
`VLLM_XVENDOR_BI=1`, and its `sitecustomize.py` patches the hooked modules in
every worker (`PYTHONPATH=$REPO/vllm/model_executor/xvendor_dsv41:$REPO/vllm/model_executor`,
see `tests/cross_chip/README.md`). The extension is built in the same image:

```bash
XVENDOR_AMD_ARCH=gfx942 bash csrc/xvendor/build_xvendor.sh   # MI300X
XVENDOR_AMD_ARCH=gfx950 bash csrc/xvendor/build_xvendor.sh   # MI350X (default)
```

The image needs the rocThrust/rocPRIM headers and a `libamdhip64.so` link for
the build: `tests/xvendor_gfx942/fix_image.sh` does both.

## Shared RoPE tables (`tools/zm_rollout/`)

The overlay builds the RoPE cos/sin table with numpy (`loader.py`), whose last
bits depend on the host's libm/SIMD path. `tools/zm_rollout/rope_cr.py dump`
builds correctly rounded tables instead (mpmath; CPU only, slow for all 2^20
positions); `rope/ROPE_SHA256.json` holds the expected sha256 of the two files.
`rollout/sitecustomize.py` runs the overlay's own hook, then
`rope_rollout.install()` swaps both builder names for the file tables, checks
the sha256 and compares the first 8,192 rows with the original builder; any
failure exits the process. Within 8K positions the tables equal the numpy ones.
The tables (2 x 268 MB) are not in git.

`rollout/apply_chain.py` turns a chain of trainer deltas into one cumulative
`sparse_disk/2` delta (release to current), which the overlay applies at server
start (`VLLM_XVENDOR_SPARSE_DELTA_DIR`). Tests: `tools/zm_rollout/tests`
(CPU; the RoPE tests need the generated tables).

## Checks (`tests/xvendor_gfx942/`)

- 28 kernel contracts: `pytest tests/kernels/test_xvendor_dsv41_contracts.py`
  writes `contracts.json`; `compare.py` compares it by name with the digests in
  `recorded/` (those digests come from **Ao Shen's runs** on MI350X and H200).
- Full model, step 0: `preflight.py` (hooks present, V2 model runner),
  `engram_fp8_check.py`, and `full_parity.py`: record greedy trajectories on
  one chip (prompt, prompt ids, generated ids and the FP32 log-prob bits, as the
  RL driver's step-0 recorder writes them), then on the other chip
  `full_parity.py collect --recorded REFERENCE.json --out RUN.json` (free
  generation plus teacher-forced replay of the reference tokens) and
  `full_parity.py compare RUN.json REFERENCE.json` (ids, log-prob bits, text,
  top-20). Any path is accepted. **No reference trajectory file is shipped**;
  only the contract digests above are in `recorded/`.
- Cross-chip, self-contained: `tests/cross_chip/` (260 synthetic prompts,
  180,496 generated tokens; same ids on both chips, generated ids and log-prob
  bits compared, plus order/alone/replay checks on each chip and a negative
  control). Its README has the server, run, compare and benchmark commands.

## Results

- Contracts: 28/28 digests equal on MI300X, MI350X and H200.
- Full 552B model, step 0: log-prob bits equal MI300X vs MI350X (32/32
  requests), Engram check 0 differences.

## Faster BF16 routes (optional)

`tools/bf16_route/` replaces the dense MXFP8 linears and the routed-expert GEMMs
with BF16 Triton routes that give equal bits on MI300X and MI350X (different
bits from the INT8 route). Switched on with `VLLM_XVENDOR_DENSE=bf16` and
`VLLM_XVENDOR_MOE=ogs`; see its README for the one-GPU contracts and the
180,496-token check with both on.
