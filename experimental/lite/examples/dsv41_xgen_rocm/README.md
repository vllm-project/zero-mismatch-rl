# DeepSeek-V4.1-Flash RL across AMD generations (trainer gfx950, rollout gfx942)

The trainer side of a zero-mismatch RL test for DeepSeek-V4.1-Flash. The mLite `impl=vllm` trainer runs on 8 × MI350X (gfx950). The vLLM rollout runs on 8 × MI300X (gfx942). Both use the exact INT8 cross-vendor route (`VLLM_XVENDOR_BI=1`, `dsv41_xvendor_C`), and every step checks that trainer and rollout log-prob bits are equal.

## Base
1. Check out ISEEKYAN/Megatron-LM `5f14c7ef6` (head of the open PR #257).
2. Copy this tree on top.

Commit 2 holds the cross-vendor forward files and the original H200 streaming driver (unchanged). Commit 3 holds ours.

## Files (this folder)
| File | What |
|---|---|
| `run_zm_rl.py` | The RL driver, changed from `run_mlite_full552b_rl.py` (see the diff of commit 3). Adds AdamW with FP32 master/m/v, a GRPO loss normalised by the global token count, a bit gate before the optimizer step, a stale-weights control, a delta chain with weights ids, a dense digest across ranks, and process-group timeouts. `--low-host-mem` builds each block on its GPU and loads ranks one after another. |
| `zm_rl_lib.py` | Optimizer, loss, sharding, delta chain and checks. Also the AMD run-time patches (Hadamard guard, `mm(out_dtype)` probe, RoPE from verified tables) and the routing recorder. |
| `first_hour_checks.py` | Checks c1–c7 on one GPU: environment, imports, `mm(out_dtype)`, quantizers CPU == GPU, RoPE tables, a cut model (forward/backward, packing, zero-gradient rule, optimizer, delta export and replay), and the optional BF16 dense route. |
| `zm_dense_route.py` | Optional BF16 dense route (`VLLM_XVENDOR_DENSE=bf16`, off by default). It was **not** used in the reported result. |
| `sparse_delta.py` | The vllm#373 `sparse_disk/2` codec. The same file is in the vLLM branch: sha256 `af022007af62e85b509856189dc8f0d6a5cb82b538405ea92aabff2d9445f648`. |
| `tools/rope_cr.py`, `rope/ROPE_SHA256.json` | Generator and hashes of the correctly rounded RoPE tables. The tables are not committed: `python3 tools/rope_cr.py dump --out rope/` (needs `mpmath`). |
| `rollout/make_prompts.py` | The synthetic maths prompts. c6 also uses them as realistic tokens. |
| `tests/` | CPU tests. `test_cut_config.py` needs a full `5f14c7ef6` checkout on `PYTHONPATH`. |

## Run order
1. Build the extension for each chip.
2. On one GPU: `first_hour_checks.py --src-model $MODEL_DIR --mlm $MLM_ROOT --rope-dir rope/ --layers 1` (then 4). All checks must PASS.
3. On 8 GPUs: `torchrun --nproc_per_node 8 run_zm_rl.py --src-model $MODEL_DIR --batch-dir $BATCH_DIR --out-dir $OUT_DIR --rope-dir rope/ --ep 8 --steps 3 --lrs 1e-4,1e-5 --last-k-experts 2 --gpu-resident-layers 40 --low-host-mem`.

Required environment: `VLLM_XVENDOR_BI=1`, `VLLM_XVENDOR_EXT_SO=$XV_EXT_SO`, `PYTHONPATH` = this folder plus `$MLM_ROOT` plus `$MLM_ROOT/experimental/lite`. `VLLM_ROCM_USE_AITER` must be unset.

Batches come from the rollout (format `zm_batch/1`). Deltas go back as `delta_vK/`. Results and limits are in the case page.
