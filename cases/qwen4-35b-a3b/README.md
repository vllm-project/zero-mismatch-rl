# Qwen4-35B-A3B

Zero-mismatch RL for [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) (30 Gated DeltaNet layers, 10 Qwen Sparse Attention layers with NVFP4 KV cache and FP8 indexer, 256-expert top-8 MoE, 4-stream gated residuals / HyperConnections, 41 GB host-memory N-gram embeddings, and MTP-3): the vLLM rollout engine and the mLite trainer produce bit-identical token log-probs with all serving optimizations enabled.

See also the [Ascend case with verl and FSDPTurbo](ascend/README.md) for a separate 50-step DAPO experiment and two token-level checks.

## Status

| Item | Value |
|---|---|
| Rollout | vLLM, TP1 per replica, BF16 weights, NVFP4 KV cache, FP8 QSA indexer, MTP-3 (`index_share_for_mtp_iteration=true`), prefix caching, CUDA graphs, `VLLM_BATCH_INVARIANT=1` |
| Trainer | Megatron-LM (mLite) + SkyRL (`trainer.strategy=mlite`), FSDP2 with FP32 master weights, BF16 compute, POSIX `/dev/shm` shared 41 GB N-gram table |
| Evidence (BI on) | 10 DAPO-Math-17K RL steps (320 trajectories, `L <= 4,635`), `0 / 682,536` rollout/trainer log-prob bit mismatches (`max_abs = 0.0000`) after every optimizer step and 70 GB MNNVL weight sync (`6.5s`); DAPO `mean_positive_reward` `0.50 → 0.75`, AIME-2024 `pass@4` `90.00% → 93.33%` (100-step run in progress) |
| Paired BI-off control | Same config with `VLLM_BATCH_INVARIANT=0`: `3,998 / 4,096` (`97.6%`, `max_abs = 1.5658`) on step 1 and `4,005 / 4,096` (`97.8%`, `max_abs = 2.8355`) on step 2 |
| Hardware | NVIDIA GB200 (2 nodes × 4 GPUs: 4× mLite trainer + 4× vLLM TP1 rollout) |

## What was aligned

- **Gated DeltaNet (30 layers)**: `C=64` chunk-aligned Blackwell TensorCore prefill (`flashinfer.gdn_prefill.chunk_gated_delta_rule`, `630 ms → 43 ms`, `14.6×` faster than serial recurrence) with partial-chunk decode replay from chunk-boundary checkpoints, Layer-0-only parallel plan, per-layer contiguous `h_in_buf`, and matching mLite forward/backward.
- **Qwen Sparse Attention (10 layers, NVFP4 KV + FP8 indexer)**: 0-workspace deterministic 4-pass radix top-k with smallest-index tie-breaking (`bi_qsa_topk_cuda.py`, `6.4 µs`, eliminating equal-zero ReLU tie drift for `pos >= 2048`), exact block-4-aligned `PrimTS(group=8)` in the dense regime (`max_seq_len <= 2048`, `0 / 33,554,432` bit diffs vs `group=1`) with automatic `group=1` fallback for sparse `pos > 2048`, and chunked STE backward in mLite.
- **MoE (256 experts, top-8)**: Unfinalized `trtllm_bf16_moe(..., do_finalize=False)` followed by a fixed-order Triton finalize kernel (`bi_trtllm_moe_finalize`).
- **Gated residuals & norms**: Fused `tcgen05` `hc_up_gate_mix` verified bit-exact across `M=1..16384`, fixed `SPLITK=4, BK=64` `bi_hc_down_silu`, and fixed `ROWS_PER_BLOCK=8` zero-copy `layernorm_guard` (eliminating all 3,960 hidden `elementwise_kernel` copies).
- **GEMM & RoPE**: Deterministic calibration and fixed-tree `N=1` GEMV in `cublaslt_bi_cuda.py` (5 M-buckets), plus CUDA-side RoPE `cos_sin_cache` computation in mLite (eliminating an ARM64 `libm` vs SM100 `__cosf/__sinf` 1-ULP mismatch at position `3,270`).
- **Training memory & weight sync**: POSIX `/dev/shm` mmap sharing for the 41 GB N-gram table across trainer ranks, chunked STE LM-head VJP, and GB200 MNNVL `NCCL_CUMEM_ENABLE=1` support in SkyRL (`6.5s` for 70 GB BF16 cross-node weight sync).

## BI rollout cost

Paired single-GB200 serving benchmarks on the same node and container image with only `VLLM_BATCH_INVARIANT` toggled (BF16 weights, NVFP4 KV, FP8 indexer, MTP-3, prefix caching, CUDA graphs):

| Workload | Concurrency | BI off | BI on | BI on / BI off |
|---|---:|---:|---:|---:|
| RL rollout (`512 in / 2048 out`) | 32 | `6,821.3 tok/s` (`9.61 s`) | `6,321.7 tok/s` (`10.37 s`) | **`92.7%`** (`7.3%` lower) |
| RL rollout (`512 in / 2048 out`) | 64 | `9,965.8 tok/s` (`13.15 s`) | `8,894.0 tok/s` (`14.74 s`) | **`89.2%`** (`10.8%` lower) |
| RL rollout (`512 in / 4096 out`) | 64 | `9,925.1 tok/s` (`26.41 s`) | `8,239.6 tok/s` (`31.82 s`) | `83.0%` (`17.0%` lower) |
| Standalone uncached (`8K in / 1K out`) | 1 | `701.2 tok/s` (`1.46 s`) | `620.3 tok/s` (`1.65 s`) | `88.5%` (`11.5%` lower) |
| Standalone uncached (`8K in / 1K out`) | 32 | `4,250.5 tok/s` (`7.71 s`) | `3,375.3 tok/s` (`9.71 s`) | `79.4%` (`20.6%` lower) |
| Standalone uncached (`8K in / 1K out`) | 64 | `5,746.4 tok/s` (`11.41 s`) | `4,330.0 tok/s` (`15.14 s`) | `75.4%` (`24.6%` lower) |
| End-to-end RL step (`8×GB200`, 2-step admission) | — | `91.28 s` | `88.54 s` | `~0%` overhead |

For contexts beyond `2,048` tokens (`block_topk=512 × compress_ratio=4`), each query selects its own sparse top-512 block set, so `PrimTS(group=1)` is required to preserve exact decode-vs-prefill parity; that accounts for most of the remaining gap on `8K+1K` and `4K` rollout.

## Code branches

- vLLM: [`vllm/qwen4-35b-a3b`](../../tree/vllm/qwen4-35b-a3b) ([changes](../../commit/vllm/qwen4-35b-a3b))
- Megatron-LM (mLite): [`megatron/qwen4-35b-a3b`](../../tree/megatron/qwen4-35b-a3b) ([changes](../../commit/megatron/qwen4-35b-a3b))
- SkyRL: [`skyrl/qwen4-35b-a3b`](../../tree/skyrl/qwen4-35b-a3b) ([changes](../../commit/skyrl/qwen4-35b-a3b))

See [`recipe.md`](recipe.md) for serving flags and the full SkyRL DAPO training configuration.

AMD MI355X (ROCm): see [`rocm.md`](rocm.md) for the ROCm results, the per-component kernel changes and the `-rocm` code branches.
