# Qwen4-35B-A3B on ROCm (AMD MI355X)

Zero-mismatch RL for Qwen4-35B-A3B on AMD Instinct MI355X: the vLLM rollout engine and the mLite trainer produce bit-identical token log-probs with batch invariance on, using ROCm kernels for every component listed in [`README.md`](README.md).

## Status

| Item | Value |
|---|---|
| Rollout | vLLM, TP1 per replica, BF16 weights and BF16 KV cache, prefix caching, compiled graphs (FULL_AND_PIECEWISE), `VLLM_BATCH_INVARIANT=1`, `VLLM_ROCM_MOE_PADDING=0` |
| Trainer | Megatron-LM (mLite) + SkyRL (`trainer.strategy=mlite`), FSDP2 with FP32 master weights, BF16 compute, varlen packing (`16,384` tokens per micro-batch) with DP token balancing |
| Evidence (BI on) | **100 DAPO-Math-17K RL steps, `0` rollout/trainer log-prob bit mismatches on every step** (first 10 steps: `0 / 616,334` tokens) |
| Trainer == rollout (E1) | `0 / 82,035` tokens at pack 8 and pack 1 (production sampling params, including 2 prompts in the sparse QSA regime); `0 / 99,228` up to 16K tokens; MTP-3 `0 / 71,243` |
| Run-to-run (BI on) | With a per-request sampling seed (`SKYRL_PER_REQUEST_SEED`, off by default), two 10-step RL runs on two different builds of the stack (before and after the kernel-fusion release) are **bitwise identical**: every step's rollout tokens, log-probs, rewards, advantages, loss and grad norm, and the step-10 FP32 master weights |
| Reload | Direct weight sync into a running engine: every parameter, buffer and derived tensor equal to a cold-started engine (state diff), bit-identical log-probs vs a fresh engine |
| Hardware | 2 nodes × 8 AMD Instinct MI355X: 4 × mLite trainer + 4 × vLLM TP1 rollout per run |
| Agentic SWE (BI on) | **40 multi-turn SWE-smith RL steps (up to 50 turns, 32K tokens), `0` bit mismatches on every step**; multi-turn gates `0 / 585,131`; held-out pass@1 `47.9% → 67.7%` (see [Agentic SWE RL](#agentic-swe-rl)) |

## What was aligned on ROCm

Costs are GPU kernel time per decode step at batch 32 (512 in / 512 out, 513 forwards). They come from a paired rocprofv3 trace of the release image on one MI355X, with only `VLLM_BATCH_INVARIANT` toggled; the BI-off arm uses vLLM's default ROCm kernels with AITER off. Summed kernel time per step goes from `12.64 ms` (BI off) to `11.33 ms` (BI on), which is `-10%`; GPU-active time (the union of kernel intervals) is `-11.7%`.

- **Gated DeltaNet (30 layers)**: one batch-invariant Triton kernel (`gdn_bi_rocm.py`, `_gdn_bi_fused_kernel`) runs prefill, decode and MTP verify with a fixed-order FP32 recurrence. It does the causal conv in-kernel with a fixed tap order, rounding to BF16 like the conv output. The `in_proj` GEMMs are concatenated into one GEMM per layer. Inferact's CUDA-only BI dispatch in `fused_sigmoid_gating.py` is skipped on ROCm. Cost: `1.61 ms/step` vs `1.20 ms` (`+34%`); the kernel is `42.7 µs/call` vs `27.6 µs/call` for the default packed decode kernel. Prefill is sequential over tokens: about `8 ms` per 4K-token sequence per layer.
- **Qwen Sparse Attention (10 layers, BF16 KV and indexer caches)**: deterministic indexer top-k fused with block-index expansion (`qsa_bi_topk.py`, `_qsa_det_topk_expand_kernel`, `4.5 µs/call`; an exact 32-step radix select of the threshold, with ties broken deterministically by column index). The sparse split-K attention and `qsa_prepare` launches are pinned, so the reduction order does not depend on batch. Prefix-cache hits are checked at engine start to resume at a multiple of the 4-token compressed-key group. The sparse regime (prompts over 2,048 tokens) is covered by the rollout/trainer gate. Cost: `0.74 ms/step` vs `0.63 ms` (`+17%`).
- **MoE (256 experts, top-8)**: Triton `fused_moe` with fixed per-shape configs (`qwen4_bi_moe_rocm.py`). The routed w13 GEMM and SiLU are fused into one kernel (`fused_moe_w13_silu_kernel`, `45 µs/call`), followed by vLLM's per-token expert sum. The batch-invariant top-k softmax router (`qwen4_bi_topk_softmax.py`, `5.8 µs/call` vs `10.5 µs` for the default `topkGating`) is also used. Any eligible call that misses the fused path raises under `QWEN4_REQUIRE_FUSED=1`. `VLLM_ROCM_MOE_PADDING=0` is required (see weight sync). Cost: `4.37 ms/step` vs `5.56 ms` (`-21%`), including router and shared expert.
- **Gated residuals & norms**: row-local HyperConnection down projection with a fixed-split reduction (`bi_hc.py`, `_down_kernel` + `_down_reduce_kernel`), and a fused up projection + sigmoid gate + four-stream mix (`_up_gate_mix4_kernel`). It reads live parameters, so in-place weight updates need no refresh. RMSNorm uses vLLM's batch-invariant RMSNorm on ROCm (`layernorm.py`). Cost: `1.74 ms/step` vs `1.22 ms` (`+43%`). In isolation the HC sites cost about `30 µs` per layer at decode.
- **GEMM**: a gfx950 persistent Triton matmul with M-bucketed tiles (`bi_linear_rocm.py`, `bi_linear_rocm_tiles.py`), a pinned MFMA instruction and no FMA contraction, so a row's result does not depend on how many rows are in the batch. It averages `8.7 µs/call`. PLE launches are compiled without FP fusion (`common/ops/ple.py`, no measurable cost). Cost: `2.24 ms/step` vs `3.36 ms` (`-34%`) against the default hipBLASLt/skinny GEMMs.
- **Compile and sampling settings**: `custom_ops: ["all"]` and `emulate_precision_casts: true` are required, so that inductor keeps the eager cast and norm order. `min_tokens=0` and explicit `top_p=1, top_k=-1, min_p=0` are also required (see "Fixes that also apply on CUDA").
- **Weight sync**: direct in-place reload into the running engine. Online MXFP4 keeps its cold-load quantization config across reloads (`quantization/online/mxfp4.py`). MoE padding must be off: with padding, cold load re-strides `w13`/`w2` but an in-place update does not, and captured graphs keep reading the padded layout. After a sync, every parameter, buffer and derived tensor equals a cold-started engine, and log-probs are bit-identical to a fresh engine (`0 / 593`).
- **RoPE and trainer**: mLite builds `cos_sin_cache` on the GPU exactly as vLLM's `RotaryEmbedding._compute_cos_sin_cache` does (FP32 `inv_freq` and position grid, `einsum`, `cos`/`sin`, then BF16), so the trainer's RoPE inputs are bit-identical to the engine's on ROCm with no change (trainer/rollout gate: 0 mismatches up to 16K positions). The only mLite changes for ROCm are an op-routing layer and a guarded `transformer_engine` import (TE is absent on ROCm): `qwen4/vllm_ops.py` re-exports `vllm_ops_amd.py` on HIP builds, so the forward runs the vLLM ROCm batch-invariant kernels, and the backward uses FP32 reference VJPs with batch-invariant linears and deterministic, atomic-free MoE grouped GEMMs. In the 100-step BI-on run (FSDP2 on 4 × MI355X, packing at 16,384 tokens per micro-batch), the median RL step was `61.8 s`: rollout `34.7 s`, policy update `17.0 s`, trainer log-prob forward `3.4 s`, BF16 weight sync `5.1 s`, about `1,050` trainer tokens/s/GPU. Trainer peak memory was about `155 GiB` per GPU (of 288 GB HBM), measured in the BI-off BF16 run with the same trainer configuration.

## Fixes that also apply on CUDA

- **`min_tokens=1` shifts the first-token log-prob.** SkyRL's default sampling params set `min_tokens=1`. vLLM then masks all stop tokens at the last prompt position, and with `logprobs_mode=processed_logprobs` the recorded log-prob of response token 0 is normalized without them. When `Σ p(stop)` is tiny this is a rounding flip of the fp32 running sum (`1-2` ULP), so it shows up only on some prompts. Fix: `min_tokens=0` for BI-on runs, plus an assert on the per-request sampling dict. Both are in the SkyRL branch.
- **Trainer/rollout gates must use production sampling params.** Gates with default `SamplingParams` cannot catch the case above; ours now use the exact per-request dict SkyRL builds, and always include response index 0.
- **Concurrent engine boot with a shared compile cache.** Several engines starting at once, where one compiles while the others load the cached graph, can load a partially written graph. We set `VLLM_DISABLE_COMPILE_CACHE=1` (plus per-run cache dirs) for RL launches.

## BI rollout cost (MI355X)

Paired single-MI355X serving benchmarks on the same node and container image (BF16 weights, BF16 KV cache, no MTP, prefix caching, compiled graphs). Random prompts, `ignore_eos`, one wave of `concurrency` requests, second of two repetitions.
- **BI off**: only `VLLM_BATCH_INVARIANT` toggled; `VLLM_ROCM_USE_AITER=0`, `VLLM_ROCM_MOE_PADDING=0` and the batch-invariant compile config as in the BI-on arm.
- **BI off, AITER on**: the fastest batch-variant configuration of this code (`VLLM_ROCM_USE_AITER=1`, default compile config and MoE padding).

| Workload | Concurrency | BI off | BI off, AITER on | BI on | BI on / BI off | BI on / BI off, AITER on |
|---|---:|---:|---:|---:|---:|---:|
| RL rollout (`512 in / 2048 out`) | 32 | `2,357.9 tok/s` (`27.79 s`) | `2,626.8 tok/s` (`24.95 s`) | `2,628.0 tok/s` (`24.94 s`) | **`111.5%` (`11.5%` higher)** | **`100.0%` (`0.0%` higher)** |
| RL rollout (`512 in / 2048 out`) | 64 | `3,540.1 tok/s` (`37.02 s`) | `4,035.3 tok/s` (`32.48 s`) | `4,146.4 tok/s` (`31.61 s`) | **`117.1%` (`17.1%` higher)** | **`102.8%` (`2.8%` higher)** |
| RL rollout (`512 in / 4096 out`) | 64 | `3,573.0 tok/s` (`73.37 s`) | `4,027.5 tok/s` (`65.09 s`) | `4,085.3 tok/s` (`64.17 s`) | **`114.3%` (`14.3%` higher)** | **`101.4%` (`1.4%` higher)** |
| Standalone uncached (`8K in / 1K out`) | 1 | `195.1 tok/s` (`5.25 s`) | `210.5 tok/s` (`4.86 s`) | `160.8 tok/s` (`6.37 s`) | **`82.4%` (`17.6%` lower)** | **`76.4%` (`23.6%` lower)** |
| Standalone uncached (`8K in / 1K out`) | 32 | `1,854.2 tok/s` (`17.67 s`) | `2,028.9 tok/s` (`16.15 s`) | `1,228.3 tok/s` (`26.68 s`) | **`66.2%` (`33.8%` lower)** | **`60.5%` (`39.5%` lower)** |
| Standalone uncached (`8K in / 1K out`) | 64 | `2,900.8 tok/s` (`22.59 s`) | `3,181.3 tok/s` (`20.60 s`) | `2,063.9 tok/s` (`31.75 s`) | **`71.1%` (`28.9%` lower)** | **`64.9%` (`35.1%` lower)** |

On rollout-shaped (decode-heavy) work, BI on is `11-17%` faster than the default non-AITER kernels the flag replaces (see the per-component costs above), and on par with AITER (`100-103%`).

Long uncached prefill is slower, and a paired rocprofv3 trace of `32 × 8K`-token prefill confirms the cause. GPU time is `11.76 s` with BI on vs `4.23 s` with BI off; `92%` of the difference is Gated DeltaNet. The batch-invariant recurrent kernel is sequential over prompt tokens and takes `7.46 s`, against `0.56 s` for the default chunked kernels. HyperConnection (`+0.39 s`) and QSA (`+0.26 s`) account for most of the rest. A chunk-parallel batch-invariant GDN prefill, as on CUDA, is the main lever for long prompts.

## RL results

| Arm | Steps | bit mismatches | AIME-24 mean@48 (16K) |
|---|---|---|---|
| Base model, BI off | — | — | `86.60` |
| Base model, BI on | — | — | `84.51` (paired Δ `-2.08` pp vs BI off, `t = -2.00`, not significant at α = 0.05) |
| BF16, BI off, TIS + MIS | 100 | n/a | `86.53` (Δ `-0.07 ± 3.25` pp vs base) |
| MXFP4 rollout (online MXFP4 experts), BI off, TIS + MIS | 100 | n/a | `85.42` vs MXFP4-served base `84.72` (Δ `+0.69 ± 3.03` pp, not significant); served BF16: `87.22` (Δ `+0.62 ± 1.95` pp vs BF16 base) |
| BF16, BI on | 100 | **0 on every step** | `87.43` (Δ `+2.92 ± 4.79` pp vs BI-on base, not significant) |

After 100 steps with a 4,096-token training cap, responses are ~17-22% shorter at equal or better 16K accuracy; at a 4K cap accuracy rises (BI off `66.2 → 70.1`, BI on `63.7 → 71.7`, MXFP4 `58.6 → 62.5`). Serving the base with MXFP4 experts costs `-1.87 ± 2.91` pp vs BF16 (not significant).

## Agentic SWE RL

A 40-step multi-turn software-engineering RL run on one node (8 × MI355X: 4 × mLite trainer + 4 × vLLM TP1 rollout), with the same engine and trainer settings as above and **`0` rollout/trainer log-prob bit mismatches on every step**. Code: `examples/train/qwen4_rocm_swe` on [`skyrl/qwen4-35b-a3b-rocm`](https://github.com/Inferact/zero-mismatch-rl/tree/skyrl/qwen4-35b-a3b-rocm/examples/train/qwen4_rocm_swe); gates: [`rocm/tests/swe/`](rocm/tests/swe/).

### Setup

| Item | Value |
|---|---|
| Tasks | SWE-smith, 19 permissively licensed Python repositories, regenerated and kept only if the gold patch passed 3 / 3 times in a network-free sandbox: `370` tasks (`14-21` per repository); `48` held out (round-robin over repositories), `322` for training |
| Agent loop | SkyRL `SkyRLGymGenerator`, token-in/token-out (`use_conversation_multi_turn=true`, no custom chat template): the engine's output ids and log-probs are appended verbatim, observations are tokenized once and appended with loss mask `0`; history is never re-tokenized |
| Protocol | a short THOUGHT plus exactly one bash block per reply (no tool-call parser); output cut to ~4K characters; the episode ends on `echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT` or on two replies without a bash block; thinking off |
| Limits | `50` turns, `2,048` new tokens per turn, `32,767` tokens of total context; a reply cut at `2,048` tokens ends the episode with reward `0` (kept in the batch, not dropped) |
| Reward | `1` iff every FAIL_TO_PASS and PASS_TO_PASS test passes in the agent's own sandbox after the hidden test files are restored |
| Sandbox | one container per trajectory: no network, 2 CPUs, 8 GB, 512 pids, `180 s` per command; only the generator process can reach the container runtime |
| Algorithm | GRPO (std-normalized), dual-clip (`0.2 / 0.28`, `c = 10`), token-mean loss, no KL, no entropy loss, lr `1e-6`; `16` tasks × `4` samples per step, `T = 1`, `top_p = 1`, `min_tokens = 0`; 40 steps = 2 epochs; held-out eval (48 × 4) every 10 steps |
| Seeds | per request, keyed on (phase and step, trajectory, turn), not on arrival order |
| Trainer | varlen packing at `32,768` tokens per micro-batch; peak `225.5 GiB` per GPU (predicted `223.7`) |

### Multi-turn gates (before the run)

Input: the `192` trajectories (48 tasks × 4) of a base-model probe, up to `29.3K` tokens, `4,016` turns, `585,131` model-written tokens. Only loss-mask-1 tokens are compared.

| Gate | Result |
|---|---|
| Trainer == rollout, whole trajectories, at `32,768` tokens per micro-batch and at one sequence per micro-batch | `0 / 585,131` in both |
| Trainer == rollout, per-turn prefixes | `0 / 63,678` |
| Engine replay of every turn with its recorded seed, prefix cache off | ids identical on `4,016 / 4,016` turns, `0 / 585,131` log-prob bits |
| Engine replay, prefix cache on (`3,488` cache-hit turns, `3,179` with a cached prefix over 2,048 tokens, i.e. in the sparse QSA regime) | `4,016 / 4,016` identical, `0 / 585,131` |
| Decode == prefill (each trajectory rescored as one prefill) | `0 / 585,131` |
| Full context: 30.7K-token prompt (2 prefill chunks) + 2,017 decoded = 32,767 | engine `0 / 2,017`, trainer `0 / 2,017` |
| Full context: 1K-token prompt + 31,713 decoded = 32,767 | engine `0 / 31,713`, trainer `0 / 31,713` |
| Gradient determinism at 16K, 32K, 3 packed sequences and a real 29.3K trajectory | bitwise equal |
| Same, with the targets of observation tokens perturbed | gradients unchanged |
| Weight reload into a running engine vs a fresh engine | `0 / 593` |

### Run

`bit_mismatch` was `0` on all 40 steps (step 1 alone compared `300,604` tokens), with no engine preemptions; the run would have aborted on either. Steps typically took `267-465 s`; a typical early step was `~137 s` rollout, `~19 s` trainer log-prob forward, `~137 s` policy update and `5.1 s` weight sync.

The run ran in three segments: steps 1-20; 21-31 (resumed from step 20; it ended when a docker API error while reading a command's output, uncaught, killed the trainer during step 32's rollout); and 31-40 (resumed from step 30, with such errors returned to the agent as an error observation, 3 per trajectory ending it with reward 0; none occurred).

### Results (held-out 48 tasks × 4 samples)

The base model was evaluated with the run's exact eval configuration (50 turns). With a 30-turn limit it scores `24.0%`; with 50 turns, `47.9%`. A second base evaluation with different per-request seeds gives the noise floor: `+0.5` pp, paired 95% CI `[-5.7, +6.8]`, 12 tasks up / 12 down.

| Step | pass@1 | Δ vs base (pp) | paired 95% CI | tasks up / down / tied |
|---|---|---|---|---|
| 0 (base) | `47.9%` | — | — | — |
| 10 | `57.3%` | `+9.4` | `[+2.1, +16.7]` | 22 / 10 / 16 |
| 20 | `66.2%` | `+18.2` | `[+10.9, +26.0]` | 23 / 2 / 23 |
| 30 | `66.7%` | `+18.8` | `[+10.4, +27.6]` | 24 / 5 / 19 |
| 40 | `67.7%` | **`+19.8`** | **`[+12.0, +27.6]`** | 24 / 3 / 21 |

- pass@4 `72.9% → 85.4%`; tasks solved at least once `35 → 41` of 48.
- Step 20 against the base evaluated with the same seeds as step 20's eval: `+17.7` pp `[+10.4, +25.5]`, 28 tasks up / 5 down, sign test `p = 6.6e-5`.
- The gain is complete by step 20 (step 20 → 40: `+1.6` pp `[-4.7, +7.8]`). The train-minus-held-out gap was `+8.0 / +9.4 / +8.6 / -3.0` pp at steps 10 / 20 / 30 / 40.
- **Mostly protocol, not fix quality.** Submits `99 → 148` of 192 episodes, turn overflows `36 → 8`, endings without a command `16 → 2`; the share of submits that were correct stayed at `91% / 93% / 88%` (base / step 20 / step 40). Splitting Δ pass@1 by end reason: step 40 vs base is mix `+22.4` / rate `-2.6`; step 20 vs the seed-matched base, mix `+17.0` / rate `+0.7`.

**SWE-bench Verified, 50-task subset** (seeded, repository-stratified, permissive licenses; 7 tasks replaced by seeded spares because their gold patch needs network access or takes over 30 min on 2 CPUs; official SWE-bench eval script and log parser in the agent's sandbox; gold `50 / 50`, empty patch `0 / 50`; 2 samples per task, same agent configuration):

| | base | step 20 | step 40 |
|---|---|---|---|
| pass@1 | `35.0%` | `35.0%` (`+0.0` `[-11, +11]`) | `43.0%` (`+8.0` `[-5, +20]`, `p = 0.25`) |
| submits (correct) | 39 (35) | 40 (35) | 49 (43) |
| turn overflows | 32 | 13 | 8 |
| turn limit reached | 24 | 41 | 34 |

No significant transfer at this sample size. Step 20 traded overflows for turn-limit endings (median episode `29 → 44` turns).

### Reproducibility

Step 31 ran twice from the same step-30 checkpoint with the same seeds. `4 / 64` trajectories were bitwise identical; in the other 60 the first differing token was always an observation token written by the sandbox, with every model token and log-prob bitwise equal up to it (turn 0 never differed). Sources: pytest timings (27), object addresses and ids (13), git commit hashes and other output (20); the commit hashes depend on the sandbox creation time, which fixed git dates (`Q4SWE_GIT_CLEAN=1`) remove. The step's training pass rate was `64.1%` vs `54.7%` in the original, from the environment alone.

The exported step-20 and step-40 checkpoints (BF16 HF) were checked three ways before evaluation: tensors equal to the BF16 cast of the FP32 trainer shards; seeded replay of `32` recorded eval calls (8 beyond 16K context) with identical ids and log-probs; teacher-forced prefill over 4 trajectories (`17.5-27.1K` tokens) equal to the rollout log-probs on every mask-1 token.

### Caveats

- One run, one seed; the run-to-run spread of the learning curve is unknown.
- Three segments. The second epoch used a fresh seeded shuffle, not the order an uninterrupted run would have drawn; step 31's training data comes from the redo. Every step had `bit_mismatch = 0`.
- Steps 20-40 are a plateau on held-out tasks; more tasks are probably more useful than more epochs.
- Most of the gain is the agent operating the harness better; the per-submit success rate did not improve in 40 steps.
- The Verified subset is small (50 × 2), leans away from network-dependent tasks and shows no significant change.

## Code branches

- vLLM: [`vllm/qwen4-35b-a3b-rocm`](../../tree/vllm/qwen4-35b-a3b-rocm)
- Megatron-LM (mLite): [`megatron/qwen4-35b-a3b-rocm`](../../tree/megatron/qwen4-35b-a3b-rocm)
- SkyRL: [`skyrl/qwen4-35b-a3b-rocm`](../../tree/skyrl/qwen4-35b-a3b-rocm)

Gate scripts and how to run them: [`rocm/tests/`](rocm/tests/).
