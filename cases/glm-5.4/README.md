# GLM-5.4

Zero-mismatch LoRA RL for [GLM-5.4-OPD-MXFP8](https://huggingface.co/zai-org/GLM-5.4-OPD-MXFP8), a looped
MoE (26 prelude blocks, 28 blocks run twice, 24 coda blocks) with two-bank sparse attention: the vLLM
rollout and the Megatron-LM (mLite) trainer compute bitwise-identical token log-probabilities.

## Status

| Item | Value |
|---|---|
| Rollout | vLLM, DP32/EP32, MXFP8 weights, `fp8_ds_mla` KV cache, MegaMoE, CUDA graphs, `VLLM_BATCH_INVARIANT=1` |
| Trainer | Megatron-LM (mLite) + verl, DP32/EP32, rank-32 LoRA on attention, dense MLP and MoE experts |
| Evidence (BI on) | 100 GRPO steps on DAPO-Math-17K, 43,214,235 response tokens compared, 0 different |
| Hardware | 8 nodes × 4 NVIDIA GB200, rollout and training colocated (time-shared) |

Per-step data: [`results/steps.jsonl`](results/steps.jsonl). Flags and commands: [`recipe.md`](recipe.md).

## What was aligned

- **Forward.** The trainer calls the rollout's own kernels in the rollout's order for both passes of the
  loop block, both attention banks, the indexer top-k and the head.
- **MoE.** MegaMoE is the only expert path under batch-invariant mode. It adds each token's top-k expert
  outputs in slot order in FP32. A deployment that cannot run it raises an error.
- **Router top-k.** `grouped_topk` switches to a kernel with another renormalization order above 1,024
  tokens, so larger batches are split and always use the per-token kernel.
- **Long sequences.** 51–164 of the 256 sequences in every step are longer than 2,048 tokens, where the
  indexer top-k really selects.
- **Weight sync.** After each step the LoRA is merged into the FP32 base in the trainer, requantized to
  MXFP8, and sent in full to vLLM over CUDA IPC. MegaMoE buffers are refilled in place, so captured CUDA
  graphs stay valid. Digests of the served weights are checked at every sync.

## Evidence

`run/verdict.py` compares the raw FP32 bits of every response token's log-probability between the rollout
and the trainer's gradient forward, and checks that every response token was compared.

| Segment | Steps | Tokens compared | Different |
|---|---:|---:|---:|
| First run | 1–60 | 26,817,591 | 0 |
| Resumed from the step-60 checkpoint | 61–68 | 3,538,350 | 0 |
| Resumed from the step-68 checkpoint | 69–100 | 12,858,294 | 0 |
| **Total** | 1–100 | 43,214,235 | 0 |

The last segment ran to its configured end and passes every gate. The first two were stopped before it (the
first on purpose, the second by its time limit), so their `recipe` (clean exit) and `tokens_no_extra` (no
partial next step) gates fail; every other gate passes.

Median time per step after step 1: 204 s (rollout 96 s, update 85 s, weight sync 22 s).

## Known limits

- There is no before/after evaluation. Mean training reward (−1 to 1) is 0.09 over steps 1–10 and 0.33 over steps 91–100,
  with large step-to-step noise. Many responses hit the 2,560-token limit.
- The rollout cost of batch-invariant mode has not been measured against a standard-kernel run.
- Zero mismatch covers the forward pass. The backward pass has not been checked against an independent
  implementation.
- Keep one batch at or below 47,600 tokens (this recipe uses at most 16,384). Above that, vLLM's
  batch-invariant `bmm` overflows a 32-bit offset on the transposed query tensor and fails with an illegal
  memory access. The size check looks at the element count, not at the strided span.
- Text only, one node type (GB200), no context parallelism, no speculative decoding.

## Code branches

- vLLM: [`vllm/glm-5.4`](../../../../tree/vllm/glm-5.4) ([changes](../../../../commit/3f07557c75ab942b4dd19a253542a50ec0be5164)), on
  [vllm#77220](https://github.com/vllm-project/vllm/pull/77220) at `bc23175b007f`
- Megatron-LM (mLite): [`megatron/glm-5.4`](../../../../tree/megatron/glm-5.4)
  ([changes](../../../../commit/5d19e2150bd5cae972655ea2c3d77588364e191f)), on the `megatron/deepseek-v4.1-flash` branch
- verl: [`verl/glm-5.4`](../../../../tree/verl/glm-5.4) ([changes](../../../../commit/07037cd22962fc49bf9b9c022d43c56bb5782219)), on
  verl-project/verl@45cbfcfa7767

The branches match the code of the run, except that a few comments were reworded, one debug file name was
changed, one unit test was fixed, and an unused test harness was left out.
