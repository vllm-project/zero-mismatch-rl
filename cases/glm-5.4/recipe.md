# GLM-5.4 Recipe

## Hardware

8 nodes × 4 NVIDIA GB200 in one NVLink domain. Rollout and training share the GPUs; vLLM sleeps (level 2)
during the update.

## Software

- vLLM built from `vllm/glm-5.4`. The run used torch 2.14.0, triton 3.8.0, FlashInfer 0.7.3,
  transformers 5.24.1 and NCCL 2.31.2 in the container image.
- Extra Python packages in one directory (`PYDEPS`): ray 2.60.0, tensordict 0.15.5, hydra-core 1.3.8,
  peft 0.21.2, datasets 5.1.0, codetiming 1.4.0.
- Rollout and trainer must load the same triton `ptxas`; `run/env.sh` sets it.

## Setup

`W54` is a directory visible to all nodes.

```bash
git clone --single-branch -b megatron/glm-5.4 https://github.com/vllm-project/zero-mismatch-rl.git $W54/mlite
git clone --single-branch -b verl/glm-5.4 https://github.com/vllm-project/zero-mismatch-rl.git $W54/verl
git clone --single-branch -b main https://github.com/vllm-project/zero-mismatch-rl.git $W54/zmr
```

Put `zai-org/GLM-5.4-OPD-MXFP8` on a local disk of every node, and provide DAPO-Math-17K and AIME-2024 as
JSONL files whose rows have `prompt` (chat messages) and `label`.

## Run

Start this once per node, inside the container, with `NODE_RANK` 0 to 7:

```bash
W54=/path/to/shared TAG=glm54-100 NODE_RANK=$RANK NNODES=8 IP=$NODE_IP \
MODEL=/local/GLM-5.4-OPD-MXFP8 \
TRAIN_JSONL=/data/dapo-math-17k.jsonl VAL_JSONL=/data/aime-2024.jsonl \
STEPS=100 TIMEOUT=28800 bash $W54/zmr/cases/glm-5.4/run/main.sh
```

Node 0 writes `runs/$TAG/P.log` and, at the end, `runs/$TAG/verdict.json`. The script exits 0 only if every
gate in `run/verdict.py` holds.

## Settings

| Setting | Value |
|---|---|
| Algorithm | GRPO, clip 0.2 / 0.28, learning rate 1e-5, weight decay 0.1 |
| Batch | 32 prompts × 8 samples, response limit 2,560 tokens |
| LoRA | rank 32, alpha 64, merged into the base after every step |
| Rollout | temperature 1.0, `max_num_batched_tokens` 8,192, GPU memory utilization 0.5 |
| vLLM | `kv_cache_dtype=fp8_ds_mla`, `moe_backend=deep_gemm_mega_moe`, `sparse_mla_force_mqa=true`, CUDA graphs on |

To resume, set `RESUME_FROM=.../global_step_N` and `DIGEST_TAG` to the first run's `TAG`. With checkpoints on
node-local disks, each node holds only its own ranks' shards: copy the missing model shards and metadata to
every node first, and keep the same nodes in the same order.
