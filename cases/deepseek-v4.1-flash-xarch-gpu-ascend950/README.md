# DeepSeek-V4.1-Flash-1017: Cross-Vendor Bitwise-Identical RL (NVIDIA GPUs <-> Huawei Ascend 950DT)

Bitwise-identical FP32 log-probabilities (`logp diff = 0`, `ratio = 1.0`, `ppo_kl = 0.0`) between **4x NVIDIA GPUs (`vLLM 0.31.0` rollout)** and **8x Huawei Ascend 950DT (`torch 2.10.0+cpu` + `torch_npu 2.10.0.post7` standalone pure-PyTorch full-40-layer GRPO LoRA trainer)** on `DeepSeek-V4.1-Flash-1017`.

## Layout

- [`manifest.json`](manifest.json): Audited parity digests and 2-step GRPO verification metrics (Gate 1, Gate 2, and Gate 3).
- [`src/dsv41_xarch_ops.py`](src/dsv41_xarch_ops.py): Three-slice Ozaki-I (`INT8 x INT8 -> INT32`) GEMM, zero-FMA CUDA Triton fused `FP4-to-Ozaki` kernels, explicitly ordered nonlinear primitives, fixed reduction trees, and vectorized `sparse_attn_xarch`.
- [`src/dsv41_xarch_model.py`](src/dsv41_xarch_model.py): 40-layer packed FP4/FP8 `DeepSeek-V4.1-Flash-1017` canonical backbone with `mmap` Engram tables and all-40-layer LoRA hot-reload (`160` pairs, `4,935,680` FP32 params).
- [`src/vllm_xarch_dsv41_plugin.py`](src/vllm_xarch_dsv41_plugin.py) & [`src/dsv41_gpu_vllm_daemon.py`](src/dsv41_gpu_vllm_daemon.py): Out-of-tree `vLLM 0.31.0` GPU rollout plugin and daemon.
- [`src/dsv41_950_trainer.py`](src/dsv41_950_trainer.py) & [`src/dsv41_950_pytorch_trainer_daemon.py`](src/dsv41_950_pytorch_trainer_daemon.py): Standalone pure-PyTorch Ascend 950DT full-40-layer GRPO LoRA trainer with host-CPU activation checkpointing, layer-by-layer reverse recomputation (`Layer 39 -> Layer 0`), and per-device FP32 `AdamW`.
- [`src/orchestrate_dsv41_2steps_b16_40l.py`](src/orchestrate_dsv41_2steps_b16_40l.py) & [`src/relay_xarch.py`](src/relay_xarch.py): Environment-configured two-cluster orchestrator and SHA-256 file relay.
- [`src/test_canonical_trainer_ut.py`](src/test_canonical_trainer_ut.py), [`src/test_fast_ops_2k.py`](src/test_fast_ops_2k.py), [`src/verify_40l_parity.py`](src/verify_40l_parity.py): CPU unit tests and cross-architecture operator/model parity checks.

## Verified Results (`manifest.json`)

| Gate | Scope | Verified Tokens | Train-Fwd vs. Rollout Mismatches | Active LoRA Layers | `ratio_max_err` | `ppo_kl` (Schulman) |
|---|---|---:|---:|---:|---:|---:|
| Gate 1 | 20/20 Packed FP4/FP8 canonical ops | — | **0** | — | — | — |
| Gate 2 | 40/40 layers + full-vocab logits & logprobs | 8 | **0** | — | — | — |
| **Gate 3 Step 0** | Pure-PyTorch 40L GRPO (`B=16`, `4x4`, `max=2048`, obs `44/96.2/166`) | **1,540** | **0** | **40 / 40** | **0.0** | **0.0** |
| **Gate 3 Step 1** | Post live 40L LoRA sync (`B=16`, `4x4`, `max=2048`, obs `60/120.4/166`) | **1,926** | **0** | **40 / 40** | **0.0** | **0.0** |
| **Total** | 32 GSM8K trajectories | **3,466** | **0 / 3,466** | **40 / 40** | **0.0** | **0.0** |

Live 40-layer LoRA weight chain across Steps 0 and 1: `943da167... -> 694b2b3d... -> f0dea2df...` (`grad_norm`: `0.032057` / `0.038114`, `lora_B_l2`: `0.159532` / `0.246715`).
