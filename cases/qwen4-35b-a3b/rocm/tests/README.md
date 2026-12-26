# ROCm gate helpers (Qwen4-35B-A3B)

Test-only tools used to validate the ROCm batch-invariant path. Nothing here is imported by the serving or training code.

| path | purpose |
|---|---|
| `gdn/gdn_bi_record.py` | Records the inputs/outputs of the batch-invariant GDN core (`qwen_gdn_bi_rocm.forward_core_bi`) for replay gates, plus an FP64 reference (`gdn_ref`). Eager mode writes `call%06d.pt` + `params.pt`; ring mode is HIP-graph safe (call `save_ring(path)` afterwards). |

Exercised on MI355X in both modes (compiled HIP-graph ring and eager dump): replay of every recorded call against one whole-sequence reference call is bitwise equal.

Usage, in-process engine: call `gdn_bi_record.install(dump_dir=...)` before constructing `LLM(...)`. Multi-process engine: put a `sitecustomize.py` calling `gdn_bi_record.install_from_env()` on `PYTHONPATH` and set `GDN_BI_RECORD_DUMP`, `GDN_BI_RECORD_RING` or `GDN_BI_RECORD_LAYER`.

## Multi-turn SWE gates (`swe/`)

Gates for the multi-turn SWE run in [`../../rocm.md`](../../rocm.md#agentic-swe-rl). They read trajectories written by the q4swe generator (`Q4SWE_TRAJ_DUMP`, see `examples/train/qwen4_rocm_swe` on the [`skyrl/qwen4-35b-a3b-rocm`](https://github.com/Inferact/zero-mismatch-rl/tree/skyrl/qwen4-35b-a3b-rocm/examples/train/qwen4_rocm_swe) branch): one JSON line per trajectory with `prompt_ids`, `response_ids`, `loss_mask`, `rollout_logprobs` and per-turn `ctx`, `out`, `seed`. Only `loss_mask == 1` (model-written) tokens are compared.

| path | purpose |
|---|---|
| `swe/mt_replay.py` | Engine side, on real trajectories. `replay`: every turn re-sent with its recorded context ids and seed; the engine must regenerate the same ids with the same log-prob bits. Run it against a prefix-cache-off server (every turn a full prefill) and a cache-on server (turns in order, so later turns hit the cache). `rescore`: each trajectory as one prefill vs the per-turn decode log-probs. `views`: per-turn prefixes as a set for `e1_trainer_mt.py`. |
| `swe/mt_e1.py` | Engine side, synthetic. `single` mode builds the full-context cases: a 30.7K-token prompt (2 prefill chunks) + decode to 32,767, and a 1K prompt + 31.7K decoded tokens; decode must equal prefill. `run` / `cmp` roll out multi-turn trajectories with deterministic observations and compare two engine configurations. |
| `swe/e1_trainer_mt.py` | Trainer side: mLite forward over a multi-turn set, packed by tokens (`--mbtok`) or by count (`--pack`); the trainer's log-prob bits must equal the rollout's on every mask-1 token. For whole trajectories, write one seq per dump line (`prompt_ids`, `response_ids`, `loss_mask`, `response_lp_bits` = the f32 bits of `rollout_logprobs`). |
| `swe/grad_det_mt.py` | Trainer side: two full-model forward+backward passes with an observation-masked loss at multi-turn lengths (synthetic `--lens` or a real set via `--e1`) must give bitwise equal gradients. `--perturb-obs` replaces the targets of mask-0 tokens with random ids; gradients and mask-1 log-probs must not change. Also reports peak memory. |

All engine-side gates use the run's sampling parameters (`T=1, top_p=1, top_k=-1, min_p=0, min_tokens=0`, `processed_logprobs`) and `VLLM_BATCH_INVARIANT=1`; thinking is off.
