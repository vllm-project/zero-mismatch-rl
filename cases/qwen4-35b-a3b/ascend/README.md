# Qwen4-35B-A3B on Ascend with verl and FSDPTurbo

The original `align6645` run passed two FP32 bitwise checks across 50
online Group Relative Policy Optimization (GRPO) updates. The native
control passed the trainer-only check while differing from rollout at
63.32% of valid response positions. Checking both boundaries catches a
failure that a trainer-only test misses.

This [recipe](recipe.md) covers a separate Ascend implementation from
the [mLite case](../README.md). This contribution adds documentation only.

## What the checks measure

1. Compare the sampled token's `processed_logprobs` from vLLM with
   independent old-policy scoring in [`verl/trainer/ppo/v1/trainer_base.py`](https://github.com/wangx700/verl/blob/b5c15d4ea3dc1dae67effdcc984e48c4ff10b2f5/verl/trainer/ppo/v1/trainer_base.py).
   Copying rollout scores into the old-policy field would invalidate this check.
2. Compare those old-policy scores with the gradient-enabled actor forward
   pass in [`verl/workers/utils/losses.py`](https://github.com/wangx700/verl/blob/b5c15d4ea3dc1dae67effdcc984e48c4ff10b2f5/verl/workers/utils/losses.py) before the optimizer step.

The [audit function](https://github.com/wangx700/verl/blob/b5c15d4ea3dc1dae67effdcc984e48c4ff10b2f5/q4_accept34.py)
selects valid response positions, rejects non-finite values and compares
FP32 bit patterns through contiguous int32 views. Each mismatch counts
once regardless of its magnitude. No numerical tolerance is applied.

| Run | Rollout vs. old policy | Old policy vs. actor |
|---|---:|---:|
| Native with R3 route replay | 4,097,640 / 6,470,834 | 0 / 6,470,834 |
| align6645 | 0 / 6,357,616 | 0 / 6,357,616 |

Each cell reports mismatches over valid positions, summed over steps 1–50.
Each run covered 80 responses at both boundaries per step. The checks reuse
the same responses within each run. The two denominators must not be added.
The control showed rollout mismatches at every step. Both runs recorded a
positive gradient norm at all 50 updates and sampled weight checks across
eight inference processes for 51 policy versions, including initialization.
These observations do not establish gradient parity or full weight equality.

## Online training cost

| Mean seconds per update | Native with R3 | align6645 |
|---|---:|---:|
| Rollout | 34.908 | 33.391 |
| Old-policy scoring | 11.630 | 11.060 |
| Actor update | 126.533 | 120.924 |
| Weight publication | 13.284 | 14.657 |
| Training step | 210.028 | 202.355 |

These are arithmetic means over steps 2–50, including checkpoint saves
and excluding evaluation. The selected phases do not cover the whole step.
Prompt batches matched by hash, but each run sampled independently.
The same window contained 6,335,036 valid response tokens for native
and 6,221,900 for align6645. Native used route replay and prefix caching.
The aligned run disabled prefix caching. The 3.65% lower step time is a
comparison of two online recipes. An isolated batch-invariance cost
cannot be inferred from these runs.

## Data provenance and limits

The source is the original 50-update DAPO experiment, snapshot
`1ae6be46e9c9105282f92ec4ba609464d238942b` for the aligned arm.
The [dataset revision and source pins](recipe.md) identify the inputs.
Counts come from the score audit's `old_bad`, `update_bad` and respective
token totals. Timings come from the trainer's `timing_s` metrics. Weight
checks come from the policy publication audit.

Only aggregate results are included. The training data, prompts,
trajectories, per-update logs and raw tensors are outside this submission.
The comparison can be repeated using the hooks above. The published
aggregates alone cannot independently verify individual token scores.
The split source revisions have not been trained together again. Exact
runtime binary identities, a clean-build replay and checkpoint resume
remain unverified.
