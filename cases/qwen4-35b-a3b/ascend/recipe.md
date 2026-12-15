# Reconstruct the Ascend run

Use the complete 40-layer BF16 checkpoint. The original experiment started
both arms independently from the same weights. Its runtime snapshot was
`1ae6be46`. The following public revisions contain the applied sources.

- [vllm `4bd9008afc758b21fca755590368da055a578e21`](https://github.com/wangx700/vllm/commit/4bd9008afc758b21fca755590368da055a578e21)
- [vllm-ascend `7f70843d389a2d86b295c8291a33157d09951396`](https://github.com/wangx700/vllm-ascend/commit/7f70843d389a2d86b295c8291a33157d09951396)
- [verl `b5c15d4ea3dc1dae67effdcc984e48c4ff10b2f5`](https://github.com/wangx700/verl/commit/b5c15d4ea3dc1dae67effdcc984e48c4ff10b2f5)
- [FSDPTurbo `49ad3d201a294be6232fae98506a09aa0cf34f9c`](https://gitcode.com/M_Change/FSDPTurbo/commit/49ad3d201a294be6232fae98506a09aa0cf34f9c)

Use the four repositories side by side as vllm, vllm-ascend, verl and
FSDPTurbo. Follow the [preparation instructions](https://github.com/wangx700/verl/blob/b5c15d4ea3dc1dae67effdcc984e48c4ff10b2f5/tools/qwen4_alignment/README.md)
with compatible compiled libraries. The public trees omit binaries and
replace private paths in five files. The experiment predates the split.
The public checkouts have not been trained together again.

## Training data

The DAPO training manifest records split `train` at revision
`65877096c24ffa7abc4e4fa5edb95cf3413a5674`. It lists 1,791,700 source rows,
17,917 converted examples and 17,907 examples retained after length
filtering. The following SHA-256 values identify the manifest's input
and converted files. They do not identify the online responses.

- Source file `534375d6bb8630d22ab46a56e11f2ffec1d288d8f7d04099bc82d68948705941`
- Converted file `017f06fb6be1e8a72d847bdc782130d2be9baadb5b801e850d440ae1480f36e2`

## Configuration and checks

1. Use two rollout replicas with tensor parallelism 4 and eight training
   ranks. Convert DAPO to the trainer's Parquet schema and supply the math
   reward function. The source run retained 17,907 of 17,917 prompts.
   Override the launcher's
   default data paths, lengths and step count.
2. Set 16 prompts per update, five responses each, 1,024 prompt tokens,
   2,048 response tokens, temperature 1.0, top-p 1.0 and KL coefficient
   0.01. Enable rollout log probabilities and disable prefix caching for
   align6645. Both arms used `processed_logprobs`, chunked prefill and
   `FULL_DECODE_ONLY` graph mode. Keep the same prompt order across arms.
   Run 50 updates. Keep the first update for parity counts and exclude
   it from the reported timing window.
3. Set `Q4_EXACT_EVIDENCE` to a fresh private directory visible to all
   workers. Verify worker inheritance and look for `Q4_EXACT old` and
   `Q4_EXACT update`. In a strict run create `FAIL_ON_NONZERO` inside it.
   Omit this marker when measuring a deliberately mismatching control.
4. Check all 80 rows at each boundary on every update. Reject missing or
   duplicate rows even when the logged mismatch count is zero. The update
   hook may omit the step number. Match it to the independent old scores
   and mask positions before aggregating. Keep raw evidence private.

## What changed in the measured implementation

The four source revisions above carry the implementation. This case
documents their combined behavior. It does not assign a fraction of the
improvement to any single change.

- vLLM groups decode graph capacities and controls reduction order for
  selected tensor-parallel shapes. vLLM Ascend handles the recurrent
  prefill layout and sparse row dispatch.
- FSDPTurbo computes selection indices from the actor's own hidden states.
  [`q4_sparse29.py`](https://gitcode.com/M_Change/FSDPTurbo/blob/49ad3d201a294be6232fae98506a09aa0cf34f9c/q4_sparse29.py) uses dense indices through a sequence
  length of 2,048 and reuses the inference indexer on the longer path.
  Test both sides of that boundary when investigating a regression.
- verl keeps independent old-policy scores and instruments both comparison
  sites. See the [comparison contract](README.md#what-the-checks-measure).

## Where to investigate a mismatch

- If the first check fails after a policy update, verify the published
  weight version first. Inspect [`q4_policy_witness.py`](https://github.com/wangx700/verl/blob/b5c15d4ea3dc1dae67effdcc984e48c4ff10b2f5/q4_policy_witness.py) and
  compare identical prefixes before and after the sync.
- If divergence starts at the first generated token, hold the prefix
  fixed and compare the sparse index selection and row order.
  [`q4_sparse29.py`](https://gitcode.com/M_Change/FSDPTurbo/blob/49ad3d201a294be6232fae98506a09aa0cf34f9c/q4_sparse29.py) handles actor selection.
  [`q4_attn27.py`](https://gitcode.com/M_Change/FSDPTurbo/blob/49ad3d201a294be6232fae98506a09aa0cf34f9c/q4_attn27.py) separates prompt rows from response rows and
  dispatches the backward pass to [`q4_sparse_backward.py`](https://gitcode.com/M_Change/FSDPTurbo/blob/49ad3d201a294be6232fae98506a09aa0cf34f9c/q4_sparse_backward.py).
- For a batch-dependent failure, vary padding and decode graph capacity
  while keeping valid tokens fixed. Trace [`q4_decode_classes.py`](https://github.com/wangx700/vllm/blob/4bd9008afc758b21fca755590368da055a578e21/q4_decode_classes.py),
  [`q4_tp_pairwise.py`](https://github.com/wangx700/vllm/blob/4bd9008afc758b21fca755590368da055a578e21/q4_tp_pairwise.py) and [`q4_phase_gdn.py`](https://github.com/wangx700/vllm-ascend/blob/7f70843d389a2d86b295c8291a33157d09951396/q4_phase_gdn.py).
  Recheck both boundaries after a real optimizer update. Equal forward
  scores alone cannot certify the backward pass.

## Fixed-length rollout benchmark

Run the three implementations separately on the same host during one
boot. Use one BF16 replica with tensor parallelism 4, up to 64 sequences,
8,192 batched tokens, chunked prefill, prefix caching off and
`FULL_DECODE_ONLY` graphs. Keep the server command identical across runs.

For each [workload](README.md#fixed-length-rollout-time), use
`vllm bench serve` with the OpenAI completions endpoint and a
`timed_trace` input. Set both `--num-prompts` and `--max-concurrency` to
the listed concurrency. Use one warmup, seed 42, temperature 1, top-p 1,
`--logprobs 0` and `--ignore-eos`. Set the target generation length in
the trace. Check the ordered input hashes against both controls before
comparing durations.

The original benchmark result files recorded zero failures across all
15 batches. Every request reached its specified input and output length.
The reported value is the client-side batch `duration`, including prefill
and decode. One batch per configuration gives no estimate of run-to-run
variance. These data measure serving time only. The original traces and
control builds are not bundled with the case.
