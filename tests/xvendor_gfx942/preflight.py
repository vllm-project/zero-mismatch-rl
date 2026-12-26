#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Check that the xvendor overlay really hooks THIS vLLM build. No GPU work.

patch.py wraps every hook in try/except and only logs a warning (or passes)
when a vLLM module path is missing. On a vLLM version other than the one the
overlay was written for, a missed hook falls back to vLLM's own code
silently: e.g. torch log_softmax instead of xv.log_softmax_topk_exact.
Run with VLLM_XVENDOR_BI=1 and the overlay on PYTHONPATH. Exit 0 = every
hook needed for the step-0 rollout is in place.
"""
import importlib
import os
import sys

os.environ.setdefault("VLLM_XVENDOR_BI", "1")
try:  # native hook in the vLLM tree, else the PYTHONPATH overlay
    from vllm.model_executor.xvendor_dsv41 import runtime as rt  # noqa: E402
    from vllm.model_executor.xvendor_dsv41.patch import install_xvendor_bi  # noqa: E402
except ImportError:
    from xvendor_dsv41 import runtime as rt  # noqa: E402
    from xvendor_dsv41.patch import install_xvendor_bi  # noqa: E402

assert install_xvendor_bi(), "install_xvendor_bi returned False"

# (module, attribute, expected object or None = "must exist")
CHECKS = [
    ("vllm.model_executor.model_loader.utils", "_xvendor_dsv41_patched", True),
    ("vllm.v1.worker.gpu.sample.logprob", "compute_token_logprobs", rt.xvendor_compute_token_logprobs),
    ("vllm.v1.worker.gpu.sample.logprob", "compute_topk_scores", rt.xvendor_compute_topk_scores),
    ("vllm.v1.worker.gpu.sample.prompt_logprob", "compute_token_logprobs", rt.xvendor_compute_token_logprobs),
    ("vllm.models.deepseek_v41.attention", "dsa_indexer_uses_fp4", None),
    ("vllm.models.deepseek_v41.common.engram", "EngramBatch", None),
    ("vllm.models.deepseek_v41.amd.model", "MonoDecodeLayer", None),
]
bad = 0
for mod, attr, want in CHECKS:
    try:
        m = importlib.import_module(mod)
    except Exception as e:  # noqa: BLE001
        print(f"MISSING MODULE {mod}: {e}")
        bad += 1
        continue
    if not hasattr(m, attr):
        print(f"MISSING ATTR   {mod}.{attr}")
        bad += 1
        continue
    got = getattr(m, attr)
    if want is not None and got is not want:
        print(f"NOT HOOKED     {mod}.{attr} = {got!r}")
        bad += 1
    else:
        print(f"ok             {mod}.{attr}")

# Hooks that must be visible to the code that calls them: who imports the
# logprob functions by name (from ... import ...) would keep vLLM's copy.
import vllm.v1.worker.gpu.sample.sampler as samp  # noqa: E402

for name in ("compute_topk_scores", "greedy_argmax", "compute_token_logprobs"):
    if hasattr(samp, name):
        obj = getattr(samp, name)
        ok = obj in (rt.xvendor_compute_topk_scores, rt.xvendor_greedy_argmax,
                     rt.xvendor_compute_token_logprobs)
        print(f"{'ok' if ok else 'NOT HOOKED':14s} sampler.{name}")
        bad += not ok

# The hooks target the V2 GPU model runner (vllm/v1/worker/gpu/). v0.33.0 still
# ships the V1 runner too (vllm/v1/worker/gpu_model_runner.py, v1/sample/), but
# its VllmConfig.use_v2_model_runner (config/vllm.py:731-767 at v0.33.0) returns
# True unless VLLM_USE_V2_MODEL_RUNNER=0, Triton is missing, or an unsupported
# feature is on (pipeline+external_launcher, suffix/custom spec decode,
# ubatching). None applies to the DP8/EP8 run. RUN.md sets
# VLLM_USE_V2_MODEL_RUNNER=1 to make it explicit, and the server log must
# say "Using V2 Model Runner". Here: fail only if the env would force V1.
if os.environ.get("VLLM_USE_V2_MODEL_RUNNER", "").lower() in ("0", "false"):
    print("FAIL           VLLM_USE_V2_MODEL_RUNNER=0 forces the V1 runner; hooks would not apply")
    bad += 1
else:
    print("ok             V2 runner not disabled by env (confirm 'Using V2 Model Runner' in the log)")

# Greedy token choice at temperature 0 is vLLM's Triton gumbel argmax in every
# tag checked (v1/worker/gpu/sample/gumbel.py), never hooked. It is exact on
# equal logits; only ties could differ, and full_parity.py compares the ids.
try:
    import vllm.v1.worker.gpu.sample.greedy_argmax  # noqa: F401
    print("info           greedy_argmax module present (spec-decode only; not used here)")
except Exception:  # noqa: BLE001
    print("info           no greedy_argmax module (v0.33.0); not on this path")

print("PREFLIGHT:", "PASS" if bad == 0 else f"FAIL ({bad})")
sys.exit(0 if bad == 0 else 1)
