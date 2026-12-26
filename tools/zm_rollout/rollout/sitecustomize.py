# SPDX-License-Identifier: Apache-2.0
"""Rollout-side sitecustomize for the proof run: the overlay's hook first, then the shared RoPE tables.

Put this directory on PYTHONPATH FIRST (before the overlay directory), and set
  ZM_OVERLAY_SITECUSTOMIZE=<overlay>/sitecustomize.py   (vllm/model_executor/xvendor_dsv41/sitecustomize.py)
  ZM_ROPE_DIR=tools/zm_rollout/rope
  VLLM_XVENDOR_BI=1
Python imports only one `sitecustomize`; this one runs the overlay's file (which installs the xvendor hook and imports xvendor_dsv41),
then replaces the RoPE cache builder in both modules that use it (rope_rollout.install, SHA-256 and self-check inside). Any failure
is fatal (the process exits with 97; Python would otherwise ignore an error in sitecustomize): a rollout that silently kept the numpy tables would differ from the trainer beyond ~19.5K tokens.
Every vLLM worker process runs this at start (PYTHONPATH is inherited), like the overlay's own hook.
"""
import importlib.util
import os
import sys

if os.environ.get("VLLM_XVENDOR_BI") == "1" and os.environ.get("ZM_ROPE_DIR"):
    try:
        _ov = os.environ.get("ZM_OVERLAY_SITECUSTOMIZE")
        if _ov:
            _spec = importlib.util.spec_from_file_location("_zm_overlay_sitecustomize", _ov)
            _mod = importlib.util.module_from_spec(_spec)
            _spec.loader.exec_module(_mod)
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        import rope_rollout
        rope_rollout.install(os.environ["ZM_ROPE_DIR"], log=lambda m: print(m, file=sys.stderr, flush=True))
    except BaseException as _e:   # Python itself ignores errors in sitecustomize and carries on: that must not happen here
        print(f"[zm sitecustomize] FATAL: {type(_e).__name__}: {_e}", file=sys.stderr, flush=True)
        os._exit(97)
