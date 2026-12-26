# SPDX-License-Identifier: Apache-2.0
# Overlay hook: the xvendor_dsv41 hook plus two switches for the BF16 routes,
#   VLLM_XVENDOR_DENSE = int8 | bf16   (dense MXFP8 linears -> tools/bf16_route/zm_bf16_dense.py)
#   VLLM_XVENDOR_MOE   = int8 | ogs    (routed-expert GEMMs -> tools/bf16_route/zm_bf16_moe_v4.py)
# PYTHONPATH=$REPO/tools/bf16_route/overlay:$REPO/tools/bf16_route:$REPO/vllm/model_executor/xvendor_dsv41:$REPO/vllm/model_executor
# (this directory first, so this file is the sitecustomize Python runs).
#
# Fail closed: if a switch is set to anything but "int8" and cannot be installed
# (xvendor hook missing, VLLM_XVENDOR_BI not 1, module missing, unknown value), the
# process exits with code 3. site.py swallows ordinary exceptions raised in
# sitecustomize, so this uses os._exit. vLLM's worker processes are fresh
# interpreters that run this file too, so a failing rank stops the server start
# instead of serving the INT8 route.
# Proof that it is active: each rank prints "[fast_bf16] dense -> bf16" and
# "[fast_bf16] moe -> ogs (zm_bf16_moe_v4 route v1 impl 4 ...", so a DP8 server log
# holds each line 8 times, and no "[fast_bf16 sitecustomize] FATAL".
import os
import sys

_DENSE = os.environ.get("VLLM_XVENDOR_DENSE", "int8")       # int8 | bf16
_MOE = os.environ.get("VLLM_XVENDOR_MOE", "int8")           # int8 | ogs


def _fatal(msg):
    print(f"[fast_bf16 sitecustomize] FATAL: {msg}", file=sys.stderr, flush=True)
    os._exit(3)


if _DENSE not in ("int8", "bf16"):
    _fatal(f"VLLM_XVENDOR_DENSE={_DENSE!r} is not int8 or bf16")
if _DENSE != "int8" and os.environ.get("VLLM_XVENDOR_BI") != "1":
    _fatal(f"VLLM_XVENDOR_DENSE={_DENSE} needs VLLM_XVENDOR_BI=1")
if _MOE not in ("int8", "ogs"):
    _fatal(f"VLLM_XVENDOR_MOE={_MOE!r} is not int8 or ogs")
if _MOE != "int8" and os.environ.get("VLLM_XVENDOR_BI") != "1":
    _fatal(f"VLLM_XVENDOR_MOE={_MOE} needs VLLM_XVENDOR_BI=1")

if os.environ.get("VLLM_XVENDOR_BI") == "1" and os.environ.get("_XV_IN") != "1":
    os.environ["_XV_IN"] = "1"
    try:
        try:
            from vllm.model_executor.xvendor_dsv41 import install_xvendor_bi
        except ImportError:
            from xvendor_dsv41 import install_xvendor_bi
        install_xvendor_bi()
        if _DENSE != "int8":
            import xv_dense_switch
            xv_dense_switch.check()          # imports zm_bf16_dense now
            xv_dense_switch.patch()
        if _MOE != "int8":
            import xv_moe_ogs_switch
            xv_moe_ogs_switch.check()        # imports zm_bf16_moe_v4 now
            xv_moe_ogs_switch.patch()        # also hooks the RL weight reloads (fails if they are missing)
    except Exception as exc:  # noqa: BLE001
        if _DENSE != "int8" or _MOE != "int8":
            _fatal(f"switch dense={_DENSE} moe={_MOE} not installed: {type(exc).__name__}: {exc}")
        print(f"[fast_bf16 sitecustomize] WARNING: {exc}", file=sys.stderr)
    finally:
        os.environ.pop("_XV_IN", None)
