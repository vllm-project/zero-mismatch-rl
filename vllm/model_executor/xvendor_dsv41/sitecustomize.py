# SPDX-License-Identifier: Apache-2.0
"""Optional overlay hook for pre-built containers (e.g., stock ROCm vLLM .sqsh).

Place a directory containing this `sitecustomize.py` and the `xvendor_dsv41`
package on `PYTHONPATH` when using a container image whose installed `vllm`
package does not yet include the native `VLLM_XVENDOR_BI=1` hook.
"""
from __future__ import annotations

import os
import sys

if (
    os.environ.get("VLLM_XVENDOR_BI") == "1"
    and os.environ.get("VLLM_XVENDOR_SKIP_SITECUSTOMIZE") != "1"
    and os.environ.get("_XV_IN") != "1"
):
    os.environ["_XV_IN"] = "1"
    try:
        try:
            from vllm.model_executor.xvendor_dsv41 import install_xvendor_bi
        except ImportError:
            from xvendor_dsv41 import install_xvendor_bi
        install_xvendor_bi()
    except Exception as exc:
        print(f"[xvendor_dsv41 sitecustomize] WARNING: {exc}", file=sys.stderr)
    finally:
        os.environ.pop("_XV_IN", None)
