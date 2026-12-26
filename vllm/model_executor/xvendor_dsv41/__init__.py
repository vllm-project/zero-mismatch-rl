# SPDX-License-Identifier: Apache-2.0
# Unified Cross-Vendor Lossless 0-Bit-Diff Integration for DeepSeek-V4.1-Flash
# (NVIDIA H200 sm_90a <-> AMD MI350X gfx950).
"""Cross-vendor deterministic runtime for DeepSeek-V4.1-Flash (C5-C10)."""

import os

from .loader import (
    TraceRecorder,
    XVendorDenseWeight,
    build_exact_dsv4_cos_sin_cache,
    get_trace_recorder,
    load_xvendor_ext,
)
from .patch import install_xvendor_bi


def is_xvendor_bi_enabled() -> bool:
    return os.environ.get("VLLM_XVENDOR_BI", "0") == "1"


__all__ = [
    "TraceRecorder",
    "XVendorDenseWeight",
    "build_exact_dsv4_cos_sin_cache",
    "get_trace_recorder",
    "install_xvendor_bi",
    "is_xvendor_bi_enabled",
    "load_xvendor_ext",
]
