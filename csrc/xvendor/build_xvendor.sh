#!/usr/bin/env bash
# Unified cross-vendor extension builder for Track B (2 images only: AMD ROCm & NVIDIA CUDA).
# Enforces IEEE-754 exact rounding flags:
#   - AMD MI350X (gfx950): hipcc -O3 -std=c++20 -ffp-contract=off --offload-arch=gfx950
#   - NVIDIA H200 (sm_90a): nvcc -O3 -std=c++20 --fmad=false -gencode arch=compute_90a,code=sm_90a
# Strictly forbids --use_fast_math / -ffast-math / --ftz=true.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
OUT_DIR="${1:-${SCRIPT_DIR}/build}"
RUN_TEST="${2:-0}"

mkdir -p "${OUT_DIR}"

TORCH_DIR=$(python3 -c 'import torch, os; print(os.path.dirname(torch.__file__))')
PY_INC=$(python3 -c 'import sysconfig; print(sysconfig.get_path("include"))')
EXT_SUFFIX=$(python3 -c 'import sysconfig; print(sysconfig.get_config_var("EXT_SUFFIX"))')
ABI=$(python3 -c 'import torch; print(int(torch._C._GLIBCXX_USE_CXX11_ABI))')
IS_ROCM=$(python3 -c 'import torch; print(1 if getattr(torch.version, "hip", None) else 0)')
OUT_SO="${OUT_DIR}/dsv41_xvendor_C${EXT_SUFFIX}"

if [ "${IS_ROCM}" = "1" ]; then
  ARCH="${XVENDOR_AMD_ARCH:-gfx950}"
  echo "=== [build_xvendor] AMD ROCm (${ARCH}) -> ${OUT_SO} ==="
  echo "Flags: -O3 -std=c++20 -ffp-contract=off --offload-arch=${ARCH} (NO fast_math / NO ftz)"
  hipcc -O3 -std=c++20 -ffp-contract=off --offload-arch="${ARCH}" \
    -DTORCH_EXTENSION_NAME=dsv41_xvendor_C -D_GLIBCXX_USE_CXX11_ABI="${ABI}" \
    -D__HIP_PLATFORM_AMD__ \
    -shared -fPIC \
    -I"${SCRIPT_DIR}" \
    -I"${TORCH_DIR}/include" \
    -I"${TORCH_DIR}/include/torch/csrc/api/include" \
    -I"${PY_INC}" \
    "${SCRIPT_DIR}/dsv41_xvendor_amd.hip" \
    -L"${TORCH_DIR}/lib" -ltorch -ltorch_cpu -ltorch_hip -ltorch_python -lc10 -lc10_hip \
    -Wl,-rpath,"${TORCH_DIR}/lib" \
    -o "${OUT_SO}"
else
  ARCH="${XVENDOR_NV_ARCH:-sm_90a}"
  COMPUTE="${ARCH/sm_/compute_}"
  echo "=== [build_xvendor] NVIDIA CUDA (${ARCH}) -> ${OUT_SO} ==="
  echo "Flags: -O3 -std=c++20 --fmad=false -gencode arch=${COMPUTE},code=${ARCH} (NO fast_math / NO ftz)"
  nvcc -O3 -std=c++20 --fmad=false \
    -gencode "arch=${COMPUTE},code=${ARCH}" \
    --expt-relaxed-constexpr \
    -DTORCH_EXTENSION_NAME=dsv41_xvendor_C -D_GLIBCXX_USE_CXX11_ABI="${ABI}" \
    -shared -Xcompiler -fPIC \
    -I"${SCRIPT_DIR}" \
    -I"${TORCH_DIR}/include" \
    -I"${TORCH_DIR}/include/torch/csrc/api/include" \
    -I"${PY_INC}" \
    "${SCRIPT_DIR}/dsv41_xvendor_nv.cu" \
    -L"${TORCH_DIR}/lib" -ltorch -ltorch_cpu -ltorch_cuda -ltorch_python -lc10 -lc10_cuda \
    -Xlinker -rpath -Xlinker "${TORCH_DIR}/lib" \
    -o "${OUT_SO}"
fi

SHA=$(sha256sum "${OUT_SO}" | awk '{print $1}')
echo "BUILT_SO=${OUT_SO}"
echo "BUILT_SHA256=${SHA}"

if [ "${RUN_TEST}" = "1" ] || [ "${RUN_TEST}" = "--test" ]; then
  echo "=== [build_xvendor] Running cross-vendor contract suite ==="
  VLLM_XVENDOR_EXT_SO="${OUT_SO}" PYTHONPATH="${REPO_ROOT}:${OUT_DIR}:${PYTHONPATH:-}" \
    python3 "${REPO_ROOT}/tests/kernels/test_xvendor_dsv41_contracts.py" "${OUT_DIR}" "${OUT_DIR}/contracts.json"
fi
