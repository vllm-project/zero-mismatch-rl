#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
# One GPU, inside the vLLM v0.33.0 ROCm image: all GPU contracts of the BF16 routes.
#   REPO=<this checkout> XV_SO=<dsv41_xvendor_C.so for the chip> OUT=<dir> bash tools/bf16_route/tests/run_gpu_tests.sh [GPU]
# Env: EXTRA_GROUP (an extra docker --group-add), QUICK=1 (MoE route without its largest case).
# Writes $OUT/{bf16,moe_route_v4,moe_cache_v4,moe_infer_v4}_<arch>.json and run_gpu_tests.log; exit 0 only
# if every part passes. Cross-chip: compare the hash files of the two chips with
# tests/xvendor_gfx942/compare.py (bf16_*.json, moe_route_v4_*.json).
set -euo pipefail
GPU=${1:-0}
IMG=vllm/vllm-openai-rocm@sha256:4fcd39b758b660c4e9c345c021e2ea8f0ccdb31e3c32507d676cc3005ae83fba
G2=""; [ -n "${EXTRA_GROUP:-}" ] && G2="--group-add $EXTRA_GROUP"
Q=""; [ "${QUICK:-0}" = 1 ] && Q="--quick"
mkdir -p "$OUT"
docker run --rm --init --name bf16-route-tests --entrypoint bash --device=/dev/kfd --device=/dev/dri --group-add video $G2 \
  --ipc=host --security-opt seccomp=unconfined -e HIP_VISIBLE_DEVICES=$GPU \
  -v "$REPO":/repo:ro -v "$XV_SO":/ext/dsv41_xvendor_C.so:ro -v "$OUT":/out $IMG -lc "
    set -u; cd /repo/tools/bf16_route/tests; XV=/ext/dsv41_xvendor_C.so
    A=\$(python3 -c 'import torch;print(torch.cuda.get_device_properties(0).gcnArchName.split(\":\")[0])')
    export PYTHONPATH=/repo/tools/bf16_route:/repo/tools/bf16_route/overlay PYTHONDONTWRITEBYTECODE=1
    t0=\$(date +%s)
    python3 run_bf16.py --xv \$XV --out /out/bf16_\$A.json; r0=\$?; t1=\$(date +%s)
    python3 run_moe_route_v4.py --xv \$XV --out /out/moe_route_v4_\$A.json $Q; r1=\$?; t2=\$(date +%s)
    python3 run_moe_cache_v4.py --xv \$XV --out /out/moe_cache_v4_\$A.json; r2=\$?; t3=\$(date +%s)
    python3 run_moe_infer_v4.py --xv \$XV --out /out/moe_infer_v4_\$A.json; r3=\$?; t4=\$(date +%s)
    echo \"rc dense+ogs \$r0 route \$r1 cache \$r2 infer \$r3; seconds \$((t1-t0)) \$((t2-t1)) \$((t3-t2)) \$((t4-t3))\"
    exit \$((r0|r1|r2|r3))
  " 2>&1 | tee "$OUT/run_gpu_tests.log"
