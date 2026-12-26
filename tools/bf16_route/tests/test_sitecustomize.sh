#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
# CPU-only checks of tools/bf16_route/overlay/sitecustomize.py with stub modules
# (xvendor_dsv41, the two switches). Exit 0 = every case as expected.
set -u
HERE=$(cd "$(dirname "$0")/.." && pwd); T=$(mktemp -d); fails=0
mkdir -p "$T/stub/xvendor_dsv41" "$T/nohook" "$T/hookonly/xvendor_dsv41"
echo 'def install_xvendor_bi(): print("hook installed")' | tee "$T/stub/xvendor_dsv41/__init__.py" > "$T/hookonly/xvendor_dsv41/__init__.py"
cat > "$T/stub/xv_dense_switch.py" <<'PY'
def check(): pass
def patch(): print("dense patched")
PY
cat > "$T/stub/xv_moe_ogs_switch.py" <<'PY'
def check(): pass
def patch(): print("moe patched")
PY
cat > "$T/nohook/xv_moe_ogs_switch.py" <<'PY'
def check(): pass
def patch(): raise AttributeError("Worker has no xvendor_rl_reload_weights")
PY
case_() {  # name, want_rc, want_text, PYTHONPATH, env...
  local n=$1 w=$2 txt=$3 pp=$4; shift 4
  out=$(env -i PATH="$PATH" PYTHONPATH="$pp" "$@" python3 -c 'print("body ran")' 2>&1); rc=$?
  if [ $rc = "$w" ] && echo "$out" | grep -q "$txt"; then echo "ok    $n (rc $rc)"
  else echo "WRONG $n: rc $rc want $w; $(echo "$out" | tail -1)"; fails=$((fails+1)); fi
}
OV=$HERE/overlay
case_ default_int8        0 "body ran"      "$T/stub:$OV"
case_ dense_and_moe       0 "moe patched"   "$T/stub:$OV" VLLM_XVENDOR_BI=1 VLLM_XVENDOR_DENSE=bf16 VLLM_XVENDOR_MOE=ogs
case_ dense_only          0 "dense patched" "$T/stub:$OV" VLLM_XVENDOR_BI=1 VLLM_XVENDOR_DENSE=bf16
case_ bad_dense_value     3 "FATAL"         "$T/stub:$OV" VLLM_XVENDOR_BI=1 VLLM_XVENDOR_DENSE=fp8
case_ bad_moe_value       3 "FATAL"         "$T/stub:$OV" VLLM_XVENDOR_BI=1 VLLM_XVENDOR_MOE=x
case_ moe_without_bi      3 "FATAL"         "$T/stub:$OV" VLLM_XVENDOR_MOE=ogs
case_ moe_deps_missing    3 "FATAL"         "$T/hookonly:$OV" VLLM_XVENDOR_BI=1 VLLM_XVENDOR_MOE=ogs
case_ reload_hook_missing 3 "FATAL"         "$T/nohook:$T/stub:$OV" VLLM_XVENDOR_BI=1 VLLM_XVENDOR_MOE=ogs
echo "cases wrong: $fails"; rm -rf "$T"; exit $fails
