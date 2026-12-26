#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Image checks before building dsv41_xvendor_C (from an MI300X run):
# (1) thrust/complex.h must be findable (image or CPATH mounts),
# (2) libamdhip64.so must exist next to torch's libamdhip64.so.7.
set -euo pipefail
found=""
for d in /opt/rocm/include ${CPATH:+${CPATH//:/ }}; do
  [ -f "$d/thrust/complex.h" ] && found="$d" && break
done
[ -n "$found" ] || { echo "STOP: no thrust/complex.h; mount host /opt/rocm/include/{thrust,rocprim} at /xinc and set CPATH=/xinc"; exit 1; }
echo "thrust/complex.h from $found"
lib=$(python3 - <<'PY'
import glob, os, torch
c = glob.glob(os.path.join(os.path.dirname(torch.__file__), "..", "_rocm_sdk_core", "lib", "libamdhip64.so.7"))
print(os.path.realpath(os.path.dirname(c[0])) if c else "")
PY
)
if [ -n "$lib" ]; then
  [ -e "$lib/libamdhip64.so" ] || { ln -s libamdhip64.so.7 "$lib/libamdhip64.so"; echo "linked $lib/libamdhip64.so"; }
  echo "libamdhip64.so: $lib"
elif [ -e /opt/rocm/lib/libamdhip64.so ]; then
  echo "libamdhip64.so: /opt/rocm/lib (system ROCm)"
else
  echo "STOP: no libamdhip64.so found"; exit 1
fi
