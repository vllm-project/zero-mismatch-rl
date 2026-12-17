#!/usr/bin/env bash
set -euo pipefail
case "${1:-}" in
  h200|check|bench) mode=$1 ;;
  *) echo "Usage: bash reproduce.sh {h200|check|bench} [output-parent]" >&2; exit 2 ;;
esac
src=$(cd "$(dirname "$0")" && pwd)
parent=${2:-"${TMPDIR:-/tmp}"}
mkdir -p "$parent"
run_dir=$(mktemp -d "$parent/k256-$mode.XXXXXXXX")
cd "$run_dir"
echo "Results: $PWD"
for file in "$src"/fixtures/*.xz; do
  name=${file##*/}
  xz -dc -- "$file" > "${name%.xz}"
done
sha256sum -c "$src/fixtures/SHA256SUMS"
nvcc --version
nvidia-smi --query-gpu=name,driver_version --format=csv
flags=(-std=c++17 -O3 -lineinfo --default-stream per-thread)
if [[ $mode == h200 ]]; then
  nvcc "${flags[@]}" -gencode=arch=compute_90a,code=sm_90a "$src/h200_reference.cu" -o h200
  for dataset in collision full; do
    ./h200 "$dataset.input" "$dataset.replayed"
    cmp "$dataset.reference" "$dataset.replayed"
    sha256sum "$dataset.replayed"
  done
else
  nvcc "${flags[@]}" -gencode=arch=compute_100a,code=sm_100a "$src/gb200.cu" -o gb200
  ./gb200 "$mode" | tee run.csv
  for variant in corrected32 corrected208; do
    cmp collision.reference "$variant-2.bin"
    cmp full.reference "$variant-208.bin"
    sha256sum "$variant-208.bin"
  done
fi
