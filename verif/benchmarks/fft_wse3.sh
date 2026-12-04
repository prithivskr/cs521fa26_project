#!/usr/bin/env bash
# Compile and simulate the existing, timing-enabled FFT CSL (baseline and fused
# for every family), check a determinism rerun, then compare. No source generation.
set -euo pipefail
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
gen=${1:-"$root/generated-spada"}
seed=${SEED:-7}
# family:grid width:grid height:launch-name prefix
families=(
  "fft1d-4:1:1:fft1d_4"
  "fft1d-8:1:1:fft1d_8"
  "fft2d:4:1:fft2d"
  "fft1d-8-batch:16:8:fft1d_batch_8"
  "fft2d-batch:4:32:fft2d_batch"
)
# Kernels run a second time on a fresh SdkRuntime to check determinism.
rerun=(fft1d-8-baseline fft2d-batch-baseline)
for executable in cslc cs_python; do
  if ! command -v "$executable" >/dev/null 2>&1; then
    echo "Missing SDK executable: $executable" >&2
    exit 1
  fi
done
# Validate every source directory before starting any simulation.
for entry in "${families[@]}"; do
  IFS=: read -r family _ _ prefix <<<"$entry"
  for variant in baseline fused; do
    dir="$gen/$family-$variant-perf-wse3"
    if [[ ! -f "$dir/layout.csl" ]]; then
      echo "Missing pre-generated CSL: $dir/layout.csl" >&2
      exit 1
    fi
    if ! grep -q '"__benchmark_start"' "$dir/layout.csl" ||
       ! grep -q '"__benchmark_stop"' "$dir/layout.csl"; then
      echo "Timing exports are missing from $dir/layout.csl. Supply timing-enabled CSL." >&2
      exit 1
    fi
    if ! grep -q "\"${prefix}_${variant}\"" "$dir/layout.csl"; then
      echo "Launch function ${prefix}_${variant} is not exported by $dir/layout.csl" >&2
      exit 1
    fi
  done
done
gen=$(cd -- "$gen" && pwd)
for entry in "${families[@]}"; do
  IFS=: read -r family width height prefix <<<"$entry"
  for variant in baseline fused; do
    dir="$gen/$family-$variant-perf-wse3"
    cp "$root/benchmarks/run_fft.py" "$dir/run_fft.py"
    (
      cd "$dir"
      rm -f result.json result_rerun.json
      cslc --arch=wse3 layout.csl --fabric-dims=$((width + 7)),$((height + 2)) \
        --fabric-offsets=4,1 --memcpy --channels=1 -o out
      run=(cs_python run_fft.py --name out --kernel "${prefix}_${variant}"
           --family "$family" --seed "$seed")
      "${run[@]}" --result result.json
      for kernel in "${rerun[@]}"; do
        if [[ "$kernel" == "$family-$variant" ]]; then
          "${run[@]}" --result result_rerun.json
        fi
      done
    )
  done
done
cd "$root"
cs_python benchmarks/compare_fft.py "$gen" benchmarks/fft_wse3_results.json
