#!/usr/bin/env bash
# Measure the vendor's hand-written SDK fft-1d-2d example on the WSE-3
# simulator with the same per-PE TSC timing as our generated kernels.
#
# Usage: run.sh [config ...]
#   default configs: 1d-4-f32 1d-8-f32 2d-4-f16 (required)
#   optional:        2d-16-f16 2d-128-f16 1d-4-f16 1d-8-f16
#   profile builds:  <config>-prof   (tagged marks inside fft.csl, breakdown only)
#   pristine builds: <config>-pristine (no instrumentation, vendor run.py only)
#   "all" = required + optional + -prof of 1d-4/1d-8/2d-4/2d-16 + 2d-128-f16-pristine
# Each config is built in $WORK/<config> from a fresh copy of $SDK_FFT_SRC
# (the original is never modified). Every config runs even if an earlier one
# fails; collect.py then writes results.json, and the exit status is non-zero
# if any build or check failed.
set -euo pipefail
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
verif=$(cd -- "$here/../.." && pwd)
src=${SDK_FFT_SRC:-$verif/../../sdk-examples/benchmarks/fft-1d-2d}
work=${WORK:-$verif/generated-spada/sdk-reference}
py=${PYTHON:-$verif/.venv/bin/python}

# base name -> DIM:Nz:FP
declare -A CONFIG=(
  [1d-4-f32]=1:4:2
  [1d-8-f32]=1:8:2
  [2d-4-f16]=2:4:1
  [2d-16-f16]=2:16:1
  [2d-128-f16]=2:128:1
  [1d-4-f16]=1:4:1
  [1d-8-f16]=1:8:1
)
required=(1d-4-f32 1d-8-f32 2d-4-f16)
optional=(2d-16-f16 2d-128-f16 1d-4-f16 1d-8-f16)

if (($# == 0)); then
  set -- "${required[@]}"
elif [[ "$1" == all ]]; then
  set -- "${required[@]}" "${optional[@]}" \
    1d-4-f32-prof 1d-8-f32-prof 2d-4-f16-prof 2d-16-f16-prof 2d-128-f16-pristine
fi
for name in "$@"; do
  base=${name%-prof}; base=${base%-pristine}
  [[ -n "${CONFIG[$base]:-}" ]] || { echo "Unknown config: $name" >&2; exit 2; }
done
for executable in cslc cs_python; do
  command -v "$executable" >/dev/null 2>&1 || { echo "Missing SDK executable: $executable" >&2; exit 1; }
done
[[ -f "$src/layout.csl" ]] || { echo "Missing SDK example: $src" >&2; exit 1; }

mkdir -p "$work"
work=$(cd -- "$work" && pwd)
failed=()
for name in "$@"; do
  base=${name%-prof}; base=${base%-pristine}
  mode=timed
  [[ "$name" == *-prof ]] && mode=prof
  [[ "$name" == *-pristine ]] && mode=pristine
  IFS=: read -r dim nz fp <<<"${CONFIG[$base]}"
  dir="$work/$name"
  rm -rf "$dir"
  mkdir -p "$dir"
  cp -r "$src/." "$dir/"
  prof_flag=()
  [[ $mode == prof ]] && prof_flag=(--profile)
  [[ $mode == pristine ]] || "$py" "$here/instrument.py" "$dir" "${prof_flag[@]}"
  # Fabric size exactly as commands_wse3.sh: width + 7 columns, 3 rows.
  if ((dim == 1)); then width=1; else width=$nz; fi
  compile=(cslc --arch=wse3 ./layout.csl "--fabric-dims=$((width + 7)),3" --fabric-offsets=4,1
           "--params=DIM:$dim,Nz:$nz,FP:$fp" --memcpy --channels=1 -o out)
  timed=(cs_python run_timed.py --name out --result result.json "${prof_flag[@]}")
  vendor=(cs_python run.py --name out)
  if ! (
    cd "$dir"
    status=0
    printf '%s\n' "${compile[*]}" > commands.txt
    [[ $mode == pristine ]] || printf '%s\n' "${timed[*]}" >> commands.txt
    [[ $mode == prof ]] || printf '%s\n' "${vendor[*]}" >> commands.txt
    echo "=== $name: ${compile[*]}"
    start=$SECONDS
    "${compile[@]}" > compile.log 2>&1 || { cat compile.log >&2; exit 1; }
    echo "compile_seconds=$((SECONDS - start))" > timing.txt
    if [[ $mode != pristine ]]; then
      start=$SECONDS
      "${timed[@]}" > run_timed.log 2>&1 || { tail -15 run_timed.log >&2; status=1; }
      echo "timed_run_seconds=$((SECONDS - start))" >> timing.txt
    fi
    if [[ $mode != prof ]]; then
      # Unmodified vendor run.py (its own numpy check) on the same binary.
      start=$SECONDS
      "${vendor[@]}" > run_vendor.log 2>&1 || { tail -15 run_vendor.log >&2; status=1; }
      echo "vendor_run_seconds=$((SECONDS - start))" >> timing.txt
    fi
    exit $status
  ); then
    failed+=("$name")
    echo "!!! $name FAILED (see $dir/*.log)" >&2
  fi
done
"$py" "$here/collect.py" "$work" "$verif/benchmarks/fft_wse3_results.json" "$here/results.json"
if ((${#failed[@]})); then
  echo "Failed configs: ${failed[*]}" >&2
  exit 1
fi
