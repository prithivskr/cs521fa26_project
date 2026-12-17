#!/usr/bin/env bash
# Measure the Cerebras SDK example that a bench spec reimplements.
#
# Usage: bench/sdk_baseline.sh <Spec> <work-dir> [repeats]
# Prints "<median whole-job cycles> <slowest-PE kernel cycles>" on stdout.
# Exit 3: no SDK baseline exists for <Spec>.
#
# The example comes from the pinned sdk-examples commit, patched by
# bench/sdk/<Spec>.patch to read the same __benchmark_start/stop timestamps
# as the compiler's harness, so both sides make the same host transfers.
# The SDK's own result check (SUCCESS) must pass on every run.
set -euo pipefail

bench=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
spec=${1:?spec name}
out=${2:?work directory}
repeats=${3:-3}

case $spec in
    GemvCollectives2d) example=benchmarks/gemv-collectives_2d ;;
    Stencil7ptSpmv) example=benchmarks/7pt-stencil-spmv ;;
    Gemm8x8) example=benchmarks/gemm-collectives_2d ;;
    *) exit 3 ;;
esac

rev=d19f2ca3e51285fc5904c78643b38819a2f26c44
src=$bench/.work/sdk-examples
if [[ ! -d $src/.git ]]; then
    git clone -q https://github.com/Cerebras/sdk-examples.git "$src" >&2
fi
if [[ $(git -C "$src" rev-parse HEAD) != "$rev" ]]; then
    git -C "$src" fetch -q --depth 1 origin "$rev" >&2
    git -C "$src" checkout -q "$rev" >&2
fi

# Benchmarks import ../../benchmark-libs from their src/; keep that layout and
# let the SDK container (which only sees the working directory) read it.
rm -rf "$out"
mkdir -p "$out/example"
cp -r "$src/$example/." "$out/example/"
cp -r "$src/benchmarks/benchmark-libs" "$out/"
patch -s -d "$out/example" -p1 <"$bench/sdk/$spec.patch"
export APPTAINER_BINDPATH=$out${APPTAINER_BINDPATH:+,$APPTAINER_BINDPATH}
cd "$out/example"

run_line=$(sed -e ':a' -e '/\\$/{N;s/\\\n/ /;ba' -e '}' commands_wse3.sh | grep '^cs_python')
samples=()
kernel=
for ((i = 1; i <= repeats; i++)); do
    if ((i == 1)); then
        bash commands_wse3.sh >run$i.log 2>&1  # builds, then runs once
    else
        bash -c "$run_line" >run$i.log 2>&1
    fi
    if ! grep -q SUCCESS run$i.log; then
        echo "SDK run $i failed its own check: $out/run$i.log" >&2
        exit 1
    fi
    samples+=("$(jq .cycle_count sim_stats.json)")
    kernel=$(awk '/^KERNEL pe_cycles max/ {print $4}' run$i.log)
done
median=$(printf '%s\n' "${samples[@]}" | sort -n | sed -n "$(((repeats + 1) / 2))p")
echo "$median $kernel"
