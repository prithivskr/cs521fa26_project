#!/usr/bin/env bash
# Run the agentic compiler on every Rocq spec in bench/ at once.
#
# Usage: bench/run_all.sh [-j N] [--only A,B,...] [compile options...]
#
#   -j N        run at most N compilations at a time (default: all at once)
#   --only A,B  run only these specs (file stems, e.g. GemmCollectives2d,Fft3dR2cForward)
#
# Runner options come first; everything else goes to every
# `compiler/run compile`, e.g. --model, --tokens, --launches, --seconds,
# --strategy, --proof-only. Without --transport, runs use the Claude
# subscription with claude-opus-5-5 (or ANTHROPIC_MODEL / --model) and the
# token in CLAUDE_CODE_OAUTH_TOKEN, else the repository's .env.
#
# Progress streams live: every evaluated candidate (proved or not, cycles) and
# a status table each minute. Re-attach from another shell with
#   python3 bench/watch.py bench/runs/<timestamp>
# Results: bench/runs/<timestamp>/<Spec>/ (program bundle), <Spec>.log,
# <Spec>.work -> compiler work dir (evidence) and summary.txt.
set -euo pipefail

bench=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
repo=$(dirname -- "$bench")

parallel=0
only=
while (($#)); do
    case $1 in
        -j) parallel=${2:?-j needs a number}; shift 2 ;;
        -j*) parallel=${1#-j}; shift ;;
        --only) only=${2:?--only needs spec names}; shift 2 ;;
        -h|--help) sed -n '2,/^set -euo/{s/^# \{0,1\}//p}' "${BASH_SOURCE[0]}"; exit 0 ;;
        --) shift; break ;;
        *) break ;;
    esac
done
args=("$@")
if [[ ! $parallel =~ ^[0-9]+$ ]]; then
    echo "invalid -j: $parallel" >&2
    exit 2
fi

if [[ -z ${PYTHON:-} ]] || ! command -v rocq >/dev/null; then
    echo 'Run inside nix develop (or the full Docker image) first.' >&2
    exit 2
fi
defaults=(--transport claude --model "${ANTHROPIC_MODEL:-claude-opus-5-5}")
proof_only=false
for arg in "${args[@]}"; do
    case $arg in
        --transport|--transport=*) defaults=() ;;
        --proof-only) proof_only=true ;;
    esac
done
if ((${#defaults[@]})) && [[ -z ${CLAUDE_CODE_OAUTH_TOKEN:-} && -f $repo/.env ]]; then
    # Accept a bare token line or CLAUDE_CODE_OAUTH_TOKEN=..., optionally quoted.
    while IFS= read -r line || [[ -n $line ]]; do
        line=${line%$'\r'}
        line=${line#export }
        case $line in
            CLAUDE_CODE_OAUTH_TOKEN=*) line=${line#*=} ;;
            sk-ant-oat*) ;;
            *) continue ;;
        esac
        line=${line#[\"\']}
        line=${line%[\"\']}
        export CLAUDE_CODE_OAUTH_TOKEN=$line
        break
    done <"$repo/.env"
fi
if ((${#defaults[@]})) && [[ -z ${CLAUDE_CODE_OAUTH_TOKEN:-} ]]; then
    echo 'Put the claude setup-token in .env, export CLAUDE_CODE_OAUTH_TOKEN, or pass --transport.' >&2
    exit 2
fi
if ! $proof_only && ! command -v cslc >/dev/null; then
    echo 'cslc not found: use the SDK shell (nix develop) or pass --proof-only.' >&2
    exit 2
fi

specs=()
if [[ -n $only ]]; then
    IFS=, read -ra names <<<"$only"
    for name in "${names[@]}"; do
        if [[ ! -f $bench/$name.v ]]; then
            echo "no spec bench/$name.v" >&2
            exit 2
        fi
        specs+=("$bench/$name.v")
    done
else
    specs=("$bench"/*.v)
fi

stamp=$(date +%Y%m%d-%H%M%S)
out=$bench/runs/$stamp
work=$repo/compiler/.work/bench-$stamp
mkdir -p "$out" "$work"
for spec in "${specs[@]}"; do
    name=$(basename "$spec" .v)
    : >"$out/$name.log"
    ln -s "$work/$name" "$out/$name.work"
done
label=$parallel
((parallel)) || label=all
echo "${#specs[@]} compilations, $label at a time -> $out"

run_one() {
    local name
    name=$(basename "$1" .v)
    echo "start  $name"
    # Background jobs of a script start with SIGINT ignored; restore it so Ctrl-C
    # stops every compilation (the compiler records it as interrupted).
    if env --default-signal=INT "$repo/compiler/run" compile "$1" "${defaults[@]}" "${args[@]}" \
            --work "$work/$name" -o "$out/$name" >"$out/$name.log" 2>&1; then
        echo "PASS   $name"
    else
        echo "FAIL   $name (exit $?, see $out/$name.log)"
    fi
}

stopped=0
trap 'stopped=1; echo "interrupted: waiting for compilations to stop..."' INT
env --default-signal=INT "$PYTHON" "$bench/watch.py" "$out" &

running=0
for spec in "${specs[@]}"; do
    if ((parallel && running >= parallel)); then
        wait -n || true
        running=$((running - 1))
    fi
    ((stopped)) && break
    run_one "$spec" &
    running=$((running + 1))
done
# Includes the watcher, which exits once every log has finished. An interrupt
# returns from wait early, so keep waiting until every job has stopped.
while [[ -n $(jobs -rp) ]]; do
    wait || true
done

# Matched SDK baselines (bench/sdk_baseline.sh) for every spec that has one.
((stopped)) || for spec in "${specs[@]}"; do
    name=$(basename "$spec" .v)
    if [[ ! -f $out/$name/run.json ]]; then continue; fi  # failed or --proof-only: nothing to compare
    code=0
    "$bench/sdk_baseline.sh" "$name" "$out/sdk/$name" 3 >"$out/sdk-$name.txt" 2>"$out/sdk-$name.log" || code=$?
    if ((code == 3)); then
        rm -f "$out/sdk-$name.txt" "$out/sdk-$name.log"
    elif ((code == 0)); then
        echo "sdk    $name: $(cut -d' ' -f1 "$out/sdk-$name.txt") cycles (median of 3)"
    else
        echo "sdk    $name: baseline failed, see $out/sdk-$name.log"
    fi
done

{
    printf '\n%-22s %-6s %12s %10s %12s %10s %8s\n' spec status cycles kernel sdk-cycles sdk-kernel speedup
    for spec in "${specs[@]}"; do
        name=$(basename "$spec" .v)
        "$PYTHON" - "$out" "$name" <<'EOF'
import json, sys
from pathlib import Path
out, name = Path(sys.argv[1]), sys.argv[2]
try:
    run = json.loads((out / name / "run.json").read_text())
    cycles, kernel = run.get("cycles"), max(run.get("pe_cycles") or [0]) or None
except (OSError, ValueError):
    cycles = kernel = None
status = "PASS" if (out / name).is_dir() else "FAIL"
try:
    sdk, sdk_kernel = map(int, (out / f"sdk-{name}.txt").read_text().split())
except (OSError, ValueError):
    sdk = sdk_kernel = None
speedup = f"{sdk / cycles:.2f}x" if sdk and cycles else "-"
show = lambda v: "-" if v is None else str(v)
print(f"{name:<22} {status:<6} {show(cycles):>12} {show(kernel):>10} {show(sdk):>12} {show(sdk_kernel):>10} {speedup:>8}")
EOF
    done
    echo
    echo 'cycles: whole job (uploads, kernel, readbacks); kernel: slowest PE, start to finish;'
    echo 'speedup: sdk-cycles / cycles under the same host transfers. sdk = SDK example run'
    echo 'with the same timestamp readback (bench/sdk/<Spec>.patch), median of 3.'
} | tee "$out/summary.txt"
