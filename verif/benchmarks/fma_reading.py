#!/usr/bin/env python3
"""Check which FMA reading the WSE-3 simulator implements for the generated CSL.

SpaDA prints each IR FMA as `(a + b * c)`. This replays the exact inputs of every
simulator run (generated-spada/*-perf-wse3/result.json) through test_fft.py's f32
interpreter twice: rounding a + b*c once, and rounding b*c and the sum separately.
It counts output elements whose bits differ from the simulator's. If
benchmarks/rounding_probe.py has run on our fft1d-8 Baseline build and on the
SDK's 1D N=8 f32 build, it also reports which reading each one matches on that
input. Run it from verif/ with the workspace venv after benchmarks/fft_wse3.sh.
"""
import json
import random
import sys
from pathlib import Path

VERIF = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(VERIF))
import test_fft  # noqa: E402
sys.path.insert(0, str(VERIF / 'benchmarks'))
from rounding_probe import INPUT_BITS  # noqa: E402

FAMILIES = ['fft1d-4', 'fft1d-8', 'fft2d', 'fft1d-8-batch', 'fft2d-batch']
PROBES = {
    'ours': VERIF / 'generated-spada' / 'fft1d-8-baseline-perf-wse3' / 'rounding_probe.json',
    'sdk': VERIF / 'generated-spada' / 'sdk-reference' / '1d-8-f32' / 'rounding_probe.json',
}


def differing_outputs(name, mode):
    run = json.loads((VERIF / 'generated-spada' / f'{name}-perf-wse3' / 'result.json').read_text())
    w, h = run['grid']
    length = len(run['input_x_bits']) // (w * h)
    inputs = [test_fft.from_bits(b) for b in run['input_x_bits']]
    vectors = {(px, py): inputs[(py * w + px) * length:(py * w + px + 1) * length]
               for py in range(h) for px in range(w)}
    memory = test_fft.initial_memory(name, vectors, random.Random(0))
    out = test_fft.interpret(name, mode, memory)
    got = [test_fft.bits(v) for py in range(h) for px in range(w) for v in out[(px, py)]['x']]
    return sum(a != b for a, b in zip(got, run['output_x_bits'])), len(got)


def probe_models():
    memory = test_fft.initial_memory(
        'fft1d-8-baseline', {(0, 0): [test_fft.from_bits(b) for b in INPUT_BITS]}, random.Random(0))
    return {mode: [test_fft.bits(v) for v in test_fft.interpret('fft1d-8-baseline', mode, memory)[0, 0]['x']]
            for mode in ('fused', 'unfused')}


def main():
    split_total = 0
    for family in FAMILIES:
        for variant in ('baseline', 'fused'):
            name = f'{family}-{variant}'
            fused, outputs = differing_outputs(name, 'fused')
            split, _ = differing_outputs(name, 'unfused')
            split_total += split
            print(f'{name:24s} outputs={outputs:5d} differ_from_one_rounding={fused:4d} '
                  f'differ_from_two_roundings={split:4d}')
    if split_total:
        raise SystemExit('simulator outputs differ from the two-rounding a + b*c reading')
    models = probe_models()
    for who, path in PROBES.items():
        if path.exists():
            got = json.loads(path.read_text())['output_x_bits']
            print(f'rounding probe {who:4s} matches_one_rounding={got == models["fused"]} '
                  f'matches_two_roundings={got == models["unfused"]}')


if __name__ == '__main__':
    main()
