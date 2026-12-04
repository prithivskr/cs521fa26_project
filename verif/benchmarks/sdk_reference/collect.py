#!/usr/bin/env python3
"""Gather SDK fft-1d-2d reference runs into results.json and compare them with
our generated Baseline/Fused kernels (benchmarks/fft_wse3_results.json).

usage: collect.py WORK_DIR OUR_RESULTS_JSON OUT_JSON
"""
import json
import math
import sys
from pathlib import Path

# max |error| / max |reference| accepted as correct, by precision.
REL_TOL = {'float32': 1e-6, 'float16': 1e-2}

# SDK config -> (our family or None, comparison note)
OURS = {
    '1d-4-f32': ('fft1d-4', 'same problem and precision (N=4 complex f32, 1 PE); '
                 'inputs differ (SDK: real uniform[0,1); ours: complex uniform[-1,1))'),
    '1d-8-f32': ('fft1d-8', 'same problem and precision (N=8 complex f32, 1 PE); '
                 'inputs differ (SDK: real uniform[0,1); ours: complex uniform[-1,1))'),
    '2d-4-f16': ('fft2d', 'SDK 2D supports only f16 (layout.csl asserts FP == 1 for DIM == 2); '
                 'ours is f32. Same 4x4 problem on a 4x1 PE row with a fabric transpose'),
    '1d-4-f16': (None, 'precision context: the 1d-4-f32 kernel at f16, to size the f16-vs-f32 '
                 'effect behind the 2d-4-f16 caveat'),
    '1d-8-f16': (None, 'precision context: the 1d-8-f32 kernel at f16, to size the f16-vs-f32 '
                 'effect behind the 2d-4-f16 caveat'),
    '2d-16-f16': (None, 'scale context only: one 16x16 f16 2D FFT on a 16x1 PE row; '
                  'no counterpart of ours'),
    '2d-128-f16': (None, 'scale context only: one 128x128 f16 2D FFT on a 128x1 row. Our 128-PE '
                   'runs solve different problems (fft1d-8-batch: 128 independent N=8 f32 FFTs; '
                   'fft2d-batch: 32 independent 4x4 f32 2D FFTs), so cycles are not comparable '
                   'one-to-one'),
}

# Profile tags (instrument.py).
SEGMENT = {  # (previous tag, next tag) -> category of the code between the two marks
    (11, 1): 'fft_call_and_stage_setup',
    (1, 2): 'twiddle_loop', (2, 3): 'even_odd_addsub', (3, 4): 'xaux_copy',
    (4, 1): 'reshape', (4, 5): 'reshape', (3, 1): 'stage_loop_exit', (3, 5): 'stage_loop_exit',
    (5, 13): 'fft_return_and_exit', (5, 12): 'transpose_fabric', (12, 12): 'transpose_fabric',
    (12, 1): 'transpose_local_copy_and_fft_call',
}


def dsd_model(n):
    """DSD operations and elements (tensor_type values) per fft.csl::fft(N) call."""
    stages = int(math.log2(n))
    return {
        'twiddle_loop': dict(dsd_ops=3 * (n - 1), elements=2 * n * stages,
                             what='per butterfly group: @fmul + 2x @fmac on stride/subproblem-long DSDs'),
        'even_odd_addsub': dict(dsd_ops=2 * stages, elements=2 * n * stages,
                                what='@fsub + @fadd over the N-long halves'),
        'xaux_copy': dict(dsd_ops=stages - 1, elements=n * (stages - 1),
                          what='@fmov Xaux <- X_odd (every stage but the last)'),
        'reshape': dict(dsd_ops=2 * n - 4, elements=2 * n * (stages - 1),
                        what='4 reshape() calls per stage, one @fmov of `subproblems` values per group'),
    }


def breakdown(pe, total):
    """Mark-cost-corrected cycles per category for one PE's tagged marks.

    Every interval between two marks contains the tail of one mark and the
    head of the next, i.e. one whole mark, so it is reduced by the calibrated
    cost of two back-to-back marks. The window edges (start -> first mark,
    last mark -> stop) together also contain one whole mark.
    """
    marks = pe['marks']
    tags = [t for t, _ in marks]
    calib = marks[tags.index(11)][1] - marks[tags.index(10)][1]
    cats = {'timestamp_entry_and_stop': marks[0][1] + (total - marks[-1][1]) - calib}
    for (prev_tag, prev_t), (tag, t) in zip(marks, marks[1:]):
        if (prev_tag, tag) != (10, 11):
            key = SEGMENT[(prev_tag, tag)]
            cats[key] = cats.get(key, 0) + (t - prev_t - calib)
    return calib, len(marks), cats


def profile_summary(result, clean):
    pes = result['prof_marks']
    cycles = [c for row in result['pe_cycles'] for c in row]
    worst = max(range(len(pes)), key=lambda i: cycles[i])
    calib, nmarks, cats = breakdown(pes[worst], cycles[worst])
    est = sum(cats.values())
    n = result['Nz']
    calls = 2 if result['DIM'] == 2 else 1
    model = dsd_model(n)
    categories = {}
    for key, cyc in cats.items():
        entry = dict(cycles=cyc, share=round(cyc / est, 4))
        if key in model:
            ops = model[key]['dsd_ops'] * calls
            entry.update(dsd_ops=ops, elements=model[key]['elements'] * calls,
                         cycles_per_dsd_op=round(cyc / ops, 1) if ops else None,
                         ops=model[key]['what'])
        categories[key] = entry
    total_ops = sum(m['dsd_ops'] for m in model.values()) * calls
    total_elems = sum(m['elements'] for m in model.values()) * calls
    return dict(
        pe=dict(px=pes[worst]['px'], py=pes[worst]['py']),
        profiled_max_cycles=result['max_pe_cycles'], marks=nmarks, mark_cost_cycles=calib,
        corrected_total_cycles=est, clean_max_cycles=clean,
        fft_calls_per_pe=calls, dsd_ops_per_pe=total_ops, dsd_elements_per_pe=total_elems,
        categories=dict(sorted(categories.items(), key=lambda kv: -kv[1]['cycles'])),
        method=('tagged TSC marks in a separate --profile build; each interval minus one '
                'calibrated mark cost (back-to-back marks); worst-cycle PE shown'),
    )


def assertion_text(log):
    """The numpy AssertionError report from a run log, verbatim (None if absent)."""
    if not log.is_file():
        return None
    lines = log.read_text().splitlines()
    for i, line in enumerate(lines):
        if line.startswith('AssertionError'):
            return '\n'.join(lines[i:i + 12])
    return '\n'.join(lines[-12:])


def vendor_check(d):
    log = d / 'run_vendor.log'
    passed = log.is_file() and 'SUCCESS!' in log.read_text()
    return dict(passed=passed, error=None if passed else assertion_text(log))


def main():
    work, ours_path, out = map(Path, sys.argv[1:4])
    ours = json.loads(ours_path.read_text())['families']
    configs, profiles = {}, {}
    for d in sorted(p for p in work.iterdir() if (p / 'result.json').is_file()):
        r = json.loads((d / 'result.json').read_text())
        if d.name.endswith('-prof'):
            profiles[d.name[:-5]] = r
            continue
        timing = dict(line.split('=') for line in (d / 'timing.txt').read_text().split())
        entry = dict(
            DIM=r['DIM'], Nz=r['Nz'], FP=r['FP'], precision=r['precision'], grid=r['grid'],
            pes=r['pes'], min_pe_cycles=r['min_pe_cycles'], max_pe_cycles=r['max_pe_cycles'],
            mean_pe_cycles=r['mean_pe_cycles'], pe_cycles=r['pe_cycles'],
            max_abs_err=r['max_abs_err'], max_rel_err=r['max_rel_err'],
            max_abs_ref=r['max_abs_ref'],
            correct=bool(r['sdk_check_passed']) and vendor_check(d)['passed']
            and math.isfinite(r['max_abs_err']) and r['max_rel_err'] <= REL_TOL[r['precision']],
            rel_tol=REL_TOL[r['precision']],
            sdk_check=r['sdk_check'], sdk_check_passed=bool(r['sdk_check_passed']),
            sdk_error=None if r['sdk_check_passed'] else assertion_text(d / 'run_timed.log'),
            vendor_run_py=vendor_check(d),
            commands=(d / 'commands.txt').read_text().splitlines(),
            seconds={k: int(v) for k, v in timing.items()},
            work_dir=str(d),
        )
        fam, caveat = OURS[d.name]
        if fam:
            o = ours[fam]
            entry['ours'] = dict(
                family=fam, baseline_max_cycles=o['baseline_max_cycles'],
                fused_max_cycles=o['fused_max_cycles'],
                baseline_mean_cycles=o['baseline_mean_cycles'], fused_mean_cycles=o['fused_mean_cycles'],
                baseline_max_abs_err=o['baseline_max_abs_err'], fused_max_abs_err=o['fused_max_abs_err'],
                sdk_over_baseline=round(r['max_pe_cycles'] / o['baseline_max_cycles'], 3),
                sdk_over_fused=round(r['max_pe_cycles'] / o['fused_max_cycles'], 3))
        entry['comparison_note'] = caveat
        configs[d.name] = entry
    for name, r in profiles.items():
        if name in configs:
            configs[name]['profile'] = profile_summary(r, configs[name]['max_pe_cycles'])
            configs[name]['profile']['commands'] = (work / f'{name}-prof' / 'commands.txt').read_text().splitlines()
    for d in sorted(work.glob('*-pristine')):
        name = d.name[:-len('-pristine')]
        if name in configs:
            configs[name]['pristine_vendor_run_py'] = dict(
                vendor_check(d), commands=(d / 'commands.txt').read_text().splitlines(),
                note='uninstrumented copy of the SDK example, vendor run.py unchanged')
    doc = dict(
        source='sdk-examples/benchmarks/fft-1d-2d (copied, never modified)',
        sdk='Cerebras SDK 2.10.1, cslc --arch=wse3, SdkRuntime simulator',
        timing=('per-PE TSC: enable_tsc + get_timestamp(__benchmark_start) on entry to the launched '
                'f_fft (2D: first entry only), get_timestamp(__benchmark_stop) + disable_tsc right '
                'before @activate(EXIT) (2D: second f_fft after the transpose); 3 x u16 per PE read '
                'with MEMCPY_16BIT, cycles = stop - start mod 2^48 (as benchmarks/run_fft.py)'),
        error=('max |device - np.fft(float64 of the exact device inputs)|; max_rel_err divides by '
               'max |reference|'),
        configs=configs,
    )
    out.write_text(json.dumps(doc, indent=2) + '\n')
    for name, c in configs.items():
        o = c.get('ours', {})
        print(f"{name:12s} PEs={c['pes']:4d} {c['precision']:8s} sdk_max={c['max_pe_cycles']:6d} "
              f"baseline={o.get('baseline_max_cycles', '-')!s:>4s} fused={o.get('fused_max_cycles', '-')!s:>4s} "
              f"err={c['max_abs_err']:.3g} correct={c['correct']}")


if __name__ == '__main__':
    main()
