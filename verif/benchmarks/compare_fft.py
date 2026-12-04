"""Compare completed FFT simulator runs using only the Python standard library."""
import hashlib
import json
from pathlib import Path
import re
import sys

FAMILIES = ['fft1d-4', 'fft1d-8', 'fft2d', 'fft1d-8-batch', 'fft2d-batch']
STORE = re.compile(r'^\s*(\w+)\[\d+\] = (.*);\s*$')
COPY = re.compile(r'^\(?\w+\[\d+\]\)?$')


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def csl_counts(directory):
    """Per code file: scalar assignment statements by destination array, and copies."""
    files = {}
    for path in sorted(directory.glob('code_*.csl')):
        stores, copies = {}, 0
        for line in path.read_text().splitlines():
            match = STORE.match(line)
            if match:
                stores[match.group(1)] = stores.get(match.group(1), 0) + 1
                copies += bool(COPY.match(match.group(2)))
        files[path.name] = dict(statements=sum(stores.values()), stores=stores,
                                copies=copies, arithmetic=sum(stores.values()) - copies)
    return files


def main():
    if len(sys.argv) != 3:
        raise SystemExit('Usage: compare_fft.py GENERATED_SPADA_DIR OUTPUT_JSON')
    gen, output = Path(sys.argv[1]), Path(sys.argv[2])
    report, failures = dict(families={}, determinism={}), []
    for family in FAMILIES:
        runs, counts, provenance = {}, {}, {}
        for variant in ['baseline', 'fused']:
            directory = gen / f'{family}-{variant}-perf-wse3'
            runs[variant] = json.loads((directory / 'result.json').read_text())
            counts[variant] = csl_counts(directory)
            ast = gen / f'{family}-{variant}.json'
            provenance[variant] = dict(
                ast_sha256=sha256(ast) if ast.exists() else None,
                csl_sha256={p.name: sha256(p) for p in sorted(directory.glob('*.csl'))})
            if not runs[variant]['correct']:
                failures.append(f'{family}-{variant}: incorrect')
            rerun = directory / 'result_rerun.json'
            if rerun.exists():
                again = json.loads(rerun.read_text())
                same = (again['pe_cycles'] == runs[variant]['pe_cycles'] and
                        again['output_x_bits'] == runs[variant]['output_x_bits'])
                report['determinism'][f'{family}-{variant}'] = dict(
                    identical_cycles_and_bits=same,
                    max_pe_cycles=[runs[variant]['max_pe_cycles'], again['max_pe_cycles']],
                    sim_wall_seconds=[runs[variant]['sim_wall_seconds'], again['sim_wall_seconds']])
                if not same:
                    failures.append(f'{family}-{variant}: rerun differs')
        base, fused = runs['baseline'], runs['fused']
        if (base['input_x_bits'] != fused['input_x_bits'] or
                base['twiddle_bits'] != fused['twiddle_bits']):
            failures.append(f'{family}: baseline and fused inputs differ')
        if base['output_x_bits'] != fused['output_x_bits']:
            failures.append(f'{family}: baseline and fused outputs differ')
        a, b = base['max_pe_cycles'], fused['max_pe_cycles']

        def per_pe(variant, key):
            return max(f['stores'].get(key, 0) for f in counts[variant].values())
        removed = sum(per_pe('baseline', k) - per_pe('fused', k) for k in ['x', 'xaux'])
        report['families'][family] = dict(
            pes=base['pes'], grid=base['grid'],
            baseline_max_cycles=a, fused_max_cycles=b,
            baseline_min_cycles=base['min_pe_cycles'], fused_min_cycles=fused['min_pe_cycles'],
            baseline_mean_cycles=base['mean_pe_cycles'], fused_mean_cycles=fused['mean_pe_cycles'],
            ratio_baseline_over_fused=a / b if b else None,
            cycle_delta=a - b,
            removed_x_xaux_stores_per_pe=removed,
            cycles_per_removed_store=(a - b) / removed if removed else None,
            baseline_max_abs_err=base['max_abs_err'], fused_max_abs_err=fused['max_abs_err'],
            twiddles_preserved=base['twiddles_preserved'] and fused['twiddles_preserved'],
            output_bits_identical=base['output_x_bits'] == fused['output_x_bits'],
            sim_wall_seconds=dict(baseline=base['sim_wall_seconds'],
                                  fused=fused['sim_wall_seconds']),
            baseline_pe_cycles=base['pe_cycles'], fused_pe_cycles=fused['pe_cycles'],
            csl_counts=counts, provenance=provenance)
    report['method'] = (
        'one sample = one launch on a fresh SdkRuntime of the compiled kernel; cycles are '
        'per-PE __benchmark_stop - __benchmark_start timestamp deltas; baseline then fused '
        'per family; same seed so inputs are bit-identical across variants')
    report['failures'] = failures
    output.write_text(json.dumps(report, indent=2) + '\n')
    header = (f"{'family':<14}{'PEs':>5}{'base max':>10}{'fused max':>10}{'ratio':>8}"
              f"{'delta':>7}{'rm st':>7}{'cyc/st':>8}{'max err':>11}  bits")
    print(header)
    for family, r in report['families'].items():
        err = max(r['baseline_max_abs_err'], r['fused_max_abs_err'])
        per = r['cycles_per_removed_store']
        print(f"{family:<14}{r['pes']:>5}{r['baseline_max_cycles']:>10}{r['fused_max_cycles']:>10}"
              f"{r['ratio_baseline_over_fused']:>8.4f}{r['cycle_delta']:>7}"
              f"{r['removed_x_xaux_stores_per_pe']:>7}{per if per is None else round(per, 3):>8}"
              f"{err:>11.3e}  {'yes' if r['output_bits_identical'] else 'no'}")
    for kernel, d in report['determinism'].items():
        print(f'determinism {kernel}: identical={d["identical_cycles_and_bits"]} '
              f'cycles={d["max_pe_cycles"]}')
    print(f'Wrote {output}')
    if failures:
        raise SystemExit('Failures: ' + '; '.join(failures))


if __name__ == '__main__':
    main()
