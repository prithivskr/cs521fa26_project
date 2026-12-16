"""Baseline-only workload qualification for the 2x2 f32 matrix-product job.

DESIGN.md: "Before the speed experiment, qualify a larger workload on the
references alone. Select a size where computation or communication is
measurable relative to launch overhead, then freeze dimensions, fabric,
inputs, scoring and budgets before the first search."

This module runs no model and reads no agent result. It walks a fixed ladder of
local tiles (mt, kt, nt) on the fixed 2x2 PE budget, and for every rung proves,
builds, validates and measures both adapted private references through the
same ``evaluate.compare`` path the final validation uses. It then applies the
``CRITERIA`` below, which are part of this file and were fixed before any
larger-workload measurement. Fast profiles (static resources, PE imbalance)
are recorded for every validated reference; one deep diagnosis (instruction
trace and timestamp phase probe) runs on copies of the selected rung's
compatible baselines to check that the deep tools report something useful.
Deep results are diagnostics only and never enter selection.

The raw evidence stays in a fresh ``compiler/.work/`` directory. ``--write``
stores a compact, sanitized summary (no paths, IR, CSL, traces or user names)
in ``qualification_results.json``. Reference timings in that file are private
calibration data: no session tool may expose it to the cold agent.

    nix develop            # from the repository root
    cd compiler
    export LD_LIBRARY_PATH="$(dirname "$(c++ -print-file-name=libstdc++.so.6)")${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    uv run --locked --python "$PYTHON" python -B qualify.py [--write]
"""
from __future__ import annotations

import argparse
import json
import platform
import resource
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from agentic import proof, target
from agentic.evaluate import compare
from agentic.proof import ROOT, Shape, save

WORK = ROOT / '.work'
RESULTS = ROOT / 'qualification_results.json'
SMALL: Shape = (2, 3, 2)
# Ascending by multiply-adds per PE. Escalation stops at the first rung passing
# every gate (or the first rung whose references are unusable).
LADDER: tuple[Shape, ...] = (SMALL, (4, 4, 4), (6, 6, 6), (8, 8, 8), (12, 12, 12), (16, 16, 16))
REPEATS = 5  # whole-job cycle_count jitters by about 2-3%; report medians of fresh launches
PE_RAM_BYTES = 48 * 1024
ARM_SECONDS, ARM_LAUNCHES = 7200.0, 50

# Fixed before the first larger-workload measurement. A rung qualifies when its
# fastest compatible baseline ("target") passes every gate; the selected
# workload is the smallest qualifying rung above SMALL.
CRITERIA = {
    'compatible': 'at least one adapted reference proves against Matmul.valid under the frozen '
                  'proof limits, builds, and matches the spec oracle bit-for-bit (NaN payloads '
                  'excepted) on every evaluate.compare case: oracle.FINAL_CASES plus a fresh seed',
    'target': 'the compatible reference with the lowest median whole-job cycle_count',
    'evaluation_seconds_max': ARM_SECONDS / 30,  # target proof + build + one fast launch:
                                                 # at least 30 serial evaluations fit one arm
    'pe_ram_fraction_max': 0.5,     # target's largest per-PE allocated RAM: headroom for buffering
    'kernel_share_min': 0.25,       # median max-PE kernel cycles / median whole-job cycle_count
    'kernel_over_jitter_min': 10,   # median max-PE kernel cycles / (max - min) whole-job samples
    'repeats': REPEATS,
    'selection': 'smallest rung above SMALL passing every gate. If none passes the signal gates '
                 '(kernel_share_min, kernel_over_jitter_min), the largest rung passing the other '
                 'gates, flagged weak_signal. If no larger rung has a compatible reference, no '
                 'ranking workload: the most useful proved larger rung passing the resource and '
                 'cost gates is reported as non-ranking. Escalation stops at the first qualifying '
                 'rung, or after a rung with no compatible reference or whose compatible '
                 'references all fail the resource or cost gates.',
    'deep_diagnosis': 'one inst_trace and one timestamp phase probe per compatible reference at '
                      'the selected rung, on copies; never used for selection or ranking',
}
SIGNAL_GATES = ('kernel_share', 'kernel_over_jitter')


def _tag(shape: Shape) -> str:
    return 'x'.join(map(str, shape))


def _macs(shape: Shape) -> int:
    mt, kt, nt = shape
    return 2 * mt * kt * nt  # per PE: 2 SUMMA stages of an mt x kt x nt tile product


def _load(path: Path):
    return json.loads(path.read_bytes()) if path.is_file() else None


def _launches(impl: Path) -> list[dict]:
    """The interleaved fast-case timing launches of one implementation, in order.

    evaluate.compare writes them as validation-NN-fast.json (one per repeat);
    fast.json is the initial qualification launch and only a fallback when no
    timed repeats exist. ``entry['samples']`` corresponds to the timed repeats.
    """
    runs = [_load(p) for p in sorted(impl.glob('validation-*-fast.json'),
                                     key=lambda p: int(p.stem.split('-')[1]))]
    runs = [run for run in runs if run and run.get('ok') and run.get('case') == 'fast']
    if not runs:
        first = _load(impl / 'fast.json')
        runs = [first] if first and first.get('ok') and first.get('case') == 'fast' else []
    return runs


def _median(values):
    return statistics.median(values) if values else None


def measure(impl: Path, entry: dict) -> dict:
    """Compact, path-free facts about one reference at one rung."""
    record = {key: entry.get(key) for key in ('status', 'proved', 'validated', 'cycles', 'samples')}
    record['ir_sha256'] = entry.get('ir_hash')
    if entry.get('error'):
        record['error'] = _sanitize(entry['error'])[:400]
    cases = entry.get('cases') or {}
    record['cases'] = {case: value.get('status') for case, value in cases.items()}
    seconds = entry.get('seconds') or {}  # evaluate: proof, build, simulate, profile
    record['seconds'] = {key: round(value, 1) for key, value in seconds.items()
                         if isinstance(value, (int, float))}
    runs = _launches(impl)
    if runs:
        pe_max = [max(run['pe_cycles']) for run in runs if run.get('pe_cycles')]
        pe_min = [min(run['pe_cycles']) for run in runs if run.get('pe_cycles')]
        walls = [run['process']['seconds'] for run in runs if (run.get('process') or {}).get('seconds')]
        cycles = [run['cycles'] for run in runs]
        samples = entry.get('samples')
        record['fast'] = {
            'launches': len(runs),
            'samples_match_entry': None if not isinstance(samples, list) else
            sorted(samples) == sorted(cycles),
            'cycle_count': {'median': _median(cycles), 'min': min(cycles), 'max': max(cycles)},
            'pe_cycles_max': {'median': _median(pe_max), 'min': min(pe_max), 'max': max(pe_max)},
            'pe_cycles_min_median': _median(pe_min),
            'launch_wall_seconds_median': None if not walls else round(_median(walls), 1),
        }
    build = _load(impl / 'device' / 'build.json')
    if build:
        record['build_seconds'] = {key: round(value, 1) for key, value in build.get('seconds', {}).items()}
        abi = build.get('output_abi') or {}
        record['target_output_abi'] = {key: abi.get(key) for key in
                                       ('name', 'version', 'sha256', 'canonical_nan') if key in abi}
    profile = _load(impl / 'profile.json')
    if profile is not None:
        record['profile'] = profile_summary(profile)
    return record


def profile_summary(profile: dict) -> dict:
    """The static resource and imbalance fields of profile.profile that gates use."""
    memory = profile.get('memory') or {}
    return {
        'max_pe_ram_bytes': memory.get('max_allocated_bytes'),
        'limiting_pe': memory.get('limiting_pe'),
        'max_end_address': memory.get('max_end_address'),
        'by_class_max': memory.get('by_class_max'),
        'pe_cycles': profile.get('pe_cycles'),
        'lowering': profile.get('lowering'),
    }


def _sanitize(text: str) -> str:
    for private in (str(ROOT.parent), str(Path.home())):
        text = text.replace(private, '<path>')
    return text


def gates(record: dict) -> dict:
    """Evaluate CRITERIA on one rung's target reference. None = not measurable."""
    fast = record.get('fast') or {}
    cycles = (fast.get('cycle_count') or {})
    kernel = (fast.get('pe_cycles_max') or {}).get('median')
    seconds = record.get('seconds') or {}
    cost = None
    if all(key in seconds for key in ('proof', 'build')) and fast.get('launch_wall_seconds_median'):
        cost = seconds['proof'] + seconds['build'] + fast['launch_wall_seconds_median']
    ram = (record.get('profile') or {}).get('max_pe_ram_bytes')
    spread = cycles['max'] - cycles['min'] if cycles else None
    share = kernel / cycles['median'] if kernel and cycles else None
    launches = fast.get('launches') or 0
    if not kernel or spread is None or launches < 2 or fast.get('samples_match_entry') is False:
        over = None  # jitter is unmeasurable from a single launch or an inconsistent record
    else:
        over = float('inf') if spread == 0 else kernel / spread
    result = {
        'evaluation_seconds': {'value': cost, 'pass': None if cost is None
                               else cost <= CRITERIA['evaluation_seconds_max']},
        'pe_ram': {'value': ram, 'pass': None if ram is None
                   else ram <= CRITERIA['pe_ram_fraction_max'] * PE_RAM_BYTES},
        'kernel_share': {'value': None if share is None else round(share, 4),
                         'pass': None if share is None else share >= CRITERIA['kernel_share_min']},
        'kernel_over_jitter': {'value': None if over is None else
                               ('inf' if over == float('inf') else round(over, 2)),
                               'pass': None if over is None else over >= CRITERIA['kernel_over_jitter_min']},
    }
    return result


def judge(rung: dict) -> dict:
    """Pick the rung's target and evaluate the gates on it.

    Without a compatible reference there is no target, but the gates are still
    evaluated on the fastest proved reference with clean fast-case launches, so
    a non-ranking workload can be described by measurements, not guesses.
    """
    refs = rung['references']
    compatible = [label for label, record in refs.items() if record.get('validated')]
    verdict = {'compatible': compatible, 'target': None}
    if compatible:
        best = min(compatible, key=lambda label: refs[label]['cycles'])
        verdict['target'] = best
    else:
        measured = [label for label, record in refs.items() if record.get('proved') and record.get('fast')]
        verdict['reason'] = 'no compatible reference'
        if not measured:
            verdict['qualifies'] = verdict['qualifies_without_signal'] = False
            return verdict
        best = min(measured, key=lambda label: refs[label]['fast']['cycle_count']['median'])
        verdict['measured_unqualified'] = best
    verdict['gates'] = gates(refs[best])
    passed = {name: value['pass'] for name, value in verdict['gates'].items()}
    verdict['qualifies'] = bool(compatible) and all(value is True for value in passed.values())
    verdict['gates_pass'] = all(value is True for value in passed.values())
    verdict['qualifies_without_signal'] = all(value is True for name, value in passed.items()
                                              if name not in SIGNAL_GATES)
    return verdict


def select(rungs: list[dict]) -> dict:
    """Apply CRITERIA['selection'] to the measured rungs (SMALL is never selected)."""
    larger = [rung for rung in rungs if tuple(rung['shape']) != SMALL]
    ranking = [rung for rung in larger if rung['verdict']['compatible']]
    for rung in ranking:
        if rung['verdict'].get('qualifies'):
            return {'shape': rung['shape'], 'kind': 'qualified', 'target': rung['verdict']['target']}
    weak = [rung for rung in ranking if rung['verdict'].get('qualifies_without_signal')]
    if weak:
        rung = weak[-1]
        return {'shape': rung['shape'], 'kind': 'weak_signal', 'target': rung['verdict']['target']}
    # No ranking workload. Describe the most useful larger case for search anyway.
    for rung in larger:
        if rung['verdict'].get('gates_pass'):
            return {'shape': rung['shape'], 'kind': 'non_ranking', 'target': None}
    usable = [rung for rung in larger if rung['verdict'].get('qualifies_without_signal')]
    if usable:
        return {'shape': usable[-1]['shape'], 'kind': 'non_ranking', 'target': None}
    proved = [rung for rung in larger if any(record.get('proved') for record in rung['references'].values())]
    if proved:
        return {'shape': proved[-1]['shape'], 'kind': 'non_ranking', 'target': None}
    return {'shape': None, 'kind': 'none', 'target': None}


def _stop_after(rung: dict) -> bool:
    """A rung whose references cannot be used makes every larger rung no better."""
    verdict = rung['verdict']
    if verdict.get('gates_pass') and tuple(rung['shape']) != SMALL:
        return True  # first passing rung: qualified, or the non-ranking choice
    if not verdict.get('compatible'):
        return True  # unproved, unbuilt or mismatching references: larger rungs cannot do better
    # Stop only when every compatible reference fails a resource or cost gate.
    for label in verdict['compatible']:
        gates_ = gates(rung['references'][label])
        if all(gates_.get(name, {}).get('pass') is not False
               for name in ('evaluation_seconds', 'pe_ram')):
            return False
    return True


def calibrate(work: Path, ladder: tuple[Shape, ...] = LADDER, repeats: int = REPEATS,
              deep: bool = True, log=print) -> dict:
    """Run the ladder in ``work`` (a new directory below compiler/.work) and select a workload."""
    started = time.monotonic()
    lib = proof.prepare(work)
    log(f'controls at {_tag(SMALL)}: positive and negative proof controls (no SDK)')
    from agentic.controls import controls
    checked = controls(lib, work / 'controls', SMALL)
    control_record = {'tile': list(SMALL), 'ok': checked.get('ok'),
                      'controls': {name: {'expect': entry.get('expect'), 'met': entry.get('met'),
                                          'status': entry.get('status'), 'gate': entry.get('gate')}
                                   for name, entry in checked.get('controls', {}).items()}}
    if not control_record['ok']:
        result = {'criteria': CRITERIA, 'ladder': [list(s) for s in ladder], 'controls': control_record,
                  'rungs': [], 'selection': {'shape': None, 'kind': 'controls_failed', 'target': None}}
        result['frozen'] = frozen([], result['selection'], repeats)
        result['environment'] = environment(work)
        save(work / 'qualification.json', result)
        return result
    rungs = []
    for shape in ladder:
        tag = _tag(shape)
        t0 = time.monotonic()
        log(f'rung {tag}: proof-only pass in an isolated child (peak RSS)')
        proved = _probe('proof', work, shape)
        rung = {'shape': list(shape), 'global_mkn': [2 * n for n in shape], 'macs_per_pe': _macs(shape),
                'proof_probe': proved}
        if not any(entry.get('proved') for entry in proved.get('implementations', {}).values()):
            rung['references'] = {label: measure(work / tag / 'proof-probe' / label, entry)
                                  for label, entry in proved.get('implementations', {}).items()}
        else:
            log(f'rung {tag}: proving, building and validating both references ({repeats} repeats)')
            report = compare(lib, work / tag / 'qualify', shape, None, repeats)
            refs = {}
            for label, entry in report['implementations'].items():
                impl = work / tag / 'qualify' / label
                if entry.get('proved') and (impl / 'fast.json').is_file() and _load(impl / 'fast.json').get('ok'):
                    _profile(impl)
                refs[label] = measure(impl, entry)
            rung.update(cases=report.get('cases'), claim=report.get('claim'),
                        fastest_compatible=report.get('fastest_compatible'), references=refs)
            sim = [label for label, record in refs.items() if record.get('fast')]
            if sim:
                label = min(sim, key=lambda name: refs[name]['fast']['cycle_count']['median'])
                log(f'rung {tag}: one extra fast launch of {label} in an isolated child (peak RSS)')
                rung['simulation_probe'] = {'reference': label,
                                            **_probe('sim', work, shape, work / tag / 'qualify' / label)}
        rung['seconds'] = round(time.monotonic() - t0, 1)
        rung['verdict'] = judge(rung)
        rungs.append(rung)
        log(f'rung {tag}: {json.dumps(rung["verdict"])}')
        if _stop_after(rung):
            break
    selection = select(rungs)
    result = {'criteria': CRITERIA, 'ladder': [list(s) for s in ladder], 'controls': control_record,
              'rungs': rungs, 'selection': selection}
    if deep:
        probe = [rung for rung in rungs if rung['shape'] == selection['shape']]
        if probe and _deep_labels(probe[0]):
            result['deep'] = diagnose_rung(work, probe[0], log)
    result['frozen'] = frozen(rungs, selection, repeats)
    result['environment'] = environment(work)
    result['seconds'] = round(time.monotonic() - started, 1)
    save(work / 'qualification.json', result)
    return result


def _profile(impl: Path) -> None:
    """Fast profile of the first clean fast launch (static resources, PE imbalance)."""
    from agentic import profile
    fast = _load(impl / 'fast.json')
    checked = _load(impl / 'checked.json')
    save(impl / 'profile.json', profile.profile(impl / 'device', fast, checked))


def _probe(kind: str, work: Path, shape: Shape, impl: Path | None = None) -> dict:
    """Run one step in a child process so its descendants' peak RSS is attributable."""
    argv = [sys.executable, '-B', str(Path(__file__).resolve()), '--probe', kind, str(work),
            ','.join(map(str, shape))] + ([str(impl)] if impl else [])
    t0 = time.monotonic()
    done = subprocess.run(argv, cwd=ROOT, capture_output=True, text=True)
    if done.returncode:
        return {'error': _sanitize(done.stderr[-800:]), 'wall_seconds': round(time.monotonic() - t0, 1)}
    return json.loads(done.stdout.splitlines()[-1])


def probe_main(kind: str, work: Path, shape: Shape, impl: Path | None) -> dict:
    """Child side of ``_probe``. ru_maxrss of waited-for descendants is in KiB on Linux."""
    t0 = time.monotonic()
    if kind == 'proof':
        report = compare(work / 'model', work / _tag(shape) / 'proof-probe', shape, None, 1,
                         proof_only=True)
        out = {'implementations': {label: {key: entry.get(key) for key in
                                           ('status', 'proved', 'ir_hash', 'error', 'seconds')}
                                   for label, entry in report['implementations'].items()}}
        for entry in out['implementations'].values():
            if entry.get('error'):
                entry['error'] = _sanitize(entry['error'])[:400]
    else:
        result = target.simulate(impl / 'device', shape)
        out = {'ok': result['ok'], 'status': result['status'], 'cycles': result['cycles'],
               'pe_cycles_max': max(result['pe_cycles']) if result['pe_cycles'] else None}
    out['wall_seconds'] = round(time.monotonic() - t0, 1)
    out['peak_rss_mb'] = round(resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 1024, 1)
    return out


def diagnose_rung(work: Path, rung: dict, log=print) -> dict:
    """Deep diagnostics on copies of the rung's compatible references; never ranks."""
    from agentic import profile
    shape = tuple(rung['shape'])
    tag = _tag(shape)
    findings = {}
    for label in _deep_labels(rung):
        impl = work / tag / 'qualify' / label
        checked = _load(impl / 'checked.json')
        findings[label] = {}
        for question, region in deep_regions(profile.regions(checked, impl / 'device')).items():
            copy = work / 'deep' / tag / label / question
            copy.parent.mkdir(parents=True, exist_ok=True)
            # Keep runs/ so diagnose can compare its replay against the clean fast run.
            shutil.copytree(impl / 'device', copy, symlinks=True,
                            ignore=shutil.ignore_patterns('diagnose', 'profile', '.tmp'))
            launches = [0]

            def reserve() -> None:
                if launches[0] >= DEEP_LAUNCHES:
                    raise RuntimeError(f'deep probe budget of {DEEP_LAUNCHES} launches exhausted')
                launches[0] += 1
            log(f'deep {tag}/{label}: {question} on region {region}')
            t0 = time.monotonic()
            try:
                finding = profile.diagnose(copy, region, checked, shape, reserve)
            except (ValueError, RuntimeError, OSError) as exc:
                finding = {'error': _sanitize(f'{type(exc).__name__}: {exc}')[:600]}
            save(copy.parent / f'{question}.json', finding)
            findings[label][question] = {'region': region, 'launches': launches[0],
                                         'seconds': round(time.monotonic() - t0, 1),
                                         'finding': _compact(finding)}
    clean = {label: _clean_summary(work / tag / 'qualify' / label) for label in findings}
    return {'ranking': False, 'shape': rung['shape'], 'findings': findings, 'clean_runs': clean}


def _clean_summary(impl: Path) -> dict:
    """The uninstrumented fast launch each diagnostic copy is compared against."""
    fast = _load(impl / 'fast.json') or {}
    return {'cycles': fast.get('cycles'), 'ok': fast.get('ok'),
            'pe_cycles': fast.get('pe_cycles')}
    return {'ranking': False, 'shape': rung['shape'], 'findings': findings}


def _deep_labels(rung: dict) -> list[str]:
    """Compatible references, else the measured (proved, unqualified) one."""
    verdict = rung['verdict']
    measured = verdict.get('measured_unqualified')
    return verdict['compatible'] or ([measured] if measured else [])


def frozen(rungs: list[dict], selection: dict, repeats: int) -> dict:
    """What the search benchmark uses: tile, kind and the resources measured at that tile."""
    record = {'tile': selection['shape'], 'kind': selection['kind'], 'target': selection['target'],
              'grid': list(target.GRID), 'repeats': repeats,
              'speed_workload': selection['kind'] in ('qualified', 'weak_signal')}
    rung = next((rung for rung in rungs if rung['shape'] == selection['shape']), None)
    if rung is None:
        return record
    record['global_mkn'] = rung['global_mkn']
    implementations = (rung.get('proof_probe') or {}).get('implementations', {})
    proof_seconds = [entry['seconds']['proof'] for entry in implementations.values()
                     if (entry.get('seconds') or {}).get('proof') is not None]
    chosen = selection['target'] or rung['verdict'].get('measured_unqualified')
    ref = rung['references'].get(chosen, {}) if chosen else {}
    sim = rung.get('simulation_probe') or {}
    record['resources'] = {
        'proof_peak_rss_mb': (rung.get('proof_probe') or {}).get('peak_rss_mb'),
        'proof_seconds_max': max(proof_seconds) if proof_seconds else None,
        'build_seconds': ref.get('build_seconds'),
        'sim_peak_rss_mb': sim.get('peak_rss_mb'),
        'sim_wall_seconds_median': (ref.get('fast') or {}).get('launch_wall_seconds_median'),
    }
    if selection['target']:
        record['baseline_cycles'] = {'median': ref['cycles'], 'samples': ref['samples']}
    return record


DEEP_LAUNCHES = 1  # profile.diagnose reserves exactly one launch per call


def deep_regions(listing: dict) -> dict[str, str]:
    """What executed (inst_trace) and where time goes (per-task timestamp marks), whole kernel."""
    if not any(region.get('id') == 'kernel' for region in listing.get('regions', [])):
        raise ValueError('profile.regions lists no whole-kernel region')
    return {'exec': 'exec:kernel', 'time': 'time:kernel'}


DROP_KEYS = ('artifact', 'detail_artifact', 'run_dir', 'artifacts', 'evidence', 'log')


def _compact(value, depth: int = 0):
    """Drop paths and bound sizes so a finding fits the tracked summary."""
    if isinstance(value, str):
        return _sanitize(value)[:300]
    if isinstance(value, dict):
        return {key: _compact(item, depth + 1) for key, item in list(value.items())[:24]
                if key not in DROP_KEYS and 'path' not in key and 'dir' not in key}
    if isinstance(value, list):
        return [_compact(item, depth + 1) for item in value[:12]]
    return value


def environment(work: Path) -> dict:
    model = _load(work / 'model.json') or {}
    sdk = shutil.which('cslc')
    return {
        'python': platform.python_version(),
        'rocq': model.get('rocq'),
        'uv_lock_sha256': model.get('uv_lock'),
        'proof_limits': {'seconds': getattr(proof, 'PROOF_SECONDS', None),
                         'memory_bytes': getattr(proof, 'PROOF_MEMORY', None)},
        'sdk': _store_name(sdk),
        'arch': target.ARCH, 'grid': list(target.GRID), 'fabric_dims': list(target.FABRIC_DIMS),
        'fabric_offsets': list(target.FABRIC_OFFSETS), 'sim_threads': target.SIM_THREADS,
        'lowering': target.LOWERING,
    }


def _store_name(executable: str | None) -> str | None:
    """Nix store package name of an SDK tool (no hash, no user path)."""
    if executable is None:
        return None
    parts = Path(executable).resolve().parts
    return parts[3].split('-', 1)[1] if parts[1:3] == ('nix', 'store') else 'not a nix store path'


def summary(result: dict, command: list[str]) -> dict:
    """The tracked, sanitized record."""
    record = {
        'what': 'baseline-only workload qualification on the fixed 2x2 PE budget; no model, '
                'no agent result consulted; deep entries are non-ranking diagnostics',
        'command': [_sanitize(part) for part in command],
        **{key: result[key] for key in ('frozen', 'controls', 'criteria', 'ladder', 'rungs',
                                        'selection', 'environment', 'seconds') if key in result},
        **({'deep': result['deep']} if 'deep' in result else {}),
    }
    text = json.dumps(record)
    for private in (str(ROOT.parent), str(ROOT), str(Path.home()), '/home/'):
        if private in text:
            raise ValueError(f'summary would leak a private path ({private!r})')
    return record


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog='qualify.py', description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--work', type=Path, help='new directory below compiler/.work')
    parser.add_argument('--repeats', type=int, default=REPEATS,
                        help=f'fast-case samples per reference (>= 3, default {REPEATS})')
    parser.add_argument('--no-deep', action='store_true')
    parser.add_argument('--write', action='store_true', help=f'store the summary in {RESULTS.name}')
    parser.add_argument('--probe', nargs='+', help=argparse.SUPPRESS)  # internal: see _probe
    args = parser.parse_args(argv)
    if args.probe:
        kind, work, shape, *impl = args.probe
        result = probe_main(kind, Path(work), tuple(map(int, shape.split(','))),
                            Path(impl[0]) if impl else None)
        print(json.dumps(result))
        return 0
    WORK.mkdir(exist_ok=True)
    if args.work is None:
        work = Path(tempfile.mkdtemp(prefix=f'qualify-{time.strftime("%Y%m%dT%H%M%S")}-', dir=WORK))
    else:
        work = args.work.resolve()
        if not work.is_relative_to(WORK.resolve()) or work == WORK.resolve():
            parser.error(f'--work must be a new directory below {WORK}')
        work.mkdir(parents=True)
    if args.repeats < 3:
        parser.error('--repeats must be at least 3 to measure whole-job jitter')
    log = lambda message: print(f'[{time.strftime("%H:%M:%S")}] {message}', file=sys.stderr, flush=True)
    result = calibrate(work, LADDER, args.repeats, deep=not args.no_deep, log=log)
    record = summary(result, ['qualify.py', *(argv if argv is not None else sys.argv[1:])])
    if args.write:
        save(RESULTS, record)
    print(json.dumps({'selection': result['selection'], 'evidence': str(work)}, indent=2))
    return 0 if result['selection']['kind'] in ('qualified', 'weak_signal') else 1


if __name__ == '__main__':
    sys.exit(main())
