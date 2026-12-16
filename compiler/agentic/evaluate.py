"""The only paths from a proposal to a simulator and a speed claim.

``evaluate`` gates one proposal: fresh compiler-owned proof, then (unless
``proof_only``) lowering, one charged simulator launch on the ``fast`` case and
a fast profile. It never estimates a score or substitutes a reference.

``compare`` is the sealed final protocol, run outside any search budget on
fresh directories: every implementation (both private split references and the
frozen winner) is re-proved and rebuilt from IR, checked on every
``oracle.FINAL_CASES`` case plus fresh random and bit-pattern seeds, then timed
on repeated ``fast`` launches interleaved round-robin across implementations.
Whole-job ``cycle_count`` jitters by a few percent for an identical binary, so
a speed claim needs non-overlapping sample ranges, matched protocols and at
least ``MIN_REPEATS`` samples per implementation.
"""

import hashlib
import json
import re
import statistics
import time
from collections.abc import Callable
from pathlib import Path
import subprocess

from .oracle import FINAL_CASES, fresh_case, inputs
from .proof import Shape, Unproved, certify, digest, save

MIN_REPEATS = 3
_ABSOLUTE = re.compile(r'(?<![\w)\]])/(?:[\w.+@-]+/)+[\w.+@-]*')


def _artifacts(directory: Path) -> dict:
    return {str(p.relative_to(directory)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(directory.rglob('*')) if p.suffix in {'.csl', '.elf'} and p.is_file()}


def _cycles(result: dict) -> int | None:
    cycles = result.get('cycles')
    return cycles if type(cycles) is int and cycles > 0 else None


def _clean(text: str, path: Path | None = None, *, limit: int = 1500) -> str:
    if path is not None:
        text = text.replace(str(path), '<candidate>')
    return _ABSOLUTE.sub('<path>', text)[:limit]


def _observation(result: dict, path: Path | None = None) -> dict:
    """What the agent may learn from a failed launch: no paths, no inputs."""
    compare = result.get('compare') or {}
    return {'status': result.get('status'), 'stage': result.get('stage'),
            'mismatches': compare.get('mismatches'), 'kinds': compare.get('kinds'),
            'errors': compare.get('errors', [])[:3],
            'simulator': [_clean(str(line), path, limit=200) for line in result.get('errors', [])[:3]]}


def evaluate(lib: Path, path: Path, ir: dict, shape: Shape, reserve: Callable[[], None],
             *, proof_only: bool = False, fast_profile: bool = True) -> dict:
    """Return a gate outcome, never an estimated score or a reference substitution.

    Keys: ``ir_hash``, ``proved``, ``validated``, ``cycles``, ``status``
    (``proved`` | ``measured`` | ``unproved`` | ``incorrect`` | ``build_failed``
    | ``target_mismatch`` | ``simulation_failed`` | ``missing_cycles``),
    ``gate`` and ``error`` on failure, ``feedback`` (structured, agent-safe),
    ``seconds`` per reached gate, ``profile`` when measured.
    ``reserve`` is called immediately before the launch; its exceptions propagate.
    """
    path = Path(path).resolve()
    path.mkdir(parents=True)
    save(path / 'proposal.json', ir)
    evidence = {'ir_hash': digest(ir), 'proved': False, 'validated': False, 'cycles': None,
                'seconds': {}}
    seconds = evidence['seconds']

    def finish():
        save(path / 'outcome.json', evidence)
        return evidence

    started = time.monotonic()
    try:
        checked = certify(lib, path / 'proof', ir, shape)
    except Unproved as exc:
        seconds['proof'] = round(time.monotonic() - started, 3)
        evidence.update(status='incorrect' if exc.refuted else 'unproved', gate=exc.gate,
                        error=_clean(str(exc), path), feedback=exc.detail)
        return finish()
    seconds['proof'] = round(time.monotonic() - started, 3)
    evidence['proved'] = True
    save(path / 'checked.json', checked)
    if proof_only:
        evidence['status'] = 'proved'
        return finish()

    from . import target
    device = path / 'device'
    started = time.monotonic()
    try:
        target.build(checked, device, shape)
    except (target.TargetError, OSError, subprocess.SubprocessError) as exc:
        seconds['build'] = round(time.monotonic() - started, 3)
        stage = getattr(exc, 'stage', 'build')
        evidence.update(status='build_failed', gate=f'build:{stage}',
                        error=_clean(str(exc), path))
        return finish()
    seconds['build'] = round(time.monotonic() - started, 3)
    save(path / 'artifacts.json', _artifacts(device))

    reserve()
    started = time.monotonic()
    try:
        result = target.simulate(device, shape)
    except (target.TargetError, OSError, subprocess.SubprocessError) as exc:
        seconds['simulate'] = round(time.monotonic() - started, 3)
        evidence.update(status='simulation_failed', gate='simulate', error=_clean(str(exc), path))
        return finish()
    seconds['simulate'] = round(time.monotonic() - started, 3)
    save(path / 'fast.json', result)
    if not result['ok']:
        mismatch = result.get('status') in ('mismatch', 'missing_output')
        evidence.update(status='target_mismatch' if mismatch else 'simulation_failed',
                        gate=f'target:{result.get("status")}', observation=_observation(result, path),
                        error=f'target run {result.get("status")} at stage {result.get("stage")}')
        return finish()
    build_json = device / 'build.json'
    build_modified = (build_json.is_file()
                      and json.loads(build_json.read_bytes()).get('csl_modified') is not False)
    result_modified = ('build' in result
                       and (not isinstance(result['build'], dict)
                            or result['build'].get('csl_modified') is not False))
    if build_modified or result_modified:
        evidence.update(status='simulation_failed', gate='target:csl_modified',
                        error='compiled CSL was modified after lowering')
        return finish()
    if _cycles(result) is None:
        evidence.update(status='missing_cycles', gate='target:cycles',
                        error='the simulator reported no whole-job cycle count')
        return finish()
    evidence.update(status='measured', validated=True, cycles=result['cycles'])
    if fast_profile:
        from . import profile
        started = time.monotonic()
        try:
            evidence['profile'] = profile.profile(device, result, checked)
        except (ValueError, OSError, KeyError) as exc:
            # A profile is diagnostic; its failure never changes the measurement.
            evidence['profile_error'] = _clean(str(exc), path)
        seconds['profile'] = round(time.monotonic() - started, 3)
    return finish()


def _output_abi_protocol(abi) -> dict | None:
    if not isinstance(abi, dict):
        return None
    return {key: abi.get(key) for key in ('name', 'version', 'sha256', 'canonical_nan')}


def _protocol(device: Path, result: dict) -> dict:
    """Everything that must match for two cycle counts to be comparable."""
    build = json.loads((device / 'build.json').read_bytes())
    rbuild = result.get('build') or {}
    sim = result.get('simulator') or {}
    return {key: build.get(key) for key in ('shape', 'grid', 'arch', 'lowering', 'fabric_dims',
                                            'fabric_offsets', 'cslc', 'spada_source', 'bridge',
                                            'python', 'sdk', 'csl_modified')} | {
        'output_abi': _output_abi_protocol(build.get('output_abi')),
        'loader_sha256': rbuild.get('loader_sha256'),
        'simulator_threads': sim.get('threads'),
        'simulator_rand_seed': sim.get('rand_seed')}


def _valid_hash(value) -> bool:
    return isinstance(value, str) and bool(value)


class _Entry:
    def __init__(self, label: str, path: Path, result: dict):
        self.label, self.path, self.result = label, path, result
        self.device = path / 'device'
        self.launches = 0
        self.elf = None

    def launch(self, shape: Shape, case: str, *, record_case: bool = True) -> dict | None:
        """One sealed launch; returns the result or records a failure and returns None."""
        from . import target
        try:
            observed = target.simulate(self.device, shape, case=case)
        except (target.TargetError, OSError, subprocess.SubprocessError) as exc:
            self.result.update(status='simulation_failed', validated=False, cycles=None, case=case,
                               error=_clean(str(exc), self.path))
            return None
        save(self.path / f'validation-{self.launches:02d}-{case.replace(":", "-")}.json', observed)
        self.launches += 1
        if record_case:
            self.result['cases'][case] = {'ok': observed['ok'], 'status': observed['status'],
                                          'cycles': observed.get('cycles')}
        if not observed['ok']:
            mismatch = observed.get('status') in ('mismatch', 'missing_output')
            self.result.update(status='target_mismatch' if mismatch else 'simulation_failed',
                               validated=False, cycles=None, case=case,
                               observation=_observation(observed, self.path))
            return None
        return observed

    def check_observed(self, observed: dict, case: str) -> bool:
        """Verify protocol, unmodified CSL, ELF identity and output digest on a repeat/sealed launch."""
        rbuild = observed.get('build') or {}
        if not _valid_hash(observed.get('output_sha256')):
            self.result.update(status='missing_output', validated=False, cycles=None, case=case)
            return False
        if (rbuild.get('csl_modified') is not False
                or rbuild.get('elf') != self.elf
                or _protocol(self.device, observed) != self.result['protocol']):
            self.result.update(status='protocol_drift', validated=False, cycles=None, case=case)
            return False
        return True


def _qualify(lib: Path, label: str, path: Path, ir: dict, shape: Shape,
             cases: tuple[str, ...]) -> _Entry:
    """Fresh proof, build, fast launch and every sealed case, outside the search budget.

    The qualification ``fast`` launch verifies the build and establishes
    ``output_sha256['fast']``; all ``repeats`` timed samples are collected
    afterwards in interleaved round-robin order.
    """
    result = evaluate(lib, path, ir, shape, lambda: None, fast_profile=False)
    entry = _Entry(label, path, result)
    if not result['validated']:
        return entry
    fast = json.loads((path / 'fast.json').read_bytes())
    build = json.loads((entry.device / 'build.json').read_bytes())
    rbuild = fast.get('build') or {}
    fast_hash = fast.get('output_sha256')
    if (not _valid_hash(fast_hash) or build.get('csl_modified') is not False
            or rbuild.get('csl_modified') is not False
            or not isinstance(build.get('output_abi'), dict)
            or (build.get('elf') is not None and rbuild.get('elf') != build.get('elf'))):
        result.update(status='invalid_protocol', validated=False, cycles=None)
        return entry
    entry.elf = rbuild.get('elf')
    result.update(validated=False, cycles=None, samples=[], cases={'fast': {
        'ok': True, 'status': 'ok', 'cycles': fast['cycles']}},
        protocol=_protocol(entry.device, fast), output_sha256={'fast': fast_hash})
    for case in cases:
        if case == 'fast':
            continue
        observed = entry.launch(shape, case, record_case=True)
        if observed is None or not entry.check_observed(observed, case):
            return entry
        result['output_sha256'][case] = observed['output_sha256']
    result.update(status='qualified', validated=True)
    return entry


def _summarize(result: dict) -> None:
    samples = result['samples']
    result['cycles'] = statistics.median(samples)
    result['spread'] = {'min': min(samples), 'max': max(samples),
                        'relative': round((max(samples) - min(samples)) / min(samples), 5)}


def _valid_samples(entry: dict) -> bool:
    samples = entry.get('samples')
    return (isinstance(samples, list) and bool(samples)
            and all(type(x) is int and x > 0 for x in samples)
            and type(entry.get('cycles')) in (int, float) and entry['cycles'] > 0)


def claim(results: dict, candidate: bool, repeats: int) -> dict:
    """The only speed conclusions drawn from qualified, matched measurements."""
    refs = {k: v for k, v in results.items()
            if k != 'candidate' and v.get('validated') is True and _valid_samples(v)}
    report = {}
    if refs:
        report['fastest_compatible'] = min(refs, key=lambda name: (refs[name]['cycles'], name))
    if not candidate:
        report['claim'] = 'no_candidate'
        return report
    agent = results['candidate']
    if not agent.get('validated') or not _valid_samples(agent):
        report['claim'] = 'candidate_unqualified'
        return report
    if not refs:
        report['claim'] = 'no_compatible_reference'
        return report
    agent_protocol = agent.get('protocol')
    if (not isinstance(agent_protocol, dict) or not agent_protocol
            or any(ref.get('protocol') != agent_protocol for ref in refs.values())):
        report['claim'] = 'unmatched_protocol'
        return report
    base = refs[report['fastest_compatible']]
    report['median_speedup'] = base['cycles'] / agent['cycles']
    if (repeats < MIN_REPEATS or len(agent['samples']) < MIN_REPEATS
            or any(len(ref['samples']) < MIN_REPEATS for ref in refs.values())):
        report['claim'] = 'insufficient_samples'
        return report
    # Non-overlapping ranges against every compatible reference.
    report['clear_win'] = all(max(agent['samples']) < min(ref['samples']) for ref in refs.values())
    if report['clear_win']:
        report['claim'] = 'win'
    elif any(min(agent['samples']) > max(ref['samples']) for ref in refs.values()):
        report['claim'] = 'loss'
    else:
        report['claim'] = 'tie'
    return report


def sealed_cases() -> tuple[str, ...]:
    """Every named final case plus freshly drawn random and bit-pattern seeds."""
    return (*FINAL_CASES, fresh_case('random'), fresh_case('bits'))


def compare(lib: Path, directory: Path, shape: Shape, winner: Path | None,
            repeats: int, *, proof_only: bool = False, cases: tuple[str, ...] | None = None) -> dict:
    """No search tool has access to this directory or to the reference generator.

    ``repeats`` is the number of interleaved ``fast`` timing samples per
    implementation. ``cases`` (default: a fresh ``sealed_cases()``) lets every
    arm of one workload be validated on the same sealed inputs; it must include
    all of ``FINAL_CASES``.
    """
    from .references import ADAPTATION, ORDERS, references
    if not proof_only:
        if type(repeats) is not int or repeats < 1:
            raise ValueError('repeats must be a positive integer')
        cases = sealed_cases() if cases is None else tuple(cases)
        if not set(FINAL_CASES) <= set(cases) or len(set(cases)) != len(cases):
            raise ValueError('sealed validation needs every FINAL_CASES entry, each case once')
        for case in cases:
            inputs(shape, case)  # ValueError for an unknown case name
    directory = Path(directory).resolve()
    directory.mkdir(parents=True)
    ref_errors = {}
    try:
        entries = references(directory / 'source', shape)
        adaptation = {label: ADAPTATION for label in entries}
    except Unproved as exc:
        entries = {}
        adaptation = {f'{order}-split': ADAPTATION for order in ORDERS}
        ref_errors = {
            f'{order}-split': {'status': 'reference_error', 'proved': False, 'validated': False,
                               'cycles': None, 'gate': exc.gate, 'error': _clean(str(exc), directory),
                               'seconds': {}}
            for order in ORDERS}
    if winner is not None:
        entries['candidate'] = json.loads((Path(winner) / 'checked.json').read_bytes())
    report = {'tile': list(shape), 'proof_only': proof_only, 'references': adaptation,
              'repeats': repeats, 'min_repeats': MIN_REPEATS}
    if proof_only:
        report['cases'] = []
        report['implementations'] = {
            **ref_errors,
            **{label: evaluate(lib, directory / label, ir, shape, lambda: None, proof_only=True)
               for label, ir in entries.items()}}
        report['claim'] = 'proof_only'
        save(directory / 'report.json', report)
        return report
    report['cases'] = list(cases)
    qualified = [_qualify(lib, label, directory / label, ir, shape, cases)
                 for label, ir in entries.items()]
    timed = [entry for entry in qualified if entry.result['validated']]
    # Interleave all timing launches round-robin so drift affects every implementation alike.
    for round_ in range(repeats):
        for offset in range(len(timed)):
            entry = timed[(round_ + offset) % len(timed)]
            if not entry.result['validated']:
                continue
            observed = entry.launch(shape, 'fast', record_case=False)
            if observed is None:
                continue
            if not entry.check_observed(observed, 'fast'):
                continue
            if _cycles(observed) is None:
                entry.result.update(status='missing_cycles', validated=False, cycles=None)
                continue
            if observed['output_sha256'] != entry.result['output_sha256']['fast']:
                entry.result.update(status='nondeterministic_output', validated=False, cycles=None)
                continue
            entry.result['samples'].append(observed['cycles'])
    for entry in qualified:
        if entry.result['validated']:
            _summarize(entry.result)
        else:
            entry.result['cycles'] = None
        save(entry.path / 'qualification.json', entry.result)
    report['implementations'] = {**ref_errors, **{entry.label: entry.result for entry in qualified}}
    report.update(claim(report['implementations'], winner is not None, repeats))
    save(directory / 'report.json', report)
    return report
