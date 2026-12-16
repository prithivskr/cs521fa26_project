"""The only paths from a proposal to a simulator and a speed claim.

``evaluate`` gates one proposal: fresh proof check, then (unless
``proof_only``) lowering, one charged simulator launch and a fast profile.
It never estimates a score or substitutes a reference.

``compare`` is the sealed final protocol, run outside any search budget on
fresh directories: every implementation (any compatible references and the
frozen challenger) is re-proved and rebuilt from IR, then timed on repeated
launches interleaved round-robin across implementations. Whole-job
``cycle_count`` jitters by a few percent for an identical binary, so a speed
claim needs non-overlapping sample ranges, matched protocols and at least
``MIN_REPEATS`` samples per implementation.

Because SpaDA lowering and ``cslc`` are trusted, the formal Rocq refinement
proof over exact reals is the sole correctness guarantee.
"""

import hashlib
import json
import re
import statistics
import subprocess
import time
from collections.abc import Callable
from pathlib import Path

from .job import CompiledJob
from .proof import Unproved, certify, digest, save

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
    return {'status': result.get('status'), 'stage': result.get('stage'),
            'simulator': [_clean(str(line), path, limit=200) for line in result.get('errors', [])[:3]]}


def recorded_proof(candidate: Path, *, outcome: dict | None = None,
                   ir_hash: str | None = None) -> str | None:
    """Recover exact tactics from an archive, evaluation or flat frozen copy.

    A submission may predate its evaluation (e.g. interrupted before launch).
    Once an outcome exists, its digest and proof.v must agree with each other
    and any archived script. Only entries without proof evidence are automatic.
    """
    if candidate.name == 'evaluation' and (candidate.parent / 'submission.json').is_file():
        candidate = candidate.parent
    nested = candidate / 'evaluation'
    directory = nested if nested.is_dir() else candidate
    if directory == nested and ((candidate / 'outcome.json').exists() or (candidate / 'proof.v').exists()):
        raise ValueError('ambiguous flat and nested proof evidence')
    if outcome is None and (directory / 'outcome.json').is_file():
        outcome = json.loads((directory / 'outcome.json').read_bytes())
    records = [] if outcome is None else [outcome]
    script = directory / 'proof.v'
    submission = candidate / 'submission.json'
    proof = None
    archived = submission.is_file()
    if archived:
        saved = json.loads(submission.read_bytes())
        records.append(saved)
        if saved.get('format') not in (None, 'agentic.submission.v1') or 'proof' in saved:
            proof = saved.get('proof')
            if not isinstance(proof, str):
                raise ValueError('missing or invalid submission proof')
    for name in ('record.json', 'qualification.json'):
        path = candidate / name
        if path.is_file():
            records.append(json.loads(path.read_bytes()))
    if ir_hash is not None and any(r.get('ir_hash', ir_hash) != ir_hash for r in records):
        raise ValueError('IR does not match the recorded hash')
    if script.is_file():
        raw = script.read_bytes()
        text = raw.decode()
        if archived and proof != text:
            raise ValueError('proof.v differs from the submitted proof')
        proof = text
    elif proof is not None and outcome is None:
        raw = proof.encode()
    else:
        if proof is not None or any('proof_sha256' in r for r in records):
            raise ValueError('missing proof.v for recorded proof')
        return None
    expected = hashlib.sha256(raw).hexdigest()
    if not records or any(r.get('proof_sha256') != expected for r in records):
        raise ValueError('proof does not match the recorded hash')
    return proof


def evaluate(lib: Path, path: Path, ir: dict, job: CompiledJob, reserve: Callable[[], None],
             *, proof: str | None = None, proof_only: bool = False, fast_profile: bool = True) -> dict:
    """Return a gate outcome, never an estimated score or a reference substitution.

    Keys: ``ir_hash``, ``proved``, ``validated``, ``cycles``, ``status``
    (``proved`` | ``measured`` | ``unproved`` | ``incorrect`` | ``build_failed``
    | ``simulation_failed`` | ``missing_cycles``),
    ``gate`` and ``error`` on failure, ``feedback`` (structured, agent-safe),
    ``seconds`` per reached gate, ``profile`` when measured.
    ``reserve`` is called immediately before the launch; its exceptions propagate.
    """
    path = Path(path).resolve()
    path.mkdir(parents=True)
    save(path / 'proposal.json', ir)
    evidence = {'ir_hash': digest(ir), 'proved': False, 'validated': False, 'cycles': None,
                'seconds': {}}
    if proof is not None:
        raw = proof.encode()
        (path / 'proof.v').write_bytes(raw)
        evidence['proof_sha256'] = hashlib.sha256(raw).hexdigest()
    seconds = evidence['seconds']

    def finish():
        save(path / 'outcome.json', evidence)
        return evidence

    started = time.monotonic()
    try:
        checked = certify(lib, path / 'proof', ir, job, proof=proof)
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
        target.build(checked, device, job.abi)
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
        result = target.simulate(device, job.abi)
    except (target.TargetError, OSError, subprocess.SubprocessError) as exc:
        seconds['simulate'] = round(time.monotonic() - started, 3)
        evidence.update(status='simulation_failed', gate='simulate', error=_clean(str(exc), path))
        return finish()
    seconds['simulate'] = round(time.monotonic() - started, 3)
    save(path / 'run.json', result)
    if not result['ok']:
        evidence.update(status='simulation_failed',
                        gate=f'target:{result.get("status")}', observation=_observation(result, path),
                        error=f'target run {result.get("status")} at stage {result.get("stage")}')
        return finish()
    build_json = device / 'build.json'
    build_mismatch = False
    if build_json.is_file():
        build = json.loads(build_json.read_bytes())
        build_mismatch = build.get('csl') != build.get('lowered_csl')
    result_mismatch = False
    if 'build' in result:
        rbuild = result['build']
        result_mismatch = (not isinstance(rbuild, dict)
                           or rbuild.get('csl') != rbuild.get('lowered_csl'))
    if build_mismatch or result_mismatch:
        evidence.update(status='simulation_failed', gate='target:csl_modified',
                        error='compiled CSL differs from lowered CSL')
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


def _protocol(device: Path, result: dict) -> dict:
    """Everything that must match for two cycle counts to be comparable."""
    build = json.loads((device / 'build.json').read_bytes())
    rbuild = result.get('build') or {}
    sim = result.get('simulator') or {}
    return {key: build.get(key) for key in ('abi', 'grid', 'arch', 'lowering', 'fabric_dims',
                                            'fabric_offsets', 'cslc', 'spada_source', 'bridge',
                                            'python', 'sdk')} | {
        'csl_unmodified': build.get('csl') == build.get('lowered_csl'),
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

    def launch(self, job: CompiledJob) -> dict | None:
        """One sealed launch; returns the result or records a failure and returns None."""
        from . import target
        try:
            observed = target.simulate(self.device, job.abi)
        except (target.TargetError, OSError, subprocess.SubprocessError) as exc:
            self.result.update(status='simulation_failed', validated=False, cycles=None,
                               error=_clean(str(exc), self.path))
            return None
        save(self.path / f'sample-{self.launches:02d}.json', observed)
        self.launches += 1
        if not observed['ok']:
            self.result.update(status='simulation_failed', validated=False, cycles=None,
                               observation=_observation(observed, self.path))
            return None
        return observed

    def check_observed(self, observed: dict) -> bool:
        """Verify protocol, unmodified CSL, ELF identity and output digest on a repeat launch."""
        rbuild = observed.get('build') or {}
        if not _valid_hash(observed.get('output_sha256')):
            self.result.update(status='missing_output', validated=False, cycles=None)
            return False
        if (rbuild.get('csl') != rbuild.get('lowered_csl')
                or rbuild.get('elf') != self.elf
                or _protocol(self.device, observed) != self.result['protocol']):
            self.result.update(status='protocol_drift', validated=False, cycles=None)
            return False
        return True


def _qualify(lib: Path, label: str, path: Path, ir: dict, job: CompiledJob,
             *, proof: str | None) -> _Entry:
    """Fresh proof, build and qualification launch outside the search budget.

    The qualification launch verifies the build and establishes
    ``output_sha256``; all ``repeats`` timed samples are collected afterwards
    in interleaved round-robin order.
    """
    result = evaluate(lib, path, ir, job, lambda: None, proof=proof, fast_profile=False)
    entry = _Entry(label, path, result)
    if not result['validated']:
        return entry
    run = json.loads((path / 'run.json').read_bytes())
    build = json.loads((entry.device / 'build.json').read_bytes())
    rbuild = run.get('build') or {}
    run_hash = run.get('output_sha256')
    if (not _valid_hash(run_hash)
            or build.get('csl') != build.get('lowered_csl')
            or rbuild.get('csl') != rbuild.get('lowered_csl')
            or (build.get('elf') is not None and rbuild.get('elf') != build.get('elf'))):
        result.update(status='invalid_protocol', validated=False, cycles=None)
        return entry
    entry.elf = rbuild.get('elf')
    result.update(status='qualified', validated=True, cycles=None, samples=[],
                  lowered_csl=build.get('lowered_csl'),
                  protocol=_protocol(entry.device, run), output_sha256=run_hash)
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


def claim(results: dict, candidate: bool, repeats: int, *, has_references: bool = True) -> dict:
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
        report['claim'] = 'no_compatible_reference' if has_references else 'verified'
        return report
    agent_protocol = agent.get('protocol')
    if (not isinstance(agent_protocol, dict) or not agent_protocol
            or any(ref.get('protocol') != agent_protocol for ref in refs.values())):
        report['claim'] = 'unmatched_protocol'
        return report
    # Replaying a reference (including a different generator with the same
    # optimized code) cannot be a speedup, even with disjoint noisy timings.
    if any(agent.get(key) and agent[key] == ref.get(key)
           for ref in refs.values() for key in ('ir_hash', 'lowered_csl')):
        report['claim'] = 'identical_reference'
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


def compare(lib: Path, directory: Path, job: CompiledJob, winner: Path | None,
            repeats: int, *, proof_only: bool = False) -> dict:
    """No search tool has access to this directory or to the reference generator.

    ``repeats`` is the number of interleaved timing samples per implementation.
    """
    if not proof_only:
        if type(repeats) is not int or repeats < 1:
            raise ValueError('repeats must be a positive integer')
    directory = Path(directory).resolve()
    directory.mkdir(parents=True)
    ref_errors = {}
    if job.has_references:
        bench = job.benchmark
        try:
            entries = bench.references_fn(directory / 'source')
            adaptation = ({label: bench.references_adaptation for label in entries}
                          if bench.references_adaptation is not None else {})
        except Unproved as exc:
            entries = {}
            adaptation = ({f'{order}-split': bench.references_adaptation for order in bench.reference_orders}
                          if bench.references_adaptation is not None else {})
            ref_errors = {
                f'{order}-split': {'status': 'reference_error', 'proved': False, 'validated': False,
                                   'cycles': None, 'gate': exc.gate, 'error': _clean(str(exc), directory),
                                   'seconds': {}}
                for order in bench.reference_orders}
    else:
        entries = {}
        adaptation = {}
    proofs = {}
    if winner is not None:
        winner = Path(winner)
        ir = json.loads((winner / 'checked.json').read_bytes())
        proofs['candidate'] = recorded_proof(winner, ir_hash=digest(ir))
        entries['candidate'] = ir
    report = {'job': job.name, 'params': job.params, 'abi': job.abi.to_dict(),
              'proof_only': proof_only, 'references': adaptation,
              'repeats': repeats, 'min_repeats': MIN_REPEATS}
    if proof_only:
        report['implementations'] = {
            **ref_errors,
            **{label: evaluate(lib, directory / label, ir, job, lambda: None,
                               proof=proofs.get(label), proof_only=True)
               for label, ir in entries.items()}}
        report['claim'] = 'proof_only'
        save(directory / 'report.json', report)
        return report
    qualified = [_qualify(lib, label, directory / label, ir, job, proof=proofs.get(label))
                 for label, ir in entries.items()]
    timed = [entry for entry in qualified if entry.result['validated']]
    # Interleave all timing launches round-robin so drift affects every implementation alike.
    for round_ in range(repeats):
        for offset in range(len(timed)):
            entry = timed[(round_ + offset) % len(timed)]
            if not entry.result['validated']:
                continue
            observed = entry.launch(job)
            if observed is None:
                continue
            if not entry.check_observed(observed):
                continue
            if _cycles(observed) is None:
                entry.result.update(status='missing_cycles', validated=False, cycles=None)
                continue
            if observed['output_sha256'] != entry.result['output_sha256']:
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
    report.update(claim(report['implementations'], winner is not None, repeats,
                        has_references=job.has_references))
    save(directory / 'report.json', report)
    return report


def prepare_seed(work: Path, job: CompiledJob, feedback: str) -> dict:
    """Measure reference schedules once before inference; never expose sealed validation data."""
    if not job.has_seed:
        raise ValueError(f'job {job.name!r} provides no editable SpaDA seed')
    from .workspace import Workspace

    bench = job.benchmark
    work = Path(work)
    directory = work / 'seed'
    outcomes = {}
    for label, ir in bench.references_fn(directory / 'source').items():
        outcome = evaluate(work / 'model', directory / label, ir, job, lambda: None,
                           fast_profile=feedback != 'cycles')
        outcomes[label] = {k: outcome.get(k) for k in
                           ('status', 'proved', 'validated', 'cycles', 'ir_hash', 'error')}
    measured = [name for name, entry in outcomes.items() if entry['status'] == 'measured']
    label = min(measured, key=lambda name: (outcomes[name]['cycles'], name), default=None)
    save(directory / 'report.json', {'implementations': outcomes, 'parent': label})
    if label is None:
        raise ValueError('no proved, measured SpaDA parent; see seed/report.json')

    # The editable generator is not trusted to match the reference IR. Check its actual
    # export against the proved IR that produced the optimized CSL and timing.
    workspace = Workspace(directory / 'workspace', work / 'api')
    revision = workspace.restore(bench.seed_snapshot_fn(label))['revision']
    if digest(workspace.check(revision, bench.seed_root)) != outcomes[label]['ir_hash']:
        raise ValueError(f'{label}: editable parent differs from the proved SpaDA kernel')
    return {'label': label, 'root': bench.seed_root, 'evaluation': directory / label,
            'snapshot': workspace.snapshot()}
