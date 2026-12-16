"""Command line for the Rocq-verified SpaDA compiler for Cerebras WSE-3 (see DESIGN.md).

Generic compiler commands (``compile``, ``public``, ``search``, ``replay``,
``diagnose``, ``validate``) operate on any standalone Rocq ``JobSpec.JOB_SPEC``
(``--spec``) or built-in job plugin (``--job``).

Plugin experiment commands (``controls``, ``calibrate``, ``scale``) require a
job plugin with ``BenchmarkSpec`` hooks (proof controls and/or reference
baselines).

Every staging command creates a fresh directory under ``compiler/.work/`` and
writes ``manifest.json`` there. Model credentials stay inside the inference
client: nothing here reads, prints or records them.

Exit status: 0 = command completed and its gate passed, 1 = completed but the
gate failed (or a run error was recorded), 2 = invalid usage or environment,
130 = interrupted by SIGINT/SIGTERM (partial evidence kept, no claim).
"""

import argparse
import asyncio
import hashlib
import json
import os
import platform
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from .job import CompiledJob, GridABI, prepare_rocq_spec
from .jobs import (
    BUILTIN_JOBS,
    DEFAULT_TILE,
    Shape,
    describe_job,
    manual_proof_fixture,
    parse_tile,
    resolve_builtin,
)
from .proof import ROOT, digest, save

WORK = ROOT / '.work'
DEFAULT_MODEL = '@cf/zai-org/glm-5.3'
STRATEGIES = ('serial', 'independent', 'shared')
FEEDBACK = ('cycles', 'fast', 'deep')
# Long-pilot limits per strategy arm (DESIGN.md "Search experiment"). Arms may use less.
MAX_TOKENS, MAX_LAUNCHES, MAX_SECONDS = 500_000, 50, 7200.0
# Generous bounds for standalone `compile` jobs (user-controlled).
COMPILE_MAX_TOKENS, COMPILE_MAX_LAUNCHES, COMPILE_MAX_SECONDS = 50_000_000, 1_000, 86_400.0
SPEC_COMMANDS = ('public', 'replay', 'diagnose', 'validate', 'search', 'compile')
INHERIT_JOB = ('replay', 'diagnose', 'validate')
SOURCES = ('JobSpec.v', 'agentic/**/*.py', 'run', 'pyproject.toml', 'uv.lock')


class Usage(Exception):
    """Invalid arguments or environment; exit status 2."""


# ---------------------------------------------------------------------------
# Small helpers


def _tile_arg(text: str) -> Shape:
    try:
        return parse_tile(text)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from None


def _bounded(kind, low, high):
    def parse(text: str):
        try:
            value = kind(text)
        except ValueError:
            raise argparse.ArgumentTypeError(f'expected a number in [{low}, {high}]') from None
        if not low <= value <= high:
            raise argparse.ArgumentTypeError(f'expected a number in [{low}, {high}]')
        return value
    return parse


def _env_default(name: str, kind, low, high, fallback):
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return fallback
    try:
        value = kind(raw.strip())
    except ValueError:
        return fallback
    return value if low <= value <= high else fallback


def _stage(label: str, requested: Path | None) -> Path:
    """A new, empty directory below compiler/.work/."""
    WORK.mkdir(exist_ok=True)
    if requested is None:
        stamp = time.strftime('%Y%m%dT%H%M%S')
        return Path(tempfile.mkdtemp(prefix=f'{label}-{stamp}-', dir=WORK))
    path = requested.resolve()
    if not path.is_relative_to(WORK.resolve()) or path == WORK.resolve():
        raise Usage(f'--work must name a new directory below {WORK}')
    try:
        path.mkdir(parents=True)
    except FileExistsError:
        raise Usage(f'{path} already exists; staging directories are never reused') from None
    return path


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _source_key(path: Path) -> str:
    resolved = path.resolve()
    root = ROOT.resolve()
    return str(resolved.relative_to(root)) if resolved.is_relative_to(root) else str(resolved)


def _provenance(extra_files: tuple[Path, ...] = ()) -> dict:
    files = sorted(
        {p.resolve() for pattern in SOURCES for p in ROOT.glob(pattern) if p.is_file()}
        | {p.resolve() for p in extra_files if p.is_file()}
    )
    record = {
        'python': platform.python_version(),
        'sources': {_source_key(p): _sha256(p) for p in files},
    }
    try:
        head = subprocess.run(['git', '-C', str(ROOT.parent), 'rev-parse', 'HEAD'],
                              capture_output=True, text=True, timeout=20, check=True)
        dirty = subprocess.run(['git', '-C', str(ROOT.parent), 'status', '--porcelain', '--',
                                'compiler', 'verif', 'flake.nix', 'flake.lock', 'nix'],
                               capture_output=True, text=True, timeout=20, check=True)
        record['git'] = {'head': head.stdout.strip(), 'dirty': bool(dirty.stdout.strip())}
    except (OSError, subprocess.SubprocessError):
        record['git'] = None
    return record


class Manifest:
    """Evidence index for one staged command; rewritten after every step."""

    def __init__(self, work: Path, command: str, argv: list[str], **settings):
        self.path = work / 'manifest.json'
        self.data = {'command': command, 'argv': argv, 'work': str(work),
                     'started': time.strftime('%Y-%m-%dT%H:%M:%S%z'),
                     'settings': settings, 'provenance': _provenance(), 'steps': {}}
        self.write()

    def record_job_sources(self, job: CompiledJob) -> None:
        sources = self.data['provenance']['sources']
        for path in job.source_files:
            if path.is_file():
                sources[_source_key(path)] = _sha256(path)
        self.write()

    def step(self, name: str, value) -> None:
        self.data['steps'][name] = value
        self.write()

    def finish(self, verdict: str, ok: bool) -> None:
        self.data.update(verdict=verdict, ok=ok, finished=time.strftime('%Y-%m-%dT%H:%M:%S%z'))
        self.write()

    def write(self) -> None:
        save(self.path, self.data)


def _source_settings(source: Path) -> dict:
    for directory in (source, *source.parents):
        manifest = directory / 'manifest.json'
        if manifest.is_file():
            settings = json.loads(manifest.read_text()).get('settings', {})
            if any(key in settings for key in ('spec', 'tile', 'job')):
                return settings
    return {}


def _resolve_job_args(
    args, *, source: Path | None = None
) -> tuple[Path | None, str, str, Shape | None]:
    """Resolve ``(spec_file, spec_module, builtin_name, tile)`` from CLI args or source manifest."""
    pos_spec = getattr(args, 'spec_file', None)
    flag_spec = getattr(args, 'spec', None)
    if pos_spec is not None and flag_spec is not None:
        raise Usage('pass either positional SPEC.v or --spec, not both')
    spec = flag_spec or pos_spec
    spec_module = getattr(args, 'spec_module', None)
    job_name = getattr(args, 'job', None)
    tile = getattr(args, 'tile', None)
    if spec is not None and tile is not None:
        raise Usage('--tile cannot be combined with --spec')
    if spec is not None:
        return spec.resolve(), spec_module or 'Spec', BUILTIN_JOBS[0], None
    if tile is not None or job_name is not None:
        return None, 'Spec', job_name or BUILTIN_JOBS[0], tile or DEFAULT_TILE
    if source is not None:
        inherited = _source_settings(source)
        if inherited.get('spec'):
            return (Path(inherited['spec']).resolve(),
                    spec_module or inherited.get('spec_module') or 'Spec',
                    BUILTIN_JOBS[0], None)
        if inherited.get('tile') or inherited.get('job'):
            inherited_tile = tuple(inherited['tile']) if inherited.get('tile') else DEFAULT_TILE
            return None, 'Spec', inherited.get('job') or BUILTIN_JOBS[0], inherited_tile
    return None, 'Spec', BUILTIN_JOBS[0], DEFAULT_TILE


def _job_settings(spec: Path | None, spec_module: str, job_name: str, tile: Shape | None) -> dict:
    if spec is not None:
        return {'spec': str(spec), 'spec_module': spec_module}
    return {'job': job_name, 'tile': list(tile) if tile is not None else list(DEFAULT_TILE)}


def _prepare(work: Path, job: CompiledJob, manifest: Manifest) -> Path:
    from .proof import prepare
    manifest.record_job_sources(job)
    started = time.monotonic()
    lib = prepare(work, job)
    manifest.step('model', {'lib': str(lib), 'job': job.name, 'abi': job.abi.to_dict(),
                            'model_json_sha256': _sha256(work / 'model.json'),
                            'seconds': round(time.monotonic() - started, 1)})
    return lib


def _prepare_for_args(args, work: Path, manifest: Manifest,
                      *, source: Path | None = None) -> tuple[Path, CompiledJob]:
    spec, spec_module, job_name, tile = _resolve_job_args(args, source=source)
    if spec is not None:
        if not spec.is_file():
            raise Usage(f'--spec file not found: {spec}')
        started = time.monotonic()
        try:
            lib, job = prepare_rocq_spec(work, spec, spec_module=spec_module)
        except ValueError as exc:
            raise Usage(str(exc)) from None
        manifest.record_job_sources(job)
        manifest.step('model', {'lib': str(lib), 'job': job.name, 'abi': job.abi.to_dict(),
                                'spec': str(spec), 'spec_module': spec_module,
                                'model_json_sha256': _sha256(work / 'model.json'),
                                'seconds': round(time.monotonic() - started, 1)})
        return lib, job
    try:
        job = resolve_builtin(job_name, tile=tile)
    except ValueError as exc:
        raise Usage(str(exc)) from None
    lib = _prepare(work, job, manifest)
    return lib, job


def _clone_model(source: Path, arm: Path) -> None:
    """Give an arm its own copy of the already-checked model and public API tree."""
    arm.mkdir(parents=True)
    shutil.copytree(source / 'model', arm / 'model', symlinks=True)
    shutil.copytree(source / 'api', arm / 'api', symlinks=True)
    shutil.copyfile(source / 'model.json', arm / 'model.json')


def _launch_counter(limit: int):
    used = [0]

    def reserve() -> None:
        if used[0] >= limit:
            raise RuntimeError(f'launch budget of {limit} exhausted')
        used[0] += 1
    return reserve, used


def _table(rows: list[list], header: list[str]) -> str:
    cells = [[str('—' if value is None else value) for value in row] for row in [header, *rows]]
    widths = [max(len(row[i]) for row in cells) for i in range(len(header))]
    lines = ['  '.join(value.ljust(widths[i]) for i, value in enumerate(row)).rstrip()
             for row in cells]
    lines.insert(1, '  '.join('-' * width for width in widths))
    return '\n'.join(lines)


def _log(message: str) -> None:
    print(f'[{time.strftime("%H:%M:%S")}] {message}', file=sys.stderr, flush=True)


# ---------------------------------------------------------------------------
# Model endpoint selection. Credentials are only tested for presence; the record
# holds Search's redacted endpoint label.

def endpoint(transport: str, model: str | None, environ=os.environ) -> dict:
    custom = bool(environ.get('OPENAI_BASE_URL') or environ.get('OPENAI_API_KEY'))
    rest = bool(environ.get('CLOUDFLARE_API_TOKEN'))
    if transport == 'auto':
        transport = 'openai' if custom or rest else 'cf'
    if transport == 'cf' and custom:
        raise Usage('--transport cf cannot be combined with OPENAI_BASE_URL/OPENAI_API_KEY; unset them')
    if transport == 'cf' and not environ.get('CLOUDFLARE_ACCOUNT_ID'):
        raise Usage('--transport cf needs CLOUDFLARE_ACCOUNT_ID (see bunx cf auth whoami --json)')
    if transport == 'cf' and not (model or environ.get('OPENAI_MODEL') or DEFAULT_MODEL).startswith('@cf/'):
        raise Usage('--transport cf needs a Workers AI model ID starting with @cf/')
    from .search import endpoint_from_environ
    try:  # builds the client offline: fails before any expensive step
        resolved = endpoint_from_environ(cf_cli=transport == 'cf', model=model, environ=environ)
    except ValueError as exc:
        raise Usage(str(exc)) from None
    return {'transport': transport, 'cf_cli': transport == 'cf', 'model': resolved.model,
            'host': resolved.label}


# ---------------------------------------------------------------------------
# Generic compiler commands


def cmd_public(args) -> int:
    """Print the prompt and schemas for the selected job and search mode."""
    from .session import prompt, tools
    spec, spec_module, job_name, tile = _resolve_job_args(args)
    if spec is not None:
        if not spec.is_file():
            raise Usage(f'--spec file not found: {spec}')
        with tempfile.TemporaryDirectory(prefix='public-spec.') as tmp:
            try:
                _, job = prepare_rocq_spec(Path(tmp), spec, spec_module=spec_module)
            except ValueError as exc:
                raise Usage(str(exc)) from None
    else:
        try:
            job = resolve_builtin(job_name, tile=tile)
        except ValueError as exc:
            raise Usage(str(exc)) from None
    start = args.start or ('spada' if job.has_seed else 'cold')
    if start == 'spada' and not job.has_seed:
        raise Usage(f'job {job.name!r} has no SpaDA seed; use --start cold')
    optimize = start == 'spada'
    print(prompt(job, feedback=args.feedback, optimize=optimize))
    print(json.dumps(tools(args.feedback, optimize=optimize), indent=2))
    return 0


def _report_rows(report: dict) -> list[list]:
    rows = []
    for label, entry in report['implementations'].items():
        samples = entry.get('samples')
        rows.append([label, entry.get('status'), 'yes' if entry.get('proved') else 'no',
                     'yes' if entry.get('validated') else 'no', entry.get('cycles'),
                     None if not samples else f'{min(samples)}..{max(samples)} (n={len(samples)})'])
    return rows


REPORT_HEADER = ['implementation', 'status', 'proved', 'validated', 'median cycles', 'samples']


def cmd_replay(args) -> int:
    """Re-prove (and rebuild/profile) a recorded proposal without any model call."""
    source = args.source.resolve()
    spec, spec_module, job_name, tile = _resolve_job_args(args, source=source)
    work = _stage('replay', args.work)
    manifest = Manifest(work, 'replay', sys.argv[1:],
                        **_job_settings(spec, spec_module, job_name, tile),
                        source=str(source), proof_only=args.proof_only, launches=args.launches)
    lib, job = _prepare_for_args(args, work, manifest, source=source)
    reserve, used = _launch_counter(args.launches)
    try:
        if source.is_dir() and (source / 'submission.json').is_file():
            from .session import replay
            outcome = replay(source, work, job, proof_only=args.proof_only, reserve=reserve)
        else:
            from .evaluate import evaluate, recorded_proof
            path = source / 'checked.json' if source.is_dir() else source
            if source.is_dir() and not path.is_file():
                path = source / 'proposal.json'  # failed proof: no checked IR yet
            if not path.is_file():
                raise Usage(f'{source} is neither an archived submission nor an IR JSON file')
            ir = json.loads(path.read_bytes())
            proof = (recorded_proof(path.parent, ir_hash=digest(ir))
                     if path.name in ('checked.json', 'proposal.json') else None)
            outcome = evaluate(lib, work / 'replay', ir, job, reserve, proof=proof,
                               proof_only=args.proof_only)
    except ValueError as exc:
        manifest.finish(str(exc), False)
        raise Usage(str(exc)) from None
    save(work / 'outcome.json', outcome)
    manifest.step('replay', {'path': 'outcome.json', 'launches': used[0]})
    ok = outcome.get('proved') if args.proof_only else outcome.get('validated')
    print(f'Replay of {source}, {describe_job(job)}')
    print(_table([[outcome.get('status'), 'yes' if outcome.get('proved') else 'no',
                   'yes' if outcome.get('validated') else 'no', outcome.get('cycles'),
                   outcome.get('ir_hash', '')[:16]]],
                 ['status', 'proved', 'validated', 'cycles', 'ir sha256']))
    if outcome.get('error'):
        print(f'\nfirst failed gate: {outcome["error"]}')
    if outcome.get('profile') is not None:
        print('\nfast profile:\n' + json.dumps(outcome['profile'], indent=2)[:6000])
    manifest.finish(outcome.get('status', 'unknown'), bool(ok))
    print(f'\n{"PASS" if ok else "FAIL"}: evidence in {work}')
    return 0 if ok else 1


def _evaluation(candidate: Path) -> Path:
    """evaluate()'s directory: archive/<id>/evaluation, or the candidate itself (replays, winners)."""
    nested = candidate / 'evaluation'
    return nested if nested.is_dir() else candidate


def cmd_diagnose(args) -> int:
    """Deep diagnostics on a copy of a measured candidate; never ranks anything."""
    from . import profile
    source = args.candidate.resolve()
    device = _evaluation(source) / 'device'
    if not (source / 'checked.json').is_file() or not device.is_dir():
        raise Usage(f'{source} has no checked.json and device/ build (replay it first)')
    spec, spec_module, job_name, tile = _resolve_job_args(args, source=source)
    ir = json.loads((source / 'checked.json').read_bytes())
    work = _stage('diagnose', args.work)
    manifest = Manifest(work, 'diagnose', sys.argv[1:],
                        **_job_settings(spec, spec_module, job_name, tile),
                        source=str(source), region=args.region, launches=args.launches)
    shutil.copytree(device, work / 'device', symlinks=True)
    if args.region is None:
        regions = profile.regions(ir, work / 'device')
        save(work / 'regions.json', regions)
        manifest.step('regions', {'path': 'regions.json'})
        print(json.dumps(regions, indent=2))
        manifest.finish('listed regions', True)
        return 0
    abi: GridABI
    build_json = device / 'build.json'
    if args.spec is not None:
        _, job = _prepare_for_args(args, work, manifest, source=source)
        abi = job.abi
    elif args.tile is not None or args.job is not None:
        try:
            job = resolve_builtin(job_name, tile=tile)
        except ValueError as exc:
            raise Usage(str(exc)) from None
        manifest.record_job_sources(job)
        abi = job.abi
    elif build_json.is_file() and isinstance(json.loads(build_json.read_bytes()).get('abi'), dict):
        abi = GridABI.from_dict(json.loads(build_json.read_bytes())['abi'])
    elif spec is not None:
        _, job = _prepare_for_args(args, work, manifest, source=source)
        abi = job.abi
    else:
        job = resolve_builtin(job_name, tile=tile)
        manifest.record_job_sources(job)
        abi = job.abi
    reserve, used = _launch_counter(args.launches)
    finding = profile.diagnose(work / 'device', args.region, ir, abi, reserve)
    save(work / 'finding.json', finding)
    manifest.step('diagnose', {'path': 'finding.json', 'launches': used[0]})
    print(json.dumps(finding, indent=2))
    manifest.finish('diagnosed', True)
    print(f'\nevidence in {work} ({used[0]} simulator launches)', file=sys.stderr)
    return 0


def freeze(candidate: Path, destination: Path, *, proof_only: bool = False) -> dict:
    """Copy the controller-selected candidate into an immutable directory."""
    from .evaluate import recorded_proof
    evidence = (_evaluation(candidate) / 'outcome.json').read_bytes()
    outcome = json.loads(evidence)
    checked = (candidate / 'checked.json').read_bytes()
    if proof_only:
        if not outcome.get('proved'):
            raise RuntimeError(f'{candidate.name}: selected candidate is not proved')
    elif not (outcome.get('proved') and outcome.get('validated')):
        raise RuntimeError(f'{candidate.name}: selected candidate is not proved and measured')
    if digest(json.loads(checked)) != outcome.get('ir_hash'):
        raise RuntimeError(f'{candidate.name}: checked IR does not match its recorded hash')
    proof = recorded_proof(candidate, outcome=outcome, ir_hash=outcome['ir_hash'])
    destination.mkdir(parents=True)
    (destination / 'outcome.json').write_bytes(evidence)
    (destination / 'checked.json').write_bytes(checked)
    if proof is not None:
        (destination / 'proof.v').write_bytes(proof.encode())
    for name in ('submission.json', 'record.json', 'qualification.json'):
        if (candidate / name).is_file():
            shutil.copyfile(candidate / name, destination / name)
    for path in destination.iterdir():
        path.chmod(0o444)
    destination.chmod(0o555)
    record = {'source': str(candidate), 'path': str(destination), 'ir_hash': outcome['ir_hash'],
              'checked_sha256': hashlib.sha256(checked).hexdigest(),
              'search_cycles': outcome.get('cycles')}
    if proof is not None:
        record['proof_sha256'] = outcome['proof_sha256']
    return record


def verdict(winner: dict | None, report: dict) -> tuple[str, float | None]:
    """Report the challenger's performance independently of kernel selection."""
    if winner is None:
        return 'no verified implementation', None
    claim = report.get('claim')
    base = report.get('fastest_compatible')
    speedup = report.get('median_speedup')
    if claim == 'proof_only':
        proved = (report.get('implementations') or {}).get('candidate', {}).get('proved')
        return ('proved (proof only)' if proved else 'candidate did not prove'), None
    text = {
        'win': f'clear win over {base}',
        'tie': f'tie with {base} (samples overlap)',
        'loss': f'loss to {base}',
        'verified': 'verified (no reference baseline)',
        'identical_reference': 'same kernel or optimized CSL as a reference: no speed claim',
        'no_compatible_reference': 'verified, but no compatible baseline: no speed claim',
        'candidate_unqualified': 'winner failed fresh validation: '
                                 + str(report['implementations'].get('candidate', {}).get('status')),
        'unmatched_protocol': 'candidate and baselines measured under different protocols: no speed claim',
        'insufficient_samples': 'too few timing samples for a speed claim (use --repeats >= 3)',
    }.get(claim, f'no speed claim ({claim})')
    return text, speedup if claim in ('win', 'tie', 'loss') else None


async def _search_arm(args, job: CompiledJob, strategy: str, arm: Path, model: dict,
                      seed: dict | None, *, proof_only: bool = False) -> tuple[dict, Path | None, dict]:
    from .search import search
    from .session import Campaign, prompt
    campaign = Campaign(arm, job, feedback=args.feedback, proof_only=proof_only)
    if seed is not None:
        campaign.install_seed(**seed)
    workers = 1 if strategy == 'serial' else args.workers
    try:
        result = await search(
            strategy=strategy, workers=workers, directory=arm,
            system=prompt(job, feedback=args.feedback, optimize=seed is not None),
            tools=campaign.tools,
            session_factory=campaign, tokens=args.tokens, launches=args.launches,
            seconds=args.seconds, cf_cli=model['cf_cli'], model=model['model'],
            call_timeout=args.call_timeout, max_output=args.max_output,
            context_tokens=args.context_tokens)
    except Exception as exc:  # recorded and reported; a measured winner still stands
        recorded = arm / 'search.json'
        result = json.loads(recorded.read_bytes()) if recorded.is_file() else {}
        result.setdefault('stop_reason', 'error')
        # Prefer Search's already-redacted record; an endpoint error may echo credentials.
        result['error'] = result.get('error') or redact(f'{type(exc).__name__}: {exc}')[:2000]
    return result, campaign.best(), campaign.stats()


def redact(text: str, environ=os.environ) -> str:
    from .search import SECRET_NAMES
    for name in (*SECRET_NAMES, 'CLOUDFLARE_ACCOUNT_ID'):
        value = environ.get(name) or ''
        if len(value) >= 4:
            text = text.replace(value, '<redacted>')
    text = re.sub(r'//[^/@\s]+@', '//<redacted>@', text)
    return re.sub(r'(?i)(bearer\s+)\S+', r'\1<redacted>', text)


def _finish_arm(manifest: Manifest, label: str, record: dict, best: Path | None, output: Path,
                lib: Path, directory: Path, job: CompiledJob, repeats: int,
                *, optimize: bool, proof_only: bool = False) -> bool:
    """Freeze before sealed validation. In optimization mode only publish after selection."""
    from .evaluate import compare
    record['winner'] = None
    key = 'challenger' if optimize else 'winner'
    try:
        challenger = freeze(best, output / key, proof_only=proof_only) if best is not None else None
    except (OSError, ValueError, RuntimeError) as exc:
        record['freeze_error'] = str(exc)
        if not optimize:
            record.update(verdict=f'controller could not freeze the selected candidate: {exc}', speedup=None)
            manifest.step(label, record)
            return False
        challenger = None
    record[key] = challenger
    manifest.step(label, record)
    if challenger and job.has_references:
        what = 'challenger and references'
    elif challenger:
        what = 'challenger'
    elif job.has_references:
        what = 'references'
    else:
        what = 'candidate (none found)'
    _log(f'{label}: fresh validation of {what}')
    report = compare(lib, directory, job, Path(challenger['path']) if challenger else None,
                     repeats, proof_only=proof_only)
    text, speedup = verdict(challenger, report)
    record['validation'] = str((directory / 'report.json').relative_to(manifest.path.parent))
    record['report'] = {
        'claim': report.get('claim'),
        'fastest_compatible': report.get('fastest_compatible'),
        'median_speedup': report.get('median_speedup'), 'clear_win': report.get('clear_win'),
        'implementations': {name: {k: entry.get(k) for k in
                                   ('status', 'proved', 'validated', 'cycles', 'samples')}
                            for name, entry in report['implementations'].items()}}
    if optimize:
        # A one-shot search timing never authorizes replacement. The fastest
        # compatible schedule may differ from the one used to seed the workers.
        selected = 'candidate' if report['claim'] == 'win' else report.get('fastest_compatible')
        if selected is None:
            text, speedup = 'no compatible SpaDA baseline; no kernel selected', None
        else:
            try:
                winner = freeze(directory / selected, output / 'winner')
            except (OSError, ValueError, RuntimeError) as exc:
                record['freeze_error'] = str(exc)
                text, speedup = f'controller could not freeze the validated kernel: {exc}', None
            else:
                winner.update(implementation=selected, cycles=report['implementations'][selected]['cycles'],
                              search_cycles=challenger['search_cycles'] if selected == 'candidate' else None)
                record['winner'] = winner
                if selected != 'candidate':
                    reason = 'freeze failed' if record.get('freeze_error') else report['claim']
                    text, speedup = f'kept SpaDA {selected} (challenger: {reason})', None
    record.update(verdict=text, speedup=speedup)
    manifest.step(label, record)
    return not optimize or (record['winner'] is not None and 'freeze_error' not in record)


def _search_record(arm: Path, record: dict) -> None:
    recorded = arm / 'search.json'
    if recorded.is_file():
        result = json.loads(recorded.read_bytes())
        record.update(search=str(recorded), stop_reason=result.get('stop_reason'),
                      error=result.get('error'), stats=result.get('stats'),
                      best_id=result.get('best_id'),
                      model_calls=(result.get('stats') or {}).get('inference_calls'))


def _interrupted(manifest: Manifest, strategy: str, record: dict, arm: Path) -> int:
    """SIGINT/SIGTERM: keep whatever the search recorded; never validate or claim."""
    _search_record(arm, record)
    record['interrupted'] = True
    manifest.step(strategy, record)
    manifest.finish(f'{strategy}: interrupted', False)
    print(f'interrupted: partial evidence in {manifest.path.parent}', file=sys.stderr)
    return 130


def summarize(args, job: CompiledJob, start: str, model: dict, arms: dict) -> str:
    rows = []
    for strategy, record in arms.items():
        stats = record.get('stats') or {}
        tokens = stats.get('tokens', {})
        launches = stats.get('launches', {})
        campaign = record.get('campaign') or {}
        report = record.get('report') or {}
        implementations = report.get('implementations', {})
        base = report.get('fastest_compatible')
        selection = (record.get('winner') or {}).get('implementation', 'candidate' if start == 'cold' else None)
        first = stats.get('first_proved_s', campaign.get('first_proof_seconds'))
        rows.append([
            strategy, f'{stats.get("proved", campaign.get("proved", 0))}/{stats.get("submissions", campaign.get("submissions", 0))}',
            None if first is None else f'{first:.0f}s',
            f'{tokens.get("used", "?")}/{tokens.get("limit", args.tokens)}',
            f'{launches.get("used", "?")}/{launches.get("limit", args.launches)}',
            record.get('stop_reason'),
            implementations.get(selection, {}).get('cycles'),
            None if base is None else f'{base} {implementations.get(base, {}).get("cycles")}',
            None if record.get('speedup') is None else f'{record["speedup"]:.3f}x',
            record.get('verdict')])
    header = ['strategy', 'proved/submitted', 'first proof', 'tokens', 'launches', 'stop',
              'winner cycles', 'baseline cycles', 'speedup', 'verdict']
    mode = 'SpaDA optimization' if start == 'spada' else 'Cold synthesis'
    return (f'{mode}, {describe_job(job)}; model {model["model"]} via {model["host"]}; '
            f'feedback {args.feedback}\n' + _table(rows, header))


def _validate_strategies(strategies: list[str], workers: int) -> None:
    unknown = set(strategies) - set(STRATEGIES)
    if unknown:
        raise Usage(f'unknown strategy {", ".join(sorted(unknown))}')
    if workers < 2 and any(s != 'serial' for s in strategies):
        raise Usage('independent and shared strategies need --workers >= 2')


def cmd_search(args) -> int:
    strategies = list(dict.fromkeys(args.strategy))
    _validate_strategies(strategies, args.workers)
    spec, spec_module, job_name, tile = _resolve_job_args(args)
    if spec is not None and args.start == 'spada':
        raise Usage('standalone --spec has no SpaDA seed; use --start cold')
    model = endpoint(args.transport, args.model)
    work = _stage('search', args.work)
    budgets = {'tokens': args.tokens, 'launches': args.launches, 'seconds': args.seconds}
    manifest = Manifest(work, 'search', sys.argv[1:],
                        **_job_settings(spec, spec_module, job_name, tile),
                        strategies=strategies, workers=args.workers, feedback=args.feedback,
                        start=args.start, budgets_per_arm=budgets, repeats=args.repeats,
                        endpoint=model, call_timeout=args.call_timeout,
                        max_output=args.max_output, context_tokens=args.context_tokens)
    lib, job = _prepare_for_args(args, work, manifest)
    start = args.start or ('spada' if job.has_seed else 'cold')
    if start == 'spada' and not job.has_seed:
        manifest.finish(f'job {job.name!r} has no SpaDA seed; use --start cold', False)
        raise Usage(f'job {job.name!r} has no SpaDA seed; use --start cold')
    manifest.data['settings']['start'] = start
    manifest.write()
    seed = None
    if start == 'spada':
        from .evaluate import prepare_seed
        _log('proving, optimizing and measuring SpaDA schedules before search')
        started = time.monotonic()
        try:
            seed = prepare_seed(work, job, args.feedback)
        except (OSError, ValueError, RuntimeError) as exc:
            manifest.finish(f'SpaDA initialization failed: {exc}', False)
            _log(f'SpaDA initialization failed: {exc}; evidence in {work}')
            return 1
        manifest.step('seed', {'parent': seed['label'], 'report': 'seed/report.json',
                               'seconds': round(time.monotonic() - started, 1)})
        _log(f'SpaDA parent: {seed["label"]}')
    arms, failed = {}, False
    for strategy in strategies:
        arm = work / 'arms' / strategy
        _clone_model(work, arm)
        _log(f'{strategy}: searching ({budgets})')
        started = time.monotonic()
        record = {'directory': str(arm)}
        try:
            result, best, stats = asyncio.run(_search_arm(args, job, strategy, arm, model, seed))
        except KeyboardInterrupt:
            return _interrupted(manifest, strategy, record, arm)
        record.update({'search': str(arm / 'search.json') if (arm / 'search.json').is_file() else None,
                       'model_calls': (result.get('stats') or {}).get('inference_calls'),
                       'stop_reason': result.get('stop_reason'), 'error': result.get('error'),
                       'stats': result.get('stats'), 'campaign': stats, 'best_id': result.get('best_id'),
                       'seconds': round(time.monotonic() - started, 1)})
        failed |= bool(result.get('error'))
        try:
            failed |= not _finish_arm(manifest, strategy, record, best, arm, lib,
                                      work / 'validation' / strategy, job, args.repeats,
                                      optimize=seed is not None)
        except KeyboardInterrupt:
            return _interrupted(manifest, strategy, record, arm)
        arms[strategy] = record
    summary = summarize(args, job, start, model, arms)
    (work / 'summary.txt').write_text(summary + '\n')
    print(summary)
    wins = [s for s, record in arms.items() if record['speedup'] is not None]
    manifest.finish('; '.join(f'{s}: {record["verdict"]}' for s, record in arms.items()),
                    not failed)
    print(f'\n{"run error recorded" if failed else "completed"}: evidence in {work}'
          + (f' ({len(wins)} arm(s) with a speed comparison)' if wins else ''))
    return 1 if failed else 0


def cmd_validate(args) -> int:
    """Re-run final validation for a finished (or crashed) arm; never calls a model."""
    arm = args.arm.resolve()
    if not (arm / 'archive').is_dir() and not (arm / 'winner').is_dir():
        raise Usage(f'{arm} is not a search arm directory (no archive/ or winner/)')
    spec, spec_module, job_name, tile = _resolve_job_args(args, source=arm)
    work = _stage('validate', args.work)
    optimize = (arm / 'archive' / 'spada').is_dir() or (arm / 'challenger').is_dir()
    manifest = Manifest(work, 'validate', sys.argv[1:],
                        **_job_settings(spec, spec_module, job_name, tile),
                        arm=str(arm), repeats=args.repeats, start='spada' if optimize else 'cold')
    record = {'directory': str(arm)}
    _search_record(arm, record)
    frozen = arm / ('challenger' if optimize else 'winner')
    if frozen.is_dir():
        best = frozen
    else:
        from .session import best as campaign_best
        best = campaign_best(arm)
    lib, job = _prepare_for_args(args, work, manifest, source=arm)
    try:
        ok = _finish_arm(manifest, 'arm', record, best, work, lib, work / 'validation',
                         job, args.repeats, optimize=optimize)
    except KeyboardInterrupt:
        manifest.finish('interrupted', False)
        return 130
    print(f'Validation of {arm}, {describe_job(job)}')
    if 'report' in record:
        print(_table(_report_rows(record['report']), REPORT_HEADER))
    print(f'\n{record["verdict"]}')
    manifest.finish(record['verdict'], ok)
    print(f'{"completed" if ok else "validation failed"}: evidence in {work}')
    return 0 if ok else 1


def _emit_bundle(dest: Path, job: CompiledJob, eval_dir: Path, *, proof_only: bool) -> dict:
    """Write a standalone Cerebras program bundle from a proved/measured evaluation directory."""
    dest = Path(dest).resolve()
    if dest.exists():
        raise Usage(f'--output directory already exists: {dest}')
    dest.mkdir(parents=True)
    emitted: list[str] = []

    shutil.copyfile(eval_dir / 'checked.json', dest / 'ir.json')
    emitted.append('ir.json')

    save(dest / 'abi.json', job.abi.to_dict())
    emitted.append('abi.json')

    evidence = eval_dir / 'proof' / 'evidence.json'
    if evidence.is_file():
        shutil.copyfile(evidence, dest / 'evidence.json')
        emitted.append('evidence.json')

    proof_v = eval_dir / 'proof.v'
    if proof_v.is_file():
        shutil.copyfile(proof_v, dest / 'proof.v')
        emitted.append('proof.v')

    if not proof_only:
        device = eval_dir / 'device'
        for csl in sorted(device.glob('*.csl')):
            if csl.is_file():
                shutil.copyfile(csl, dest / csl.name)
                emitted.append(csl.name)
        out_dir = device / 'out'
        if out_dir.is_dir():
            shutil.copytree(out_dir, dest / 'out', symlinks=True)
            emitted.append('out/')
        build_json = device / 'build.json'
        if build_json.is_file():
            shutil.copyfile(build_json, dest / 'build.json')
            emitted.append('build.json')
        run_json = eval_dir / 'run.json'
        if run_json.is_file():
            shutil.copyfile(run_json, dest / 'run.json')
            emitted.append('run.json')

    return {'path': str(dest), 'files': emitted}


def cmd_compile(args) -> int:
    """Compile a Rocq specification (or built-in job) into a standalone Cerebras program bundle."""
    spec, spec_module, job_name, tile = _resolve_job_args(args)
    if args.output is not None and args.output.resolve().exists():
        raise Usage(f'--output directory already exists: {args.output.resolve()}')

    # Mode 1: direct compilation of an existing IR JSON (+ optional Ltac1 proof).
    if args.ir is not None:
        from .evaluate import evaluate
        ir_path = args.ir.resolve()
        if not ir_path.is_file():
            raise Usage(f'--ir file not found: {ir_path}')
        try:
            ir = json.loads(ir_path.read_bytes())
        except (OSError, ValueError) as exc:
            raise Usage(f'--ir: {exc}') from None
        proof_text = None
        if args.proof is not None:
            proof_path = args.proof.resolve()
            if not proof_path.is_file():
                raise Usage(f'--proof file not found: {proof_path}')
            proof_text = proof_path.read_bytes().decode()
        work = _stage('compile', args.work)
        out_dest = args.output.resolve() if args.output is not None else work / 'program'
        manifest = Manifest(
            work, 'compile', sys.argv[1:], mode='direct',
            **_job_settings(spec, spec_module, job_name, tile),
            ir=str(ir_path), proof=str(args.proof.resolve()) if args.proof else None,
            output=str(out_dest), proof_only=args.proof_only, launches=args.launches,
        )
        lib, job = _prepare_for_args(args, work, manifest)
        reserve, used = _launch_counter(args.launches)
        try:
            outcome = evaluate(lib, work / 'build', ir, job, reserve, proof=proof_text,
                               proof_only=args.proof_only, fast_profile=False)
        except KeyboardInterrupt:
            manifest.finish('interrupted', False)
            return 130
        save(work / 'outcome.json', outcome)
        manifest.step('build', {'path': 'outcome.json', 'status': outcome.get('status'),
                                'proved': outcome.get('proved'), 'validated': outcome.get('validated'),
                                'cycles': outcome.get('cycles'), 'launches': used[0]})
        ok = bool(outcome.get('proved') if args.proof_only else outcome.get('validated'))
        print(f'Compile ({describe_job(job)})')
        print(_table([[outcome.get('status'), 'yes' if outcome.get('proved') else 'no',
                       'yes' if outcome.get('validated') else 'no', outcome.get('cycles'),
                       outcome.get('ir_hash', '')[:16]]],
                     ['status', 'proved', 'validated', 'cycles', 'ir sha256']))
        if ok:
            bundle = _emit_bundle(out_dest, job, work / 'build', proof_only=args.proof_only)
            manifest.step('bundle', bundle)
            manifest.finish('compiled', True)
            print(f'\nPASS: program bundle written to {out_dest} (evidence in {work})')
            return 0
        if outcome.get('error'):
            print(f'\nfirst failed gate: {outcome["error"]}')
        manifest.finish(outcome.get('status', 'failed'), False)
        print(f'\nFAIL: evidence in {work}')
        return 1

    # Mode 2: agentic synthesis + fresh validation -> standalone bundle.
    if args.proof is not None:
        raise Usage('--proof requires --ir')
    strategies = list(dict.fromkeys(args.strategy))
    _validate_strategies(strategies, args.workers)
    if spec is not None and args.start == 'spada':
        raise Usage('standalone --spec has no SpaDA seed; use --start cold')
    model = endpoint(args.transport, args.model)
    work = _stage('compile', args.work)
    out_dest = args.output.resolve() if args.output is not None else work / 'program'
    budgets = {'tokens': args.tokens, 'launches': args.launches, 'seconds': args.seconds}
    manifest = Manifest(
        work, 'compile', sys.argv[1:], mode='synthesize',
        **_job_settings(spec, spec_module, job_name, tile),
        output=str(out_dest), proof_only=args.proof_only,
        strategies=strategies, workers=args.workers, feedback=args.feedback,
        start=args.start, budgets_per_arm=budgets, repeats=args.repeats,
        endpoint=model, call_timeout=args.call_timeout,
        max_output=args.max_output, context_tokens=args.context_tokens,
    )
    lib, job = _prepare_for_args(args, work, manifest)
    start = args.start or ('spada' if job.has_seed else 'cold')
    if start == 'spada' and not job.has_seed:
        manifest.finish(f'job {job.name!r} has no SpaDA seed; use --start cold', False)
        raise Usage(f'job {job.name!r} has no SpaDA seed; use --start cold')
    manifest.data['settings']['start'] = start
    manifest.write()
    seed = None
    if start == 'spada':
        from .evaluate import prepare_seed
        _log('proving, optimizing and measuring SpaDA schedules before synthesis')
        started = time.monotonic()
        try:
            seed = prepare_seed(work, job, args.feedback)
        except (OSError, ValueError, RuntimeError) as exc:
            manifest.finish(f'SpaDA initialization failed: {exc}', False)
            _log(f'SpaDA initialization failed: {exc}; evidence in {work}')
            return 1
        manifest.step('seed', {'parent': seed['label'], 'report': 'seed/report.json',
                               'seconds': round(time.monotonic() - started, 1)})
        _log(f'SpaDA parent: {seed["label"]}')

    arms: dict[str, dict] = {}
    verified_candidates: list[tuple[float, str, Path]] = []
    for strategy in strategies:
        arm = work / 'arms' / strategy
        _clone_model(work, arm)
        _log(f'{strategy}: synthesizing ({budgets})')
        started = time.monotonic()
        record = {'directory': str(arm)}
        try:
            result, best, stats = asyncio.run(
                _search_arm(args, job, strategy, arm, model, seed, proof_only=args.proof_only))
        except KeyboardInterrupt:
            return _interrupted(manifest, strategy, record, arm)
        record.update({'search': str(arm / 'search.json') if (arm / 'search.json').is_file() else None,
                       'model_calls': (result.get('stats') or {}).get('inference_calls'),
                       'stop_reason': result.get('stop_reason'), 'error': result.get('error'),
                       'stats': result.get('stats'), 'campaign': stats, 'best_id': result.get('best_id'),
                       'seconds': round(time.monotonic() - started, 1)})
        val_dir = work / 'validation' / strategy
        try:
            _finish_arm(manifest, strategy, record, best, arm, lib, val_dir, job, args.repeats,
                        optimize=seed is not None, proof_only=args.proof_only)
        except KeyboardInterrupt:
            return _interrupted(manifest, strategy, record, arm)
        arms[strategy] = record
        impls = (record.get('report') or {}).get('implementations') or {}
        selected = ((record.get('winner') or {}).get('implementation')
                    if seed is not None else 'candidate')
        entry = impls.get(selected) if selected else None
        ok_entry = (bool(entry and entry.get('proved')) if args.proof_only
                    else bool(entry and entry.get('validated')))
        if ok_entry and selected and (val_dir / selected).is_dir():
            score = float(entry['cycles']) if entry.get('cycles') is not None else float('inf')
            verified_candidates.append((score, f'{strategy}:{selected}', val_dir / selected))

    summary = summarize(args, job, start, model, arms)
    (work / 'summary.txt').write_text(summary + '\n')
    print(summary)
    if not verified_candidates:
        manifest.finish('compilation failed: no verified implementation', False)
        print(f'\nFAIL: no verified implementation (evidence in {work})')
        return 1
    verified_candidates.sort(key=lambda item: item[0])
    _, chosen_label, chosen_dir = verified_candidates[0]
    bundle = _emit_bundle(out_dest, job, chosen_dir, proof_only=args.proof_only)
    bundle['selected'] = chosen_label
    manifest.step('bundle', bundle)
    manifest.finish(f'compiled ({chosen_label})', True)
    print(f'\nPASS: program bundle written to {out_dest} from {chosen_label} (evidence in {work})')
    return 0


# ---------------------------------------------------------------------------
# Plugin experiment commands (require BenchmarkSpec hooks)


def _controls(lib: Path, work: Path, job: CompiledJob, manifest: Manifest) -> dict:
    if job.benchmark is None or job.benchmark.controls_fn is None:
        raise Usage(f'job {job.name!r} defines no proof controls (requires BenchmarkSpec)')
    _log('running proof controls')
    started = time.monotonic()
    manual = manual_proof_fixture(job)
    result = job.benchmark.controls_fn(lib, work / 'controls', 4, manual)
    save(work / 'controls.json', result)
    manifest.step('controls', {'path': 'controls.json', 'ok': result.get('ok'),
                               'seconds': round(time.monotonic() - started, 1)})
    return result


def _print_controls(result: dict) -> None:
    rows = [[name, entry.get('expect'), entry.get('status'), entry.get('gate'),
             'yes' if entry.get('met') else 'NO']
            for name, entry in result.get('controls', {}).items()]
    print(_table(rows, ['control', 'expected', 'observed', 'gate', 'as expected']))


def cmd_controls(args) -> int:
    """Plugin experiment command: run positive/negative proof controls (requires BenchmarkSpec)."""
    _, _, job_name, tile = _resolve_job_args(args)
    try:
        job = resolve_builtin(job_name, tile=tile)
    except ValueError as exc:
        raise Usage(str(exc)) from None
    if job.benchmark is None or job.benchmark.controls_fn is None:
        raise Usage(f'job {job.name!r} defines no proof controls (requires BenchmarkSpec)')
    work = _stage('controls', args.work)
    manifest = Manifest(work, 'controls', sys.argv[1:], job=job_name, tile=list(tile))
    lib = _prepare(work, job, manifest)
    result = _controls(lib, work, job, manifest)
    print(f'Proof controls, {describe_job(job)}')
    _print_controls(result)
    ok = bool(result.get('ok'))
    manifest.finish('controls behaved as expected' if ok else 'a control misbehaved', ok)
    print(f'\n{"PASS" if ok else "FAIL"}: evidence in {work}')
    return 0 if ok else 1


def cmd_calibrate(args) -> int:
    """Plugin experiment command: controls + reference baseline qualification (requires BenchmarkSpec)."""
    from .evaluate import compare
    _, _, job_name, tile = _resolve_job_args(args)
    try:
        job = resolve_builtin(job_name, tile=tile)
    except ValueError as exc:
        raise Usage(str(exc)) from None
    if job.benchmark is None or job.benchmark.controls_fn is None or not job.has_references:
        raise Usage(f'job {job.name!r} requires BenchmarkSpec controls and references for calibrate')
    work = _stage('calibrate', args.work)
    manifest = Manifest(work, 'calibrate', sys.argv[1:], job=job_name, tile=list(tile),
                        repeats=args.repeats, proof_only=args.proof_only)
    lib = _prepare(work, job, manifest)
    checks = _controls(lib, work, job, manifest)
    _log('qualifying private references' + (' (proof only)' if args.proof_only else ''))
    report = compare(lib, work / 'references', job, None, args.repeats,
                     proof_only=args.proof_only)
    manifest.step('references', {'path': 'references/report.json', 'claim': report.get('claim'),
                                 'fastest_compatible': report.get('fastest_compatible')})
    print(f'Offline calibration, {describe_job(job)}')
    _print_controls(checks)
    print()
    print(_table(_report_rows(report), REPORT_HEADER))
    entries = report['implementations'].values()
    if args.proof_only:
        refs_ok = all(entry['proved'] for entry in entries)
        verdict_text = 'every reference proved' if refs_ok else 'a reference did not prove'
    else:
        best = report.get('fastest_compatible')
        refs_ok = best is not None
        verdict_text = (f'fastest compatible baseline: {best} at {report["implementations"][best]["cycles"]} cycles'
                        if refs_ok else 'no compatible baseline; no speed claim is possible')
    ok = bool(checks.get('ok')) and refs_ok
    manifest.finish(verdict_text, ok)
    print(f'\n{verdict_text}\n{"PASS" if ok else "FAIL"}: evidence in {work}')
    return 0 if ok else 1


SCALE_HELP = 'plugin experiment: workload qualification without a model (compiler/qualify.py; args pass through)'


def cmd_scale(args) -> int:
    """Delegate to the workload qualifier owned by compiler/qualify.py."""
    import qualify
    return qualify.main(args.rest)


# ---------------------------------------------------------------------------
# Argument parser


def _add_search_args(
    sub: argparse.ArgumentParser,
    *,
    max_tokens: int = MAX_TOKENS,
    max_launches: int = MAX_LAUNCHES,
    max_seconds: float = MAX_SECONDS,
    default_repeats: int = 3,
    allow_env_bounds: bool = False,
) -> None:
    def bound_default(env_name, kind, low, high, fallback):
        return _env_default(env_name, kind, low, high, fallback) if allow_env_bounds else fallback

    sub.add_argument('--strategy', type=lambda s: s.split(','), default=['serial'],
                     metavar='S[,S...]', help=f'any of {",".join(STRATEGIES)}; arms run one after another')
    sub.add_argument('--workers', type=_bounded(int, 1, 16),
                     default=bound_default('SPADA_WORKERS', int, 1, 16, 4),
                     help='concurrent workers for independent/shared arms (serial uses 1)')
    sub.add_argument('--feedback', choices=FEEDBACK, default='deep')
    sub.add_argument('--tokens', type=_bounded(int, 1, max_tokens),
                     default=bound_default('SPADA_TOKENS', int, 1, max_tokens, MAX_TOKENS),
                     help='input+output tokens per arm (env: SPADA_TOKENS on compile)')
    sub.add_argument('--launches', type=_bounded(int, 0, max_launches),
                     default=bound_default('SPADA_LAUNCHES', int, 0, max_launches, MAX_LAUNCHES),
                     help='simulator launches per arm, including diagnostics (env: SPADA_LAUNCHES on compile)')
    sub.add_argument('--seconds', type=_bounded(float, 1, max_seconds),
                     default=bound_default('SPADA_SECONDS', float, 1, max_seconds, MAX_SECONDS),
                     help='elapsed seconds per arm (env: SPADA_SECONDS on compile)')
    sub.add_argument('--repeats', type=_bounded(int, 1, 20), default=default_repeats,
                     help='fresh timing samples in final validation')
    sub.add_argument('--transport', choices=('auto', 'cf', 'openai'), default='auto',
                     help='cf = bunx cf ai run; openai = OPENAI_BASE_URL or the Workers AI REST endpoint')
    sub.add_argument('--model', help=f'model ID (default OPENAI_MODEL or {DEFAULT_MODEL})')
    sub.add_argument('--call-timeout', type=_bounded(float, 1, 3600),
                     default=bound_default('SPADA_CALL_TIMEOUT', float, 1, 3600, 600.0))
    sub.add_argument('--max-output', type=_bounded(int, 2048, 131072),
                     default=bound_default('SPADA_MAX_OUTPUT', int, 2048, 131072, 16384),
                     help='max_tokens per inference call (at least the 2048-token minimum output)')
    sub.add_argument('--context-tokens', type=_bounded(int, 2048, 1_000_000),
                     default=bound_default('SPADA_CONTEXT_TOKENS', int, 2048, 1_000_000, 32000),
                     help='compaction threshold for each conversation')


def parser() -> argparse.ArgumentParser:
    root = argparse.ArgumentParser(prog='./run', description=__doc__,
                                   formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = root.add_subparsers(dest='command', required=True, metavar='COMMAND')

    def command(name, function, help):
        sub = commands.add_parser(name, help=help, description=help)
        sub.set_defaults(function=function)
        sub.add_argument('--job', choices=BUILTIN_JOBS, default=None,
                         help=f'built-in job plugin (default: {BUILTIN_JOBS[0]}; ignored when --spec is set)')
        sub.add_argument('--tile', '--shape', dest='tile', type=_tile_arg, default=None,
                         metavar='MT,KT,NT',
                         help='local tile per PE for built-in jobs (default 2,3,2'
                         + (', or inherited from the source run' if name in INHERIT_JOB else '') + ')')
        if name in SPEC_COMMANDS:
            sub.add_argument('--spec', type=Path, metavar='FILE',
                             help='standalone Rocq .v file implementing JobSpec.JOB_SPEC')
            sub.add_argument('--spec-module', default=None, metavar='MOD',
                             help='module name inside --spec implementing JobSpec.JOB_SPEC (default: Spec)')
        if name in ('search', 'public', 'compile'):
            sub.add_argument('--start', choices=('spada', 'cold'), default=None,
                             help='optimize a measured SpaDA seed (default when available) or synthesize cold')
        if name != 'public':
            sub.add_argument('--work', type=Path, metavar='DIR',
                             help='new staging directory below compiler/.work (default: fresh mkdtemp)')
        return sub

    # Generic compiler commands
    sub = command('compile', cmd_compile,
                  'compile a Rocq spec or built-in job into a standalone Cerebras program bundle')
    sub.add_argument('spec_file', nargs='?', type=Path, metavar='SPEC.v',
                     help='standalone Rocq .v file implementing JobSpec.JOB_SPEC (alternative to --spec)')
    sub.add_argument('--output', '-o', type=Path, metavar='DIR',
                     help='output directory for the program bundle (default: <work>/program)')
    sub.add_argument('--ir', type=Path, metavar='FILE',
                     help='direct mode: compile a pre-existing IR JSON file without model synthesis')
    sub.add_argument('--proof', type=Path, metavar='FILE',
                     help='direct mode: Rocq Ltac1 tactics file for --ir')
    sub.add_argument('--proof-only', action='store_true',
                     help='prove without lowering, compiling or simulating')
    _add_search_args(
        sub,
        max_tokens=COMPILE_MAX_TOKENS,
        max_launches=COMPILE_MAX_LAUNCHES,
        max_seconds=COMPILE_MAX_SECONDS,
        default_repeats=1,
        allow_env_bounds=True,
    )

    sub = command('public', cmd_public, 'print the public system prompt and native tool schemas')
    sub.add_argument('--feedback', choices=FEEDBACK, default='deep')

    sub = command('replay', cmd_replay, 'reprove (and rebuild, simulate, profile) a recorded proposal')
    sub.add_argument('source', type=Path,
                     help='archived submission directory, candidate directory or IR JSON file')
    sub.add_argument('--proof-only', action='store_true')
    sub.add_argument('--launches', type=_bounded(int, 0, MAX_LAUNCHES), default=1)

    sub = command('diagnose', cmd_diagnose,
                  'deep diagnostics on a measured candidate (lists regions without --region)')
    sub.add_argument('candidate', type=Path, help='directory with checked.json and device/')
    sub.add_argument('--region', help='stable region ID from the region listing')
    sub.add_argument('--launches', type=_bounded(int, 1, MAX_LAUNCHES), default=3)

    sub = command('validate', cmd_validate,
                  'no model: freeze an arm\'s best candidate and rerun final validation in a new directory')
    sub.add_argument('arm', type=Path, help='search arm directory, e.g. .work/search-*/arms/serial')
    sub.add_argument('--repeats', type=_bounded(int, 1, 20), default=3)

    sub = command('search', cmd_search,
                  'synthesize or optimize verified kernels; replace baseline only on a freshly validated win')
    _add_search_args(sub)

    # Plugin experiment commands (require BenchmarkSpec hooks)
    command('controls', cmd_controls,
            'plugin experiment: prove positive controls and reject negative ones (no SDK)')

    sub = command('calibrate', cmd_calibrate,
                  'plugin experiment (no model): controls plus qualification of reference baselines')
    sub.add_argument('--repeats', type=_bounded(int, 1, 20), default=3)
    sub.add_argument('--proof-only', action='store_true', help='prove references; skip the SDK')

    sub = commands.add_parser('scale', help=SCALE_HELP, description=SCALE_HELP, add_help=False)
    sub.set_defaults(function=cmd_scale)
    sub.add_argument('rest', nargs=argparse.REMAINDER)

    return root


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] == ['scale']:  # argparse cannot pass leading options through REMAINDER
        return cmd_scale(argparse.Namespace(rest=argv[1:]))
    args = parser().parse_args(argv)
    # SIGTERM unwinds like Ctrl-C so asyncio cancels workers and partial records land on disk.
    signal.signal(signal.SIGTERM, signal.default_int_handler)
    try:
        return args.function(args)
    except Usage as exc:
        print(f'./run {args.command}: {exc}', file=sys.stderr)
        return 2


if __name__ == '__main__':
    sys.exit(main())
