"""Command line for the proof-gated f32 matrix-product experiment (see DESIGN.md).

Every command stages a fresh directory under compiler/.work/ and writes
`manifest.json` there. Model credentials stay inside the inference client:
nothing here reads, prints or records them.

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

from .proof import ROOT, Shape, digest, save

WORK = ROOT / '.work'
DEFAULT_MODEL = '@cf/zai-org/glm-5.3'
DEFAULT_TILE: Shape = (2, 3, 2)
GRID = 2  # fixed 2x2 compute PEs
STRATEGIES = ('serial', 'independent', 'shared')
FEEDBACK = ('cycles', 'fast', 'deep')
# Long-pilot limits per strategy arm (DESIGN.md "Search experiment"). Arms may use less.
MAX_TOKENS, MAX_LAUNCHES, MAX_SECONDS = 500_000, 50, 7200.0
INHERIT_TILE = ('replay', 'diagnose', 'validate')
SOURCES = ('agentic/*.py', 'Matmul.v', 'run', 'pyproject.toml', 'uv.lock')


class Usage(Exception):
    """Invalid arguments or environment; exit status 2."""


# ---------------------------------------------------------------------------
# Small helpers


def _tile(text: str) -> Shape:
    try:
        values = tuple(int(part) for part in text.split(','))
    except ValueError:
        raise argparse.ArgumentTypeError('tile is mt,kt,nt (positive integers)') from None
    if len(values) != 3 or min(values) < 1:
        raise argparse.ArgumentTypeError('tile is mt,kt,nt (positive integers)')
    return values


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


def _provenance() -> dict:
    files = sorted({p for pattern in SOURCES for p in ROOT.glob(pattern) if p.is_file()})
    record = {
        'python': platform.python_version(),
        'sources': {str(p.relative_to(ROOT)): _sha256(p) for p in files},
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

    def step(self, name: str, value) -> None:
        self.data['steps'][name] = value
        self.write()

    def finish(self, verdict: str, ok: bool) -> None:
        self.data.update(verdict=verdict, ok=ok, finished=time.strftime('%Y-%m-%dT%H:%M:%S%z'))
        self.write()

    def write(self) -> None:
        save(self.path, self.data)


def _prepare(work: Path, manifest: Manifest) -> Path:
    from .proof import prepare
    started = time.monotonic()
    lib = prepare(work)
    manifest.step('model', {'lib': str(lib), 'model_json_sha256': _sha256(work / 'model.json'),
                            'seconds': round(time.monotonic() - started, 1)})
    return lib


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


def _shape_text(shape: Shape) -> str:
    mt, kt, nt = shape
    return f'tile {mt}x{kt}x{nt} on {GRID}x{GRID} PEs = (M,K,N) ({GRID * mt},{GRID * kt},{GRID * nt})'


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
# Commands


def cmd_public(args) -> int:
    """Print exactly what the cold agent receives: system prompt and tool schemas."""
    from .session import prompt, tools
    print(prompt(args.tile, feedback=args.feedback))
    print(json.dumps(tools(args.feedback), indent=2))
    return 0


def _controls(lib: Path, work: Path, shape: Shape, manifest: Manifest) -> dict:
    from .controls import controls
    _log('running proof controls')
    started = time.monotonic()
    result = controls(lib, work / 'controls', shape)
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
    work = _stage('controls', args.work)
    manifest = Manifest(work, 'controls', sys.argv[1:], tile=args.tile)
    lib = _prepare(work, manifest)
    result = _controls(lib, work, args.tile, manifest)
    print(f'Proof controls, {_shape_text(args.tile)}')
    _print_controls(result)
    ok = bool(result.get('ok'))
    manifest.finish('controls behaved as expected' if ok else 'a control misbehaved', ok)
    print(f'\n{"PASS" if ok else "FAIL"}: evidence in {work}')
    return 0 if ok else 1


def _report_rows(report: dict) -> list[list]:
    rows = []
    for label, entry in report['implementations'].items():
        samples = entry.get('samples')
        rows.append([label, entry.get('status'), 'yes' if entry.get('proved') else 'no',
                     'yes' if entry.get('validated') else 'no', entry.get('cycles'),
                     None if not samples else f'{min(samples)}..{max(samples)} (n={len(samples)})'])
    return rows


REPORT_HEADER = ['implementation', 'status', 'proved', 'validated', 'median cycles', 'samples']


def cmd_calibrate(args) -> int:
    from .evaluate import compare
    work = _stage('calibrate', args.work)
    manifest = Manifest(work, 'calibrate', sys.argv[1:], tile=args.tile,
                        repeats=args.repeats, proof_only=args.proof_only)
    lib = _prepare(work, manifest)
    checks = _controls(lib, work, args.tile, manifest)
    _log('qualifying private references' + (' (proof only)' if args.proof_only else ''))
    report = compare(lib, work / 'references', args.tile, None, args.repeats,
                     proof_only=args.proof_only)
    manifest.step('references', {'path': 'references/report.json', 'claim': report.get('claim'),
                                 'fastest_compatible': report.get('fastest_compatible')})
    print(f'Offline calibration, {_shape_text(args.tile)}')
    _print_controls(checks)
    print()
    print(_table(_report_rows(report), REPORT_HEADER))
    entries = report['implementations'].values()
    if args.proof_only:
        refs_ok = all(entry['proved'] for entry in entries)
        verdict = 'every reference proved' if refs_ok else 'a reference did not prove'
    else:
        best = report.get('fastest_compatible')
        refs_ok = best is not None
        verdict = (f'fastest compatible baseline: {best} at {report["implementations"][best]["cycles"]} cycles'
                   if refs_ok else 'no compatible baseline; no speed claim is possible')
    ok = bool(checks.get('ok')) and refs_ok
    manifest.finish(verdict, ok)
    print(f'\n{verdict}\n{"PASS" if ok else "FAIL"}: evidence in {work}')
    return 0 if ok else 1


def _tile_of(source: Path) -> Shape | None:
    for directory in (source, *source.parents):
        manifest = directory / 'manifest.json'
        if manifest.is_file():
            tile = json.loads(manifest.read_text()).get('settings', {}).get('tile')
            if tile:
                return tuple(tile)
    return None


def cmd_replay(args) -> int:
    """Re-prove (and rebuild/profile) a recorded proposal without any model call."""
    source = args.source.resolve()
    shape = args.tile or _tile_of(source) or DEFAULT_TILE
    work = _stage('replay', args.work)
    manifest = Manifest(work, 'replay', sys.argv[1:], tile=shape, source=str(source),
                        proof_only=args.proof_only, launches=args.launches)
    lib = _prepare(work, manifest)
    reserve, used = _launch_counter(args.launches)
    if source.is_dir() and (source / 'submission.json').is_file():
        from .session import replay
        outcome = replay(source, work, shape, proof_only=args.proof_only, reserve=reserve)
    else:
        from .evaluate import evaluate
        path = source / 'checked.json' if source.is_dir() else source
        if not path.is_file():
            raise Usage(f'{source} is neither an archived submission nor an IR JSON file')
        outcome = evaluate(lib, work / 'replay', json.loads(path.read_bytes()), shape, reserve,
                           proof_only=args.proof_only)
    save(work / 'outcome.json', outcome)
    manifest.step('replay', {'path': 'outcome.json', 'launches': used[0]})
    ok = outcome.get('proved') if args.proof_only else outcome.get('validated')
    print(f'Replay of {source}, {_shape_text(shape)}')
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


def cmd_diagnose(args) -> int:
    """Deep diagnostics on a copy of a measured candidate; never ranks anything."""
    from . import profile
    source = args.candidate.resolve()
    device = _evaluation(source) / 'device'
    if not (source / 'checked.json').is_file() or not device.is_dir():
        raise Usage(f'{source} has no checked.json and device/ build (replay it first)')
    shape = args.tile or _tile_of(source) or DEFAULT_TILE
    ir = json.loads((source / 'checked.json').read_bytes())
    work = _stage('diagnose', args.work)
    manifest = Manifest(work, 'diagnose', sys.argv[1:], tile=shape, source=str(source),
                        region=args.region, launches=args.launches)
    shutil.copytree(device, work / 'device', symlinks=True)
    if args.region is None:
        regions = profile.regions(ir, work / 'device')
        save(work / 'regions.json', regions)
        manifest.step('regions', {'path': 'regions.json'})
        print(json.dumps(regions, indent=2))
        manifest.finish('listed regions', True)
        return 0
    reserve, used = _launch_counter(args.launches)
    finding = profile.diagnose(work / 'device', args.region, ir, shape, reserve)
    save(work / 'finding.json', finding)
    manifest.step('diagnose', {'path': 'finding.json', 'launches': used[0]})
    print(json.dumps(finding, indent=2))
    manifest.finish('diagnosed', True)
    print(f'\nevidence in {work} ({used[0]} simulator launches)', file=sys.stderr)
    return 0


def _evaluation(candidate: Path) -> Path:
    """evaluate()'s directory: archive/<id>/evaluation, or the candidate itself (replays, winners)."""
    nested = candidate / 'evaluation'
    return nested if nested.is_dir() else candidate


def freeze(candidate: Path, destination: Path) -> dict:
    """Copy the controller-selected candidate into an immutable directory."""
    outcome = json.loads((_evaluation(candidate) / 'outcome.json').read_bytes())
    checked = json.loads((candidate / 'checked.json').read_bytes())
    if not (outcome.get('proved') and outcome.get('validated')):
        raise RuntimeError(f'{candidate.name}: selected candidate is not proved and measured')
    if digest(checked) != outcome.get('ir_hash'):
        raise RuntimeError(f'{candidate.name}: checked IR does not match its recorded hash')
    destination.mkdir(parents=True)
    shutil.copyfile(_evaluation(candidate) / 'outcome.json', destination / 'outcome.json')
    (destination / 'outcome.json').chmod(0o444)
    for name in ('checked.json', 'submission.json', 'record.json'):
        if (candidate / name).is_file():
            shutil.copyfile(candidate / name, destination / name)
            (destination / name).chmod(0o444)
    destination.chmod(0o555)
    return {'source': str(candidate), 'path': str(destination), 'ir_hash': outcome['ir_hash'],
            'checked_sha256': _sha256(destination / 'checked.json'),
            'search_cycles': outcome.get('cycles')}


def verdict(winner: dict | None, report: dict) -> tuple[str, float | None]:
    """The only conclusions the CLI draws; there is never a reference fallback."""
    if winner is None:
        return 'no verified implementation', None
    claim = report.get('claim')
    base = report.get('fastest_compatible')
    speedup = report.get('median_speedup')
    text = {
        'win': f'clear win over {base}',
        'tie': f'tie with {base} (samples overlap)',
        'loss': f'loss to {base}',
        'no_compatible_reference': 'verified, but no compatible baseline: no speed claim',
        'candidate_unqualified': 'winner failed fresh validation: '
                                 + str(report['implementations'].get('candidate', {}).get('status')),
        'unmatched_protocol': 'candidate and baselines measured under different protocols: no speed claim',
        'insufficient_samples': 'too few timing samples for a speed claim (use --repeats >= 3)',
    }.get(claim, f'no speed claim ({claim})')
    return text, speedup if claim in ('win', 'tie', 'loss') else None


async def _search_arm(args, strategy: str, arm: Path, model: dict) -> tuple[dict, Path | None, dict]:
    from .search import search
    from .session import Campaign, prompt
    campaign = Campaign(arm, args.tile, feedback=args.feedback)
    workers = 1 if strategy == 'serial' else args.workers
    try:
        result = await search(
            strategy=strategy, workers=workers, directory=arm,
            system=prompt(args.tile, feedback=args.feedback), tools=campaign.tools,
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


def cmd_search(args) -> int:
    strategies = list(dict.fromkeys(args.strategy))
    if args.workers < 2 and any(s != 'serial' for s in strategies):
        raise Usage('independent and shared strategies need --workers >= 2')
    model = endpoint(args.transport, args.model)
    cases, cases_origin = _load_cases(args.cases, args.tile)
    work = _stage('search', args.work)
    budgets = {'tokens': args.tokens, 'launches': args.launches, 'seconds': args.seconds}
    manifest = Manifest(work, 'search', sys.argv[1:], tile=args.tile, strategies=strategies,
                        workers=args.workers, feedback=args.feedback, budgets_per_arm=budgets,
                        repeats=args.repeats, endpoint=model, call_timeout=args.call_timeout,
                        max_output=args.max_output, context_tokens=args.context_tokens)
    _record_cases(cases, cases_origin, work, manifest)
    lib = _prepare(work, manifest)
    arms, failed = {}, False
    for strategy in strategies:
        arm = work / 'arms' / strategy
        _clone_model(work, arm)
        _log(f'{strategy}: searching ({budgets})')
        started = time.monotonic()
        record = {'directory': str(arm)}
        try:
            result, best, stats = asyncio.run(_search_arm(args, strategy, arm, model))
        except KeyboardInterrupt:
            return _interrupted(manifest, strategy, record, arm)
        record.update({'search': str(arm / 'search.json') if (arm / 'search.json').is_file() else None,
                       'model_calls': (result.get('stats') or {}).get('inference_calls'),
                       'stop_reason': result.get('stop_reason'), 'error': result.get('error'),
                       'stats': result.get('stats'), 'campaign': stats, 'best_id': result.get('best_id'),
                       'seconds': round(time.monotonic() - started, 1)})
        failed |= bool(result.get('error'))
        winner = None
        if best is not None:
            try:
                winner = freeze(best, arm / 'winner')
            except (OSError, ValueError, RuntimeError) as exc:
                record['freeze_error'] = str(exc)
                failed = True
        record['winner'] = winner
        if record.get('freeze_error'):
            # A candidate was selected but could not be frozen: never call that "no candidate".
            record['verdict'], record['speedup'] = (
                f'controller could not freeze the selected candidate: {record["freeze_error"]}', None)
            manifest.step(strategy, record)
            arms[strategy] = record
            continue
        manifest.step(strategy, record)
        try:
            record.update(_validate(lib, work / 'validation' / strategy, args.tile, winner,
                                    args.repeats, strategy, cases))
        except KeyboardInterrupt:
            return _interrupted(manifest, strategy, record, arm)
        record['validation'] = f'validation/{strategy}/report.json'
        manifest.step(strategy, record)
        arms[strategy] = record
    summary = summarize(args, model, arms)
    (work / 'summary.txt').write_text(summary + '\n')
    print(summary)
    wins = [s for s, record in arms.items() if record['speedup'] is not None]
    manifest.finish('; '.join(f'{s}: {record["verdict"]}' for s, record in arms.items()),
                    not failed)
    print(f'\n{"run error recorded" if failed else "completed"}: evidence in {work}'
          + (f' ({len(wins)} arm(s) with a speed comparison)' if wins else ''))
    return 1 if failed else 0


def _load_cases(source: Path | None, shape: Shape) -> tuple[tuple[str, ...], str]:
    """One set of sealed validation cases shared by every arm of a workload.

    Checked before any staging, proof build or model call, so a bad file costs nothing.
    """
    if source is None:
        from .evaluate import sealed_cases
        return sealed_cases(), 'drawn'
    try:
        listed = json.loads(source.read_bytes())
    except (OSError, ValueError) as exc:
        raise Usage(f'--cases: {exc}') from None
    if not isinstance(listed, list) or not all(isinstance(c, str) for c in listed):
        raise Usage('--cases must name a JSON list of case names')
    cases = tuple(listed)
    if len(set(cases)) != len(cases):
        raise Usage('--cases contains duplicate case names')
    from .oracle import FINAL_CASES, inputs
    missing = [case for case in FINAL_CASES if case not in cases]
    if missing:
        raise Usage(f'--cases must include every FINAL_CASES entry; missing {", ".join(missing)}')
    for case in cases:
        try:
            inputs(shape, case)
        except ValueError:
            raise Usage(f'--cases: unknown case {case!r}') from None
    return cases, str(source.resolve())


def _record_cases(cases: tuple[str, ...], origin: str, work: Path, manifest: Manifest) -> None:
    save(work / 'cases.json', list(cases))
    manifest.step('cases', {'path': 'cases.json', 'origin': origin,
                            'sha256': _sha256(work / 'cases.json')})


def _validate(lib: Path, directory: Path, shape: Shape, winner: dict | None, repeats: int,
              label: str, cases: tuple[str, ...]) -> dict:
    """Fresh proof, build and sealed-case runs of the frozen winner and both references."""
    from .evaluate import compare
    _log(f'{label}: fresh validation of {"winner and " if winner else ""}references')
    try:
        report = compare(lib, directory, shape, Path(winner['path']) if winner else None, repeats,
                         cases=cases)
    except ValueError as exc:
        if 'FINAL_CASES' in str(exc) or 'case' in str(exc):
            raise Usage(f'invalid sealed cases: {exc}') from None
        raise
    text, speedup = verdict(winner, report)
    return {'verdict': text, 'speedup': speedup, 'report': {
        'claim': report.get('claim'), 'cases': report.get('cases'),
        'fastest_compatible': report.get('fastest_compatible'),
        'median_speedup': report.get('median_speedup'), 'clear_win': report.get('clear_win'),
        'implementations': {name: {key: entry.get(key) for key in
                                   ('status', 'proved', 'validated', 'cycles', 'samples')}
                            for name, entry in report['implementations'].items()}}}


def _search_record(arm: Path, record: dict) -> None:
    recorded = arm / 'search.json'
    if recorded.is_file():
        result = json.loads(recorded.read_bytes())
        record.update(search=str(recorded), stop_reason=result.get('stop_reason'),
                      error=result.get('error'), stats=result.get('stats'),
                      best_id=result.get('best_id'),
                      model_calls=(result.get('stats') or {}).get('inference_calls'))


def cmd_validate(args) -> int:
    """Re-run final validation for a finished (or crashed) arm; never calls a model."""
    arm = args.arm.resolve()
    shape = args.tile or _tile_of(arm) or DEFAULT_TILE
    if not (arm / 'archive').is_dir() and not (arm / 'winner').is_dir():
        raise Usage(f'{arm} is not a search arm directory (no archive/ or winner/)')
    cases, cases_origin = _load_cases(args.cases, shape)
    work = _stage('validate', args.work)
    manifest = Manifest(work, 'validate', sys.argv[1:], tile=shape, arm=str(arm),
                        repeats=args.repeats)
    _record_cases(cases, cases_origin, work, manifest)
    record = {'directory': str(arm)}
    _search_record(arm, record)
    if (arm / 'winner').is_dir():
        best = arm / 'winner'
    else:
        from .session import best as campaign_best
        best = campaign_best(arm)
    failed = False
    winner = None
    if best is not None:
        try:
            winner = freeze(best, work / 'winner')
        except (OSError, ValueError, RuntimeError) as exc:
            record['freeze_error'] = str(exc)
            failed = True
    record['winner'] = winner
    manifest.step('arm', record)
    if record.get('freeze_error'):
        record['verdict'] = f'controller could not freeze the selected candidate: {record["freeze_error"]}'
        manifest.step('arm', record)
        print(f'Validation of {arm}: {record["verdict"]}')
        manifest.finish(record['verdict'], False)
        return 1
    lib = _prepare(work, manifest)
    try:
        record.update(_validate(lib, work / 'validation', shape, winner, args.repeats, arm.name,
                                cases))
    except KeyboardInterrupt:
        manifest.finish('interrupted', False)
        return 130
    record['validation'] = 'validation/report.json'
    manifest.step('arm', record)
    print(f'Validation of {arm}, {_shape_text(shape)}')
    print(_table(_report_rows({'implementations': record['report']['implementations']}),
                 REPORT_HEADER))
    print(f'\n{record["verdict"]}')
    manifest.finish(record['verdict'], not failed)
    print(f'{"freeze error recorded" if failed else "completed"}: evidence in {work}')
    return 1 if failed else 0


def _interrupted(manifest: Manifest, strategy: str, record: dict, arm: Path) -> int:
    """SIGINT/SIGTERM: keep whatever the search recorded; never validate or claim."""
    _search_record(arm, record)
    record['interrupted'] = True
    manifest.step(strategy, record)
    manifest.finish(f'{strategy}: interrupted', False)
    print(f'interrupted: partial evidence in {manifest.path.parent}', file=sys.stderr)
    return 130


def summarize(args, model: dict, arms: dict) -> str:
    rows = []
    for strategy, record in arms.items():
        stats = record.get('stats') or {}
        tokens = stats.get('tokens', {})
        launches = stats.get('launches', {})
        campaign = record.get('campaign') or {}
        report = record.get('report') or {}
        implementations = report.get('implementations', {})
        base = report.get('fastest_compatible')
        candidate = implementations.get('candidate', {})
        first = stats.get('first_proved_s', campaign.get('first_proof_seconds'))
        rows.append([
            strategy, f'{stats.get("proved", campaign.get("proved", 0))}/{stats.get("submissions", campaign.get("submissions", 0))}',
            None if first is None else f'{first:.0f}s',
            f'{tokens.get("used", "?")}/{tokens.get("limit", args.tokens)}',
            f'{launches.get("used", "?")}/{launches.get("limit", args.launches)}',
            record.get('stop_reason'),
            candidate.get('cycles'),
            None if base is None else f'{base} {implementations.get(base, {}).get("cycles")}',
            None if record.get('speedup') is None else f'{record["speedup"]:.3f}x',
            record.get('verdict')])
    header = ['strategy', 'proved/submitted', 'first proof', 'tokens', 'launches', 'stop',
              'winner cycles', 'baseline cycles', 'speedup', 'verdict']
    return (f'Synthesis, {_shape_text(args.tile)}; model {model["model"]} via {model["host"]}; '
            f'feedback {args.feedback}\n' + _table(rows, header))


# ---------------------------------------------------------------------------


SCALE_HELP = 'workload qualification without a model (compiler/qualify.py; all arguments pass through)'


def cmd_scale(args) -> int:
    """Delegate to the workload qualifier owned by compiler/qualify.py."""
    import qualify
    return qualify.main(args.rest)


CASES_HELP = ('JSON list of sealed validation cases shared by every arm of a workload '
              '(must include all oracle FINAL_CASES; default: drawn once per invocation)')


def parser() -> argparse.ArgumentParser:
    root = argparse.ArgumentParser(prog='./run', description=__doc__,
                                   formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = root.add_subparsers(dest='command', required=True, metavar='COMMAND')

    def command(name, function, help):
        sub = commands.add_parser(name, help=help, description=help)
        sub.set_defaults(function=function)
        sub.add_argument('--tile', '--shape', dest='tile', type=_tile,
                         default=None if name in INHERIT_TILE else DEFAULT_TILE,
                         metavar='MT,KT,NT', help='local tile per PE on the fixed 2x2 grid (default 2,3,2'
                         + (', or the source run\'s tile' if name in INHERIT_TILE else '') + ')')
        if name != 'public':
            sub.add_argument('--work', type=Path, metavar='DIR',
                             help='new staging directory below compiler/.work (default: fresh mkdtemp)')
        return sub

    sub = command('public', cmd_public, 'print the public system prompt and native tool schemas')
    sub.add_argument('--feedback', choices=FEEDBACK, default='deep')

    command('controls', cmd_controls, 'prove positive controls and reject negative ones (no SDK)')

    sub = command('calibrate', cmd_calibrate,
                  'offline, no model: controls plus qualification of the private references')
    sub.add_argument('--repeats', type=_bounded(int, 1, 20), default=3)
    sub.add_argument('--proof-only', action='store_true', help='prove references; skip the SDK')

    sub = command('replay', cmd_replay, 'reprove (and rebuild, simulate, profile) a recorded proposal')
    sub.add_argument('source', type=Path,
                     help='archived submission directory, candidate directory or IR JSON file')
    sub.add_argument('--proof-only', action='store_true')
    sub.add_argument('--launches', type=_bounded(int, 0, MAX_LAUNCHES), default=1)

    sub = command('diagnose', cmd_diagnose, 'deep diagnostics on a measured candidate (lists regions without --region)')
    sub.add_argument('candidate', type=Path, help='directory with checked.json and device/')
    sub.add_argument('--region', help='stable region ID from the region listing')
    sub.add_argument('--launches', type=_bounded(int, 1, MAX_LAUNCHES), default=3)

    sub = command('validate', cmd_validate,
                  'no model: freeze an arm\'s best candidate and rerun final validation in a new directory')
    sub.add_argument('arm', type=Path, help='search arm directory, e.g. .work/search-*/arms/serial')
    sub.add_argument('--repeats', type=_bounded(int, 1, 20), default=3)
    sub.add_argument('--cases', type=Path, metavar='FILE', help=CASES_HELP)

    sub = commands.add_parser('scale', help=SCALE_HELP, description=SCALE_HELP, add_help=False)
    sub.set_defaults(function=cmd_scale)
    sub.add_argument('rest', nargs=argparse.REMAINDER)

    sub = command('search', cmd_search, 'model-driven synthesis, then freeze and validate the winner')
    sub.add_argument('--strategy', type=lambda s: s.split(','), default=['serial'],
                     metavar='S[,S...]', help=f'any of {",".join(STRATEGIES)}; arms run one after another')
    sub.add_argument('--workers', type=_bounded(int, 1, 16), default=4,
                     help='concurrent workers for independent/shared arms (serial uses 1)')
    sub.add_argument('--feedback', choices=FEEDBACK, default='deep')
    sub.add_argument('--tokens', type=_bounded(int, 1, MAX_TOKENS), default=MAX_TOKENS,
                     help='input+output tokens per arm')
    sub.add_argument('--launches', type=_bounded(int, 0, MAX_LAUNCHES), default=MAX_LAUNCHES,
                     help='simulator launches per arm, including diagnostics')
    sub.add_argument('--seconds', type=_bounded(float, 1, MAX_SECONDS), default=MAX_SECONDS,
                     help='elapsed seconds per arm')
    sub.add_argument('--repeats', type=_bounded(int, 1, 20), default=3,
                     help='fresh fast-case samples in final validation')
    sub.add_argument('--cases', type=Path, metavar='FILE', help=CASES_HELP)
    sub.add_argument('--transport', choices=('auto', 'cf', 'openai'), default='auto',
                     help='cf = bunx cf ai run; openai = OPENAI_BASE_URL or the Workers AI REST endpoint')
    sub.add_argument('--model', help=f'model ID (default OPENAI_MODEL or {DEFAULT_MODEL})')
    sub.add_argument('--call-timeout', type=_bounded(float, 1, 3600), default=600.0)
    sub.add_argument('--max-output', type=_bounded(int, 2048, 131072), default=16384,
                     help='max_tokens per inference call (at least the 2048-token minimum output)')
    sub.add_argument('--context-tokens', type=_bounded(int, 2048, 1_000_000), default=32000,
                     help='compaction threshold for each conversation')
    return root


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] == ['scale']:  # argparse cannot pass leading options through REMAINDER
        return cmd_scale(argparse.Namespace(rest=argv[1:]))
    args = parser().parse_args(argv)
    if args.command == 'search':
        unknown = set(args.strategy) - set(STRATEGIES)
        if unknown:
            print(f'./run search: unknown strategy {", ".join(sorted(unknown))}', file=sys.stderr)
            return 2
    # SIGTERM unwinds like Ctrl-C so asyncio cancels workers and partial records land on disk.
    signal.signal(signal.SIGTERM, signal.default_int_handler)
    try:
        return args.function(args)
    except Usage as exc:
        print(f'./run {args.command}: {exc}', file=sys.stderr)
        return 2


if __name__ == '__main__':
    sys.exit(main())
