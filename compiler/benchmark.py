"""Reproducible strategy x workload pilot over the public `./run search` CLI.

One frozen plan per benchmark directory (compiler/.work/bench-NAME/): every arm
is one fresh `./run search` process with its own --work tree, the same per-arm
caps, feedback, model and final-validation protocol. Nothing is shared between
arms but read-only sources and the toolchain.

    nix develop -c bash -c 'set +x; source "$HOME/.config/spada/workers-ai.env";
        cd compiler && "$PYTHON" benchmark.py run --bench pilot --confirm-live'

Subcommands: `init` freezes the plan, `run` supervises (and resumes) the arms,
`status` shows the attempt ledger, `report` rewrites benchmark_results.json and
`table` prints markdown tables from it.

Recovery never double-spends silently. An attempt that stopped before its
search began (no `records/`) is retried automatically. A search that finished
but lost its validation is revalidated with `./run validate` (no model calls).
An attempt that spent model budget without finishing is only rerun with an
explicit `--retry-spent ARM`, within the aggregate token cap, and every attempt
stays in the report. Source changes between runs are refused unless accepted
explicitly, which is also recorded.

Credentials stay in the environment of the CLI process: this driver only tests
for their presence and redacts their values from everything it writes.
"""

import argparse
import ast
import fcntl
import hashlib
import json
import os
import platform
import re
import secrets
import shutil
import signal
import statistics
import subprocess
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parent
WORK = ROOT / '.work'
RESULTS = ROOT / 'benchmark_results.json'
QUALIFICATION = ROOT / 'qualification_results.json'
SCHEMA = 'spada-bench/1'
STRATEGIES = ('serial', 'independent', 'shared')
SPEED_KINDS = ('qualified', 'weak_signal')
CAPS = {'tokens': 500_000, 'launches': 50, 'seconds': 7200.0}
SOURCE_GLOBS = ('compiler/agentic/*.py', 'compiler/*.v', 'compiler/run', 'compiler/pyproject.toml',
                'compiler/uv.lock', 'compiler/benchmark.py', 'verif/*.v', 'verif/*.ml',
                'verif/Full.mk', 'verif/spada_bridge.py', 'flake.nix', 'flake.lock', 'nix/*.nix')
SECRET_ENV = re.compile(r'API_KEY|TOKEN|SECRET|PASSWORD|CREDENTIAL|ACCOUNT')
# Environment sets that let `./run search` resolve its endpoint (see agentic/__main__.endpoint).
CREDENTIAL_SETS = {
    'cf': (('CLOUDFLARE_ACCOUNT_ID',),),
    'openai': (('OPENAI_BASE_URL', 'OPENAI_API_KEY'), ('CLOUDFLARE_ACCOUNT_ID', 'OPENAI_API_KEY'),
               ('CLOUDFLARE_ACCOUNT_ID', 'CLOUDFLARE_API_TOKEN')),
    'auto': (('CLOUDFLARE_ACCOUNT_ID',), ('OPENAI_BASE_URL', 'OPENAI_API_KEY'),
             ('CLOUDFLARE_ACCOUNT_ID', 'OPENAI_API_KEY'), ('CLOUDFLARE_ACCOUNT_ID', 'CLOUDFLARE_API_TOKEN')),
}
POLL = 5.0
GRACE = 960.0  # in-flight simulations end within their own 900 s limit
MAX_AUTO_RETRIES = 2


class Refused(Exception):
    """The driver will not proceed; exit status 2."""


# --------------------------------------------------------------------------- utilities

def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec='seconds')


def load(path: Path):
    return json.loads(path.read_text())


def save(path: Path, value) -> None:
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n')
    tmp.replace(path)


def canonical_sha(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def tile_text(tile) -> str:
    return ','.join(map(str, tile))


def parse_tile(text: str) -> list[int]:
    try:
        values = [int(part) for part in text.split(',')]
    except ValueError:
        raise argparse.ArgumentTypeError('tile is MT,KT,NT') from None
    if len(values) != 3 or min(values) < 1:
        raise argparse.ArgumentTypeError('tile is MT,KT,NT (positive integers)')
    return values


def rel(path: Path) -> str:
    return str(Path(path).resolve().relative_to(REPO))


def source_hashes() -> dict[str, str]:
    files = sorted({p for pattern in SOURCE_GLOBS for p in REPO.glob(pattern) if p.is_file()})
    return {str(p.relative_to(REPO)): hashlib.sha256(p.read_bytes()).hexdigest() for p in files}


class Scrubber:
    """Turn local paths into repository-relative ones and redact secrets; refuse leaks."""

    def __init__(self, environ=None):
        env = os.environ if environ is None else environ
        self.secrets = sorted({v for k, v in env.items() if SECRET_ENV.search(k) and len(v) >= 6},
                              key=len, reverse=True)
        home = str(Path.home())
        self.user = Path(home).name
        self.replace = [(str(REPO) + '/', ''), (str(REPO), '.'), (home, '~')]

    def text(self, value: str) -> str:
        for secret in self.secrets:
            value = value.replace(secret, '[REDACTED]')
        for old, new in self.replace:
            value = value.replace(old, new)
        return value

    def __call__(self, value):
        if isinstance(value, str):
            return self.text(value)
        if isinstance(value, list):
            return [self(v) for v in value]
        if isinstance(value, dict):
            return {self.text(str(k)): self(v) for k, v in value.items()}
        return value

    def leaks(self, text: str) -> list[str]:
        found = [label for label, needle in (('home path', str(Path.home())), ('/home/', '/home/'),
                                             ('repository path', str(REPO)))
                 if needle in text]
        if len(self.user) >= 3 and re.search(rf'(?<![A-Za-z0-9]){re.escape(self.user)}(?![A-Za-z0-9])', text):
            found.append('username')
        if any(secret in text for secret in self.secrets):
            found.append('credential')
        return found


def clip(value, n: int = 500):
    return value[:n] + '…' if isinstance(value, str) and len(value) > n else value


# --------------------------------------------------------------------------- plan

def arm_ids(plan: dict) -> list[str]:
    return [arm['id'] for arm in plan['arms']]


def final_cases() -> list[str]:
    """oracle.FINAL_CASES read from source (this driver never imports the numpy-based package)."""
    tree = ast.parse((ROOT / 'agentic' / 'oracle.py').read_text())
    for node in tree.body:
        target = node.target if isinstance(node, ast.AnnAssign) else \
            node.targets[0] if isinstance(node, ast.Assign) and len(node.targets) == 1 else None
        if isinstance(target, ast.Name) and target.id == 'FINAL_CASES':
            return list(ast.literal_eval(node.value))
    raise Refused('agentic/oracle.py has no literal FINAL_CASES')


def sealed_cases() -> list[str]:
    """Same shape as evaluate.sealed_cases(): every named case plus fresh 64-bit seeds."""
    return [*final_cases(), f'random:{secrets.randbits(64)}', f'bits:{secrets.randbits(64)}']


def cases_file(bench: Path, workload: str) -> Path:
    return bench / f'cases-{workload}.json'


def frozen_large(args) -> tuple[list[int], str, dict | None]:
    qualification = None
    if QUALIFICATION.is_file():
        frozen = load(QUALIFICATION).get('frozen') or {}
        qualification = {'tile': frozen.get('tile'), 'kind': frozen.get('kind'),
                         'repeats': frozen.get('repeats'), 'sha256': hashlib.sha256(QUALIFICATION.read_bytes()).hexdigest()}
    large = args.large
    if large is None:
        if not qualification or not qualification['tile']:
            raise Refused(f'no frozen.tile in {QUALIFICATION.name}; pass --large MT,KT,NT')
        large = list(qualification['tile'])
    elif qualification and qualification['tile'] and list(qualification['tile']) != large:
        raise Refused(f'--large {tile_text(large)} differs from the frozen workload '
                      f'{tile_text(qualification["tile"])} in {QUALIFICATION.name}')
    kind = (qualification or {}).get('kind') or 'unqualified'
    return large, kind, qualification


def workload_entry(tile, kind) -> dict:
    return {'tile': list(tile), 'kind': kind, 'global_mkn': [2 * v for v in tile]}


def make_plan(args) -> dict:
    small_only = getattr(args, 'small_only', False)
    if small_only:
        large, large_kind, qualification = None, None, None
    else:
        large, large_kind, qualification = frozen_large(args)
        if large == args.small:
            raise Refused('the larger workload must differ from the small one')
    budgets = {'tokens': args.tokens, 'launches': args.launches, 'seconds': args.seconds}
    for key, cap in CAPS.items():
        if not 0 < budgets[key] <= cap:
            raise Refused(f'--{key} must be in (0, {cap}]')
    workloads = {'small': workload_entry(args.small, 'debug')}
    if not small_only:
        workloads['large'] = workload_entry(large, large_kind)
    # Drawn once per workload and passed to every arm: identical sealed validation inputs.
    sealed = {name: sealed_cases() for name in workloads}
    arms = make_arms(workloads, args.strategies, args.workers)
    plan = {
        'schema': SCHEMA, 'created': now(), 'name': args.bench,
        'workloads': workloads, 'qualification': qualification, 'arms': arms,
        'pending_large': small_only, 'sealed_cases': sealed,
        'budgets_per_arm': budgets, 'aggregate_token_cap': budgets['tokens'] * len(arms),
        'feedback': args.feedback, 'repeats': args.repeats, 'transport': args.transport,
        'model': args.model, 'call_timeout': args.call_timeout, 'max_output': args.max_output,
        'context_tokens': args.context_tokens,
        'concurrency': {'parallel': args.parallel, 'arm_memory_max': args.arm_memory,
                        'aggregate_memory_max': args.total_memory, 'tasks_max': 8192,
                        'validation_allowance_s': args.validation_allowance},
    }
    plan['plan_sha256'] = canonical_sha({k: v for k, v in plan.items() if k != 'created'})
    return plan


def make_arms(workloads: dict, strategies: list[str], workers: int) -> list[dict]:
    return [{'id': f'{name}-{strategy}', 'workload': name, 'tile': w['tile'], 'strategy': strategy,
             'workers': 1 if strategy == 'serial' else workers}
            for name, w in workloads.items() for strategy in strategies]


def search_argv(plan: dict, arm: dict, work: Path) -> list[str]:
    argv = ['search', '--strategy', arm['strategy'],
            '--tile', tile_text(arm['tile']), '--feedback', plan['feedback'],
            '--tokens', str(plan['budgets_per_arm']['tokens']),
            '--launches', str(plan['budgets_per_arm']['launches']),
            '--seconds', str(plan['budgets_per_arm']['seconds']),
            '--repeats', str(plan['repeats']), '--transport', plan['transport'],
            '--call-timeout', str(plan['call_timeout']), '--max-output', str(plan['max_output']),
            '--context-tokens', str(plan['context_tokens']),
            '--cases', str(cases_file(work.parent.parent, arm['workload'])), '--work', str(work)]
    if arm['strategy'] != 'serial':  # the CLI always runs serial with one worker
        argv[3:3] = ['--workers', str(arm['workers'])]
    if plan['model']:
        argv += ['--model', plan['model']]
    return argv


def validate_argv(plan: dict, arm: dict, arm_dir: Path, work: Path) -> list[str]:
    return ['validate', str(arm_dir), '--repeats', str(plan['repeats']), '--tile', tile_text(arm['tile']),
            '--cases', str(cases_file(work.parent.parent, arm['workload'])), '--work', str(work)]


# --------------------------------------------------------------------------- evidence

def manifest_step(work: Path, strategy: str) -> dict | None:
    path = work / 'manifest.json'
    if not path.is_file():
        return None
    try:
        steps = load(path).get('steps') or {}
    except ValueError:
        return None
    step = steps.get(strategy) or steps.get('arm')
    return step if isinstance(step, dict) else None


def classify(attempt: dict, strategy: str) -> str:
    """complete | not_started | needs_validation | spent_incomplete | freeze_failed | validation_failed."""
    work = REPO / attempt['work']
    step = manifest_step(work, strategy)
    if step is not None and step.get('error'):
        # The CLI records a run error (endpoint/protocol) and may still write a verdict:
        # the arm did not finish under equal conditions, so it is spent but incomplete.
        return 'spent_incomplete'
    if step is not None and step.get('freeze_error'):
        return 'freeze_failed'
    if step is not None and 'verdict' in step:
        return 'complete'
    if attempt['kind'] == 'validate':
        return 'validation_failed'
    arm_dir = work / 'arms' / strategy
    if not (arm_dir / 'records').exists():
        return 'not_started'
    # `winner` is recorded once the search returned normally and before validation; a SIGTERM
    # during validation sets `interrupted` but the search itself is finished.
    search = load(arm_dir / 'search.json') if (arm_dir / 'search.json').is_file() else None
    if step is not None and 'winner' in step and search is not None and not search.get('error'):
        return 'needs_validation'
    return 'spent_incomplete'


def spend(arm_dir: Path) -> dict:
    """Model and launch spend of one search attempt, from search.json or the raw records."""
    path = arm_dir / 'search.json'
    if path.is_file():
        stats = load(path).get('stats') or {}
        tokens, launches = stats.get('tokens') or {}, stats.get('launches') or {}
        return {'source': 'search.json', 'tokens_used': tokens.get('used'), 'input': tokens.get('input'),
                'output': tokens.get('output'), 'unknown_usage_calls': tokens.get('unknown_usage_calls'),
                'model_calls': stats.get('inference_calls'), 'launches': launches.get('used')}
    out = {'source': 'records', 'tokens_used': 0, 'input': 0, 'output': 0, 'unknown_usage_calls': 0,
           'model_calls': 0, 'launches': None}
    if not (arm_dir / 'records').exists():
        return {**out, 'source': 'none'}
    for log in sorted((arm_dir / 'records' / 'workers').glob('*/requests.jsonl')):
        reserved = {}
        for line in log.read_text(errors='replace').splitlines():
            try:
                entry = json.loads(line)
            except ValueError:
                continue
            if entry.get('kind') == 'request':
                out['model_calls'] += 1
                reserved[entry.get('call')] = entry.get('reserved_tokens') or 0
            elif entry.get('kind') == 'response':
                usage = entry.get('usage') or {}
                p, c = usage.get('prompt_tokens'), usage.get('completion_tokens')
                charge = reserved.pop(entry.get('call'), 0)
                if isinstance(p, int) and isinstance(c, int):
                    out['input'] += p
                    out['output'] += c
                    out['tokens_used'] += p + c
                else:
                    out['unknown_usage_calls'] += 1
                    out['tokens_used'] += charge
        # Requests without a response may have run: charge their reservation (upper bound).
        out['unknown_usage_calls'] += len(reserved)
        out['tokens_used'] += sum(reserved.values())
    events = arm_dir / 'records' / 'events.jsonl'
    if events.is_file():
        out['launches'] = sum('"kind": "launch"' in line for line in events.read_text(errors='replace').splitlines())
    return out


def tokens_spent(state: dict) -> int:
    return sum((a.get('spend') or {}).get('tokens_used') or 0
               for arm in state['arms'].values() for a in arm['attempts'])


# --------------------------------------------------------------------------- supervision

class Child:
    """One `./run` process in its own session, optionally in a limited systemd scope."""

    def __init__(self, attempt: dict, popen: subprocess.Popen | None, limit: float,
                 started: float | None = None):
        self.attempt, self.popen, self.limit = attempt, popen, limit
        self.started = time.monotonic() if started is None else started
        self.term_sent: float | None = None
        self.cgroup = None

    @property
    def unit(self) -> str | None:
        return self.attempt.get('unit')

    def alive(self) -> bool:
        if self.popen is not None:
            return self.popen.poll() is None
        return unit_active(self.unit) if self.unit else pid_alive(self.attempt.get('pid'), self.attempt.get('pid_start'))

    def _own_pid(self) -> int | None:
        pid = self.attempt.get('pid')
        # Never signal a PID that has been reused by an unrelated process.
        return pid if pid_alive(pid, self.attempt.get('pid_start')) else None

    def terminate(self, reason: str) -> None:
        if self.term_sent is None:
            self.term_sent = time.monotonic()
            self.attempt['killed_by'] = reason
            if pid := self._own_pid():
                try:  # uv forwards SIGTERM to the Python CLI, which records a partial manifest
                    os.kill(pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass

    def kill(self) -> None:
        if self.unit and self.alive():
            subprocess.run(['systemctl', '--user', 'kill', '--signal=SIGKILL', f'{self.unit}.scope'],
                           capture_output=True, timeout=60)
        if pid := self._own_pid():
            try:
                os.killpg(pid, signal.SIGKILL)
            except (ProcessLookupError, PermissionError):
                pass

    def sample(self) -> None:
        if self.cgroup is None and self.unit:
            out = subprocess.run(['systemctl', '--user', 'show', '-P', 'ControlGroup', f'{self.unit}.scope'],
                                 capture_output=True, text=True, timeout=30).stdout.strip()
            # The scope may not exist yet on the first polls; keep trying.
            if out:
                self.cgroup = Path('/sys/fs/cgroup' + out)
        if self.cgroup:
            try:
                peak = int((self.cgroup / 'memory.peak').read_text())
                self.attempt['memory_peak_mb'] = max(self.attempt.get('memory_peak_mb') or 0, peak >> 20)
                events = dict(line.split() for line in (self.cgroup / 'memory.events').read_text().splitlines())
                self.attempt['oom_kills'] = int(events.get('oom_kill', 0))
            except (OSError, ValueError):
                pass


def pid_start(pid: int) -> str | None:
    """Start time of a live (non-zombie) process, to tell it apart from a reused PID."""
    try:
        fields = Path(f'/proc/{pid}/stat').read_text().rsplit(')', 1)[1].split()
    except (OSError, IndexError):
        return None
    return None if fields[0] in ('Z', 'X') else fields[19]


def pid_alive(pid, start) -> bool:
    return bool(pid) and pid_start(pid) == start


def unit_active(unit: str) -> bool:
    out = subprocess.run(['systemctl', '--user', 'is-active', f'{unit}.scope'],
                         capture_output=True, text=True, timeout=30).stdout.strip()
    return out in ('active', 'activating', 'deactivating')


def systemd_ok() -> bool:
    return shutil.which('systemd-run') is not None and subprocess.run(
        ['systemctl', '--user', 'is-system-running'], capture_output=True, timeout=30).returncode in (0, 1)


class Driver:
    def __init__(self, bench: Path, cli: Path, *, limits: bool = True, poll: float = POLL,
                 grace: float = GRACE, environ=None, preflight: bool = True,
                 output: Path | None = None, arms: list[str] | None = None):
        self.bench, self.cli, self.output = bench, cli, output
        self.plan = load(bench / 'plan.json')
        self.state_path = bench / 'state.json'
        self.state = load(self.state_path)
        self.poll, self.grace = poll, grace
        self.environ = dict(os.environ if environ is None else environ)
        self.limits = limits and systemd_ok()
        self.do_preflight = preflight
        self.children: dict[str, Child] = {}
        self.stopping = False
        self.aborted = False
        self.peak_running = 0
        self.slice = f'spadabench_{re.sub(r"[^A-Za-z0-9]", "_", self.plan["name"])}'
        self.parallel = self.plan['concurrency']['parallel']
        self.selected = arms or arm_ids(self.plan)
        if unknown := set(self.selected) - set(arm_ids(self.plan)):
            raise Refused(f'unknown arm(s) {", ".join(sorted(unknown))}')

    def persist(self) -> None:
        """Rewrite the sanitized results after every state change; a refusal never stops the arms."""
        if self.output is None:
            return
        try:
            write_report(self.bench, self.output, Scrubber(self.environ))
        except (Refused, OSError, ValueError) as exc:
            self.log(f'results not written: {exc}')

    # -- ledger --------------------------------------------------------

    def write_state(self) -> None:
        save(self.state_path, self.state)

    def arm(self, arm_id: str) -> dict:
        return next(a for a in self.plan['arms'] if a['id'] == arm_id)

    def log(self, message: str) -> None:
        line = f'[{now()}] {message}'
        print(line, file=sys.stderr, flush=True)
        with (self.bench / 'driver.log').open('a') as f:
            f.write(line + '\n')

    # -- preflight -----------------------------------------------------

    def preflight(self, record: bool = True) -> dict:
        """Check the environment, freeze tool versions/sources/public prompts on the first run."""
        if self.cli == ROOT / 'run':
            missing = [tool for tool in ('rocq', 'cslc', 'cs_python', 'uv') if shutil.which(tool) is None]
            if missing or not self.environ.get('PYTHON'):
                raise Refused(f'run inside `nix develop` (missing: {", ".join(missing) or "PYTHON"})')
            if record and not credentials_ok(self.plan['transport'], self.environ):
                raise Refused(f'no model credentials for transport {self.plan["transport"]} in the environment; '
                              'source the approved env file')
        self.run_cli(['--help'], 'help')  # one uv sync before concurrent arms
        prompts = {}
        for name, workload in self.plan['workloads'].items():
            out = self.run_cli(['public', '--tile', tile_text(workload['tile']),
                                '--feedback', self.plan['feedback']], f'public-{name}')
            prompts[name] = hashlib.sha256(out.encode()).hexdigest()
        frozen = {'sources': source_hashes(), 'public_prompt_sha256': prompts}
        frozen['sha256'] = canonical_sha(frozen)
        if not record:
            return {'frozen': frozen, 'environment': environment(self.environ),
                    'credentials_present': credentials_ok(self.plan['transport'], self.environ),
                    'cli_argv': {arm['id']: search_argv(self.plan, arm, self.bench / 'runs' / f'{arm["id"]}-aN')
                                 for arm in self.plan['arms']}}
        first = self.state.get('frozen')
        if first is None:
            self.state['frozen'] = frozen
            self.state['environment'] = environment(self.environ)
        elif first['sha256'] != frozen['sha256']:
            old_prompts = first['public_prompt_sha256']
            changed = sorted(k for k in {*first['sources'], *frozen['sources']}
                             if first['sources'].get(k) != frozen['sources'].get(k))
            if any(old_prompts[k] != prompts.get(k) for k in old_prompts):
                changed.append('public prompt/tools')
            if changed:
                if not self.state.get('accept_change'):
                    raise Refused('benchmark inputs changed since the first run: ' + ', '.join(changed)
                                  + '; rerun with --accept-source-change to continue (recorded)')
                self.state.setdefault('source_changes', []).append({'time': now(), 'changed': changed,
                                                                   'sha256': frozen['sha256']})
                self.state['frozen'] = frozen
                self.state['frozen_current'] = frozen
            else:
                # A new workload (plan extension) added its public prompt hash; freeze it now.
                self.state['frozen'] = frozen
        self.state.pop('accept_change', None)
        self.write_state()
        return frozen

    def run_cli(self, argv: list[str], label: str) -> str:
        proc = subprocess.run([str(self.cli), *argv], capture_output=True, text=True, timeout=1800,
                              cwd=ROOT, env=self.child_env(self.bench / 'tmp' / label))
        if proc.returncode != 0:
            raise Refused(f'`./run {" ".join(argv)}` exited {proc.returncode}: {clip(proc.stderr[-800:], 800)}')
        return proc.stdout

    def child_env(self, tmp: Path, *, secrets: bool = False) -> dict:
        tmp.mkdir(parents=True, exist_ok=True)
        base = self.environ if secrets else {k: v for k, v in self.environ.items() if not SECRET_ENV.search(k)}
        return {**base, 'TMPDIR': str(tmp), 'PYTHONUNBUFFERED': '1'}

    # -- launching -----------------------------------------------------

    def start(self, arm_id: str, kind: str, source: dict | None = None) -> None:
        arm, record = self.arm(arm_id), self.state['arms'][arm_id]
        n = len(record['attempts']) + 1
        tag = f'{arm_id}-a{n}' + ('-validate' if kind == 'validate' else '')
        work = self.bench / 'runs' / tag
        if kind == 'search':
            argv = search_argv(self.plan, arm, work)
            limit = self.plan['budgets_per_arm']['seconds'] + self.plan['concurrency']['validation_allowance_s'] + 1800
        else:
            argv = validate_argv(self.plan, arm, REPO / source['work'] / 'arms' / arm['strategy'], work)
            limit = self.plan['concurrency']['validation_allowance_s'] + 1800
        log = self.bench / 'logs' / f'{tag}.log'
        log.parent.mkdir(exist_ok=True)
        attempt = {'n': n, 'kind': kind, 'source_attempt': source['n'] if source else None,
                   'work': rel(work), 'log': rel(log), 'argv': ['./run', *argv], 'started': now(),
                   'finished': None, 'wall_s': None, 'exit': None, 'status': 'running', 'killed_by': None,
                   'unit': None, 'pid': None}
        cmd = [str(self.cli), *argv]
        if self.limits:
            conc = self.plan['concurrency']
            attempt['unit'] = f'{self.slice}_{re.sub(r"[^A-Za-z0-9]", "_", tag)}'
            cmd = ['systemd-run', '--user', '--scope', '--quiet', f'--unit={attempt["unit"]}',
                   f'--slice={self.slice}.slice', '-p', f'MemoryMax={conc["arm_memory_max"]}',
                   '-p', 'MemorySwapMax=0', '-p', f'TasksMax={conc["tasks_max"]}', '--', *cmd]
        record['attempts'].append(attempt)
        record['status'] = 'running'
        self.write_state()  # the attempt is on disk before any process can spend budget
        with log.open('ab') as out:
            popen = subprocess.Popen(cmd, cwd=ROOT, stdin=subprocess.DEVNULL, stdout=out,
                                     stderr=subprocess.STDOUT,
                                     env=self.child_env(self.bench / 'tmp' / tag, secrets=kind == 'search'),
                                     start_new_session=True)
        attempt['pid'], attempt['pid_start'] = popen.pid, pid_start(popen.pid)
        self.write_state()
        self.children[arm_id] = Child(attempt, popen, limit)
        self.peak_running = max(self.peak_running, len(self.children))
        attempt['concurrent_arms'] = len(self.children)
        for child in self.children.values():
            child.attempt['concurrent_arms'] = max(child.attempt.get('concurrent_arms') or 0, len(self.children))
        self.log(f'{arm_id}: attempt {n} ({kind}) started -> {attempt["work"]}')

    def adopt(self) -> None:
        """Supervise attempts left running by a previous driver instead of launching duplicates."""
        for arm_id, record in self.state['arms'].items():
            for attempt in record['attempts']:
                if attempt['status'] != 'running':
                    continue
                limit = (self.plan['budgets_per_arm']['seconds'] if attempt['kind'] == 'search' else 0) \
                    + self.plan['concurrency']['validation_allowance_s'] + 1800
                elapsed = max(0.0, time.time() - datetime.fromisoformat(attempt['started']).timestamp())
                child = Child(attempt, None, limit, started=time.monotonic() - elapsed)
                if child.alive():
                    self.children[arm_id] = child
                    self.log(f'{arm_id}: adopting live attempt {attempt["n"]}')
                else:
                    self.finish(arm_id, child, None)

    def finish(self, arm_id: str, child: Child, code: int | None) -> None:
        attempt, record, arm = child.attempt, self.state['arms'][arm_id], self.arm(arm_id)
        attempt['exit'] = code
        attempt['finished'] = now()
        attempt['wall_s'] = round(time.monotonic() - child.started, 1) if child.popen else None
        if attempt['kind'] == 'search':
            attempt['spend'] = spend(REPO / attempt['work'] / 'arms' / arm['strategy'])
        status = classify(attempt, arm['strategy'])
        if code == 2 and status == 'not_started':
            status = 'usage_error'
            self.aborted = True
        attempt['status'] = status
        record['status'] = status
        if status == 'usage_error':
            record['usage_error_in_run'] = True
        self.write_state()
        self.log(f'{arm_id}: attempt {attempt["n"]} ended exit={code} status={status}')
        self.persist()

    def next_action(self, arm_id: str, retry_spent: set[str]) -> tuple[str, dict | None] | None:
        record = self.state['arms'][arm_id]
        attempts = record['attempts']
        if not attempts:
            return 'search', None
        last = attempts[-1]
        status = last['status']
        if status == 'not_started':
            fresh = sum(a['status'] == 'not_started' for a in attempts)
            return ('search', None) if fresh <= MAX_AUTO_RETRIES else None
        if status == 'usage_error':  # nothing was spent; a later run retries once the cause is fixed
            return ('search', None) if not record.get('usage_error_in_run') else None
        if status == 'needs_validation':
            return 'validate', last
        if status == 'validation_failed':
            source = next(a for a in reversed(attempts) if a['kind'] == 'search')
            tries = sum(a['kind'] == 'validate' and a['source_attempt'] == source['n'] for a in attempts)
            return ('validate', source) if tries <= MAX_AUTO_RETRIES else None
        if status in ('spent_incomplete', 'freeze_failed') and arm_id in retry_spent \
                and not record.get('retried_in_run'):
            # committed_tokens already includes this retry's full budget, so any negative
            # remainder means the aggregate cap would be exceeded.
            remaining = self.plan['aggregate_token_cap'] - tokens_spent(self.state) - \
                self.committed_tokens(retry_spent)
            if remaining < 0:
                self.log(f'{arm_id}: not rerun; spent plus committed budgets exceed the aggregate cap by {-remaining}')
                return None
            record['retried_in_run'] = True
            record.setdefault('spent_retries', 0)
            record['spent_retries'] += 1
            return 'search', None
        return None

    def committed_tokens(self, retry_spent: set[str]) -> int:
        """Budget already promised: running searches, arms still due a search, granted retries."""
        budget = self.plan['budgets_per_arm']['tokens']
        total = 0
        for arm_id in arm_ids(self.plan):
            record = self.state['arms'][arm_id]
            attempts = record['attempts']
            if not attempts:
                total += budget
                continue
            if any(a['status'] == 'running' and a['kind'] == 'search' for a in attempts):
                total += budget
                continue
            last = attempts[-1]['status']
            if last in ('not_started', 'usage_error'):
                total += budget
            elif last in ('spent_incomplete', 'freeze_failed') and arm_id in retry_spent \
                    and not record.get('retried_in_run'):
                total += budget
        return total

    # -- main loop -----------------------------------------------------

    def run(self, retry_spent: set[str]) -> int:
        unknown = retry_spent - set(arm_ids(self.plan))
        if unknown:
            raise Refused(f'unknown arm(s) {", ".join(sorted(unknown))}')
        for record in self.state['arms'].values():
            record.pop('retried_in_run', None)
            record.pop('usage_error_in_run', None)
        self.adopt()
        if self.do_preflight:
            self.preflight()
        if self.limits:
            conc = self.plan['concurrency']
            subprocess.run(['systemctl', '--user', 'set-property', '--runtime', f'{self.slice}.slice',
                            f'MemoryMax={conc["aggregate_memory_max"]}', 'MemorySwapMax=0'],
                           capture_output=True, timeout=60, check=True)
        self.state.setdefault('runs', []).append({'started': now(), 'retry_spent': sorted(retry_spent),
                                                  'arms': self.selected,
                                                  'resource_limits': 'systemd scope' if self.limits else 'none'})
        self.write_state()
        self.persist()
        previous = {signal.SIGTERM: signal.getsignal(signal.SIGTERM), signal.SIGINT: signal.getsignal(signal.SIGINT)}

        def stop(signum, frame):
            if not self.stopping:
                self.log(f'signal {signum}: stopping arms (partial records are kept)')
            self.stopping = True

        for sig in previous:
            signal.signal(sig, stop)
        try:
            while True:
                self.reap()
                if self.stopping:
                    for child in self.children.values():
                        child.terminate('stop')
                    if not self.children:
                        break
                else:
                    if not self.aborted:
                        for arm_id in self.selected:
                            if len(self.children) >= self.parallel:
                                break
                            if arm_id in self.children:
                                continue
                            action = self.next_action(arm_id, retry_spent)
                            if action:
                                self.start(arm_id, *action)
                    if not self.children:
                        break
                time.sleep(self.poll)
        finally:
            for sig, handler in previous.items():
                signal.signal(sig, handler)
            if self.limits and not self.children:
                subprocess.run(['systemctl', '--user', 'stop', f'{self.slice}.slice'],
                               capture_output=True, timeout=120)
            self.state['runs'][-1]['finished'] = now()
            self.state['runs'][-1]['peak_concurrent_arms'] = self.peak_running
            self.write_state()
        if self.aborted:
            self.log('a CLI usage/environment error stopped scheduling; see the attempt log')
        return 130 if self.stopping else 2 if self.aborted else 0

    def reap(self) -> None:
        for arm_id, child in list(self.children.items()):
            if self.limits:
                child.sample()
            if child.alive():
                elapsed = time.monotonic() - child.started
                if elapsed > child.limit:
                    child.terminate('watchdog')
                if child.term_sent is not None and time.monotonic() - child.term_sent > self.grace:
                    child.kill()
                continue
            code = child.popen.wait() if child.popen else None
            if child.unit:  # stragglers in detached sessions die with the scope
                subprocess.run(['systemctl', '--user', 'stop', f'{child.unit}.scope'],
                               capture_output=True, timeout=120)
            del self.children[arm_id]
            self.finish(arm_id, child, code)


def credentials_ok(transport: str, environ) -> bool:
    return any(all(environ.get(k) for k in names) for names in CREDENTIAL_SETS[transport])


def sdk_image() -> str | None:
    """Basename of the simulator container image the SDK wrappers use (no store path)."""
    cslc = shutil.which('cslc')
    if cslc is None:
        return None
    images = sorted(Path(cslc).resolve().parent.parent.glob('libexec/*/*.sif'))
    return images[0].name if len(images) == 1 else None


def environment(environ) -> dict:
    def version(argv):
        try:
            out = subprocess.run(argv, capture_output=True, text=True, timeout=300)
            return (out.stdout or out.stderr).strip().splitlines()[0][:200] if out.returncode == 0 else None
        except (OSError, subprocess.SubprocessError, IndexError):
            return None
    mem = None
    try:
        mem = round(int(re.search(r'MemTotal:\s+(\d+)', Path('/proc/meminfo').read_text()).group(1)) / 2**20, 1)
    except (OSError, AttributeError):
        pass
    pyproject = (ROOT / 'pyproject.toml').read_text()
    spada = re.search(r'spada/archive/([0-9a-f]{40})', pyproject)
    return {
        'os': platform.system(), 'kernel': platform.release(), 'machine': platform.machine(),
        'cpus': os.cpu_count(), 'memory_gb': mem, 'driver_python': platform.python_version(),
        'tools': {'rocq': version(['rocq', '--version']), 'uv': version(['uv', '--version']),
                  'nix_python': version([environ['PYTHON'], '--version']) if environ.get('PYTHON') else None},
        'cerebras_sdk_image': sdk_image(),
        'cerebras_sdk_nix_version': (m.group(1) if (m := re.search(r'version = "([^"]+)"',
                                     (REPO / 'nix' / 'cerebras-sdk.nix').read_text())) else None)
        if (REPO / 'nix' / 'cerebras-sdk.nix').is_file() else None,
        'spada_commit': spada.group(1) if spada else None,
        'flake_lock_sha256': hashlib.sha256((REPO / 'flake.lock').read_bytes()).hexdigest()
        if (REPO / 'flake.lock').is_file() else None,
        'uv_lock_sha256': hashlib.sha256((ROOT / 'uv.lock').read_bytes()).hexdigest(),
        'credentials': 'present in the CLI environment only; never recorded',
    }


# --------------------------------------------------------------------------- report

CANDIDATE_KEYS = ('id', 'worker', 'trajectory', 'parent', 'status', 'proved', 'validated', 'cycles',
                  'duplicate_of', 'submitted_s')
STAT_KEYS = ('inference_calls', 'failed_calls', 'tool_calls', 'invalid_calls', 'tool_errors',
             'compactions', 'sessions', 'trajectories', 'submissions', 'proved', 'qualifying',
             'proof_rate', 'first_proved_s')


def scalars(value, depth: int = 0):
    """Numbers, booleans, short strings and nested dicts of them (Campaign stats are free-form)."""
    if isinstance(value, dict) and depth < 3:
        return {k: s for k, v in value.items() if (s := scalars(v, depth + 1)) is not None}
    if isinstance(value, (bool, int, float)) or value is None:
        return value
    if isinstance(value, str) and len(value) <= 200:
        return value
    return None


def search_summary(arm_dir: Path, step: dict | None) -> dict:
    result = load(arm_dir / 'search.json') if (arm_dir / 'search.json').is_file() else {}
    stats = result.get('stats') or (step or {}).get('stats') or {}
    candidates = result.get('candidates') or []
    statuses = Counter(str(c.get('status')) for c in candidates)
    return {
        'stop_reason': result.get('stop_reason') or (step or {}).get('stop_reason'),
        'error': clip(result.get('error') or (step or {}).get('error')),
        'slot_outcomes': result.get('slot_outcomes'),
        'tokens': stats.get('tokens'), 'launches': stats.get('launches'), 'seconds': stats.get('seconds'),
        **{k: stats.get(k) for k in STAT_KEYS},
        'candidate_status_counts': dict(sorted(statuses.items())),
        'proof_failures': sum(not c.get('proved') for c in candidates),
        'best_id': result.get('best_id'),
        'campaign': scalars((step or {}).get('campaign')),
        'candidates': [{k: c.get(k) for k in CANDIDATE_KEYS} for c in candidates[:300]],
        'candidates_omitted': max(0, len(candidates) - 300),
    }


def validation_summary(work: Path, step: dict) -> dict:
    report = step.get('report') or {}
    implementations = report.get('implementations') or {}
    sims = len(list(work.glob('validation/**/device/runs/*')))
    out = {
        'verdict': step.get('verdict'), 'claim': report.get('claim'),
        'fastest_compatible': report.get('fastest_compatible'),
        'median_speedup': report.get('median_speedup'), 'clear_win': report.get('clear_win'),
        'cases': report.get('cases'), 'simulator_runs': sims,
        'winner': {k: (step.get('winner') or {}).get(k) for k in ('ir_hash', 'checked_sha256', 'search_cycles')}
        if step.get('winner') else None,
        'freeze_error': clip(step.get('freeze_error')),
        'implementations': {}}
    for label, entry in implementations.items():
        samples = entry.get('samples') or []
        out['implementations'][label] = {
            **{k: entry.get(k) for k in ('status', 'proved', 'validated', 'cycles')},
            'samples': samples,
            'spread': (max(samples) - min(samples)) / statistics.median(samples) if len(samples) > 1 else None}
    return out


def speed_label(plan: dict, arm: dict, validation: dict | None, search: dict | None) -> dict:
    kind = plan['workloads'][arm['workload']]['kind']

    def no(label: str) -> dict:
        return {'qualifying': False, 'label': label, 'workload_kind': kind}

    if (search or {}).get('error'):
        label = no('search ended with a run error: no speed claim')
        validation = validation or {}
    elif validation is None:
        return no('no final validation recorded')
    elif validation.get('freeze_error'):
        label = no('winner could not be frozen: no speed claim')
    else:
        claim = validation.get('claim')
        candidate = (validation.get('implementations') or {}).get('candidate')
        if validation['winner'] is None:
            label = no('no verified implementation')
        elif not (candidate and candidate.get('validated')):
            label = no(f'winner failed fresh validation ({(candidate or {}).get("status")})')
        elif validation['fastest_compatible'] is None:
            label = no('no compatible baseline: no speed claim')
        elif claim not in ('win', 'tie', 'loss'):
            label = no(f'no speed claim ({claim})')
        elif kind not in (*SPEED_KINDS, 'debug'):
            label = no(f'{claim} on a {kind} workload (non-ranking)')
        else:
            label = {'qualifying': True, 'label': claim, 'median_speedup': validation['median_speedup'],
                     'clear_win': validation['clear_win'], 'workload_kind': kind}
    if not label['qualifying']:
        timings = [{'id': c['id'], 'cycles': c['cycles'], 'status': c['status'], 'proved': c['proved'],
                    'validated': c['validated'], 'samples': 1}
                   for c in (search or {}).get('candidates', []) if c.get('cycles')]
        candidate = (validation.get('implementations') or {}).get('candidate')
        if candidate and candidate.get('samples'):
            timings.append({'id': 'frozen-winner-fresh', 'status': candidate.get('status'),
                            'cycles': candidate.get('cycles'), 'samples': candidate.get('samples')})
        label['nonqualifying_timing_samples'] = timings
    return label


def arm_report(plan: dict, state: dict, arm: dict) -> dict:
    record = state['arms'][arm['id']]
    attempts = []
    for a in record['attempts']:
        attempts.append({k: a.get(k) for k in ('n', 'kind', 'source_attempt', 'work', 'argv', 'started',
                                               'finished', 'wall_s', 'exit', 'status', 'killed_by',
                                               'concurrent_arms', 'memory_peak_mb', 'oom_kills', 'spend')})
    search_attempt = next((a for a in reversed(record['attempts']) if a['kind'] == 'search'
                           and a['status'] in ('complete', 'needs_validation', 'validation_failed',
                                               'spent_incomplete', 'freeze_failed')), None)
    # A run error or freeze failure still carries a CLI report; keep it as nonqualifying evidence.
    final = None
    for a in reversed(record['attempts']):
        step = manifest_step(REPO / a['work'], arm['strategy'])
        if step and any(k in step for k in ('report', 'verdict', 'freeze_error')):
            final = a
            break
    out = {'id': arm['id'], 'workload': arm['workload'], 'tile': arm['tile'], 'strategy': arm['strategy'],
           'workers': arm['workers'], 'status': record['status'], 'attempts': attempts,
           'retried_after_spend': bool(record.get('spent_retries')),
           # An OOM kill inside a scope can surface as a failed proof or simulation in the arm.
           'resource_limited': any((a.get('oom_kills') or 0) > 0 for a in record['attempts'])}
    search = validation = None
    if search_attempt is not None:
        work = REPO / search_attempt['work']
        search = search_summary(work / 'arms' / arm['strategy'], manifest_step(work, arm['strategy']))
        spent = search_attempt.get('spend') or {}
        if search['tokens'] is None and spent:  # unfinished search: spend recovered from raw records
            search['tokens'] = {'used': spent.get('tokens_used'), 'input': spent.get('input'),
                                'output': spent.get('output'), 'unknown_usage_calls': spent.get('unknown_usage_calls'),
                                'source': spent.get('source')}
            search['launches'] = {'used': spent.get('launches'), 'source': spent.get('source')}
            search['inference_calls'] = spent.get('model_calls')
    if final is not None:
        work = REPO / final['work']
        validation = validation_summary(work, manifest_step(work, arm['strategy']))
        validation['attempt'] = final['n']
    out['search'], out['validation'] = search, validation
    out['speed'] = speed_label(plan, arm, validation, search)
    out['tokens_all_attempts'] = sum((a.get('spend') or {}).get('tokens_used') or 0 for a in record['attempts'])
    return out


def endpoint_of(state: dict, plan: dict) -> dict | None:
    seen = []
    for record in state['arms'].values():
        for a in record['attempts']:
            path = REPO / a['work'] / 'manifest.json'
            if path.is_file():
                settings = load(path).get('settings') or {}
                if settings.get('endpoint') and settings['endpoint'] not in seen:
                    seen.append(settings['endpoint'])
    return {'resolved': seen[0] if len(seen) == 1 else seen or None, 'consistent': len(seen) <= 1}


def build_report(bench: Path, scrub: Scrubber) -> dict:
    plan, state = load(bench / 'plan.json'), load(bench / 'state.json')
    arms = [arm_report(plan, state, arm) for arm in plan['arms']]
    pending = [a['id'] for a in arms if a['status'] != 'complete']
    if plan.get('pending_large'):
        pending.append('large (awaiting frozen.tile)')
    summary = []
    for a in arms:
        s, v = a['search'] or {}, a['validation'] or {}
        impl = v.get('implementations') or {}
        base = v.get('fastest_compatible')
        summary.append({
            'arm': a['id'], 'status': a['status'], 'workers': a['workers'],
            'proved': s.get('proved'), 'submissions': s.get('submissions'),
            'first_proved_s': s.get('first_proved_s'),
            'tokens_used': (s.get('tokens') or {}).get('used'),
            'launches_used': (s.get('launches') or {}).get('used'),
            'search_elapsed_s': (s.get('seconds') or {}).get('elapsed'), 'stop_reason': s.get('stop_reason'),
            'winner_median_cycles': (impl.get('candidate') or {}).get('cycles'),
            'fastest_compatible': base, 'baseline_median_cycles': (impl.get(base) or {}).get('cycles') if base else None,
            'median_speedup': v.get('median_speedup'), 'clear_win': v.get('clear_win'),
            'verdict': v.get('verdict'), 'speed_qualifying': a['speed']['qualifying'], 'speed_label': a['speed']['label']})
    baselines = {}
    for a in arms:
        for label, entry in ((a['validation'] or {}).get('implementations') or {}).items():
            if label != 'candidate':
                baselines.setdefault(a['workload'], {}).setdefault(label, []).append(
                    {'arm': a['id'], 'status': entry['status'], 'cycles': entry['cycles'], 'samples': entry['samples']})
    report = {
        'schema': SCHEMA, 'status': 'complete' if not pending else 'incomplete', 'pending_arms': pending,
        'generated': now(),
        'question': 'Proof-gated synthesis of the 2x2-PE split-rounding f32 matmul: serial vs independent '
                    'vs shared-archive search under equal per-arm caps.',
        'protocol': {
            'plan_sha256': plan['plan_sha256'], 'workloads': plan['workloads'], 'qualification': plan['qualification'],
            'arms': [{k: a[k] for k in ('id', 'workload', 'strategy', 'workers')} for a in plan['arms']],
            'budgets_per_arm': plan['budgets_per_arm'], 'aggregate_token_cap': plan['aggregate_token_cap'],
            'plan_extensions': plan.get('plan_extensions', []),
            'feedback': plan['feedback'], 'validation_repeats': plan['repeats'],
            'model_settings': {k: plan[k] for k in ('transport', 'model', 'call_timeout', 'max_output', 'context_tokens')},
            'concurrency': plan['concurrency'],
            'metric': 'sim_stats.json:cycle_count of the whole simulated job; median of fresh samples; '
                      'speedup = fastest compatible baseline median / winner median; clear_win needs >=3 '
                      'samples each and non-overlapping ranges',
            'isolation': 'one fresh ./run search process and --work tree per arm; no sharing across arms',
        },
        'environment': {**(state.get('environment') or {}), 'endpoint': endpoint_of(state, plan),
                        'inputs_sha256': (state.get('frozen') or {}).get('sha256'),
                        'public_prompt_sha256': (state.get('frozen') or {}).get('public_prompt_sha256'),
                        'sources': (state.get('frozen') or {}).get('sources'),
                        'source_changes': state.get('source_changes', [])},
        'driver_runs': state.get('runs', []),
        'summary': summary,
        'baselines_by_workload': baselines,
        'totals': {
            'tokens_all_attempts': sum(a['tokens_all_attempts'] for a in arms),
            'model_calls_all_attempts': sum((at.get('spend') or {}).get('model_calls') or 0
                                            for a in arms for at in a['attempts']),
            'search_launches_all_attempts': sum((at.get('spend') or {}).get('launches') or 0
                                                for a in arms for at in a['attempts']),
            'attempts': sum(len(a['attempts']) for a in arms),
        },
        'arms': arms,
    }
    return scrub(report)


def write_report(bench: Path, output: Path, scrub: Scrubber | None = None) -> dict:
    scrub = scrub or Scrubber()
    report = build_report(bench, scrub)
    text = json.dumps(report, indent=1, ensure_ascii=False) + '\n'
    if leaks := scrub.leaks(text):
        raise Refused(f'report not written: it would contain {", ".join(leaks)}')
    tmp = output.with_name(output.name + '.tmp')
    tmp.write_text(text)
    tmp.replace(output)
    return report


def markdown(report: dict) -> str:
    def cell(v):
        if v is None:
            return '—'
        if isinstance(v, float):
            return f'{v:.3f}'
        return str(v)
    head = ['arm', 'workers', 'proved/submitted', 'first proof s', 'tokens', 'launches', 'search s',
            'stop', 'winner cycles', 'baseline', 'baseline cycles', 'speedup', 'clear win', 'result']
    rows = [[r['arm'], r['workers'], f'{cell(r["proved"])}/{cell(r["submissions"])}', r['first_proved_s'],
             r['tokens_used'], r['launches_used'], r['search_elapsed_s'], r['stop_reason'],
             r['winner_median_cycles'], r['fastest_compatible'], r['baseline_median_cycles'],
             r['median_speedup'], r['clear_win'],
             r['speed_label'] if r['speed_qualifying'] else f'{r["speed_label"]} (nonqualifying)']
            for r in report['summary']]
    lines = ['| ' + ' | '.join(head) + ' |', '|' + '---|' * len(head)]
    lines += ['| ' + ' | '.join(cell(v) for v in row) + ' |' for row in rows]
    lines += ['', '| workload | baseline | arm | status | median cycles | samples |', '|---|---|---|---|---|---|']
    for workload, labels in report['baselines_by_workload'].items():
        for label, runs in labels.items():
            lines += [f'| {workload} | {label} | {r["arm"]} | {cell(r["status"])} | {cell(r["cycles"])} | '
                      f'{cell(", ".join(map(str, r["samples"] or [])) or None)} |' for r in runs]
    t = report['totals']
    lines.append('')
    lines.append(f'Status {report["status"]}; {t["attempts"]} attempts, {t["tokens_all_attempts"]} tokens, '
                 f'{t["model_calls_all_attempts"]} model calls, {t["search_launches_all_attempts"]} search launches.')
    return '\n'.join(lines)


# --------------------------------------------------------------------------- CLI

def bench_dir(name: str) -> Path:
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9._-]{0,40}', name):
        raise Refused('--bench is a short name of letters, digits, ".", "_" or "-"')
    return WORK / f'bench-{name}'


def lock(bench: Path):
    handle = (bench / 'driver.lock').open('w')
    try:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        handle.close()
        raise Refused(f'another driver holds {rel(bench)}') from None
    return handle


def cmd_init(args) -> int:
    bench = bench_dir(args.bench)
    plan = make_plan(args)
    if bench.exists():
        raise Refused(f'{rel(bench)} exists; a plan is frozen once (pick a new --bench name)')
    bench.mkdir(parents=True)
    for name, cases in plan['sealed_cases'].items():
        save(cases_file(bench, name), cases)
    save(bench / 'plan.json', plan)
    save(bench / 'state.json', {'plan_sha256': plan['plan_sha256'],
                                'arms': {arm['id']: {'status': 'pending', 'attempts': []} for arm in plan['arms']}})
    print(json.dumps({'bench': rel(bench), 'plan_sha256': plan['plan_sha256'], 'arms': arm_ids(plan),
                      'workloads': plan['workloads']}, indent=1))
    return 0


def cmd_run(args) -> int:
    if not args.confirm_live:
        raise Refused('`run` spends real model tokens; pass --confirm-live once the official start is given')
    bench = bench_dir(args.bench)
    if not (bench / 'plan.json').is_file():
        raise Refused(f'no plan in {rel(bench)}; run `init` first')
    handle = lock(bench)
    try:
        driver = Driver(bench, args.cli.resolve(), limits=not args.no_limits, output=args.output,
                        arms=args.arms)
        if driver.state.get('plan_sha256') != driver.plan['plan_sha256']:
            raise Refused('state.json does not belong to plan.json')
        if args.accept_source_change:
            driver.state['accept_change'] = True
        code = driver.run(set(args.retry_spent))
        report = write_report(bench, args.output, Scrubber(driver.environ))
        print(markdown(report))
        return code
    finally:
        handle.close()


def cmd_extend(args) -> int:
    """Append the large workload once Scale freezes its tile; small arms keep their state."""
    bench = bench_dir(args.bench)
    if not (bench / 'plan.json').is_file():
        raise Refused(f'no plan in {rel(bench)}; run `init` first')
    handle = lock(bench)
    try:
        plan, state = load(bench / 'plan.json'), load(bench / 'state.json')
        if not plan.get('pending_large'):
            raise Refused('this plan already has its large workload')
        large, kind, qualification = frozen_large(args)
        if large == plan['workloads']['small']['tile']:
            raise Refused('the larger workload must differ from the small one')
        strategies = list(dict.fromkeys(arm['strategy'] for arm in plan['arms']))
        workers = next((arm['workers'] for arm in plan['arms'] if arm['strategy'] != 'serial'),
                       args.workers)
        workloads = {**plan['workloads'], 'large': workload_entry(large, kind)}
        arms = make_arms({'large': workloads['large']}, strategies, workers)
        old_sha = plan['plan_sha256']
        plan.update(workloads=workloads, qualification=qualification, pending_large=False,
                    arms=plan['arms'] + arms)
        # A --small-only plan starts with only the small arms; extending adds arms to the cap.
        plan['aggregate_token_cap'] = plan['budgets_per_arm']['tokens'] * len(plan['arms'])
        plan['sealed_cases'] = {**plan['sealed_cases'], 'large': sealed_cases()}
        plan['plan_sha256'] = canonical_sha({k: v for k, v in plan.items()
                                             if k not in ('created', 'plan_extensions')})
        plan.setdefault('plan_extensions', []).append(
            {'time': now(), 'large': workloads['large'], 'old_sha256': old_sha,
             'new_sha256': plan['plan_sha256']})
        save(cases_file(bench, 'large'), plan['sealed_cases']['large'])
        for arm in arms:
            state['arms'][arm['id']] = {'status': 'pending', 'attempts': []}
        state['plan_sha256'] = plan['plan_sha256']
        save(bench / 'plan.json', plan)
        save(bench / 'state.json', state)
        print(json.dumps({'large': workloads['large'], 'arms': [a['id'] for a in arms]}, indent=1))
        return 0
    finally:
        handle.close()


def cmd_check(args) -> int:
    """Preflight without launching or recording anything: environment, CLI, public prompts."""
    bench = bench_dir(args.bench)
    if not (bench / 'plan.json').is_file():
        raise Refused(f'no plan in {rel(bench)}; run `init` first')
    driver = Driver(bench, args.cli.resolve(), limits=not args.no_limits)
    result = driver.preflight(record=False)
    result['resource_limits'] = 'systemd scope' if driver.limits else 'none'
    shutil.rmtree(bench / 'tmp', ignore_errors=True)
    print(json.dumps(Scrubber()(result), indent=1))
    return 0


def cmd_status(args) -> int:
    bench = bench_dir(args.bench)
    state = load(bench / 'state.json')
    for arm_id, record in state['arms'].items():
        tries = ', '.join(f'a{a["n"]}:{a["kind"]}:{a["status"]}' for a in record['attempts']) or '—'
        print(f'{arm_id:20} {record["status"]:18} {tries}')
    print(f'tokens spent (all attempts): {tokens_spent(state)}')
    return 0


def cmd_report(args) -> int:
    report = write_report(bench_dir(args.bench), args.output)
    print(markdown(report))
    return 0


def cmd_table(args) -> int:
    print(markdown(load(args.output)))
    return 0


def parser() -> argparse.ArgumentParser:
    root = argparse.ArgumentParser(prog='benchmark.py', description=__doc__,
                                   formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = root.add_subparsers(dest='command', required=True)
    init = sub.add_parser('init', help='freeze a benchmark plan')
    init.set_defaults(function=cmd_init)
    init.add_argument('--bench', required=True)
    init.add_argument('--small', type=parse_tile, default=[2, 3, 2])
    init.add_argument('--large', type=parse_tile, help=f'default: frozen.tile from {QUALIFICATION.name}')
    init.add_argument('--small-only', action='store_true',
                      help='start with the small workload; add large later with `extend --large`')
    init.add_argument('--strategies', type=lambda s: list(dict.fromkeys(s.split(','))),
                      default=list(STRATEGIES))
    init.add_argument('--workers', type=int, default=2, help='workers of independent and shared arms')
    init.add_argument('--feedback', choices=('cycles', 'fast', 'deep'), default='deep')
    init.add_argument('--tokens', type=int, default=CAPS['tokens'])
    init.add_argument('--launches', type=int, default=CAPS['launches'])
    init.add_argument('--seconds', type=float, default=CAPS['seconds'])
    init.add_argument('--repeats', type=int, default=5)
    init.add_argument('--transport', choices=('auto', 'cf', 'openai'), default='auto')
    init.add_argument('--model')
    init.add_argument('--call-timeout', type=float, default=600.0)
    init.add_argument('--max-output', type=int, default=16384)
    init.add_argument('--context-tokens', type=int, default=32000)
    init.add_argument('--parallel', type=int, default=3,
                      help='arms running at once (default 3: one workload\'s three strategies share load equally)')
    init.add_argument('--arm-memory', default='12G', help='systemd MemoryMax per arm')
    init.add_argument('--total-memory', default='27G', help='systemd MemoryMax of all arms together')
    init.add_argument('--validation-allowance', type=float, default=5400.0,
                      help='wall seconds for final validation beyond the search budget')
    run = sub.add_parser('run', help='run or resume the arms (spends model tokens)')
    run.set_defaults(function=cmd_run)
    run.add_argument('--bench', required=True)
    run.add_argument('--confirm-live', action='store_true')
    run.add_argument('--retry-spent', action='append', default=[], metavar='ARM',
                     help='rerun an arm whose interrupted attempt already spent model budget')
    run.add_argument('--accept-source-change', action='store_true')
    run.add_argument('--arms', type=lambda s: s.split(','), metavar='ARM[,ARM...]',
                     help='run only these arms now (e.g. the small workload first); completed arms never rerun')
    run.add_argument('--no-limits', action='store_true', help='run without systemd resource limits')
    run.add_argument('--cli', type=Path, default=ROOT / 'run', help=argparse.SUPPRESS)
    ext = sub.add_parser('extend', help='append the frozen large workload to a --small-only plan')
    ext.set_defaults(function=cmd_extend)
    ext.add_argument('--bench', required=True)
    ext.add_argument('--large', type=parse_tile, help=f'default: frozen.tile from {QUALIFICATION.name}')
    ext.add_argument('--workers', type=int, default=2, help='only used if the plan had serial arms only')
    check = sub.add_parser('check', help='preflight only: environment, CLI and public prompts (no model)')
    check.set_defaults(function=cmd_check)
    check.add_argument('--bench', required=True)
    check.add_argument('--no-limits', action='store_true')
    check.add_argument('--cli', type=Path, default=ROOT / 'run', help=argparse.SUPPRESS)
    for name, function in (('status', cmd_status), ('report', cmd_report)):
        p = sub.add_parser(name)
        p.set_defaults(function=function)
        p.add_argument('--bench', required=True)
    for p in (run, sub.choices['report']):
        p.add_argument('--output', type=Path, default=RESULTS)
    table = sub.add_parser('table', help='markdown tables from a results file')
    table.set_defaults(function=cmd_table)
    table.add_argument('--output', type=Path, default=RESULTS)
    return root


def main(argv=None) -> int:
    args = parser().parse_args(argv)
    if args.command == 'init':
        if unknown := set(args.strategies) - set(STRATEGIES):
            print(f'benchmark.py: unknown strategies {sorted(unknown)}', file=sys.stderr)
            return 2
        if not args.strategies:
            print('benchmark.py: --strategies must not be empty', file=sys.stderr)
            return 2
        if not 1 <= args.workers <= 16:
            print('benchmark.py: --workers must be in [1, 16]', file=sys.stderr)
            return 2
        if args.workers < 2 and any(s != 'serial' for s in args.strategies):
            print('benchmark.py: independent/shared arms need --workers >= 2', file=sys.stderr)
            return 2
        if not 1 <= args.repeats <= 20:
            print('benchmark.py: --repeats must be in [1, 20]', file=sys.stderr)
            return 2
        if args.parallel < 1:
            print('benchmark.py: --parallel must be >= 1', file=sys.stderr)
            return 2
    try:
        return args.function(args)
    except Refused as exc:
        print(f'benchmark.py {args.command}: {exc}', file=sys.stderr)
        return 2


if __name__ == '__main__':
    sys.exit(main())
