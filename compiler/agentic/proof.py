"""Compiler-owned Rocq driver. No proposal source or proof object enters this build.

``prepare`` builds one immutable, fully checked model per experiment.
``certify`` reconstructs a submitted ``Spada.export`` value as a closed
constructor term (``ir.reify``), states the fixed refinement theorem
``Matmul.valid``, runs the fixed automation ``Matmul.certify``, independently
checks the proof object and its assumptions, and re-exports the proved term
through extraction. Only that re-exported value leaves this module.

When the proof fails, ``Matmul.diagnose`` names the first failed gate. A
symbolic output mismatch is not a counterexample by itself, so the candidate
is then executed concretely (``Matmul.execute``, genuine f32 reference
arithmetic) on fresh inputs with several private-scratch fills, and compared
with the job oracle. Only a disagreement is reported as a refutation.

Every Rocq/OCaml step runs in a fresh directory, in its own session, with an
allow-listed environment and wall-clock, memory, file-size and process limits.
Failure feedback is derived from verdict strings, never from raw logs, so a
failed query cannot disclose the model's internals.
"""

import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys

from .ir import PRELUDE, IRError, reify, validate

ROOT = Path(__file__).resolve().parents[1]
VERIF = ROOT.parent / 'verif'
Shape = tuple[int, int, int]

# Frozen per-step limits, identical for search, controls and final validation.
PROOF_SECONDS = 600
PREPARE_SECONDS = 3600
PROOF_MEMORY = 8 << 30
LOG_BYTES = 64 << 20
STACK_BYTES = 1 << 30

# Build order of the trusted model (Matmul.v's transitive dependencies).
MODEL = ('SpadaIR', 'SpadaSemantics', 'SpadaArithmetic', 'ReduceSpec', 'SpadaDataflow',
         'ChainReduce', 'ChainReduceVariant', 'SpadaRaces', 'SpadaDeadlock')
EXPECTED_OBJECTS = frozenset(f'{stem}.vo' for stem in (*MODEL, 'Matmul'))
ENVIRONMENT = ('PATH', 'LD_LIBRARY_PATH', 'ROCQPATH', 'COQPATH', 'OCAMLPATH', 'CAML_LD_LIBRARY_PATH',
               'ROCQLIB', 'ROCQCORELIB', 'COQLIB', 'COQCORELIB', 'OCAMLLIB', 'OCAMLFIND_CONF',
               'LANG', 'LOCALE_ARCHIVE', 'TZDIR')
RESOURCE_STATUSES = frozenset({
    -signal.SIGABRT, -signal.SIGKILL, -signal.SIGSEGV, -signal.SIGXFSZ,
    128 + signal.SIGABRT, 128 + signal.SIGKILL, 128 + signal.SIGSEGV, 128 + signal.SIGXFSZ,
})
RESOURCE_LOG = re.compile(
    rb'(?i)(out of memory|stack overflow|cannot allocate memory|virtual memory exhausted|file too large)'
)

# Concrete refutation attempts after a symbolic mismatch: (case, private fill bits).
# The named case stresses double rounding; seeded cases are drawn fresh per check.
WITNESS_FILLS = (0x3F800000, 0x80000000, 0x7FC00000, 0x00000001)


def canonical(value) -> str:
    return json.dumps(value, sort_keys=True, allow_nan=False, separators=(',', ':'))


def digest(value) -> str:
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def save(path: Path, value) -> None:
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class Unproved(ValueError):
    """The candidate is not accepted.

    ``gate`` names the first failed check; ``refuted`` is true only when a
    concrete execution contradicts the specification (``gate == 'witness'``)
    or the structure is invalid, never for an incomplete proof search.
    ``detail`` is a JSON-safe dict that may be shown to the agent.
    """

    def __init__(self, gate: str, message: str, *, refuted: bool = False, detail: dict | None = None):
        super().__init__(f'{gate}: {message}')
        self.gate = gate
        self.message = message
        self.refuted = refuted
        self.detail = detail or {}


# Applies the limits, then execs the tool. A trampoline process instead of
# ``preexec_fn``, which is unsafe when proofs run in parallel threads.
LIMITED = '''import os, resource, sys
memory, files, stack = map(int, sys.argv[1:4])
resource.setrlimit(resource.RLIMIT_AS, (memory, memory))
resource.setrlimit(resource.RLIMIT_FSIZE, (files, files))
resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
hard = resource.getrlimit(resource.RLIMIT_STACK)[1]
resource.setrlimit(resource.RLIMIT_STACK, (stack if hard == resource.RLIM_INFINITY else min(stack, hard), hard))
os.execvp(sys.argv[4], sys.argv[4:])
'''


def _run(path: Path, label: str, *args, timeout: float = PROOF_SECONDS,
         memory: int = PROOF_MEMORY, fsize: int = LOG_BYTES) -> Path:
    """Run one bounded child in ``path``; its output goes to ``<label>.log``.

    Raises ``Unproved('timeout' | 'resource' | 'tool')`` with a sanitized message.
    """
    env = {k: v for k, v in os.environ.items() if k in ENVIRONMENT}
    env['HOME'] = str(path)
    env['TMPDIR'] = str(path)
    tool = str(args[0]) if '/' in str(args[0]) else shutil.which(args[0], path=env.get('PATH'))
    if tool is None:
        raise Unproved('tool', f'{label}: {args[0]} is not on PATH; enter the Nix shell')
    command = [sys.executable, '-I', '-S', '-c', LIMITED, str(memory), str(fsize), str(STACK_BYTES),
               tool, *map(str, args[1:])]
    log = path / f'{label}.log'
    with log.open('wb') as out:
        process = subprocess.Popen(command, cwd=path, stdin=subprocess.DEVNULL, stdout=out,
                                   stderr=subprocess.STDOUT, env=env, start_new_session=True)
        try:
            status = process.wait(timeout)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait()
            raise Unproved('timeout', f'{label} exceeded {timeout:g}s') from None
        finally:
            try:
                os.killpg(process.pid, signal.SIGKILL)  # no stray grandchildren
            except ProcessLookupError:
                pass
    if status in RESOURCE_STATUSES:
        raise Unproved('resource', f'{label} exceeded a resource limit (status {status})')
    if status:
        with log.open('rb') as source:
            source.seek(max(0, log.stat().st_size - 4096))
            if RESOURCE_LOG.search(source.read()):
                raise Unproved('resource', f'{label} exceeded a resource limit (status {status})')
        raise Unproved('tool', f'{label} failed with status {status}')
    return log


def _tail(log: Path, limit: int = 1400) -> str:
    with log.open('rb') as source:
        source.seek(max(0, log.stat().st_size - limit))
        return source.read().decode(errors='replace')


def prepare(directory: Path) -> Path:
    """Build one immutable model per experiment and a separate public API tree."""
    directory = Path(directory).resolve()
    lib = directory / 'model'
    lib.mkdir(parents=True)
    for stem in MODEL:
        shutil.copyfile(VERIF / f'{stem}.v', lib / f'{stem}.v')
    shutil.copyfile(VERIF / 'Full.mk', lib / 'Full.mk')
    shutil.copyfile(ROOT / 'Matmul.v', lib / 'Matmul.v')
    try:
        _run(lib, 'dependencies', 'make', '-j4', '-f', 'Full.mk', *(f'{stem}.vo' for stem in MODEL),
             timeout=PREPARE_SECONDS)
        _run(lib, 'contract', 'rocq', 'compile', '-q', '-Q', '.', 'SpatialCSL', 'Matmul.v',
             timeout=PREPARE_SECONDS)
        # Checks Matmul.vo and, recursively, every library it depends on.
        _run(lib, 'audit', 'rocq', 'check', '-silent', '-Q', '.', 'SpatialCSL', 'SpatialCSL.Matmul',
             timeout=PREPARE_SECONDS)
        version = _run(lib, 'version', 'rocq', '--version').read_text().strip()
    except Unproved as exc:
        log = max(lib.glob('*.log'), key=lambda p: p.stat().st_mtime)
        raise RuntimeError(f'model build failed ({exc}):\n{_tail(log)}') from None
    api = directory / 'api'
    api.mkdir()
    for name in ('SpadaIR.v', 'SpadaIR.vo'):
        shutil.copyfile(lib / name, api / name)
    for path in [*lib.iterdir(), *api.iterdir()]:
        if path.is_file():
            path.chmod(0o444)
    save(directory / 'model.json', {
        'rocq': version,
        'sources': {p.name: _sha256(p) for p in sorted(lib.glob('*.v'))},
        'objects': {p.name: _sha256(p) for p in sorted(lib.glob('*.vo'))},
        'uv_lock': _sha256(ROOT / 'uv.lock'),
        'limits': limits(),
    })
    return lib


def limits() -> dict:
    return {'seconds': PROOF_SECONDS, 'memory_bytes': PROOF_MEMORY, 'log_bytes': LOG_BYTES}


def _model(lib: Path) -> str:
    """Hash of the prepared model; refuses a model whose objects changed since prepare()."""
    manifest = lib.parent / 'model.json'
    recorded = json.loads(manifest.read_bytes()).get('objects')
    if not isinstance(recorded, dict) or set(recorded) != EXPECTED_OBJECTS:
        raise RuntimeError('model manifest has an unexpected object set')
    present = {p.name for p in lib.glob('*.vo')}
    if present != EXPECTED_OBJECTS:
        raise RuntimeError('model directory has unexpected .vo files')
    for name, value in recorded.items():
        obj = lib / name
        if not obj.is_file() or _sha256(obj) != value:
            raise RuntimeError(f'model object {name} changed after it was checked')
    return _sha256(manifest)


HEADER = (f'{PRELUDE}\nFrom Stdlib Require Import ZArith List.\n'
          'From SpatialCSL Require Import SpadaIR SpadaDataflow Matmul.\nImport ListNotations.\n')


def _schedule(order) -> str:
    return '[' + ';'.join(f'({x}%Z,{y}%Z)' for x, y in order) + ']'


def _instance(ir: dict, order, shape: Shape) -> tuple[str, str]:
    mt, kt, nt = shape
    definitions = (f'Definition candidate : SpatialCSL.SpadaIR.Spada.kernel := {reify(ir)}.\n'
                   f'Definition schedule : list SpadaDataflow.pe := {_schedule(order)}.\n')
    return definitions, f'{mt}%nat {kt}%nat {nt}%nat candidate schedule'


VERDICT = re.compile(r'=\s*"((?:[^"]|"")*)"(?:%string)?\s*:\s*(?:[\w.]+\.)?string\b')
GATES = (('accepted', 'accepted'), ('shape:', 'shape'), ('race', 'race'), ('extraction', 'extraction'),
         ('deadlock', 'deadlock'), ('schedule:', 'schedule'), ('stuck:', 'stuck'),
         ('incomplete:', 'incomplete'), ('undrained:', 'undrained'), ('mismatch:', 'mismatch'))


def _diagnose(lib: Path, directory: Path, definitions: str, arguments: str) -> tuple[str, str]:
    (directory / 'Diagnose.v').write_text(
        HEADER + definitions +
        f'Eval vm_compute in Matmul.report (Matmul.diagnose {arguments}).\n')
    log = _run(directory, 'diagnose', 'rocq', 'compile', '-q', '-Q', lib, 'SpatialCSL',
               '-Q', '.', 'Audit', 'Diagnose.v')
    found = VERDICT.search(log.read_text(errors='replace'))
    if not found:
        raise Unproved('tool', 'diagnosis produced no verdict')
    text = found.group(1).replace('""', '"')
    for prefix, gate in GATES:
        if text.startswith(prefix):
            return gate, text
    raise Unproved('tool', 'diagnosis produced an unknown verdict')


EXECUTE = re.compile(r'=\s*(None|Some\s*\[([^\]]*)\])\s*:\s*(?:[\w.]+\.)?option\b', re.S)
Z_ITEM = re.compile(r'^\s*\(?(-?\d+)\)?(?:%Z)?\s*$')


def _bits(matrix) -> str:
    return '[' + ';'.join(f'{int(v)}%Z' for v in matrix.view('uint32').ravel()) + ']'


def execute(lib: Path, directory: Path, ir: dict, shape: Shape, runs: list[tuple[str, int]],
            order=None) -> list:
    """Concretely run the candidate with genuine f32 arithmetic in the trusted model.

    ``runs`` lists ``(oracle case, private fill bits)``. Returns, per run, the
    global row-major C as a ``uint32`` array, or None when execution failed.
    """
    import numpy as np
    from .oracle import inputs
    order = validate(ir, shape) if order is None else order
    definitions, arguments = _instance(ir, order, shape)
    mt, kt, nt = shape
    lines = []
    for case, fill in runs:
        a, b = inputs(shape, case)
        lines.append(f'Eval vm_compute in Matmul.execute {mt}%nat {kt}%nat {nt}%nat candidate schedule '
                     f'{_bits(a)} {_bits(b)} {fill}%Z.\n')
    directory.mkdir(parents=True, exist_ok=True)
    (directory / 'Execute.v').write_text(
        HEADER + 'Set Printing Width 1000000.\n' + definitions + ''.join(lines))
    log = _run(directory, 'execute', 'rocq', 'compile', '-q', '-Q', lib, 'SpatialCSL',
               '-Q', '.', 'Audit', 'Execute.v')
    found = EXECUTE.findall(log.read_text(errors='replace'))
    if len(found) != len(runs):
        raise Unproved('tool', 'concrete execution printed an unexpected result')
    results = []
    for whole, cells in found:
        if whole == 'None':
            results.append(None)
            continue
        parts = [part for part in cells.split(';')] if cells.strip() else []
        values = []
        for part in parts:
            match = Z_ITEM.match(part)
            if not match:
                raise Unproved('tool', 'concrete execution returned a malformed result')
            values.append(int(match.group(1)))
        if len(values) != 4 * mt * nt or any(v < 0 or v >= 1 << 32 for v in values):
            raise Unproved('tool', 'concrete execution returned a malformed result')
        results.append(np.array(values, dtype=np.uint32).reshape(2 * mt, 2 * nt))
    return results


def witness(lib: Path, directory: Path, ir: dict, shape: Shape, order) -> dict | None:
    """Search for a concrete input and scratch fill on which the candidate is wrong."""
    import numpy as np
    from .oracle import compare, expected, fresh_case, inputs
    cases = ['cancel', fresh_case('random'), fresh_case('bits'), 'special']
    runs = list(zip(cases, WITNESS_FILLS))
    observed = execute(lib, directory, ir, shape, runs, order)
    for (case, fill), actual in zip(runs, observed):
        a, b = inputs(shape, case)
        report = {'case': case, 'private_fill': f'{fill:#010x}'}
        if actual is None:
            return {**report, 'kind': 'execution_failed'}
        verdict = compare(actual.view(np.float32), expected(a, b))
        if not verdict['ok']:
            return {**report, 'kind': 'output_mismatch', 'mismatches': verdict['mismatches'],
                    'errors': verdict['errors'][:3]}
    return None


ADVICE = {
    'shape': 'the kernel does not match the fixed 2x2 placement or the a/b/c interface',
    'schedule': 'the derived schedule leaves the 2x2 grid',
    'race': 'two accesses to the same location are not ordered',
    'extraction': 'the communication events could not be extracted for the deadlock check',
    'deadlock': 'some execution order can block forever (e.g. crossed sends/receives at capacity one)',
    'stuck': 'symbolic execution could not proceed at this step',
    'incomplete': 'a PE did not run all of its tasks',
    'undrained': 'a stream still holds data at the end of its phase',
}


def certify(lib: Path, directory: Path, ir: dict, shape: Shape) -> dict:
    """Reconstruct, prove, independently check, and export only the proven term.

    Raises ``Unproved`` with a gate; returns the re-exported checked IR.
    """
    lib = Path(lib).resolve()
    directory = Path(directory).resolve()
    model = _model(lib)
    try:
        order = validate(ir, shape)
    except IRError as exc:
        refuted = exc.kind not in ('unsupported', 'stuck', 'resource', 'deadlock')
        raise Unproved(f'ir:{exc.kind}', str(exc), refuted=refuted) from None
    directory.mkdir(parents=True)
    definitions, arguments = _instance(ir, order, shape)
    source = (HEADER + definitions +
              f'Theorem accepted : Matmul.valid {arguments}.\nProof. Matmul.certify. Qed.\n'
              'Print Assumptions accepted.\n')
    (directory / 'Accepted.v').write_text(source)
    flags = ('-Q', lib, 'SpatialCSL', '-Q', '.', 'Audit')
    try:
        proof = _run(directory, 'proof', 'rocq', 'compile', '-q', *flags, 'Accepted.v')
    except Unproved as exc:
        if exc.gate != 'tool':
            raise
        _refute(lib, directory, ir, shape, order, definitions, arguments)
    lines = [line.strip() for line in proof.read_text(errors='replace').splitlines()]
    if 'Closed under the global context' not in lines or any(line.startswith('Axioms:') for line in lines):
        raise Unproved('assumptions', 'the accepted theorem depends on an assumption')
    # The model's whole dependency graph was checked in prepare() and its hashes rechecked above.
    _run(directory, 'kernel', 'rocq', 'check', '-silent', *flags, '-norec', 'Audit.Accepted')
    (directory / 'Extract.v').write_text(
        'From Stdlib Require Import Extraction ExtrOcamlBasic ExtrOcamlNatInt ExtrOcamlNativeString.\n'
        'From SpatialCSL Require Import SpadaIR.\n'
        'From Audit Require Import Accepted.\n'
        'Extraction Language OCaml.\n'
        'Definition checked_json := SpatialCSL.SpadaIR.Spada.export Accepted.candidate.\n'
        'Extraction "checked.ml" checked_json.\n')
    (directory / 'emit.ml').write_text('let () = print_string Checked.checked_json\n')
    try:
        _run(directory, 'extract_v', 'rocq', 'compile', '-q', *flags, 'Extract.v')
        _run(directory, 'extract', 'ocamlc', '-o', 'emit', 'checked.mli', 'checked.ml', 'emit.ml')
        exported = _run(directory, 'export', './emit').read_bytes()
    except Unproved as exc:
        if exc.gate != 'tool':
            raise
        raise Unproved('export', f're-export failed ({exc.message})') from None
    try:
        checked = json.loads(exported)
    except ValueError:
        raise Unproved('export', 'checked export was not valid JSON') from None
    if canonical(checked) != canonical(ir):
        raise Unproved('export', 'submitted IR and checked export disagree')
    save(directory / 'evidence.json', {
        'theorem': 'Audit.Accepted.accepted', 'statement': f'Matmul.valid {arguments}',
        'ir_sha256': digest(checked), 'model_sha256': model,
        'vo_sha256': _sha256(directory / 'Accepted.vo'), 'tile': list(shape),
        'schedule': [list(p) for p in order], 'limits': limits(),
    })
    return checked


def _refute(lib, directory, ir, shape, order, definitions, arguments):
    gate, text = _diagnose(lib, directory, definitions, arguments)
    detail = {'verdict': text}
    if gate == 'accepted':
        raise Unproved('proof', 'the automation failed although the checks pass', detail=detail)
    if gate != 'mismatch':
        # Only an interface violation is a definite error; a failed race,
        # deadlock or completion check may also be checker incompleteness.
        raise Unproved(gate, f'{text} ({ADVICE[gate]})', refuted=gate == 'shape', detail=detail)
    try:
        found = witness(lib, directory / 'witness', ir, shape, order)
    except Unproved as exc:
        raise Unproved(
            'unclosed',
            f'{text}; output expression not proved equal to the ordered '
            f'Times-then-Plus recurrence, and concrete witness search did not complete ({exc.gate})',
            detail={**detail, 'witness_error': {'gate': exc.gate, 'message': exc.message}}) from None
    if found is not None:
        raise Unproved('witness', f'{text}; concrete counterexample on {found["case"]}',
                       refuted=True, detail={**detail, 'witness': found})
    raise Unproved('unclosed', f'{text}; output expression not proved equal to the ordered '
                   'Times-then-Plus recurrence, and no concrete counterexample was found',
                   detail=detail)
