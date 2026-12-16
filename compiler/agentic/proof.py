"""Rocq refinement gate. The controller owns the theorem, not its proof.

Agent tactics run against the real specification and the semantics only.
Reference kernels and legacy, proofless offline inputs use a separate library
which is never copied to search arms. Both paths recheck the proof object,
audit assumptions and extract the very same closed, reconstructed kernel.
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
import tempfile

from .ir import IRError, reify, validate
from .job import CompiledJob, ProofSpec
from .tactics import MAX_PROOF, render

ROOT = Path(__file__).resolve().parents[1]
VERIF = ROOT.parent / 'verif'

# Frozen per-step limits, identical for search, controls and final validation.
PROOF_SECONDS = 600
PREPARE_SECONDS = 3600
PROOF_MEMORY = 8 << 30
LOG_BYTES = 64 << 20
STACK_BYTES = 1 << 30

# Build order of the trusted base model.
MODEL = ('SpadaIR', 'SpadaSemantics', 'SpadaArithmetic', 'ReduceSpec', 'SpadaDataflow',
         'ChainReduce', 'ChainReduceVariant', 'SpadaRaces', 'SpadaDeadlock')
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
    structural violation is established, never for an incomplete proof or a
    floating-point disagreement with a particular evaluation order.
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


def _spec(spec: ProofSpec | CompiledJob) -> ProofSpec:
    if isinstance(spec, CompiledJob):
        return spec.proof
    if isinstance(spec, ProofSpec):
        return spec
    raise TypeError(f'expected ProofSpec or CompiledJob, got {type(spec).__name__}')


def prepare(directory: Path, spec: ProofSpec | CompiledJob) -> Path:
    """Build one immutable model per experiment and a separate public API tree."""
    pspec = _spec(spec)
    directory = Path(directory).resolve()
    lib = directory / 'model'
    lib.mkdir(parents=True)
    for source in VERIF.glob('*.v'):
        shutil.copyfile(source, lib / source.name)
    shutil.copyfile(VERIF / 'Full.mk', lib / 'Full.mk')
    for source in pspec.model_sources():
        shutil.copyfile(source, lib / source.name)
    offline: Path | None = None
    if pspec.offline is not None:
        offline = directory / 'automation'
        offline.mkdir()
        shutil.copyfile(pspec.offline.source, offline / pspec.offline.source.name)
    with tempfile.TemporaryDirectory(prefix='basis.', dir=directory) as basis_tmp:
        basis_dir = Path(basis_tmp)
        try:
            _run(lib, 'dependencies', 'make', '-j4', '-f', 'Full.mk', *(f'{stem}.vo' for stem in MODEL),
                 timeout=PREPARE_SECONDS)
            for source in pspec.model_sources():
                _run(lib, f'contract_{source.stem}', 'rocq', 'compile', '-q', '-Q', '.', 'SpatialCSL',
                     source.name, timeout=PREPARE_SECONDS)
            if pspec.offline is not None:
                assert offline is not None
                paths = ('-Q', lib, 'SpatialCSL', '-Q', '.', 'Offline')
                _run(offline, 'checker', 'rocq', 'compile', '-q', *paths, pspec.offline.source.name,
                     timeout=PREPARE_SECONDS)
                # Recursively checks the specification and all its dependencies too.
                _run(offline, 'audit', 'rocq', 'check', '-silent', *paths, f'Offline.{pspec.offline.name}',
                     timeout=PREPARE_SECONDS)
                checker_name = pspec.offline.name
                checker_sha256 = _sha256(offline / f'{pspec.offline.name}.vo')
            else:
                _run(lib, 'audit', 'rocq', 'check', '-silent', '-Q', '.', 'SpatialCSL',
                     f'SpatialCSL.{pspec.spec_module}', timeout=PREPARE_SECONDS)
                checker_name = None
                checker_sha256 = None
            # Stdlib R is classical. Derive its trust basis from the pinned library,
            # rather than accepting arbitrary axioms or depending on versioned names.
            # Field inverse, order decision and completeness cover every axiom R uses.
            (basis_dir / 'Basis.v').write_text(
                pspec.header +
                'Definition basis := (Rplus_comm, Rmult_assoc, Rmult_plus_distr_l, Rinv_l,\n'
                '  total_order_T, Rle_dec, completeness).\n'
                'Set Printing Width 1000000.\nPrint Assumptions basis.\n')
            basis = _run(basis_dir, 'basis', 'rocq', 'compile', '-q', '-Q', lib, 'SpatialCSL', 'Basis.v')
            allowed = _assumptions(basis)
            version = _run(lib, 'version', 'rocq', '--version').read_text().strip()
        except Unproved as exc:
            log_dirs = [lib, basis_dir] + ([offline] if offline is not None else [])
            logs = [p for d in log_dirs for p in d.glob('*.log')]
            tail = _tail(max(logs, key=lambda p: p.stat().st_mtime)) if logs else ''
            raise RuntimeError(f'model build failed ({exc}):\n{tail}') from None
    api = directory / 'api'
    api.mkdir()
    for name in ('SpadaIR.v', 'SpadaIR.vo'):
        shutil.copyfile(lib / name, api / name)
    lock_paths = [*lib.iterdir(), *api.iterdir()]
    if offline is not None:
        lock_paths.extend(offline.iterdir())
    for path in lock_paths:
        if path.is_file():
            path.chmod(0o444)
    save(directory / 'model.json', {
        'rocq': version,
        'spec_module': pspec.spec_module,
        'extra_model_modules': list(pspec.extra_model_modules),
        'real_assumptions': sorted(allowed),
        'checker_name': checker_name,
        'checker_sha256': checker_sha256,
        'sources': {p.name: _sha256(p) for p in sorted(lib.glob('*.v'))},
        'objects': {p.name: _sha256(p) for p in sorted(lib.glob('*.vo'))},
        'uv_lock': _sha256(ROOT / 'uv.lock'),
        'limits': limits(),
    })
    return lib


def limits() -> dict:
    return {'seconds': PROOF_SECONDS, 'memory_bytes': PROOF_MEMORY, 'log_bytes': LOG_BYTES}


def _model(lib: Path, pspec: ProofSpec) -> str:
    """Hash of the prepared model; refuses a model whose objects changed since prepare()."""
    expected = pspec.expected_objects(MODEL)
    manifest = lib.parent / 'model.json'
    recorded = json.loads(manifest.read_bytes()).get('objects')
    if not isinstance(recorded, dict) or set(recorded) != expected:
        raise RuntimeError('model manifest has an unexpected object set')
    present = {p.name for p in lib.glob('*.vo')}
    if present != expected:
        raise RuntimeError('model directory has unexpected .vo files')
    for name, value in recorded.items():
        obj = lib / name
        if not obj.is_file() or _sha256(obj) != value:
            raise RuntimeError(f'model object {name} changed after it was checked')
    return _sha256(manifest)


def _offline_flags(lib: Path) -> tuple:
    return '-Q', lib.parent / 'automation', 'Offline'


AXIOM_LINE = re.compile(r"([A-Za-z_][\w.']*) : \S")


def _assumptions(log: Path) -> set[str]:
    """Axiom names from the last ``Print Assumptions``; anything else is refused.

    Every line after ``Axioms:`` must be one ``name : type`` entry, so other
    sections (opaque or unsafe-flag constants) cannot pass unnoticed.
    """
    text = log.read_text(errors='replace').strip()
    if text.endswith('Closed under the global context'):
        return set()
    _, marker, body = text.rpartition('Axioms:\n')
    lines = [line for line in body.splitlines() if line.strip()]
    matches = [AXIOM_LINE.match(line) for line in lines]
    if not marker or not lines or not all(matches):
        raise Unproved('assumptions', 'unrecognized Print Assumptions result')
    return {match[1] for match in matches}


def _schedule(order) -> str:
    return '[' + ';'.join(f'({x}%Z,{y}%Z)' for x, y in order) + ']'


def _definitions(ir: dict, order) -> str:
    return (f'Definition candidate : SpatialCSL.SpadaIR.Spada.kernel := {reify(ir)}.\n'
            f'Definition schedule : list SpadaDataflow.pe := {_schedule(order)}.\n')


def proof_goal(spec: ProofSpec | CompiledJob) -> str:
    return _spec(spec).goal_expr


def proof_context(ir: dict, order, spec: ProofSpec | CompiledJob) -> str:
    pspec = _spec(spec)
    return pspec.header + _definitions(ir, order) + f'Theorem accepted : {pspec.goal_expr}.\nProof.\n'


VERDICT = re.compile(r'=\s*"((?:[^"]|"")*)"(?:%string)?\s*:\s*(?:[\w.]+\.)?string\b')
GATES = (('accepted', 'accepted'), ('shape:', 'shape'), ('race', 'race'), ('extraction', 'extraction'),
         ('deadlock', 'deadlock'), ('schedule:', 'schedule'), ('stuck:', 'stuck'),
         ('incomplete:', 'incomplete'), ('undrained:', 'undrained'), ('mismatch:', 'mismatch'))


def _diagnose(lib: Path, directory: Path, definitions: str, pspec: ProofSpec) -> tuple[str, str]:
    if pspec.offline is None:
        raise RuntimeError('offline diagnosis requested for a spec without an offline checker')
    (directory / 'Diagnose.v').write_text(
        pspec.header + pspec.offline.header_extra + definitions +
        f'Eval vm_compute in {pspec.offline.diagnose_expr}.\n')
    log = _run(directory, 'diagnose', 'rocq', 'compile', '-q', '-Q', lib, 'SpatialCSL',
               *_offline_flags(lib), '-Q', '.', 'Audit', 'Diagnose.v')
    found = VERDICT.search(log.read_text(errors='replace'))
    if not found:
        raise Unproved('tool', 'diagnosis produced no verdict')
    text = found.group(1).replace('""', '"')
    for prefix, gate in GATES:
        if text.startswith(prefix):
            return gate, text
    raise Unproved('tool', 'diagnosis produced an unknown verdict')


ADVICE = {
    'shape': 'the kernel does not match the job placement grid or external memory ABI',
    'schedule': 'the derived schedule leaves the job placement grid',
    'race': 'two accesses to the same location are not ordered',
    'extraction': 'the communication events could not be extracted for the deadlock check',
    'deadlock': 'some execution order can block forever (e.g. crossed sends/receives at capacity one)',
    'stuck': 'symbolic execution could not proceed at this step',
    'incomplete': 'a PE did not run all of its tasks',
    'undrained': 'a stream still holds data at the end of its phase',
}


def certify(lib: Path, directory: Path, ir: dict, job: CompiledJob, *, proof: str | None = None) -> dict:
    """Reconstruct, prove, independently check, and export only the proven term.

    Raises ``Unproved`` with a gate; returns the re-exported checked IR.
    """
    pspec = job.proof
    lib = Path(lib).resolve()
    directory = Path(directory).resolve()
    model = _model(lib, pspec)
    try:
        order = validate(ir, job.abi)
    except IRError as exc:
        refuted = exc.kind not in ('unsupported', 'stuck', 'resource', 'deadlock')
        raise Unproved(f'ir:{exc.kind}', str(exc), refuted=refuted) from None
    if proof is None and pspec.offline is None:
        raise Unproved('proof', f'job {job.name!r} has no offline checker; an explicit proof is required')
    directory.mkdir(parents=True)
    manifest = json.loads((lib.parent / 'model.json').read_bytes())
    flags = ('-Q', lib, 'SpatialCSL', '-Q', '.', 'Audit')
    definitions = ''
    if proof is None:
        assert pspec.offline is not None
        checker = lib.parent / 'automation' / f'{pspec.offline.name}.vo'
        if not checker.is_file() or _sha256(checker) != manifest['checker_sha256']:
            raise RuntimeError('offline checker changed after it was checked')
        flags += _offline_flags(lib)
        definitions = _definitions(ir, order)
        source = (pspec.header + pspec.offline.header_extra + definitions +
                  f'Theorem accepted : {pspec.goal_expr}.\nProof. {pspec.offline.certify_tactic} Qed.\n')
    else:
        try:
            tactics = render(proof, forbidden=pspec.forbidden_tactics)
        except ValueError as exc:
            raise Unproved('proof', str(exc)) from None
        source = proof_context(ir, order, pspec) + tactics + '\nQed.\n'
    (directory / 'Accepted.v').write_text(source)
    try:
        _run(directory, 'proof', 'rocq', 'compile', '-q', *flags, 'Accepted.v')
    except Unproved as exc:
        if exc.gate != 'tool' or not (directory / 'proof.log').is_file():
            raise
        if proof is None:
            _refute(lib, directory, ir, job, order, definitions)
        text = _tail(directory / 'proof.log', 2600)
        text = re.sub(r'(?<!\w)/(?:[\w.+@-]+/)+[\w.+@-]*', '<path>', text)
        raise Unproved('proof', 'Rocq did not close the refinement proof',
                       detail={'rocq': text.strip()}) from None
    # Never parse agent-controlled tactic output as an assumption audit.
    (directory / 'Assumptions.v').write_text(
        pspec.header + 'From Audit Require Accepted.\nSet Printing Width 1000000.\n'
        'Print Assumptions Audit.Accepted.accepted.\n')
    audit = _run(directory, 'assumptions', 'rocq', 'compile', '-q', *flags, 'Assumptions.v')
    assumptions = _assumptions(audit)
    if assumptions.difference(manifest['real_assumptions']):
        raise Unproved('assumptions', 'the proof depends on assumptions outside Stdlib real arithmetic')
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
        'theorem': 'Audit.Accepted.accepted',
        'statement': proof_goal(pspec),
        'job': job.name,
        'params': job.params,
        'arithmetic': 'real',
        'assumptions': sorted(assumptions),
        'proof_sha256': hashlib.sha256(proof.encode()).hexdigest() if proof is not None else None,
        'ir_sha256': digest(checked),
        'model_sha256': model,
        'vo_sha256': _sha256(directory / 'Accepted.vo'),
        'abi': job.abi.to_dict(),
        'schedule': [list(p) for p in order],
        'limits': limits(),
    })
    return checked


def _refute(lib: Path, directory: Path, ir: dict, job: CompiledJob, order, definitions: str):
    gate, text = _diagnose(lib, directory, definitions, job.proof)
    detail = {'verdict': text}
    if gate == 'accepted':
        raise Unproved('proof', 'the automation failed although the checks pass', detail=detail)
    if gate != 'mismatch':
        # Only an interface violation is a definite error; a failed race,
        # deadlock or completion check may also be checker incompleteness.
        raise Unproved(gate, f'{text} ({ADVICE[gate]})', refuted=gate == 'shape', detail=detail)
    diag_fn = job.benchmark.mismatch_diagnostic_fn if job.benchmark is not None else None
    if diag_fn is not None:
        try:
            extra = diag_fn(lib, directory / 'diagnostic', ir, order)
        except Unproved as exc:
            detail['diagnostic_error'] = {'gate': exc.gate, 'message': exc.message}
            raise Unproved(
                'unclosed',
                f'{text}; real equality unproved, diagnostic did not complete ({exc.gate})',
                detail=detail) from None
        if isinstance(extra, dict):
            detail.update(extra)
    raise Unproved('unclosed', f'{text}; the offline checker could not establish real equality',
                   detail=detail)
