"""Persistent per-session workspace of named Gallina definitions.

Agent text is parsed by :mod:`agentic.workspace_syntax` and only the reprinted
AST is given to Rocq, in a fresh attempt directory, with a scrubbed environment
and resource limits. ``check`` materializes ``Spada.export root`` as JSON data;
trusted proof builds reconstruct constructors from that data and never load
workspace files.

Snapshot shape (also the on-disk form of each immutable revision)::

    {"format": "agentic.workspace.v1", "revision": int,
     "definitions": [{"name": str, "type": str, "body": str}, ...]}

Definitions are listed in dependency order: each refers only to earlier ones.
"""

from contextlib import contextmanager
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import threading
import uuid

from .workspace_syntax import GUIDE, PRELUDE, Parsed, check_name, parse_definition

__all__ = ['GUIDE', 'FORMAT', 'Workspace']

FORMAT = 'agentic.workspace.v1'
MAX_DEFINITIONS = 512
MAX_DIAGNOSTIC = 2000
_ENVIRONMENT = {'PATH', 'LD_LIBRARY_PATH', 'ROCQPATH', 'COQPATH', 'OCAMLPATH',
                'CAML_LD_LIBRARY_PATH', 'ROCQLIB', 'ROCQCORELIB', 'COQLIB', 'OCAMLLIB',
                'LOCALE_ARCHIVE'}
_EXPORT = re.compile(r'^\s*=\s*"((?:[^"\n]|"")*)"(?:%pstring)?\s*:\s*(?:PrimString\.)?string\s*$', re.M)
# VM readback of a Gallina string expands every byte into an ascii constructor
# and eight booleans. Pack the exact export *inside* the VM before printing.
# Newest chunk first; merging equal lengths keeps concatenation balanced.
_PACK_EXPORT = '''From Corelib Require Import PrimInt63 PrimString.
From Stdlib Require Uint63Axioms.
Module WorkspaceOutput.
Fixpoint push (chunk : PrimString.string) (stack : list PrimString.string) :=
  match stack with
  | [] => [chunk]
  | prev :: rest =>
      if PrimInt63.eqb (PrimString.length prev) (PrimString.length chunk)
      then push (PrimString.cat prev chunk) rest
      else chunk :: stack
  end.
Fixpoint pack (s : String.string) (stack : list PrimString.string) :=
  match s with
  | String.EmptyString =>
      List.fold_left (fun acc chunk => PrimString.cat chunk acc) stack ""%pstring
  | String.String c rest =>
      let byte := Uint63Axioms.of_Z (Z.of_N (Ascii.N_of_ascii c)) in
      pack rest (push (PrimString.make 1%uint63 byte) stack)
  end.
End WorkspaceOutput.'''
_LOCATION = re.compile(r'^File "[^"\n]*", line (\d+), characters \d+-\d+:\s*$', re.M)
_PATH = re.compile(r'(?<![\w)\]])/(?:[\w.+@-]+/)+[\w.+@-]*')
# Applies resource limits (clamped to inherited hard limits) and execs Rocq.
# A separate interpreter avoids preexec_fn, which is unsafe in threaded callers.
_LIMITS = ('RLIMIT_AS', 'RLIMIT_FSIZE', 'RLIMIT_CPU', 'RLIMIT_CORE', 'RLIMIT_STACK')
_CONFINE = f'''import os, resource, sys
for name, value in zip({_LIMITS!r}, map(int, sys.argv[1:{1 + len(_LIMITS)}])):
    kind = getattr(resource, name)
    hard = resource.getrlimit(kind)[1]
    if hard != resource.RLIM_INFINITY:
        value = min(value, hard)
    resource.setrlimit(kind, (value, value))
os.execv(sys.argv[{1 + len(_LIMITS)}], sys.argv[{1 + len(_LIMITS)}:])
'''


class Workspace:
    def __init__(self, path: Path, lib: Path, *, timeout: float = 120.0,
                 memory_bytes: int = 4 << 30, output_bytes: int = 64 << 20):
        self.path = Path(path).resolve()
        self.lib = Path(lib).resolve()
        vo = self.lib / 'SpadaIR.vo'
        if not vo.is_file():
            raise FileNotFoundError(f'{vo} is missing; stage SpadaIR.vo first')
        self.timeout, self.memory_bytes, self.output_bytes = timeout, memory_bytes, output_bytes
        self._lib_digest = hashlib.sha256(vo.read_bytes()).hexdigest()
        self._lock = threading.Lock()
        for directory in ('revisions', 'attempts', 'cache'):
            (self.path / directory).mkdir(parents=True, exist_ok=True)
        with self._locked():
            if not (self.path / 'HEAD').exists():
                self._commit(0, {})

    # -- persistent state
    @property
    def revision(self) -> int:
        return int((self.path / 'HEAD').read_text())

    @contextmanager
    def _locked(self):
        """Serialize writers across threads (lock) and processes (flock); not reentrant."""
        with self._lock, (self.path / '.lock').open('a') as handle:
            fcntl.flock(handle, fcntl.LOCK_EX)
            yield  # closing the handle releases the flock

    def _load(self, revision: int) -> dict[str, Parsed]:
        if not isinstance(revision, int) or isinstance(revision, bool):
            raise ValueError('revision must be an integer')
        file = self.path / 'revisions' / f'{revision}.json'
        if revision < 0 or not file.is_file():
            raise ValueError(f'unknown revision {revision}; current is {self.revision}')
        return self._parse_all(json.loads(file.read_text())['definitions'])

    @staticmethod
    def _parse_all(entries) -> dict[str, Parsed]:
        for entry in entries:
            check_name(entry['name'])
        names = frozenset(entry['name'] for entry in entries)
        if len(names) != len(entries):
            raise ValueError('duplicate definition names')
        return {e['name']: parse_definition(e['name'], e['type'], e['body'], names) for e in entries}

    def _write(self, file: Path, text: str) -> None:
        temporary = file.with_name(f'.{file.name}.{uuid.uuid4().hex}')
        temporary.write_text(text)
        os.replace(temporary, file)

    def _commit(self, revision: int, definitions: dict[str, Parsed]) -> None:
        self._write(self.path / 'revisions' / f'{revision}.json',
                    json.dumps(self._snapshot(revision, definitions), indent=1) + '\n')
        self._write(self.path / 'HEAD', f'{revision}\n')

    @staticmethod
    def _order(definitions: dict[str, Parsed], roots=None) -> list[str]:
        """Stable dependency order of ``roots`` (default all); rejects cycles."""
        order, state = [], {}

        def visit(name, trail):
            if state.get(name) == 'done':
                return
            if state.get(name) == 'active':
                cycle = trail[trail.index(name):] + [name]
                raise ValueError('definitions form a cycle: ' + ' -> '.join(cycle))
            state[name] = 'active'
            for dependency in sorted(definitions[name].references):
                visit(dependency, trail + [name])
            state[name] = 'done'
            order.append(name)

        for name in definitions if roots is None else roots:
            visit(name, [])
        return order

    def _snapshot(self, revision: int, definitions: dict[str, Parsed]) -> dict:
        return {'format': FORMAT, 'revision': revision, 'definitions': [
            {'name': name, 'type': definitions[name].type, 'body': definitions[name].body}
            for name in self._order(definitions)]}

    def _expect(self, revision: int) -> dict[str, Parsed]:
        current = self.revision
        if not isinstance(revision, int) or isinstance(revision, bool):
            raise ValueError('revision must be an integer')
        if revision != current:
            raise ValueError(f'stale revision {revision}; current is {current}')
        return self._load(current)

    # -- public API
    def snapshot(self, revision: int | None = None) -> dict:
        revision = self.revision if revision is None else revision
        return self._snapshot(revision, self._load(revision))

    def restore(self, snapshot: dict) -> dict:
        """Install a snapshot's definitions as a new revision."""
        if (not isinstance(snapshot, dict) or snapshot.get('format') != FORMAT
                or not isinstance(snapshot.get('definitions'), list)):
            raise ValueError(f'snapshot must be a {FORMAT} object')
        entries = snapshot['definitions']
        if len(entries) > MAX_DEFINITIONS:
            raise ValueError(f'at most {MAX_DEFINITIONS} definitions')
        for entry in entries:
            if not isinstance(entry, dict) or set(entry) != {'name', 'type', 'body'}:
                raise ValueError('snapshot definitions need exactly name, type and body')
        definitions = self._parse_all(entries)
        self._order(definitions)
        with self._locked():
            revision = self.revision + 1
            self._commit(revision, definitions)
        return {'revision': revision}

    def edit(self, name: str, revision: int, type: str, body: str) -> dict:
        """Replace one definition; elaborates it with its dependencies in Rocq."""
        check_name(name)
        with self._locked():
            definitions = self._expect(revision)
            if name not in definitions and len(definitions) >= MAX_DEFINITIONS:
                raise ValueError(f'at most {MAX_DEFINITIONS} definitions')
            parsed = parse_definition(name, type, body, frozenset(definitions) | {name})
            definitions = {**definitions, name: parsed}
            order = self._order(definitions, [name])
            self._rocq(definitions, order, None)
            self._commit(revision + 1, definitions)
        dependents = sorted(other for other in definitions if other != name
                            and name in self._order(definitions, [other]))
        return {'revision': revision + 1, 'name': name,
                'dependencies': sorted(parsed.references), 'dependents': dependents}

    def remove(self, name: str, revision: int) -> dict:
        with self._locked():
            definitions = self._expect(revision)
            if name not in definitions:
                raise ValueError(f'no definition named {name!r}')
            users = sorted(n for n, d in definitions.items() if name in d.references)
            if users:
                raise ValueError(f'{name!r} is still used by ' + ', '.join(users))
            del definitions[name]
            self._commit(revision + 1, definitions)
        return {'revision': revision + 1}

    def check(self, revision: int, root: str) -> dict:
        """Typecheck ``root`` and its dependencies, returning its Spada.export IR."""
        definitions = self._load(revision)
        if root not in definitions:
            raise ValueError(f'no definition named {root!r} at revision {revision}')
        if not definitions[root].is_kernel:
            raise ValueError(f'root {root!r} must have type kernel')
        return self._rocq(definitions, self._order(definitions, [root]), root)

    # -- Rocq
    def _rocq(self, definitions: dict[str, Parsed], order: list[str], root: str | None):
        lines = PRELUDE.splitlines()
        first = len(lines) + 1
        lines += [definitions[name].rocq for name in order]
        if root is not None:
            lines.append(_PACK_EXPORT)
            lines.append(f'Eval vm_compute in WorkspaceOutput.pack (SpatialCSL.SpadaIR.Spada.export {root}) [].')
        source = '\n'.join(lines) + '\n'
        key = hashlib.sha256(f'{self._lib_digest}\n{source}'.encode()).hexdigest()
        cached = self.path / 'cache' / f'{key}.json'
        if cached.is_file():
            return json.loads(cached.read_text())['result']

        def owner(line: int, message: str) -> str:
            if line < first:
                raise RuntimeError(f'workspace prelude failed to compile: {message}')
            if line - first < len(order):
                return f'definition {order[line - first]!r}'
            return f'materialization of {root!r}'

        attempt = self.path / 'attempts' / uuid.uuid4().hex
        attempt.mkdir()
        try:
            (attempt / 'Workspace.v').write_text(source)
            status, output, errors = self._run(attempt)
            if status == 0 and root is not None:
                result = self._export(output, root)
            elif status == 0:
                result = None
            else:
                raise ValueError(self._diagnostic(errors + output, owner, status))
        finally:
            shutil.rmtree(attempt, ignore_errors=True)
        self._write(cached, json.dumps({'result': result}) + '\n')
        return result

    def _run(self, attempt: Path):
        rocq = shutil.which('rocq')
        if rocq is None:
            raise RuntimeError('rocq is not on PATH')
        env = {key: value for key, value in os.environ.items() if key in _ENVIRONMENT}
        env.update(HOME=str(attempt), TMPDIR=str(attempt), LC_ALL='C')
        # Order matches _LIMITS.
        limits = (self.memory_bytes, self.output_bytes, int(self.timeout) + 5, 0,
                  min(1 << 30, self.memory_bytes // 2))
        command = [sys.executable, '-I', '-S', '-B', '-c', _CONFINE, *map(str, limits),
                   rocq, 'compile', '-q', '-w', '-all', '-Q', str(self.lib), 'SpatialCSL',
                   'Workspace.v']
        with (attempt / 'stdout').open('wb') as out, (attempt / 'stderr').open('wb') as err:
            process = subprocess.Popen(command, cwd=attempt, stdin=subprocess.DEVNULL,
                                       stdout=out, stderr=err, env=env, start_new_session=True)
            try:
                status = process.wait(self.timeout)
            except subprocess.TimeoutExpired:
                raise ValueError(f'Rocq timed out after {self.timeout:g}s') from None
            finally:
                # Also reached on KeyboardInterrupt: the new session ignores our signals.
                if process.poll() is None:
                    try:
                        os.killpg(process.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    process.wait()

        def read(name):
            with (attempt / name).open('rb') as handle:
                return handle.read(self.output_bytes).decode('utf-8', 'replace')

        return status, read('stdout'), read('stderr')

    @staticmethod
    def _export(output: str, root: str) -> dict:
        match = _EXPORT.search(output)
        if match is None:
            raise ValueError(f'{root!r} did not evaluate to a closed export string')
        ir = json.loads(match.group(1).replace('""', '"'))
        if not isinstance(ir, dict) or ir.get('$node') != 'Kernel':
            raise ValueError(f'{root!r} did not export a kernel')
        return ir

    @staticmethod
    def _diagnostic(text: str, owner, status: int) -> str:
        location = _LOCATION.search(text)
        if location is None:
            if status < 0:
                return f'Rocq stopped by signal {-status} (resource limit exceeded)'
            return 'Rocq failed: ' + _PATH.sub('<path>', text.strip())[:MAX_DIAGNOSTIC]
        message = text[location.end():].strip().removeprefix('Error:').strip()
        message = ' '.join(_PATH.sub('<path>', message).split())
        if len(message) > MAX_DIAGNOSTIC:
            message = message[:MAX_DIAGNOSTIC] + ' ...'
        return f'{owner(int(location.group(1)), message)}: {message}'
