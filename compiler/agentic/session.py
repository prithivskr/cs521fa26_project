"""Model-facing tools, the cold prompt and the candidate archive of one campaign.

A :class:`Campaign` is the ``session_factory`` handed to :func:`agentic.search.search`.
Each worker gets a private persistent :class:`~agentic.workspace.Workspace` under
``workspaces/<worker>``. Submissions are frozen as immutable workspace snapshots
plus the materialized IR under ``archive/<id>``; only the compiler-owned evaluator
can prove, build and measure them. A worker sees only its own candidates unless
both it and the candidate's author run in a shared campaign. Nothing outside the
archive (references, oracles, other experiments) is reachable through a tool.

Layout of ``directory`` (``model`` and ``api`` come from :func:`agentic.proof.prepare`)::

    model/  api/                  frozen proof model, public SpadaIR.vo
    workspaces/<worker>/          private Gallina workspace per session
    archive/<id>/submission.json  exact snapshot, root, parent, hypothesis, prediction
    archive/<id>/record.json      evaluation summary, resubmissions, diagnoses
    archive/<id>/checked.json     the proved IR (only when proved)
    archive/<id>/evaluation/      evaluate(): proposal.json, outcome.json, proof/, device/
    campaign.json                 aggregate statistics
"""

from collections import Counter
from collections.abc import Callable
import json
import os
from pathlib import Path
import re
import threading
import time

from . import profile as profiling
from .evaluate import evaluate
from .ir import validate
from .proof import Shape, digest, save
from .search import BudgetExhausted
from .workspace import GUIDE, Workspace

__all__ = ['FEEDBACK', 'TOOLS', 'Campaign', 'best', 'prompt', 'replay', 'tools']

FEEDBACK = ('cycles', 'fast', 'deep')
GRID = 2  # Fixed 2x2 compute rectangle.
MAX_TEXT = 6000  # Characters of rendered IR, workspace text or syntax per tool result.
MAX_ERROR = 1500
MAX_ROWS = 40
_CANDIDATE = re.compile(r'w\d+\.\d+\Z')
_ABSOLUTE = re.compile(r'(?<![\w)\]])/(?:[\w.+@-]+/)+[\w.+@-]*')
_MARKERS = ('(* BEGIN PUBLIC CONTRACT *)', '(* END PUBLIC CONTRACT *)')
_PRIVATE_KEYS = frozenset({'artifact', 'artifacts', 'run_dir', 'detail_artifact'})
_RETRYABLE = frozenset({'controller_error', 'budget_exhausted'})  # never deduplicated against


# ---------------------------------------------------------------------------
# Native tool schemas. Only keywords accepted by agentic.search are used.

def _tool(name: str, description: str, properties: dict | None = None,
          required: tuple[str, ...] = ()) -> dict:
    return {'type': 'function', 'function': {
        'name': name, 'description': description,
        'parameters': {'type': 'object', 'properties': properties or {},
                       'required': list(required), 'additionalProperties': False}}}


def _string(description: str, longest: int, shortest: int = 1) -> dict:
    return {'type': 'string', 'minLength': shortest, 'maxLength': longest,
            'description': description}


_REVISION = {'type': 'integer', 'minimum': 0,
             'description': 'Workspace revision the request is based on (stale revisions are rejected).'}
_ROOT = _string('Name of the workspace definition of type kernel.', 64)
_KERNEL = _string('Candidate ID, e.g. "w0.3".', 32)
_DEFINITION = {'type': 'object', 'additionalProperties': False,
               'required': ['name', 'type', 'body'],
               'properties': {'name': _string('Definition name, [a-z][A-Za-z0-9_]*.', 64),
                              'type': _string('Gallina type, e.g. "list statement".', 2000),
                              'body': _string('Gallina term (no "Definition", no trailing period).',
                                              20000)}}

TOOLS = [
    _tool('inspect', 'Read public information. subject: contract (job, interface, prover coverage); '
          'syntax (workspace Gallina grammar and allowed library; target filters lines by a word); '
          'example (an unrelated small kernel showing the syntax); workspace (your definitions at '
          'the current revision; target = one name for its full text); ir (the IR of your last check, '
          'or "<candidate>[:path]"; path like "body/1/compute/0/statements/2"); regions (stable region '
          'IDs of your last check or of a candidate); candidate (a visible candidate; '
          'target "<id>" or "<id>/<definition>").',
          {'subject': {'type': 'string', 'enum': ['contract', 'syntax', 'example', 'workspace', 'ir',
                                                  'regions', 'candidate']},
           'target': _string('Optional selector, see subject.', 200, 0)},
          ('subject',)),
    _tool('edit', 'Replace or add named definitions in order, then remove names, against one revision. '
          'Each successful step creates a new revision; on the first failure the rest is skipped and '
          'the current revision is returned. Optional root: also run check on the result.',
          {'revision': _REVISION,
           'definitions': {'type': 'array', 'maxItems': 24, 'items': _DEFINITION},
           'remove': {'type': 'array', 'maxItems': 24, 'items': _string('Definition name.', 64)},
           'root': _string('Optional definition of type kernel to check afterwards.', 64)},
          ('revision',)),
    _tool('check', 'Typecheck and materialize a revision, validate its structure against the job '
          'interface and prover coverage, and show what changed. No simulator cost, no correctness claim.',
          {'revision': _REVISION, 'root': _ROOT}, ('revision', 'root')),
    _tool('submit', 'Freeze a revision as a candidate, prove it automatically against the contract, '
          'then build, validate and measure it on the simulator if proved. Spends one simulator launch '
          'when proved. Returns the candidate and its first failed gate or measured outcome.',
          {'revision': _REVISION, 'root': _ROOT,
           'hypothesis': _string('What this change should do and why.', 800),
           'prediction': _string('Expected measurable outcome, e.g. "proves; cycles below 900".', 300)},
          ('revision', 'root', 'hypothesis', 'prediction')),
    _tool('profile', 'Cached measurement of a measured candidate with deltas against its parent and '
          'the best visible candidate. No simulator cost.',
          {'kernel': _KERNEL}, ('kernel',)),
    _tool('diagnose', 'Spend one simulator launch to test one bottleneck question on a measured '
          'candidate. region = "<question>:<region id>" with question time (instrumented timing), exec '
          '(instruction trace) or wait (stream arrivals); region IDs come from inspect regions. '
          'Returns findings, uncertainty and a suggested next probe.',
          {'kernel': _KERNEL, 'region': _string('e.g. "time:pe:1,0" or "exec:body/1/compute/0".', 200)},
          ('kernel', 'region')),
    _tool('history', 'Bounded summary of visible candidates (parent graph, hypotheses, outcomes), '
          'findings and remaining budget.'),
    _tool('checkout', 'Restore a visible candidate\'s exact definitions into your workspace as a new '
          'revision, to branch from it.',
          {'kernel': _KERNEL}, ('kernel',)),
]


def tools(feedback: str = 'deep') -> list[dict]:
    """The tool list of one ablation arm: diagnose only with deep feedback."""
    if feedback not in FEEDBACK:
        raise ValueError(f'feedback must be one of {FEEDBACK}')
    return [t for t in TOOLS if feedback == 'deep' or t['function']['name'] != 'diagnose']


# ---------------------------------------------------------------------------
# Public text. No reference kernels, schedules, traces or outputs appear here.

def _contract(path: Path) -> str:
    text = path.read_text()
    start, stop = text.find(_MARKERS[0]), text.find(_MARKERS[1])
    if start < 0 or stop < start:
        raise RuntimeError(f'{path.name} has no public contract section')
    return text[start + len(_MARKERS[0]):stop].strip()


def _interface(shape: Shape) -> str:
    mt, kt, nt = shape
    return f'''Fixed job: C = A*B over IEEE binary32 on a {GRID}x{GRID} PE rectangle (PEs are (x,y), x,y in {{0,1}}).
mt={mt} kt={kt} nt={nt} are LOCAL tile dimensions: each PE's a[{mt * kt}] is an mt x kt = {mt}x{kt} tile,
b[{kt * nt}] is a kt x nt = {kt}x{nt} tile and c[{mt * nt}] is an mt x nt = {mt}x{nt} tile, all
column-major. The global matrices are {GRID}x larger in each PE-grid direction: A is
{GRID}mt x {GRID}kt = {GRID * mt}x{GRID * kt}, B is {GRID}kt x {GRID}nt = {GRID * kt}x{GRID * nt}, C is
{GRID}mt x {GRID}nt = {GRID * mt}x{GRID * nt}.
Interface (fixed host loader and readback; no host code is yours):
- Every PE has extern F32 1-D Place fields a[{mt * kt}], b[{kt * nt}], c[{mt * nt}], column-major:
  a[i+k*{mt}] = A[y*{mt}+i][x*{kt}+k]   (i in 0..{mt - 1}, k in 0..{kt - 1})
  b[k+j*{kt}] = B[y*{kt}+k][x*{nt}+j]   (k in 0..{kt - 1}, j in 0..{nt - 1})
  and at the end c[i+j*{mt}] = C[y*{mt}+i][x*{nt}+j]   (i in 0..{mt - 1}, j in 0..{nt - 1}).
- c holds +0.0f everywhere at start. a and b hold arbitrary f32 bits; their initial values define A and
  B, and they may be overwritten or reused as scratch. Only c is observed at the end. Every other field
  is private scratch with arbitrary initial contents and must be written before it is read.
Math: C[i][j] = s[{GRID * kt}] with s[0] = +0.0f and s[k+1] = RN32(s[k] + RN32(A[i][k]*B[k][j])) for k
ascending, round-to-nearest-even, bit-exact including signed zeros, subnormals, infinities and NaNs (NaN
payloads may differ). No fused multiply-add, no reassociation; swapping the operands of one * or + is fine.
Prover coverage (anything outside is "unproved", not wrong):
- The kernel name is free; parameters and arguments are []. Top level holds one Place covering exactly
  the 2x2 grid from (0,0), then Dataflow and Phase blocks (no nested phases, no MetaFor). Fields are F32
  scalars or 1-D F32 arrays with an integer-literal length, at most 12288 words of scratch per PE; a, b,
  c are the only extern fields; names match [A-Za-z][A-Za-z0-9_]* and are unique.
- Compute grids use integer-literal ranges within [0,2)x[0,2); at most one compute block per PE per phase.
  Inside a compute block, x and y take each PE's own coordinates.
- Streams are Relative F32 with static non-zero offsets inside the Dataflow grid (no multicast or extern
  streams, no Close); each stream has a single sender and a single receiver, sends name a declared stream
  directly, and every value sent is received.
- Statements: Assign (to a scalar field or arr[index] with one index), Send (whole array or one element),
  Receive (whole array), Foreach/For/Map with one i32 index and one bounded range, Await. No Async block;
  a Send/Receive completion is awaited by the very next statement. A Map body has the form
  x[k] = f(y[k], constants), k being the map index. Integer index arithmetic is i32 without overflow.
- f32 Plus/Minus/Times/Divide and FusedMultiplyAdd are kept exactly as written (the contract needs
  separate Times and Plus).
- Communication must be deadlock-free with zero buffering (rendezvous); every PE finishes all its phases.
  The controller derives the PE phase schedule from your communication; you do not supply it.

Gates, in order: check() only elaborates the Gallina, materializes the IR and validates structure (no
proof, no lowering, no simulator cost). submit() validates, then runs the compiler-owned prover (no
simulator cost); only if proved does it lower to CSL, build and spend one simulator launch, then take a
fast profile unless this arm is cycles-only. An invalid or unproved candidate is never lowered or
simulated and has no profile. A proof does not guarantee that lowering, compilation or the simulator
succeed.

Lowering note (backend, not the prover): an array store destination index is evaluated during lowering.
It works as an integer literal, a bare loop/map variable, or arithmetic on literals only; arithmetic
involving a variable or coordinate (e.g. c[i+2*j], c[x*3+k], c[k+1]) fails lowering every time, even when
the kernel is proved. x and y are not folded inside store indices, and '/' between literals can produce a
non-integer index, so avoid '/' in indices.'''


def prompt(shape: Shape, feedback: str = 'deep') -> str:
    """Cold system prompt: contract, interface, coverage, tools and rules. No solutions."""
    if feedback not in FEEDBACK:
        raise ValueError(f'feedback must be one of {FEEDBACK}')
    measurement = {
        'cycles': 'submit and profile report only whole-job cycles.',
        'fast': 'submit and profile report cycles plus per-PE latency, memory and lowering counts, '
                'with deltas against the parent and the best visible candidate.',
        'deep': 'submit and profile report cycles plus per-PE latency, memory and lowering counts, '
                'with deltas; diagnose spends one simulator launch to answer one bottleneck question.',
    }[feedback]
    return f'''You write a SpaDA spatial-IR kernel for a Cerebras WSE-3 as named Gallina definitions in a
private workspace. A compiler-owned prover checks every submission against the contract below; only proved
programs reach the simulator. The goal is the lowest whole-job simulator cycle count (upload to readback)
of a proved program that also passes target validation. You cannot approve a kernel; the controller decides.

{_interface(shape)}

Workflow:
1. inspect("syntax") for the term grammar and allowed library; inspect("example") for an unrelated kernel.
2. edit(revision, definitions=[{{name, type, body}}, ...], root?) writes several helpers in one call; the
   root definition has type kernel. Prefer few, larger edits. check(revision, root) materializes the IR
   and reports structural problems without simulator cost.
3. submit(revision, root, hypothesis, prediction) proves, builds and measures. Identical IR is never
   evaluated twice. A failed proof names the first failed gate; repair your program, not the contract.
4. {measurement}
5. history() lists the candidates visible to you as a parent graph with outcomes and the remaining budget;
   checkout(id) branches from a candidate's exact definitions. inspect("ir"/"regions") reads IR slices.
Rules: there are no reference kernels, prior solutions or hidden files to read. Every model token, proof
and simulator launch is charged to one budget; stop when further work is unlikely to pay off.'''


EXAMPLE = '''Unrelated example (not the job): on a 2x1 grid, PE (0,0) sends its 4-element array u east and
PE (1,0) receives it into v, then doubles v. Edit these definitions, then check(revision, "ping").

{"name": "xy", "type": "list typed_id", "body": "[coord \\"x\\"; coord \\"y\\"]"}
{"name": "tile", "type": "Z -> Z -> subgrid",
 "body": "fun x y => Grid (interval x (x + 1)%Z) (interval y (y + 1)%Z)"}
{"name": "vec", "type": "string -> field",
 "body": "fun s => Field (Array (Scalar F32) [int 4]) (named s) false"}
{"name": "cell", "type": "string -> expression", "body": "fun s => Slice (named s) [var \\"k\\"]"}
{"name": "ping", "type": "kernel", "body": "Kernel \\"ping\\" [] [] [
  Place xy (rectangle 2 1) [vec \\"u\\"; vec \\"v\\"];
  Dataflow xy (rectangle 2 1)
    [StreamDecl (Stream F32 (Some (int 4))) (named \\"east\\") (Relative (int 1) (int 0) auto_route)];
  Phase [
    Compute xy (tile 0 0) [Send (var \\"u\\") (var \\"east\\") (Some (named \\"sent\\")); Await (named \\"sent\\")];
    Compute xy (tile 1 0) [Receive (var \\"v\\") (var \\"east\\") None]];
  Phase [Compute xy (tile 1 0)
    [For [coord \\"k\\"] [interval 0 4] [Assign (cell \\"v\\") (Binary (cell \\"v\\") Plus (cell \\"v\\"))]]]]"}'''

EXAMPLE_DEFINITIONS = [json.loads(item, strict=False) for item in re.findall(
    r'^\{"name".*?\}$', EXAMPLE, re.M | re.S)]


# ---------------------------------------------------------------------------
# IR views: compact rendering, slices, structure signatures and change sets.

def _render(node) -> str:
    if isinstance(node, list):
        return '[' + '; '.join(map(_render, node)) + ']'
    if not isinstance(node, dict):
        return json.dumps(node)
    tag = node.get('$node')
    get = node.get
    match tag:
        case 'Expression':
            return _render(get('value'))
        case 'Identifier':
            return get('name') + (f"@{get('version')}" if get('version') else '')
        case 'ConstantLiteral':
            value = get('value')
            if isinstance(value, dict):
                return f"{value.get('type')}:{value.get('bits'):#x}"
            return json.dumps(value)
        case 'BinaryOperator':
            return f"({_render(get('left'))} {get('op')} {_render(get('right'))})"
        case 'UnaryOperator':
            return f"({get('op')} {_render(get('value'))})"
        case 'MultiplyAccumulateOperator':
            return f"fma({_render(get('a'))}, {_render(get('b'))}, {_render(get('c'))})"
        case 'TernaryOperator':
            return f"({_render(get('cond'))} ? {_render(get('if_true'))} : {_render(get('if_false'))})"
        case 'ArraySlice':
            return _render(get('array')) + '[' + ', '.join(map(_render, get('indices'))) + ']'
        case 'RangeExpression':
            parts = [_render(get('start')), _render(get('stop')) if get('stop') else '']
            if get('step'):
                parts.append(_render(get('step')))
            return ':'.join(parts)
        case '$scalar':
            return get('name')
        case 'ArrayType':
            return _render(get('base_type')) + '[' + ', '.join(map(_render, get('shape'))) + ']'
        case 'StreamType':
            size = get('buffer_size')
            return f"stream<{_render(get('element_type'))}{', ' + _render(size) if size else ''}>"
        case 'TypedIdentifier':
            return f"{_render(get('identifier'))}:{_render(get('dtype'))}"
        case 'Completion':
            return _render(get('name'))
    fields = ', '.join(f'{key}={_render(value)}' for key, value in node.items()
                       if key != '$node' and value is not None)
    return f'{tag}{{{fields}}}'


def _clip(text: str, limit: int = MAX_TEXT, hint: str = 'select a narrower target') -> str:
    return text if len(text) <= limit else text[:limit] + f' ... [truncated; {hint}]'


def _resolve(ir: dict, path: str):
    node = ir
    for part in filter(None, path.split('/')):
        try:
            node = node[int(part)] if isinstance(node, list) else node[part]
        except (KeyError, IndexError, ValueError, TypeError):
            raise ValueError(f'no IR node at "{path}" (stopped at "{part}")') from None
    return node


def _walk(node):
    yield node
    if isinstance(node, dict):
        for key, value in node.items():
            if key != '$node':
                yield from _walk(value)
    elif isinstance(node, list):
        for value in node:
            yield from _walk(value)


def _summary(ir: dict) -> dict:
    """Static counts: PE roles, message pattern and arithmetic schedule, never semantics."""
    count, streams, fields = Counter(), [], []
    for node in _walk(ir):
        if not isinstance(node, dict):
            continue
        tag = node.get('$node')
        if tag == 'BinaryOperator':
            count[node.get('op')] += 1
        elif tag == 'MultiplyAccumulateOperator':
            count['fma'] += 1
        elif tag in ('Phase', 'ComputeBlock', 'SendStatement', 'ReceiveStatement', 'ForStatement',
                     'MapStatement', 'ForeachStatement', 'AsyncBlock'):
            count[tag] += 1
        elif tag == 'StreamDeclaration':
            source = node.get('stream') or {}
            kind = {'RelativeStreamDeclaration': 'rel', 'MulticastRangeStreamDeclaration': 'mc'}.get(
                source.get('$node'), 'ext')
            offset = f"({_render(source['dx'])},{_render(source['dy'])})" if 'dx' in source else ''
            streams.append(f"{_render(node.get('stream_name'))}={kind}{offset}")
        elif tag == 'FieldDeclaration':
            mark = '!' if node.get('is_extern') else ''
            fields.append(f"{mark}{_render(node.get('field_name'))}:{_render(node.get('dtype'))}")
    return {
        'phases': count['Phase'], 'compute_blocks': count['ComputeBlock'],
        'fields': fields, 'streams': streams,
        'statements': {key: count[tag] for key, tag in (
            ('send', 'SendStatement'), ('receive', 'ReceiveStatement'), ('for', 'ForStatement'),
            ('map', 'MapStatement'), ('foreach', 'ForeachStatement'), ('async', 'AsyncBlock'))
            if count[tag]},
        'arithmetic': {op: count[op] for op in ('*', '+', '-', 'fma') if count[op]},
    }


def structure(ir: dict) -> str:
    """Diversity signature: phases, compute blocks, stream offsets, statement and operator counts."""
    s = _summary(ir)
    offsets = sorted({stream.split('=', 1)[1] for stream in s['streams']})
    statements = ','.join(f'{k}{v}' for k, v in s['statements'].items())
    arithmetic = ','.join(f'{k}{v}' for k, v in s['arithmetic'].items())
    return (f"phases={s['phases']} compute={s['compute_blocks']} streams={len(s['streams'])}"
            f"{''.join(offsets)} stmts={statements} ops={arithmetic}")


def changes(old: dict, new: dict, limit: int = 12) -> list[str]:
    """Paths (region-style, at most statement depth) where two IR trees differ."""
    out: list[str] = []

    def visit(a, b, path):
        if a == b or len(out) >= limit:
            return
        leaf = (type(a) is not type(b) or not isinstance(a, (dict, list)) or len(path) >= 6
                or (isinstance(a, list) and len(a) != len(b))
                or (isinstance(a, dict) and (a.get('$node') != b.get('$node') or a.keys() != b.keys())))
        if leaf:
            out.append('/'.join(map(str, path)) or 'kernel')
            return
        for key, value in (a.items() if isinstance(a, dict) else enumerate(a)):
            if key != '$node':
                visit(value, b[key], (*path, key))

    visit(old, new, ())
    return out


def _safe(message: str, limit: int = MAX_ERROR) -> str:
    return _clip(_ABSOLUTE.sub('<path>', str(message)), limit, 'message shortened')


def _compact(value):
    """Drop paths, empties and None values from profile/diagnose output."""
    if isinstance(value, dict):
        return {k: _compact(v) for k, v in value.items()
                if k not in _PRIVATE_KEYS and v is not None and v != [] and v != {}}
    if isinstance(value, list):
        return [_compact(v) for v in value]
    return value


def _eligible(record: dict) -> bool:
    cycles = record.get('cycles')
    return (record.get('status') == 'measured' and record.get('proved') is True
            and record.get('validated') is True and type(cycles) is int and cycles > 0)


def _save_atomic(path: Path, value) -> None:
    partial = path.with_name(path.name + '.partial')
    save(partial, value)
    os.replace(partial, path)


def _load(archive: Path) -> list[dict]:
    """Persisted records in submission order."""
    records = [json.loads(p.read_text()) for p in archive.glob('*/record.json')]
    return sorted(records, key=lambda r: (r['submitted_seconds'], r['id']))


def _fastest(records) -> dict | None:
    ranked = [r for r in records if _eligible(r)]
    return min(ranked, key=lambda r: r['cycles']) if ranked else None  # earliest wins ties


def best(directory: Path) -> Path | None:
    """Like Campaign.best, read from a finished campaign directory on disk."""
    archive = Path(directory) / 'archive'
    winner = _fastest(_load(archive)) if archive.is_dir() else None
    return archive / winner['id'] if winner else None


# ---------------------------------------------------------------------------
# Campaign and sessions.

class Campaign:
    """Session factory, archive and ranking for one search arm. Thread-safe."""

    def __init__(self, directory: Path, shape: Shape, *, feedback: str = 'deep'):
        if feedback not in FEEDBACK:
            raise ValueError(f'feedback must be one of {FEEDBACK}')
        self.directory = Path(directory).resolve()
        self.shape = tuple(shape)
        self.feedback = feedback
        self.model = self.directory / 'model'
        self.api = self.directory / 'api'
        if not (self.api / 'SpadaIR.vo').is_file() or not (self.model / 'Matmul.v').is_file():
            raise FileNotFoundError('directory must be prepared by proof.prepare first')
        self.contract = _contract(self.model / 'Matmul.v') + '\n\n' + _interface(self.shape)
        self.archive = self.directory / 'archive'
        self.archive.mkdir(exist_ok=True)
        (self.directory / 'workspaces').mkdir(exist_ok=True)
        self.tools = tools(feedback)
        self._lock = threading.Condition()
        self._records: dict[str, dict] = {}   # id -> record (insertion order = submission order)
        self._hashes: dict[tuple, str] = {}   # (scope, ir_hash) -> id
        self._pending: set[tuple] = set()
        self._sessions: dict[int, 'Session'] = {}
        self._irs: dict[str, dict] = {}
        self._diagnosing: dict[str, threading.Lock] = {}
        self._started = time.monotonic()
        self._counts = Counter()
        self._first: dict[str, float] = {}
        for record in _load(self.archive):  # reopening never resets an archive
            self._records[record['id']] = record
            if record['status'] not in _RETRYABLE:
                scope = ('shared',) if record['shared'] else ('worker', record['worker'])
                self._hashes[(scope, record['ir_hash'])] = record['id']
        if self._records:
            self._started -= max(r['submitted_seconds'] for r in self._records.values())

    def __call__(self, worker: int, reserve_launch: Callable[[], None], shared: bool) -> 'Session':
        with self._lock:
            session = self._sessions.get(worker)
            if session is None:
                session = self._sessions[worker] = Session(self, worker, reserve_launch, shared)
            elif session.shared != bool(shared):
                raise ValueError(f'worker {worker} already runs with shared={session.shared}')
            return session

    # -- ranking and statistics
    def best(self) -> Path | None:
        """Archive directory (with checked.json) of the fastest eligible candidate of any worker."""
        with self._lock:
            winner = _fastest(self._records.values())
            return self.archive / winner['id'] if winner else None

    def stats(self) -> dict:
        with self._lock:
            records = list(self._records.values())
            best = self.best()
            return {
                'feedback': self.feedback, 'workers': len(self._sessions),
                'submissions': self._counts['submissions'], 'evaluated': len(records),
                'deduplicated': self._counts['deduplicated'], 'launches': self._counts['launches'],
                'diagnoses': self._counts['diagnoses'],
                'proved': sum(r['proved'] for r in records),
                'measured': sum(_eligible(r) for r in records),
                'by_status': dict(Counter(r['status'] for r in records)),
                'first_proof_seconds': self._first.get('proved'),
                'first_measured_seconds': self._first.get('measured'),
                'best': {'id': best.name, 'cycles': self._records[best.name]['cycles']} if best else None,
            }

    def _persist(self, record: dict) -> None:
        _save_atomic(self.archive / record['id'] / 'record.json', record)
        _save_atomic(self.directory / 'campaign.json', self.stats())

    # -- visibility: one rule for every tool, same error whether hidden or absent
    def visible(self, session: 'Session', cid: str) -> dict:
        with self._lock:
            record = self._records.get(cid)
            if record is None or not self._sees(session, record):
                raise ValueError(f'unknown candidate "{cid}"')
            return record

    def _sees(self, session: 'Session', record: dict) -> bool:
        return record['worker'] == session.worker or (session.shared and record['shared'])

    def _visible(self, session: 'Session') -> list[dict]:
        with self._lock:
            return [r for r in self._records.values() if self._sees(session, r)]

    def ir(self, cid: str) -> dict:
        with self._lock:
            cached = self._irs.get(cid)
        if cached is None:
            folder = self.archive / cid
            source = folder / 'checked.json'
            if not source.exists():
                source = folder / 'evaluation' / 'proposal.json'
            cached = json.loads(source.read_text())
            with self._lock:
                self._irs[cid] = cached
        return cached

    def _best_visible(self, session: 'Session', exclude: str | None = None) -> dict | None:
        return _fastest(r for r in self._visible(session) if r['id'] != exclude)

    # -- submission
    def submit(self, session: 'Session', ir: dict, snapshot: dict, root: str, revision: int,
               hypothesis: str, prediction: str) -> dict:
        key = digest(ir)
        scope = ('shared',) if session.shared else ('worker', session.worker)
        # Proofs and builds precede the launch reservation; never start them past the deadline.
        remaining = getattr(session._reserve, 'remaining', None)
        if callable(remaining) and remaining().get('seconds', 1) <= 0:
            raise BudgetExhausted('search deadline passed; submission not evaluated')
        with self._lock:
            self._counts['submissions'] += 1
            while (scope, key) in self._pending:
                self._lock.wait()
            existing = self._hashes.get((scope, key))
            if existing is not None:
                record = self._records[existing]
                self._counts['deduplicated'] += 1
                record['resubmissions'].append({
                    'worker': session.worker, 'revision': revision, 'root': root,
                    'hypothesis': hypothesis, 'prediction': prediction,
                    'seconds': round(time.monotonic() - self._started, 3)})
                self._persist(record)
                session.base = existing
                return self.feedback_for(session, record, duplicate=True)
            cid = f'w{session.worker}.{session.count}'
            path = self.archive / cid
            path.mkdir()  # a clash means a reused worker ID: fail before touching the archive
            session.count += 1
            self._pending.add((scope, key))
        record = {
            'id': cid, 'worker': session.worker, 'shared': session.shared, 'parent': session.base,
            'root': root, 'revision': revision, 'hypothesis': hypothesis, 'prediction': prediction,
            'ir_hash': key, 'structure': structure(ir), 'status': 'pending', 'proved': False,
            'validated': False, 'cycles': None, 'error': None, 'resubmissions': [], 'diagnoses': [],
            'submitted_seconds': round(time.monotonic() - self._started, 3),
        }
        exhausted = None
        try:
            save(path / 'submission.json', {
                'format': 'agentic.submission.v1', 'id': cid, 'worker': session.worker,
                'parent': session.base, 'root': root, 'revision': revision,
                'hypothesis': hypothesis, 'prediction': prediction, 'shape': list(self.shape),
                'ir_hash': key, 'snapshot': snapshot, 'snapshot_sha256': digest(snapshot)})
            began = time.monotonic()
            # evaluate() owns every gate, including structural validation: outside the
            # checked subset is "unproved", a real IR/ABI violation is "incorrect".
            try:
                outcome = evaluate(self.model, path / 'evaluation', ir, self.shape,
                                   session.reserve, fast_profile=self.feedback != 'cycles')
            except BudgetExhausted as exc:
                exhausted = exc
                proved = (path / 'evaluation' / 'checked.json').exists()
                outcome = {'ir_hash': key, 'proved': proved, 'validated': False, 'cycles': None,
                           'status': 'budget_exhausted', 'error': str(exc)}
            record['evaluation_seconds'] = round(time.monotonic() - began, 3)
            for name in ('status', 'proved', 'validated', 'cycles', 'gate', 'error', 'feedback',
                         'profile', 'profile_error', 'observation'):
                if outcome.get(name) is not None:
                    record[name] = outcome[name]
            if record['proved'] and (path / 'evaluation' / 'checked.json').exists():
                (path / 'checked.json').write_bytes((path / 'evaluation' / 'checked.json').read_bytes())
        finally:
            with self._lock:
                if record['status'] == 'pending':
                    record.update(status='controller_error', error='evaluation did not finish')
                if record['status'] not in _RETRYABLE:  # infrastructure or budget stops may be retried
                    self._hashes[(scope, key)] = cid
                self._records[cid] = record
                self._pending.discard((scope, key))
                self._irs[cid] = ir
                now = round(time.monotonic() - self._started, 3)
                if record['proved']:
                    self._first.setdefault('proved', now)
                if _eligible(record):
                    self._first.setdefault('measured', now)
                self._lock.notify_all()
                self._persist(record)
        session.base = cid
        result = self.feedback_for(session, record)
        if exhausted is not None:
            raise BudgetExhausted(str(exhausted), result=result)
        return result

    # -- model-facing views
    def candidate(self, record: dict) -> dict:
        return {key: record[key] for key in
                ('id', 'worker', 'parent', 'status', 'proved', 'validated', 'cycles', 'ir_hash',
                 'structure')}

    def feedback_for(self, session: 'Session', record: dict, *, duplicate: bool = False) -> dict:
        out: dict = {'candidate': self.candidate(record)}
        if duplicate:
            out['duplicate'] = 'identical IR was already evaluated; returning that candidate'
        if record.get('gate'):
            out['gate'] = record['gate']
        if record.get('error'):
            out['error'] = _safe(record['error'])
        if record.get('feedback'):  # structured prover detail, agent-safe by contract
            text = json.dumps(record['feedback'])
            out['detail'] = record['feedback'] if len(text) <= MAX_TEXT // 2 else _safe(text, MAX_TEXT // 2)
        if record.get('observation') is not None:
            out['observation'] = _safe(json.dumps(_compact(record['observation'])), 800)
        with self._lock:
            parent = self._records.get(record['parent']) if record['parent'] else None
        best = self._best_visible(session, exclude=record['id'])
        if _eligible(record):
            deltas = {}
            for label, other in (('parent', parent), ('best', best)):
                if other is not None and _eligible(other):
                    entry = {'id': other['id'], 'cycles': other['cycles'],
                             'cycles_delta': record['cycles'] - other['cycles']}
                    if self.feedback != 'cycles' and other.get('profile') and record.get('profile'):
                        entry['profile_delta'] = _compact(
                            profiling.delta(record['profile'], other['profile']))
                    deltas[label] = entry
            if deltas:
                out['versus'] = deltas
            if self.feedback != 'cycles' and record.get('profile'):
                out['profile'] = _compact(record['profile'])
        elif best is not None:
            out['best_visible'] = {'id': best['id'], 'cycles': best['cycles']}
        out['private'] = {'archive': f"archive/{record['id']}", 'worker': record['worker']}
        return out

    def diagnose(self, session: 'Session', cid: str, region: str) -> dict:
        if self.feedback != 'deep':
            raise ValueError('diagnose is not available in this campaign')
        record = self.visible(session, cid)
        if not _eligible(record):
            raise ValueError(f'{cid} has no measurement to diagnose (status {record["status"]})')
        with self._lock:
            lock = self._diagnosing.setdefault(cid, threading.Lock())
        with lock:
            result = profiling.diagnose(self.archive / cid / 'evaluation' / 'device', region,
                                        self.ir(cid), self.shape, session.reserve)
        findings = [{'region': f.get('region'), 'inferred': f.get('inferred'),
                     'next_probe': f.get('next_probe')} for f in result.get('findings', [])]
        with self._lock:
            self._counts['diagnoses'] += 1
            record['diagnoses'].append({'worker': session.worker, 'region': region,
                                        'cached': result.get('cached'), 'findings': findings,
                                        'artifact': result.get('artifact')})
            self._persist(record)
        out = _compact(result)
        text = json.dumps(out)
        while len(text) > MAX_TEXT and out.get('findings'):
            out['findings'] = out['findings'][:-1]
            out['truncated_findings'] = True
            text = json.dumps(out)
        out['private'] = {'artifact': result.get('artifact'), 'candidate': cid}
        return out

    def history(self, session: 'Session') -> dict:
        records = self._visible(session)
        best = self._best_visible(session)
        rows = records[-(MAX_ROWS - 1):]
        if best is not None and best not in rows:
            rows.insert(0, best)
        lines = []
        for r in rows:
            outcome = (f"{r['cycles']} cycles" if _eligible(r)
                       else r['status'] + (f" at {r['gate']}" if r.get('gate') else ''))
            reason = f" | {_safe(r['error'], 100).splitlines()[0]}" if r.get('error') and not _eligible(r) else ''
            lines.append(f"{r['id']} <- {r['parent'] or 'cold'}: {outcome}{reason} | {r['structure']}"
                         f" | {r['hypothesis'][:120]}")
        findings = [f"{r['id']} {d['region']}: {f['inferred']}"[:240]
                    for r in records for d in r['diagnoses'][-2:] for f in d['findings'][:2]
                    if f.get('inferred')][-8:]
        out = {'workspace': {'revision': session.workspace.revision, 'base': session.base},
               'candidates': lines, 'omitted': max(0, len(records) - len(rows)),
               'best': best['id'] if best else None,
               'failures': dict(Counter(r['status'] for r in records if not _eligible(r))),
               'launches_used': session.launches}
        if findings:
            out['findings'] = findings
        remaining = getattr(session._reserve, 'remaining', None)
        if callable(remaining):
            out['budget'] = remaining()
        return out


class Session:
    """One worker's tool callable: (tool name, validated arguments) -> result dict."""

    def __init__(self, campaign: Campaign, worker: int, reserve: Callable[[], None], shared: bool):
        self.campaign, self.worker, self.shared = campaign, worker, bool(shared)
        self._reserve = reserve
        self.workspace = Workspace(campaign.directory / 'workspaces' / str(worker), campaign.api)
        self.base: str | None = None
        self.count = 1 + max((int(p.name.partition('.')[2]) for p in campaign.archive.glob(f'w{worker}.*')),
                             default=-1)
        self.launches = 0
        self.last: tuple[int, str, dict] | None = None

    def reserve(self) -> None:
        self._reserve()
        self.launches += 1
        with self.campaign._lock:
            self.campaign._counts['launches'] += 1

    def __call__(self, name: str, args: dict) -> dict:
        handler = getattr(self, f'tool_{name}', None)
        if handler is None or name not in {t['function']['name'] for t in self.campaign.tools}:
            return {'error': f'unknown tool "{name}"'}
        try:
            return handler(**args)
        except ValueError as exc:
            return {'error': _safe(exc)}

    def close(self) -> None:
        self.last = None

    # -- tools
    def tool_inspect(self, subject: str, target: str = '') -> dict:
        target = target.strip()
        if subject == 'contract':
            return {'contract': self.campaign.contract}
        if subject == 'syntax':
            if not target:
                return {'syntax': GUIDE}
            lines = [line for line in GUIDE.splitlines() if target.lower() in line.lower()]
            return {'syntax': '\n'.join(lines[:60]) or f'no syntax line mentions "{target}"'}
        if subject == 'example':
            return {'example': EXAMPLE}
        if subject == 'workspace':
            return self._workspace(target)
        if subject == 'candidate':
            return self._candidate(target)
        cid, _, path = target.partition(':') if _CANDIDATE.match(target.partition(':')[0]) else ('', '', target)
        if cid:
            self.campaign.visible(self, cid)
            ir = self.campaign.ir(cid)
        elif self.last is not None:
            ir = self.last[2]
        else:
            raise ValueError('no IR yet: run check first or name a candidate')
        if subject == 'ir':
            text = _render(_resolve(ir, path))
            return {'ir': _clip(text, hint='inspect a deeper path such as body/1/compute/0')}
        # Lowered task names are fast/deep feedback; a failed build has no layout to read.
        device = self.campaign.archive / cid / 'evaluation' / 'device' if cid else None
        lowered = (device is not None and self.campaign.feedback != 'cycles'
                   and (device / 'layout.csl').is_file())
        found = profiling.regions(ir, device if lowered else None)
        lines = [f"{r['id']} {r.get('kind', '')} {r.get('pes', '')}".strip() for r in found['regions']]
        return {'regions': _clip('\n'.join(lines)), 'truncated': found.get('truncated', False)}

    def _workspace(self, name: str) -> dict:
        snapshot = self.workspace.snapshot()
        definitions = snapshot['definitions']
        if name:
            for d in definitions:
                if d['name'] == name:
                    return {'revision': snapshot['revision'], 'definition': d}
            raise ValueError(f'no definition "{name}" at revision {snapshot["revision"]}')
        out = {'revision': snapshot['revision'], 'base': self.base}
        if sum(len(d['body']) + len(d['type']) for d in definitions) <= MAX_TEXT:
            out['definitions'] = definitions
        else:
            out['definitions'] = [f"{d['name']} : {d['type']}  ({len(d['body'])} chars)"
                                  for d in definitions]
            out['note'] = 'bodies omitted; inspect workspace with a name as target'
        return out

    def _candidate(self, target: str) -> dict:
        cid, _, name = target.partition('/')
        record = self.campaign.visible(self, cid)
        definitions = json.loads((self.campaign.archive / cid / 'submission.json').read_text())[
            'snapshot']['definitions']
        if name:
            for d in definitions:
                if d['name'] == name:
                    return {'candidate': cid, 'definition': d}
            raise ValueError(f'{cid} has no definition "{name}"')
        children = [r['id'] for r in self.campaign._visible(self) if r['parent'] == cid]
        out = {**self.campaign.candidate(record), 'root': record['root'],
               'hypothesis': record['hypothesis'], 'prediction': record['prediction'],
               'children': children,
               'definitions': [f"{d['name']} : {d['type']}" for d in definitions]}
        if self.shared:
            out['worker'] = record['worker']
        if record.get('error'):
            out['error'] = _safe(record['error'], 600)
        hypotheses = [r['hypothesis'][:160] for r in record['resubmissions']
                      if self.campaign._sees(self, {'worker': r['worker'], 'shared': self.shared})]
        if hypotheses:
            out['resubmitted_hypotheses'] = hypotheses[-5:]
        return out

    def tool_edit(self, revision: int, definitions: list | None = None, remove: list | None = None,
                  root: str | None = None) -> dict:
        definitions, remove = definitions or [], remove or []
        if not definitions and not remove:
            raise ValueError('nothing to edit: give definitions and/or remove')
        current, applied, removed, dependents = revision, [], [], set()
        steps = [('edit', d) for d in definitions] + [('remove', n) for n in remove]
        for kind, item in steps:
            try:
                if kind == 'edit':
                    result = self.workspace.edit(item['name'], current, item['type'], item['body'])
                    applied.append(item['name'])
                    dependents.update(result.get('dependents', ()))
                else:
                    result = self.workspace.remove(item, current)
                    removed.append(item)
            except ValueError as exc:
                return {'revision': self.workspace.revision, 'applied': applied, 'removed': removed,
                        'failed': item['name'] if kind == 'edit' else item, 'error': _safe(exc)}
            current = result['revision']
        out = {'revision': current, 'applied': applied}
        if removed:
            out['removed'] = removed
        dependents -= set(applied)
        if dependents:
            out['dependents'] = sorted(dependents)
        if root:
            try:
                out['check'] = self.tool_check(current, root)
            except ValueError as exc:
                out['check'] = {'error': _safe(exc)}
        return out

    def tool_check(self, revision: int, root: str) -> dict:
        ir = self.workspace.check(revision, root)
        self.last = (revision, root, ir)
        key = digest(ir)
        out = {'revision': revision, 'root': root, 'ir_hash': key[:16], 'summary': _summary(ir)}
        try:
            out['schedule_steps'] = len(validate(ir, self.campaign.shape))
            out['valid'] = True
        except ValueError as exc:
            kind = getattr(exc, 'kind', 'invalid')
            # Same split as the prover: outside the checked subset is not a refutation.
            verdict = 'unproved' if kind in ('unsupported', 'stuck', 'resource', 'deadlock') else 'incorrect'
            out.update(valid=False, gate=f'ir:{kind}', submit_would_be=verdict, problem=_safe(exc))
        if self.base is not None:
            out['changed_from'] = {'base': self.base, 'paths': changes(self.campaign.ir(self.base), ir)}
        with self.campaign._lock:
            for record in self.campaign._records.values():
                if (record['ir_hash'] == key and record['status'] not in _RETRYABLE
                        and self.campaign._sees(self, record)):
                    out['duplicate_of'] = record['id']
                    break
        return out

    def tool_submit(self, revision: int, root: str, hypothesis: str, prediction: str) -> dict:
        ir = self.workspace.check(revision, root)
        self.last = (revision, root, ir)
        snapshot = self.workspace.snapshot(revision)
        return self.campaign.submit(self, ir, snapshot, root, revision, hypothesis, prediction)

    def tool_profile(self, kernel: str) -> dict:
        return self.campaign.feedback_for(self, self.campaign.visible(self, kernel))

    def tool_diagnose(self, kernel: str, region: str) -> dict:
        return self.campaign.diagnose(self, kernel, region)

    def tool_history(self) -> dict:
        return self.campaign.history(self)

    def tool_checkout(self, kernel: str) -> dict:
        self.campaign.visible(self, kernel)
        submission = json.loads((self.campaign.archive / kernel / 'submission.json').read_text())
        result = self.workspace.restore(submission['snapshot'])
        self.base, self.last = kernel, None
        return {'revision': result['revision'], 'base': kernel, 'root': submission['root'],
                'definitions': [d['name'] for d in submission['snapshot']['definitions']]}


# ---------------------------------------------------------------------------

def replay(source: Path, directory: Path, shape: Shape, *, proof_only: bool = False,
           reserve: Callable[[], None] = lambda: None) -> dict:
    """Re-materialize a saved submission in a fresh workspace and evaluate it again.

    ``source`` is ``archive/<id>``; ``directory`` must be prepared by proof.prepare. No model call.
    """
    submission = json.loads((Path(source) / 'submission.json').read_text())
    if tuple(submission['shape']) != tuple(shape):
        raise ValueError(f"submission was made for shape {submission['shape']}, not {list(shape)}")
    target = Path(directory) / 'replay' / submission['id']
    workspace = Workspace(target / 'workspace', Path(directory) / 'api')
    if workspace.revision != 0:
        raise ValueError(f'{target} already holds a replay')
    restored = workspace.restore(submission['snapshot'])
    ir = workspace.check(restored['revision'], submission['root'])
    if digest(ir) != submission['ir_hash']:
        raise ValueError('replayed IR differs from the recorded submission')
    result = evaluate(Path(directory) / 'model', target / 'evaluation', ir, tuple(shape), reserve,
                      proof_only=proof_only)
    result['replayed'] = submission['id']
    save(target / 'replay.json', result)
    return result
