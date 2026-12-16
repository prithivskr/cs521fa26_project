"""Model-facing tools, prompts and the candidate archive of one campaign.

A :class:`Campaign` is the ``session_factory`` handed to :func:`agentic.search.search`.
Each worker gets a private persistent :class:`~agentic.workspace.Workspace` under
``workspaces/<worker>``. Submissions are frozen as immutable workspace snapshots
plus the materialized IR and proposed refinement proof under ``archive/<id>``.
Only the compiler-owned evaluator can check proofs, build and measure kernels.
A worker sees only its own candidates unless
both it and the candidate's author run in a shared campaign, except for a measured
SpaDA seed explicitly installed for all workers. No other references, baselines or
experiments are reachable through a tool.

Layout of ``directory`` (``model`` and ``api`` come from :func:`agentic.proof.prepare`)::

    model/  api/                  frozen proof model, public SpadaIR.vo
    workspaces/<worker>/          private Gallina workspace per session
    archive/<id>/submission.json  exact snapshot, proof, root, parent, hypothesis, prediction
    archive/<id>/record.json      evaluation summary, resubmissions, diagnoses
    archive/<id>/checked.json     the proved IR (only when proved)
    archive/<id>/evaluation/      evaluate(): proposal.json, outcome.json, proof/, device/
    campaign.json                 aggregate statistics
"""

from collections import Counter
from collections.abc import Callable
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import threading
import time

from . import profile as profiling
from .evaluate import evaluate, recorded_proof
from .ir import validate
from .job import CompiledJob, extract_contract_text
from .proof import MAX_PROOF, MODEL, VERIF, digest, proof_context, proof_goal, save
from .search import BudgetExhausted
from .workspace import GUIDE, Workspace

__all__ = ['FEEDBACK', 'TOOLS', 'Campaign', 'best', 'prompt', 'replay', 'tools']

FEEDBACK = ('cycles', 'fast', 'deep')
MAX_TEXT = 6000  # Characters per source page or rendered IR view.
MAX_ERROR = 1500
MAX_ROWS = 40
_SEED = 'spada'
_CANDIDATE = re.compile(r'w\d+\.\d+\Z')
_CSL = re.compile(r'[A-Za-z0-9_-][A-Za-z0-9_.-]*\.csl')
_LINES = re.compile(r'([1-9][0-9]{0,8})(?:-([1-9][0-9]{0,8}))?(?:\+([0-9]{1,12}))?')
_ABSOLUTE = re.compile(r'(?<![\w)\]])/(?:[\w.+@-]+/)+[\w.+@-]*')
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


def _inspect_tool(optimize: bool) -> dict:
    subjects = ['contract', 'syntax', 'example', 'workspace', 'ir', 'regions', 'candidate',
                'model', 'context', 'proof']
    extra = ''
    if optimize:
        subjects.append('csl')
        extra = (' csl (read-only optimized SpaDA output; target "<id>" lists files, '
                 '"<id>/<file.csl>[:offset]" reads from byte offset 0 by default; '
                 'use the returned next target to continue).')
    return _tool(
        'inspect', 'Read public information. subject: contract (job, interface, structural subset); '
        'model (list compiled Rocq sources and read-only examples, or read "<file.v>[:L[-R]]"); '
        'context (exact Rocq prefix through Proof. for the last valid check, target "L[-R]" optional); '
        'proof (submitted refinement tactics of a visible candidate, "<id>[:L[-R]]"). '
        'Lines start at 1, R inclusive. Pass next as target to continue any of these pages. '
        'syntax (workspace Gallina grammar and allowed library; target filters lines by a word); '
        'example (an unrelated small kernel showing the syntax); workspace (your definitions at '
        'the current revision; target = one name for its full text); ir (the IR of your last check, '
        'or "<candidate>[:path]"; path like "body/1/compute/0/statements/2"); regions (stable region '
        'IDs of your last check or of a candidate); candidate (a visible candidate; '
        'target "<id>" or "<id>/<definition>").' + extra,
        {'subject': {'type': 'string', 'enum': subjects},
         'target': _string('Optional selector, see subject.', 200, 0)},
        ('subject',))


TOOLS = [
    _inspect_tool(False),
    _tool('edit', 'Replace or add named definitions in order, then remove names, against one revision. '
          'Each successful step creates a new revision; on the first failure the rest is skipped and '
          'the current revision is returned. Optional root: also run check on the result.',
          {'revision': _REVISION,
           'definitions': {'type': 'array', 'maxItems': 24, 'items': _DEFINITION},
           'remove': {'type': 'array', 'maxItems': 24, 'items': _string('Definition name.', 64)},
           'root': _string('Optional definition of type kernel to check afterwards.', 64)},
          ('revision',)),
    _tool('check', 'Materialize a revision, validate structure and show changes, the fixed refinement '
          'goal and PE schedule. No proof or simulator cost. Then inspect context.',
          {'revision': _REVISION, 'root': _ROOT}, ('revision', 'root')),
    _tool('submit', 'Freeze the kernel and your Rocq proof of refinement against the fixed '
          'specification. Check your proof; only if proved, build and spend a simulator launch to '
          'measure. Returns the first failed gate or measured outcome. Retry unproved IR with new tactics.',
          {'revision': _REVISION, 'root': _ROOT,
           'proof': _string('ASCII Rocq Ltac1 tactics inside Proof. ... Qed., without those delimiters. '
                            'Use period-terminated tactics; Show. can request goal feedback.', MAX_PROOF),
           'hypothesis': _string('What this change should do and why.', 800),
           'prediction': _string('Expected measurable outcome, e.g. "proves; cycles below 900".', 300)},
          ('revision', 'root', 'proof', 'hypothesis', 'prediction')),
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


def tools(feedback: str = 'deep', *, optimize: bool = False) -> list[dict]:
    """The tool list of one ablation arm: diagnose only with deep feedback."""
    if feedback not in FEEDBACK:
        raise ValueError(f'feedback must be one of {FEEDBACK}')
    return [_inspect_tool(True) if optimize and t['function']['name'] == 'inspect' else t
            for t in TOOLS if feedback == 'deep' or t['function']['name'] != 'diagnose']


# ---------------------------------------------------------------------------
# Public text.

def _interface(job: CompiledJob) -> str:
    abi = job.abi
    w, h = abi.width, abi.height
    field_lines = []
    for f in abi.fields:
        init = ('zero-initialized on entry' if f.zero_init else
                'holds input values on entry' if f.initialized_on_entry else 'uninitialized on entry')
        obs = 'observed output at end' if f.download else 'may be overwritten or reused as scratch'
        field_lines.append(f'- {f.name}[{f.length}] : {f.scalar} (extern, role={f.role}; {init}; {obs})')
    fields_block = '\n'.join(field_lines)
    extern_names = ', '.join(f.name for f in abi.fields)
    observed_names = ', '.join(f.name for f in abi.downloads)
    observed_verb = 'is' if len(abi.downloads) == 1 else 'are'
    extern_clause = 'is the only extern field' if len(abi.fields) == 1 else 'are the only extern fields'
    return f'''Job: {job.name} on a {w}x{h} PE rectangle (PEs (x,y), x in 0..{w - 1}, y in 0..{h - 1}).
Interface (fixed host loader and readback; no host code is yours):
{fields_block}
- Only {observed_names} {observed_verb} observed at the end. Every other field is private scratch
  with arbitrary initial contents and must be written before it is read.
Correctness: the formal Rocq refinement proof over R against `{job.proof.goal_expr}` is the sole
correctness guarantee. SpaDA lowering and cslc are trusted; simulator execution measures whole-job
cycles on deterministic finite inputs. Reordering, reassociation, distribution and fusion are legal
whenever you prove equality over R.
Structural subset (unsupported features are "unproved", not wrong):
- The kernel name is free; parameters and arguments are []. Top level holds one Place covering exactly
  the {w}x{h} grid from (0,0), then Dataflow and Phase blocks (no nested phases, no MetaFor). Fields are F32
  scalars or 1-D F32 arrays with an integer-literal length, at most {abi.max_words} words per PE; {extern_names}
  {extern_clause}; names match [A-Za-z][A-Za-z0-9_]* and are unique.
- Compute grids use integer-literal ranges within [0,{w})x[0,{h}); at most one compute block per PE per phase.
  Inside a compute block, x and y take each PE's own coordinates.
- Streams are Relative F32 with static non-zero offsets inside the Dataflow grid (no multicast or extern
  streams, no Close); each stream has a single sender and a single receiver, sends name a declared stream
  directly, and every value sent is received.
- Statements: Assign (to a scalar field or arr[index] with one index), Send (whole array or one element),
  Receive (whole array), Foreach/For/Map with one i32 index and one bounded range, Await. No Async block;
  a Send/Receive completion is awaited by the very next statement. A Map body has the form
  dst[k] = f(src[k], constants), k being the map index. Integer index arithmetic is i32 without overflow.
- F32 literals must be finite. Plus/Minus/Times/Divide and FusedMultiplyAdd are supported.
- Communication must be deadlock-free with zero buffering (rendezvous); every PE finishes all its phases.
  The controller derives the PE phase schedule from your communication; you do not supply it.

Gates, in order: check() only elaborates the Gallina, materializes the IR and validates structure (no
proof, no lowering, no simulator cost). submit() validates, then checks your Rocq proof (no simulator
cost); only if proved does it lower to CSL, build and spend one simulator launch, then take a
fast profile unless this arm is cycles-only. An invalid or unproved candidate is never lowered or
simulated and has no profile. A proof does not guarantee that lowering, compilation or the simulator
succeed.

Lowering note (backend, not the proof): an array store destination index is evaluated during lowering.
It works as an integer literal, a bare loop/map variable, or arithmetic on literals only; arithmetic
involving a variable or coordinate (e.g. arr[i+2*j], arr[x*3+k], arr[k+1]) fails lowering every time, even when
the kernel is proved. x and y are not folded inside store indices, and '/' between literals can produce a
non-integer index, so avoid '/' in indices.'''


def prompt(job: CompiledJob, feedback: str = 'deep', *, optimize: bool = False) -> str:
    """System prompt for a cold search or an optimization campaign with a measured seed."""
    if feedback not in FEEDBACK:
        raise ValueError(f'feedback must be one of {FEEDBACK}')
    measurement = {
        'cycles': 'submit and profile report only whole-job cycles.',
        'fast': 'submit and profile report cycles plus per-PE latency, memory and lowering counts, '
                'with deltas against the parent and the best visible candidate.',
        'deep': 'submit and profile report cycles plus per-PE latency, memory and lowering counts, '
                'with deltas; diagnose spends one simulator launch to answer one bottleneck question.',
    }[feedback]
    start = 'inspect("syntax") for the term grammar and allowed library; inspect("example") for an unrelated kernel.'
    rule = 'The public model and verification examples are available, not private runs or test data.'
    if optimize:
        seed_root = job.seed_root or 'kernel'
        start = f'''Improve on "spada", the proved and measured SpaDA baseline. Your private workspace
   starts at revision 1 with its editable Gallina source (root "{seed_root}"). Begin with inspect("workspace")
   and profile("spada"). inspect("syntax") gives the grammar. inspect("ir", "spada") shows the input IR.
   SpaDA optimizes during lowering: inspect("csl", "spada") lists its actual read-only optimized output.
   Read slices with inspect("csl", "<id>/<file.csl>[:offset]") (byte offset starts at 0; use next to page).
   Edit the Gallina input, not CSL. Each new proved revision goes through SpaDA again. Compare the results
   and revise; checkout("spada") restores the baseline. Do not resubmit it unchanged.'''
        rule = 'Use only the public model, verification examples and visible candidates.'
    contract = extract_contract_text(job.contract_file)
    spec_name = job.proof.spec_file.name
    spec_mod = job.proof.spec_module
    goal = job.proof.goal_expr
    return f'''Write both a SpaDA spatial-IR kernel for a Cerebras WSE-3 and its Rocq refinement proof.
Define the kernel in a private Gallina workspace. Prove directly that it implements the mathematical
specification, not equivalence to another implementation. Minimize whole-job simulator cycles (upload
to readback) among proved programs that lower, build and run on the simulator. The controller fixes
the theorem and checks your tactics. There is no automatic proof or fallback.

Public specification ({spec_name}):
{contract}

{_interface(job)}

Workflow:
1. {start}
2. edit(revision, definitions=[{{name, type, body}}, ...], root?) writes several helpers in one call; the
   root definition has type kernel. Prefer few, larger edits. check(revision, root) materializes the IR
   and reports structural problems or the fixed goal and PE schedule (first {MAX_ROWS} steps).
3. inspect("model") lists compiled Rocq sources and read-only verification examples. Start with
   inspect("model", "{spec_name}") for the specification and any helper lemmas it provides. Read
   definitions and lemmas as needed, e.g. inspect("model", "SpadaDataflow.v:1-80"). Examples are for
   reading, not imports. After a valid check, inspect("context") shows the exact imports, reified
   candidate, derived schedule and theorem through Proof. Reals, Lra, RealField (ring, field),
   ListNotations, Spada and {spec_mod} are imported; workspace helpers are not in proof scope. Use
   the returned next target to page.
4. Prove `{goal}`: show field shapes, execution for arbitrary inputs and scratch, completion, empty
   channels, observed outputs matching the specification over R, no off-grid tasks, race freedom and
   deadlock freedom. Inspect `{spec_name}` for any helper lemmas it exports, and use
   `SpadaDeadlock.kernel_check_sound` to cover the rendezvous deadlock obligation. Use `vm_compute`
   for closed checks and `ring`, `lra` or `field` for real algebraic equalities, or unfold the
   specification and reason about `run_phased` directly. Local assert lemmas, induction, rewriting
   and case analysis are allowed. Keep Qed fast: state any symbolic run directly in the `run_phased`
   form it is later matched against, and name the hypothesis in `discriminate` (`discriminate E`);
   a bare `discriminate` with the run equation in context can take minutes.
5. submit(revision, root, proof, hypothesis, prediction) checks your proof, then builds and measures.
   proof is one string of ASCII Rocq Ltac1 tactics (max {MAX_PROOF} characters), each ended by a period.
   Bullets, braces, goal selectors (all:, !:, N:, N-M:, N,M:), quoted strings and nested (* comments *)
   are allowed.
   Omit Proof. and Qed.; no declarations, imports, admissions or I/O. The only extra command allowed
   is Show. to request current goals in failure feedback.
   Inspect diagnostics and inspect("proof", "<id>") to repair a failure. Resubmit the same revision
   with a changed proof or edit the kernel. Identical failed attempts are reused. Once the IR is
   proved, no new proof is checked and it is not measured again.
6. {measurement}
7. history() lists visible candidates, outcomes and budget; checkout(id) restores definitions only.
   inspect("ir"/"regions") reads IR slices.
Rules: {rule} Model tokens, proof time and simulator launches share a budget; stop when further work
is unlikely to pay off.'''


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


def _page(subject: str, text: str, target: str, prefix: str = '') -> dict:
    """Exact 1-based line slices. Continue even a single very long generated Gallina line."""
    match = _LINES.fullmatch(target or '1')
    if not match:
        raise ValueError('use a line number or inclusive range L-R, starting at 1')
    first, end, offset = match.groups()
    line, last, skip = int(first), int(end) if end else None, int(offset or 0)
    if last and last < line:
        raise ValueError('end line precedes start line')
    start = 0
    for _ in range(line - 1):
        start = text.find('\n', start) + 1
        if start == 0:
            raise ValueError('line past end of source')
    if start + skip >= len(text) or (skip and text.find('\n', start, start + skip) >= 0):
        raise ValueError('position past end of source')
    start += skip
    limit = min(start + MAX_TEXT, len(text))
    cursor = start
    out = {'line': line}
    while (newline := text.find('\n', cursor, limit)) >= 0:
        cursor = newline + 1
        if line == last:
            limit = cursor
            break
        line += 1
    else:
        if limit < len(text):
            # Prefer a whole line boundary. Only split when one line fills the page.
            if cursor > start:
                limit = cursor
            suffix = f'+{skip + MAX_TEXT}' if cursor == start else ''
            out['next'] = prefix + str(line) + (f'-{last}' if last else '') + suffix
    out[subject] = text[start:limit]
    return out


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
    if isinstance(value, str):
        return _ABSOLUTE.sub('<path>', value)
    return value


def _eligible(record: dict, *, proof_only: bool = False) -> bool:
    if proof_only:
        return record.get('proved') is True and record.get('status') in ('proved', 'measured')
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


def _fastest(records, *, agents_only: bool = False, proof_only: bool = False) -> dict | None:
    ranked = [r for r in records if (not agents_only or r['id'] != _SEED)
              and _eligible(r, proof_only=proof_only)]
    if not ranked:
        return None
    if proof_only:
        return ranked[0]
    return min(ranked, key=lambda r: r['cycles'])  # earliest wins ties


def best(directory: Path, *, proof_only: bool = False) -> Path | None:
    """Like Campaign.best, read from a finished campaign directory on disk."""
    archive = Path(directory) / 'archive'
    winner = (_fastest(_load(archive), agents_only=True, proof_only=proof_only)
              if archive.is_dir() else None)
    return archive / winner['id'] if winner else None


# ---------------------------------------------------------------------------
# Campaign and sessions.

class Campaign:
    """Session factory, archive and ranking for one search arm. Thread-safe."""

    def __init__(self, directory: Path, job: CompiledJob, *, feedback: str = 'deep',
                 proof_only: bool = False):
        if feedback not in FEEDBACK:
            raise ValueError(f'feedback must be one of {FEEDBACK}')
        self.directory = Path(directory).resolve()
        self.job = job
        self.feedback = feedback
        self.proof_only = bool(proof_only)
        self.model = self.directory / 'model'
        self.api = self.directory / 'api'
        offline_name = job.proof.offline.source.name if job.proof.offline is not None else None
        self._compiled = frozenset(f'{stem}.v' for stem in (*MODEL, *job.proof.spec_modules()))
        self._model_files = (
            set(job.proof.model_filenames())
            | set(job.proof.public_model_extra)
            | {p.name for p in VERIF.glob('*.v')
               if p.name != offline_name and not p.is_symlink() and p.is_file()}
        ) - ({offline_name} if offline_name is not None else set())
        spec_name = job.proof.spec_file.name
        if not (self.api / 'SpadaIR.vo').is_file() or not self._public_source(spec_name):
            raise FileNotFoundError('directory must be prepared by proof.prepare first')
        self.contract = extract_contract_text(self.model / spec_name) + '\n\n' + _interface(self.job)
        self.archive = self.directory / 'archive'
        self.archive.mkdir(exist_ok=True)
        (self.directory / 'workspaces').mkdir(exist_ok=True)
        self._lock = threading.Condition()
        self._records: dict[str, dict] = {}   # id -> record (insertion order = submission order)
        self._hashes: dict[tuple, str] = {}   # (scope, ir_hash[, failed proof hash]) -> id
        self._pending: set[tuple] = set()
        self._sessions: dict[int, 'Session'] = {}
        self._irs: dict[str, dict] = {}
        self._diagnosing: dict[Path, threading.Lock] = {}
        self._started = time.monotonic()
        self._counts = Counter()
        self._first: dict[str, float] = {}
        for record in _load(self.archive):  # reopening never resets an archive
            self._records[record['id']] = record
            self._remember(record)
        self.tools = tools(feedback, optimize=_SEED in self._records)
        if self._records:
            self._started -= max(r['submitted_seconds'] for r in self._records.values())

    def _public_source(self, name: str) -> bool:
        return (name in self._model_files and not self.model.is_symlink()
                and not (self.model / name).is_symlink() and (self.model / name).is_file())

    def _remember(self, record: dict) -> None:
        if record['id'] == _SEED or record['status'] in _RETRYABLE:
            return
        key = (None if record['shared'] else record['worker'], record['ir_hash'])
        if record['proved']:
            self._hashes[key] = record['id']
        elif 'proof_sha256' in record:  # legacy failures have no agent proof to match
            self._hashes[(*key, record['proof_sha256'])] = record['id']

    def _proved(self, key: tuple) -> str | None:
        seed = self._records.get(_SEED)
        return _SEED if seed and seed['ir_hash'] == key[1] else self._hashes.get(key)

    def _freeze(self, path: Path, record: dict, snapshot: dict, proof: str | None = None) -> None:
        fields = {name: record[name] for name in ('id', 'worker', 'parent', 'root', 'revision',
                                                   'hypothesis', 'prediction', 'ir_hash')}
        if record['id'] == _SEED:
            fields['format'] = 'agentic.submission.v1'
        else:
            fields.update(format='agentic.submission.v2', proof=proof, proof_sha256=record['proof_sha256'])
        save(path / 'submission.json', {
            **fields,
            'job': self.job.name,
            'abi': self.job.abi.to_dict(),
            'params': self.job.params,
            'snapshot': snapshot,
            'snapshot_sha256': digest(snapshot),
        })

    def install_seed(self, label: str, evaluation: Path, snapshot: dict,
                     root: str | None = None) -> None:
        """Install a measured baseline before search. The caller checks the snapshot's IR."""
        root = root or self.job.seed_root or 'kernel'
        with self._lock:
            if self._records or self._sessions:
                raise ValueError('install the SpaDA seed before starting the campaign')
            outcome = json.loads((evaluation / 'outcome.json').read_text())
            ir = json.loads((evaluation / 'checked.json').read_text())
            if not _eligible(outcome) or outcome.get('ir_hash') != digest(ir):
                raise ValueError('SpaDA seed must be a measured evaluation of the checked IR')
            record = {
                **outcome, 'id': _SEED, 'worker': -1, 'shared': True, 'parent': None,
                'root': root, 'revision': snapshot['revision'], 'hypothesis': label,
                'prediction': f"measured baseline: {outcome['cycles']} cycles",
                'structure': structure(ir), 'submitted_seconds': 0, 'resubmissions': [], 'diagnoses': [],
            }
            path = self.archive / _SEED
            path.mkdir()
            self._freeze(path, record, snapshot)
            shutil.copyfile(evaluation / 'checked.json', path / 'checked.json')
            copy = path / 'evaluation'
            shutil.copytree(evaluation, copy, symlinks=True,
                            ignore=shutil.ignore_patterns('runs', 'diagnose', '.tmp', 'proof'))
            # diagnose compares replay timings to the clean result, but needs no simulator logs.
            for result in (evaluation / 'device' / 'runs').glob('*-run/result.json'):
                dest = copy / result.relative_to(evaluation)
                dest.parent.mkdir(parents=True)
                shutil.copyfile(result, dest)
            self._records[_SEED] = record
            self._irs[_SEED] = ir
            self.tools = tools(self.feedback, optimize=True)
            self._persist(record)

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
        """Fastest eligible agent submission (or first proved in proof_only mode)."""
        with self._lock:
            winner = _fastest(self._records.values(), agents_only=True, proof_only=self.proof_only)
            return self.archive / winner['id'] if winner else None

    def stats(self) -> dict:
        with self._lock:
            records = [r for r in self._records.values() if r['id'] != _SEED]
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
        # Older archives have no shared flag on diagnoses or resubmissions; those notes
        # belong to ordinary candidates and were visible to everyone seeing the candidate.
        return (record.get('id') == _SEED or record['worker'] == session.worker
                or (session.shared and record.get('shared', True)))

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
        return _fastest((r for r in self._visible(session) if r['id'] != exclude),
                        proof_only=self.proof_only)

    # -- submission
    def submit(self, session: 'Session', ir: dict, snapshot: dict, root: str, revision: int,
               proof: str, hypothesis: str, prediction: str) -> dict:
        key = digest(ir)
        identity = (None if session.shared else session.worker, key)
        proof_hash = hashlib.sha256(proof.encode()).hexdigest()
        with self._lock:
            # Serialize even distinct proofs of one IR: a success supersedes all pending attempts.
            while identity in self._pending:
                self._lock.wait()
            # A proof can use up the deadline before a waiting worker gets its turn.
            remaining = getattr(session._reserve, 'remaining', None)
            if callable(remaining) and remaining().get('seconds', 1) <= 0:
                raise BudgetExhausted('search deadline passed; submission not evaluated')
            self._counts['submissions'] += 1
            existing = self._proved(identity) or self._hashes.get((*identity, proof_hash))
            if existing is not None:
                record = self._records[existing]
                self._counts['deduplicated'] += 1
                record['resubmissions'].append({
                    'worker': session.worker, 'shared': session.shared, 'revision': revision, 'root': root,
                    'hypothesis': hypothesis, 'prediction': prediction,
                    'seconds': round(time.monotonic() - self._started, 3)})
                self._persist(record)
                session.base = existing
                return self.feedback_for(session, record, duplicate=True)
            cid = f'w{session.worker}.{session.count}'
            path = self.archive / cid
            path.mkdir()  # a clash means a reused worker ID: fail before touching the archive
            session.count += 1
            self._pending.add(identity)
        record = {
            'id': cid, 'worker': session.worker, 'shared': session.shared, 'parent': session.base,
            'root': root, 'revision': revision, 'hypothesis': hypothesis, 'prediction': prediction,
            'ir_hash': key, 'proof_sha256': proof_hash, 'structure': structure(ir),
            'status': 'pending', 'proved': False,
            'validated': False, 'cycles': None, 'error': None, 'resubmissions': [], 'diagnoses': [],
            'submitted_seconds': round(time.monotonic() - self._started, 3),
        }
        exhausted = None
        try:
            self._freeze(path, record, snapshot, proof)
            began = time.monotonic()
            # evaluate() owns every gate, including structural validation: outside the
            # checked subset is "unproved", a real IR/ABI violation is "incorrect".
            try:
                outcome = evaluate(self.model, path / 'evaluation', ir, self.job,
                                   session.reserve, proof=proof, proof_only=self.proof_only,
                                   fast_profile=self.feedback != 'cycles')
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
                self._remember(record)
                self._records[cid] = record
                self._pending.discard(identity)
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
            reason = 'IR already proved' if record['proved'] else 'identical IR and proof already tried'
            out['duplicate'] = f'{reason}; returning that candidate, no new proof checked'
        if record.get('gate'):
            out['gate'] = record['gate']
        if record.get('error'):
            out['error'] = _safe(record['error'])
        if record.get('feedback'):
            detail = _compact(record['feedback'])
            text = json.dumps(detail, ensure_ascii=False)
            out['detail'] = detail if len(text) <= MAX_TEXT else _clip(text, hint='diagnostic shortened')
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
        source = self.archive / cid / 'evaluation' / 'device'
        device = source
        if cid == _SEED and not session.shared:
            # diagnose caches findings and traces under device/diagnose. Keep independent
            # caches separate, hard-linking only immutable build inputs within this arm.
            device = source / 'diagnose' / f'worker-{session.worker}'
        with self._lock:
            lock = self._diagnosing.setdefault(device, threading.Lock())
        with lock:
            if device != source and not device.exists():
                shutil.copytree(source, device, symlinks=True, copy_function=os.link,
                                ignore=shutil.ignore_patterns('diagnose'))
            result = profiling.diagnose(device, region, self.ir(cid), self.job.abi, session.reserve)
        artifact = result.get('artifact')
        if artifact and device != source:
            artifact = str(device.relative_to(source) / artifact)
        findings = [{'region': f.get('region'), 'inferred': f.get('inferred'),
                     'next_probe': f.get('next_probe')} for f in result.get('findings', [])]
        with self._lock:
            self._counts['diagnoses'] += 1
            record['diagnoses'].append({'worker': session.worker, 'shared': session.shared, 'region': region,
                                        'cached': result.get('cached'), 'findings': findings,
                                        'artifact': artifact})
            self._persist(record)
        out = _compact(result)
        text = json.dumps(out)
        while len(text) > MAX_TEXT and out.get('findings'):
            out['findings'] = out['findings'][:-1]
            out['truncated_findings'] = True
            text = json.dumps(out)
        out['private'] = {'artifact': artifact, 'candidate': cid}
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
            parent = 'baseline' if r['id'] == _SEED else r['parent'] or 'cold'
            lines.append(f"{r['id']} <- {parent}: {outcome}{reason} | {r['structure']}"
                         f" | {r['hypothesis'][:120]}")
        findings = []
        for r in records:
            visible = [d for d in r['diagnoses'] if self._sees(session, d)]
            findings.extend(f"{r['id']} {d['region']}: {f['inferred']}"[:240]
                            for d in visible[-2:] for f in d['findings'][:2] if f.get('inferred'))
        out = {'workspace': {'revision': session.workspace.revision, 'base': session.base},
               'candidates': lines, 'omitted': max(0, len(records) - len(rows)),
               'best': best['id'] if best else None,
               'failures': dict(Counter(r['status'] for r in records if not _eligible(r))),
               'launches_used': session.launches}
        if findings:
            out['findings'] = findings[-8:]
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
        self.order: list[tuple[int, int]] | None = None
        self.context: str | None = None
        if _SEED in campaign._records:
            if self.workspace.revision == 0:
                self.tool_checkout(_SEED)
            elif self.workspace.revision == 1:
                self.base = _SEED  # reopening an untouched seed workspace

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
        self.last = self.order = self.context = None

    # -- tools
    def tool_inspect(self, subject: str, target: str = '') -> dict:
        target = target.strip()
        if subject == 'contract':
            return {'contract': self.campaign.contract}
        if subject == 'model':
            return self._model(target)
        if subject == 'context':
            if self.order is None or self.last is None:
                raise ValueError('no proof context: run check on a structurally valid kernel first')
            if self.context is None:
                self.context = proof_context(self.last[2], self.order, self.campaign.job)
            return {'revision': self.last[0], 'root': self.last[1], **_page(subject, self.context, target)}
        if subject == 'proof':
            cid, _, lines = target.partition(':')
            self.campaign.visible(self, cid)
            proof = self._submission(cid).get('proof')
            if not isinstance(proof, str):
                raise ValueError(f'{cid} has no submitted proof')
            return {'candidate': cid, **_page(subject, proof, lines, f'{cid}:')}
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
        if subject == 'csl':
            return self._csl(target)
        cid, _, path = target.partition(':')
        if not _CANDIDATE.match(cid) and cid != _SEED:
            cid, path = '', target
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

    def _model(self, target: str) -> dict:
        model = self.campaign.model
        if not target:
            files = {name for name in self.campaign._model_files if self.campaign._public_source(name)}
            return {'compiled': sorted(files & self.campaign._compiled),
                    'examples': sorted(files - self.campaign._compiled)}
        name, _, lines = target.partition(':')
        if not self.campaign._public_source(name):
            raise ValueError('use a listed model file: <file.v>[:L[-R]]')
        with (model / name).open(encoding='utf-8', newline='') as source:
            return {'file': name, **_page('model', source.read(), lines, f'{name}:')}

    def _csl(self, target: str) -> dict:
        if _SEED not in self.campaign._records:
            raise ValueError('CSL inspection requires an optimization campaign')
        cid, slash, selector = target.partition('/')
        self.campaign.visible(self, cid)
        lowered = self.campaign.archive / cid / 'evaluation' / 'device' / 'lowered'
        if not lowered.is_dir() or lowered.resolve() != lowered:
            raise ValueError(f'{cid} has no lowered CSL')
        files = {p.name: p for p in lowered.glob('*.csl')
                 if _CSL.fullmatch(p.name) and not p.is_symlink() and p.is_file()}
        if not slash:
            return {'candidate': cid, 'files': sorted(files)[:MAX_ROWS]}
        name, colon, offset = selector.partition(':')
        if name not in files or (colon and not re.fullmatch(r'[0-9]{1,12}', offset)):
            raise ValueError('use <id>/<listed file.csl>[:byte offset]')
        start = int(offset or '0')
        with files[name].open('rb') as source:
            source.seek(start)
            data = source.read(MAX_TEXT + 1)
        if start and not data:
            raise ValueError('offset past end of CSL file')
        out = {'candidate': cid, 'file': name, 'offset': start,
               'csl': data[:MAX_TEXT].decode('utf-8', errors='replace')}
        if len(data) > MAX_TEXT:
            out['next'] = f'{cid}/{name}:{start + MAX_TEXT}'
        return out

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

    def _submission(self, cid: str) -> dict:
        path = self.campaign.archive / cid / 'submission.json'
        if path.resolve() != path:
            raise ValueError('submission unavailable')
        return json.loads(path.read_text())

    def _candidate(self, target: str) -> dict:
        cid, _, name = target.partition('/')
        record = self.campaign.visible(self, cid)
        definitions = self._submission(cid)['snapshot']['definitions']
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
                      if self.campaign._sees(self, r)]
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
        self.order = self.context = None
        ir = self.workspace.check(revision, root)
        self.last = (revision, root, ir)
        key = digest(ir)
        out = {'revision': revision, 'root': root, 'ir_hash': key[:16], 'summary': _summary(ir)}
        try:
            order = validate(ir, self.campaign.job.abi)
        except ValueError as exc:
            kind = getattr(exc, 'kind', 'invalid')
            # Same split as the prover: outside the checked subset is not a refutation.
            verdict = 'unproved' if kind in ('unsupported', 'stuck', 'resource', 'deadlock') else 'incorrect'
            out.update(valid=False, gate=f'ir:{kind}', submit_would_be=verdict, problem=_safe(exc))
        else:
            self.order = order
            out.update(valid=True, goal=proof_goal(self.campaign.job),
                       schedule_steps=len(order), schedule=order[:MAX_ROWS])
        if self.base is not None:
            out['changed_from'] = {'base': self.base, 'paths': changes(self.campaign.ir(self.base), ir)}
        with self.campaign._lock:
            duplicate = self.campaign._proved((None if self.shared else self.worker, key))
        if duplicate:
            out['duplicate_of'] = duplicate
        return out

    def tool_submit(self, revision: int, root: str, hypothesis: str, prediction: str,
                    proof: str | None = None) -> dict:
        if not isinstance(proof, str) or len(proof) > MAX_PROOF or not proof.strip():
            raise ValueError(f'submit requires a nonempty proof string of at most {MAX_PROOF} characters')
        ir = self.workspace.check(revision, root)
        if self.last is None or self.last[:2] != (revision, root):
            self.order = self.context = None
        self.last = (revision, root, ir)
        snapshot = self.workspace.snapshot(revision)
        return self.campaign.submit(self, ir, snapshot, root, revision, proof, hypothesis, prediction)

    def tool_profile(self, kernel: str) -> dict:
        return self.campaign.feedback_for(self, self.campaign.visible(self, kernel))

    def tool_diagnose(self, kernel: str, region: str) -> dict:
        return self.campaign.diagnose(self, kernel, region)

    def tool_history(self) -> dict:
        return self.campaign.history(self)

    def tool_checkout(self, kernel: str) -> dict:
        self.campaign.visible(self, kernel)
        submission = self._submission(kernel)
        result = self.workspace.restore(submission['snapshot'])
        self.base = kernel
        self.last = self.order = self.context = None
        return {'revision': result['revision'], 'base': kernel, 'root': submission['root'],
                'definitions': [d['name'] for d in submission['snapshot']['definitions']]}


# ---------------------------------------------------------------------------

def replay(source: Path, directory: Path, job: CompiledJob, *, proof_only: bool = False,
           reserve: Callable[[], None] = lambda: None) -> dict:
    """Re-materialize a saved submission in a fresh workspace and evaluate it again.

    ``source`` is ``archive/<id>``; ``directory`` must be prepared by proof.prepare. No model call.
    """
    source = Path(source)
    submission = json.loads((source / 'submission.json').read_text())
    proof = recorded_proof(source)
    if 'abi' in submission:
        if submission['abi'] != job.abi.to_dict():
            raise ValueError(f"submission ABI does not match job {job.name}")
    elif 'shape' in submission:
        tile = job.params.get('tile')
        if tile is None or list(submission['shape']) != list(tile):
            raise ValueError(
                f"submission was made for shape {submission['shape']}, not {job.describe()}")
    target = Path(directory) / 'replay' / submission['id']
    workspace = Workspace(target / 'workspace', Path(directory) / 'api')
    if workspace.revision != 0:
        raise ValueError(f'{target} already holds a replay')
    restored = workspace.restore(submission['snapshot'])
    ir = workspace.check(restored['revision'], submission['root'])
    if digest(ir) != submission['ir_hash']:
        raise ValueError('replayed IR differs from the recorded submission')
    result = evaluate(Path(directory) / 'model', target / 'evaluation', ir, job, reserve,
                      proof=proof, proof_only=proof_only)
    result['replayed'] = submission['id']
    save(target / 'replay.json', result)
    return result
