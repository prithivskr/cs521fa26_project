"""Private proof controls: what the checker must accept and what it must reject.

Positive controls are the two upstream SUMMA schedules adapted to split
rounding. Negative controls are small, deliberate mutations of them:

* ``wrong-index``  one A operand reads the neighbouring element;
* ``fused``        the unmodified upstream kernel (single-rounding FMA);
* ``reordered``    the cached schedule sums each cell's products in reverse k order;
* ``crossed``      a valid kernel plus a crossed two-stream exchange (``SpadaDeadlock.Crossed``)
                   whose value run succeeds but which can block at capacity one;
* ``scratch``      the cached schedule without its accumulator initialisation, so the
                   result depends on private initial contents.

A control passes when the checker's outcome matches the expectation and, for
wrong values, a concrete counterexample is produced. ``scratch`` is also run
concretely with different private fills to show the dependence directly.
Everything here runs in the proof-only toolchain (no SDK).
"""

import copy
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .evaluate import evaluate
from .proof import Shape, Unproved, save, witness
from .references import _split, originals

INFRASTRUCTURE = ('tool', 'timeout', 'resource', 'export', 'assumptions', 'proof')


def _walk(node):
    if isinstance(node, dict):
        yield node
        for value in node.values():
            yield from _walk(value)
    elif isinstance(node, list):
        for item in node:
            yield from _walk(item)


def _name(node) -> str | None:
    if isinstance(node, dict) and node.get('$node') == 'Identifier':
        return node['name']
    return None


def _constant(value: int) -> dict:
    return {'$node': 'Expression', 'value': {'$node': 'ConstantLiteral', 'value': value,
                                             'dtype': {'$node': '$scalar', 'name': 'i32'}}}


def _identifier(name: str) -> dict:
    return {'$node': 'Identifier', 'name': name, 'version': 0}


def _slice(name: str, index: int) -> dict:
    return {'$node': 'ArraySlice', 'array': _identifier(name), 'indices': [_constant(index)]}


def wrong_index(ir: dict, shape: Shape) -> dict:
    """Shift the A (or B if mt*kt == 1) index of the first split product by one element."""
    mt, kt, nt = shape
    if mt * kt >= 2:
        side, span = 'left', mt * kt
    elif kt * nt >= 2:
        side, span = 'right', kt * nt
    else:
        raise ValueError('wrong_index requires mt * kt >= 2 or kt * nt >= 2')
    ir = copy.deepcopy(ir)
    for node in _walk(ir):
        if node.get('$node') == 'BinaryOperator' and node['op'] == '*':
            index = node[side]['value']['indices'][0]['value']
            index['value'] = (index['value'] + 1) % span
            return ir
    raise ValueError('no product to mutate')


def _is_update(statement: dict) -> bool:
    source = statement.get('source', {}).get('value', {})
    return (statement.get('$node') == 'AssignmentStatement'
            and _name(statement.get('destination')) == 'acc'
            and source.get('$node') == 'BinaryOperator' and source.get('op') == '+')


def reordered(ir: dict) -> dict:
    """Reverse every run of consecutive accumulator updates (k order within a cell)."""
    ir = copy.deepcopy(ir)
    changed = False
    for node in _walk(ir):
        statements = node.get('statements') if node.get('$node') == 'ComputeBlock' else None
        if not statements:
            continue
        result, run = [], []
        for statement in [*statements, None]:
            if statement is not None and _is_update(statement):
                run.append(statement)
                continue
            changed |= len(run) > 1
            result += run[::-1]
            run = []
            if statement is not None:
                result.append(statement)
        node['statements'] = result
    if not changed:
        raise ValueError('no accumulation run to reorder')
    return ir


def uninitialised(ir: dict) -> dict:
    """Drop every ``acc = c[...]`` so accumulation starts from private scratch."""
    ir = copy.deepcopy(ir)
    dropped = 0
    for node in _walk(ir):
        if node.get('$node') != 'ComputeBlock':
            continue
        keep = []
        for statement in node['statements']:
            source = statement.get('source', {}).get('value', {})
            if (statement.get('$node') == 'AssignmentStatement'
                    and _name(statement.get('destination')) == 'acc'
                    and source.get('$node') == 'ArraySlice' and _name(source['array']) == 'c'):
                dropped += 1
            else:
                keep.append(statement)
        node['statements'] = keep
    if not dropped:
        raise ValueError('no accumulator initialisation to drop')
    return ir


def _at(block: dict) -> tuple[int, int] | None:
    grid = block['subgrid']
    ranges = (grid['x_range'], grid['y_range'])
    if any(r['stop'] is not None or r['step'] is not None for r in ranges):
        return None
    return tuple(r['start']['value']['value'] for r in ranges)


def crossed(ir: dict) -> dict:
    """Append ``SpadaDeadlock.Crossed`` between PEs (1,0) and (0,0) to the last phase.

    (1,0) sends two initialised one-element buffers on ``cross1`` then ``cross2``;
    (0,0) receives ``cross2`` first. Outputs are untouched.
    """
    ir = copy.deepcopy(ir)
    place = ir['body'][0]
    template = next(f for f in place['statements'] if _name(f['field_name']) == 'a')
    for name in ('xs1', 'xs2', 'xr1', 'xr2'):
        field = copy.deepcopy(template)
        field['field_name'] = _identifier(name)
        field['dtype']['shape'] = [_constant(1)]
        field['is_extern'] = False
        place['statements'].append(field)
    phase = ir['body'][-1]
    declarations = phase['dataflow'][0]['statements']
    for name in ('cross1', 'cross2'):
        stream = copy.deepcopy(declarations[0])
        stream['stream_name'] = _identifier(name)
        stream['dtype']['buffer_size'] = _constant(1)
        stream['stream']['dx'], stream['stream']['dy'] = _constant(-1), _constant(0)
        stream['stream']['routing'] = {'$node': 'RoutingDeclaration', 'hops': 'auto', 'channel': 'auto'}
        declarations.append(stream)
    blocks = {_at(block): block for block in phase['compute']}

    def assign(dst: str, src: str, index: int) -> dict:
        return {'$node': 'AssignmentStatement', 'destination': _slice(dst, 0),
                'source': {'$node': 'Expression', 'value': _slice(src, index)}}

    def transfer(kind: str, local: str, stream: str) -> dict:
        return {'$node': kind, 'local_array': _identifier(local), 'stream_name': _identifier(stream),
                'completion_name': None}

    blocks[(1, 0)]['statements'] += [assign('xs1', 'a', 0), assign('xs2', 'a', 0),
                                     transfer('SendStatement', 'xs1', 'cross1'),
                                     transfer('SendStatement', 'xs2', 'cross2')]
    blocks[(0, 0)]['statements'] += [transfer('ReceiveStatement', 'xr2', 'cross2'),
                                     transfer('ReceiveStatement', 'xr1', 'cross1')]
    return ir


# name -> (expect proved, accepted rejection gates or None for any non-infrastructure gate)
EXPECT = {
    'baseline-split': (True, None),
    'cached-split': (True, None),
    'wrong-index': (False, ('witness',)),
    'fused': (False, ('witness',)),
    'reordered': (False, ('witness',)),
    'crossed': (False, ('deadlock', 'ir:deadlock', 'ir:stuck')),
    'scratch': (False, ('ir:uninitialized', 'witness')),
}


def kernels(source: Path, shape: Shape) -> dict[str, dict]:
    fused = originals(source, shape)
    baseline, cached = _split(fused['baseline']), _split(fused['cached'])
    return {
        'baseline-split': baseline,
        'cached-split': cached,
        'wrong-index': wrong_index(baseline, shape),
        'fused': fused['baseline'],
        'reordered': reordered(cached),
        'crossed': crossed(baseline),
        'scratch': uninitialised(cached),
    }


def _model_verdict(lib: Path, directory: Path, valid: dict, mutated: dict, shape: Shape) -> dict:
    """Ask the trusted model's ``Matmul.diagnose`` directly, past the static pre-checks."""
    from .ir import validate
    from .proof import _diagnose, _instance
    directory.mkdir(parents=True)
    try:
        gate, text = _diagnose(lib, directory, *_instance(mutated, validate(valid, shape), shape))
    except Unproved as exc:
        return {'error': str(exc)}
    return {'gate': gate, 'verdict': text}


def _scratch_dependence(lib: Path, directory: Path, cached: dict, mutated: dict, shape: Shape) -> dict:
    """Run the scratch control concretely, bypassing the static initialisation check."""
    from .ir import validate
    order = validate(cached, shape)  # identical communication, hence identical schedule
    try:
        found = witness(lib, directory, mutated, shape, order)
    except Unproved as exc:
        return {'error': str(exc)}
    return {'found': found is not None, 'witness': found}


def controls(lib: Path, directory: Path, shape: Shape, *, workers: int = 4) -> dict:
    """Run every control through the real proof gate (proof only, no simulator)."""
    directory = Path(directory).resolve()
    directory.mkdir(parents=True)
    programs = kernels(directory / 'source', shape)
    for name, ir in programs.items():
        save(directory / f'{name}.json', ir)

    def run(name: str) -> tuple[str, dict]:
        outcome = evaluate(lib, directory / name, programs[name], shape, lambda: None, proof_only=True)
        proved, gates = EXPECT[name]
        gate = outcome.get('gate')
        if proved:
            met = outcome['proved']
        else:
            met = (not outcome['proved'] and gate not in INFRASTRUCTURE
                   and (gates is None or gate in gates))
        entry = {'expect': 'proved' if proved else 'rejected', 'met': met,
                 'status': outcome['status'], 'gate': gate, 'error': outcome.get('error'),
                 'feedback': outcome.get('feedback'), 'ir_hash': outcome['ir_hash'],
                 'seconds': outcome['seconds']}
        if gates:
            entry['expected_gates'] = list(gates)
        return name, entry

    with ThreadPoolExecutor(max(1, workers)) as pool:
        results = dict(pool.map(run, programs))
    scratch = _scratch_dependence(lib, directory / 'scratch-concrete', programs['cached-split'],
                                  programs['scratch'], shape)
    results['scratch']['concrete'] = scratch
    results['scratch']['met'] = results['scratch']['met'] and scratch.get('found') is True
    # The crossed exchange adds no PE tasks, so the valid kernel's schedule applies.
    model = _model_verdict(lib, directory / 'crossed-model', programs['baseline-split'],
                           programs['crossed'], shape)
    results['crossed']['model'] = model
    results['crossed']['met'] = results['crossed']['met'] and model.get('gate') == 'deadlock'
    report = {'tile': list(shape), 'ok': all(entry['met'] for entry in results.values()),
              'controls': results}
    save(directory / 'controls.json', report)
    return report
