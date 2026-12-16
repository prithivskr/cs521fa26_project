"""Concrete IEEE execution and witness diagnostics for the offline matmul checker."""
from __future__ import annotations

from pathlib import Path
import re

from . import Shape, matmul_abi, matmul_proof_spec
from ...ir import validate
from ...proof import Unproved, _definitions, _offline_flags, _run

# Concrete refutation attempts after a symbolic mismatch: (case, private fill bits).
# The named case stresses double rounding; seeded cases are drawn fresh per check.
WITNESS_FILLS = (0x3F800000, 0x80000000, 0x7FC00000, 0x00000001)

EXECUTE = re.compile(r'=\s*(None|Some\s*\[([^\]]*)\])\s*:\s*(?:[\w.]+\.)?option\b', re.S)
Z_ITEM = re.compile(r'^\s*\(?(-?\d+)\)?(?:%Z)?\s*$')


def _bits(matrix) -> str:
    return '[' + ';'.join(f'{int(v)}%Z' for v in matrix.view('uint32').ravel()) + ']'


def execute(
    lib: Path,
    directory: Path,
    ir: dict,
    shape: Shape,
    runs: list[tuple[str, int]],
    order=None,
) -> list:
    """Concretely run the candidate with genuine f32 arithmetic in the trusted model.

    ``runs`` lists ``(ieee case, private fill bits)``. Returns, per run, the
    global row-major C as a ``uint32`` array, or None when execution failed.
    """
    import numpy as np
    from .ieee import inputs

    abi = matmul_abi(shape)
    pspec = matmul_proof_spec(shape)
    assert pspec.offline is not None
    order = validate(ir, abi) if order is None else order
    definitions = _definitions(ir, order)
    mt, kt, nt = shape
    lines = []
    for case, fill in runs:
        a, b = inputs(shape, case)
        lines.append(
            f'Eval vm_compute in MatmulChecker.execute {mt}%nat {kt}%nat {nt}%nat candidate schedule '
            f'{_bits(a)} {_bits(b)} {fill}%Z.\n'
        )
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    (directory / 'Execute.v').write_text(
        pspec.header + pspec.offline.header_extra + 'Set Printing Width 1000000.\n'
        + definitions + ''.join(lines)
    )
    log = _run(directory, 'execute', 'rocq', 'compile', '-q', '-Q', lib, 'SpatialCSL',
               *_offline_flags(lib), '-Q', '.', 'Audit', 'Execute.v')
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
    """Find an IEEE difference for control diagnostics, not a real counterexample."""
    import numpy as np
    from .ieee import compare, expected, fresh_case, inputs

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
            return {
                **report,
                'kind': 'output_mismatch',
                'mismatches': verdict['mismatches'],
                'errors': verdict['errors'][:3],
            }
    return None
