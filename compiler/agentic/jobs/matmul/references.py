"""Rocq-extracted calibration inputs and the optional optimized search parent.

The two upstream SpaDA SUMMA schedules (``Summa.lower`` in ``verif/Summa.v``)
accumulate into ``c`` with fused multiply-add nodes. Under the real contract a
fused multiply-add is exactly ``a + b * c``, so the fused originals and their
split forms are both valid refinements, and the offline checker proves both.
The references keep the split form of the earlier bit-exact protocol, so that
calibration and the historical measurements compare the same kernels: each
``FusedMultiplyAdd acc x y`` becomes ``acc + (x * y)``, with the operands,
their order, the schedule and the communication unchanged. ``c`` starts at
+0.0f because the frozen loader uploads it inside the measured job.
"""

import json
from pathlib import Path
import shutil

from . import Shape
from ...proof import VERIF, _run

ORDERS = ('baseline', 'cached')
EMIT_BYTES = 512 << 20  # unrolled large tiles (e.g. 32x32x32) exceed the 64 MiB default log cap
ADAPTATION = ('FusedMultiplyAdd(acc, x, y) replaced by Plus(acc, Times(x, y)); '
              'schedule, layout and communication unchanged')


def _split(node):
    if isinstance(node, list):
        return [_split(item) for item in node]
    if not isinstance(node, dict):
        return node
    if node.get('$node') == 'MultiplyAccumulateOperator':
        product = {'$node': 'BinaryOperator', 'left': _split(node['b']), 'op': '*',
                   'right': _split(node['c'])}
        return {'$node': 'BinaryOperator', 'left': _split(node['a']), 'op': '+',
                'right': {'$node': 'Expression', 'value': product}}
    return {key: _split(value) for key, value in node.items()}


def originals(directory: Path, shape: Shape) -> dict[str, dict]:
    """Extract both unmodified upstream schedules (fused, accumulate into c)."""
    directory = Path(directory)
    directory.mkdir(parents=True)
    for filename in ('Full.mk', 'SpadaIR.v', 'SpadaSemantics.v', 'SpadaArithmetic.v',
                     'SpadaEquivalence.v', 'SpadaElaboration.v', 'Summa.v',
                     'SummaExtract.v', 'summa_emit.ml'):
        shutil.copyfile(VERIF / filename, directory / filename)
    _run(directory, 'build', 'make', '-f', 'Full.mk', 'summa-emit', timeout=1800)
    result = {}
    for order in ORDERS:
        log = _run(directory, order, './_build/summa_emit', 'originals', '2', *map(str, shape), order,
                   fsize=EMIT_BYTES)
        result[order] = json.loads((directory / log.read_text().strip()).read_bytes())
    return result


def references(directory: Path, shape: Shape) -> dict[str, dict]:
    """Both upstream schedules with split rounding, labelled ``<order>-split``."""
    result = {}
    for order, ir in originals(directory, shape).items():
        split = _split(ir)
        if 'MultiplyAccumulateOperator' in json.dumps(split) or split == ir:
            raise RuntimeError(f'{order}: expected to replace every fused node')
        result[f'{order}-split'] = split
    return result
