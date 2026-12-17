#!/usr/bin/env cs_python
"""Run one verified program on the Cerebras WSE-3 simulator and check its result.

Usage (from this directory, inside the SDK environment):
    cs_python run_sim.py Gemv            # or Gemm8x8, Stencil7pt, ChainReduce16

Uploads deterministic random inputs exactly as the program's ABI says (only to
the declared PEs), launches the kernel, reads the outputs back, compares them
with a NumPy reference, and prints whole-job and kernel cycles.
"""
import json
import sys
from pathlib import Path

import numpy as np
from cerebras.sdk.runtime.sdkruntimepybind import SdkRuntime, MemcpyDataType, MemcpyOrder


def reference(problem, u):
    """Expected outputs {field: {(x, y): values}} from inputs u[field][y, x, i]."""
    if problem == 'Gemv':
        A = np.zeros((32, 16))
        for y in range(4):
            for x in range(4):
                A[8 * y:8 * y + 8, 4 * x:4 * x + 4] = u['matA'][y, x].reshape(8, 4)
        return {'vecY': {(3, 3): A @ u['vecX'][0, 0] + u['vecB'][0, 0]}}
    if problem == 'Gemm8x8':
        def full(t):  # column-major 2x2 tile at PE (x,y) = block row y, block column x
            return np.block([[t[y, x].reshape(2, 2).T for x in range(4)] for y in range(4)])
        C = full(u['matA']) @ full(u['matB'])
        return {'matC': {(x, y): C[2 * y:2 * y + 2, 2 * x:2 * x + 2].T.ravel()
                         for x in range(4) for y in range(4)}}
    if problem == 'Stencil7pt':
        v, c = u['vecX'], u['stencil_coeff']
        out = {}
        for y in range(5):
            for x in range(5):
                at = lambda xx, yy, z: v[yy, xx, z] if 0 <= xx < 5 and 0 <= yy < 5 and 0 <= z < 5 else 0.0
                out[(x, y)] = np.array([
                    c[y, x, 0] * at(x - 1, y, z) + c[y, x, 1] * at(x + 1, y, z) +
                    c[y, x, 2] * at(x, y + 1, z) + c[y, x, 3] * at(x, y - 1, z) +
                    c[y, x, 4] * at(x, y, z - 1) + c[y, x, 5] * at(x, y, z + 1) +
                    c[y, x, 6] * at(x, y, z) for z in range(5)])
        return {'vecY': out}
    if problem == 'ChainReduce16':
        return {'out': {(0, 0): u['a'][0].sum(axis=0)}}
    raise SystemExit(f'unknown problem {problem!r}')


def main():
    problem = sys.argv[1] if len(sys.argv) > 1 else ''
    prog = Path(problem) / 'program'
    if not prog.is_dir():
        raise SystemExit(__doc__)
    abi = json.loads((prog / 'abi.json').read_text())
    kernel = json.loads((prog / 'build.json').read_text())['kernel']
    W, H = abi['width'], abi['height']
    full = [0, 0, W, H]
    rng = np.random.default_rng(521)
    opts = dict(streaming=False, order=MemcpyOrder.ROW_MAJOR, nonblock=False)

    runtime = SdkRuntime(str(prog / 'out'))
    names = [f['name'] for f in abi['fields']] + ['__benchmark_start', '__benchmark_stop']
    ids = {n: runtime.get_id(n) for n in names}
    runtime.load()
    runtime.run()
    u, got = {}, {}
    try:
        for f in abi['fields']:
            if f['role'] in ('input', 'inout'):
                x, y, w, h = f.get('upload_rect') or full
                u[f['name']] = np.zeros((H, W, f['length']), np.float32)
                data = rng.uniform(1, 2, (h, w, f['length'])).astype(np.float32)
                u[f['name']][y:y + h, x:x + w] = data
                runtime.memcpy_h2d(ids[f['name']], data.ravel(), x, y, w, h, f['length'],
                                   data_type=MemcpyDataType.MEMCPY_32BIT, **opts)
        runtime.launch(kernel, nonblock=False)
        for f in abi['fields']:
            if f['role'] in ('output', 'inout'):
                x, y, w, h = f.get('download_rect') or full
                buf = np.zeros(w * h * f['length'], np.float32)
                runtime.memcpy_d2h(buf, ids[f['name']], x, y, w, h, f['length'],
                                   data_type=MemcpyDataType.MEMCPY_32BIT, **opts)
                buf = buf.reshape(h, w, f['length'])
                got[f['name']] = {(x + i, y + j): buf[j, i] for j in range(h) for i in range(w)}

        def stamps(name):
            raw = np.zeros(W * H * 3, np.uint32)
            runtime.memcpy_d2h(raw, ids[name], 0, 0, W, H, 3, data_type=MemcpyDataType.MEMCPY_16BIT, **opts)
            s = (raw.reshape(H, W, 3) & np.uint32(0xFFFF)).astype(np.uint64)
            return s[:, :, 0] | (s[:, :, 1] << np.uint64(16)) | (s[:, :, 2] << np.uint64(32))
        pe_cycles = (stamps('__benchmark_stop') - stamps('__benchmark_start')) & np.uint64((1 << 48) - 1)
    finally:
        runtime.stop()

    ok = True
    for field, cells in reference(problem, u).items():
        for pe, want in cells.items():
            if not np.allclose(got[field][pe], want, rtol=1e-4, atol=1e-4):
                ok = False
                print(f'MISMATCH {field} at PE {pe}: got {got[field][pe]} want {want}')
    stats = json.loads(Path('sim_stats.json').read_text())
    print(f'{problem}: result {"correct" if ok else "WRONG"}; whole job {stats["cycle_count"]} cycles; '
          f'kernel {int(pe_cycles.max())} cycles (slowest PE)')
    sys.exit(0 if ok else 1)


if __name__ == '__main__':
    main()
