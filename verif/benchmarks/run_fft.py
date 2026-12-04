#!/usr/bin/env python3
"""Run one generated radix-2 Stockham FFT kernel in SdkRuntime's simulator."""
import argparse
import json
from pathlib import Path
import time
import numpy as np
from cerebras.sdk.runtime.sdkruntimepybind import SdkRuntime, MemcpyDataType, MemcpyOrder

# family -> (grid width, grid height, FFT length N, two-dimensional)
FAMILIES = {
    'fft1d-4': (1, 1, 4, False),
    'fft1d-8': (1, 1, 8, False),
    'fft2d': (4, 1, 4, True),
    'fft1d-8-batch': (16, 8, 8, False),
    'fft2d-batch': (4, 32, 4, True),
}
TOLERANCE = 1e-4


def twiddles(n):
    """f_twiddle exactly as the SDK fft-1d-2d run.py builds it (FP2 = f32)."""
    nh = n >> 1
    exponent = np.pi * np.arange(nh) / nh
    f = np.zeros(n, dtype=np.float32)
    f[0::2] = np.cos(exponent).astype(np.float32)
    f[1::2] = np.sin(exponent).astype(np.float32)
    return f


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--name', required=True, help='compiled output directory')
    parser.add_argument('--kernel', required=True, help='exported launch function')
    parser.add_argument('--family', required=True, choices=sorted(FAMILIES))
    parser.add_argument('--seed', type=int, default=7)
    parser.add_argument('--result', help='optional JSON results file')
    args = parser.parse_args()
    variant = args.kernel.rsplit('_', 1)[-1]
    if variant not in ('baseline', 'fused'):
        raise SystemExit(f'Cannot infer variant from kernel name {args.kernel}')
    w, h, n, two_d = FAMILIES[args.family]
    length = 2 * n

    # Inputs: identical for both variants given the same seed.
    rng = np.random.default_rng(args.seed)
    re = rng.uniform(-1, 1, (h, w, n)).astype(np.float32)
    im = rng.uniform(-1, 1, (h, w, n)).astype(np.float32)
    x_in = np.zeros((h, w, length), dtype=np.float32)
    x_in[:, :, 0::2] = re
    x_in[:, :, 1::2] = im
    f = twiddles(n)
    f_fill = np.tile(f, h * w)

    wall_start = time.perf_counter()
    runtime = SdkRuntime(args.name)
    ids = {s: runtime.get_id(s) for s in ['x', 'f_twiddle', '__benchmark_start', '__benchmark_stop']}
    runtime.load()
    runtime.run()
    try:
        def upload(symbol, data, size):
            runtime.memcpy_h2d(ids[symbol], data, 0, 0, w, h, size,
                streaming=False, data_type=MemcpyDataType.MEMCPY_32BIT,
                order=MemcpyOrder.ROW_MAJOR, nonblock=False)
        # ROW_MAJOR: element index (py*w + px)*size + i.
        upload('x', x_in.ravel(), length)
        upload('f_twiddle', f_fill, n)
        runtime.launch(args.kernel, nonblock=False)
        out_bits = np.zeros(h * w * length, dtype=np.uint32)
        runtime.memcpy_d2h(out_bits, ids['x'], 0, 0, w, h, length,
            streaming=False, data_type=MemcpyDataType.MEMCPY_32BIT,
            order=MemcpyOrder.ROW_MAJOR, nonblock=False)
        tw_bits = np.zeros(h * w * n, dtype=np.uint32)
        runtime.memcpy_d2h(tw_bits, ids['f_twiddle'], 0, 0, w, h, n,
            streaming=False, data_type=MemcpyDataType.MEMCPY_32BIT,
            order=MemcpyOrder.ROW_MAJOR, nonblock=False)
        timestamps = []
        for name in ['__benchmark_start', '__benchmark_stop']:
            words = np.zeros(h * w * 3, dtype=np.uint32)
            runtime.memcpy_d2h(words, ids[name], 0, 0, w, h, 3,
                streaming=False, data_type=MemcpyDataType.MEMCPY_16BIT,
                order=MemcpyOrder.ROW_MAJOR, nonblock=False)
            words = words.reshape(h, w, 3).astype(np.uint64) & np.uint64(65535)
            timestamps.append(words[:, :, 0] | (words[:, :, 1] << np.uint64(16)) |
                              (words[:, :, 2] << np.uint64(32)))
    finally:
        runtime.stop()
    wall_seconds = time.perf_counter() - wall_start
    cycles = (timestamps[1] - timestamps[0]) & np.uint64((1 << 48) - 1)

    # Reference in float64 from the exact f32 inputs.
    xo = out_bits.view(np.float32).reshape(h, w, length).astype(np.float64)
    got = xo[:, :, 0::2] + 1j * xo[:, :, 1::2]
    data = re.astype(np.float64) + 1j * im.astype(np.float64)
    if two_d:
        # Row y: PE (r, y) holds row r of M_y; afterwards PE (kc, y) slot kr
        # holds F_y[kr, kc], so transpose the gathered (pe, slot) matrix.
        got = got.transpose(0, 2, 1)
        expected = np.fft.fft2(data, axes=(1, 2))
    else:
        expected = np.fft.fft(data, axis=2)
    if not np.all(np.isfinite(got)):
        max_abs_err = float('inf')
    else:
        max_abs_err = float(np.max(np.abs(got - expected)))
    twiddles_preserved = bool(np.array_equal(tw_bits, f_fill.view(np.uint32)))
    correct = max_abs_err < TOLERANCE and twiddles_preserved

    result = dict(
        kernel=args.kernel, family=args.family, variant=variant,
        grid=[w, h], pes=w * h, fft_length=n, seed=args.seed,
        correct=bool(correct), max_abs_err=max_abs_err, tolerance=TOLERANCE,
        twiddles_preserved=twiddles_preserved,
        pe_cycles=cycles.tolist(),  # indexed [py][px]
        min_pe_cycles=int(cycles.min()), max_pe_cycles=int(cycles.max()),
        mean_pe_cycles=float(cycles.mean()),
        sim_wall_seconds=wall_seconds,
        input_x_bits=x_in.ravel().view(np.uint32).tolist(),
        twiddle_bits=f.view(np.uint32).tolist(),
        output_x_bits=out_bits.tolist(),
    )
    summary = {k: v for k, v in result.items() if not k.endswith('_bits') and k != 'pe_cycles'}
    print(json.dumps(summary, indent=2))
    if args.result:
        Path(args.result).write_text(json.dumps(result) + '\n')
    if not correct:
        raise SystemExit(f'{args.kernel}: max abs error {max_abs_err} (tolerance {TOLERANCE}), '
                         f'twiddles preserved: {twiddles_preserved}')


if __name__ == '__main__':
    main()
