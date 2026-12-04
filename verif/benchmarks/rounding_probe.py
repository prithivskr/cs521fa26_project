#!/usr/bin/env python3
"""Run a compiled 1x1 N=8 FFT on an input where rounding a + b*c once or twice
gives different outputs, and write the output bits as JSON. Runs under
cs_python from inside the compiled directory; benchmarks/fma_reading.py
compares the result with both rounding models."""
import argparse
import json
from pathlib import Path

INPUT_BITS = [438297593, 103954650, 1923380227, 3386192302, 3757078640, 4072033782,
              547764929, 2226021865, 2512365587, 3354625544, 1687718336, 2091312902,
              2211060752, 1408580968, 617742822, 3755705236]


def main():
    import numpy as np
    from cerebras.sdk.runtime.sdkruntimepybind import SdkRuntime, MemcpyDataType, MemcpyOrder
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--name', required=True, help='compiled output directory')
    parser.add_argument('--kernel', required=True, help='exported launch function')
    parser.add_argument('--symbol', default='x', help='x for generated kernels, X for the SDK example')
    parser.add_argument('--result', required=True, help='JSON file for the output bits')
    args = parser.parse_args()
    twiddles = np.zeros(8, dtype=np.float32)
    angles = np.pi * np.arange(4) / 4
    twiddles[0::2] = np.cos(angles).astype(np.float32)
    twiddles[1::2] = np.sin(angles).astype(np.float32)
    runtime = SdkRuntime(args.name)
    ids = {s: runtime.get_id(s) for s in [args.symbol, 'f_twiddle']}
    runtime.load()
    runtime.run()
    options = dict(streaming=False, data_type=MemcpyDataType.MEMCPY_32BIT,
                   order=MemcpyOrder.ROW_MAJOR, nonblock=False)
    try:
        runtime.memcpy_h2d(ids[args.symbol], np.array(INPUT_BITS, dtype=np.uint32), 0, 0, 1, 1, 16, **options)
        runtime.memcpy_h2d(ids['f_twiddle'], twiddles.view(np.uint32), 0, 0, 1, 1, 8, **options)
        runtime.launch(args.kernel, nonblock=False)
        out = np.zeros(16, dtype=np.uint32)
        runtime.memcpy_d2h(out, ids[args.symbol], 0, 0, 1, 1, 16, **options)
    finally:
        runtime.stop()
    Path(args.result).write_text(json.dumps(dict(kernel=args.kernel, output_x_bits=out.tolist())) + '\n')


if __name__ == '__main__':
    main()
