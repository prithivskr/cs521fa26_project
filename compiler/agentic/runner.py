"""Fixed SDK host loader for the matrix-product job; runs under ``cs_python``.

Copied verbatim into each simulation run directory by ``agentic.target`` and
started once per call as ``cs_python -B <run_dir>/runner.py <run_dir>/config.json``
with the build directory as working directory (the only host path the SDK
container binds besides its private TMPDIR).

Protocol, identical for every candidate and every baseline:
  get_id(a, b, c, __benchmark_start, __benchmark_stop, extras...)
  load(); run()
  memcpy_h2d a, b, then c = +0.0 (charged to the job)
  launch(<kernel>)                       -- exactly one launch
  memcpy_d2h c, __benchmark_start, __benchmark_stop, extras
  stop()

Data convention (verif/Summa.v): PE (x, y) of the 2x2 rectangle holds the
column-major blocks A[y, x] (mt x kt), B[y, x] (kt x nt) and C[y, x] (mt x nt).
Inputs arrive as global row-major uint32 bit patterns (A_bits.npy, B_bits.npy);
the device result is stored the same way (C_bits.npy), so no float conversion
can touch NaN payloads or signed zeros. Runs on the container's Python 3.11.
"""
import json
import os
import sys
import time
import traceback

import numpy as np

GRID = 2  # PEs per side; fixed compute budget.
MASK48 = (1 << 48) - 1


def pack_a(a_bits, mt, kt):
    """Global row-major (GRID*mt, GRID*kt) -> per-PE column-major tiles, PE order (y, x)."""
    return a_bits.reshape(GRID, mt, GRID, kt).transpose(0, 2, 3, 1).ravel().copy()


def pack_b(b_bits, kt, nt):
    return b_bits.reshape(GRID, kt, GRID, nt).transpose(0, 2, 3, 1).ravel().copy()


def unpack_c(words, mt, nt):
    """Per-PE column-major C tiles in PE order (y, x) -> global row-major (GRID*mt, GRID*nt)."""
    return words.reshape(GRID, GRID, nt, mt).transpose(0, 3, 1, 2).reshape(GRID * mt, GRID * nt).copy()


def u16_words(raw, count):
    """MEMCPY_16BIT readback (one u16 per u32 slot) -> (GRID, GRID, count) in PE order (y, x)."""
    return (raw.reshape(GRID, GRID, count) & np.uint32(0xFFFF)).astype(np.uint64)


def timestamp48(words):
    """Three little-endian u16 words per PE -> 48-bit TSC value, shape (GRID, GRID)."""
    return words[:, :, 0] | (words[:, :, 1] << np.uint64(16)) | (words[:, :, 2] << np.uint64(32))


def elapsed48(start, stop):
    return (stop - start) & np.uint64(MASK48)


class Progress:
    """Durable stage log so a killed or crashed run still shows where it stopped."""

    def __init__(self, path):
        self.path = path
        self.origin = time.monotonic()
        self.stages = []

    def __call__(self, stage):
        self.stages.append([stage, round(time.monotonic() - self.origin, 6)])
        temporary = self.path + ".tmp"
        with open(temporary, "w") as handle:
            json.dump({"stages": self.stages}, handle)
        os.replace(temporary, self.path)


def main(argv):
    config_path = os.path.abspath(argv[1])
    with open(config_path) as handle:
        config = json.load(handle)
    run_dir = config["run_dir"]
    os.chdir(run_dir)  # Simulator logs and statistics land in the run directory.
    progress = Progress(os.path.join(run_dir, "progress.json"))
    result = {"status": "error", "stage": "start"}
    stage = "start"
    runtime = None
    started = False  # runtime.stop() is only valid after runtime.run().
    try:
        from cerebras.sdk.runtime.sdkruntimepybind import (
            SdkRuntime, MemcpyDataType, MemcpyOrder)
        mt, kt, nt = config["shape"]
        extras = config.get("extra_u16") or {}
        a_bits = np.load("A_bits.npy")
        b_bits = np.load("B_bits.npy")
        if a_bits.dtype != np.uint32 or a_bits.shape != (GRID * mt, GRID * kt):
            raise ValueError("A_bits.npy has the wrong dtype or shape")
        if b_bits.dtype != np.uint32 or b_bits.shape != (GRID * kt, GRID * nt):
            raise ValueError("B_bits.npy has the wrong dtype or shape")
        a = pack_a(a_bits, mt, kt).view(np.float32)
        b = pack_b(b_bits, kt, nt).view(np.float32)
        c0 = np.zeros(GRID * GRID * mt * nt, dtype=np.uint32).view(np.float32)  # +0.0

        stage = "init"; progress(stage)
        runtime = SdkRuntime(config["out"], simfab_numthreads=int(config["simfab_numthreads"]))
        stage = "symbols"; progress(stage)
        timing = ["__benchmark_start", "__benchmark_stop"]
        ids = {name: runtime.get_id(name) for name in ["a", "b", "c"] + timing + sorted(extras)}
        stage = "load"; progress(stage)
        runtime.load()
        stage = "run"; progress(stage)
        runtime.run()
        started = True

        def upload(symbol, data, size):
            runtime.memcpy_h2d(ids[symbol], data, 0, 0, GRID, GRID, size,
                               streaming=False, data_type=MemcpyDataType.MEMCPY_32BIT,
                               order=MemcpyOrder.ROW_MAJOR, nonblock=False)

        def download(symbol, size, data_type):
            raw = np.zeros(GRID * GRID * size, dtype=np.uint32)
            runtime.memcpy_d2h(raw, ids[symbol], 0, 0, GRID, GRID, size,
                               streaming=False, data_type=data_type,
                               order=MemcpyOrder.ROW_MAJOR, nonblock=False)
            return raw

        stage = "upload_a"; progress(stage)
        upload("a", a, mt * kt)
        stage = "upload_b"; progress(stage)
        upload("b", b, kt * nt)
        stage = "upload_c"; progress(stage)
        upload("c", c0, mt * nt)
        stage = "launch"; progress(stage)
        runtime.launch(config["kernel"], nonblock=False)
        stage = "readback_c"; progress(stage)
        c_words = download("c", mt * nt, MemcpyDataType.MEMCPY_32BIT)
        np.save("C_bits.npy", unpack_c(c_words, mt, nt))
        stage = "readback_timestamps"; progress(stage)
        stamps = {name: timestamp48(u16_words(download(name, 3, MemcpyDataType.MEMCPY_16BIT), 3))
                  for name in timing}
        extra = {}
        for name in sorted(extras):
            stage = "readback_extra:" + name; progress(stage)
            count = int(extras[name])
            words = u16_words(download(name, count, MemcpyDataType.MEMCPY_16BIT), count)
            extra[name] = words.reshape(GRID * GRID, count).astype(int).tolist()
        stage = "stop"; progress(stage)
        started = False
        runtime.stop()
        stage = "done"; progress(stage)
        start, stop = stamps["__benchmark_start"], stamps["__benchmark_stop"]
        result = {
            "status": "ok",
            "stage": stage,
            "launches": 1,
            "pe_start": start.ravel().astype(int).tolist(),
            "pe_stop": stop.ravel().astype(int).tolist(),
            "pe_cycles": elapsed48(start, stop).ravel().astype(int).tolist(),
            "extra": extra,
        }
    except BaseException as error:  # Report every failure, including interrupts.
        result = {"status": "error", "stage": stage,
                  "error": "%s: %s" % (type(error).__name__, error),
                  "traceback": traceback.format_exc(limit=20)}
        result["stages"] = progress.stages
        # Persist the error before stop(), which may itself hang or abort.
        write_result(run_dir, result)
        if started:
            try:
                runtime.stop()
            except BaseException as stop_error:
                result["stop_error"] = "%s: %s" % (type(stop_error).__name__, stop_error)
    result["stages"] = progress.stages
    write_result(run_dir, result)
    return 0 if result["status"] == "ok" else 1


def write_result(run_dir, result):
    path = os.path.join(run_dir, "runner.json")
    with open(path + ".tmp", "w") as handle:
        json.dump(result, handle, indent=1)
    os.replace(path + ".tmp", path)


if __name__ == "__main__":
    sys.exit(main(sys.argv))
