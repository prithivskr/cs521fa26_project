"""Generic SDK host loader for any WxH PE grid; runs under ``cs_python``.

Copied verbatim into each simulation run directory by ``agentic.target`` and
started once per call as ``cs_python -B <run_dir>/runner.py <run_dir>/config.json``
with the build directory as working directory (the only host path the SDK
container binds besides its private TMPDIR).

Protocol, driven entirely by ``config.json``:
  get_id(unique upload/download symbols, __benchmark_start, __benchmark_stop, extras...)
  load(); run()
  memcpy_h2d for every entry in ``uploads`` (pre-packed uint32 shape (H, W, words))
  launch(<kernel>)                       -- exactly one launch
  memcpy_d2h for every entry in ``downloads`` (saved as uint32 shape (H, W, words)),
             __benchmark_start, __benchmark_stop, extras
  stop()

Runs on the SDK container's Python 3.11.
"""
import json
import os
import sys
import time
import traceback

import numpy as np

MASK48 = (1 << 48) - 1


def u16_words(raw, width, height, count):
    """MEMCPY_16BIT readback (one u16 per u32 slot) -> (height, width, count) in PE order (y, x)."""
    return (raw.reshape(height, width, count) & np.uint32(0xFFFF)).astype(np.uint64)


def timestamp48(words):
    """Three little-endian u16 words per PE -> 48-bit TSC value, shape (height, width)."""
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
        grid = config["grid"]
        if (not isinstance(grid, (list, tuple)) or len(grid) != 2
                or any(type(v) is not int or v < 1 for v in grid)):
            raise ValueError("grid must be [width, height] with positive ints")
        width, height = grid
        uploads = config.get("uploads") or []
        downloads = config.get("downloads") or []
        extras = config.get("extra_u16") or {}

        def rect(entry):
            r = entry["rect"]
            if (not isinstance(r, list) or len(r) != 4 or any(type(v) is not int for v in r)
                    or min(r[:2]) < 0 or min(r[2:]) < 1 or r[0] + r[2] > width or r[1] + r[3] > height):
                raise ValueError("%r has an invalid rectangle %r" % (entry["symbol"], r))
            return r

        upload_data = []
        for entry in uploads:
            sym = entry["symbol"]
            words = entry["words"]
            if type(words) is not int or words < 1:
                raise ValueError("upload %r words must be a positive int" % (sym,))
            r = rect(entry)
            bits = np.load(entry["file"])
            if bits.dtype != np.uint32 or bits.shape != (r[3], r[2], words):
                raise ValueError("%s has the wrong dtype or shape" % (entry["file"],))
            upload_data.append((sym, np.ascontiguousarray(bits).ravel().view(np.float32), words, r))
        for entry in downloads:
            sym = entry["symbol"]
            words = entry["words"]
            if type(words) is not int or words < 1:
                raise ValueError("download %r words must be a positive int" % (sym,))
            rect(entry)

        stage = "init"; progress(stage)
        runtime = SdkRuntime(config["out"], simfab_numthreads=int(config["simfab_numthreads"]))
        stage = "symbols"; progress(stage)
        timing = ["__benchmark_start", "__benchmark_stop"]
        symbol_names = []
        for name in ([entry["symbol"] for entry in uploads]
                     + [entry["symbol"] for entry in downloads]
                     + timing + sorted(extras)):
            if name not in symbol_names:
                symbol_names.append(name)
        ids = {name: runtime.get_id(name) for name in symbol_names}
        stage = "load"; progress(stage)
        runtime.load()
        stage = "run"; progress(stage)
        runtime.run()
        started = True

        def upload(symbol, data, words, r):
            runtime.memcpy_h2d(ids[symbol], data, r[0], r[1], r[2], r[3], words,
                               streaming=False, data_type=MemcpyDataType.MEMCPY_32BIT,
                               order=MemcpyOrder.ROW_MAJOR, nonblock=False)

        def download(symbol, words, data_type, r=(0, 0, width, height)):
            raw = np.zeros(r[2] * r[3] * words, dtype=np.uint32)
            runtime.memcpy_d2h(raw, ids[symbol], r[0], r[1], r[2], r[3], words,
                               streaming=False, data_type=data_type,
                               order=MemcpyOrder.ROW_MAJOR, nonblock=False)
            return raw

        for sym, data, words, r in upload_data:
            stage = "upload:" + sym; progress(stage)
            upload(sym, data, words, r)
        stage = "launch"; progress(stage)
        runtime.launch(config["kernel"], nonblock=False)
        for entry in downloads:
            sym = entry["symbol"]
            words = entry["words"]
            stage = "readback:" + sym; progress(stage)
            r = entry["rect"]
            raw = download(sym, words, MemcpyDataType.MEMCPY_32BIT, r)
            np.save(entry["file"], raw.reshape(r[3], r[2], words))
        stage = "readback_timestamps"; progress(stage)
        stamps = {
            name: timestamp48(u16_words(download(name, 3, MemcpyDataType.MEMCPY_16BIT), width, height, 3))
            for name in timing
        }
        extra = {}
        for name in sorted(extras):
            stage = "readback_extra:" + name; progress(stage)
            count = int(extras[name])
            words = u16_words(download(name, count, MemcpyDataType.MEMCPY_16BIT), width, height, count)
            extra[name] = words.reshape(height * width, count).astype(int).tolist()
        stage = "stop"; progress(stage)
        started = False
        runtime.stop()
        stage = "done"; progress(stage)
        start, stop = stamps["__benchmark_start"], stamps["__benchmark_stop"]
        result = {
            "status": "ok",
            "stage": stage,
            "grid": [width, height],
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
