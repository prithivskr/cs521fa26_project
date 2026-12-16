"""Pinned SpaDA lowering, CSL compilation and WSE-3 simulation for the matmul job.

``build`` turns a checked IR (the parsed JSON of ``Spada.export``) into CSL and
ELFs with the optimized SpaDA pipeline. ``simulate`` runs the frozen host
loader (``runner.py``) once under ``cs_python`` and checks the device output
bit-for-bit against the job oracle. Everything is persisted in the build
directory; each simulation gets a fresh ``runs/<NNN>-<case>[-trace]`` folder.

Trust: the backend (SpaDA, cslc, simulator) is not proved. Lowering, compiling
and simulating run in child processes with an allow-listed environment
(no credentials), private temporary directories, wall-clock limits and, for
simulations, an output-size limit. ``verif/`` is only read (``python -B``).
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

from .proof import canonical

P = 2  # Fixed compute budget: a PxP PE rectangle at the kernel origin.
GRID = (P, P)
ARCH = "wse3"
FABRIC_DIMS = (P + 7, P + 2)  # Same fabric as verif/benchmarks/summa_wse3.sh.
FABRIC_OFFSETS = (4, 1)
# spada_bridge.py defaults with --arch wse3 --benchmarking (verif Full.mk summa-perf-sources).
LOWERING = {
    "disable_benchmarking": False,
    "disable_asynchronous": False,
    "disable_dsd": False,
    "task_fusion": True,
    "copy_elision": True,
    "prune_memory": True,
    "task_id_recycling": True,
    "close_elision": True,
    "disable_switching": False,
}
CSLC_ARGV = ["cslc", f"--arch={ARCH}", "layout.csl",
             f"--fabric-dims={FABRIC_DIMS[0]},{FABRIC_DIMS[1]}",
             f"--fabric-offsets={FABRIC_OFFSETS[0]},{FABRIC_OFFSETS[1]}",
             "--memcpy", "--channels=1", "-o", "out"]
TRACE_MODES = frozenset({"inst_trace", "landing", "router"})
# Loader-owned device symbols; a kernel or extra readback may not reuse them.
FIXED_SYMBOLS = frozenset({"a", "b", "c", "__benchmark_start", "__benchmark_stop"})
# The only sim_stats stop cause seen for completed launches (a stalled kernel
# aborts the host before sim_stats.json is written).
CLEAN_STOP = "Stopped due to idleness"
# SDK default, pinned. cycle_count varies by ~2% run to run at any thread count
# (1 thread: 7174..7327 on one binary); per-PE TSC durations are stable.
SIM_THREADS = 5
LOWER_TIMEOUT = 300.0
COMPILE_TIMEOUT = 900.0
SIMULATE_TIMEOUT = 900.0
TRACE_TIMEOUT = 3600.0
FAST_LOG_BYTES = 256 << 20
TRACE_LOG_BYTES = 4 << 30
# Only these variables reach child processes; credentials never do.
ENVIRONMENT_ALLOWLIST = ("PATH", "HOME", "USER", "LOGNAME", "LANG", "LC_ALL", "LD_LIBRARY_PATH")

COMPILER_ROOT = Path(__file__).resolve().parents[1]
VERIF = COMPILER_ROOT.parent / "verif"
BRIDGE = VERIF / "spada_bridge.py"
RUNNER = Path(__file__).resolve().with_name("runner.py")
IDENTIFIER = re.compile(r"[A-Za-z][A-Za-z0-9_]*\Z")
CASE_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.:-]{0,95}\Z")  # e.g. "fast", "random:<seed>"
EXCEPTION_LINE = re.compile(r"^[A-Za-z_][A-Za-z0-9_.]*(?:Error|Exception):\s*(.*)$")
HOST_PATH = re.compile(r"(?<![A-Za-z0-9._@+-])(?:/[A-Za-z0-9._@+-]+){2,}")
LOWER_GUIDANCE_INDEX = (
    "Lowering accepts an array store index only as an integer literal, a bare loop/map variable, "
    "or arithmetic on literals; arithmetic involving a variable or coordinate is not supported."
)
LOWER_GUIDANCE_OVERLAP = "The indicated subgrids must be disjoint within that phase."

# Executed as `python -B -I -u -c LOWER_SCRIPT <verif> <directory> <options-json>`.
LOWER_SCRIPT = r"""
import json, os, sys, traceback
from pathlib import Path
verif, directory, options = sys.argv[1], Path(sys.argv[2]), json.loads(sys.argv[3])
try:
    import spada
    # Pin the bridge to the locked SpaDA package, never a sibling checkout.
    os.environ["SPADA_ROOT"] = str(Path(spada.__file__).resolve().parents[1])
    sys.path.insert(0, verif)
    import spada_bridge as bridge
    from spada.syntax.spatial_ir import irnodes as ir
    kernel = bridge.decode(json.loads((directory / "ir.json").read_text()))
    if not isinstance(kernel, ir.Kernel):
        raise SystemExit("IR root is not a Kernel")
    files = bridge.lower(kernel, {}, **options)
    names = []
    for file in files:
        path = Path(file.filename)
        if path.name != file.filename or path.suffix != ".csl" or path.name.startswith("."):
            raise SystemExit(f"unsafe backend filename: {file.filename!r}")
        (directory / path).write_text(file.code)
        names.append(path.name)
    source = None
    for dist in Path(spada.__file__).resolve().parents[1].glob("spada-*.dist-info/direct_url.json"):
        source = json.loads(dist.read_text()).get("url")
    (directory / "lowered.json").write_text(json.dumps({"csl": sorted(names), "spada_source": source}))
except Exception as error:
    sys.stdout.flush()
    traceback.print_exc()
    frames = [frame.name for frame in traceback.extract_tb(error.__traceback__)]
    tmp = directory / "lower_error.json.tmp"
    tmp.write_text(json.dumps({"type": type(error).__name__, "message": str(error), "frames": frames}))
    os.replace(tmp, directory / "lower_error.json")
    raise SystemExit(1)
"""


class TargetError(RuntimeError):
    """A build or launch could not be attempted or did not produce artifacts."""

    def __init__(self, stage: str, message: str, log: Path | None = None):
        super().__init__(f"{stage}: {message}")
        self.stage = stage
        self.message = message
        self.log = log


def build(ir: dict, directory: Path, shape: tuple[int, int, int]) -> None:
    """Lower ``ir`` and compile it for the fixed 2x2 loader into ``directory``.

    Raises TargetError (stage ``input``, ``lower``, ``interface`` or ``compile``)
    with the relevant log; ``build.json`` records the outcome either way.
    """
    mt, kt, nt = _shape(shape)
    directory = Path(directory)
    if not directory.is_absolute():
        raise TargetError("input", "build directory must be absolute")
    directory.mkdir(parents=True, exist_ok=True)
    directory = directory.resolve()
    if (directory / "build.json").exists():
        raise TargetError("input", f"{directory} already holds a build")
    if not isinstance(ir, dict) or ir.get("$node") != "Kernel":
        raise TargetError("input", "IR root must be a Kernel object")
    kernel = ir.get("name")
    if not isinstance(kernel, str) or not IDENTIFIER.match(kernel):
        raise TargetError("input", "kernel name must be a plain identifier")
    if kernel in FIXED_SYMBOLS:
        raise TargetError("input", f"kernel name {kernel!r} collides with a loader symbol")
    if ir.get("arguments") != []:
        raise TargetError("input", "the fixed loader passes no kernel arguments or host streams")
    try:
        ir_text = canonical(ir)  # Same bytes as proof.digest, so ir_sha256 links to the proof record.
    except (TypeError, ValueError) as error:
        raise TargetError("input", f"IR is not canonical JSON: {error}") from None
    (directory / "ir.json").write_text(ir_text)
    manifest: dict[str, Any] = {
        "version": 1,
        "status": "lowering",
        "kernel": kernel,
        "shape": [mt, kt, nt],
        "grid": list(GRID),
        "global_shape": [P * mt, P * kt, P * nt],
        "interface": {"a": mt * kt, "b": kt * nt, "c": mt * nt},
        "arch": ARCH,
        "lowering": LOWERING,
        "fabric_dims": list(FABRIC_DIMS),
        "fabric_offsets": list(FABRIC_OFFSETS),
        "cslc": CSLC_ARGV,
        "ir_sha256": _sha256(ir_text.encode()),
        "bridge": {"path": str(BRIDGE), "sha256": _file_sha256(BRIDGE)},
        "sdk": {"cslc": _resolved("cslc"), "cs_python": _resolved("cs_python")},
        "python": sys.version.split()[0],
        "seconds": {},
    }
    _write_json(directory / "build.json", manifest)

    tmp = _private_tmp(directory / ".tmp")
    try:
        outcome = _run([sys.executable, "-B", "-I", "-u", "-c", LOWER_SCRIPT, str(VERIF), str(directory),
                        json.dumps(LOWERING)], cwd=directory,
                       env=_environment(tmp, {"WSE_ARCH": ARCH, "HOME": str(tmp)}),
                       timeout=LOWER_TIMEOUT, log=directory / "lower.log")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    manifest["seconds"]["lower"] = outcome["seconds"]
    lowered = directory / "lowered.json"
    if outcome["returncode"] != 0 or outcome["reason"] or not lowered.exists():
        _fail(directory, manifest, "lower", _lower_error(directory, outcome), directory / "lower.log")
    info = json.loads(lowered.read_text())
    manifest["spada_source"] = info["spada_source"]
    sources = {name: (directory / name).read_text() for name in info["csl"]}
    # Exactly what SpaDA emitted, also kept verbatim under lowered/.
    manifest["lowered_csl"] = {name: _sha256(text.encode()) for name, text in sources.items()}
    raw = directory / "lowered"
    raw.mkdir()
    for name, text in sources.items():
        (raw / name).write_text(text)
    try:
        manifest["rectangle"] = list(validate_csl(sources, kernel, (mt, kt, nt)))
        adapted, manifest["output_abi"] = adapt_output_abi(sources, (mt, kt, nt))
    except ValueError as error:
        _fail(directory, manifest, "interface", str(error))
    for name, text in adapted.items():
        (directory / name).write_text(text)
    manifest["adapted_csl"] = {name: _sha256(text.encode()) for name, text in adapted.items()}
    manifest["status"] = "compiling"
    _write_json(directory / "build.json", manifest)
    compile_csl(directory)


def compile_csl(directory: Path) -> None:
    """(Re)run the persisted cslc command on the CSL in ``directory``.

    Used by ``build`` and by diagnostic copies that edit CSL in place. Updates
    the CSL/ELF hashes and status in ``build.json``; ``csl_modified`` records
    whether the compiled CSL differs from what SpaDA emitted.
    """
    directory = Path(directory).resolve()
    manifest = _manifest(directory)
    manifest["status"] = "compiling"
    manifest.pop("elf", None)
    manifest.pop("error", None)
    _write_json(directory / "build.json", manifest)
    shutil.rmtree(directory / "out", ignore_errors=True)
    cslc = shutil.which("cslc")
    if cslc is None:
        _fail(directory, manifest, "compile", "cslc not on PATH; run inside `nix develop`")
    manifest["csl"] = {path.name: _file_sha256(path) for path in sorted(directory.glob("*.csl"))}
    # True for diagnostic copies whose CSL was edited after the output ABI adapter.
    manifest["csl_modified"] = manifest["csl"] != manifest["adapted_csl"]
    manifest["sdk"] = {"cslc": _resolved("cslc"), "cs_python": _resolved("cs_python")}
    tmp = _private_tmp(directory / ".tmp")
    try:
        outcome = _run([cslc, *manifest["cslc"][1:]], cwd=directory, env=_environment(tmp),
                       timeout=COMPILE_TIMEOUT, log=directory / "compile.log")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    manifest["seconds"]["compile"] = outcome["seconds"]
    elves = sorted((directory / "out").glob("bin/*.elf")) if (directory / "out").is_dir() else []
    if outcome["returncode"] != 0 or outcome["reason"] or not elves:
        _fail(directory, manifest, "compile", _describe(outcome) + "\n" + _tail(directory / "compile.log"),
              directory / "compile.log")
    manifest["elf"] = {str(path.relative_to(directory)): _file_sha256(path) for path in elves}
    manifest["status"] = "built"
    _write_json(directory / "build.json", manifest)


def simulate(directory: Path, shape: tuple[int, int, int], *, case: str = "fast",
             trace: bool | str = False, extra_u16: dict[str, int] | None = None,
             timeout: float | None = None, max_log_bytes: int | None = None) -> dict:
    """Run the built kernel once on the WSE-3 simulator with the fixed loader.

    ``trace``: False, True (== "inst_trace") or a comma list of
    {inst_trace, landing, router} passed as SINGULARITYENV_SIMFABRIC_DEBUG.
    ``extra_u16`` names extra u16 arrays (words per PE) that layout.csl exports
    as ``[*]u16``; they are read after C. ``timeout`` (seconds) and
    ``max_log_bytes`` override the frozen defaults; they must be positive.
    Returns a JSON-serializable dict (also stored as ``<run_dir>/result.json``);
    ``ok`` requires a clean simulator exit, complete timing and an exact oracle match.
    """
    from .oracle import compare, expected, inputs

    mt, kt, nt = _shape(shape)
    directory = Path(directory).resolve()
    manifest = _manifest(directory)
    if manifest.get("status") != "built":
        raise TargetError("input", f"no successful build in {directory}")
    if manifest["shape"] != [mt, kt, nt]:
        raise TargetError("input", f"build shape {manifest['shape']} != requested {[mt, kt, nt]}")
    if not isinstance(case, str) or not CASE_NAME.match(case):
        raise TargetError("input", "case must be a short file-name-safe string")
    debug = _trace_modes(trace)
    timeout = _positive("timeout", timeout, TRACE_TIMEOUT if debug else SIMULATE_TIMEOUT)
    max_log_bytes = _positive_int("max_log_bytes", max_log_bytes, TRACE_LOG_BYTES if debug else FAST_LOG_BYTES)
    extras = dict(extra_u16 or {})
    exports = _exports((directory / "layout.csl").read_text())
    for name, count in extras.items():
        if (not isinstance(name, str) or not IDENTIFIER.match(name.lstrip("_")) or type(count) is not int
                or count < 1 or name in FIXED_SYMBOLS or name == manifest["kernel"]):
            raise TargetError("input", f"invalid extra_u16 entry {name!r}")
        if exports.get(name) not in (["[*]u16,true"], ["[*]u16,false"]):
            raise TargetError("input", f"layout.csl does not export {name!r} once as [*]u16")
    elves = {str(path.relative_to(directory)): _file_sha256(path)
             for path in sorted(directory.glob("out/bin/*.elf"))}
    if elves != manifest["elf"]:
        raise TargetError("input", "ELFs on disk differ from build.json; recompile with compile_csl")
    cs_python = shutil.which("cs_python")
    if cs_python is None:
        raise TargetError("simulate", "cs_python not on PATH; run inside `nix develop`")

    a, b = inputs((mt, kt, nt), case)
    shapes = ((P * mt, P * kt), (P * kt, P * nt))
    if not (isinstance(a, np.ndarray) and isinstance(b, np.ndarray) and a.dtype == np.float32
            and b.dtype == np.float32 and (a.shape, b.shape) == shapes):
        raise TargetError("oracle", f"oracle.inputs must return float32 arrays of shapes {shapes}")
    want = np.ascontiguousarray(expected(a, b), dtype=np.float32)

    run_dir = _new_run_dir(directory, case, debug, bool(extras))
    a_bits = np.ascontiguousarray(a).view(np.uint32)
    b_bits = np.ascontiguousarray(b).view(np.uint32)
    np.save(run_dir / "A_bits.npy", a_bits)
    np.save(run_dir / "B_bits.npy", b_bits)
    np.save(run_dir / "expected_bits.npy", want.view(np.uint32))
    shutil.copyfile(RUNNER, run_dir / "runner.py")
    config = {"out": str(directory / "out"), "run_dir": str(run_dir), "kernel": manifest["kernel"],
              "shape": [mt, kt, nt], "extra_u16": extras, "simfab_numthreads": SIM_THREADS}
    _write_json(run_dir / "config.json", config)
    tmp = _private_tmp(run_dir / "tmp")
    env = _environment(tmp, {"SINGULARITYENV_SIMFABRIC_DEBUG": debug} if debug else None)
    try:
        outcome = _run([cs_python, "-B", str(run_dir / "runner.py"), str(run_dir / "config.json")],
                       cwd=directory, env=env, timeout=timeout, log=run_dir / "simulate.log",
                       watch=run_dir, max_bytes=max_log_bytes)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    runner = _read_json(run_dir / "runner.json") or {}
    progress = _read_json(run_dir / "progress.json") or {}
    stats = _read_json(run_dir / "sim_stats.json")
    simconfig = _read_json(run_dir / "simconfig.json") or {}
    cycles = stats.get("cycle_count") if stats else None
    result: dict[str, Any] = {
        "ok": False,
        "status": "ok",
        "case": case,
        "debug": debug,
        "kernel": manifest["kernel"],
        "shape": [mt, kt, nt],
        "run_dir": str(run_dir),
        "cycles": cycles if type(cycles) is int else None,
        "pe_coords": [[x, y] for y in range(P) for x in range(P)],
        "pe_cycles": runner.get("pe_cycles", []),
        "pe_timestamps": {"start": runner.get("pe_start", []), "stop": runner.get("pe_stop", [])},
        "extra_u16": extras,
        "extra": runner.get("extra", {}),
        "sim_stats": stats,
        "sim_stop_cause": stats.get("sim_stop_cause") if stats else None,
        "simulator": {"threads": simconfig.get("threading", {}).get("numThreads"),
                      "rand_seed": simconfig.get("randSeed")},
        "stage": runner.get("stage") or (progress.get("stages") or [["not started"]])[-1][0],
        "process": outcome,
        "inputs_sha256": {"A": _sha256(a_bits.tobytes()), "B": _sha256(b_bits.tobytes())},
        "build": {"ir_sha256": manifest["ir_sha256"], "lowered_csl": manifest["lowered_csl"],
                  "adapted_csl": manifest["adapted_csl"], "output_abi": manifest["output_abi"],
                  "csl": manifest["csl"], "csl_modified": manifest["csl_modified"],
                  "elf": manifest["elf"], "lowering": manifest["lowering"], "cslc": manifest["cslc"],
                  "spada_source": manifest.get("spada_source"), "sdk": manifest["sdk"],
                  "loader_sha256": _file_sha256(run_dir / "runner.py")},
        "errors": [],
        "artifacts": {},
    }
    host = _host_messages(run_dir / "simulate.log")
    result["errors"] += _simulator_errors(run_dir / "sim.log", full=not debug)
    if outcome["reason"]:
        result["status"] = outcome["reason"]
    elif runner.get("status") != "ok" or runner.get("launches") != 1:
        # The SDK aborts the host process (no runner.json) when readback finds a stalled kernel.
        result["status"] = "stall" if "kernel stall" in host.lower() else "runner_error"
        if runner.get("error"):
            result["errors"].append(runner["error"])
    elif outcome["returncode"] != 0:
        result["status"] = "host_exit"
    elif result["errors"]:
        result["status"] = "simulator_error"
    elif result["sim_stop_cause"] != CLEAN_STOP:
        result["status"] = "unclean_stop"
    if result["status"] != "ok" and host:
        result["errors"].append(host)
    if result["status"] == "ok":
        actual_path = run_dir / "C_bits.npy"
        if not actual_path.exists():
            result["status"] = "missing_output"
        else:
            actual_bits = np.load(actual_path)
            if actual_bits.dtype != np.uint32 or actual_bits.shape != (P * mt, P * nt):
                result["status"] = "invalid_output"
            else:
                actual = actual_bits.view(np.float32)
                evidence = compare(actual, want)
                result["compare"] = evidence
                result["output_sha256"] = _sha256(actual.tobytes())
                _write_json(run_dir / "compare.json", evidence)
                if not evidence.get("ok"):
                    result["status"] = "mismatch"
    pe = result["pe_cycles"]
    starts = result["pe_timestamps"]["start"]
    stops = result["pe_timestamps"]["stop"]
    complete = (type(result["cycles"]) is int and result["cycles"] > 0
                and all(len(xs) == P * P and all(type(n) is int and 0 <= n < 1 << 48 for n in xs)
                        for xs in (pe, starts, stops)))
    if result["status"] == "ok" and not complete:
        result["status"] = "missing_timing"
    if pe:
        result["pe_summary"] = {"min": min(pe), "max": max(pe), "mean": sum(pe) / len(pe),
                                "spread": max(pe) - min(pe),
                                "slowest": result["pe_coords"][pe.index(max(pe))]}
    result["ok"] = result["status"] == "ok"
    result["artifacts"] = {path.name: str(path) for path in sorted(run_dir.iterdir())
                           if path.name != "result.json"}
    result["artifacts"]["result.json"] = str(run_dir / "result.json")
    _write_json(run_dir / "result.json", result)
    return result


def validate_csl(sources: dict[str, str], kernel: str, shape: tuple[int, int, int]) -> tuple[int, int]:
    """Check the generated CSL against the fixed loader's interface; return the rectangle."""
    mt, kt, nt = shape
    layout = sources.get("layout.csl")
    if layout is None:
        raise ValueError("backend produced no layout.csl")
    rectangle = re.findall(r"@set_rectangle\(\s*(\d+)\s*,\s*(\d+)\s*\)", layout)
    if len(rectangle) != 1 or tuple(map(int, rectangle[0])) != GRID:
        raise ValueError(f"kernel rectangle must be exactly {GRID[0]}x{GRID[1]} PEs, got {rectangle}")
    if kernel in FIXED_SYMBOLS:
        raise ValueError(f"kernel name {kernel!r} collides with a loader symbol")
    exports = _exports(layout)
    required = {"a": "[*]f32,true", "b": "[*]f32,true", "c": "[*]f32,true",
                "__benchmark_start": "[*]u16,true", "__benchmark_stop": "[*]u16,true", kernel: "fn()void"}
    for name, kind in required.items():
        if exports.get(name) != [kind]:
            raise ValueError(f"layout must export {name} exactly once as {kind}, found {exports.get(name)}")
    tiles = set(re.findall(r'@set_tile_code\([^"]*"([^"]+)"', layout))
    if not tiles or not tiles <= sources.keys():
        raise ValueError(f"layout references missing PE code: {sorted(tiles - sources.keys())}")
    sizes = {"a": (mt * kt, "f32"), "b": (kt * nt, "f32"), "c": (mt * nt, "f32"),
             "__benchmark_start": (3, "u16"), "__benchmark_stop": (3, "u16")}
    for tile in sorted(tiles):
        for name, (size, scalar) in sizes.items():
            found = re.findall(rf"(?<![\w.])var\s+{name}\s*:\s*\[(\d+)\]{scalar}\b", sources[tile])
            if found != [str(size)]:
                raise ValueError(f"{tile} must declare {name}: [{size}]{scalar} once, found {found}")
    return GRID


# Fixed target output ABI, applied to every build (candidates and references).
# Measured on the SDK 2.10.1 WSE-3 simulator: f32 `+`/`*` propagate an input
# NaN's sign and payload (A = 0xffc00001 gave C = 0xffc00001), while the job's
# reference arithmetic always yields 0x7fc00000. This trusted, unverified
# backend step rewrites every NaN in each PE's `c` to 0x7fc00000 from its raw
# bits. Finite values, infinities and signed zeros are never written. It runs
# inside the stop task, after the backend's last statement on that PE, inside
# the timed window and before the memcpy command stream is unblocked, so the
# host cannot read `c` earlier. A float `!=` test is deliberately not used: on
# this target `x != x` is false for NaN.
OUTPUT_ABI_VERSION = 1
OUTPUT_ABI_PREFIX = "__target_abi"
STOP_MARK = "timestamp.get_timestamp(&__benchmark_stop);"
STOP_TAIL = ("timestamp.disable_tsc();", "sys_mod.unblock_cmd_stream();")
OUTPUT_ABI_TEMPLATE = (
    "{indent}// Target output ABI v{version} (agentic.target, unverified backend): canonical NaN in c.\n"
    "{indent}for (@range(u16, {cells})) |{prefix}_i| {{\n"
    "{indent}    if ((@bitcast(u32, c[{prefix}_i]) & 0x7fffffff) > 0x7f800000) {{\n"
    "{indent}        c[{prefix}_i] = @bitcast(f32, @as(u32, 0x7fc00000));\n"
    "{indent}    }}\n"
    "{indent}}}\n")


def adapt_output_abi(sources: dict[str, str], shape: tuple[int, int, int]) -> tuple[dict[str, str], dict]:
    """Insert the output NaN canonicalization into every PE file; fail closed on unknown anchors.

    Returns the adapted sources and the manifest record. Requires per PE file:
    exactly one stop mark, inside a top-level ``task``/``fn`` (or a recycled
    local-task dispatch branch) with no asynchronous operation in that branch,
    directly followed (ignoring comments) by ``disable_tsc``, the only
    ``unblock_cmd_stream`` of the file, and a closing brace, and no identifier
    with the adapter prefix.
    """
    mt, _, nt = shape
    cells = mt * nt
    if cells > 0xFFFF:
        raise ValueError(f"output ABI loop index u16 cannot cover {cells} cells per PE")
    adapted, tiles = dict(sources), []
    for name, text in sorted(sources.items()):
        if name == "layout.csl":
            if OUTPUT_ABI_PREFIX in text:
                raise ValueError(f"layout.csl already uses the reserved prefix {OUTPUT_ABI_PREFIX}")
            continue
        if OUTPUT_ABI_PREFIX in text:
            raise ValueError(f"{name} already uses the reserved prefix {OUTPUT_ABI_PREFIX}")
        lines = text.split("\n")
        marks = [i for i, line in enumerate(lines) if line.strip() == STOP_MARK]
        if len(marks) != 1 or text.count(STOP_MARK) != 1 or text.count("unblock_cmd_stream") != 1:
            raise ValueError(f"{name}: output ABI needs exactly one stop mark and one unblock_cmd_stream")
        mark = marks[0]
        tail = [line.strip() for line in lines[mark + 1:]
                if line.strip() and not line.lstrip().startswith("//")][:3]
        if tail != [*STOP_TAIL, "}"]:
            raise ValueError(f"{name}: stop mark is not followed by disable_tsc, unblock_cmd_stream and '}}'")
        start = max((i for i in range(mark) if lines[i][:1] not in ("", " ", "\t", "}")
                     and not lines[i].startswith("//")), default=None)
        if start is None or not re.match(r"(task|fn) \w+\(\) void \{$", lines[start]):
            raise ValueError(f"{name}: stop mark is not inside a top-level task or function")
        indent = lines[mark][:len(lines[mark]) - len(lines[mark].lstrip())]
        branch = max((i for i in range(start, mark)
                      if lines[i].strip() and not lines[i].lstrip().startswith("//")
                      and len(lines[i]) - len(lines[i].lstrip()) < len(indent)), default=start)
        if branch != start:
            # Recycled local task slots wrap each logical task in an exclusive top-level if/else if.
            if not (lines[start].startswith("task ")
                    and re.match(r"    (?:if|else if) \([^{]+\) \{$", lines[branch])):
                raise ValueError(f"{name}: stop mark is inside an unsupported nested block")
            outer = [line for line in lines[start + 1:branch]
                     if line.strip() and not line.lstrip().startswith("//")
                     and len(line) - len(line.lstrip()) <= 4]
            if any(not re.match(r"    (?:(?:if|else if) \([^{]+\) \{|\})$", line) for line in outer):
                raise ValueError(f"{name}: stop mark is inside a non-dispatch nested block")
        if any(".async = true" in line for line in lines[branch:mark]):
            raise ValueError(f"{name}: stop task has asynchronous operations that may still write c")
        block = OUTPUT_ABI_TEMPLATE.format(indent=indent, version=OUTPUT_ABI_VERSION,
                                           cells=cells, prefix=OUTPUT_ABI_PREFIX)
        adapted[name] = "\n".join(lines[:mark]) + "\n" + block + "\n".join(lines[mark:])
        tiles.append(name)
    if not tiles:
        raise ValueError("no PE code to adapt")
    record = {
        "name": "canonical-nan-output",
        "version": OUTPUT_ABI_VERSION,
        "sha256": _sha256(OUTPUT_ABI_TEMPLATE.encode()),
        "canonical_nan": "0x7fc00000",
        "scope": f"every element of c ({cells} f32 per PE) on all {P * P} PEs; "
                 "only NaN bit patterns are rewritten",
        "anchor": "stop task, before __benchmark_stop; inside the timed window, before unblock_cmd_stream",
        "cost": f"one {cells}-iteration scalar loop per PE (charged to pe_cycles and cycles)",
        "verified": False,
        "tiles": tiles,
    }
    return adapted, record


def _exports(layout: str) -> dict[str, list[str]]:
    """``@export_name`` entries of a layout: name -> list of whitespace-free type[,mutability]."""
    found: dict[str, list[str]] = {}
    for name, rest in re.findall(r'@export_name\(\s*"([^"]+)"\s*,(.*?)\)\s*;', layout):
        found.setdefault(name, []).append(re.sub(r"\s+", "", rest))
    return found


def _shape(shape) -> tuple[int, int, int]:
    if (not isinstance(shape, (tuple, list)) or len(shape) != 3
            or any(type(n) is not int or n < 1 for n in shape)):
        raise TargetError("input", f"shape must be three positive ints (mt, kt, nt), got {shape!r}")
    return tuple(shape)


def _positive(name: str, value, default: float) -> float:
    if value is None:
        return default
    if type(value) not in (int, float) or not value > 0 or value == float("inf"):
        raise TargetError("input", f"{name} must be a positive finite number")
    return value


def _positive_int(name: str, value, default: int) -> int:
    if value is None:
        return default
    if type(value) is not int or value <= 0:
        raise TargetError("input", f"{name} must be a positive integer")
    return value


def _resolved(tool: str) -> str | None:
    """Resolved executable path; the Nix store path identifies the SDK release."""
    path = shutil.which(tool)
    return str(Path(path).resolve()) if path else None


def _trace_modes(trace: bool | str) -> str | None:
    if trace is False:
        return None
    if trace is True:
        return "inst_trace"
    modes = trace.split(",") if isinstance(trace, str) else []
    if not modes or len(set(modes)) != len(modes) or not set(modes) <= TRACE_MODES:
        raise TargetError("input", f"trace must be a bool or a comma list of {sorted(TRACE_MODES)}")
    return trace


def _environment(tmp: Path, extra: dict[str, str] | None = None) -> dict[str, str]:
    env = {key: os.environ[key] for key in ENVIRONMENT_ALLOWLIST if key in os.environ}
    env["TMPDIR"] = str(tmp)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env.update(extra or {})
    return env


def _private_tmp(path: Path) -> Path:
    path.mkdir(mode=0o700, parents=True, exist_ok=True)
    return path


def _new_run_dir(directory: Path, case: str, debug: str | None, extra: bool = False) -> Path:
    runs = directory / "runs"
    runs.mkdir(exist_ok=True)
    suffix = case.replace(":", "_") + ("-trace" if debug else "") + ("-extra" if extra else "")
    index = len(list(runs.iterdir()))
    while True:
        path = runs / f"{index:03d}-{suffix}"
        try:
            path.mkdir()
            return path
        except FileExistsError:
            index += 1


def _run(argv: list[str], *, cwd: Path, env: dict[str, str], timeout: float, log: Path,
         watch: Path | None = None, max_bytes: int | None = None, grace: float = 10.0) -> dict:
    """Run a child in its own session; kill the whole group on timeout or log overflow.

    The session is always SIGKILLed at the end, so no grandchild outlives the
    call, including when the caller is interrupted.
    """
    start = time.monotonic()
    reason = None
    with open(log, "wb") as output:
        process = subprocess.Popen(argv, cwd=cwd, env=env, stdin=subprocess.DEVNULL, stdout=output,
                                   stderr=subprocess.STDOUT, start_new_session=True)
        try:
            while True:
                try:
                    returncode = process.wait(timeout=0.5)
                    break
                except subprocess.TimeoutExpired:
                    pass
                if time.monotonic() - start > timeout:
                    reason = "timeout"
                elif max_bytes is not None and watch is not None and _tree_bytes(watch) > max_bytes:
                    reason = "log_limit"
                if reason:
                    returncode = _terminate(process, grace=grace)
                    break
        finally:
            _signal_group(process, signal.SIGKILL)
            process.wait()
    return {"returncode": returncode, "reason": reason, "seconds": round(time.monotonic() - start, 3),
            "timeout": timeout, "max_bytes": max_bytes}


def _terminate(process: subprocess.Popen, grace: float = 10.0) -> int:
    """SIGTERM the session so the SDK can flush logs, then SIGKILL every survivor."""
    _signal_group(process, signal.SIGTERM)
    try:
        process.wait(timeout=grace)
    except subprocess.TimeoutExpired:
        pass
    _signal_group(process, signal.SIGKILL)
    return process.wait()


def _signal_group(process: subprocess.Popen, sig: int) -> None:
    try:
        os.killpg(process.pid, sig)
    except (ProcessLookupError, PermissionError):
        pass


def _tree_bytes(path: Path) -> int:
    total = 0
    for root, _, files in os.walk(path):
        for name in files:
            try:
                total += os.lstat(os.path.join(root, name)).st_size
            except FileNotFoundError:
                pass
    return total


ERROR_LINE = re.compile(rb"(?i)\b(error|fatal|assert(ion)?|exception|panic|abort(ed)?|segmentation)\b")


def _simulator_errors(log: Path, *, full: bool, limit: int = 20, window: int = 4 << 20) -> list[str]:
    """Error-looking sim.log lines; trace runs scan only the first and last ``window`` bytes."""
    if not log.exists():
        return []
    found: list[str] = []
    size = log.stat().st_size
    spans = [(0, size)] if full or size <= 2 * window else [(0, window), (size - window, window)]
    with open(log, "rb") as handle:
        for offset, length in spans:
            handle.seek(offset)
            for line in handle.read(length).splitlines():
                if ERROR_LINE.search(line):
                    found.append(line[:300].decode("utf-8", "replace"))
                    if len(found) >= limit:
                        return found
    return found


def _host_messages(log: Path) -> str:
    """Last host-side output without ANSI colors and the SDK wrappers' INFO banners."""
    text = re.sub(r"\x1b\[[0-9;]*m", "", _tail(log, 4000))
    lines = [line for line in text.splitlines()
             if line.strip() and not line.startswith(("[INFO]", "INFO:"))]
    return "\n".join(lines)[-2000:]


def _sanitize_error(text: str, limit: int = 300) -> str:
    return HOST_PATH.sub("<path>", " ".join(text.split()))[:limit]


def _lower_error(directory: Path, outcome: dict) -> str:
    """Summarize a lowering failure without trailing buffered Stats or host paths."""
    log_path = directory / "lower.log"
    info = _read_json(directory / "lower_error.json")
    exc_type: str | None = None
    exc_msg: str | None = None
    frames: list[str] = []
    if isinstance(info, dict) and isinstance(info.get("type"), str) and isinstance(info.get("message"), str):
        exc_type = info["type"]
        exc_msg = info["message"]
        if isinstance(info.get("frames"), list):
            frames = [frame for frame in info["frames"] if isinstance(frame, str)]
    tail = ""
    if exc_type is None:
        tail = _tail(log_path, 8192)
        lines = [line.strip() for line in tail.splitlines() if line.strip()]
        for line in reversed(lines):
            if EXCEPTION_LINE.match(line):
                exc_type, _, exc_msg = line.partition(":")
                exc_msg = exc_msg.strip()
                break
        if exc_type is None:
            if outcome["reason"]:
                return _describe(outcome)
            summary = _sanitize_error(lines[-1] if lines else "")
            return f"{_describe(outcome)}: {summary}" if summary else _describe(outcome)
    headline = f"{exc_type}: {_sanitize_error(exc_msg or '')}".rstrip(": ")
    guidance = None
    if (exc_type == "ValueError" and "Cannot evaluate non-constant" in (exc_msg or "")
            and ("emit_assignment" in frames or "emit_assignment" in tail)):
        guidance = LOWER_GUIDANCE_INDEX
    elif (exc_type == "SyntaxError"
          and "overlapping" in (exc_msg or "").lower()
          and "subgrid" in (exc_msg or "").lower()):
        guidance = LOWER_GUIDANCE_OVERLAP
    return f"{_describe(outcome)}: {headline} {guidance}" if guidance else f"{_describe(outcome)}: {headline}"


def _describe(outcome: dict) -> str:
    if outcome["reason"] == "timeout":
        return f"timed out after {outcome['timeout']}s"
    if outcome["reason"]:
        return f"stopped: {outcome['reason']}"
    return f"exit status {outcome['returncode']}"


def _fail(directory: Path, manifest: dict, stage: str, message: str, log: Path | None = None):
    manifest["status"] = "failed"
    manifest["error"] = {"stage": stage, "message": message}
    _write_json(directory / "build.json", manifest)
    raise TargetError(stage, message, log)


def _manifest(directory: Path) -> dict:
    manifest = _read_json(directory / "build.json")
    if manifest is None:
        raise TargetError("input", f"{directory} has no build.json")
    return manifest


def _tail(path: Path, limit: int = 4000) -> str:
    if not path.exists():
        return ""
    with open(path, "rb") as handle:
        handle.seek(max(0, path.stat().st_size - limit))
        return handle.read().decode("utf-8", "replace")


def _read_json(path: Path):
    try:
        return json.loads(path.read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return None


def _write_json(path: Path, value) -> None:
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=1) + "\n")
    os.replace(temporary, path)


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _file_sha256(path: Path) -> str:
    return _sha256(path.read_bytes())
