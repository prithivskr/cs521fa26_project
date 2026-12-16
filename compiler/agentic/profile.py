"""Candidate profiling: the fast resource/latency profile and on-demand diagnosis.

``profile`` summarizes a clean build and its fast run without launching
anything. ``diagnose`` answers one question about one region and spends at most
one simulator launch, always in a private copy of the build:

* ``time:<target>``  tagged timestamp marks at every task entry/exit in a
  separate instrumented build (never used for ranking);
* ``exec:<target>``  ``inst_trace`` replay of the clean binary;
* ``wait:<target>``  one ``inst_trace,landing,router`` replay of the clean
  binary, correlating receiver idle time with arrivals on the region's streams.

Targets: ``kernel``, ``pe:X,Y`` (kernel coordinates), ``task:NAME``,
``stream:NAME`` or an IR path such as ``body/1/compute/0/statements/3``.
Attribution from IR to emitted tasks is by the CSL names SpaDA derives from IR
identifiers; when that is not one task per PE the result stays at PE level.

Artifacts are written under ``<directory>/profile`` and ``<directory>/diagnose``;
returned dictionaries only contain paths relative to ``directory``.
"""
from __future__ import annotations

import bisect
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import re
import shutil
from statistics import median
from typing import Callable

from .job import CompiledJob, GridABI
from .profile_csl import (INSTRUMENTATION_VERSION, MARK_WORDS, TAG_CAL_A, TAG_CAL_B, TAG_LAUNCH_END,
                          TAG_STOP, CslError, Program, code_counts, instrument, lowering_stats, read_program)
from .profile_elf import PcMap, RUNTIME_PREFIXES, ElfError, Elf, memory_summary, read_elf, user_symbols
from .profile_trace import Trace, idle_runs, op_class, read_trace

DIAGNOSE_VERSION = 2
QUESTIONS = ("time", "exec", "wait")
MAX_LOG_BYTES = 512 << 20
# Marks per PE: 4 fixed + 2 per task run, budgeting MARK_RUNS_PER_TASK runs per task.
# Every mark costs 4 u16 words of 16-bit memcpy readback, and the simulator's
# always-on CTF trace grows with readback cycles (1024 words/PE produced a
# 259 MB trace on a small grid), so the buffer is sized from the program, not fixed.
MARK_RUNS_PER_TASK = 8
MAX_MARKS = 512
TIME_RUN_LOG_BYTES = 1 << 30
TOP = 5
NEAR_ARRIVAL = 8  # cycles between a landing and the end of an idle run counted as "near"
MASK48 = (1 << 48) - 1
_COPY_IGNORE = shutil.ignore_patterns("runs", "diagnose", "profile", ".tmp")


# ---------------------------------------------------------------------------
# Build directory facts

def _build_manifest(directory: Path) -> dict:
    path = directory / "build.json"
    return json.loads(path.read_text()) if path.is_file() else {}


def _fabric_offsets(manifest: dict) -> tuple[int, int]:
    offsets = manifest.get("fabric_offsets")
    if isinstance(offsets, list) and len(offsets) == 2 and all(type(v) is int for v in offsets):
        return offsets[0], offsets[1]
    for arg in manifest.get("cslc", []):
        m = re.fullmatch(r"--fabric-offsets=(\d+),(\d+)", str(arg))
        if m:
            return int(m.group(1)), int(m.group(2))
    raise ValueError("build.json records no fabric offsets")


def _kernel_elfs(directory: Path, offsets: tuple[int, int], rect: tuple[int, int]) -> tuple[dict, list[str]]:
    """Kernel-coordinate PE -> ELF for the program rectangle (memcpy ELFs excluded)."""
    by_pe: dict[tuple[int, int], Elf] = {}
    notes = []
    for path in sorted((directory / "out" / "bin").glob("*.elf")):
        try:
            elf = read_elf(path)
        except ElfError as e:
            notes.append(f"unreadable ELF {path.name}: {e}")
            continue
        notes.extend(f"{path.name}: {w}" for w in elf.warnings)
        for px, py in elf.pes:
            pe = (px - offsets[0], py - offsets[1])
            if 0 <= pe[0] < rect[0] and 0 <= pe[1] < rect[1]:
                if pe in by_pe:
                    notes.append(f"PE {pe} loaded by two ELFs; kept {by_pe[pe].path.name}")
                    continue
                by_pe[pe] = elf
    missing = [(x, y) for y in range(rect[1]) for x in range(rect[0]) if (x, y) not in by_pe]
    if missing:
        notes.append(f"{len(missing)} kernel PEs without a decoded ELF, e.g. {list(missing[0])}")
    return by_pe, notes


def _pe_list(result: dict) -> list[tuple[int, int]] | None:
    coords = result.get("pe_coords")
    if not isinstance(coords, list):
        return None
    return [(int(c[0]), int(c[1])) for c in coords]


# ---------------------------------------------------------------------------
# Fast profile

def _latency(result: dict) -> dict:
    cycles = result.get("pe_cycles")
    coords = _pe_list(result)
    if not isinstance(cycles, list) or not cycles:
        return {"unavailable": "no per-PE timestamps in this run"}
    if coords is None or len(coords) != len(cycles):
        return {"unavailable": "per-PE cycles without matching coordinates"}
    pairs = sorted(zip(cycles, coords), key=lambda p: (-p[0], p[1][1], p[1][0]))
    return {
        "min": min(cycles), "mean": round(sum(cycles) / len(cycles), 2), "max": max(cycles),
        "spread": max(cycles) - min(cycles), "pes": len(cycles),
        "slowest": [{"pe": list(pe), "cycles": c} for c, pe in pairs[:3]],
        "note": "local TSC stop-start per PE (unsigned 48-bit); not a synchronized makespan",
    }


def profile(directory: Path, result: dict, ir: dict) -> dict:
    """Compact fast profile of a clean build and its run result; full per-PE maps go to an artifact."""
    directory = Path(directory)
    notes: list[str] = []
    stats = result.get("sim_stats")
    if not isinstance(stats, dict):
        run_dir = result.get("run_dir")
        stats_path = Path(run_dir) / "sim_stats.json" if run_dir else None
        stats = json.loads(stats_path.read_text()) if stats_path and stats_path.is_file() else {}
    cycles = result.get("cycles")
    cycles = cycles if isinstance(cycles, int) and not isinstance(cycles, bool) else None
    if cycles is None:
        notes.append("whole-job cycle_count unavailable")
    ok = result.get("ok") is True
    if not ok:
        notes.append("run not ok: sample is invalid for ranking")
    summary: dict = {
        "ok": ok,
        "valid": ok and cycles is not None,
        "status": result.get("status"),
        "errors": _errors(result),
        "cycles": cycles,
        "sim_stop_cause": stats.get("sim_stop_cause"),
        "pe_cycles": _latency(result),
    }
    detail: dict = {"pe_cycles": {"cycles": result.get("pe_cycles"), "coords": result.get("pe_coords")}}

    try:
        program = read_program(directory)
    except (OSError, CslError) as e:
        program = None
        notes.append(f"CSL unreadable: {e}")
    manifest = _build_manifest(directory)
    if program is not None:
        try:
            offsets = _fabric_offsets(manifest)
        except ValueError as e:
            offsets = None
            notes.append(str(e))
        if offsets is not None:
            elfs, elf_notes = _kernel_elfs(directory, offsets, program.rectangle)
            notes.extend(elf_notes[:TOP])
            summary["memory"], detail["memory"] = _memory(elfs)
        files = {name: code_counts(code) for name, code in program.files.items()}
        lower_log = directory / "lower.log"
        spada = lowering_stats(lower_log.read_text(errors="replace")) if lower_log.is_file() else {}
        if not spada:
            notes.append("SpaDA lowering statistics unavailable (no Stats lines in lower.log)")
        summary["lowering"] = {
            "csl_files": len(files),
            "colors": max(f["colors"] for f in files.values()),
            "tasks": max(f["tasks"] for f in files.values()),
            "dsds": max(sum(f["dsds"].values()) for f in files.values()),
            "place_bytes_per_pe": max((s["place_bytes_per_pe"] for s in spada.values()), default=None),
            "note": "maxima over CSL tile files; SpaDA place bytes from its own lowering report",
        }
        detail["csl"] = files
        detail["spada_stats"] = spada
        detail["pe_files"] = {f"{x},{y}": f for (x, y), f in sorted(program.pe_files.items())}
    summary["ir"] = _ir_counts(ir)
    summary["notes"] = notes
    out_dir = directory / "profile"
    out_dir.mkdir(exist_ok=True)
    (out_dir / "fast.json").write_text(json.dumps({"summary": summary, "detail": detail}, indent=1) + "\n")
    summary["artifact"] = "profile/fast.json"
    return summary


def _memory(elfs: dict) -> tuple[dict, dict]:
    if not elfs:
        return {"unavailable": "no kernel ELF decoded"}, {}
    per_pe = {}
    for pe, elf in sorted(elfs.items(), key=lambda kv: (kv[0][1], kv[0][0])):
        per_pe[pe] = memory_summary(elf)
    limiting = max(per_pe, key=lambda pe: (per_pe[pe]["end_address"] or 0, per_pe[pe]["allocated_bytes"]))
    classes = sorted({c for m in per_pe.values() for c in m["bytes"]})
    summary = {
        "limiting_pe": list(limiting),
        "max_end_address": per_pe[limiting]["end_address"],
        "max_allocated_bytes": max(m["allocated_bytes"] for m in per_pe.values()),
        "max_gap_bytes": max(m["gap_bytes"] for m in per_pe.values()),
        "by_class_max": {c: max(m["bytes"].get(c, 0) for m in per_pe.values()) for c in classes},
        "limiting_pe_symbols": user_symbols(elfs[limiting], limit=TOP),
        "note": ("allocated ELF sections in PE RAM (code, data, bss, task table); memory-mapped "
                 "configuration sections excluded; a missing symbol proves nothing about spills"),
    }
    detail = {f"{x},{y}": {**m, "elf": elfs[(x, y)].path.name, "symbols": user_symbols(elfs[(x, y)])}
              for (x, y), m in per_pe.items()}
    return summary, detail


def _ir_counts(ir: dict) -> dict:
    counts: Counter = Counter()
    for _path, node in _walk(ir):
        kind = node.get("$node")
        if kind in ("Phase", "ComputeBlock", "DataflowBlock", "FieldDeclaration", "StreamDeclaration"):
            counts[kind] += 1
        elif isinstance(kind, str) and kind.endswith("Statement"):
            counts["statements"] += 1
    return dict(sorted(counts.items()))


def _errors(result: dict) -> list[str]:
    errors = result.get("errors")
    if not isinstance(errors, list):
        errors = [result["error"]] if result.get("error") else []
    return [_short(e) for e in errors[:3]]


def _short(text, limit: int = 400):
    if text is None:
        return None
    text = str(text)
    return text if len(text) <= limit else text[:limit] + "..."


_DELTA_KEYS = (("cycles",), ("pe_cycles", "min"), ("pe_cycles", "mean"), ("pe_cycles", "max"),
               ("pe_cycles", "spread"), ("memory", "max_allocated_bytes"), ("memory", "max_end_address"),
               ("lowering", "colors"), ("lowering", "tasks"), ("lowering", "dsds"))


def delta(current: dict, other: dict) -> dict:
    """current - other for the comparable numeric profile keys (None when either lacks one)."""
    out = {}
    for keys in _DELTA_KEYS:
        a, b = current, other
        for k in keys:
            a = a.get(k) if isinstance(a, dict) else None
            b = b.get(k) if isinstance(b, dict) else None
        ok = all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in (a, b))
        out[".".join(keys)] = round(a - b, 2) if ok else None
    return out


# ---------------------------------------------------------------------------
# IR regions

def _walk(node, path: tuple = ()):
    if isinstance(node, dict):
        if "$node" in node:
            yield path, node
        for k, v in node.items():
            if not k.startswith("$"):
                yield from _walk(v, path + (k,))
    elif isinstance(node, list):
        for i, v in enumerate(node):
            yield from _walk(v, path + (str(i),))


def _resolve(ir: dict, path: str) -> list[dict]:
    """Nodes from the root to the node at an IR path such as body/1/compute/0."""
    chain = [ir]
    node = ir
    parts = path.split("/") if path else []
    for part in parts:
        if isinstance(node, list) and part.isdigit() and int(part) < len(node):
            node = node[int(part)]
        elif isinstance(node, dict) and not part.startswith("$") and part in node:
            node = node[part]
        else:
            raise ValueError(f"IR path {path!r} does not exist")
        if isinstance(node, dict):
            chain.append(node)
    if not isinstance(node, dict) or "$node" not in node:
        raise ValueError(f"IR path {path!r} is not a node")
    return chain


def _eval(expr, params: dict) -> int | None:
    if not isinstance(expr, dict):
        return None
    kind = expr.get("$node")
    if kind == "Expression":
        return _eval(expr.get("value"), params)
    if kind == "ConstantLiteral":
        v = expr.get("value")
        return v if isinstance(v, int) and not isinstance(v, bool) else None
    if kind == "Parameter":
        v = expr.get("value", params.get(expr.get("name")))
        return v if isinstance(v, int) else None
    if kind == "UnaryOperator":
        v = _eval(expr.get("value"), params)
        return None if v is None else (-v if expr.get("op") == "-" else v)
    if kind == "BinaryOperator":
        a, b = _eval(expr.get("left"), params), _eval(expr.get("right"), params)
        op = expr.get("op")
        if a is None or b is None:
            return None
        if op == "+":
            return a + b
        if op == "-":
            return a - b
        if op == "*":
            return a * b
        if op in ("/", "//") and b:
            return a // b
        if op == "%" and b:
            return a % b
    return None


def _range(rng, params: dict) -> list[int] | None:
    if not isinstance(rng, dict):
        return None
    start = _eval(rng.get("start"), params)
    if start is None:
        return None
    if rng.get("stop") is None:
        return [start]
    stop = _eval(rng.get("stop"), params)
    step = 1 if rng.get("step") is None else _eval(rng.get("step"), params)
    if stop is None or not step:
        return None
    return list(range(start, stop, step))


def _subgrid_pes(node: dict, params: dict) -> set[tuple[int, int]] | None:
    sub = node.get("subgrid")
    if not isinstance(sub, dict):
        return None
    xs, ys = _range(sub.get("x_range"), params), _range(sub.get("y_range"), params)
    if xs is None or ys is None:
        return None
    return {(x, y) for x in xs for y in ys}


def _params(ir: dict) -> dict:
    return {p.get("name"): p.get("value") for p in ir.get("parameters", []) if isinstance(p, dict)}


def _region_pes(ir: dict, chain: list[dict], rect: tuple[int, int] | None) -> set[tuple[int, int]] | None:
    """PEs of the innermost node with a subgrid; for a phase, the union of its blocks."""
    params = _params(ir)
    for node in reversed(chain):
        pes = _subgrid_pes(node, params)
        if pes is not None:
            return _clip(pes, rect)
        if "subgrid" in node:
            return None
    node = chain[-1]
    union: set[tuple[int, int]] = set()
    blocks = [n for _p, n in _walk(node) if "subgrid" in n]
    for b in blocks:
        pes = _subgrid_pes(b, params)
        if pes is None:
            return None
        union |= pes
    return _clip(union, rect) if blocks else None


def _clip(pes, rect):
    if rect is None:
        return pes
    return {p for p in pes if 0 <= p[0] < rect[0] and 0 <= p[1] < rect[1]}


def _csl_name(ident: dict) -> str | None:
    name, version = ident.get("name"), ident.get("version")
    if not isinstance(name, str):
        return None
    return name if not version else f"{name}__{version}"


def _ir_names(node: dict) -> tuple[set[str], set[str]]:
    """(stream names, other identifier names) referenced in a subtree, as CSL names."""
    streams: set[str] = set()
    names: set[str] = set()
    bound: set[str] = set()
    for path, n in _walk(node):
        kind = n.get("$node")
        if kind == "TypedIdentifier" and path and path[-2:-1] == ("variables",):
            ident = n.get("identifier")
            if isinstance(ident, dict) and (c := _csl_name(ident)):
                bound.add(c)
        if kind == "StreamDeclaration" and isinstance(n.get("stream_name"), dict):
            if c := _csl_name(n["stream_name"]):
                streams.add(c)
        for key in ("stream_name", "receive_stream"):
            val = n.get(key)
            if isinstance(val, dict):
                if val.get("$node") == "Identifier" and (c := _csl_name(val)):
                    streams.add(c)
                elif val.get("$node") == "ArraySlice" and isinstance(val.get("array"), dict):
                    if c := _csl_name(val["array"]):
                        streams.add(c)
        if kind == "Identifier":
            if c := _csl_name(n):
                names.add(c)
    return streams, names - streams - bound


def _stream_names(ir: dict) -> list[str]:
    return sorted({c for _p, n in _walk(ir) if n.get("$node") == "StreamDeclaration"
                   and isinstance(n.get("stream_name"), dict) and (c := _csl_name(n["stream_name"]))})


def _kernel_rect(ir: dict) -> tuple[int, int] | None:
    params = _params(ir)
    xs: set[int] = set()
    ys: set[int] = set()
    for _p, n in _walk(ir):
        if n.get("$node") == "PlaceBlock":
            pes = _subgrid_pes(n, params)
            if pes is None:
                return None
            xs |= {p[0] for p in pes}
            ys |= {p[1] for p in pes}
    return (max(xs) + 1, max(ys) + 1) if xs else None


def regions(ir: dict, directory: Path | None = None, *, limit: int = 200) -> dict:
    """Valid diagnose targets, coarse first. With a build directory, task targets are included."""
    program = read_program(Path(directory)) if directory is not None else None
    rect = program.rectangle if program else _kernel_rect(ir)
    out: list[dict] = [{"id": "kernel", "kind": "kernel"}]
    if rect:
        out += [{"id": f"pe:{x},{y}", "kind": "pe"} for y in range(rect[1]) for x in range(rect[0])]
    out += [{"id": f"stream:{s}", "kind": "stream"} for s in _stream_names(ir)]
    if program:
        tasks = sorted({b.name for f in program.files.values() for b in f.bodies if b.kind == "task"})
        out += [{"id": f"task:{t}", "kind": "task"} for t in tasks]
    nodes = []
    for path, node in _walk(ir):
        kind = node.get("$node", "")
        if path and (kind in ("Phase", "PlaceBlock") or kind.endswith("Block") or kind.endswith("Statement")):
            pes = _region_pes(ir, _resolve(ir, "/".join(path)), rect)
            nodes.append({"id": "/".join(path), "kind": kind,
                          "pes": sorted([list(p) for p in pes], key=lambda p: (p[1], p[0]))
                          if pes is not None else None})
    nodes.sort(key=lambda n: (n["id"].count("/"), n["id"]))
    out += nodes
    return {"regions": out[:limit], "truncated": len(out) > limit}


# ---------------------------------------------------------------------------
# Diagnosis

class _Scope:
    def __init__(self, target: str, pes: list[tuple[int, int]], tasks: dict, streams: set[str],
                 attribution: str, basis: str):
        self.target = target
        self.pes = pes  # kernel coordinates, row-major
        self.tasks = tasks  # pe -> candidate task names
        self.streams = streams
        self.attribution = attribution
        self.basis = basis


def parse_region(region: str) -> tuple[str, str]:
    question, sep, rest = region.partition(":")
    if sep and question in QUESTIONS:
        return question, rest
    return "exec", region


def _scope(target: str, ir: dict, program: Program) -> _Scope:
    rect = program.rectangle
    every = [(x, y) for y in range(rect[1]) for x in range(rect[0]) if (x, y) in program.pe_files]
    if target == "kernel":
        return _Scope(target, every, {}, set(), "kernel", "whole kernel")
    if target.startswith("pe:"):
        m = re.fullmatch(r"pe:(\d+),(\d+)", target)
        if not m or (int(m.group(1)), int(m.group(2))) not in program.pe_files:
            raise ValueError(f"unknown PE target {target!r}")
        return _Scope(target, [(int(m.group(1)), int(m.group(2)))], {}, set(), "pe", "single PE")
    if target.startswith("task:"):
        name = target[5:]
        pes = [pe for pe in every if program.file_at(pe).task(name)]
        if not pes:
            raise ValueError(f"no emitted task named {name!r}")
        streams = {s for pe in pes for s in program.file_at(pe).streams_for_task(name)}
        return _Scope(target, pes, {pe: [name] for pe in pes}, streams, "task", "emitted task")
    if target.startswith("stream:"):
        name = target[7:]
        pes = [pe for pe in every if name in program.file_at(pe).colors]
        if not pes:
            raise ValueError(f"stream {name!r} has no emitted color (unknown or eliminated)")
        tasks = {pe: _tasks_using(program, pe, {name}, set()) for pe in pes}
        return _Scope(target, pes, tasks, {name}, "pe", "stream endpoints")
    if not re.fullmatch(r"[A-Za-z_]\w*(/[A-Za-z_0-9]\w*)*", target):
        raise ValueError(f"unrecognized region target {target!r}")
    chain = _resolve(ir, target)
    pes = _region_pes(ir, chain, rect)
    basis = "IR subgrid"
    if pes is None:
        pes = set(every)
        basis = "IR subgrid not statically resolved; all PEs"
    pes = sorted((p for p in pes if p in program.pe_files), key=lambda p: (p[1], p[0]))
    streams, names = _ir_names(chain[-1])
    emitted = {s for s in streams if any(s in program.file_at(pe).colors for pe in pes)}
    tasks = {pe: _tasks_using(program, pe, emitted, names if not emitted else set()) for pe in pes}
    single = bool(pes) and all(len(t) == 1 for t in tasks.values())
    basis += "; tasks matched by CSL names of " + ("the region's streams" if emitted else "the region's identifiers")
    return _Scope(target, pes, tasks, emitted, "task" if single else "pe", basis)


def _tasks_using(program: Program, pe, streams: set[str], names: set[str]) -> list[str]:
    code = program.file_at(pe)
    matched = {t for s in streams for t in code.tasks_for_stream(s)}
    wanted = {w for n in names for w in (n, f"{n}_dsd")}
    return [b.name for b in code.bodies if b.name in matched or (b.identifiers & wanted)]


def _build_fingerprint(directory: Path, program: Program) -> bytes:
    h = hashlib.sha256()
    for path in sorted((directory / "out" / "bin").glob("*.elf")):
        h.update(path.name.encode() + b"\0" + hashlib.sha256(path.read_bytes()).digest())
    for name in sorted(program.files) + ["layout.csl"]:
        h.update(name.encode() + b"\0" + hashlib.sha256((directory / name).read_bytes()).digest())
    return h.digest()


def _coerce_abi(abi: GridABI | CompiledJob) -> GridABI:
    if isinstance(abi, CompiledJob):
        abi = abi.abi
    if not isinstance(abi, GridABI):
        raise ValueError(f"abi must be a GridABI or CompiledJob, got {type(abi).__name__}")
    return abi


def _cache_key(directory: Path, question: str, target: str, abi: GridABI | CompiledJob,
               program: Program, max_log_bytes: int) -> str:
    resolved = _coerce_abi(abi)
    h = hashlib.sha256(_build_fingerprint(directory, program))
    h.update(json.dumps([DIAGNOSE_VERSION, INSTRUMENTATION_VERSION, MARK_RUNS_PER_TASK, MAX_MARKS,
                         question, target, resolved.to_dict(), max_log_bytes], sort_keys=True).encode())
    return h.hexdigest()[:24]


def _replay_key(directory: Path, abi: GridABI | CompiledJob, program: Program) -> str:
    resolved = _coerce_abi(abi)
    h = hashlib.sha256(_build_fingerprint(directory, program))
    h.update(json.dumps([DIAGNOSE_VERSION, resolved.to_dict()], sort_keys=True).encode())
    return h.hexdigest()[:24]


def _find_replay(directory: Path, replay_key: str, mode: str, max_log_bytes: int) -> tuple[Path, dict] | None:
    """Reuse a clean (ok=True) trace log already captured for this exact build/ABI."""
    replays = directory / "diagnose" / "_replays"
    candidates = [(mode, False)]
    if mode == "inst_trace":
        candidates.append(("inst_trace,landing,router", True))
    for cand_mode, superset in candidates:
        meta_path = replays / f"{replay_key}_{cand_mode.replace(',', '_')}.json"
        if not meta_path.is_file():
            continue
        try:
            meta = json.loads(meta_path.read_text())
        except (OSError, ValueError):
            continue
        if meta.get("ok") is not True or not isinstance(meta.get("sim_log"), str):
            continue
        log = directory / meta["sim_log"]
        if not log.is_file():
            continue
        # Only reuse a superset (larger) log when it fits within the caller's byte limit.
        if superset and log.stat().st_size > max_log_bytes:
            continue
        return log, meta["result"]
    return None


def _save_replay(directory: Path, replay_key: str, mode: str, log: Path, result: dict) -> None:
    if result.get("ok") is not True or not log.is_file():
        return
    replays = directory / "diagnose" / "_replays"
    replays.mkdir(parents=True, exist_ok=True)
    saved_result = {
        "ok": True,
        "status": result.get("status"),
        "errors": _errors(result),
        "cycles": result.get("cycles"),
        "pe_cycles": result.get("pe_cycles"),
        "pe_coords": result.get("pe_coords"),
        "run_dir": _rel(Path(result["run_dir"]), directory) if result.get("run_dir") else None,
    }
    meta_path = replays / f"{replay_key}_{mode.replace(',', '_')}.json"
    meta_path.write_text(json.dumps({"ok": True, "mode": mode, "sim_log": _rel(log, directory),
                                     "result": saved_result}, indent=1) + "\n")


def _validate_inputs(abi: GridABI | CompiledJob, max_log_bytes) -> GridABI:
    resolved = _coerce_abi(abi)
    if type(max_log_bytes) not in (int, float) or not max_log_bytes > 0 or max_log_bytes == float("inf"):
        raise ValueError(f"max_log_bytes must be a positive finite number, got {max_log_bytes!r}")
    return resolved


def _preflight(directory: Path, manifest: dict, abi: GridABI | CompiledJob, *,
               using_default_target: bool, check_elfs: bool) -> None:
    """Validate build preconditions before spending copytree or reserve_launch()."""
    resolved = _coerce_abi(abi)
    if manifest.get("status") != "built":
        raise ValueError(f"no successful build in {directory.name}")
    if "abi" in manifest and manifest["abi"] != resolved.to_dict():
        raise ValueError(f"build ABI {manifest['abi']} != requested {resolved.to_dict()}")
    if using_default_target:
        if shutil.which("cs_python") is None:
            raise ValueError("cs_python not on PATH; run inside `nix develop`")
        if check_elfs and isinstance(manifest.get("elf"), dict):
            elves = {str(p.relative_to(directory)): hashlib.sha256(p.read_bytes()).hexdigest()
                     for p in sorted(directory.glob("out/bin/*.elf"))}
            if elves != manifest["elf"]:
                raise ValueError("ELFs on disk differ from build.json; recompile with compile_csl")


def _run_summary(result: dict, directory: Path) -> dict:
    run_dir = result.get("run_dir")
    if run_dir:
        p = Path(run_dir)
        rel_dir = _rel(p, directory) if p.is_absolute() else str(run_dir)
    else:
        rel_dir = None
    return {"ok": result.get("ok") is True, "status": result.get("status"),
            "errors": _errors(result), "cycles": result.get("cycles"), "run_dir": rel_dir}


def _latest_clean(directory: Path) -> dict | None:
    runs_dir = directory / "runs"
    if not runs_dir.is_dir():
        return None
    runs = sorted(
        (p for p in runs_dir.iterdir()
         if p.is_dir() and re.fullmatch(r"\d+-run", p.name) and (p / "result.json").is_file()),
        key=lambda p: int(p.name.split("-", 1)[0]),
    )
    return json.loads((runs[-1] / "result.json").read_text()) if runs else None


def diagnose(directory: Path, region: str, ir: dict, abi: GridABI | CompiledJob,
             reserve_launch: Callable[[], None], *, simulate: Callable | None = None,
             compile_csl: Callable | None = None, max_log_bytes: int = MAX_LOG_BYTES) -> dict:
    """Answer one question about one region with at most one simulator launch.

    ``simulate``/``compile_csl`` default to ``agentic.target``'s functions.
    """
    directory = Path(directory)
    resolved_abi = _validate_inputs(abi, max_log_bytes)
    question, target = parse_region(region)
    program = read_program(directory)
    manifest = _build_manifest(directory)
    offsets = _fabric_offsets(manifest)
    scope = _scope(target, ir, program)
    kernel = ir.get("name") or manifest.get("kernel")
    if not isinstance(kernel, str):
        raise ValueError("kernel name unavailable")
    key = _cache_key(directory, question, target, resolved_abi, program, int(max_log_bytes))
    work = directory / "diagnose" / key
    cached = work / "finding.json"
    if cached.is_file():
        return {**json.loads(cached.read_text()), "cached": True, "launches": 0}
    using_default_sim = simulate is None
    clean = _latest_clean(directory)
    elfs, elf_notes = _kernel_elfs(directory, offsets, program.rectangle)
    base = {"question": question, "target": target, "region": region, "cached": False,
            "attribution": scope.attribution, "attribution_basis": scope.basis,
            "pes": [list(p) for p in scope.pes]}

    launches_used = 0
    reused_trace = False
    if question == "time":
        _preflight(directory, manifest, resolved_abi, using_default_target=using_default_sim, check_elfs=False)
        try:
            inst = instrument(program, kernel, _mark_capacity(program))
        except CslError as e:
            return _final(work, directory, {**base, "launches": 0, "coverage": {"complete": False},
                                            "findings": [], "error": f"instrumentation anchor check failed: {e}",
                                            "uncertainty": []})
        if work.exists():
            shutil.rmtree(work)
        copy = work / "build"
        shutil.copytree(directory, copy, ignore=_COPY_IGNORE)
        if simulate is None or compile_csl is None:
            from . import target as _target
            simulate = simulate or _target.simulate
            compile_csl = compile_csl or _target.compile_csl
        for name, text in inst.files.items():
            (copy / name).write_text(text)
        try:
            compile_csl(copy)
        except Exception as e:  # compile failure is a diagnostic result, not a crash
            return _final(work, directory, {**base, "launches": 0, "coverage": {"complete": False},
                                            "findings": [], "error": f"instrumented build failed: {_short(e)}",
                                            "uncertainty": ["the marks add code and 8 bytes per mark slot"
                                                            " to each PE"]})
        reserve_launch()
        launches_used = 1
        try:
            result = simulate(copy, resolved_abi, trace=False,
                              extra_u16={"__prof_marks": MARK_WORDS * inst.capacity, "__prof_count": 1},
                              max_log_bytes=TIME_RUN_LOG_BYTES)
        except (RuntimeError, OSError) as e:
            return _final(work, directory, {**base, "launches": 1, "coverage": {"complete": False},
                                            "findings": [], "error": f"diagnostic simulation failed: {_short(e)}",
                                            "uncertainty": []}, cache=False)
        out = _time_analysis(result, inst, program, scope, clean)
    else:
        mode = "inst_trace" if question == "exec" else "inst_trace,landing,router"
        rkey = _replay_key(directory, resolved_abi, program)
        prior = _find_replay(directory, rkey, mode, int(max_log_bytes))
        if prior is not None:
            log, result = prior
            reused_trace = True
        else:
            _preflight(directory, manifest, resolved_abi, using_default_target=using_default_sim, check_elfs=True)
            if work.exists():
                shutil.rmtree(work)
            copy = work / "build"
            shutil.copytree(directory, copy, ignore=_COPY_IGNORE)
            if simulate is None:
                from . import target as _target
                simulate = _target.simulate
            reserve_launch()
            launches_used = 1
            try:
                result = simulate(copy, resolved_abi, trace=mode)
            except (RuntimeError, OSError) as e:
                return _final(work, directory, {**base, "launches": 1, "coverage": {"complete": False},
                                                "findings": [], "error": f"diagnostic simulation failed: {_short(e)}",
                                                "uncertainty": []}, cache=False)
            run_dir_val = result.get("run_dir")
            log = Path(run_dir_val) / "sim.log" if run_dir_val else None
            if log is None or not log.is_file():
                uncertainty = (["the diagnostic run did not complete cleanly; "
                                "its timings do not describe the clean candidate"]
                               if result.get("ok") is not True else [])
                return _final(work, directory, {**base, "launches": 1, "coverage": {"complete": False},
                                                "findings": [], "error": "replay produced no sim.log",
                                                "run": _run_summary(result, directory),
                                                "uncertainty": uncertainty})
            _save_replay(directory, rkey, mode, log, result)
        streams = _wait_streams(scope, program) if question == "wait" else {}
        pes = set(scope.pes) | {pe for s in streams.values() for pe in s["senders"] + s["receivers"]}
        phys = {(x + offsets[0], y + offsets[1]) for x, y in pes}
        trace = read_trace(log, phys, int(max_log_bytes))
        evidence = _rel(log, directory)
        if question == "exec":
            out = _exec_analysis(trace, scope, program, elfs, offsets, evidence)
        else:
            out = _wait_analysis(trace, scope, program, elfs, offsets, streams, evidence)
        cov = {**trace.coverage, **out.get("coverage", {})}
        cov["complete"] = bool(result.get("ok") is True and not trace.truncated and trace.malformed == 0
                               and cov.get("pes_without_trace", 0) == 0)
        out["coverage"] = cov
        out["determinism"] = _determinism(result, clean)
        if reused_trace:
            out["reused_trace"] = True
        if trace.truncated:
            out["uncertainty"].append("log truncated at the byte limit: coverage is partial")
        if trace.malformed:
            out["uncertainty"].append(f"{trace.malformed} trace line(s) did not parse: coverage is incomplete")
    out["run"] = _run_summary(result, directory)
    if result.get("ok") is not True:
        out["uncertainty"].insert(0, "the diagnostic run did not complete cleanly; "
                                     "its timings do not describe the clean candidate")
    if elf_notes:
        out.setdefault("notes", []).extend(elf_notes[:TOP])
    return _final(work, directory, {**base, "launches": launches_used, **out})


def _mark_capacity(program: Program) -> int:
    tasks = max(sum(1 for b in f.bodies if b.kind == "task") for f in program.files.values())
    return min(MAX_MARKS, 4 + 2 * MARK_RUNS_PER_TASK * tasks)


def _rel(path: Path, directory: Path) -> str:
    try:
        return str(path.resolve().relative_to(directory.resolve()))
    except ValueError:
        return path.name


def _final(work: Path, directory: Path, payload: dict, *, cache: bool = True) -> dict:
    payload["findings"] = payload.get("findings", [])[:TOP]
    work.mkdir(parents=True, exist_ok=True)
    detail = payload.pop("_detail", None)
    if detail is not None:
        (work / "detail.json").write_text(json.dumps(detail, indent=1, default=list) + "\n")
        payload["detail_artifact"] = _rel(work / "detail.json", directory)
    out_file = work / ("finding.json" if cache else "error.json")
    payload["artifact"] = _rel(out_file, directory)
    out_file.write_text(json.dumps(payload, indent=1) + "\n")
    return payload


def _determinism(result: dict, clean: dict | None) -> dict:
    if clean is None:
        return {"checked": False, "reason": "no clean run found under runs/"}
    a, b = result.get("pe_cycles"), clean.get("pe_cycles")
    if (not isinstance(a, list) or not isinstance(b, list) or not a or len(a) != len(b)
            or any(type(v) is not int for v in a) or any(type(v) is not int for v in b)):
        return {"checked": False, "reason": "per-PE cycles missing in one of the runs"}
    return {"checked": True, "pe_cycles_equal": a == b,
            "max_abs_pe_cycle_difference": max(abs(x - y) for x, y in zip(a, b)),
            "note": "per-PE TSC of the replay vs the latest clean run"}


def _pe_name(pe) -> str:
    return f"pe:{pe[0]},{pe[1]}"


# --- time ------------------------------------------------------------------

def _marks(result: dict, index: int, capacity: int) -> tuple[list[tuple[int, int]], int]:
    words = result["extra"]["__prof_marks"][index]
    count = result["extra"]["__prof_count"][index][0]
    marks = []
    for k in range(min(count, capacity)):
        w = words[MARK_WORDS * k:MARK_WORDS * (k + 1)]
        marks.append((w[0], (w[1] | (w[2] << 16) | (w[3] << 32)) & MASK48))
    return marks, count


def _time_analysis(result: dict, inst, program: Program, scope: _Scope, clean: dict | None) -> dict:
    coords = _pe_list(result) or []
    uncertainty = [
        "instrumented build: timings include mark overhead and are never used for ranking",
        "each interval is corrected by one calibrated mark cost (back-to-back marks); asynchronous "
        "DSD/fabric work continues after a task returns and appears in between-task gaps",
        "task intervals on one PE do not overlap; local intervals are not a global timeline",
    ]
    extra = result.get("extra") or {}
    starts = (result.get("pe_timestamps") or {}).get("start") or []
    totals = result.get("pe_cycles") or []
    if (result.get("ok") is not True or "__prof_marks" not in extra or "__prof_count" not in extra
            or len(coords) != len(starts) or len(coords) != len(totals)
            or len(extra["__prof_marks"]) != len(coords) or len(extra["__prof_count"]) != len(coords)):
        return {"findings": [], "coverage": {"complete": False}, "uncertainty": uncertainty,
                "error": "; ".join(_errors(result)) or "instrumented run returned no marks"}
    clean_cycles = dict(zip(map(tuple, clean.get("pe_coords", [])), clean.get("pe_cycles", []))) if clean else {}
    per_pe = {}
    complete = True
    overflow_pes = []
    no_end_tasks: set[str] = set()
    for i, pe in enumerate(coords):
        if pe not in program.pe_files:
            continue
        fname = program.pe_files[pe]
        tags = inst.tags[fname]
        marks, count = _marks(result, i, inst.capacity)
        start = starts[i]
        total = totals[i]
        rel = [(t, (ts - start) & MASK48) for t, ts in marks]
        info = _intervals(rel, tags, total, set(inst.no_end_mark.get(fname, [])))
        info["marks"] = count
        info["overflow"] = count > inst.capacity
        info["no_end_mark"] = inst.no_end_mark.get(fname, [])
        if info["overflow"]:
            overflow_pes.append(pe)
        no_end_tasks.update(info["no_end_mark"])
        complete &= not info["overflow"] and not info["anomalies"]
        info["instrumented_cycles"] = total
        if pe in clean_cycles:
            info["clean_cycles"] = clean_cycles[pe]
            info["perturbation_cycles"] = total - clean_cycles[pe]
        per_pe[pe] = info
    missing_pes = [pe for pe in scope.pes if pe not in per_pe]
    if missing_pes:
        complete = False
        uncertainty.append(f"no marks returned for {len(missing_pes)} scoped PE(s): "
                           f"{[list(p) for p in missing_pes[:TOP]]}")
    if overflow_pes:
        uncertainty.append(f"mark buffer overflow on {len(overflow_pes)} PE(s) (capacity {inst.capacity}): "
                           "later task runs were dropped; coverage is incomplete")
    if no_end_tasks:
        uncertainty.append(f"early-return task(s) {sorted(no_end_tasks)[:TOP]} have no end mark; "
                           "their durations are not measured")
    findings = []
    ranked = sorted((pe for pe in scope.pes if pe in per_pe), key=lambda pe: -per_pe[pe]["instrumented_cycles"])
    for pe in ranked[:TOP]:
        info = per_pe[pe]
        tasks = sorted(info["tasks"].items(), key=lambda kv: -kv[1]["corrected"])
        focus = scope.tasks.get(pe)
        shown = list(tasks[:TOP])
        if focus:
            shown_names = {n for n, _ in shown}
            for n, v in tasks[TOP:]:
                if n in focus and n not in shown_names:
                    shown.append((n, v))
                    shown_names.add(n)
        observed = {
            "instrumented_cycles": info["instrumented_cycles"],
            "clean_cycles": info.get("clean_cycles"),
            "mark_cost_cycles": info["calibration"],
            "tasks": [{"task": n, "runs": v["runs"], "raw": v["raw"], "corrected": v["corrected"]}
                      for n, v in shown],
            "between_tasks_corrected": info["gaps_corrected"],
            "largest_gap": info["largest_gap"],
            "instrumented_task_share": info["task_share"],
        }
        if info["overflow"]:
            observed["marks_overflow"] = True
            observed["marks_recorded"] = info["marks"]
            observed["marks_capacity"] = inst.capacity
        if focus:
            observed["region_tasks"] = focus
        if info["anomalies"]:
            observed["anomalies"] = info["anomalies"][:TOP]
        top = tasks[0] if tasks else None
        inferred = (f"{top[0]} has the largest corrected task time on this PE ({top[1]['corrected']} cycles)"
                    if top else "no complete task interval recorded")
        if info["largest_gap"] and top and info["largest_gap"]["corrected"] > top[1]["corrected"]:
            inferred += ("; the largest between-task gap is longer, so waiting for activation or asynchronous "
                         "transfers is a candidate; the marks cannot say which")
        findings.append({
            "region": _pe_name(pe), "attribution": "task",
            "observed": observed, "inferred": inferred,
            "evidence": [f"run extra __prof_marks[{coords.index(pe)}]"],
            "next_probe": (f"exec:task:{top[0]}" if top else f"exec:{_pe_name(pe)}")
            + " to see the instruction mix behind this interval",
        })
    return {"findings": findings, "coverage": {"complete": complete,
            "pes_with_marks": len(per_pe), "pes_without_marks": len(missing_pes),
            "marks_overflow": len(overflow_pes)}, "uncertainty": uncertainty,
            "_detail": {f"{x},{y}": v for (x, y), v in per_pe.items()}}


def _intervals(marks: list[tuple[int, int]], tags: dict, total: int, no_end: set[str] = frozenset()) -> dict:
    """Per-task corrected durations from one PE's marks (times relative to __benchmark_start).

    Tasks in ``no_end`` (early returns) have no end mark: their runs are counted
    but their duration is unknown, and the time until the next mark is not a gap.
    """
    anomalies = []
    tag_of = {t: tags.get(t, ("?", "?")) for t, _ in marks}
    unknown = sorted({t for t, _ in marks if t not in tags})
    if unknown:
        anomalies.append(f"unknown tags {unknown[:TOP]}")
    if len(marks) < 2 or marks[0][0] != TAG_CAL_A or marks[1][0] != TAG_CAL_B:
        anomalies.append("calibration pair is not the first two marks")
        calib = None
    else:
        calib = marks[1][1] - marks[0][1]
    tasks: dict[str, dict] = {}
    gaps = 0
    largest_gap = None
    open_task = None
    prev_end = marks[1][1] if calib is not None else None
    prev_label = "launch"
    c = calib or 0
    for tag, ts in marks[2:]:
        name, kind = tag_of[tag]
        if kind == "start":
            if open_task is not None and open_task[0] in no_end:
                open_task, prev_end = None, None
            if open_task is not None:
                anomalies.append(f"{name} started while {open_task[0]} was open")
            if prev_end is not None:
                g = ts - prev_end - c
                gaps += g
                if largest_gap is None or g > largest_gap["corrected"]:
                    largest_gap = {"after": prev_label, "before": name, "corrected": g}
            open_task = (name, ts)
            entry = tasks.setdefault(name, {"runs": 0, "raw": 0, "corrected": 0})
            entry["runs"] += 1
        elif kind == "end" and tag not in (TAG_LAUNCH_END,):
            if open_task is None or open_task[0] != name:
                anomalies.append(f"end of {name} without its start")
                continue
            raw = ts - open_task[1]
            tasks[name]["raw"] += raw
            tasks[name]["corrected"] += raw - c
            open_task = None
            prev_end, prev_label = ts, name
        elif tag == TAG_LAUNCH_END:
            prev_end, prev_label = ts, "launch"
    if open_task is not None and open_task[0] not in no_end:
        anomalies.append(f"{open_task[0]} has no end mark")
    if any(v["corrected"] < 0 for v in tasks.values()):
        anomalies.append("negative corrected interval: mark cost not constant")
    task_total = sum(v["corrected"] for v in tasks.values())
    return {"calibration": calib, "tasks": tasks, "gaps_corrected": gaps, "largest_gap": largest_gap,
            "task_share": round(task_total / total, 3) if total else None, "anomalies": anomalies}


# --- exec ------------------------------------------------------------------

def _user(fn: str | None) -> bool:
    return fn is not None and not fn.startswith(RUNTIME_PREFIXES)


def _user_window(pt, pcmap: PcMap) -> tuple[int, int] | None:
    """First issue to last execution of non-runtime code on one PE."""
    cycles = ([e.cycle for e in pt.execs if _user(pcmap(e.pc))]
              + [i.cycle for i in pt.issues if _user(pcmap(i.pc))])
    return (min(cycles), max(cycles)) if cycles else None


def _exec_pe(pt, pcmap: PcMap, hw_tasks: dict, *, elf_funcs: set[str] | None = None,
             task_filter: set[str] | None = None) -> dict | None:
    window = _user_window(pt, pcmap)
    if window is None:
        return None
    lo, hi = window
    pe_execs = [e for e in pt.execs if lo <= e.cycle <= hi]
    pe_issues = [i for i in pt.issues if lo <= i.cycle <= hi]
    pe_idle = {c for c in pt.idle if lo <= c <= hi}
    pe_window = hi - lo + 1

    identifiable = set(hw_tasks.values()) | (elf_funcs or set())
    scoped = bool(task_filter) and task_filter <= identifiable
    if scoped:
        def _matches(rec) -> bool:
            return pcmap(rec.pc) in task_filter or hw_tasks.get(int(rec.task[1:])) in task_filter
        execs = [e for e in pe_execs if _matches(e)]
        issues = [i for i in pe_issues if _matches(i)]
    else:
        execs = pe_execs
        issues = pe_issues

    busy = {e.cycle for e in execs}
    elements = Counter(e.instr for e in execs)
    mix_issued = Counter(op_class(i.op) for i in issues)
    mix_elements = Counter(op_class(e.op) for e in execs)
    units = Counter(e.unit for e in execs if e.unit)
    flags = Counter(ch for e in execs if e.flags for ch in e.flags if ch != " ")
    per_fn: dict[str, Counter] = defaultdict(Counter)
    for i in issues:
        per_fn[pcmap(i.pc) or "?"]["issued"] += 1
    fn_cycles: dict[str, set] = defaultdict(set)
    for e in execs:
        fn = pcmap(e.pc) or "?"
        per_fn[fn]["elements"] += 1
        fn_cycles[fn].add(e.cycle)
    for fn, cyc in fn_cycles.items():
        per_fn[fn]["busy_cycles"] = len(cyc)
    tasks = Counter()
    for e in execs:
        num = int(e.task[1:])
        tasks[hw_tasks.get(num, e.task)] += 1
    vector_issued = [i for i in issues if i.vector]
    vector_elements = sum(elements[i.instr] for i in vector_issued)

    by_cycle = sorted(pe_execs, key=lambda e: e.cycle)
    cyc_list = [e.cycle for e in by_cycle]

    def neighbour(c, before):
        k = bisect.bisect_left(cyc_list, c) - 1 if before else bisect.bisect_right(cyc_list, c)
        if 0 <= k < len(by_cycle):
            rec = by_cycle[k]
            return pcmap(rec.pc) or hw_tasks.get(int(rec.task[1:]), rec.task)
        return None

    all_runs = [{"cycles": [a, b], "length": b - a + 1, "after": neighbour(a, True),
                 "before": neighbour(b, False)}
                for a, b in sorted(idle_runs(sorted(pe_idle), lo, hi), key=lambda r: r[0] - r[1])]
    if scoped:
        scoped_cycles = [e.cycle for e in execs] + [i.cycle for i in issues]
        task_span = [min(scoped_cycles), max(scoped_cycles)] if scoped_cycles else None
        adj_runs = [r for r in all_runs if r["before"] in task_filter or r["after"] in task_filter][:TOP]
        return {
            "attribution": "task",
            "scoped_tasks": sorted(task_filter),
            "window": [lo, hi], "pe_window_cycles": pe_window, "pe_idle_cycles": len(pe_idle),
            "task_span": task_span,
            "task_span_cycles": (task_span[1] - task_span[0] + 1) if task_span else 0,
            "busy_cycles": len(busy),
            "issued_instructions": len({i.instr for i in issues}),
            "executed_elements": len(execs),
            "mix_issued": dict(mix_issued.most_common()), "mix_elements": dict(mix_elements.most_common()),
            "vector_instructions": len(vector_issued), "vector_elements": vector_elements,
            "dsd_setup_instructions": mix_issued.get("dsd_setup", 0),
            "simd_units": dict(sorted(units.items())), "fp_flags": dict(sorted(flags.items())),
            "functions": {fn: dict(v) for fn, v in sorted(per_fn.items(), key=lambda kv: -kv[1]["busy_cycles"])},
            "tasks_by_elements": dict(tasks.most_common()),
            "longest_idle_runs": adj_runs,
        }
    return {
        "attribution": "pe",
        "window": [lo, hi], "window_cycles": pe_window, "busy_cycles": len(busy), "idle_cycles": len(pe_idle),
        "untraced_cycles": pe_window - len(busy | pe_idle),
        "issued_instructions": len({i.instr for i in issues}),
        "executed_elements": len(execs),
        "mix_issued": dict(mix_issued.most_common()), "mix_elements": dict(mix_elements.most_common()),
        "vector_instructions": len(vector_issued), "vector_elements": vector_elements,
        "dsd_setup_instructions": mix_issued.get("dsd_setup", 0),
        "simd_units": dict(sorted(units.items())), "fp_flags": dict(sorted(flags.items())),
        "functions": {fn: dict(v) for fn, v in sorted(per_fn.items(), key=lambda kv: -kv[1]["busy_cycles"])},
        "tasks_by_elements": dict(tasks.most_common()),
        "longest_idle_runs": all_runs[:TOP],
    }


def _exec_analysis(trace: Trace, scope: _Scope, program: Program, elfs: dict, offsets, evidence: str) -> dict:
    per_pe = {}
    missing = []
    fallbacks = []
    for pe in scope.pes:
        phys = (pe[0] + offsets[0], pe[1] + offsets[1])
        pt = trace.pes.get(phys)
        if pe not in elfs or pt is None:
            missing.append(pe)
            continue
        elf = elfs[pe]
        elf_funcs = {s.name for s in elf.functions()}
        want_tasks = set(scope.tasks[pe]) if scope.attribution == "task" and scope.tasks.get(pe) else None
        info = _exec_pe(pt, PcMap(elf), program.file_at(pe).hw_tasks, elf_funcs=elf_funcs,
                        task_filter=want_tasks)
        if info is None:
            missing.append(pe)
        else:
            if want_tasks and info["attribution"] != "task":
                unmatched = sorted(want_tasks - (set(program.file_at(pe).hw_tasks.values()) | elf_funcs))
                fallbacks.append((pe, unmatched))
            per_pe[pe] = info
    findings = []
    rank_key = lambda p: -(per_pe[p]["busy_cycles"] if per_pe[p]["attribution"] == "task"
                           else per_pe[p]["window_cycles"])
    for pe in sorted(per_pe, key=rank_key)[:TOP]:
        v = per_pe[pe]
        fns = list(v["functions"].items())
        scoped_tasks = scope.tasks.get(pe) or []
        shown_fns = list(fns[:TOP])
        if scoped_tasks:
            shown_names = {f for f, _ in shown_fns}
            for f, s in fns[TOP:]:
                if f in scoped_tasks and f not in shown_names:
                    shown_fns.append((f, s))
                    shown_names.add(f)
        if v["attribution"] == "task":
            observed = {k: v[k] for k in ("busy_cycles", "task_span_cycles", "pe_window_cycles",
                                          "pe_idle_cycles", "issued_instructions", "executed_elements",
                                          "mix_issued", "vector_instructions", "vector_elements",
                                          "dsd_setup_instructions", "simd_units", "fp_flags")}
            observed["region_tasks"] = v["scoped_tasks"]
            observed["functions"] = [{"name": f, **s} for f, s in shown_fns]
            observed["longest_idle_runs"] = v["longest_idle_runs"][:3]
            label = ", ".join(v["scoped_tasks"])
            if v["issued_instructions"] == 0 and v["executed_elements"] == 0:
                inferred = (f"0 issued instructions and 0 executed elements attributed to {label} "
                            f"within this PE's {v['pe_window_cycles']}-cycle user-task window")
            else:
                inferred = (f"{label} occupied {v['busy_cycles']} busy cycles "
                            f"({v['issued_instructions']} issued, {v['executed_elements']} elements, "
                            f"{v['vector_elements']} vector elements) within this PE's "
                            f"{v['pe_window_cycles']}-cycle user-task window "
                            f"(PE-wide explicit IDLE is {v['pe_idle_cycles']} cycles; IDLE is not task-attributed)")
            longest = v["longest_idle_runs"][0] if v["longest_idle_runs"] else None
            probe = (f"wait:task:{v['scoped_tasks'][0]} to check whether the {longest['length']}-cycle idle run "
                     f"adjacent to {label} ends at an arrival"
                     if longest and longest["length"] > 1 and len(v["scoped_tasks"]) == 1
                     else f"time:{_pe_name(pe)} for per-task intervals")
            findings.append({"region": _pe_name(pe), "attribution": "task",
                             "observed": observed, "inferred": inferred,
                             "evidence": [f"{evidence} (P{pe[0] + offsets[0]}.{pe[1] + offsets[1]})"],
                             "next_probe": probe})
        else:
            user = [(f, s) for f, s in fns if _user(f)]
            observed = {k: v[k] for k in ("window_cycles", "busy_cycles", "idle_cycles", "untraced_cycles",
                                          "issued_instructions", "executed_elements", "mix_issued",
                                          "vector_instructions", "vector_elements", "dsd_setup_instructions",
                                          "simd_units", "fp_flags")}
            observed["functions"] = [{"name": f, **s} for f, s in shown_fns]
            observed["longest_idle_runs"] = v["longest_idle_runs"][:3]
            if scoped_tasks:
                observed["region_tasks"] = scoped_tasks
            idle_share = v["idle_cycles"] / v["window_cycles"]
            inferred = (f"{round(100 * idle_share)}% of this PE's user-task window is explicit IDLE")
            if user:
                inferred += f"; {user[0][0]} occupies the most busy cycles ({user[0][1].get('busy_cycles', 0)})"
            if v["untraced_cycles"]:
                inferred += f"; {v['untraced_cycles']} window cycles have no execute record (unknown, not idle)"
            longest = v["longest_idle_runs"][0] if v["longest_idle_runs"] else None
            probe = (f"wait:{_pe_name(pe)} to check whether the {longest['length']}-cycle idle run before "
                     f"{longest['before']} ends at an arrival" if longest and longest["length"] > 1
                     else f"time:{_pe_name(pe)} for per-task intervals")
            findings.append({"region": _pe_name(pe), "attribution": "pe",
                             "observed": observed, "inferred": inferred,
                             "evidence": [f"{evidence} (P{pe[0] + offsets[0]}.{pe[1] + offsets[1]})"],
                             "next_probe": probe})
    uncertainty = [
        "window = first issue to last execution of non-runtime code on each PE (launch function "
        "inlined into the runtime is excluded)",
        "memory instructions do not establish bytes moved; instruction classes come from mnemonics",
    ]
    if fallbacks:
        for pe, unmatched in fallbacks[:TOP]:
            uncertainty.append(f"task(s) {unmatched} on {_pe_name(pe)} had no ELF symbol or hardware "
                               "task-ID binding; exec metrics stayed at PE level")
    if missing:
        uncertainty.append(f"no user-code trace for {len(missing)} scoped PE(s): {[list(p) for p in missing[:TOP]]}")
    out = {"findings": findings, "uncertainty": uncertainty,
           "coverage": {"pes_analyzed": len(per_pe), "pes_without_trace": len(missing)},
           "_detail": {f"{x},{y}": v for (x, y), v in per_pe.items()}}
    if scope.attribution == "task" and findings and all(f["attribution"] == "pe" for f in findings):
        out["attribution"] = "pe"
    return out


# --- wait ------------------------------------------------------------------

def _wait_streams(scope: _Scope, program: Program) -> dict:
    names = set(scope.streams)
    if not names:
        for pe in scope.pes:
            code = program.file_at(pe)
            tasks = set(scope.tasks.get(pe) or [])
            for s, dirs in code.colors.items():
                if "in" not in dirs:
                    continue
                if tasks and not any(s in code.streams_for_task(t) for t in tasks):
                    continue
                names.add(s)
    out = {}
    for s in sorted(names):
        senders = [pe for pe, f in program.pe_files.items() if "out" in program.files[f].colors.get(s, {})]
        receivers = [pe for pe, f in program.pe_files.items() if "in" in program.files[f].colors.get(s, {})]
        colors = {pe: program.file_at(pe).colors[s] for pe in senders + receivers}
        out[s] = {"senders": sorted(senders, key=lambda p: (p[1], p[0])),
                  "receivers": sorted(receivers, key=lambda p: (p[1], p[0])), "colors": colors}
    return out


def _wait_analysis(trace: Trace, scope: _Scope, program: Program, elfs: dict, offsets, streams: dict,
                   evidence: str) -> dict:
    def phys(pe):
        return pe[0] + offsets[0], pe[1] + offsets[1]

    relevant_pes = {p for s in streams.values() for p in s["senders"] + s["receivers"]} | set(scope.pes)
    windows = {}
    for pe in relevant_pes:
        pt = trace.pes.get(phys(pe))
        if pt is None or pe not in elfs:
            continue
        window = _user_window(pt, PcMap(elfs[pe]))
        if window:
            windows[pe] = window
    missing_windows = sorted((pe for pe in relevant_pes if pe not in windows), key=lambda p: (p[1], p[0]))
    kernel_colors = {c for f in program.files.values() for c in f.all_colors.values()}
    findings = []
    detail = {}
    shared_notes: list[str] = []
    seen_shared: set[tuple[tuple[int, int], int, str]] = set()
    for s, info in streams.items():
        injected: dict[str, tuple[int, tuple]] = {}
        shared_out_all: set[str] = set()
        for pe in info["senders"]:
            color = info["colors"][pe]["out"]
            shared_out = sorted(other for other, dirs in program.file_at(pe).colors.items()
                                if other != s and dirs.get("out") == color)
            if shared_out:
                shared_out_all.update(shared_out)
                key = (pe, color, "out")
                if key not in seen_shared:
                    seen_shared.add(key)
                    shared_notes.append(f"color C{color} on sender {_pe_name(pe)} is shared by streams "
                                        f"{sorted([s, *shared_out])}: injections on C{color} aggregate all of them")
            for cyc, c, link, ctrl, ident in trace.pes[phys(pe)].landings:
                if c == color and link == "R" and ctrl == 0 and ident:
                    injected.setdefault(ident, (cyc, pe))
        per_recv = {}
        for pe in info["receivers"]:
            color = info["colors"][pe]["in"]
            pt = trace.pes[phys(pe)]
            shared_in = sorted(other for other, dirs in program.file_at(pe).colors.items()
                               if other != s and dirs.get("in") == color)
            if shared_in:
                key = (pe, color, "in")
                if key not in seen_shared:
                    seen_shared.add(key)
                    shared_notes.append(f"color C{color} on receiver {_pe_name(pe)} is shared by streams "
                                        f"{sorted([s, *shared_in])}: landings and wait counts aggregate all of them")
            arrivals = sorted((cyc, ident) for cyc, c, link, ctrl, ident in pt.landings
                              if c == color and link != "R" and ctrl == 0)
            transit = [cyc - injected[ident][0] for cyc, ident in arrivals if ident in injected]
            lo, hi = windows.get(pe, (None, None))
            arrival_cycles = [a for a, _ in arrivals]
            if lo is not None:
                runs = idle_runs(pt.idle, lo, hi)
                near = []
                for a, b in runs:
                    if b - a + 1 < 2:
                        continue
                    k = bisect.bisect_right(arrival_cycles, b + 1) - 1
                    if k >= 0 and b + 1 - arrival_cycles[k] <= NEAR_ARRIVAL and arrival_cycles[k] >= a - NEAR_ARRIVAL:
                        near.append((a, b))
                n_idle_runs: int | None = sum(1 for a, b in runs if b - a + 1 >= 2)
                n_idle_cycles: int | None = sum(b - a + 1 for a, b in runs)
                n_near_runs: int | None = len(near)
                n_near_cycles: int | None = sum(b - a + 1 for a, b in near)
                longest_near = max(((a, b) for a, b in near), key=lambda r: r[1] - r[0], default=None)
            else:
                n_idle_runs = n_idle_cycles = n_near_runs = n_near_cycles = None
                longest_near = None
            switches = [r for r in pt.router if r[1] == color and r[3] == "advance"]
            other = sum(1 for cyc, c, link, ctrl, ident in pt.landings
                        if c not in kernel_colors and (lo is None or lo <= cyc <= hi))
            shared_streams = sorted(set(shared_in) | shared_out_all)
            per_recv[pe] = {
                "color": color, "arrivals": len(arrivals),
                "first_arrival": arrival_cycles[0] if arrivals else None,
                "last_arrival": arrival_cycles[-1] if arrivals else None,
                "matched_injections": len(transit),
                "transit_cycles": {"min": min(transit), "median": median(transit), "max": max(transit)}
                if transit else None,
                "user_window": [lo, hi] if lo is not None else None,
                "idle_runs": n_idle_runs,
                "idle_cycles": n_idle_cycles,
                "idle_runs_ending_near_arrival": n_near_runs,
                "idle_cycles_ending_near_arrival": n_near_cycles,
                "longest_near_arrival": longest_near,
                "switch_advances": len(switches),
                "non_kernel_color_landings_in_window": other,
                "shared_color_streams": shared_streams,
            }
        sender_view = {}
        for pe in info["senders"]:
            cycles = sorted(cyc for cyc, p in injected.values() if p == pe)
            lo, _hi = windows.get(pe, (None, None))
            sender_view[pe] = {"injected": len(cycles), "first_injection": cycles[0] if cycles else None,
                               "last_injection": cycles[-1] if cycles else None,
                               "first_injection_after_window_start": cycles[0] - lo if cycles and lo is not None
                               else None}
        detail[s] = {"receivers": {f"{x},{y}": v for (x, y), v in per_recv.items()},
                     "senders": {f"{x},{y}": v for (x, y), v in sender_view.items()}}
        for pe, v in sorted(per_recv.items(),
                            key=lambda kv: -(kv[1]["idle_cycles_ending_near_arrival"]
                                             if kv[1]["idle_cycles_ending_near_arrival"] is not None else -1)):
            if pe not in scope.pes and not scope.target.startswith("stream:"):
                continue
            observed = {"stream": s, **{k: v[k] for k in ("color", "arrivals", "first_arrival", "last_arrival",
                                                         "matched_injections", "transit_cycles", "user_window",
                                                         "idle_runs", "idle_cycles", "idle_runs_ending_near_arrival",
                                                         "idle_cycles_ending_near_arrival", "switch_advances",
                                                         "non_kernel_color_landings_in_window")},
                        "senders": [{"pe": list(p), **sv} for p, sv in sender_view.items()][:TOP]}
            if v["shared_color_streams"]:
                observed["shared_color_streams"] = v["shared_color_streams"]
            if v["arrivals"] == 0:
                inferred = "no data wavelet of this stream landed at the receiver within the trace"
                if v["user_window"] is None:
                    inferred += "; receiver user-code window unavailable"
            elif v["user_window"] is None:
                inferred = ("receiver user-code window unavailable (missing ELF or no user-code trace): "
                            "wait correlation cannot be evaluated")
            elif v["idle_runs_ending_near_arrival"]:
                inferred = (f"{v['idle_runs_ending_near_arrival']} of {v['idle_runs']} idle runs end within "
                            f"{NEAR_ARRIVAL} cycles after an arrival on {s}: consistent with waiting on this "
                            "stream; this does not establish congestion or its cause")
            else:
                inferred = "no idle run ends near an arrival on this stream: no support for a wait on it"
            if v["shared_color_streams"]:
                inferred += f" (color C{v['color']} shared with {', '.join(v['shared_color_streams'])})"
            findings.append({
                "region": f"stream:{s}@{_pe_name(pe)}", "attribution": "pe",
                "observed": observed, "inferred": inferred,
                "evidence": [f"{evidence} landing C{v['color']} at P{phys(pe)[0]}.{phys(pe)[1]}"],
                "next_probe": (f"move the send of {s} earlier on its producer and rerun wait:stream:{s}; "
                               "earlier arrivals with unchanged transit point to late production, "
                               "unchanged arrivals point to transport"),
            })
    findings.sort(key=lambda f: -(f["observed"]["idle_cycles_ending_near_arrival"]
                                  if f["observed"]["idle_cycles_ending_near_arrival"] is not None else -1))
    uncertainty = [
        f"an idle run 'ends near' an arrival if the arrival lands at most {NEAR_ARRIVAL} cycles before it ends",
        "transit = receiver landing - sender ramp landing of the same wavelet ident",
        "landings on non-kernel colors (memcpy) are counted separately, not as kernel traffic",
    ]
    uncertainty.extend(shared_notes[:TOP])
    if missing_windows:
        uncertainty.append(f"no user-code window for {len(missing_windows)} PE(s): "
                           f"{[list(p) for p in missing_windows[:TOP]]}")
    if not streams:
        uncertainty.append("no incoming emitted stream in scope")
    return {"findings": findings, "uncertainty": uncertainty,
            "coverage": {"streams": len(streams), "pes_analyzed": len(windows),
                         "pes_without_trace": len(missing_windows)}, "_detail": detail}
