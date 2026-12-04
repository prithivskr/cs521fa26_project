#!/usr/bin/env python3
"""UNVERIFIED: measure baseline FFT copies as WSE-3 DSD moves.

SpaDA's current slice-assignment backend does not lower RangeExpression slices.  The
probe still constructs the requested slice IR and records that traceback, then uses
the SDK-style mem1d DSD spelling as a local CSL post-processing fallback.  Arithmetic
lines from SpaDA's baseline output are never rewritten.
"""
from __future__ import annotations

import copy
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import spada_bridge as bridge  # noqa: E402
from spada.syntax.spatial_ir import irnodes as ir  # noqa: E402

FAMILIES = {
    "fft1d-4": (1, 1, "fft1d_4"),
    "fft1d-8": (1, 1, "fft1d_8"),
    "fft2d": (4, 1, "fft2d"),
    "fft1d-8-batch": (16, 8, "fft1d_batch_8"),
    "fft2d-batch": (4, 32, "fft2d_batch"),
}

_SCALAR_COPY = re.compile(r"^(?P<indent>\s*)(?P<dst>[A-Za-z_]\w*)\[(?P<di>\d+)\] = (?P<src>[A-Za-z_]\w*)\[(?P<si>\d+)\];\s*$")


def _constant_index(index):
    return (isinstance(index, ir.Expression)
            and isinstance(index.value, ir.ConstantLiteral)
            and type(index.value.value) is int)


def _copy_run(statements, start):
    """Return (length, dst, d, src, s), or None, for a maximal eligible run."""
    first = statements[start]
    if not (isinstance(first, ir.AssignmentStatement)
            and isinstance(first.destination, ir.ArraySlice)
            and isinstance(first.source, ir.Expression)
            and isinstance(first.source.value, ir.ArraySlice)):
        return None
    dst, src = first.destination, first.source.value
    if (len(dst.indices) != 1 or len(src.indices) != 1
            or not _constant_index(dst.indices[0])
            or not _constant_index(src.indices[0])):
        return None
    d = dst.indices[0].value.value
    s = src.indices[0].value.value
    end = start + 1
    while end < len(statements):
        stmt = statements[end]
        if not (isinstance(stmt, ir.AssignmentStatement)
                and isinstance(stmt.destination, ir.ArraySlice)
                and isinstance(stmt.source, ir.Expression)
                and isinstance(stmt.source.value, ir.ArraySlice)):
            break
        next_dst, next_src = stmt.destination, stmt.source.value
        if (len(next_dst.indices) != 1 or len(next_src.indices) != 1
                or not _constant_index(next_dst.indices[0])
                or not _constant_index(next_src.indices[0])
                or next_dst.array.name != dst.array.name
                or next_src.array.name != src.array.name
                or next_dst.indices[0].value.value != d + end - start
                or next_src.indices[0].value.value != s + end - start):
            break
        end += 1
    length = end - start
    if length < 2 or not (d + length <= s or s + length <= d):
        return None
    return length, dst.array.name, d, src.array.name, s


def slice_rewrite(kernel):
    """Rewrite eligible scalar copy runs to the requested RangeExpression slices."""
    kernel = copy.deepcopy(kernel)
    runs = []
    for block in kernel.walk():
        if not isinstance(block, ir.ComputeBlock):
            continue
        old = block.statements
        new = []
        pos = 0
        while pos < len(old):
            run = _copy_run(old, pos)
            if run is None:
                new.append(old[pos])
                pos += 1
                continue
            length, dst_name, d, src_name, s = run
            dst = old[pos].destination
            src = old[pos].source.value
            new.append(ir.AssignmentStatement(
                ir.ArraySlice(dst.array, [ir.RangeExpression.from_args(d, d + length)]),
                ir.Expression(ir.ArraySlice(src.array, [ir.RangeExpression.from_args(s, s + length)]))))
            runs.append({"dst": dst_name, "d": d, "src": src_name, "s": s, "length": length})
            pos += length
        block.statements = new
    return kernel, runs


def map_rewrite(kernel):
    """Try SpaDA's map form as the first DSD fallback."""
    kernel = copy.deepcopy(kernel)
    for block in kernel.walk():
        if not isinstance(block, ir.ComputeBlock):
            continue
        old, new, pos = block.statements, [], 0
        while pos < len(old):
            run = _copy_run(old, pos)
            if run is None:
                new.append(old[pos]); pos += 1; continue
            length, _, d, _, s = run
            first = old[pos]
            dst_array, src_array = first.destination.array, first.source.value.array
            ident = ir.Identifier("copy_i", 0)
            variable = ir.TypedIdentifier(ir.ScalarType.i32, ident)
            def index(array, base):
                return ir.ArraySlice(array, [ir.Expression(ir.BinaryOperator(
                    ir.Expression(ir.ConstantLiteral(base, ir.ScalarType.i32)), "+",
                    ir.Expression(ident)))])
            body = ir.AssignmentStatement(index(dst_array, d), ir.Expression(index(src_array, s)))
            new.append(ir.MapStatement([variable], [ir.RangeExpression.from_args(0, length)], [body]))
            pos += length
        block.statements = new
    return kernel


def _runs_from_lines(lines):
    result = []
    pos = 0
    while pos < len(lines):
        match = _SCALAR_COPY.match(lines[pos])
        if not match:
            pos += 1
            continue
        dst, src = match.group("dst"), match.group("src")
        d, s = int(match.group("di")), int(match.group("si"))
        end = pos + 1
        while end < len(lines):
            nxt = _SCALAR_COPY.match(lines[end])
            if (not nxt or nxt.group("dst") != dst or nxt.group("src") != src
                    or int(nxt.group("di")) != d + end - pos
                    or int(nxt.group("si")) != s + end - pos):
                break
            end += 1
        length = end - pos
        if length >= 2 and (d + length <= s or s + length <= d):
            result.append((pos, end, dst, d, src, s, length))
        pos = max(end, pos + 1)
    return result


def patch_csl(files, expected_runs):
    """Replace eligible scalar runs with SDK-style mem1d @fmovs DSD copies."""
    patched = []
    total = 0
    per_code = {}
    scalar_before = scalar_after = 0
    expected = {(r["dst"], r["d"], r["src"], r["s"], r["length"]) for r in expected_runs}
    for file in files:
        if not file.filename.startswith("code_"):
            patched.append(file)
            continue
        lines = file.code.splitlines()
        occurrences = _runs_from_lines(lines)
        declarations, replacements = [], {}
        code_total = 0
        for pos, end, dst, d, src, s, length in occurrences:
            key = (dst, d, src, s, length)
            if key not in expected:
                continue
            scalar_before += length
            serial = total
            dst_dsd, src_dsd = f"dsdcopy_{serial}_dst", f"dsdcopy_{serial}_src"
            declarations.extend([
                f"const {dst_dsd} = @get_dsd(mem1d_dsd, .{{ .tensor_access = |i|{{{length}}} -> {dst}[i + {d}] }});",
                f"const {src_dsd} = @get_dsd(mem1d_dsd, .{{ .tensor_access = |i|{{{length}}} -> {src}[i + {s}] }});",
            ])
            replacements[pos] = (lines[pos].split(lines[pos].lstrip(), 1)[0]
                                 + f"@fmovs({dst_dsd}, {src_dsd});")
            for skipped in range(pos + 1, end):
                replacements[skipped] = None
            total += 1
            code_total += 1
        if declarations:
            marker = next((i for i, line in enumerate(lines) if line.strip() == "// DSDs"), None)
            if marker is None:
                raise AssertionError(f"{file.filename}: missing // DSDs marker")
            lines[marker + 1:marker + 1] = declarations
            shift = len(declarations)
            replacements = {k + shift: v for k, v in replacements.items()}
        out = [v for i, line in enumerate(lines) if (v := replacements.get(i, line)) is not None]
        scalar_after += sum(1 for line in out if _SCALAR_COPY.match(line))
        per_code[file.filename] = code_total
        patched.append(type(file)(file.filename, "\n".join(out) + "\n"))
    if total == 0:
        raise AssertionError("no scalar copy run matched expected IR runs")
    if scalar_after >= scalar_before:
        raise AssertionError(f"scalar copy stores were not reduced: {scalar_before} -> {scalar_after}")
    return patched, total, per_code, scalar_before, scalar_after


def lower_files(kernel, benchmarking=True):
    os.environ["WSE_ARCH"] = "wse3"
    return bridge.lower(kernel, disable_benchmarking=not benchmarking)


def write_files(files, output):
    output.mkdir(parents=True, exist_ok=True)
    for file in files:
        path = Path(file.filename)
        if path.name != file.filename or path.is_absolute():
            raise ValueError(f"unsafe backend filename: {file.filename}")
        (output / path).write_text(file.code)


def run_one(family, output, width, height, launch, seed=7):
    shutil.copy2(ROOT / "benchmarks" / "run_fft.py", output / "run_fft.py")
    subprocess.run([
        "cslc", "--arch=wse3", "layout.csl", f"--fabric-dims={width + 7},{height + 2}",
        "--fabric-offsets=4,1", "--memcpy", "--channels=1", "-o", "out",
    ], cwd=output, check=True)
    subprocess.run([
        "cs_python", "run_fft.py", "--name", "out", "--kernel", launch,
        "--family", family, "--seed", str(seed), "--result", "result.json",
    ], cwd=output, check=True)
    return json.loads((output / "result.json").read_text())

def summarize_run(run, bits_equal_fused):
    packed = b"".join(int(word).to_bytes(4, "little", signed=False)
                      for word in run["output_x_bits"])
    return {
        "kernel": run["kernel"], "family": run["family"], "variant": run["variant"],
        "grid": run["grid"], "pes": run["pes"], "fft_length": run["fft_length"], "seed": run["seed"],
        "correct": run["correct"], "max_abs_err": run["max_abs_err"],
        "min_pe_cycles": run["min_pe_cycles"], "max_pe_cycles": run["max_pe_cycles"],
        "mean_pe_cycles": run["mean_pe_cycles"],
        "output_bits_sha256": hashlib.sha256(packed).hexdigest(),
        "bits_equal_fused": bits_equal_fused,
    }


def main():
    os.environ["WSE_ARCH"] = "wse3"
    generated = ROOT / "generated-spada"
    all_results = {"unverified": True, "method": "sdk_style_mem1d_fmovs_postprocess", "families": {}}
    for family, (width, height, prefix) in FAMILIES.items():
        baseline_json = generated / f"{family}-baseline.json"
        original = bridge.decode(json.loads(baseline_json.read_text()))
        sliced, runs = slice_rewrite(original)
        direct_error = None
        try:
            lower_files(sliced)
        except Exception:
            direct_error = traceback.format_exc()
            print(f"[{family}] direct RangeExpression slice lowering failed:")
            print(direct_error, end="")
        map_error = None
        try:
            lower_files(map_rewrite(original))
        except Exception:
            map_error = traceback.format_exc()
            print(f"[{family}] Map DSD fallback failed:")
            print(map_error, end="")
        baseline_files = lower_files(original)
        patched_files, fmovs, fmovs_per_code, scalar_before, scalar_after = patch_csl(baseline_files, runs)
        output = generated / f"{family}-dsdcopy-perf-wse3"
        if output.exists():
            shutil.rmtree(output)
        write_files(patched_files, output)
        result = run_one(family, output, width, height, f"{prefix}_baseline", seed=7)
        fused = json.loads((generated / f"{family}-fused-perf-wse3" / "result.json").read_text())
        if result["output_x_bits"] != fused["output_x_bits"]:
            raise AssertionError(f"{family}: DSD-copy output bits differ from fused")
        if not result["correct"]:
            raise AssertionError(f"{family}: numpy check failed")
        code_text = "\n".join(p.read_text() for p in output.glob("code_*.csl"))
        dsd_copy_lines = [line for line in code_text.splitlines()
                          if "dsdcopy_" in line and "@fmovs(" in line]
        if sum(fmovs_per_code.values()) != fmovs or len(dsd_copy_lines) != fmovs:
            raise AssertionError(f"{family}: @fmovs count mismatch")
        if any(count <= 0 for count in fmovs_per_code.values()):
            raise AssertionError(f"{family}: a PE has no @fmovs DSD copy")
        rerun = None
        if family == "fft1d-8":
            rerun = run_one(family, output, width, height, f"{prefix}_baseline", seed=7)
            if rerun["output_x_bits"] != result["output_x_bits"]:
                raise AssertionError("fft1d-8 DSD-copy rerun is not bit deterministic")
        code_counts = list(fmovs_per_code.values())
        if len(code_counts) == width * height:
            fmovs_per_pe = code_counts
        elif (width * height) % len(code_counts) == 0:
            fmovs_per_pe = [count for count in code_counts
                            for _ in range((width * height) // len(code_counts))]
        else:
            raise AssertionError(f"{family}: cannot map code files to PE fmov counts")
        baseline_result = json.loads((generated / f"{family}-baseline-perf-wse3" / "result.json").read_text())
        baseline_bits_equal = baseline_result["output_x_bits"] == fused["output_x_bits"]
        dsd_delta_max = result["max_pe_cycles"] - baseline_result["max_pe_cycles"]
        dsd_delta_mean = result["mean_pe_cycles"] - baseline_result["mean_pe_cycles"]
        copied_words_per_pe = scalar_before / len(code_counts)
        all_results["families"][family] = {
            "pes": width * height, "grid": [width, height], "copy_lengths": sorted({r["length"] for r in runs}),
            "copy_runs_per_ir": len(runs), "fmovs_total": fmovs,
            "fmovs_per_pe": fmovs_per_pe, "fmovs_per_code": fmovs_per_code,
            "scalar_copy_stores_before": scalar_before, "scalar_copy_stores_after": scalar_after,
            "dsd_cycle_delta_max": dsd_delta_max, "dsd_cycle_delta_mean": dsd_delta_mean,
            "copied_words_per_pe_mean": copied_words_per_pe,
            "cycles_per_copied_element_mean": dsd_delta_mean / copied_words_per_pe,
            "correct": result["correct"], "bits_equal_fused": True,
            "baseline": summarize_run(baseline_result, baseline_bits_equal),
            "baseline_dsd_copies": summarize_run(result, True),
            "fused": summarize_run(fused, True),
            "slice_lowering_traceback": direct_error, "map_lowering_traceback": map_error,
            "determinism_rerun": rerun is not None,
            "determinism_bits_equal": None if rerun is None else rerun["output_x_bits"] == result["output_x_bits"],
        }
    (ROOT / "benchmarks" / "dsd_copy_results.json").write_text(json.dumps(all_results, indent=2) + "\n")
    print(f"wrote {ROOT / 'benchmarks' / 'dsd_copy_results.json'}")


if __name__ == "__main__":
    main()
