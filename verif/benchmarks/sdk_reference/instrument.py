#!/usr/bin/env python3
"""Add per-PE TSC timestamps to a *copy* of the Cerebras SDK fft-1d-2d example.

The timing mirrors the generated SpaDA kernels (e.g.
generated-spada/fft1d-8-baseline-perf-wse3/code_0_0.csl):

  * `const timestamp = @import_module("<time>");`
  * `var __benchmark_start: [3]u16; var __benchmark_stop: [3]u16;` exported
    through `[*]u16` pointers as "__benchmark_start" / "__benchmark_stop";
  * start = `enable_tsc(); get_timestamp(&__benchmark_start)` first thing in
    the host-launched function, stop = `get_timestamp(&__benchmark_stop);
    disable_tsc()` right before control returns to memcpy (the SDK
    `@activate(EXIT)` whose task runs `unblock_cmd_stream`).

For the 2D kernel the launched `f_fft` runs twice (once on launch, once from
the `sync` task after the transpose), so start is taken only on the first
entry (`sync_cnt == 0`) and stop on the second (the `@activate(EXIT)` branch).

`--profile` additionally records tagged timestamps inside `fft.csl` (per
butterfly stage: start, after the twiddle loop, after the even/odd add/sub,
after the Xaux copy, end) for the cycle breakdown. Profile builds are never
used for the headline cycle counts.

`run.py` is copied to `run_timed.py` with three insertions (extra CLI flags,
timestamp reads before `runner.stop()`, a float64 numpy error + JSON dump
before the unchanged SDK `assert_allclose` check) and one append (record that
the SDK check passed). Every anchor must match exactly once.
"""
import argparse
from pathlib import Path

PROF_MARKS = 96  # tagged timestamps per PE (4 u16 words each)


def replace_once(text, old, new, what):
    count = text.count(old)
    if count != 1:
        raise SystemExit(f"{what}: anchor found {count} times, expected 1:\n{old}")
    return text.replace(old, new)


TIMESTAMP_VARS = """
// Benchmarking counters (same scheme as the generated SpaDA kernels)
var __benchmark_start: [3]u16;
var __benchmark_stop: [3]u16;
var ____benchmark_start_ptr: [*]u16 = &__benchmark_start;
var ____benchmark_stop_ptr: [*]u16 = &__benchmark_stop;
"""

TIMESTAMP_EXPORTS = """
  @export_symbol(____benchmark_start_ptr, "__benchmark_start");
  @export_symbol(____benchmark_stop_ptr, "__benchmark_stop");"""

PROF_UCODE_VARS = """var ____prof_marks_ptr: [*]u16 = &mod.__prof_marks;
"""

PROF_UCODE_EXPORTS = """
  @export_symbol(____prof_marks_ptr, "__prof_marks");"""

PROF_FFT_HEADER = f"""
// Profiling marks: [tag, ts0, ts1, ts2] per entry.
const __prof_time = @import_module("<time>");
const __PROF_MARKS: u16 = {PROF_MARKS};
var __prof_marks = @zeros([__PROF_MARKS*4]u16);
var __prof_n: u16 = 0;
var __prof_t = @zeros([3]u16);
fn mark(tag: u16) void {{
  if (__prof_n < __PROF_MARKS) {{
    __prof_time.get_timestamp(&__prof_t);
    __prof_marks[4*__prof_n] = tag;
    __prof_marks[4*__prof_n+1] = __prof_t[0];
    __prof_marks[4*__prof_n+2] = __prof_t[1];
    __prof_marks[4*__prof_n+3] = __prof_t[2];
    __prof_n += 1;
  }}
}}
"""

# Tags (decoded by run_timed.py / collect.py).
TAG_STAGE, TAG_TWIDDLE, TAG_ADDSUB, TAG_COPY, TAG_FFT_END = 1, 2, 3, 4, 5
TAG_ENTRY, TAG_CALIB, TAG_SYNC, TAG_STOP = 10, 11, 12, 13


def patch_fft(text):
    text = replace_once(text, "var Xaux = @zeros([N]tensor_type);\n",
                        "var Xaux = @zeros([N]tensor_type);\n" + PROF_FFT_HEADER, "fft.csl header")
    text = replace_once(text, "  while (subproblems > 1) {\n",
                        f"  while (subproblems > 1) {{\n    mark({TAG_STAGE});\n", "fft.csl stage")
    text = replace_once(text, "    /////////// APPLY EVEN/ODD ///////////\n",
                        f"    mark({TAG_TWIDDLE});\n    /////////// APPLY EVEN/ODD ///////////\n",
                        "fft.csl twiddle")
    text = replace_once(text, "    if (subproblems > 1) {\n",
                        f"    mark({TAG_ADDSUB});\n    if (subproblems > 1) {{\n", "fft.csl addsub")
    text = replace_once(text, "        // Fill Right part of the array\n",
                        f"        mark({TAG_COPY});\n        // Fill Right part of the array\n",
                        "fft.csl copy")
    text = replace_once(text, "  } // end while subproblems\n",
                        f"  }} // end while subproblems\n  mark({TAG_FFT_END});\n", "fft.csl end")
    return text


def patch_ucode_common(text, profile, what):
    text = replace_once(text, 'const sys_mod = @import_module( "<memcpy/memcpy>", memcpyParams);\n',
                        'const sys_mod = @import_module( "<memcpy/memcpy>", memcpyParams);\n'
                        'const timestamp = @import_module("<time>");\n', what + " import")
    vars_ = TIMESTAMP_VARS
    exports = TIMESTAMP_EXPORTS
    anchor_mod = '.tensor_type=tensor_type});\n'
    if profile:
        # The profile pointer refers to `mod`, so it goes after the import.
        text = replace_once(text, anchor_mod, anchor_mod + PROF_UCODE_VARS, what + " prof vars")
        exports += PROF_UCODE_EXPORTS
    text = replace_once(text, "var ptr_f_twiddle: [*]tensor_type = &f_twiddle;\n",
                        "var ptr_f_twiddle: [*]tensor_type = &f_twiddle;\n" + vars_, what + " vars")
    text = replace_once(text, '  @export_symbol(ptr_f_twiddle, "f_twiddle");',
                        '  @export_symbol(ptr_f_twiddle, "f_twiddle");' + exports, what + " exports")
    return text


def patch_ucode_1d(text, profile):
    text = patch_ucode_common(text, profile, "ucode_1d.csl")
    entry = f"  mod.mark({TAG_ENTRY});\n  mod.mark({TAG_CALIB});\n" if profile else ""
    stop = f"  mod.mark({TAG_STOP});\n" if profile else ""
    return replace_once(
        text,
        "fn f_fft() void {\n  mod.fft(&f_twiddle);\n  @activate(EXIT);\n}\n",
        "fn f_fft() void {\n"
        "  timestamp.enable_tsc();\n"
        "  timestamp.get_timestamp(&__benchmark_start);\n"
        + entry +
        "  mod.fft(&f_twiddle);\n"
        + stop +
        "  timestamp.get_timestamp(&__benchmark_stop);\n"
        "  timestamp.disable_tsc();\n"
        "  @activate(EXIT);\n}\n",
        "ucode_1d.csl f_fft")


def patch_ucode_2d(text, profile):
    text = patch_ucode_common(text, profile, "ucode_2d.csl")
    head, sep, tail = text.partition("fn f_ifft() void {")
    if not sep:
        raise SystemExit("ucode_2d.csl: f_ifft not found")
    entry = f"    mod.mark({TAG_ENTRY});\n    mod.mark({TAG_CALIB});\n" if profile else ""
    head = replace_once(
        head,
        "fn f_fft() void {\n  inv_mode = false;\n",
        "fn f_fft() void {\n"
        "  if (sync_cnt == 0) {\n"
        "    timestamp.enable_tsc();\n"
        "    timestamp.get_timestamp(&__benchmark_start);\n"
        + entry +
        "  }\n"
        "  inv_mode = false;\n",
        "ucode_2d.csl f_fft start")
    stop = f"      mod.mark({TAG_STOP});\n" if profile else ""
    head = replace_once(
        head,
        "    } else {\n      @activate(EXIT);\n",
        "    } else {\n"
        + stop +
        "      timestamp.get_timestamp(&__benchmark_stop);\n"
        "      timestamp.disable_tsc();\n"
        "      @activate(EXIT);\n",
        "ucode_2d.csl f_fft stop")
    text = head + sep + tail
    if profile:
        text = replace_once(text, "task sync() void {\n  sync_cnt += 1;\n",
                            f"task sync() void {{\n  mod.mark({TAG_SYNC});\n  sync_cnt += 1;\n",
                            "ucode_2d.csl sync")
    return text


def patch_layout(text, profile):
    extra = ('\n  @export_name("__benchmark_start", [*]u16, true);'
             '\n  @export_name("__benchmark_stop", [*]u16, true);')
    if profile:
        extra += '\n  @export_name("__prof_marks", [*]u16, true);'
    return replace_once(text, '  @export_name("f_twiddle", [*]tensor_type, true);',
                        '  @export_name("f_twiddle", [*]tensor_type, true);' + extra, "layout.csl")


RUN_ARGS = '''  parser.add_argument("--result", help="JSON file for cycles and errors")
  parser.add_argument("--profile", action="store_true",
                      help="Also read the __prof_marks profiling timestamps.")
  parser.add_argument("--cmaddr", help="IP:port for CS system")'''

RUN_TIMESTAMPS = '''import time as _time
_ts = []
for _name in ["__benchmark_start", "__benchmark_stop"]:
  _words = np.zeros(height * width * 3, dtype=np.uint32)
  runner.memcpy_d2h(_words, runner.get_id(_name), 0, 0, width, height, 3,
                    streaming=False, data_type=MemcpyDataType.MEMCPY_16BIT,
                    order=memcpy_order, nonblock=False)
  _words = _words.reshape(height, width, 3).astype(np.uint64) & np.uint64(65535)
  _ts.append(_words[:, :, 0] | (_words[:, :, 1] << np.uint64(16)) |
             (_words[:, :, 2] << np.uint64(32)))
cycles = (_ts[1] - _ts[0]) & np.uint64((1 << 48) - 1)
prof_marks = None
if args.profile:
  _n = PROF_MARKS * 4
  _words = np.zeros(height * width * _n, dtype=np.uint32)
  runner.memcpy_d2h(_words, runner.get_id("__prof_marks"), 0, 0, width, height, _n,
                    streaming=False, data_type=MemcpyDataType.MEMCPY_16BIT,
                    order=memcpy_order, nonblock=False)
  _words = _words.reshape(height, width, PROF_MARKS, 4).astype(np.uint64) & np.uint64(65535)
  _stamp = (_words[..., 1] | (_words[..., 2] << np.uint64(16)) | (_words[..., 3] << np.uint64(32)))
  prof_marks = []
  for _py in range(height):
    for _px in range(width):
      _row = []
      for _k in range(PROF_MARKS):
        _tag = int(_words[_py, _px, _k, 0])
        if _tag == 0:
          break
        _row.append([_tag, int((_stamp[_py, _px, _k] - _ts[0][_py, _px]) & np.uint64((1 << 48) - 1))])
      prof_marks.append(dict(px=_px, py=_py, marks=_row))
runner.stop()
# Create result arrays'''

RUN_REPORT = '''# float64 reference (numpy computes in complex128 from the exact device inputs).
_x64 = random_array_sq.astype(np.float64)
if is_2D:
  _ref64 = np.fft.ifft2(_x64) if args.inverse else np.fft.fft2(_x64)
else:
  _ref64 = np.fft.ifft(_x64) if args.inverse else np.fft.fft(_x64)
_finite = bool(np.all(np.isfinite(result_array)))
max_abs_err = float(np.max(np.abs(result_array - _ref64))) if _finite else float("inf")
_ref_scale = float(np.max(np.abs(_ref64)))
_report = dict(
    DIM=DIM, Nz=Nz, FP=FP, precision=str(precision_type), inverse=bool(args.inverse),
    grid=[width, height], pes=width * height,
    pe_cycles=cycles.tolist(), min_pe_cycles=int(cycles.min()),
    max_pe_cycles=int(cycles.max()), mean_pe_cycles=float(cycles.mean()),
    max_abs_err=max_abs_err, max_abs_ref=_ref_scale,
    max_rel_err=max_abs_err / _ref_scale,
    sdk_check="np.testing.assert_allclose(result, np.fft reference, rtol=0.25, atol=0)",
    sdk_check_passed=None, prof_marks=prof_marks)
print(json.dumps({k: v for k, v in _report.items() if k not in ("pe_cycles", "prof_marks")}, indent=2))
def _dump():
  if args.result:
    with open(args.result, "w", encoding="utf-8") as _f:
      json.dump(_report, _f)
      _f.write("\\n")
_dump()

if CHECK_RES:
  np.testing.assert_allclose('''

RUN_TAIL = '''
_report["sdk_check_passed"] = bool(CHECK_RES)
_dump()
'''


def patch_run(text):
    text = replace_once(text, '  parser.add_argument("--cmaddr", help="IP:port for CS system")',
                        RUN_ARGS, "run.py args")
    text = replace_once(text, "args = arguments()\n",
                        f"args = arguments()\nPROF_MARKS = {PROF_MARKS}\n", "run.py PROF_MARKS")
    text = replace_once(text, "runner.stop()\n# Create result arrays", RUN_TIMESTAMPS, "run.py stop")
    text = replace_once(text, "if CHECK_RES:\n  np.testing.assert_allclose(", RUN_REPORT,
                        "run.py check")
    return text + RUN_TAIL


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("workdir", type=Path, help="copy of the SDK fft-1d-2d directory")
    parser.add_argument("--profile", action="store_true")
    args = parser.parse_args()
    d = args.workdir
    edits = {
        "layout.csl": lambda t: patch_layout(t, args.profile),
        "ucode_1d.csl": lambda t: patch_ucode_1d(t, args.profile),
        "ucode_2d.csl": lambda t: patch_ucode_2d(t, args.profile),
    }
    if args.profile:
        edits["fft.csl"] = patch_fft
    for name, fn in edits.items():
        p = d / name
        p.write_text(fn(p.read_text()))
    (d / "run_timed.py").write_text(patch_run((d / "run.py").read_text()))


if __name__ == "__main__":
    main()
