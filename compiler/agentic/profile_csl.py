"""Read SpaDA-generated CSL and add tagged timestamp marks to a copy of it.

Parsing is limited to the shapes SpaDA emits (``layout.csl`` tile loops,
top-level ``task``/``fn`` definitions, ``@get_color`` constants and task
bindings). Anything else is reported as unparsed rather than guessed.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import re

_TILE = re.compile(
    r"for \(@range\(i16, (-?\d+), (-?\d+), (\d+)\)\) \|pe_x\| \{\s*"
    r"for \(@range\(i16, (-?\d+), (-?\d+), (\d+)\)\) \|pe_y\| \{\s*"
    r'@set_tile_code\(pe_x, pe_y, "([^"]+)"')
_RECT = re.compile(r"@set_rectangle\((\d+),\s*(\d+)\)")
_DEF = re.compile(r"^(task|fn) (\w+)\(([^)]*)\)[^{\n]*\{[ \t]*$", re.M)
_COLOR = re.compile(r"^const (\w+?)_color_(in|out): color = @get_color\((\d+)\);", re.M)
_ANY_COLOR = re.compile(r"^const (\w+): color = @get_color\((\d+)\);", re.M)
_LOCAL_ID = re.compile(r"^const (\w+) = @get_local_task_id\((\d+)\);", re.M)
_DATA_ID = re.compile(
    r"^const (\w+) = @get_data_task_id\((?:@get_(input_queue|color)\()?(\d+)\)?\);", re.M)
_INIT_QUEUE = re.compile(
    r"@initialize_queue\(@get_(input|output)_queue\((\d+)\),\s*\.\{\s*\.color\s*=\s*([^}]+?)\s*\}\);")
_GET_COLOR = re.compile(r"@get_color\((\d+)\)")
_BIND = re.compile(r"@bind_(local|data)_task\((\w+), (\w+)\);")
_DSD = re.compile(r"@get_dsd\((\w+)")
_BUILTIN_OP = re.compile(r"@(f\w+|mov\w+|add\w+|sub\w+|mul\w+|and\w+|or\w+|xor\w+)\(")
_IDENT = re.compile(r"[A-Za-z_]\w*")
_STATS = re.compile(r"^Stats P(\d+),(\d+): (\d+) bytes/PE, (\d+) local tasks across (\d+) local task IDs, "
                    r"(\d+) data tasks across (\d+) colors, (\d+) colors\s*$", re.M)


class CslError(ValueError):
    pass


@dataclass
class Body:
    kind: str  # "task" | "fn"
    name: str
    params: str
    open: int  # index just after the opening "{\n"
    close: int  # index of the matching "}"
    text: str

    @property
    def identifiers(self) -> set[str]:
        return set(_IDENT.findall(self.text))


@dataclass
class CodeFile:
    name: str
    text: str
    bodies: list[Body]
    colors: dict[str, dict[str, int]]  # stream -> {"in"/"out": color}
    all_colors: dict[str, int]
    hw_tasks: dict[int, str]  # hardware local/data task id -> bound function
    dsd_kinds: dict[str, int]
    warnings: list[str] = field(default_factory=list)
    input_queue_colors: dict[int, int] = field(default_factory=dict)  # input queue -> color
    data_task_colors: dict[str, int] = field(default_factory=dict)  # data task fn -> color

    def task(self, name: str) -> Body | None:
        return next((b for b in self.bodies if b.name == name), None)

    def streams_for_task(self, name: str) -> set[str]:
        """Streams referenced by ``name`` via identifiers or data-task color binding."""
        streams: set[str] = set()
        body = self.task(name)
        if body is not None:
            ids = body.identifiers
            for s in self.colors:
                if s in ids or any(i.startswith(s + "_") for i in ids):
                    streams.add(s)
        color = self.data_task_colors.get(name)
        if color is not None:
            for s, dirs in self.colors.items():
                if dirs.get("in") == color:
                    streams.add(s)
        return streams

    def tasks_for_stream(self, stream: str) -> list[str]:
        """Task/fn names using ``stream`` via identifiers or bound data-task color."""
        wanted = {stream, f"{stream}_in_dsd", f"{stream}_out_dsd",
                  f"{stream}_color_in", f"{stream}_color_out"}
        in_color = self.colors.get(stream, {}).get("in")
        return [b.name for b in self.bodies
                if (b.identifiers & wanted) or (in_color is not None and self.data_task_colors.get(b.name) == in_color)]


def _skip_string(text: str, i: int, limit: int) -> int:
    """Index just after the closing quote of a string literal starting at ``i``."""
    i += 1
    while i < limit:
        if text[i] == "\\":
            i += 2
            continue
        if text[i] == '"':
            return i + 1
        i += 1
    return limit


def match_brace(text: str, open_index: int) -> int:
    """Index of the "}" closing the block whose "{" precedes open_index."""
    depth = 1
    i = open_index
    n = len(text)
    while i < n:
        c = text[i]
        if c == "/" and text.startswith("//", i):
            nl = text.find("\n", i)
            if nl < 0:
                break
            i = nl + 1
            continue
        if c == '"':
            i = _skip_string(text, i, n)
            continue
        if c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                return i
        i += 1
    raise CslError("unbalanced braces")


def _brace_depth(text: str, pos: int) -> int:
    """Brace nesting depth at ``pos`` inside a block body (ignoring comments and strings)."""
    depth = 0
    i = 0
    while i < pos:
        c = text[i]
        if c == "/" and text.startswith("//", i):
            nl = text.find("\n", i)
            if nl < 0:
                break
            i = nl + 1
            continue
        if c == '"':
            i = _skip_string(text, i, pos)
            continue
        if c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
        i += 1
    return depth


def parse_code(name: str, text: str) -> CodeFile:
    bodies = []
    for m in _DEF.finditer(text):
        start = m.end() + 1
        close = match_brace(text, start)
        bodies.append(Body(m.group(1), m.group(2), m.group(3), start, close, text[start:close]))
    colors: dict[str, dict[str, int]] = {}
    for stream, direction, color in _COLOR.findall(text):
        colors.setdefault(stream, {})[direction] = int(color)
    all_colors = {n: int(c) for n, c in _ANY_COLOR.findall(text)}
    warnings = []
    input_queue_colors: dict[int, int] = {}
    for qkind, qnum, cexpr in _INIT_QUEUE.findall(text):
        if qkind != "input":
            continue
        cexpr = cexpr.strip()
        if cexpr in all_colors:
            input_queue_colors[int(qnum)] = all_colors[cexpr]
        elif (cm := _GET_COLOR.fullmatch(cexpr)):
            input_queue_colors[int(qnum)] = int(cm.group(1))
        else:
            warnings.append(f"input queue {qnum}: color expression {cexpr!r} not parsed")
    local_ids = {n: int(k) for n, k in _LOCAL_ID.findall(text)}
    data_ids = {n: (src or "input_queue", int(k)) for n, src, k in _DATA_ID.findall(text)}
    hw_tasks: dict[int, str] = {}
    data_task_colors: dict[str, int] = {}
    for bind_kind, fn, const in _BIND.findall(text):
        if bind_kind == "local" and const in local_ids:
            tid = local_ids[const]
            if tid in hw_tasks and hw_tasks[tid] != fn:
                warnings.append(f"hardware task ID {tid} bound to both {hw_tasks[tid]} and {fn}")
            hw_tasks[tid] = fn
        elif bind_kind == "data" and const in data_ids:
            src, num = data_ids[const]
            if num in hw_tasks and hw_tasks[num] != fn:
                warnings.append(f"hardware task ID {num} bound to both {hw_tasks[num]} and {fn}")
            hw_tasks[num] = fn
            color = num if src == "color" else input_queue_colors.get(num)
            if color is not None:
                data_task_colors[fn] = color
            else:
                warnings.append(f"data task {fn} -> {const}: input queue {num} color not parsed")
        else:
            warnings.append(f"task binding {fn} -> {const}: hardware ID not parsed")
    dsd_kinds: dict[str, int] = {}
    for kind in _DSD.findall(text):
        dsd_kinds[kind] = dsd_kinds.get(kind, 0) + 1
    return CodeFile(name, text, bodies, colors, all_colors, hw_tasks, dsd_kinds, warnings,
                    input_queue_colors, data_task_colors)


@dataclass
class Program:
    directory: Path
    rectangle: tuple[int, int]
    pe_files: dict[tuple[int, int], str]  # kernel coords -> code file name
    files: dict[str, CodeFile]

    def file_at(self, pe: tuple[int, int]) -> CodeFile:
        return self.files[self.pe_files[pe]]


def read_program(directory: Path) -> Program:
    layout = (directory / "layout.csl").read_text()
    rect = _RECT.search(layout)
    if rect is None:
        raise CslError("layout.csl has no @set_rectangle")
    pe_files: dict[tuple[int, int], str] = {}
    for xb, xe, xs, yb, ye, ys, fname in _TILE.findall(layout):
        for x in range(int(xb), int(xe), int(xs)):
            for y in range(int(yb), int(ye), int(ys)):
                if (x, y) in pe_files:
                    raise CslError(f"PE ({x},{y}) has two tile codes")
                pe_files[(x, y)] = fname
    files = {}
    for fname in sorted(set(pe_files.values())):
        if Path(fname).name != fname:
            raise CslError(f"unsafe tile code name {fname!r}")
        files[fname] = parse_code(fname, (directory / fname).read_text())
    return Program(directory, (int(rect.group(1)), int(rect.group(2))), pe_files, files)


def code_counts(code: CodeFile) -> dict:
    tasks = [b for b in code.bodies if b.kind == "task"]
    ops: dict[str, int] = {}
    for b in code.bodies:
        for op in _BUILTIN_OP.findall(b.text):
            ops[op] = ops.get(op, 0) + 1
    return {
        "tasks": len(tasks),
        "bound_task_ids": len(code.hw_tasks),
        "colors": len(code.all_colors),
        "dsds": dict(sorted(code.dsd_kinds.items())),
        "dsd_builtin_calls": dict(sorted(ops.items())),
    }


def lowering_stats(log_text: str) -> dict[str, dict]:
    """SpaDA's own `Stats P<x>,<y>: ...` lines, keyed by the rectangle's code file."""
    out = {}
    for x, y, nbytes, local, local_ids, data, data_colors, colors in _STATS.findall(log_text):
        out[f"code_{x}_{y}.csl"] = {
            "place_bytes_per_pe": int(nbytes), "local_tasks": int(local),
            "local_task_ids": int(local_ids), "data_tasks": int(data),
            "data_task_colors": int(data_colors), "colors": int(colors)}
    return out


# ---------------------------------------------------------------------------
# Instrumentation

INSTRUMENTATION_VERSION = 2
TAG_CAL_A, TAG_CAL_B, TAG_LAUNCH_END, TAG_STOP = 1, 2, 3, 4
TAG_TASK_BASE = 16  # task i: start = 16 + 2i, end = 17 + 2i
MARK_WORDS = 4  # [tag, ts0, ts1, ts2]

_SYS_IMPORT = 'const sys_mod = @import_module("<memcpy/memcpy>", memcpy_params);\n'
_BENCH_START = "timestamp.get_timestamp(&__benchmark_start);\n"
_BENCH_STOP = "timestamp.get_timestamp(&__benchmark_stop);"


def _prof_header(capacity: int) -> str:
    return f"""
// Diagnostic timestamp marks (profile instrumentation v{INSTRUMENTATION_VERSION}).
const __prof_time = @import_module("<time>");
const __PROF_MARKS: u16 = {capacity};
var __prof_marks = @zeros([__PROF_MARKS * {MARK_WORDS}]u16);
var __prof_count = @zeros([1]u16);
var __prof_t = @zeros([3]u16);
var ____prof_marks_ptr: [*]u16 = &__prof_marks;
var ____prof_count_ptr: [*]u16 = &__prof_count;
fn __prof_mark(tag: u16) void {{
  const n = __prof_count[0];
  if (n < __PROF_MARKS) {{
    __prof_time.get_timestamp(&__prof_t);
    __prof_marks[{MARK_WORDS} * n] = tag;
    __prof_marks[{MARK_WORDS} * n + 1] = __prof_t[0];
    __prof_marks[{MARK_WORDS} * n + 2] = __prof_t[1];
    __prof_marks[{MARK_WORDS} * n + 3] = __prof_t[2];
  }}
  if (n < 65535) {{
    __prof_count[0] = n + 1;
  }}
}}
"""


def _once(text: str, old: str, what: str) -> int:
    count = text.count(old)
    if count != 1:
        raise CslError(f"{what}: anchor found {count} times, expected 1")
    return text.index(old)


@dataclass
class Instrumented:
    files: dict[str, str]  # file name -> patched text
    tags: dict[str, dict[int, tuple[str, str]]]  # file -> tag -> (body name, "start"/"end"/...)
    no_end_mark: dict[str, list[str]]  # file -> task names whose end is not marked
    capacity: int


def instrument(program: Program, kernel_name: str, capacity: int = 256) -> Instrumented:
    """Tagged marks at every task entry and exit plus a back-to-back calibration pair.

    Every anchor must match exactly once. Tasks containing ``return`` get no end
    mark (a mark before the closing brace would miss early exits); the task that
    reads ``__benchmark_stop`` gets its end mark just before that read, because
    the TSC is disabled after it.
    """
    if not 1 <= capacity <= 4096:
        raise CslError("mark capacity out of range")
    files: dict[str, str] = {}
    tags: dict[str, dict[int, tuple[str, str]]] = {}
    no_end: dict[str, list[str]] = {}
    for fname, code in program.files.items():
        text = code.text
        edits: list[tuple[int, str]] = []
        file_tags = {TAG_CAL_A: (kernel_name, "calibration_a"), TAG_CAL_B: (kernel_name, "calibration_b"),
                     TAG_LAUNCH_END: (kernel_name, "end"), TAG_STOP: ("", "stop")}
        launch = code.task(kernel_name)
        if launch is None or launch.kind != "fn":
            raise CslError(f"{fname}: launch function {kernel_name} not found")
        rel = _once(launch.text, _BENCH_START, f"{fname} {kernel_name} __benchmark_start")
        edits.append((launch.open + rel + len(_BENCH_START),
                      f"    __prof_mark({TAG_CAL_A});\n    __prof_mark({TAG_CAL_B});\n"))
        stops = 0
        if launch.text.count(_BENCH_STOP):
            stops += launch.text.count(_BENCH_STOP)
            srel = launch.text.index(_BENCH_STOP)
            sline = launch.text.rfind("\n", 0, srel) + 1
            sindent = launch.text[sline:srel]
            if not sindent or sindent.strip():
                sindent = "    "
            edits.append((launch.open + sline,
                          f"{sindent}__prof_mark({TAG_LAUNCH_END});\n{sindent}__prof_mark({TAG_STOP});\n"))
        elif "return" not in _IDENT.findall(launch.text):
            edits.append((launch.close, f"    __prof_mark({TAG_LAUNCH_END});\n"))
        tasks = [b for b in code.bodies if b.kind == "task"]
        for i, body in enumerate(tasks):
            start_tag, end_tag = TAG_TASK_BASE + 2 * i, TAG_TASK_BASE + 2 * i + 1
            if end_tag > 0xFFFF:
                raise CslError("too many tasks to tag")
            file_tags[start_tag] = (body.name, "start")
            edits.append((body.open, f"    __prof_mark({start_tag});\n"))
            has_stop = body.text.count(_BENCH_STOP)
            has_return = "return" in _IDENT.findall(body.text)
            if has_stop:
                stops += has_stop
                rel = body.text.index(_BENCH_STOP)
                line_start = body.text.rfind("\n", 0, rel) + 1
                indent = body.text[line_start:rel]
                if not indent or indent.strip():
                    indent = "    "
                if has_return:
                    edits.append((body.open + line_start,
                                  f"{indent}__prof_mark({end_tag});\n{indent}__prof_mark({TAG_STOP});\n"))
                    file_tags[end_tag] = (body.name, "end")
                    no_end.setdefault(fname, []).append(body.name)
                elif _brace_depth(body.text, rel) > 0:
                    if "__prof_stopped" in body.text:
                        raise CslError(f"{fname} {body.name}: collides with __prof_stopped")
                    edits.append((body.open, "    var __prof_stopped: u16 = 0;\n"))
                    edits.append((body.open + line_start,
                                  f"{indent}__prof_mark({end_tag});\n{indent}__prof_mark({TAG_STOP});\n"
                                  f"{indent}__prof_stopped = 1;\n"))
                    edits.append((body.close,
                                  f"    if (__prof_stopped == 0) {{ __prof_mark({end_tag}); }}\n"))
                    file_tags[end_tag] = (body.name, "end")
                else:
                    edits.append((body.open + line_start,
                                  f"{indent}__prof_mark({end_tag});\n{indent}__prof_mark({TAG_STOP});\n"))
                    file_tags[end_tag] = (body.name, "end")
            elif has_return:
                no_end.setdefault(fname, []).append(body.name)
            else:
                edits.append((body.close, f"    __prof_mark({end_tag});\n"))
                file_tags[end_tag] = (body.name, "end")
        if stops > 1:
            raise CslError(f"{fname}: __benchmark_stop read {stops} times")
        edits.append((_once(text, _SYS_IMPORT, f"{fname} memcpy import") + len(_SYS_IMPORT),
                      _prof_header(capacity)))
        footer = [m.end() for m in re.finditer(r"^comptime \{\n", text, re.M)
                  if "@export_symbol(" in text[m.end():match_brace(text, m.end())]]
        if len(footer) != 1:
            raise CslError(f"{fname}: expected one comptime block with exports, found {len(footer)}")
        edits.append((footer[0], '    @export_symbol(____prof_marks_ptr, "__prof_marks");\n'
                                 '    @export_symbol(____prof_count_ptr, "__prof_count");\n'))
        # Sort by (offset, insertion order) descending so same-offset edits keep insertion order.
        for _idx, (pos, insert) in sorted(enumerate(edits), key=lambda e: (e[1][0], e[0]), reverse=True):
            text = text[:pos] + insert + text[pos:]
        files[fname] = text
        tags[fname] = file_tags
    layout = (program.directory / "layout.csl").read_text()
    anchor = "\n    // Kernel\n"
    pos = _once(layout, anchor, "layout.csl kernel export")
    files["layout.csl"] = (layout[:pos] + '\n    @export_name("__prof_marks", [*]u16, true);'
                           '\n    @export_name("__prof_count", [*]u16, true);' + layout[pos:])
    return Instrumented(files, tags, no_end, capacity)
