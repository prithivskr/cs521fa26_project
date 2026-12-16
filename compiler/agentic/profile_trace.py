"""Streaming parsers for the simulator's ``sim.log`` debug modes.

Formats (SDK 2.10.1, WSE-3), as observed in real runs and documented in the
Cerebras debugging guide:

  inst_trace: ``@<cyc> P<x>.<y>: Id: <n>, Instr: <id>, Seq: <s>, Pipe: <p>, Msg: [IS OP]|[EX OP] ...``
              and ``@<cyc> P<x>.<y>: Id: <n>, Msg: [EX OP] IDLE``
  landing:    ``@<cyc> P<x>.<y> (hwtile) landing C<c> from link <L>, ctrl=<b>, ..., ident=<hex>, lf=<b>``
  router:     ``@<cyc> P<x>.<y> (hwtile) router: C<c> : input|output switch ... (<event>) ...``

Coordinates are physical fabric coordinates. Only the requested PEs are kept,
and reading stops after ``max_bytes`` (coverage is then partial).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import re

_HEAD = re.compile(r"^@(\d+) P(\d+)\.(\d+)[: ]")
_INST = re.compile(r"Instr: (\d+),\s+Seq: (\d+), Pipe: (\d+), Msg: \[(IS|EX) OP\] \S (?:0x)?([0-9a-fA-F]+): "
                   r"(T\d+)(?:\.UT(\d+))?\s+(?:!?CF\S+\s+)?([A-Z][A-Z0-9_.]*)(.*)$")
_IDLE = re.compile(r"Msg: \[EX OP\] IDLE\s*$")
_FLAGS_UNIT = re.compile(r"\[([ uoxiz]{5})\]\s*(U\d+)?\s*$")
_LANDING = re.compile(r"\(hwtile\) landing C(\d+) from link ([NSEWR]), ctrl=(\d)(?:.*?ident=([0-9A-Fa-f]+))?")
_ROUTER = re.compile(r"\(hwtile\) router: C(\d+) : (input|output) switch.*\((\w+)\)")
_STALL = re.compile(r"\(hwtile\) switch self stall cmd=(\w+) lk=(\w) C(\d+)")


@dataclass
class Exec:
    cycle: int
    instr: int
    seq: int
    pc: int  # word address
    task: str
    ut: int | None
    op: str
    unit: str | None
    flags: str | None
    vector: bool


@dataclass
class Issue:
    cycle: int
    instr: int
    pc: int
    task: str
    ut: int | None
    op: str
    vector: bool  # an operand is a DSD register ([...DS...])


@dataclass
class PeTrace:
    issues: list[Issue] = field(default_factory=list)
    execs: list[Exec] = field(default_factory=list)
    idle: list[int] = field(default_factory=list)
    landings: list[tuple[int, int, str, int, str | None]] = field(default_factory=list)  # cyc,color,link,ctrl,ident
    router: list[tuple[int, int, str, str]] = field(default_factory=list)  # cyc,color,side,event
    stalls: list[tuple[int, int, str, str]] = field(default_factory=list)  # cyc,color,cmd,link


@dataclass
class Trace:
    pes: dict[tuple[int, int], PeTrace]
    bytes_read: int
    total_bytes: int
    truncated: bool
    last_cycle: int | None
    malformed: int  # lines that looked like a mode's record but did not parse

    @property
    def coverage(self) -> dict:
        return {"complete": not self.truncated and self.malformed == 0, "bytes_read": self.bytes_read,
                "log_bytes": self.total_bytes, "malformed_lines": self.malformed}


def read_trace(path: Path, pes: set[tuple[int, int]], max_bytes: int) -> Trace:
    """Parse inst_trace, landing and router records of the given physical PEs."""
    out = {pe: PeTrace() for pe in pes}
    total = path.stat().st_size
    read = 0
    malformed = 0
    last = None
    truncated = False
    with path.open("rb") as f:
        for raw in f:
            if read + len(raw) > max_bytes:
                truncated = True
                break
            read += len(raw)
            line = raw.decode("utf-8", "replace").rstrip("\n")
            head = _HEAD.match(line)
            if head is None:
                continue
            cyc = int(head.group(1))
            last = cyc if last is None or cyc > last else last
            pt = out.get((int(head.group(2)), int(head.group(3))))
            if pt is None:
                continue
            rest = line[head.end():]
            if "Msg: [" in rest:
                if _IDLE.search(rest):
                    pt.idle.append(cyc)
                    continue
                m = _INST.search(rest)
                if m is None:
                    malformed += 1
                    continue
                instr, seq, _pipe, stage, pc, task, ut, op, tail = m.groups()
                vector = "DS" in tail and "[" in tail
                if stage == "IS":
                    pt.issues.append(Issue(cyc, int(instr), int(pc, 16), task,
                                           int(ut) if ut else None, op, vector))
                else:
                    fu = _FLAGS_UNIT.search(tail)
                    pt.execs.append(Exec(cyc, int(instr), int(seq), int(pc, 16), task,
                                         int(ut) if ut else None, op,
                                         fu.group(2) if fu else None, fu.group(1) if fu else None,
                                         vector))
            elif "landing C" in rest:
                m = _LANDING.search(rest)
                if m is None:
                    malformed += 1
                    continue
                pt.landings.append((cyc, int(m.group(1)), m.group(2), int(m.group(3)), m.group(4)))
            elif "router: C" in rest:
                m = _ROUTER.search(rest)
                if m is None:
                    malformed += 1
                    continue
                pt.router.append((cyc, int(m.group(1)), m.group(2), m.group(3)))
            elif "switch self stall" in rest:
                m = _STALL.search(rest)
                if m is None:
                    malformed += 1
                    continue
                pt.stalls.append((cyc, int(m.group(3)), m.group(1), m.group(2)))
    return Trace(out, read, total, truncated, last, malformed)


# ---------------------------------------------------------------------------
# Instruction classes. Mnemonics are matched by prefix; unknown ones are
# reported as "other" (never folded into a named class).

_CLASSES = (
    ("fma", re.compile(r"^F(MAC|MA)")),
    ("fmul", re.compile(r"^FMUL")),
    ("fadd", re.compile(r"^F(ADD|SUB)")),
    ("fmov", re.compile(r"^FMOV")),
    ("float_other", re.compile(r"^F[A-Z]")),
    ("dsd_setup", re.compile(r"^(LD|ST|MOV)\w*DS\w*$|^(LD|ST)[A-Z0-9]*DS")),
    ("load", re.compile(r"^(LD|POP)")),
    ("store", re.compile(r"^(ST|PUSH)")),
    ("control", re.compile(r"^(J|CALL|RET|NOP|UBLK|BLK|ACT|UNBLK|XACT|EXIT|HALT|SETTASK|TASK|ADDSP)")),
    ("integer", re.compile(r"^(ADD|SUB|MUL|AND|OR|XOR|SLL|SLR|SRA|MOV|IMOV|EQ|NE|LT|LE|GT|GE|CMP|NOT|NEG|INC|DEC)")),
)


def op_class(op: str) -> str:
    base = op.split(".", 1)[0]
    for name, pattern in _CLASSES:
        if pattern.match(base):
            return name
    return "other"


def idle_runs(cycles: list[int], lo: int, hi: int) -> list[tuple[int, int]]:
    """Maximal runs [start, end] of consecutive IDLE cycles inside [lo, hi]."""
    runs: list[tuple[int, int]] = []
    start = prev = None
    for c in sorted(cycles):
        if c < lo or c > hi:
            continue
        if prev is not None and c == prev + 1:
            prev = c
            continue
        if start is not None:
            runs.append((start, prev))
        start = prev = c
    if start is not None:
        runs.append((start, prev))
    return runs
