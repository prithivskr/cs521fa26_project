"""Structural/ABI validation and ``run_phased`` schedule extraction.

The checks mirror ``SpadaDataflow`` exactly where it decides success: a PE's
tasks are its compute blocks in phase order, a task runs atomically against
unbounded FIFO channels ``Edge phase stream sender``, and a receive fails if
too little data is queued. Control flow and channel selection depend only on
integers (coordinates, loop indices, literals), never on f32 data, so running
the program with data abstracted to "initialized" flags decides exactly which
task orders succeed. Each channel has one consumer, so a ready task stays
ready when others run, and greedy scheduling finds a complete order whenever
one exists.

Two further Rocq checkers run on the same candidate and are mirrored here so
failures surface before proof: ``SpadaRaces.race_free`` (completions awaited
by the next statement, no ``async``, restricted ``map`` bodies) and
``SpadaDeadlock.kernel_check`` (zero-capacity rendezvous over per-element
send/receive events in program order).
"""
from __future__ import annotations

from dataclasses import dataclass

from .ir_syntax import (
    Array, Assign, Async, AutoChannel, AutoHops, Await, AwaitAll, Binary, BooleanValue, Channel, Close,
    Compute, Constant, Dataflow, EParam, EVar, FloatBits, For, Foreach, FusedMultiplyAdd, Hops, Id, Integer,
    IRError, Kernel, Map, Phase, Place, Range, Receive, Relative, Scalar, Select, Send, Slice,
    Stream, Typed, Unary,
)
from .job import GridABI

I32_MIN, I32_MAX = -(1 << 31), (1 << 31) - 1
F32_BITS = 1 << 32
MAX_STEPS = 5_000_000
MAX_CHANNEL = 23
INT, DATA, LOOP, COORD = "int", "data", "loop", "coord"
_D = object()  # an initialized f32 value; data contents never affect control
INT_OPS = frozenset({"Plus", "Minus", "Times", "Divide", "Modulo", "Equal", "NotEqual", "Less", "LessEqual",
                     "Greater", "GreaterEqual", "LogicalAnd", "LogicalOr"})
DATA_OPS = frozenset({"Plus", "Minus", "Times", "Divide"})


def _err(kind: str, msg: str) -> IRError:
    return IRError(kind, msg)


def _literal_int(e) -> int | None:
    """Value SpaDA's ``Expression.eval`` gives for a variable-free int expression.

    Only operators whose evaluation yields a Python ``int`` are accepted;
    ``/`` yields a float and comparisons a bool, which lower to invalid CSL.
    """
    match e:
        case Constant("I32", Integer(z)):
            return z
        case Unary("Negative", v):
            z = _literal_int(v)
            return None if z is None else -z
        case Binary(a, op, b) if op in ("Plus", "Minus", "Times", "Modulo"):
            x, y = _literal_int(a), _literal_int(b)
            if x is None or y is None or (op == "Modulo" and y == 0):
                return None
            if op == "Plus":
                return x + y
            if op == "Minus":
                return x - y
            if op == "Times":
                return x * y
            return x % y
    return None


@dataclass(frozen=True)
class FieldInfo:
    name: str
    length: int
    scalar: bool
    external: bool


@dataclass(frozen=True)
class StreamInfo:
    name: str
    dx: int
    dy: int
    points: frozenset
    phase: int | None  # None for a kernel-level stream


@dataclass(frozen=True)
class Task:
    phase: int
    pe: tuple[int, int]
    coords: tuple[str, str]
    streams: dict
    body: tuple


class _Blocked(Exception):
    def __init__(self, chan, need: int, have: int):
        self.chan, self.need, self.have = chan, need, have


def _id0(i: Id) -> str:
    if i.version != 0:
        raise _err("unsupported", f"identifier {i.name!r} has version {i.version}; only version 0 is supported")
    return i.name


class _Checker:
    def __init__(self, kernel: Kernel, abi: GridABI):
        self.kernel = kernel
        self.abi = abi
        self.pes = abi.pes
        self.pe_set = frozenset(abi.pes)
        self.pe_index = {pe: i for i, pe in enumerate(self.pes)}
        self.fields: dict[str, FieldInfo] = {}
        self.globals: dict[str, StreamInfo] = {}
        self.tasks: dict[tuple[int, int], list[Task]] = {pe: [] for pe in self.pes}

    # ------------------------------------------------------------ typing
    def kind(self, e, scope: dict) -> str:
        match e:
            case EVar(i):
                n = _id0(i)
                if n in scope:
                    return DATA if scope[n] == DATA else INT
                f = self.fields.get(n)
                if f is not None and f.scalar:
                    return DATA
                if f is not None:
                    raise _err("invalid", f"array field {n!r} read without an index")
                raise _err("invalid", f"undeclared variable {n!r}")
            case Constant("I32", Integer(z)):
                if not I32_MIN <= z <= I32_MAX:
                    raise _err("invalid", f"i32 literal {z} out of range")
                return INT
            case Constant("Bool", BooleanValue()):
                return INT
            case Constant("F32", FloatBits(bits)):
                if not 0 <= bits < F32_BITS:
                    raise _err("invalid", f"f32 bit pattern {bits} out of range")
                if bits & 0x7F800000 == 0x7F800000:
                    raise _err("unsupported", "NaN and infinity literals have no real interpretation")
                return DATA
            case Constant(ty, v):
                raise _err("unsupported", f"constant {type(v).__name__} of type {ty}; use I32 Integer, "
                                          "Bool BooleanValue or F32 FloatBits")
            case Unary("Negative", v):
                if self.kind(v, scope) != INT:
                    raise _err("unsupported", "negation of f32 data")
                return INT
            case Unary(op, _):
                raise _err("unsupported", f"unary operator {op}")
            case Binary(a, op, b):
                ka, kb = self.kind(a, scope), self.kind(b, scope)
                if ka != kb:
                    raise _err("invalid", f"{op} mixes integer and f32 operands")
                if op not in (INT_OPS if ka == INT else DATA_OPS):
                    raise _err("unsupported", f"{op} on {ka} operands")
                return ka
            case Select(a, c, b):
                if self.kind(c, scope) != INT:
                    raise _err("invalid", "Select condition must be an integer expression")
                ka, kb = self.kind(a, scope), self.kind(b, scope)
                if ka != kb:
                    raise _err("invalid", "Select branches have different kinds")
                return ka
            case FusedMultiplyAdd(a, b, c):
                if not all(self.kind(x, scope) == DATA for x in (a, b, c)):
                    raise _err("invalid", "FusedMultiplyAdd operands must be f32 data")
                return DATA
            case Slice(arr, idx):
                self.array(arr, scope)
                if len(idx) != 1:
                    raise _err("unsupported", f"slice of {arr.name!r} with {len(idx)} indices; exactly one is supported")
                if self.kind(idx[0], scope) != INT:
                    raise _err("invalid", f"index of {arr.name!r} is not an integer expression")
                return DATA
            case EParam(p, _):
                raise _err("unsupported", f"kernel parameter {p!r}")
            case Range():
                raise _err("invalid", "range expression used as a value")
        raise _err("unsupported", f"expression {type(e).__name__}")

    def array(self, i: Id, scope: dict) -> FieldInfo:
        n = _id0(i)
        f = self.fields.get(n)
        if n in scope or f is None:
            raise _err("invalid", f"{n!r} is not a declared array field")
        if f.scalar:
            raise _err("unsupported", f"scalar field {n!r} used as an array")
        return f

    def static_int(self, e, what: str) -> int:
        if self.kind(e, {}) != INT:
            raise _err("invalid", f"{what} is not an integer expression")
        v = _Run(self, None, {}, {}, [0]).ev(e, {})
        assert v is not _D
        return v

    def points(self, r, what: str, kind: str = "invalid", axis_max: int | None = None) -> list[int]:
        limit = max(self.abi.width, self.abi.height) if axis_max is None else axis_max
        match r:
            case Range(lo, None, None):
                return [self.static_int(lo, what)]
            case Range(lo, None, _):
                raise _err("unsupported", f"{what}: a single-point range with a step")
            case Range(lo, hi, st):
                lo, hi = self.static_int(lo, what), self.static_int(hi, what)
                st = 1 if st is None else self.static_int(st, what)
                if st <= 0:
                    raise _err("invalid", f"{what}: non-positive step")
                count = max(0, (hi - lo + st - 1) // st)
                if count > limit:
                    raise _err(kind, f"{what} range has {count} points; grids are within the "
                                     f"{self.abi.width}x{self.abi.height} Place")
                return list(range(lo, lo + count * st, st))
        return [self.static_int(r, what)]

    def grid_points(self, g, what: str, kind: str = "invalid") -> frozenset:
        pts = frozenset((x, y) for x in self.points(g.xrange, what, kind, self.abi.width)
                        for y in self.points(g.yrange, what, kind, self.abi.height))
        if not pts:
            raise _err("invalid", f"{what} grid is empty")
        if not pts <= self.pe_set:
            raise _err("invalid", f"{what} grid {sorted(pts)} leaves the "
                                  f"{self.abi.width}x{self.abi.height} Place")
        return pts

    def coords(self, cs: tuple, what: str) -> tuple[str, str]:
        if len(cs) != 2:
            raise _err("unsupported", f"{what} must bind exactly two coordinates")
        names = []
        for c in cs:
            if c.typ != Scalar("I32"):
                raise _err("invalid", f"{what} coordinate {c.ident.name!r} is not i32")
            names.append(_id0(c.ident))
        if names[0] == names[1]:
            raise _err("invalid", f"{what} binds coordinate {names[0]!r} twice")
        for n in names:
            if n in self.fields:
                raise _err("invalid", f"{what} coordinate {n!r} shadows a field")
        return names[0], names[1]

    # ------------------------------------------------------------ structure
    def place(self, b: Place) -> None:
        self.coords(b.coords, "Place")
        xs = self.points(b.grid.xrange, "Place", "abi", self.abi.width)
        ys = self.points(b.grid.yrange, "Place", "abi", self.abi.height)
        if xs != list(range(self.abi.width)) or ys != list(range(self.abi.height)):
            raise _err("abi", f"the Place grid must be exactly {self.abi.width}x{self.abi.height} "
                              f"from (0,0), got x={xs} y={ys}")
        sizes = self.abi.external_sizes
        words = 0
        for f in b.fields:
            n = _id0(f.field_id)
            if n in self.fields:
                raise _err("invalid", f"field {n!r} declared twice")
            match f.field_type:
                case Scalar("F32"):
                    info = FieldInfo(n, 1, True, f.external)
                case Array(Scalar("F32"), (dim,)):
                    if not (isinstance(dim, Constant) and dim.ty == "I32" and isinstance(dim.v, Integer)):
                        raise _err("invalid", f"field {n!r} length must be an I32 integer literal")
                    length = dim.v.z
                    if not 1 <= length <= I32_MAX:
                        raise _err("invalid", f"field {n!r} has literal length {length}; must be in 1..{I32_MAX}")
                    info = FieldInfo(n, length, False, f.external)
                case _:
                    raise _err("unsupported", f"field {n!r} must be an f32 scalar or one-dimensional f32 array")
            if n in sizes:
                if not f.external or info.scalar or info.length != sizes[n]:
                    raise _err("abi", f"{n!r} must be an external f32 array of length {sizes[n]}")
            elif f.external:
                allowed = ", ".join(sizes)
                raise _err("abi", f"external field {n!r}; only {allowed} are external")
            words += info.length
            self.fields[n] = info
        missing = [n for n in sizes if n not in self.fields]
        if missing:
            raise _err("abi", f"missing external arrays {missing}")
        if words > self.abi.max_words:
            raise _err("resource", f"{words} f32 words per PE exceed {self.abi.max_words}")

    def dataflow(self, b: Dataflow, phase: int | None, scope: dict) -> frozenset:
        self.coords(b.coords, "Dataflow")
        pts = self.grid_points(b.grid, "Dataflow")
        for s in b.streams:
            n = _id0(s.stream_id)
            if n in self.fields or n in scope or n in self.globals:
                raise _err("invalid", f"stream {n!r} reuses a field or stream name in scope")
            match s.stream_type:
                case Stream("F32", bound):
                    if bound is not None and self.static_int(bound, f"bound of {n!r}") < 1:
                        raise _err("invalid", f"stream {n!r} has a non-positive bound")
                case _:
                    raise _err("unsupported", f"stream {n!r} must carry f32")
            match s.source:
                case Relative(dx, dy, route):
                    dx, dy = self.static_int(dx, f"dx of {n!r}"), self.static_int(dy, f"dy of {n!r}")
                    if (dx, dy) == (0, 0):
                        raise _err("unsupported", f"stream {n!r} has offset (0,0)")
                    self.route(n, dx, dy, route)
                case other:
                    raise _err("unsupported", f"stream {n!r} is {type(other).__name__}; only Relative streams are supported")
            scope[n] = StreamInfo(n, dx, dy, pts, phase)
        return pts

    def route(self, n: str, dx: int, dy: int, route) -> None:
        match route.route_hops:
            case AutoHops():
                pass
            case Hops(offsets):
                if not offsets or (sum(o[0] for o in offsets), sum(o[1] for o in offsets)) != (dx, dy):
                    raise _err("invalid", f"hops of stream {n!r} do not add up to ({dx},{dy})")
        match route.route_channel:
            case AutoChannel():
                pass
            case Channel(number):
                c = self.static_int(number, f"channel of {n!r}")
                if not 0 <= c <= MAX_CHANNEL:
                    raise _err("invalid", f"channel {c} of stream {n!r} outside 0..{MAX_CHANNEL}")

    def check_structure(self) -> None:
        k = self.kernel
        if k.parameters:
            raise _err("unsupported", "kernel parameters; the kernel must be fully specialized")
        if k.arguments:
            fields = ", ".join(self.abi.external_sizes)
            raise _err("abi", f"kernel arguments; I/O is through the external Place fields {fields}")
        if not k.blocks or not isinstance(k.blocks[0], Place):
            raise _err("abi", "the first block must be the Place")
        self.place(k.blocks[0])
        phase = 0
        top_grids: list[frozenset] = []
        for b in k.blocks[1:]:
            match b:
                case Dataflow():
                    if phase:
                        raise _err("unsupported", "kernel-level Dataflow after the first Phase")
                    pts = self.dataflow(b, None, self.globals)
                    for other in top_grids:
                        if pts & other:
                            raise _err("unsupported", "overlapping top-level Dataflow grids at PE "
                                                      f"{sorted(pts & other)}; Dataflow subgrids must be disjoint")
                    top_grids.append(pts)
                case Phase(body):
                    phase += 1
                    self.phase(phase, body)
                case Place():
                    raise _err("abi", "more than one Place")
                case other:
                    raise _err("unsupported", f"top-level {type(other).__name__}")
        if not phase:
            raise _err("invalid", "the kernel has no Phase")

    def phase(self, number: int, body: tuple) -> None:
        local: dict[str, StreamInfo] = {}
        grids: list[frozenset] = []
        for b in body:
            if isinstance(b, Dataflow):
                pts = self.dataflow(b, number, local)
                for other in grids:
                    if pts & other:
                        raise _err("unsupported", f"phase {number}: overlapping Dataflow grids at PE "
                                                  f"{sorted(pts & other)}; Dataflow subgrids must be disjoint")
                grids.append(pts)
            elif not isinstance(b, Compute):
                raise _err("unsupported", f"{type(b).__name__} inside a Phase")
        streams = {**self.globals, **local}
        owner: dict = {}
        for b in body:
            if not isinstance(b, Compute):
                continue
            coords = self.coords(b.coords, "Compute")
            for n in coords:
                if n in streams:
                    raise _err("invalid", f"Compute coordinate {n!r} shadows a stream")
            pts = self.grid_points(b.grid, f"phase {number} Compute")
            self.body(b.body, {coords[0]: COORD, coords[1]: COORD}, streams, set())
            for pe in sorted(pts, key=self.pe_index.__getitem__):
                if pe in owner:
                    raise _err("invalid", f"PE {pe} has two Compute blocks in phase {number}")
                owner[pe] = b
                self.tasks[pe].append(Task(number, pe, coords, streams, b.body))

    # ------------------------------------------------------------ statements
    def fresh(self, i: Id, scope: dict, streams: dict, dones: set) -> str:
        n = _id0(i)
        if n in scope or n in self.fields or n in streams or n in dones:
            raise _err("invalid", f"{n!r} shadows a name in scope")
        return n

    def stream(self, e, streams: dict) -> StreamInfo:
        if isinstance(e, EVar) and _id0(e.id) in streams:
            return streams[e.id.name]
        raise _err("invalid", "send/receive target is not a declared stream in scope")

    def done(self, d: Id | None, scope: dict, streams: dict, dones: set) -> None:
        if d is not None:
            dones.add(self.fresh(d, scope, streams, dones))

    def loop_index(self, ids: tuple, ranges: tuple, scope: dict, streams: dict, dones: set) -> str:
        if len(ids) != 1 or len(ranges) != 1:
            raise _err("unsupported", "loops must have exactly one index and one range")
        if ids[0].typ != Scalar("I32"):
            raise _err("invalid", f"loop index {ids[0].ident.name!r} is not i32")
        r = ranges[0]
        if not isinstance(r, Range) or r.stop is None:
            raise _err("invalid", "loop range must be start:stop[:step]")
        for x in (r.start, r.stop, r.stride):
            if x is not None and self.kind(x, scope) != INT:
                raise _err("invalid", "loop bounds must be integer expressions")
            if x is not None and _literal_int(x) is None:
                raise _err("unsupported", "loop bounds must be constant integer expressions; SpaDA emit_for "
                                          "evaluates bounds at lowering and cannot emit variable bounds")
        return self.fresh(ids[0].ident, scope, streams, dones)

    def body(self, ss: tuple, scope: dict, streams: dict, dones: set) -> None:
        for n, s in enumerate(ss):
            self.statement(s, scope, streams, dones)
            d = getattr(s, "done", None)
            if d is not None and not isinstance(s, Await):
                nxt = ss[n + 1] if n + 1 < len(ss) else None
                if not isinstance(nxt, Await) or nxt.done != d:
                    raise _err("unsupported", f"completion {d.name!r} is not awaited by the next statement "
                                              "(SpadaRaces.race_free)")

    def map_body(self, k: str, body: tuple) -> None:
        """``SpadaRaces.map_ok``: element-wise stores and reads at the map index only."""
        def ok(e) -> bool:
            match e:
                case EVar(Id(n)):
                    return n == k
                case Constant() | EParam():
                    return True
                case Unary(_, a):
                    return ok(a)
                case Binary(a, _, b):
                    return ok(a) and ok(b)
                case Select(a, c, b) | FusedMultiplyAdd(a, c, b):
                    return ok(a) and ok(c) and ok(b)
                case Slice(_, (EVar(Id(n)),)):
                    return n == k
            return False
        for s in body:
            match s:
                case Assign(Slice(_, (EVar(Id(n)),)), src) if n == k and ok(src):
                    pass
                case _:
                    raise _err("unsupported", f"map body statement must be x[{k}] = f(y[{k}], constants) "
                                              "(SpadaRaces.map_ok); use for")

    def statement(self, s, scope: dict, streams: dict, dones: set) -> None:
        match s:
            case Assign(dst, src):
                if self.kind(src, scope) != DATA:
                    raise _err("invalid", "assignment of an integer value to f32 storage")
                match dst:
                    case Slice(arr, idx):
                        self.array(arr, scope)
                        if len(idx) != 1 or self.kind(idx[0], scope) != INT:
                            raise _err("invalid", f"store to {arr.name!r} needs one integer index")
                        i0 = idx[0]
                        loop_var = isinstance(i0, EVar) and scope.get(_id0(i0.id)) == LOOP
                        if not loop_var and _literal_int(i0) is None:
                            raise _err("unsupported", f"store to {arr.name!r} has an index SpaDA emit_assignment "
                                                      "cannot lower; use a literal, a bare loop index, or "
                                                      "arithmetic on literals")
                    case EVar(i):
                        n = _id0(i)
                        f = self.fields.get(n)
                        if n in scope or f is None or not f.scalar:
                            raise _err("invalid", f"assignment target {n!r} is not a scalar field")
                    case _:
                        raise _err("invalid", "assignment target must be a scalar field or an array element")
            case Send(p, c, d):
                self.stream(c, streams)
                if isinstance(p, EVar) and _id0(p.id) not in scope:
                    self.array(p.id, scope)
                elif self.kind(p, scope) != DATA:
                    raise _err("invalid", "send payload must be f32 data")
                self.done(d, scope, streams, dones)
            case Receive(dst, c, d):
                self.stream(c, streams)
                if not isinstance(dst, EVar):
                    raise _err("unsupported", "receive destination must be a whole array field")
                self.array(dst.id, scope)
                self.done(d, scope, streams, dones)
            case Foreach(ids, ranges, el, c, body, d):
                k = self.loop_index(ids, ranges, scope, streams, dones)
                self.stream(c, streams)
                if el.typ != Scalar("F32"):
                    raise _err("invalid", f"foreach element {el.ident.name!r} is not f32")
                x = self.fresh(el.ident, scope, streams, dones)
                if x == k:
                    raise _err("invalid", f"foreach binds {k!r} twice")
                self.body(body, {**scope, k: LOOP, x: DATA}, streams, set(dones))
                self.done(d, scope, streams, dones)
            case Map(ids, ranges, body, d):
                k = self.loop_index(ids, ranges, scope, streams, dones)
                self.body(body, {**scope, k: LOOP}, streams, set(dones))
                self.map_body(k, body)
                self.done(d, scope, streams, dones)
            case For(ids, ranges, body):
                k = self.loop_index(ids, ranges, scope, streams, dones)
                self.body(body, {**scope, k: LOOP}, streams, set(dones))
            case Async():
                raise _err("unsupported", "async blocks (SpadaRaces.race_free)")
            case Await(d):
                if _id0(d) not in dones:
                    raise _err("invalid", f"await of unknown completion {d.name!r}")
            case AwaitAll():
                pass
            case Close():
                raise _err("unsupported", "close statements")
            case other:
                raise _err("unsupported", f"statement {type(other).__name__}")

    # ------------------------------------------------------------ schedule
    def schedule(self) -> list[tuple[int, int]]:
        mem = {
            pe: {
                f.name: [self.abi.field(f.name).initialized_on_entry if f.external else False] * f.length
                for f in self.fields.values()
            }
            for pe in self.pes
        }
        store: dict = {}
        events: dict = {pe: [] for pe in self.pes}
        pc = {pe: 0 for pe in self.pes}
        memo: dict = {}
        steps = [0]
        order: list[tuple[int, int]] = []
        while True:
            pending = sorted((pe for pe in self.pes if pc[pe] < len(self.tasks[pe])),
                             key=lambda pe: (self.tasks[pe][pc[pe]].phase, self.pe_index[pe]))
            if not pending:
                break
            for pe in pending:
                if pe in memo and store.get(memo[pe][0], 0) <= memo[pe][1]:
                    continue
                run = _Run(self, self.tasks[pe][pc[pe]], {n: v[:] for n, v in mem[pe].items()}, dict(store), steps)
                try:
                    run.task()
                except _Blocked as b:
                    memo[pe] = (b.chan, store.get(b.chan, 0), b)
                    continue
                mem[pe], store = run.mem, run.store
                events[pe] += run.events
                memo.pop(pe, None)
                pc[pe] += 1
                order.append(pe)
                break
            else:
                waits = "; ".join(
                    f"PE {pe} phase {self.tasks[pe][pc[pe]].phase} needs {memo[pe][2].need} more "
                    f"from {_chan(memo[pe][0])} (has {memo[pe][2].have})" for pe in pending)
                raise _err("stuck", f"no task can run to completion: {waits}")
        left = {ch: n for ch, n in store.items() if n}
        if left:
            raise _err("undrained", "; ".join(f"{_chan(ch)} keeps {n} values" for ch, n in sorted(left.items())))
        if not order:
            raise _err("invalid", "no PE runs any Compute block")
        _rendezvous(events, self.pes)
        return order


def _rendezvous(events: dict, pes: tuple[tuple[int, int], ...]) -> None:
    """``SpadaDeadlock.check``: drain per-PE event runs by matching send/receive heads.

    Events are run-length encoded ``[send?, chan, count]``. The system is
    confluent, so any maximal matching order decides deadlock freedom.
    """
    runs = {pe: [r[:] for r in evs] for pe, evs in events.items()}
    head = {pe: 0 for pe in pes}
    progress = True
    while progress:
        progress = False
        for pe in pes:
            if head[pe] == len(runs[pe]):
                continue
            send, ch, n = runs[pe][head[pe]]
            if not send:
                continue
            rx = next((q for q in pes if q != pe and head[q] < len(runs[q])
                       and runs[q][head[q]][:2] == [False, ch]), None)
            if rx is None:
                continue
            m = runs[rx][head[rx]][2]
            k = min(n, m)
            for q, r, left in ((pe, runs[pe][head[pe]], n - k), (rx, runs[rx][head[rx]], m - k)):
                r[2] = left
                if not left:
                    head[q] += 1
            progress = True
    stuck = [pe for pe in pes if head[pe] < len(runs[pe])]
    if stuck:
        desc = "; ".join(f"PE {pe} waits to {'send on' if runs[pe][head[pe]][0] else 'receive from'} "
                         f"{_chan(runs[pe][head[pe]][1])}" for pe in stuck)
        raise _err("deadlock", f"zero-capacity rendezvous deadlocks (SpadaDeadlock.kernel_check): {desc}")


def _chan(ch) -> str:
    phase, s, sender = ch
    return f"stream {s!r} of phase {phase} from PE {sender}"


class _Run:
    """One task against a PE memory of initialization flags and channel counts."""

    def __init__(self, checker: _Checker, task: Task | None, mem: dict, store: dict, steps: list):
        self.c, self.t, self.mem, self.store, self.steps = checker, task, mem, store, steps
        self.events: list = []  # [is_send, channel, count] runs, in program order

    def record(self, send: bool, ch, n: int) -> None:
        if self.events and self.events[-1][0] == send and self.events[-1][1] == ch:
            self.events[-1][2] += n
        else:
            self.events.append([send, ch, n])

    def tick(self) -> None:
        self.steps[0] += 1
        if self.steps[0] > MAX_STEPS:
            raise _err("resource", f"more than {MAX_STEPS} statement executions")

    def task(self) -> None:
        t = self.t
        self.stmts(t.body, {t.coords[0]: t.pe[0], t.coords[1]: t.pe[1]})

    def where(self) -> str:
        return f"PE {self.t.pe} phase {self.t.phase}" if self.t else "static expression"

    def ev(self, e, env: dict):
        match e:
            case EVar(Id(n)):
                if n in env:
                    return env[n]
                if not self.mem[n][0]:
                    raise _err("uninitialized", f"{self.where()} reads {n!r} before writing it")
                return _D
            case Constant(_, Integer(z)):
                return z
            case Constant(_, BooleanValue(b)):
                return int(b)
            case Constant(_, FloatBits()):
                return _D
            case Unary(_, v):
                return self.int(-self.ev(v, env))
            case Binary(a, op, b):
                u, w = self.ev(a, env), self.ev(b, env)
                return _D if u is _D else self.int(self.zbinary(op, u, w))
            case Select(a, c, b):
                return self.ev(b, env) if self.ev(c, env) == 0 else self.ev(a, env)
            case FusedMultiplyAdd(a, b, c):
                for x in (a, b, c):
                    self.ev(x, env)
                return _D
            case Slice(Id(n), (i,)):
                k = self.ev(i, env)
                flags = self.mem[n]
                if not 0 <= k < len(flags):
                    raise _err("invalid", f"{self.where()} indexes {n!r} (length {len(flags)}) at {k}")
                if not flags[k]:
                    raise _err("uninitialized", f"{self.where()} reads {n}[{k}] before writing it")
                return _D
        raise AssertionError(e)

    def int(self, v: int) -> int:
        if not I32_MIN <= v <= I32_MAX:
            raise _err("invalid", f"{self.where()} integer value {v} overflows i32")
        return v

    def zbinary(self, op: str, u: int, w: int) -> int:
        match op:
            case "Plus":
                return u + w
            case "Minus":
                return u - w
            case "Times":
                return u * w
            case "Divide" | "Modulo":
                # Z.div/Z.modulo floor while the target truncates; only
                # nonnegative operands mean the same thing on both.
                if w <= 0 or u < 0:
                    raise _err("unsupported", f"{self.where()} integer {op} of {u} by {w}")
                return u // w if op == "Divide" else u % w
            case "Equal":
                return int(u == w)
            case "NotEqual":
                return int(u != w)
            case "Less":
                return int(u < w)
            case "LessEqual":
                return int(u <= w)
            case "Greater":
                return int(u > w)
            case "GreaterEqual":
                return int(u >= w)
            case "LogicalAnd":
                return int(u != 0 and w != 0)
            case "LogicalOr":
                return int(u != 0 or w != 0)
        raise AssertionError(op)

    def values(self, r: Range, env: dict) -> range:
        lo, hi = self.ev(r.start, env), self.ev(r.stop, env)
        st = 1 if r.stride is None else self.ev(r.stride, env)
        if st <= 0:
            raise _err("invalid", f"{self.where()} loop step {st} is not positive")
        count = max(0, (hi - lo + st - 1) // st)
        return range(lo, lo + count * st, st)

    def take(self, ch, n: int) -> None:
        have = self.store.get(ch, 0)
        if have < n:
            raise _Blocked(ch, n, have)
        self.store[ch] = have - n
        self.record(False, ch, n)

    def incoming(self, e) -> tuple:
        s = self.t.streams[e.id.name]
        pe = self.t.pe
        sender = (pe[0] - s.dx, pe[1] - s.dy)
        if sender not in s.points or pe not in s.points:
            raise _err("invalid", f"{self.where()} receives on {s.name!r} from {sender}, "
                                  f"outside its Dataflow grid {sorted(s.points)}")
        return (self.t.phase, s.name, sender)

    def outgoing(self, e) -> tuple:
        s = self.t.streams[e.id.name]
        pe = self.t.pe
        if pe not in s.points or (pe[0] + s.dx, pe[1] + s.dy) not in s.points:
            raise _err("invalid", f"{self.where()} sends on {s.name!r} to "
                                  f"{(pe[0] + s.dx, pe[1] + s.dy)}, outside its Dataflow grid {sorted(s.points)}")
        return (self.t.phase, s.name, pe)

    def stmts(self, ss: tuple, env: dict) -> None:
        for s in ss:
            self.stmt(s, env)

    def stmt(self, s, env: dict) -> None:
        self.tick()
        match s:
            case Assign(Slice(Id(n), (i,)), src):
                k = self.ev(i, env)
                self.ev(src, env)
                flags = self.mem[n]
                if not 0 <= k < len(flags):
                    raise _err("invalid", f"{self.where()} stores to {n!r} (length {len(flags)}) at {k}")
                flags[k] = True
            case Assign(EVar(Id(n)), src):
                self.ev(src, env)
                self.mem[n][0] = True
            case Send(p, c, _):
                if isinstance(p, EVar) and p.id.name not in env:
                    flags = self.mem[p.id.name]
                    if not all(flags):
                        raise _err("uninitialized", f"{self.where()} sends {p.id.name!r} at element "
                                                    f"{flags.index(False)} before writing it")
                    n = len(flags)
                else:
                    self.ev(p, env)
                    n = 1
                ch = self.outgoing(c)
                self.store[ch] = self.store.get(ch, 0) + n
                self.record(True, ch, n)
            case Receive(EVar(Id(n)), c, _):
                flags = self.mem[n]
                self.take(self.incoming(c), len(flags))
                flags[:] = [True] * len(flags)
            case Foreach((Typed(_, Id(k)),), (r,), Typed(_, Id(x)), c, body, _):
                ch = self.incoming(c)
                for z in self.values(r, env):
                    self.tick()
                    self.take(ch, 1)
                    self.stmts(body, {**env, k: z, x: _D})
            case Map((Typed(_, Id(k)),), (r,), body, _) | For((Typed(_, Id(k)),), (r,), body):
                for z in self.values(r, env):
                    self.tick()
                    self.stmts(body, {**env, k: z})
            case Await() | AwaitAll():
                pass
            case _:
                raise AssertionError(s)


def check(kernel: Kernel, abi: GridABI) -> list[tuple[int, int]]:
    if not isinstance(abi, GridABI):
        raise ValueError(f"abi must be a GridABI, got {abi!r}")
    checker = _Checker(kernel, abi)
    checker.check_structure()
    return checker.schedule()
