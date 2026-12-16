"""Lossless decoding of ``Spada.export`` JSON into a typed mirror of ``Spada.kernel``.

The decoder is the exact inverse of ``SpadaIR.v``'s ``encode_kernel`` up to
one canonicalization: a ``Phase`` is rebuilt as its place, dataflow, compute
and meta blocks in that order, which is the only order ``encode_block`` can
express. Every node must carry exactly the keys the encoder writes, every
string that becomes a Gallina string literal must be a safe identifier, and
every number is bounded, so the printed Gallina term is built from
constructors and literals only and cannot carry injected text.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any

PREFIX = "SpatialCSL.SpadaIR.Spada."
KERNEL_TYPE = PREFIX + "kernel"
# Only notations are imported, for string, Z and nat literals; every
# constructor in the term is fully qualified.
PRELUDE = "From Stdlib Require Import (notations) Strings.String ZArith.BinInt."

MAX_DEPTH = 64
MAX_NODES = 2_000_000
MAX_ABS_Z = 1 << 64
MAX_VERSION = 255
NAME = re.compile(r"[A-Za-z][A-Za-z0-9_]{0,63}", re.ASCII)
# Words a safe identifier must not be: Gallina-adjacent and CSL/Zig keywords,
# builtin type names and names the SpaDA lowering reserves.
RESERVED = frozenset("""
    const var fn task comptime param export extern return if else while for
    and or not true false null undefined struct enum union switch break
    continue defer try catch orelse pub inline noinline align callconv
    linksection threadlocal volatile allowzero anytype anyframe async await
    resume suspend nosuspend error opaque packed test unreachable usingnamespace
    asm errdefer bool void type noreturn anyerror anyopaque color
    i8 i16 i32 i64 i128 u8 u16 u32 u64 u128 f16 f32 f64 f128
    data_task_id local_task_id control_task_id dsd mem1d_dsd mem4d_dsd
    fabin_dsd fabout_dsd main memcpy sys_mod layout
""".split())


class IRError(ValueError):
    """An IR value outside the accepted language or the supported subset.

    ``kind`` is one of ``malformed``, ``unsafe``, ``unsupported``, ``abi``,
    ``invalid``, ``uninitialized``, ``resource``, ``stuck``, ``undrained`` or
    ``deadlock``.
    """

    def __init__(self, kind: str, message: str):
        super().__init__(f"{kind}: {message}")
        self.kind = kind


# ---------------------------------------------------------------- AST mirror
# Class and field names follow the Gallina constructors and record fields.

SCALARS = {"i8": "I8", "i16": "I16", "i32": "I32", "u8": "U8", "u16": "U16",
           "u32": "U32", "f16": "F16", "f32": "F32", "f64": "F64", "bool": "Bool"}
UNARY = {"+": "Positive", "-": "Negative", "not": "LogicalNot", "~": "BitNot"}
BINARY = {"+": "Plus", "-": "Minus", "*": "Times", "/": "Divide", "%": "Modulo",
          "==": "Equal", "!=": "NotEqual", "<": "Less", "<=": "LessEqual",
          ">": "Greater", ">=": "GreaterEqual", "<<": "ShiftLeft", ">>": "ShiftRight",
          "&": "BitAnd", "|": "BitOr", "^": "BitXor", "and": "LogicalAnd",
          "or": "LogicalOr", "**": "Power"}
SCALAR_NAME = {v: k for k, v in SCALARS.items()}
UNARY_NAME = {v: k for k, v in UNARY.items()}
BINARY_NAME = {v: k for k, v in BINARY.items()}


def _node(cls):
    return dataclass(frozen=True, slots=True)(cls)


@_node
class Id:
    name: str
    version: int


@_node
class Integer:
    z: int


@_node
class FloatBits:
    bits: int


@_node
class BooleanValue:
    value: bool


@_node
class EVar:
    id: Id


@_node
class Constant:
    ty: str
    v: Any


@_node
class EParam:
    param: str
    value: int | None


@_node
class Unary:
    op: str
    value: Any


@_node
class Binary:
    a: Any
    op: str
    b: Any


@_node
class Select:
    yes: Any
    condition: Any
    no: Any


@_node
class FusedMultiplyAdd:
    a: Any
    b: Any
    c: Any


@_node
class Slice:
    array: Id
    indices: tuple


@_node
class Range:
    start: Any
    stop: Any
    stride: Any


@_node
class Scalar:
    ty: str


@_node
class Stream:
    ty: str
    bound: Any


@_node
class Array:
    base: Any
    shape: tuple


@_node
class Typed:
    typ: Any
    ident: Id


@_node
class Grid:
    xrange: Any
    yrange: Any


@_node
class Field:
    field_type: Any
    field_id: Id
    external: bool


@_node
class AutoChannel:
    pass


@_node
class Channel:
    number: Any


@_node
class AutoHops:
    pass


@_node
class Hops:
    offsets: tuple


@_node
class Route:
    route_hops: Any
    route_channel: Any


@_node
class Relative:
    dx: Any
    dy: Any
    route: Route


@_node
class Multicast:
    dx: Any
    dy: Any
    route: Route


@_node
class ExternalInput:
    route: Route


@_node
class ExternalOutput:
    route: Route


@_node
class StreamDecl:
    stream_type: Any
    stream_id: Id
    source: Any


@_node
class Assign:
    destination: Any
    source: Any


@_node
class Send:
    payload: Any
    stream: Any
    done: Id | None


@_node
class Receive:
    destination: Any
    stream: Any
    done: Id | None


@_node
class Close:
    stream: Any
    done: Id | None


@_node
class Foreach:
    indices: tuple
    ranges: tuple
    element: Typed
    stream: Any
    body: tuple
    done: Id | None


@_node
class Map:
    indices: tuple
    ranges: tuple
    body: tuple
    done: Id | None


@_node
class For:
    indices: tuple
    ranges: tuple
    body: tuple


@_node
class Async:
    body: tuple
    done: Id | None


@_node
class Await:
    done: Id


@_node
class AwaitAll:
    pass


@_node
class Place:
    coords: tuple
    grid: Grid
    fields: tuple


@_node
class Dataflow:
    coords: tuple
    grid: Grid
    streams: tuple


@_node
class Compute:
    coords: tuple
    grid: Grid
    body: tuple


@_node
class Phase:
    body: tuple


@_node
class MetaFor:
    indices: tuple
    ranges: tuple
    body: tuple


@_node
class Argument:
    argument_type: Any
    argument_id: Id
    readonly: bool
    writeonly: bool
    compiletime: bool


@_node
class Kernel:
    kernel_name: str
    parameters: tuple  # of (str, int | None)
    arguments: tuple
    blocks: tuple


# ---------------------------------------------------------------- decoding

class _Decoder:
    def __init__(self) -> None:
        self.nodes = 0

    def fail(self, message: str) -> IRError:
        return IRError("malformed", message)

    def obj(self, value: Any, tag: str, keys: tuple[str, ...]) -> dict:
        self.nodes += 1
        if self.nodes > MAX_NODES:
            raise IRError("resource", f"more than {MAX_NODES} IR nodes")
        if type(value) is not dict or value.get("$node") != tag:
            raise self.fail(f"expected {tag} node, got {_describe(value)}")
        if set(value) != {"$node", *keys} or len(value) != len(keys) + 1:
            raise self.fail(f"{tag} node has keys {sorted(value)}, expected {sorted(('$node',) + keys)}")
        return value

    def tag(self, value: Any) -> str:
        if type(value) is not dict or type(value.get("$node")) is not str:
            raise self.fail(f"expected an IR node, got {_describe(value)}")
        return value["$node"]

    def seq(self, value: Any, what: str) -> list:
        if type(value) is not list:
            raise self.fail(f"expected a list of {what}, got {_describe(value)}")
        return value

    def boolean(self, value: Any) -> bool:
        if type(value) is not bool:
            raise self.fail(f"expected a boolean, got {_describe(value)}")
        return value

    def z(self, value: Any) -> int:
        if type(value) is not int:
            raise self.fail(f"expected an integer, got {_describe(value)}")
        if abs(value) >= MAX_ABS_Z:
            raise IRError("resource", f"integer literal {value} exceeds 2^64 in magnitude")
        return value

    def name(self, value: Any) -> str:
        if type(value) is not str:
            raise self.fail(f"expected a name, got {_describe(value)}")
        return safe_name(value)

    def scalar(self, value: Any) -> str:
        v = self.obj(value, "$scalar", ("name",))
        if v["name"] not in SCALARS:
            raise self.fail(f"unknown scalar type {v['name']!r}")
        return SCALARS[v["name"]]

    def ident(self, value: Any) -> Id:
        v = self.obj(value, "Identifier", ("name", "version"))
        version = v["version"]
        if type(version) is not int or not 0 <= version <= MAX_VERSION:
            raise self.fail(f"identifier version must be an integer in [0, {MAX_VERSION}]")
        return Id(self.name(v["name"]), version)

    def option(self, value: Any, decode):
        return None if value is None else decode(value)

    def expression(self, value: Any, depth: int) -> Any:
        if depth > MAX_DEPTH:
            raise IRError("resource", f"expression nesting exceeds {MAX_DEPTH}")
        if self.tag(value) == "RangeExpression":
            return self.range(value, depth)
        return self.inner(self.obj(value, "Expression", ("value",))["value"], depth)

    def range(self, value: Any, depth: int) -> Range:
        v = self.obj(value, "RangeExpression", ("start", "stop", "step"))
        sub = lambda x: self.expression(x, depth + 1)
        return Range(sub(v["start"]), self.option(v["stop"], sub), self.option(v["step"], sub))

    def operand(self, value: Any, depth: int) -> Any:
        """Inverse of ``encode_operand``: the unwrapped ``Expression`` value."""
        if depth > MAX_DEPTH:
            raise IRError("resource", f"expression nesting exceeds {MAX_DEPTH}")
        if self.tag(value) == "RangeExpression":
            return self.range(value, depth)
        return self.inner(value, depth)

    def inner(self, value: Any, depth: int) -> Any:
        tag = self.tag(value)
        sub = lambda x: self.expression(x, depth + 1)
        if tag == "Identifier":
            return EVar(self.ident(value))
        if tag == "Parameter":
            p = self.param(value)
            return EParam(*p)
        if tag == "ConstantLiteral":
            v = self.obj(value, "ConstantLiteral", ("value", "dtype"))
            ty = self.scalar(v["dtype"])
            raw = v["value"]
            if type(raw) is bool:
                return Constant(ty, BooleanValue(raw))
            if type(raw) is int:
                return Constant(ty, Integer(self.z(raw)))
            bits = self.obj(raw, "$float_bits", ("type", "bits"))
            if bits["type"] != SCALAR_NAME[ty]:
                raise self.fail(f"float bits typed {bits['type']!r} in a {SCALAR_NAME[ty]} constant")
            return Constant(ty, FloatBits(self.z(bits["bits"])))
        if tag == "UnaryOperator":
            v = self.obj(value, tag, ("op", "value"))
            if v["op"] not in UNARY:
                raise self.fail(f"unknown unary operator {v['op']!r}")
            return Unary(UNARY[v["op"]], sub(v["value"]))
        if tag == "BinaryOperator":
            v = self.obj(value, tag, ("left", "op", "right"))
            if v["op"] not in BINARY:
                raise self.fail(f"unknown binary operator {v['op']!r}")
            return Binary(sub(v["left"]), BINARY[v["op"]], sub(v["right"]))
        if tag == "TernaryOperator":
            v = self.obj(value, tag, ("if_true", "cond", "if_false"))
            return Select(sub(v["if_true"]), sub(v["cond"]), sub(v["if_false"]))
        if tag == "MultiplyAccumulateOperator":
            v = self.obj(value, tag, ("a", "b", "c"))
            return FusedMultiplyAdd(sub(v["a"]), sub(v["b"]), sub(v["c"]))
        if tag == "ArraySlice":
            v = self.obj(value, tag, ("array", "indices"))
            return Slice(self.ident(v["array"]),
                         tuple(sub(i) for i in self.seq(v["indices"], "indices")))
        raise self.fail(f"unknown expression node {tag!r}")

    def param(self, value: Any) -> tuple[str, int | None]:
        v = self.obj(value, "Parameter", ("name", "value"))
        return (self.name(v["name"]), self.option(v["value"], self.z))

    def dtype(self, value: Any, depth: int = 0) -> Any:
        if depth > MAX_DEPTH:
            raise IRError("resource", f"type nesting exceeds {MAX_DEPTH}")
        tag = self.tag(value)
        if tag == "$scalar":
            return Scalar(self.scalar(value))
        if tag == "StreamType":
            v = self.obj(value, tag, ("element_type", "buffer_size"))
            return Stream(self.scalar(v["element_type"]),
                          self.option(v["buffer_size"], lambda x: self.expression(x, depth + 1)))
        if tag == "ArrayType":
            v = self.obj(value, tag, ("base_type", "shape"))
            return Array(self.dtype(v["base_type"], depth + 1),
                         tuple(self.expression(x, depth + 1) for x in self.seq(v["shape"], "dimensions")))
        raise self.fail(f"unknown type node {tag!r}")

    def typed(self, value: Any, depth: int = 0) -> Typed:
        v = self.obj(value, "TypedIdentifier", ("dtype", "identifier"))
        return Typed(self.dtype(v["dtype"], depth + 1), self.ident(v["identifier"]))

    def typeds(self, value: Any, depth: int = 0) -> tuple:
        return tuple(self.typed(x, depth + 1) for x in self.seq(value, "typed identifiers"))

    def exprs(self, value: Any, depth: int = 0) -> tuple:
        return tuple(self.expression(x, depth + 1) for x in self.seq(value, "expressions"))

    def grid(self, value: Any, depth: int = 0) -> Grid:
        v = self.obj(value, "SubgridExpression", ("x_range", "y_range"))
        return Grid(self.expression(v["x_range"], depth + 1), self.expression(v["y_range"], depth + 1))

    def field(self, value: Any, depth: int = 0) -> Field:
        v = self.obj(value, "FieldDeclaration", ("dtype", "field_name", "is_extern"))
        return Field(self.dtype(v["dtype"], depth + 1), self.ident(v["field_name"]), self.boolean(v["is_extern"]))

    def route(self, value: Any, depth: int = 0) -> Route:
        v = self.obj(value, "RoutingDeclaration", ("hops", "channel"))
        if v["hops"] == "auto":
            hops = AutoHops()
        else:
            offsets = []
            for hop in self.seq(v["hops"], "routing hops"):
                h = self.obj(hop, "RoutingHop", ("offset",))
                t = self.obj(h["offset"], "$tuple", ("items",))
                items = self.seq(t["items"], "offset coordinates")
                if len(items) != 2:
                    raise self.fail("routing hop offset must have two coordinates")
                offsets.append((self.z(items[0]), self.z(items[1])))
            hops = Hops(tuple(offsets))
        channel = AutoChannel() if v["channel"] == "auto" else Channel(self.expression(v["channel"], depth + 1))
        return Route(hops, channel)

    def source(self, value: Any, depth: int = 0) -> Any:
        tag = self.tag(value)
        if tag in ("RelativeStreamDeclaration", "MulticastRangeStreamDeclaration"):
            v = self.obj(value, tag, ("dx", "dy", "routing"))
            cls = Relative if tag == "RelativeStreamDeclaration" else Multicast
            return cls(self.expression(v["dx"], depth + 1), self.expression(v["dy"], depth + 1),
                       self.route(v["routing"], depth + 1))
        if tag == "ExternStreamDeclaration":
            v = self.obj(value, tag, ("direction", "routing"))
            if v["direction"] == "in":
                return ExternalInput(self.route(v["routing"], depth + 1))
            if v["direction"] == "out":
                return ExternalOutput(self.route(v["routing"], depth + 1))
            raise self.fail(f"unknown extern stream direction {v['direction']!r}")
        raise self.fail(f"unknown stream source node {tag!r}")

    def stream(self, value: Any, depth: int = 0) -> StreamDecl:
        v = self.obj(value, "StreamDeclaration", ("dtype", "stream_name", "stream"))
        return StreamDecl(self.dtype(v["dtype"], depth + 1), self.ident(v["stream_name"]),
                          self.source(v["stream"], depth + 1))

    def completion(self, value: Any) -> Id | None:
        if value is None:
            return None
        return self.ident(self.obj(value, "Completion", ("name",))["name"])

    def statements(self, value: Any, depth: int) -> tuple:
        if depth > MAX_DEPTH:
            raise IRError("resource", f"statement nesting exceeds {MAX_DEPTH}")
        return tuple(self.statement(s, depth + 1) for s in self.seq(value, "statements"))

    def statement(self, value: Any, depth: int) -> Any:
        if depth > MAX_DEPTH:
            raise IRError("resource", f"statement nesting exceeds {MAX_DEPTH}")
        tag = self.tag(value)
        op = lambda x: self.operand(x, depth + 1)
        if tag == "AssignmentStatement":
            v = self.obj(value, tag, ("destination", "source"))
            return Assign(op(v["destination"]), self.expression(v["source"], depth + 1))
        if tag == "SendStatement":
            v = self.obj(value, tag, ("local_array", "stream_name", "completion_name"))
            return Send(op(v["local_array"]), op(v["stream_name"]), self.completion(v["completion_name"]))
        if tag == "ReceiveStatement":
            v = self.obj(value, tag, ("local_array", "stream_name", "completion_name"))
            return Receive(op(v["local_array"]), op(v["stream_name"]), self.completion(v["completion_name"]))
        if tag == "CloseStatement":
            v = self.obj(value, tag, ("stream_name", "completion_name"))
            return Close(op(v["stream_name"]), self.completion(v["completion_name"]))
        if tag == "ForeachStatement":
            v = self.obj(value, tag, ("variables", "parameter_range", "stream_variable",
                                      "receive_stream", "body", "completion_name"))
            gen = self.obj(v["receive_stream"], "ReceiveGenerator", ("stream_name",))
            return Foreach(self.typeds(v["variables"], depth + 1), self.exprs(v["parameter_range"], depth + 1),
                           self.typed(v["stream_variable"], depth + 1), op(gen["stream_name"]),
                           self.statements(v["body"], depth + 1), self.completion(v["completion_name"]))
        if tag == "MapStatement":
            v = self.obj(value, tag, ("variables", "range_expression", "body", "completion_name"))
            return Map(self.typeds(v["variables"], depth + 1), self.exprs(v["range_expression"], depth + 1),
                       self.statements(v["body"], depth + 1), self.completion(v["completion_name"]))
        if tag == "ForStatement":
            v = self.obj(value, tag, ("variables", "range_expression", "body"))
            return For(self.typeds(v["variables"], depth + 1), self.exprs(v["range_expression"], depth + 1),
                       self.statements(v["body"], depth + 1))
        if tag == "AsyncBlock":
            v = self.obj(value, tag, ("body", "completion_name"))
            return Async(self.statements(v["body"], depth + 1), self.completion(v["completion_name"]))
        if tag == "AwaitCompletionStatement":
            v = self.obj(value, tag, ("completion_name",))
            return Await(self.ident(v["completion_name"]))
        if tag == "AwaitAllStatement":
            self.obj(value, tag, ())
            return AwaitAll()
        raise self.fail(f"unknown statement node {tag!r}")

    def blocks(self, value: Any, depth: int) -> tuple:
        if depth > MAX_DEPTH:
            raise IRError("resource", f"block nesting exceeds {MAX_DEPTH}")
        return tuple(self.block(b, depth + 1) for b in self.seq(value, "blocks"))

    def block(self, value: Any, depth: int) -> Any:
        if depth > MAX_DEPTH:
            raise IRError("resource", f"block nesting exceeds {MAX_DEPTH}")
        tag = self.tag(value)
        if tag == "PlaceBlock":
            v = self.obj(value, tag, ("variables", "subgrid", "statements"))
            return Place(self.typeds(v["variables"], depth + 1), self.grid(v["subgrid"], depth + 1),
                         tuple(self.field(f, depth + 1) for f in self.seq(v["statements"], "fields")))
        if tag == "DataflowBlock":
            v = self.obj(value, tag, ("variables", "subgrid", "statements"))
            return Dataflow(self.typeds(v["variables"], depth + 1), self.grid(v["subgrid"], depth + 1),
                            tuple(self.stream(s, depth + 1) for s in self.seq(v["statements"], "streams")))
        if tag == "ComputeBlock":
            v = self.obj(value, tag, ("variables", "subgrid", "statements"))
            return Compute(self.typeds(v["variables"], depth + 1), self.grid(v["subgrid"], depth + 1),
                           self.statements(v["statements"], depth + 1))
        if tag == "Phase":
            groups = ("place", "dataflow", "compute", "metaprogramming_blocks")
            v = self.obj(value, tag, groups)
            expected = ("PlaceBlock", "DataflowBlock", "ComputeBlock", "MetaForBlock")
            body = []
            for group, member in zip(groups, expected):
                for b in self.seq(v[group], group):
                    if self.tag(b) != member:
                        raise self.fail(f"{self.tag(b)} in the {group} list of a Phase")
                    body.append(self.block(b, depth + 1))
            return Phase(tuple(body))
        if tag == "MetaForBlock":
            v = self.obj(value, tag, ("variables", "range_expression", "body"))
            return MetaFor(self.typeds(v["variables"], depth + 1), self.exprs(v["range_expression"], depth + 1),
                           self.blocks(v["body"], depth + 1))
        if tag == "$invalid_nested_phase":
            raise self.fail("nested Phase blocks")
        raise self.fail(f"unknown block node {tag!r}")

    def argument(self, value: Any) -> Argument:
        v = self.obj(value, "KernelArgument", ("dtype", "identifier", "readonly", "writeonly", "compiletime"))
        return Argument(self.dtype(v["dtype"], 1), self.ident(v["identifier"]), self.boolean(v["readonly"]),
                        self.boolean(v["writeonly"]), self.boolean(v["compiletime"]))

    def kernel(self, value: Any) -> Kernel:
        v = self.obj(value, "Kernel", ("name", "parameters", "arguments", "body"))
        return Kernel(self.name(v["name"]),
                      tuple(self.param(p) for p in self.seq(v["parameters"], "parameters")),
                      tuple(self.argument(a) for a in self.seq(v["arguments"], "arguments")),
                      self.blocks(v["body"], 0))


def _describe(value: Any) -> str:
    if type(value) is dict:
        return f"node {value.get('$node')!r}" if "$node" in value else "an untagged object"
    return type(value).__name__


def safe_name(name: str) -> str:
    if not NAME.fullmatch(name):
        raise IRError("unsafe", f"identifier {name[:80]!r} is not [A-Za-z][A-Za-z0-9_]{{0,63}}")
    if name in RESERVED:
        raise IRError("unsafe", f"identifier {name!r} is reserved")
    return name


def decode(ir: Any) -> Kernel:
    """Decode a parsed ``Spada.export`` JSON value; raise ``IRError`` otherwise."""
    return _Decoder().kernel(ir)


# ---------------------------------------------------------------- encoding
# A Python mirror of SpadaIR.v's encoders, for canonical hashing and checks.

def _n(tag: str, **fields: Any) -> dict:
    return {"$node": tag, **fields}


def _enc_id(i: Id) -> dict:
    return _n("Identifier", name=i.name, version=i.version)


def _enc_param(p: tuple) -> dict:
    return _n("Parameter", name=p[0], value=p[1])


def _enc_scalar(ty: str) -> dict:
    return _n("$scalar", name=SCALAR_NAME[ty])


def _enc_inner(e: Any) -> dict:
    match e:
        case EVar(i):
            return _enc_id(i)
        case EParam(p, v):
            return _enc_param((p, v))
        case Constant(ty, Integer(z)):
            return _n("ConstantLiteral", value=z, dtype=_enc_scalar(ty))
        case Constant(ty, BooleanValue(b)):
            return _n("ConstantLiteral", value=b, dtype=_enc_scalar(ty))
        case Constant(ty, FloatBits(bits)):
            return _n("ConstantLiteral", value=_n("$float_bits", type=SCALAR_NAME[ty], bits=bits),
                      dtype=_enc_scalar(ty))
        case Unary(op, v):
            return _n("UnaryOperator", op=UNARY_NAME[op], value=_enc_expr(v))
        case Binary(a, op, b):
            return _n("BinaryOperator", left=_enc_expr(a), op=BINARY_NAME[op], right=_enc_expr(b))
        case Select(a, c, b):
            return _n("TernaryOperator", if_true=_enc_expr(a), cond=_enc_expr(c), if_false=_enc_expr(b))
        case FusedMultiplyAdd(a, b, c):
            return _n("MultiplyAccumulateOperator", a=_enc_expr(a), b=_enc_expr(b), c=_enc_expr(c))
        case Slice(a, idx):
            return _n("ArraySlice", array=_enc_id(a), indices=[_enc_expr(i) for i in idx])
    raise AssertionError(e)


def _opt(f, x):
    return None if x is None else f(x)


def _enc_expr(e: Any) -> dict:
    if isinstance(e, Range):
        return _n("RangeExpression", start=_enc_expr(e.start), stop=_opt(_enc_expr, e.stop),
                  step=_opt(_enc_expr, e.stride))
    return _n("Expression", value=_enc_inner(e))


def _enc_operand(e: Any) -> dict:
    return _enc_expr(e) if isinstance(e, Range) else _enc_inner(e)


def _enc_type(t: Any) -> dict:
    match t:
        case Scalar(ty):
            return _enc_scalar(ty)
        case Stream(ty, n):
            return _n("StreamType", element_type=_enc_scalar(ty), buffer_size=_opt(_enc_expr, n))
        case Array(base, dims):
            return _n("ArrayType", base_type=_enc_type(base), shape=[_enc_expr(d) for d in dims])
    raise AssertionError(t)


def _enc_typed(v: Typed) -> dict:
    return _n("TypedIdentifier", dtype=_enc_type(v.typ), identifier=_enc_id(v.ident))


def _enc_grid(g: Grid) -> dict:
    return _n("SubgridExpression", x_range=_enc_expr(g.xrange), y_range=_enc_expr(g.yrange))


def _enc_route(r: Route) -> dict:
    hops = "auto" if isinstance(r.route_hops, AutoHops) else [
        _n("RoutingHop", offset=_n("$tuple", items=[x, y])) for x, y in r.route_hops.offsets]
    channel = "auto" if isinstance(r.route_channel, AutoChannel) else _enc_expr(r.route_channel.number)
    return _n("RoutingDeclaration", hops=hops, channel=channel)


def _enc_source(s: Any) -> dict:
    match s:
        case Relative(x, y, r):
            return _n("RelativeStreamDeclaration", dx=_enc_expr(x), dy=_enc_expr(y), routing=_enc_route(r))
        case Multicast(x, y, r):
            return _n("MulticastRangeStreamDeclaration", dx=_enc_expr(x), dy=_enc_expr(y),
                      routing=_enc_route(r))
        case ExternalInput(r):
            return _n("ExternStreamDeclaration", direction="in", routing=_enc_route(r))
        case ExternalOutput(r):
            return _n("ExternStreamDeclaration", direction="out", routing=_enc_route(r))
    raise AssertionError(s)


def _enc_done(d: Id | None) -> dict | None:
    return None if d is None else _n("Completion", name=_enc_id(d))


def _enc_stmt(s: Any) -> dict:
    body = lambda ss: [_enc_stmt(x) for x in ss]
    match s:
        case Assign(dst, src):
            return _n("AssignmentStatement", destination=_enc_operand(dst), source=_enc_expr(src))
        case Send(p, c, d):
            return _n("SendStatement", local_array=_enc_operand(p), stream_name=_enc_operand(c),
                      completion_name=_enc_done(d))
        case Receive(p, c, d):
            return _n("ReceiveStatement", local_array=_enc_operand(p), stream_name=_enc_operand(c),
                      completion_name=_enc_done(d))
        case Close(c, d):
            return _n("CloseStatement", stream_name=_enc_operand(c), completion_name=_enc_done(d))
        case Foreach(ids, ranges, el, c, ss, d):
            return _n("ForeachStatement", variables=[_enc_typed(i) for i in ids],
                      parameter_range=[_enc_expr(r) for r in ranges], stream_variable=_enc_typed(el),
                      receive_stream=_n("ReceiveGenerator", stream_name=_enc_operand(c)),
                      body=body(ss), completion_name=_enc_done(d))
        case Map(ids, ranges, ss, d):
            return _n("MapStatement", variables=[_enc_typed(i) for i in ids],
                      range_expression=[_enc_expr(r) for r in ranges], body=body(ss),
                      completion_name=_enc_done(d))
        case For(ids, ranges, ss):
            return _n("ForStatement", variables=[_enc_typed(i) for i in ids],
                      range_expression=[_enc_expr(r) for r in ranges], body=body(ss))
        case Async(ss, d):
            return _n("AsyncBlock", body=body(ss), completion_name=_enc_done(d))
        case Await(d):
            return _n("AwaitCompletionStatement", completion_name=_enc_id(d))
        case AwaitAll():
            return _n("AwaitAllStatement")
    raise AssertionError(s)


def _enc_block(b: Any) -> dict:
    match b:
        case Place(ids, g, fs):
            return _n("PlaceBlock", variables=[_enc_typed(i) for i in ids], subgrid=_enc_grid(g),
                      statements=[_n("FieldDeclaration", dtype=_enc_type(f.field_type),
                                     field_name=_enc_id(f.field_id), is_extern=f.external) for f in fs])
        case Dataflow(ids, g, ss):
            return _n("DataflowBlock", variables=[_enc_typed(i) for i in ids], subgrid=_enc_grid(g),
                      statements=[_n("StreamDeclaration", dtype=_enc_type(s.stream_type),
                                     stream_name=_enc_id(s.stream_id), stream=_enc_source(s.source))
                                  for s in ss])
        case Compute(ids, g, ss):
            return _n("ComputeBlock", variables=[_enc_typed(i) for i in ids], subgrid=_enc_grid(g),
                      statements=[_enc_stmt(s) for s in ss])
        case Phase(bs):
            if any(isinstance(x, Phase) for x in bs):
                return _n("$invalid_nested_phase")
            kinds = (("place", Place), ("dataflow", Dataflow), ("compute", Compute),
                     ("metaprogramming_blocks", MetaFor))
            return _n("Phase", **{k: [_enc_block(x) for x in bs if isinstance(x, cls)] for k, cls in kinds})
        case MetaFor(ids, ranges, bs):
            return _n("MetaForBlock", variables=[_enc_typed(i) for i in ids],
                      range_expression=[_enc_expr(r) for r in ranges], body=[_enc_block(x) for x in bs])
    raise AssertionError(b)


def encode(k: Kernel) -> dict:
    """Python mirror of ``Spada.encode_kernel``."""
    return _n("Kernel", name=k.kernel_name, parameters=[_enc_param(p) for p in k.parameters],
              arguments=[_n("KernelArgument", dtype=_enc_type(a.argument_type), identifier=_enc_id(a.argument_id),
                            readonly=a.readonly, writeonly=a.writeonly, compiletime=a.compiletime)
                         for a in k.arguments],
              body=[_enc_block(b) for b in k.blocks])


def export(k: Kernel) -> str:
    """The exact string ``Spada.export`` produces for ``k`` (names are ASCII-safe)."""
    return json.dumps(encode(k), separators=(",", ":"), ensure_ascii=True)


# ---------------------------------------------------------------- Gallina

_LIST = "Corelib.Init.Datatypes."


class _Printer:
    def __init__(self) -> None:
        self.out: list[str] = []

    def w(self, s: str) -> None:
        self.out.append(s)

    def ctor(self, name: str, *args) -> None:
        """``(Spada.name arg ...)`` where each arg is a thunk that prints itself."""
        if not args:
            self.w(PREFIX + name)
            return
        self.w("(" + PREFIX + name)
        for a in args:
            self.w(" ")
            a()
        self.w(")")

    def list(self, items, item) -> None:
        if not items:
            self.w(_LIST + "nil")
            return
        for x in items:
            self.w("(" + _LIST + "cons ")
            item(x)
            self.w(" ")
        self.w(_LIST + "nil" + ")" * len(items))

    def option(self, x, item) -> None:
        if x is None:
            self.w(_LIST + "None")
        else:
            self.w("(" + _LIST + "Some ")
            item(x)
            self.w(")")

    def string(self, s: str) -> None:
        self.w('"' + safe_name(s) + '"%string')

    def zlit(self, z: int) -> None:
        if type(z) is not int or abs(z) >= MAX_ABS_Z:
            raise IRError("resource", f"integer {z!r} out of range")
        self.w(f"{z}%Z" if z >= 0 else f"({z})%Z")

    def nat(self, n: int) -> None:
        if type(n) is not int or not 0 <= n <= MAX_VERSION:
            raise IRError("resource", f"natural {n!r} out of range")
        self.w(f"{n}%nat")

    def boolean(self, b: bool) -> None:
        self.w(_LIST + ("true" if b else "false"))

    def pair(self, a, b) -> None:
        self.w("(" + _LIST + "pair ")
        a()
        self.w(" ")
        b()
        self.w(")")

    # -- IR
    def ident(self, i: Id) -> None:
        self.ctor("Id", lambda: self.string(i.name), lambda: self.nat(i.version))

    def tag(self, name: str, table: dict) -> None:
        if name not in table.values():
            raise AssertionError(name)
        self.w(PREFIX + name)

    def literal(self, v: Any) -> None:
        match v:
            case Integer(z):
                self.ctor("Integer", lambda: self.zlit(z))
            case FloatBits(bits):
                self.ctor("FloatBits", lambda: self.zlit(bits))
            case BooleanValue(b):
                self.ctor("BooleanValue", lambda: self.boolean(b))
            case _:
                raise AssertionError(v)

    def expr(self, e: Any) -> None:
        x = self.expr
        match e:
            case EVar(i):
                self.ctor("EVar", lambda: self.ident(i))
            case Constant(ty, v):
                self.ctor("Constant", lambda: self.tag(ty, SCALARS), lambda: self.literal(v))
            case EParam(p, v):
                self.ctor("EParam", lambda: self.string(p), lambda: self.option(v, self.zlit))
            case Unary(op, v):
                self.ctor("Unary", lambda: self.tag(op, UNARY), lambda: x(v))
            case Binary(a, op, b):
                self.ctor("Binary", lambda: x(a), lambda: self.tag(op, BINARY), lambda: x(b))
            case Select(a, c, b):
                self.ctor("Select", lambda: x(a), lambda: x(c), lambda: x(b))
            case FusedMultiplyAdd(a, b, c):
                self.ctor("FusedMultiplyAdd", lambda: x(a), lambda: x(b), lambda: x(c))
            case Slice(a, idx):
                self.ctor("Slice", lambda: self.ident(a), lambda: self.list(idx, x))
            case Range(lo, hi, st):
                self.ctor("Range", lambda: x(lo), lambda: self.option(hi, x), lambda: self.option(st, x))
            case _:
                raise AssertionError(e)

    def dtype(self, t: Any) -> None:
        match t:
            case Scalar(ty):
                self.ctor("Scalar", lambda: self.tag(ty, SCALARS))
            case Stream(ty, n):
                self.ctor("Stream", lambda: self.tag(ty, SCALARS), lambda: self.option(n, self.expr))
            case Array(base, dims):
                self.ctor("Array", lambda: self.dtype(base), lambda: self.list(dims, self.expr))
            case _:
                raise AssertionError(t)

    def typed(self, v: Typed) -> None:
        self.ctor("Typed", lambda: self.dtype(v.typ), lambda: self.ident(v.ident))

    def grid(self, g: Grid) -> None:
        self.ctor("Grid", lambda: self.expr(g.xrange), lambda: self.expr(g.yrange))

    def route(self, r: Route) -> None:
        def hops():
            if isinstance(r.route_hops, AutoHops):
                self.ctor("AutoHops")
            else:
                self.ctor("Hops", lambda: self.list(r.route_hops.offsets, lambda p: self.pair(
                    lambda: self.zlit(p[0]), lambda: self.zlit(p[1]))))

        def channel():
            if isinstance(r.route_channel, AutoChannel):
                self.ctor("AutoChannel")
            else:
                self.ctor("Channel", lambda: self.expr(r.route_channel.number))
        self.ctor("Route", hops, channel)

    def source(self, s: Any) -> None:
        match s:
            case Relative(dx, dy, r) | Multicast(dx, dy, r):
                self.ctor(type(s).__name__, lambda: self.expr(dx), lambda: self.expr(dy), lambda: self.route(r))
            case ExternalInput(r) | ExternalOutput(r):
                self.ctor(type(s).__name__, lambda: self.route(r))
            case _:
                raise AssertionError(s)

    def done(self, d: Id | None) -> None:
        self.option(d, self.ident)

    def stmts(self, ss: tuple) -> None:
        self.list(ss, self.stmt)

    def stmt(self, s: Any) -> None:
        x = self.expr
        typeds = lambda ids: self.list(ids, self.typed)
        exprs = lambda rs: self.list(rs, x)
        match s:
            case Assign(dst, src):
                self.ctor("Assign", lambda: x(dst), lambda: x(src))
            case Send(p, c, d) | Receive(p, c, d):
                self.ctor(type(s).__name__, lambda: x(p), lambda: x(c), lambda: self.done(d))
            case Close(c, d):
                self.ctor("Close", lambda: x(c), lambda: self.done(d))
            case Foreach(ids, rs, el, c, body, d):
                self.ctor("Foreach", lambda: typeds(ids), lambda: exprs(rs), lambda: self.typed(el),
                          lambda: x(c), lambda: self.stmts(body), lambda: self.done(d))
            case Map(ids, rs, body, d):
                self.ctor("Map", lambda: typeds(ids), lambda: exprs(rs), lambda: self.stmts(body),
                          lambda: self.done(d))
            case For(ids, rs, body):
                self.ctor("For", lambda: typeds(ids), lambda: exprs(rs), lambda: self.stmts(body))
            case Async(body, d):
                self.ctor("Async", lambda: self.stmts(body), lambda: self.done(d))
            case Await(d):
                self.ctor("Await", lambda: self.ident(d))
            case AwaitAll():
                self.ctor("AwaitAll")
            case _:
                raise AssertionError(s)

    def block(self, b: Any) -> None:
        typeds = lambda ids: self.list(ids, self.typed)
        match b:
            case Place(ids, g, fs):
                self.ctor("Place", lambda: typeds(ids), lambda: self.grid(g), lambda: self.list(fs, lambda f: self.ctor(
                    "Field", lambda: self.dtype(f.field_type), lambda: self.ident(f.field_id),
                    lambda: self.boolean(f.external))))
            case Dataflow(ids, g, ss):
                self.ctor("Dataflow", lambda: typeds(ids), lambda: self.grid(g), lambda: self.list(ss, lambda s: self.ctor(
                    "StreamDecl", lambda: self.dtype(s.stream_type), lambda: self.ident(s.stream_id),
                    lambda: self.source(s.source))))
            case Compute(ids, g, ss):
                self.ctor("Compute", lambda: typeds(ids), lambda: self.grid(g), lambda: self.stmts(ss))
            case Phase(bs):
                self.ctor("Phase", lambda: self.list(bs, self.block))
            case MetaFor(ids, rs, bs):
                self.ctor("MetaFor", lambda: typeds(ids), lambda: self.list(rs, self.expr),
                          lambda: self.list(bs, self.block))
            case _:
                raise AssertionError(b)

    def kernel(self, k: Kernel) -> None:
        self.ctor("Kernel", lambda: self.string(k.kernel_name),
                  lambda: self.list(k.parameters, lambda p: self.pair(
                      lambda: self.string(p[0]), lambda: self.option(p[1], self.zlit))),
                  lambda: self.list(k.arguments, lambda a: self.ctor(
                      "Argument", lambda: self.dtype(a.argument_type), lambda: self.ident(a.argument_id),
                      lambda: self.boolean(a.readonly), lambda: self.boolean(a.writeonly),
                      lambda: self.boolean(a.compiletime))),
                  lambda: self.list(k.blocks, self.block))


def gallina(k: Kernel) -> str:
    """Closed Gallina term of type ``SpatialCSL.SpadaIR.Spada.kernel`` under ``PRELUDE``."""
    p = _Printer()
    p.kernel(k)
    return "".join(p.out)
