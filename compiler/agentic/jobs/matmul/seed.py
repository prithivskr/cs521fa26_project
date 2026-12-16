"""Editable workspace terms for the two split multiply/add Summa.lower schedules."""

from textwrap import dedent

from . import Shape
from ...workspace import FORMAT


_BASELINE = '''\
    fun a b =>
      flat_map (fun k => flat_map (fun j => map (fun i =>
        let c := cell "c" (i + j * mt) in
        update c a b i j k)
        (seq 0 mt)) (seq 0 nt)) (seq 0 kt)'''

_CACHED = '''\
    fun a b =>
      flat_map (fun j => flat_map (fun i =>
        let c := cell "c" (i + j * mt) in
        let acc := var "acc" in
        [Assign acc c] ++
        map (fun k => update acc a b i j k) (seq 0 kt) ++
        [Assign c acc])
        (seq 0 mt)) (seq 0 nt)'''


def snapshot(shape: Shape, label: str) -> dict:
    """Generate a compact 2×2 PE program; only Rocq unrolls the tile loops."""
    if label == 'baseline-split':
        order, local = 'baseline', _BASELINE
    elif label == 'cached-split':
        order, local = 'cached', _CACHED
    else:
        raise ValueError(f'unknown SUMMA schedule: {label}')

    mt, kt, nt = shape
    definitions = [
        ('mt', 'nat', str(mt)),
        ('kt', 'nat', str(kt)),
        ('nt', 'nat', str(nt)),
        ('nlit', 'nat -> expression', 'fun n => int (Z.of_nat n)'),
        ('cell', 'string -> nat -> expression', 'fun s n => Slice (named s) [nlit n]'),
        ('update', 'expression -> string -> string -> nat -> nat -> nat -> statement', '''\
            fun dst a b i j k =>
              Assign dst (Binary dst Plus
                (Binary (cell a (i + k * mt)) Times (cell b (k + j * kt))))'''),
        ('local_compute', 'string -> string -> list statement', local),
        ('coords', 'list typed_id', '[coord "x"; coord "y"]'),
        ('point', 'nat -> nat -> subgrid',
         'fun x y => Grid (Range (nlit x) None None) (Range (nlit y) None None)'),
        ('stream_name', 'string -> nat -> nat -> string',
         'fun prefix s t => (prefix ++ "_" ++ string_of_nat s ++ "_" ++ string_of_nat t)%string'),
        ('targets', 'nat -> list nat', 'fun s => filter (fun t => negb (Nat.eqb s t)) (seq 0 2)'),
        ('streams', 'nat -> list stream_decl', '''\
            fun s => flat_map (fun t =>
              [StreamDecl (Stream F32 (Some (nlit (mt * kt)))) (named (stream_name "arow" s t))
                 (Relative (int (Z.of_nat t - Z.of_nat s)) (int 0) auto_route);
               StreamDecl (Stream F32 (Some (nlit (kt * nt)))) (named (stream_name "bcol" s t))
                 (Relative (int 0) (int (Z.of_nat t - Z.of_nat s)) auto_route)]) (targets s)'''),
        ('communications', 'nat -> nat -> nat -> list statement', '''\
            fun s x y =>
              (if Nat.eqb x s
               then map (fun t => Send (var "a") (var (stream_name "arow" s t)) None) (targets s)
               else [Receive (var "abuf") (var (stream_name "arow" s x)) None]) ++
              (if Nat.eqb y s
               then map (fun t => Send (var "b") (var (stream_name "bcol" s t)) None) (targets s)
               else [Receive (var "bbuf") (var (stream_name "bcol" s y)) None])'''),
        ('phase', 'nat -> block', '''\
            fun s => Phase (Dataflow coords (rectangle 2 2) (streams s) ::
              flat_map (fun y => map (fun x => Compute coords (point x y)
                (communications s x y ++ local_compute
                  (if Nat.eqb x s then "a" else "abuf")
                  (if Nat.eqb y s then "b" else "bbuf")))
                (seq 0 2)) (seq 0 2))'''),
        ('buffer', 'string -> nat -> bool -> field',
         'fun id n e => Field (Array (Scalar F32) [nlit n]) (named id) e'),
        ('summa', 'kernel', f'''\
            Kernel "summa_{order}" [] []
              (Place coords (rectangle 2 2)
                [buffer "a" (mt * kt) true; buffer "b" (kt * nt) true;
                 buffer "c" (mt * nt) true; buffer "abuf" (mt * kt) false;
                 buffer "bbuf" (kt * nt) false; Field (Scalar F32) (named "acc") false]
               :: map phase (seq 0 2))'''),
    ]
    return {'format': FORMAT, 'revision': 1, 'definitions': [
        {'name': name, 'type': type_, 'body': dedent(body)} for name, type_, body in definitions]}
