import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
import unittest

from agentic.jobs.matmul import seed
from agentic.jobs.matmul.references import references
from agentic.workspace import FORMAT, Workspace
from agentic.workspace_syntax import GLOBALS, PRELUDE, TYPES, parse_definition

ROOT = Path(__file__).resolve().parents[1]
ROCQ = shutil.which('rocq')


class ParserBoundary(unittest.TestCase):
    """Rejected before any Rocq process starts."""

    def rejects(self, body, type_='nat', names=frozenset()):
        with self.assertRaises(ValueError):
            parse_definition('candidate', type_, body, names)

    def test_vernacular_and_escapes_rejected(self):
        for body in ['0. Axiom f : False', '0.\nDefinition x := 1', 'ltac:(exact 0)', '@id nat 0',
                     'Stdlib.Init.Logic.I', 'forall x : nat, x', 'fun (x : Type) => 0',
                     '0 %Type', '"\x01"', '"unterminated', '(* open', 'x.(field)',
                     'fun X => 0', 'fun true => 0', 'Corelib.Init.Datatypes.O', 'candidate',
                     'let x := 0 in', 'match 0 with end', '1 =? 2 =? 3', '_',
                     'Definition', 'Eval vm_compute in 0', '0 }', '0X10',
                     '(' * 300 + '0' + ')' * 300, '+'.join(['1'] * 5000),
                     '::'.join(['1'] * 300) + ':: []', 'fun x => ' * 300 + '0']:
            with self.subTest(body=body):
                self.rejects(body)
        self.rejects('0', type_=' * '.join(['nat'] * 1200))
        self.rejects('(0 : ' + ' * '.join(['nat'] * 1200) + ')')
        for filler in ['a ', '0 ', '"" ']:
            with self.subTest(filler=filler), self.assertRaisesRegex(ValueError, 'too many tokens'):
                parse_definition('candidate', 'nat', filler * 21000, frozenset())
        self.rejects('0', type_='Prop')
        self.rejects('0', type_='nat -> Type')
        self.rejects('0', type_='nat. Axiom f : False')

    def test_names_reserved(self):
        for name in ['map', 'Kernel', 'nat', 'fun', 'string_of_nat', 'Bad', '', 'x.y']:
            with self.subTest(name=name), self.assertRaises(ValueError):
                parse_definition(name, 'nat', '0', frozenset())

    def test_printed_text_is_fully_qualified(self):
        parsed = parse_definition('cell', 'string -> nat -> expression',
                                  'fun s i => Slice (named s) [int (Z.of_nat i)]', frozenset())
        self.assertEqual(parsed.rocq, 'Definition cell : (Stdlib.Strings.String.string -> '
                         '(Corelib.Init.Datatypes.nat -> SpatialCSL.SpadaIR.Spada.expression)) := '
                         '(fun s i => (SpatialCSL.SpadaIR.Spada.Slice (SpatialCSL.SpadaIR.Spada.named s) '
                         '[(SpatialCSL.SpadaIR.Spada.int (Stdlib.ZArith.BinInt.Z.of_nat i))])).')


@unittest.skipUnless(ROCQ, 'rocq not on PATH; run inside nix develop')
class RocqWorkspace(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        (ROOT / '.work').mkdir(exist_ok=True)
        cls.stage = Path(tempfile.mkdtemp(prefix='test-workspace.', dir=ROOT / '.work'))
        cls.lib = cls.stage / 'lib'
        cls.lib.mkdir()
        shutil.copyfile(ROOT.parent / 'verif' / 'SpadaIR.v', cls.lib / 'SpadaIR.v')
        subprocess.run([ROCQ, 'compile', '-q', '-Q', '.', 'SpatialCSL', 'SpadaIR.v'],
                       cwd=cls.lib, check=True, capture_output=True)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.stage, ignore_errors=True)

    def fresh(self, **options) -> Workspace:
        return Workspace(Path(tempfile.mkdtemp(dir=self.stage)), self.lib, **options)

    def define(self, workspace, entries):
        for name, type_, body in entries:
            workspace.edit(name, workspace.revision, type_, body)

    def test_every_guide_signature_matches_rocq(self):
        checks, seen = [], set()
        for entry in GLOBALS:
            if entry.path in seen:
                continue
            seen.add(entry.path)
            binders = f'forall {entry.params} : Type, ' if entry.params else ''
            checks.append(f'Check (@{entry.path} : {binders}{entry.signature}).')
        for path, arity in set(TYPES.values()):
            checks.append(f'Check ({path} : {"Type -> " * arity}Type).')
        directory = Path(tempfile.mkdtemp(dir=self.stage))
        (directory / 'Signatures.v').write_text(
            PRELUDE + 'Import SpatialCSL.SpadaIR.Spada.\n' + '\n'.join(checks) + '\n')
        result = subprocess.run([ROCQ, 'compile', '-q', '-Q', str(self.lib), 'SpatialCSL',
                                 'Signatures.v'], cwd=directory, capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_term_forms_evaluate_like_rocq(self):
        cases = {
            'precedence': ('Z.of_nat (1 + 2 * 3)', 7),
            'left_assoc': ('Z.of_nat (10 - 3 - 2)', 5),
            'z_scope': ('(- 3 + 10 mod 4)%Z', -1),
            'hex': ('0x7f800000%Z', 0x7F800000),
            'boolean': ('if (3 <? 4) && (2 =? 2) || false then 1%Z else 0%Z', 1),
            'let_pattern': ("let '(a, b) := (3, 4) in Z.of_nat (a * b)", 12),
            'fun_pattern': ("(fun '(a, b) => Z.of_nat (a + b)) (5, 6)", 11),
            'recursion': ('Z.of_nat ((fix sum (l : list nat) {struct l} : nat := match l with '
                    '| [] => 0 | x :: rest => x + sum rest end) (seq 1 4))', 10),
            'match_many': ('match Some 3, [1; 2] with Some n, _ :: m :: [] => '
                           'Z.of_nat (n * 10 + m) | _, _ => 0%Z end', 32),
            'fold': ('fold_left (fun acc p => (acc + Z.of_nat (fst p) * Z.of_nat (snd p))%Z) '
                     '(combine [1; 2] [3; 4]) 0%Z', 11),
            'let_function': ("let sq (n' : nat) : nat := n' * n' in Z.of_nat (sq 5)", 25),
            'cast': ('Z.of_nat (length ([1; 2] ++ [3] : list nat)) (* comment *)', 3),
            'helper': ('twice (Z.of_nat 4)', 8),
        }
        workspace = self.fresh()
        self.define(workspace, [('twice', 'Z -> Z', 'fun z => (z + z)%Z')] + [
            (name, 'Z', body) for name, (body, _) in cases.items()])
        parameters = '; '.join(f'("{name}", Some {name})' for name in cases)
        self.define(workspace, [('root', 'kernel',
                                 f'Kernel (String.append "q""" (string_of_nat 42)) '
                                 f'((("z" ++ string_of_Z (- 7))%string, None) :: [{parameters}]) [] []')])
        ir = workspace.check(workspace.revision, 'root')
        self.assertEqual(ir['name'], 'q"42')
        values = {p['name']: p['value'] for p in ir['parameters']}
        self.assertEqual(values, {'z-7': None, **{n: v for n, (_, v) in cases.items()}})

    def test_distributed_product_program(self):
        workspace = self.fresh()
        self.define(workspace, [
            ('nlit', 'nat -> expression', 'fun n => int (Z.of_nat n)'),
            ('cell', 'string -> nat -> expression', 'fun s n => Slice (named s) [nlit n]'),
            ('stream_name', 'string -> nat -> nat -> string',
             'fun prefix s t => (prefix ++ "_" ++ string_of_nat s ++ "_" ++ string_of_nat t)%string'),
            ('targets', 'nat -> list nat', 'fun s => filter (fun t => negb (Nat.eqb s t)) (seq 0 2)'),
            ('streams', 'nat -> list stream_decl', '''fun s => flat_map (fun t =>
               [StreamDecl (Stream F32 (Some (nlit 6))) (named (stream_name "arow" s t))
                  (Relative (int (Z.of_nat t - Z.of_nat s)) (int 0) auto_route);
                StreamDecl (Stream F32 (Some (nlit 6))) (named (stream_name "bcol" s t))
                  (Relative (int 0) (int (Z.of_nat t - Z.of_nat s)) auto_route)]) (targets s)'''),
            ('communications', 'nat -> nat -> nat -> list statement', '''fun s x y =>
               (if Nat.eqb x s
                then map (fun t => Send (var "a") (var (stream_name "arow" s t)) None) (targets s)
                else [Receive (var "abuf") (var (stream_name "arow" s x)) None]) ++
               (if Nat.eqb y s
                then map (fun t => Send (var "b") (var (stream_name "bcol" s t)) None) (targets s)
                else [Receive (var "bbuf") (var (stream_name "bcol" s y)) None])'''),
            ('local', 'string -> string -> list statement', '''fun a b =>
               flat_map (fun j => flat_map (fun i => map (fun k =>
                 Assign (cell "c" (i + j * 2))
                   (Binary (cell "c" (i + j * 2)) Plus
                      (Binary (cell a (i + k * 2)) Times (cell b (k + j * 3)))))
                 (seq 0 3)) (seq 0 2)) (seq 0 2)'''),
            ('coords', 'list typed_id', '[coord "x"; coord "y"]'),
            ('point', 'nat -> nat -> subgrid',
             'fun x y => Grid (Range (nlit x) None None) (Range (nlit y) None None)'),
            ('phase', 'nat -> block', '''fun s => Phase (Dataflow coords (rectangle 2 2) (streams s) ::
               flat_map (fun y => map (fun x => Compute coords (point x y)
                 (communications s x y ++ local (if Nat.eqb x s then "a" else "abuf")
                                                 (if Nat.eqb y s then "b" else "bbuf")))
               (seq 0 2)) (seq 0 2))'''),
            ('buffer', 'string -> nat -> bool -> field',
             'fun id n e => Field (Array (Scalar F32) [nlit n]) (named id) e'),
            ('root', 'Spada.kernel', '''Kernel "product" [] []
               (Place coords (rectangle 2 2) [buffer "a" 6 true; buffer "b" 6 true;
                  buffer "c" 4 true; buffer "abuf" 6 false; buffer "bbuf" 6 false]
                :: map phase (seq 0 2))'''),
        ])
        ir = workspace.check(workspace.revision, 'root')
        self.assertEqual([block['$node'] for block in ir['body']], ['PlaceBlock', 'Phase', 'Phase'])
        stage1 = ir['body'][2]
        streams = stage1['dataflow'][0]['statements']
        self.assertEqual([s['stream_name']['name'] for s in streams], ['arow_1_0', 'bcol_1_0'])
        self.assertEqual(streams[0]['stream']['dx']['value']['value'], -1)
        computes = stage1['compute']
        self.assertEqual(len(computes), 4)
        first = computes[0]['statements']
        self.assertEqual([s['$node'] for s in first[:2]], ['ReceiveStatement'] * 2)
        self.assertEqual(len(first), 2 + 2 * 2 * 3)
        self.assertNotIn('MultiplyAccumulateOperator', json.dumps(ir))
        self.assertEqual(workspace.snapshot()['definitions'][-1]['name'], 'root')

    def test_split_seeds_match_extracted_schedules(self):
        # A non-square tile catches index errors. The speed workload used to
        # exhaust the 4 GiB workspace during readback, before inference.
        for shape in ((2, 3, 4), (6, 6, 6)):
            expected = references(self.stage / f'references-{shape[0]}', shape)
            for label in ('baseline-split', 'cached-split'):
                with self.subTest(shape=shape, label=label):
                    workspace = self.fresh()
                    workspace.restore(seed.snapshot(shape, label))
                    self.assertEqual(workspace.check(workspace.revision, 'summa'), expected[label])

    def test_revisions_snapshots_and_persistence(self):
        workspace = self.fresh()
        self.define(workspace, [('base', 'nat', '1'), ('user', 'nat', 'base + 1'),
                                ('root', 'kernel', 'Kernel "r" [("v", Some (Z.of_nat user))] [] []')])
        with self.assertRaisesRegex(ValueError, 'stale revision'):
            workspace.edit('base', 1, 'nat', '2')
        result = workspace.edit('base', 3, 'nat', '5')
        self.assertEqual(result, {'revision': 4, 'name': 'base', 'dependencies': [],
                                  'dependents': ['root', 'user']})
        self.assertEqual(workspace.check(3, 'root')['parameters'][0]['value'], 2)
        self.assertEqual(workspace.check(4, 'root')['parameters'][0]['value'], 6)
        snapshot = workspace.snapshot(3)
        self.assertEqual(snapshot, {'format': FORMAT, 'revision': 3, 'definitions': [
            {'name': 'base', 'type': 'nat', 'body': '1'},
            {'name': 'user', 'type': 'nat', 'body': 'base + 1'},
            {'name': 'root', 'type': 'kernel',
             'body': 'Kernel "r" [("v", Some (Z.of_nat user))] [] []'}]})
        with self.assertRaisesRegex(ValueError, 'still used'):
            workspace.remove('base', 4)
        reopened = Workspace(workspace.path, self.lib)
        self.assertEqual(reopened.revision, 4)
        self.assertEqual(reopened.restore(json.loads(json.dumps(snapshot))), {'revision': 5})
        self.assertEqual(reopened.check(5, 'root')['parameters'][0]['value'], 2)
        self.assertEqual(reopened.remove('root', 5), {'revision': 6})
        with self.assertRaisesRegex(ValueError, 'unknown revision'):
            reopened.check(7, 'root')
        with self.assertRaisesRegex(ValueError, 'integer'):
            reopened.edit('base', True, 'nat', '1')
        for name in [['x'], None, 'Bad']:
            with self.subTest(name=name), self.assertRaises(ValueError):
                reopened.restore({'format': FORMAT, 'definitions': [
                    {'name': name, 'type': 'nat', 'body': '0'}]})
        self.assertEqual(reopened.revision, 6)

    def test_lower_inherited_hard_limits_are_respected(self):
        # A container may cap limits below the workspace defaults; Rocq must still run.
        script = f'''
import resource, sys
from pathlib import Path
sys.path.insert(0, {str(ROOT)!r})
for kind in (resource.RLIMIT_CPU, resource.RLIMIT_FSIZE, resource.RLIMIT_AS):
    soft, hard = resource.getrlimit(kind)
    cap = {{resource.RLIMIT_CPU: 600, resource.RLIMIT_FSIZE: 1 << 30,
            resource.RLIMIT_AS: 6 << 30}}[kind]
    if hard == resource.RLIM_INFINITY or hard > cap:
        resource.setrlimit(kind, (cap, cap))
from agentic.workspace import Workspace
w = Workspace(Path(sys.argv[1]), Path(sys.argv[2]), timeout=1000, output_bytes=4 << 30,
              memory_bytes=8 << 30)
w.edit('root', 0, 'kernel', 'Kernel "limited" [] [] []')
print(w.check(1, 'root')['name'])
'''
        result = subprocess.run([sys.executable, '-B', '-c', script,
                                 tempfile.mkdtemp(dir=self.stage), str(self.lib)],
                                capture_output=True, text=True, timeout=120)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.strip(), 'limited')

    def test_failures_are_attributed_and_not_committed(self):
        workspace = self.fresh()
        self.define(workspace, [('a', 'nat', '1'), ('b', 'nat', 'a')])
        with self.assertRaisesRegex(ValueError, 'cycle'):
            workspace.edit('a', 2, 'nat', 'b')
        with self.assertRaisesRegex(ValueError, "definition 'c'.*bool") as caught:
            workspace.edit('c', 2, 'nat', 'a =? 1')
        self.assertNotIn(str(self.stage), str(caught.exception))
        self.assertNotIn('/', str(caught.exception))
        # Changing a helper's type is allowed; its stale dependents fail when used.
        self.assertEqual(workspace.edit('a', 2, 'bool', 'true')['dependents'], ['b'])
        with self.assertRaisesRegex(ValueError, "definition 'b'"):
            workspace.edit('d', 3, 'nat', 'b')
        with self.assertRaisesRegex(ValueError, 'must have type kernel'):
            workspace.check(3, 'a')
        with self.assertRaisesRegex(ValueError, 'no definition'):
            workspace.check(3, 'missing')
        self.assertEqual(workspace.revision, 3)

    def test_runaway_evaluation_is_bounded(self):
        workspace = self.fresh(timeout=3, memory_bytes=1 << 30)
        self.define(workspace, [('root', 'kernel',
                                 'Kernel (string_of_nat (length (seq 0 100000000))) [] [] []')])
        started = time.monotonic()
        with self.assertRaises(ValueError):
            workspace.check(1, 'root')
        self.assertLess(time.monotonic() - started, 30)
        self.assertEqual(os.listdir(workspace.path / 'attempts'), [])


if __name__ == '__main__':
    unittest.main()
