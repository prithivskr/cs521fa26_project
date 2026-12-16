"""Tests for the proof gate, evaluator, speed-claim rules, references and controls."""
from __future__ import annotations

import copy
import json
import os
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from agentic import controls, evaluate, proof, references
from agentic.oracle import FINAL_CASES
from agentic.proof import Unproved, digest

COMPILER = Path(__file__).resolve().parents[1]
SHAPE = (2, 3, 2)


def const(value):
    return {'$node': 'Expression', 'value': {'$node': 'ConstantLiteral', 'value': value,
                                             'dtype': {'$node': '$scalar', 'name': 'i32'}}}


def ident(name):
    return {'$node': 'Identifier', 'name': name, 'version': 0}


def cell(name, index):
    return {'$node': 'Expression', 'value': {'$node': 'ArraySlice', 'array': ident(name),
                                             'indices': [const(index)]}}


def fma(acc, k):
    return {'$node': 'AssignmentStatement', 'destination': ident('acc'),
            'source': {'$node': 'Expression', 'value': {
                '$node': 'MultiplyAccumulateOperator',
                'a': {'$node': 'Expression', 'value': ident(acc)},
                'b': cell('a', k), 'c': cell('b', k)}}}


def kernel(statements):
    return {'$node': 'Kernel', 'name': 'k', 'parameters': [], 'arguments': [],
            'body': [{'$node': 'Phase', 'place': [], 'dataflow': [], 'metaprogramming_blocks': [],
                      'compute': [{'$node': 'ComputeBlock', 'variables': [], 'subgrid': None,
                                   'statements': statements}]}]}


class SplitTest(unittest.TestCase):
    def test_fma_becomes_plus_of_times_in_operand_order(self):
        split = references._split(kernel([fma('acc', 0)]))
        source = split['body'][0]['compute'][0]['statements'][0]['source']['value']
        self.assertEqual(source['op'], '+')
        self.assertEqual(source['left']['value'], ident('acc'))
        product = source['right']['value']
        self.assertEqual((product['op'], product['left'], product['right']), ('*', cell('a', 0), cell('b', 0)))
        self.assertNotIn('MultiplyAccumulateOperator', json.dumps(split))


class MutationTest(unittest.TestCase):
    def setUp(self):
        init = {'$node': 'AssignmentStatement', 'destination': ident('acc'), 'source': cell('c', 0)}
        store = {'$node': 'AssignmentStatement', 'destination': {'$node': 'ArraySlice', 'array': ident('c'),
                                                                 'indices': [const(0)]},
                 'source': {'$node': 'Expression', 'value': ident('acc')}}
        self.cached = references._split(kernel([init, fma('acc', 0), fma('acc', 1), fma('acc', 2), store]))

    def updates(self, ir):
        return [s['source']['value']['right']['value']['left']['value']['indices'][0]['value']['value']
                for s in ir['body'][0]['compute'][0]['statements'] if controls._is_update(s)]

    def test_reordered_reverses_the_k_order_only(self):
        mutated = controls.reordered(self.cached)
        self.assertEqual(self.updates(self.cached), [0, 1, 2])
        self.assertEqual(self.updates(mutated), [2, 1, 0])
        statements = mutated['body'][0]['compute'][0]['statements']
        self.assertEqual(statements[0], self.cached['body'][0]['compute'][0]['statements'][0])
        self.assertEqual(statements[-1], self.cached['body'][0]['compute'][0]['statements'][-1])

    def test_wrong_index_changes_exactly_one_a_index(self):
        mutated = controls.wrong_index(self.cached, SHAPE)
        self.assertEqual(self.updates(mutated), [1, 1, 2])
        self.assertNotEqual(digest(mutated), digest(self.cached))

    def test_uninitialised_drops_only_the_accumulator_load(self):
        mutated = controls.uninitialised(self.cached)
        statements = mutated['body'][0]['compute'][0]['statements']
        self.assertEqual(len(statements), 4)
        self.assertEqual(self.updates(mutated), [0, 1, 2])

    def test_mutations_leave_their_input_alone(self):
        before = copy.deepcopy(self.cached)
        controls.reordered(self.cached)
        controls.wrong_index(self.cached, SHAPE)
        controls.uninitialised(self.cached)
        self.assertEqual(before, self.cached)


def qualified(samples, protocol=None):
    proto = {'arch': 'wse3', 'csl_modified': False} if protocol is None else protocol
    return {'validated': True, 'samples': samples,
            'cycles': sorted(samples)[len(samples) // 2] if samples else None,
            'protocol': proto}


class ClaimTest(unittest.TestCase):
    refs = {'baseline-split': qualified([1000, 1010, 1020]), 'cached-split': qualified([900, 905, 915])}

    def claim(self, candidate, repeats=3, refs=None):
        results = dict(self.refs if refs is None else refs)
        if candidate is not None:
            results['candidate'] = candidate
        return evaluate.claim(results, candidate is not None, repeats)

    def test_win_needs_disjoint_samples_against_every_reference(self):
        report = self.claim(qualified([800, 810, 820]))
        self.assertEqual((report['claim'], report['fastest_compatible']), ('win', 'cached-split'))
        self.assertAlmostEqual(report['median_speedup'], 905 / 810)

    def test_overlapping_samples_are_a_tie_even_with_a_better_median(self):
        self.assertEqual(self.claim(qualified([880, 890, 910]))['claim'], 'tie')

    def test_loss_when_slower_than_any_compatible_reference(self):
        self.assertEqual(self.claim(qualified([950, 960, 970]))['claim'], 'loss')

    def test_no_claim_from_too_few_samples(self):
        report = self.claim(qualified([800]), repeats=1)
        self.assertEqual(report['claim'], 'insufficient_samples')
        self.assertNotIn('clear_win', report)
        # Actual sample count is checked even when repeats >= MIN_REPEATS.
        report = self.claim(qualified([800, 810]), repeats=3)
        self.assertEqual(report['claim'], 'insufficient_samples')
        short_refs = {'cached-split': qualified([900, 910])}
        self.assertEqual(self.claim(qualified([800, 810, 820]), repeats=3, refs=short_refs)['claim'],
                         'insufficient_samples')

    def test_empty_samples_disqualifies_entry(self):
        self.assertEqual(self.claim(qualified([]))['claim'], 'candidate_unqualified')
        refs = {'cached-split': qualified([])}
        self.assertEqual(self.claim(qualified([800, 810, 820]), refs=refs)['claim'], 'no_compatible_reference')

    def test_no_claim_against_an_unmatched_or_missing_protocol(self):
        self.assertEqual(self.claim(qualified([800, 810, 820], protocol={'arch': 'other'}))['claim'],
                         'unmatched_protocol')
        self.assertEqual(self.claim(qualified([800, 810, 820], protocol={}))['claim'],
                         'unmatched_protocol')
        self.assertEqual(self.claim(qualified([800, 810, 820], protocol='not-a-dict'))['claim'],
                         'unmatched_protocol')

    def test_failed_references_are_not_baselines(self):
        refs = {'baseline-split': {'validated': False, 'status': 'target_mismatch'}}
        report = self.claim(qualified([800, 810, 820]), refs=refs)
        self.assertEqual(report['claim'], 'no_compatible_reference')
        self.assertNotIn('median_speedup', report)

    def test_unqualified_candidate_and_calibration(self):
        self.assertEqual(self.claim({'validated': False})['claim'], 'candidate_unqualified')
        self.assertEqual(self.claim(None)['claim'], 'no_candidate')


class EvaluateGateTest(unittest.TestCase):
    """The evaluator's gate order, with the proof and target stubbed out."""

    def setUp(self):
        self.dir = Path(tempfile.mkdtemp(prefix='test_evidence.'))
        self.addCleanup(shutil.rmtree, self.dir, ignore_errors=True)
        self.ir = {'$node': 'Kernel', 'name': 'k'}
        self.launches = []
        patches = [mock.patch('agentic.evaluate.certify', side_effect=lambda lib, path, ir, shape: ir),
                   mock.patch('agentic.target.build', return_value=None)]
        for patch in patches:
            patch.start()
            self.addCleanup(patch.stop)

    def run_with(self, result, **kwargs):
        with mock.patch('agentic.target.simulate', return_value=result) as simulate:
            outcome = evaluate.evaluate(self.dir / 'lib', self.dir / 'c', self.ir, SHAPE,
                                        lambda: self.launches.append(1), **kwargs)
        return outcome, simulate

    def test_refuted_proposal_never_reaches_the_target(self):
        error = Unproved('witness', 'counterexample', refuted=True, detail={'witness': {'case': 'cancel'}})
        with mock.patch('agentic.evaluate.certify', side_effect=error), \
                mock.patch('agentic.target.build') as build:
            outcome = evaluate.evaluate(self.dir / 'lib', self.dir / 'c', self.ir, SHAPE,
                                        lambda: self.launches.append(1))
        build.assert_not_called()
        self.assertEqual((outcome['status'], outcome['gate'], outcome['proved']), ('incorrect', 'witness', False))
        self.assertEqual(outcome['feedback'], {'witness': {'case': 'cancel'}})
        self.assertEqual(self.launches, [])

    def test_budget_refusal_propagates_before_launch(self):
        def refuse():
            raise RuntimeError('budget exhausted')
        with mock.patch('agentic.target.simulate') as simulate:
            with self.assertRaisesRegex(RuntimeError, 'budget'):
                evaluate.evaluate(self.dir / 'lib', self.dir / 'c', self.ir, SHAPE, refuse)
        simulate.assert_not_called()

    def test_target_mismatch_is_not_measured_and_hides_paths(self):
        result = {'ok': False, 'status': 'mismatch', 'stage': 'done', 'cycles': 7000,
                  'run_dir': str(self.dir / 'secret'),
                  'errors': [f'fatal at {self.dir}/c/device/run/sim.log and /nix/store/abc-sdk/bin/cs'],
                  'compare': {'mismatches': 2, 'kinds': {'value': 2}, 'errors': [{'row': 0}]}}
        outcome, _ = self.run_with(result)
        self.assertEqual((outcome['status'], outcome['validated'], outcome['cycles']),
                         ('target_mismatch', False, None))
        dumped = json.dumps(outcome)
        self.assertNotIn(str(self.dir), dumped)
        self.assertNotIn('/nix/store/', dumped)
        self.assertEqual(self.launches, [1])

    def test_modified_csl_is_rejected(self):
        result = {'ok': True, 'status': 'ok', 'cycles': 7000, 'build': {'csl_modified': True}}
        outcome, _ = self.run_with(result)
        self.assertEqual((outcome['status'], outcome['gate'], outcome['validated'], outcome['cycles']),
                         ('simulation_failed', 'target:csl_modified', False, None))

    def test_profile_failure_keeps_the_measurement(self):
        result = {'ok': True, 'status': 'ok', 'cycles': 7000}
        with mock.patch('agentic.profile.profile', side_effect=ValueError('no ELF')):
            outcome, _ = self.run_with(result)
        self.assertEqual((outcome['status'], outcome['validated'], outcome['cycles']), ('measured', True, 7000))
        self.assertIn('profile_error', outcome)
        self.assertEqual(set(outcome['seconds']), {'proof', 'build', 'simulate', 'profile'})

    def test_missing_cycle_count_is_not_a_score(self):
        outcome, _ = self.run_with({'ok': True, 'status': 'ok', 'cycles': None})
        self.assertEqual((outcome['status'], outcome['validated']), ('missing_cycles', False))

    def test_proof_only_needs_no_target(self):
        with mock.patch('agentic.target.build') as build:
            outcome = evaluate.evaluate(self.dir / 'lib', self.dir / 'c', self.ir, SHAPE,
                                        lambda: self.launches.append(1), proof_only=True)
        build.assert_not_called()
        self.assertEqual((outcome['status'], outcome['proved']), ('proved', True))


def _fake_build(device: Path, shape, *, csl_modified=False, tiles=('pe_0.csl',), elf=None):
    device.mkdir(parents=True, exist_ok=True)
    elf = {'out/bin/pe_0.elf': 'e0'} if elf is None else elf
    (device / 'build.json').write_text(json.dumps({
        'shape': list(shape), 'grid': [2, 2], 'arch': 'wse3', 'lowering': {'opt': 1},
        'fabric_dims': [9, 4], 'fabric_offsets': [4, 1], 'cslc': ['cslc'],
        'spada_source': 'pinned', 'bridge': {'sha256': 'b0'}, 'python': '3.13',
        'sdk': {'cslc': '/sdk/cslc', 'cs_python': '/sdk/cs_python'},
        'csl_modified': csl_modified, 'elf': elf,
        'output_abi': {'name': 'canonical-nan-output', 'version': 1, 'sha256': 'abi0',
                       'canonical_nan': '0x7fc00000', 'tiles': list(tiles)},
    }))


def _fake_sim(cycles: int, *, case='fast', ok=True, status='ok', output_sha256='out0',
              csl_modified=False, elf=None, rand_seed=1, threads=5, loader='ldr0'):
    return {
        'ok': ok, 'status': status, 'case': case, 'cycles': cycles,
        'output_sha256': output_sha256,
        'simulator': {'threads': threads, 'rand_seed': rand_seed},
        'build': {'loader_sha256': loader, 'csl_modified': csl_modified,
                  'elf': {'out/bin/pe_0.elf': 'e0'} if elf is None else elf},
        'errors': [],
    }


class ProtocolAndCompareTest(unittest.TestCase):
    """Stubbed tests for _protocol, _qualify, and compare (interleaving, drift, errors)."""

    def setUp(self):
        self.dir = Path(tempfile.mkdtemp(prefix='test_compare.'))
        self.addCleanup(shutil.rmtree, self.dir, ignore_errors=True)
        self.refs = {
            'baseline-split': {'$node': 'Kernel', 'name': 'base'},
            'cached-split': {'$node': 'Kernel', 'name': 'cached'},
        }
        self.winner = self.dir / 'winner'
        self.winner.mkdir()
        (self.winner / 'checked.json').write_text(json.dumps({'$node': 'Kernel', 'name': 'cand'}))

    def test_protocol_includes_abi_sdk_seed_and_ignores_tiles(self):
        d1, d2 = self.dir / 'd1', self.dir / 'd2'
        _fake_build(d1, SHAPE, tiles=('a.csl', 'b.csl'))
        _fake_build(d2, SHAPE, tiles=('x.csl',))
        p1 = evaluate._protocol(d1, _fake_sim(900))
        p2 = evaluate._protocol(d2, _fake_sim(900))
        self.assertEqual(p1, p2)
        self.assertEqual(p1['output_abi'], {'name': 'canonical-nan-output', 'version': 1,
                                            'sha256': 'abi0', 'canonical_nan': '0x7fc00000'})
        self.assertEqual(p1['simulator_rand_seed'], 1)
        self.assertEqual(p1['csl_modified'], False)
        self.assertNotEqual(p1, evaluate._protocol(d1, _fake_sim(900, rand_seed=2)))

    def test_compare_interleaves_all_repeats_without_overwriting_fast_case(self):
        order = []
        counts = {}
        cycles_by_label = {'baseline-split': [1000, 1010, 1020], 'cached-split': [900, 910, 920],
                           'candidate': [700, 710, 720]}

        def build(ir, device, shape):
            _fake_build(device, shape, elf={'elf': ir['name']})

        def simulate(device, shape, *, case='fast'):
            label = device.parent.name
            order.append((label, case))
            elf = {'elf': json.loads((device / 'build.json').read_bytes())['elf']['elf']}
            if case != 'fast':
                return _fake_sim(555, case=case, output_sha256=f'h-{case}', elf=elf)
            idx = counts.get(label, 0)
            counts[label] = idx + 1
            # First fast run is qualification (9999); subsequent 3 are interleaved timing samples.
            cyc = 9999 if idx == 0 else cycles_by_label[label][idx - 1]
            return _fake_sim(cyc, case='fast', output_sha256='h-fast', elf=elf)

        with mock.patch('agentic.references.references', return_value=self.refs), \
                mock.patch('agentic.evaluate.certify', side_effect=lambda lib, path, ir, shape: ir), \
                mock.patch('agentic.target.build', side_effect=build), \
                mock.patch('agentic.target.simulate', side_effect=simulate):
            report = evaluate.compare(self.dir / 'lib', self.dir / 'cmp', SHAPE, self.winner, 3,
                                      cases=FINAL_CASES)
        self.assertEqual(report['claim'], 'win')
        self.assertEqual(report['fastest_compatible'], 'cached-split')
        for label, want in cycles_by_label.items():
            entry = report['implementations'][label]
            self.assertEqual(entry['samples'], want)
            self.assertEqual(entry['cases']['fast']['cycles'], 9999)
            self.assertEqual(len(list((self.dir / 'cmp' / label).glob('validation-*-fast.json'))), 3)
        # Last 9 launches are the 3 interleaved rounds of 3 implementations (not grouped by label).
        timing = [label for label, case in order[-9:]]
        self.assertEqual(timing, [
            'baseline-split', 'cached-split', 'candidate',
            'cached-split', 'candidate', 'baseline-split',
            'candidate', 'baseline-split', 'cached-split',
        ])

    def test_compare_rejects_bad_repeats_and_catches_reference_failure(self):
        with self.assertRaises(ValueError):
            evaluate.compare(self.dir / 'lib', self.dir / 'bad', SHAPE, None, 0, cases=FINAL_CASES)

        def build(ir, device, shape):
            _fake_build(device, shape)

        def simulate(device, shape, *, case='fast'):
            return _fake_sim(800, case=case, output_sha256=f'h-{case}')

        with mock.patch('agentic.references.references', side_effect=Unproved('resource', 'too large')), \
                mock.patch('agentic.evaluate.certify', side_effect=lambda lib, path, ir, shape: ir), \
                mock.patch('agentic.target.build', side_effect=build), \
                mock.patch('agentic.target.simulate', side_effect=simulate):
            report = evaluate.compare(self.dir / 'lib', self.dir / 'noref', SHAPE, self.winner, 3,
                                      cases=FINAL_CASES)
        self.assertEqual(report['claim'], 'no_compatible_reference')
        self.assertEqual(report['implementations']['baseline-split']['status'], 'reference_error')
        self.assertTrue(report['implementations']['candidate']['validated'])

    def test_compare_rejects_protocol_drift_and_missing_hash_on_repeat(self):
        seen = {}

        def build(ir, device, shape):
            _fake_build(device, shape)

        def simulate(device, shape, *, case='fast'):
            label = device.parent.name
            seen[label] = seen.get(label, 0) + 1
            if label == 'baseline-split' and case == 'fast' and seen[label] > len(FINAL_CASES):
                return _fake_sim(900, case='fast', rand_seed=99)  # protocol drift on repeat
            if label == 'cached-split' and case == 'fast' and seen[label] > len(FINAL_CASES):
                return _fake_sim(900, case='fast', output_sha256=None)  # missing hash
            return _fake_sim(900, case=case, output_sha256=f'h-{case}')

        with mock.patch('agentic.references.references', return_value=self.refs), \
                mock.patch('agentic.evaluate.certify', side_effect=lambda lib, path, ir, shape: ir), \
                mock.patch('agentic.target.build', side_effect=build), \
                mock.patch('agentic.target.simulate', side_effect=simulate):
            report = evaluate.compare(self.dir / 'lib', self.dir / 'drift', SHAPE, None, 2,
                                      cases=FINAL_CASES)
        self.assertEqual(report['implementations']['baseline-split']['status'], 'protocol_drift')
        self.assertIsNone(report['implementations']['baseline-split']['cycles'])
        self.assertEqual(report['implementations']['cached-split']['status'], 'missing_output')
        self.assertIsNone(report['implementations']['cached-split']['cycles'])


class ProofDriverUnitTest(unittest.TestCase):
    """Stubbed unit tests for proof.py resource classification, parsers, _model and _refute."""

    def setUp(self):
        self.dir = Path(tempfile.mkdtemp(prefix='test_proof_unit.'))
        self.addCleanup(shutil.rmtree, self.dir, ignore_errors=True)

    def test_run_maps_oom_and_abort_to_resource(self):
        with self.assertRaises(Unproved) as oom:
            proof._run(self.dir, 'oom', sys.executable, '-c',
                       'import sys; sys.stderr.write("Fatal error: out of memory\\n"); sys.exit(2)')
        self.assertEqual(oom.exception.gate, 'resource')
        with self.assertRaises(Unproved) as abrt:
            proof._run(self.dir, 'abrt', sys.executable, '-c', 'import sys; sys.exit(134)')
        self.assertEqual(abrt.exception.gate, 'resource')

    def test_execute_rejects_negative_and_malformed_z_values(self):
        ir = {'$node': 'Kernel', 'name': 'k'}
        for bad in ('= Some [(-1)%Z; 0%Z; 0%Z; 0%Z] : option (list Z)\n',
                    '= Some [4294967296%Z; 0%Z; 0%Z; 0%Z] : option (list Z)\n',
                    '= Some [oops; 0%Z; 0%Z; 0%Z] : option (list Z)\n'):
            log = self.dir / 'execute.log'
            log.write_text(bad)
            with mock.patch('agentic.proof.reify', return_value='k'), \
                    mock.patch('agentic.proof._run', return_value=log):
                with self.assertRaises(Unproved) as raised:
                    proof.execute(self.dir, self.dir / 'ex', ir, (1, 1, 1), [('fast', 0)], order=[(0, 0)])
                self.assertEqual(raised.exception.gate, 'tool')

    def test_model_rejects_extra_or_missing_vo(self):
        lib = self.dir / 'model'
        lib.mkdir()
        objects = {}
        for name in sorted(proof.EXPECTED_OBJECTS):
            p = lib / name
            p.write_bytes(name.encode())
            objects[name] = proof._sha256(p)
        proof.save(self.dir / 'model.json', {'objects': objects})
        self.assertTrue(proof._model(lib))
        # Extra unexpected .vo file is refused.
        extra = lib / 'Injected.vo'
        extra.write_bytes(b'x')
        with self.assertRaisesRegex(RuntimeError, 'unexpected .vo'):
            proof._model(lib)
        extra.unlink()
        # Missing object in manifest is refused.
        partial = dict(objects)
        partial.pop('Matmul.vo')
        proof.save(self.dir / 'model.json', {'objects': partial})
        with self.assertRaisesRegex(RuntimeError, 'unexpected object set'):
            proof._model(lib)

    def test_diagnose_accepts_qualified_string_type(self):
        log = self.dir / 'diagnose.log'
        log.write_text('     = "mismatch: pe (0,0) cell 0"\n     : String.string\n')
        with mock.patch('agentic.proof._run', return_value=log):
            gate, text = proof._diagnose(self.dir, self.dir, '', '2 3 2 k s')
        self.assertEqual((gate, text), ('mismatch', 'mismatch: pe (0,0) cell 0'))

    def test_refute_preserves_mismatch_verdict_when_witness_times_out(self):
        with mock.patch('agentic.proof._diagnose', return_value=('mismatch', 'mismatch: pe (0,0) cell 0')), \
                mock.patch('agentic.proof.witness', side_effect=Unproved('timeout', 'execute exceeded 600s')):
            with self.assertRaises(Unproved) as raised:
                proof._refute(self.dir, self.dir / 'r', {}, SHAPE, [(0, 0)], '', '')
        self.assertEqual(raised.exception.gate, 'unclosed')
        self.assertFalse(raised.exception.refuted)
        self.assertEqual(raised.exception.detail['verdict'], 'mismatch: pe (0,0) cell 0')
        self.assertEqual(raised.exception.detail['witness_error']['gate'], 'timeout')

    def test_certify_extraction_failure_reports_export_without_refute(self):
        lib = self.dir / 'model'
        lib.mkdir()
        objects = {}
        for name in sorted(proof.EXPECTED_OBJECTS):
            p = lib / name
            p.write_bytes(name.encode())
            objects[name] = proof._sha256(p)
        proof.save(self.dir / 'model.json', {'objects': objects})

        def fake_run(directory, label, *args, **kwargs):
            log = directory / f'{label}.log'
            if label == 'proof':
                log.write_text('Closed under the global context\n')
                (directory / 'Accepted.vo').write_bytes(b'vo')
                return log
            if label == 'kernel':
                log.write_text('')
                return log
            if label == 'extract_v':
                raise Unproved('tool', 'extract_v failed with status 1')
            raise AssertionError(f'unexpected step {label}')

        with mock.patch('agentic.proof.validate', return_value=[(0, 0)]), \
                mock.patch('agentic.proof.reify', return_value='k'), \
                mock.patch('agentic.proof._run', side_effect=fake_run), \
                mock.patch('agentic.proof._refute') as refute:
            with self.assertRaises(Unproved) as raised:
                proof.certify(lib, self.dir / 'cand', {'$node': 'Kernel', 'name': 'k'}, SHAPE)
        refute.assert_not_called()
        self.assertEqual(raised.exception.gate, 'export')


PROOFS = shutil.which('rocq') and shutil.which('ocamlc') and (COMPILER / 'Matmul.v').is_file()


@unittest.skipUnless(PROOFS, 'needs rocq, ocamlc and Matmul.v (nix develop .#proofs)')
class ProofTest(unittest.TestCase):
    """End to end through the trusted model: prepare once, then real proofs."""

    @classmethod
    def setUpClass(cls):
        from agentic.proof import prepare
        work = COMPILER / '.work'
        work.mkdir(exist_ok=True)
        cls.dir = Path(tempfile.mkdtemp(prefix='test_evidence.', dir=work))
        cls.lib = prepare(cls.dir / 'experiment')
        cls.kernels = controls.kernels(cls.dir / 'source', SHAPE)

    @classmethod
    def tearDownClass(cls):
        if not os.environ.get('KEEP_WORK'):
            for path in cls.dir.rglob('*'):
                if not path.is_symlink():
                    path.chmod(0o755 if path.is_dir() else 0o644)
            shutil.rmtree(cls.dir, ignore_errors=True)

    def certify(self, name, label=None):
        from agentic.proof import certify
        return certify(self.lib, self.dir / (label or name), self.kernels[name], SHAPE)

    def test_split_reference_proves_and_re_exports_identically(self):
        checked = self.certify('baseline-split')
        self.assertEqual(digest(checked), digest(self.kernels['baseline-split']))
        evidence = json.loads((self.dir / 'baseline-split' / 'evidence.json').read_text())
        self.assertEqual(evidence['ir_sha256'], digest(checked))
        self.assertEqual(evidence['tile'], list(SHAPE))

    def test_fused_kernel_is_refuted_with_a_concrete_witness(self):
        with self.assertRaises(Unproved) as raised:
            self.certify('fused')
        self.assertEqual(raised.exception.gate, 'witness')
        self.assertTrue(raised.exception.refuted)
        self.assertIn('mismatch', raised.exception.detail['verdict'])

    def test_execute_matches_the_oracle_for_a_proved_kernel(self):
        import numpy as np
        from agentic.oracle import expected, inputs
        from agentic.proof import execute
        runs = [('cancel', 0x7FC00000), ('special', 0x80000000)]
        observed = execute(self.lib, self.dir / 'execute', self.kernels['cached-split'], SHAPE, runs)
        for (case, _), actual in zip(runs, observed):
            want = expected(*inputs(SHAPE, case)).view(np.uint32)
            # Both sides use the reference's canonical NaN, so bits agree exactly.
            np.testing.assert_array_equal(actual, want)

    def test_controls_suite_passes_all_positive_and_negative_controls(self):
        report = controls.controls(self.lib, self.dir / 'controls', SHAPE, workers=2)
        self.assertTrue(report['ok'], json.dumps(report, indent=2))
        for name in ('baseline-split', 'cached-split'):
            self.assertEqual((report['controls'][name]['expect'], report['controls'][name]['met']),
                             ('proved', True))
        for name in ('wrong-index', 'fused', 'reordered', 'crossed', 'scratch'):
            self.assertEqual((report['controls'][name]['expect'], report['controls'][name]['met']),
                             ('rejected', True))
        self.assertEqual(report['controls']['crossed']['model'].get('gate'), 'deadlock')
        self.assertTrue(report['controls']['scratch']['concrete'].get('found'))

    def test_changed_model_object_is_refused(self):
        copy_root = self.dir / 'tampered'
        shutil.copytree(self.lib.parent, copy_root, symlinks=True)
        target = copy_root / 'model' / 'Matmul.vo'
        target.chmod(0o644)
        target.write_bytes(target.read_bytes() + b'\0')
        from agentic.proof import certify
        with self.assertRaisesRegex(RuntimeError, 'changed'):
            certify(copy_root / 'model', self.dir / 'tampered-run', self.kernels['baseline-split'], SHAPE)


if __name__ == '__main__':
    unittest.main()
