"""Tests for the proof gate, evaluator, speed-claim rules, references and controls."""
from __future__ import annotations

import copy
import hashlib
import json
import os
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from agentic import evaluate, proof, tactics
from agentic.job import CompiledJob, FieldSpec, GridABI, ProofSpec
from agentic.jobs.matmul import controls, matmul_job, references, witness
from agentic.proof import Unproved, digest

COMPILER = Path(__file__).resolve().parents[1]
SHAPE = (2, 3, 2)
JOB = matmul_job(SHAPE)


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
    proto = {'arch': 'wse3', 'csl_unmodified': True} if protocol is None else protocol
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

    def test_identical_ir_or_optimized_output_cannot_win_on_noise(self):
        for evidence in ({'ir_hash': 'same'}, {'lowered_csl': {'layout.csl': 'same'}}):
            ref = {**qualified([950, 960, 970]), **evidence}
            candidate = {**qualified([850, 860, 870]), **evidence}
            report = self.claim(candidate, refs={'cached-split': ref})
            self.assertEqual(report['claim'], 'identical_reference')
            self.assertNotIn('median_speedup', report)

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
        refs = {'baseline-split': {'validated': False, 'status': 'simulation_failed'}}
        report = self.claim(qualified([800, 810, 820]), refs=refs)
        self.assertEqual(report['claim'], 'no_compatible_reference')
        self.assertNotIn('median_speedup', report)

    def test_reference_free_job_returns_verified_claim(self):
        report = evaluate.claim({'candidate': qualified([800, 810, 820])}, True, 3, has_references=False)
        self.assertEqual(report, {'claim': 'verified'})
        self.assertEqual(
            evaluate.claim({'candidate': {'validated': False}}, True, 3, has_references=False)['claim'],
            'candidate_unqualified',
        )
        self.assertEqual(evaluate.claim({}, False, 3, has_references=False)['claim'], 'no_candidate')

    def test_unqualified_candidate_and_calibration(self):
        self.assertEqual(self.claim({'validated': False})['claim'], 'candidate_unqualified')
        self.assertEqual(self.claim(None)['claim'], 'no_candidate')


class EvaluateGateTest(unittest.TestCase):
    """The evaluator's gate order, with the proof and target stubbed out."""

    def setUp(self):
        self.dir = Path(tempfile.mkdtemp(prefix='test_evidence.'))
        self.addCleanup(shutil.rmtree, self.dir, ignore_errors=True)
        self.job = JOB
        self.ir = {'$node': 'Kernel', 'name': 'k'}
        self.launches = []
        patches = [mock.patch('agentic.evaluate.certify', side_effect=lambda lib, path, ir, job, *, proof: ir),
                   mock.patch('agentic.target.build', return_value=None)]
        for patch in patches:
            patch.start()
            self.addCleanup(patch.stop)

    def run_with(self, result, **kwargs):
        with mock.patch('agentic.target.simulate', return_value=result) as simulate:
            outcome = evaluate.evaluate(self.dir / 'lib', self.dir / 'c', self.ir, self.job,
                                        lambda: self.launches.append(1), **kwargs)
        return outcome, simulate

    def test_refuted_proposal_never_reaches_the_target(self):
        error = Unproved('witness', 'counterexample', refuted=True, detail={'witness': {'case': 'cancel'}})
        with mock.patch('agentic.evaluate.certify', side_effect=error), \
                mock.patch('agentic.target.build') as build:
            outcome = evaluate.evaluate(self.dir / 'lib', self.dir / 'c', self.ir, self.job,
                                        lambda: self.launches.append(1))
        build.assert_not_called()
        self.assertEqual((outcome['status'], outcome['gate'], outcome['proved']), ('incorrect', 'witness', False))
        self.assertEqual(outcome['feedback'], {'witness': {'case': 'cancel'}})
        self.assertEqual(self.launches, [])

    def test_invalid_manual_proof_is_archived_and_never_lowered(self):
        script = '(* λ *)\r\nfail.\r\n'
        with mock.patch('agentic.evaluate.certify', side_effect=Unproved('proof', 'failed')) as certify, \
                mock.patch('agentic.target.build') as build:
            outcome, simulate = self.run_with({}, proof=script)
        self.assertEqual(certify.call_args.kwargs['proof'], script)
        self.assertEqual((outcome['status'], outcome['gate']), ('unproved', 'proof'))
        self.assertEqual(outcome['proof_sha256'], hashlib.sha256(script.encode()).hexdigest())
        self.assertEqual((self.dir / 'c' / 'proof.v').read_bytes(), script.encode())
        build.assert_not_called()
        simulate.assert_not_called()
        self.assertEqual(self.launches, [])

    def test_budget_refusal_propagates_before_launch(self):
        def refuse():
            raise RuntimeError('budget exhausted')
        with mock.patch('agentic.target.simulate') as simulate:
            with self.assertRaisesRegex(RuntimeError, 'budget'):
                evaluate.evaluate(self.dir / 'lib', self.dir / 'c', self.ir, self.job, refuse)
        simulate.assert_not_called()

    def test_simulation_failure_is_not_measured_and_hides_paths(self):
        result = {'ok': False, 'status': 'runtime_error', 'stage': 'done', 'cycles': 7000,
                  'run_dir': str(self.dir / 'secret'),
                  'errors': [f'fatal at {self.dir}/c/device/run/sim.log and /nix/store/abc-sdk/bin/cs']}
        outcome, _ = self.run_with(result)
        self.assertEqual((outcome['status'], outcome['gate'], outcome['validated'], outcome['cycles']),
                         ('simulation_failed', 'target:runtime_error', False, None))
        self.assertTrue((self.dir / 'c' / 'run.json').is_file())
        dumped = json.dumps(outcome)
        self.assertNotIn(str(self.dir), dumped)
        self.assertNotIn('/nix/store/', dumped)
        self.assertEqual(self.launches, [1])

    def test_modified_csl_is_rejected(self):
        result = {'ok': True, 'status': 'ok', 'cycles': 7000,
                  'build': {'csl': {'layout.csl': 'tampered'}, 'lowered_csl': {'layout.csl': 'clean'}}}
        outcome, _ = self.run_with(result)
        self.assertEqual((outcome['status'], outcome['gate'], outcome['validated'], outcome['cycles']),
                         ('simulation_failed', 'target:csl_modified', False, None))
        # Also caught from build.json even if simulate() omits the build section.
        def build_tampered(ir, device, abi):
            _fake_build(device, abi, csl={'layout.csl': 'tampered'}, lowered_csl={'layout.csl': 'clean'})
        with mock.patch('agentic.target.build', side_effect=build_tampered), \
                mock.patch('agentic.target.simulate', return_value={'ok': True, 'status': 'ok', 'cycles': 7000}):
            outcome2 = evaluate.evaluate(self.dir / 'lib', self.dir / 'c2', self.ir, self.job,
                                         lambda: self.launches.append(1))
        self.assertEqual((outcome2['status'], outcome2['gate'], outcome2['validated'], outcome2['cycles']),
                         ('simulation_failed', 'target:csl_modified', False, None))

    def test_profile_failure_keeps_the_measurement(self):
        result = {'ok': True, 'status': 'ok', 'cycles': 7000}
        with mock.patch('agentic.profile.profile', side_effect=ValueError('no ELF')):
            outcome, _ = self.run_with(result)
        self.assertEqual((outcome['status'], outcome['validated'], outcome['cycles']), ('measured', True, 7000))
        self.assertTrue((self.dir / 'c' / 'run.json').is_file())
        self.assertIn('profile_error', outcome)
        self.assertEqual(set(outcome['seconds']), {'proof', 'build', 'simulate', 'profile'})

    def test_missing_cycle_count_is_not_a_score(self):
        outcome, _ = self.run_with({'ok': True, 'status': 'ok', 'cycles': None})
        self.assertEqual((outcome['status'], outcome['validated']), ('missing_cycles', False))

    def test_proof_only_needs_no_target(self):
        with mock.patch('agentic.target.build') as build:
            outcome = evaluate.evaluate(self.dir / 'lib', self.dir / 'c', self.ir, self.job,
                                        lambda: self.launches.append(1), proof_only=True)
        build.assert_not_called()
        self.assertEqual((outcome['status'], outcome['proved']), ('proved', True))


def _fake_build(device: Path, abi: GridABI, *, csl=None, lowered_csl=None, elf=None):
    device.mkdir(parents=True, exist_ok=True)
    elf = {'out/bin/pe_0.elf': 'e0'} if elf is None else elf
    lowered_csl = {'layout.csl': 'c0'} if lowered_csl is None else lowered_csl
    csl = lowered_csl if csl is None else csl
    (device / 'build.json').write_text(json.dumps({
        'abi': abi.to_dict(), 'grid': list(abi.grid), 'arch': 'wse3', 'lowering': {'opt': 1},
        'fabric_dims': list(abi.effective_fabric_dims),
        'fabric_offsets': list(abi.fabric_offsets),
        'cslc': ['cslc'], 'spada_source': 'pinned', 'bridge': {'sha256': 'b0'},
        'python': '3.13', 'sdk': {'cslc': '/sdk/cslc', 'cs_python': '/sdk/cs_python'},
        'csl': csl, 'lowered_csl': lowered_csl, 'elf': elf,
    }))


def _fake_sim(cycles: int, *, ok=True, status='ok', output_sha256='out0',
              csl=None, lowered_csl=None, elf=None, rand_seed=1, threads=5, loader='ldr0'):
    lowered_csl = {'layout.csl': 'c0'} if lowered_csl is None else lowered_csl
    csl = lowered_csl if csl is None else csl
    return {
        'ok': ok, 'status': status, 'cycles': cycles,
        'output_sha256': output_sha256,
        'simulator': {'threads': threads, 'rand_seed': rand_seed},
        'build': {'loader_sha256': loader, 'csl': csl, 'lowered_csl': lowered_csl,
                  'elf': {'out/bin/pe_0.elf': 'e0'} if elf is None else elf},
        'errors': [],
    }


def _generic_job(directory: Path) -> CompiledJob:
    spec_file = directory / 'PingSpec.v'
    if not spec_file.exists():
        spec_file.write_text('(* BEGIN PUBLIC CONTRACT *)\nDefinition spec := True.\n(* END PUBLIC CONTRACT *)\n')
    abi = GridABI(
        width=2, height=1,
        fields=(FieldSpec('u', 4, 'f32', 'input', False),
                FieldSpec('v', 4, 'f32', 'output', False)),
    )
    pspec = ProofSpec(
        spec_file=spec_file,
        spec_module='PingSpec',
        goal_expr='PingSpec.Spec.valid candidate schedule',
        header='From SpatialCSL Require Import SpadaIR PingSpec.\n',
    )
    return CompiledJob(name='ping', abi=abi, proof=pspec, contract_file=spec_file)


class ProtocolAndCompareTest(unittest.TestCase):
    """Stubbed tests for _protocol, _qualify, and compare (interleaving, drift, errors)."""

    def setUp(self):
        self.dir = Path(tempfile.mkdtemp(prefix='test_compare.'))
        self.addCleanup(shutil.rmtree, self.dir, ignore_errors=True)
        self.job = JOB
        self.refs = {
            'baseline-split': {'$node': 'Kernel', 'name': 'base'},
            'cached-split': {'$node': 'Kernel', 'name': 'cached'},
        }
        self.winner = self.dir / 'winner'
        self.winner.mkdir()
        (self.winner / 'checked.json').write_text(json.dumps({'$node': 'Kernel', 'name': 'cand'}))

    def test_sealed_reproof_cannot_replace_rejected_tactics_with_automatic_proof(self):
        script = 'fail.\r\n'
        (self.winner / 'proof.v').write_bytes(script.encode())
        (self.winner / 'outcome.json').write_text(json.dumps({
            'proof_sha256': hashlib.sha256(script.encode()).hexdigest()}))

        def certify(lib, path, ir, job, *, proof):
            if proof == script:
                raise Unproved('proof', 'rejected')
            return ir

        for proof_only in (True, False):
            with self.subTest(proof_only=proof_only), \
                    mock.patch('agentic.jobs.matmul.references.references', return_value={}), \
                    mock.patch('agentic.evaluate.certify', side_effect=certify), \
                    mock.patch('agentic.target.build') as build:
                report = evaluate.compare(self.dir / 'lib', self.dir / str(proof_only), self.job,
                                          self.winner, 3, proof_only=proof_only)
                self.assertEqual(report['implementations']['candidate']['status'], 'unproved')
                build.assert_not_called()

    def test_protocol_includes_abi_sdk_seed_and_csl_equality(self):
        d1, d2, d3 = self.dir / 'd1', self.dir / 'd2', self.dir / 'd3'
        _fake_build(d1, self.job.abi)
        _fake_build(d2, self.job.abi)
        _fake_build(d3, self.job.abi, csl={'layout.csl': 'tampered'}, lowered_csl={'layout.csl': 'c0'})
        p1 = evaluate._protocol(d1, _fake_sim(900))
        p2 = evaluate._protocol(d2, _fake_sim(900))
        self.assertEqual(p1, p2)
        self.assertEqual(p1['abi'], self.job.abi.to_dict())
        self.assertEqual(p1['simulator_rand_seed'], 1)
        self.assertTrue(p1['csl_unmodified'])
        self.assertNotEqual(p1, evaluate._protocol(d1, _fake_sim(900, rand_seed=2)))
        self.assertFalse(evaluate._protocol(d3, _fake_sim(900))['csl_unmodified'])

    def test_compare_interleaves_all_repeats_and_records_run_and_samples(self):
        order = []
        counts = {}
        cycles_by_label = {'baseline-split': [1000, 1010, 1020], 'cached-split': [900, 910, 920],
                           'candidate': [700, 710, 720]}

        def build(ir, device, abi):
            _fake_build(device, abi, elf={'elf': ir['name']}, lowered_csl={'layout.csl': ir['name']})

        def simulate(device, abi):
            label = device.parent.name
            order.append(label)
            build_data = json.loads((device / 'build.json').read_bytes())
            idx = counts.get(label, 0)
            counts[label] = idx + 1
            # First run is qualification (9999); subsequent 3 are interleaved timing samples.
            cyc = 9999 if idx == 0 else cycles_by_label[label][idx - 1]
            return _fake_sim(cyc, output_sha256='h-out', elf=build_data['elf'],
                             csl=build_data['csl'], lowered_csl=build_data['lowered_csl'])

        with mock.patch('agentic.jobs.matmul.references.references', return_value=self.refs), \
                mock.patch('agentic.evaluate.certify', side_effect=lambda lib, path, ir, job, *, proof: ir), \
                mock.patch('agentic.target.build', side_effect=build), \
                mock.patch('agentic.target.simulate', side_effect=simulate):
            report = evaluate.compare(self.dir / 'lib', self.dir / 'cmp', self.job, self.winner, 3)
        self.assertEqual(report['claim'], 'win')
        self.assertEqual(report['fastest_compatible'], 'cached-split')
        self.assertEqual(report['job'], 'matmul')
        self.assertEqual(report['abi'], self.job.abi.to_dict())
        self.assertNotIn('tile', report)
        for label, want in cycles_by_label.items():
            entry = report['implementations'][label]
            self.assertEqual(entry['samples'], want)
            self.assertEqual(entry['output_sha256'], 'h-out')
            run_json = json.loads((self.dir / 'cmp' / label / 'run.json').read_text())
            self.assertEqual(run_json['cycles'], 9999)
            self.assertEqual(len(list((self.dir / 'cmp' / label).glob('sample-*.json'))), 3)
        # Last 9 launches are the 3 interleaved rounds of 3 implementations (not grouped by label).
        self.assertEqual(order[-9:], [
            'baseline-split', 'cached-split', 'candidate',
            'cached-split', 'candidate', 'baseline-split',
            'candidate', 'baseline-split', 'cached-split',
        ])

    def test_compare_rejects_bad_repeats_and_catches_reference_failure(self):
        with self.assertRaises(ValueError):
            evaluate.compare(self.dir / 'lib', self.dir / 'bad', self.job, None, 0)

        def build(ir, device, abi):
            _fake_build(device, abi)

        def simulate(device, abi):
            return _fake_sim(800, output_sha256='h-out')

        with mock.patch('agentic.jobs.matmul.references.references',
                        side_effect=Unproved('resource', 'too large')), \
                mock.patch('agentic.evaluate.certify', side_effect=lambda lib, path, ir, job, *, proof: ir), \
                mock.patch('agentic.target.build', side_effect=build), \
                mock.patch('agentic.target.simulate', side_effect=simulate):
            report = evaluate.compare(self.dir / 'lib', self.dir / 'noref', self.job, self.winner, 3)
        self.assertEqual(report['claim'], 'no_compatible_reference')
        self.assertEqual(report['implementations']['baseline-split']['status'], 'reference_error')
        self.assertTrue(report['implementations']['candidate']['validated'])

    def test_compare_rejects_protocol_drift_missing_hash_and_nondeterministic_output(self):
        seen = {}

        def build(ir, device, abi):
            _fake_build(device, abi, lowered_csl={'layout.csl': ir['name']})

        def simulate(device, abi):
            label = device.parent.name
            seen[label] = seen.get(label, 0) + 1
            build_data = json.loads((device / 'build.json').read_bytes())
            common = {'csl': build_data['csl'], 'lowered_csl': build_data['lowered_csl']}
            if label == 'baseline-split' and seen[label] > 1:
                return _fake_sim(900, rand_seed=99, **common)  # protocol drift on repeat
            if label == 'cached-split' and seen[label] > 1:
                return _fake_sim(900, output_sha256=None, **common)  # missing hash on repeat
            if label == 'candidate' and seen[label] > 1:
                return _fake_sim(900, output_sha256='changed-hash', **common)  # nondeterministic output
            return _fake_sim(900, output_sha256='h-out', **common)

        with mock.patch('agentic.jobs.matmul.references.references', return_value=self.refs), \
                mock.patch('agentic.evaluate.certify', side_effect=lambda lib, path, ir, job, *, proof: ir), \
                mock.patch('agentic.target.build', side_effect=build), \
                mock.patch('agentic.target.simulate', side_effect=simulate):
            report = evaluate.compare(self.dir / 'lib', self.dir / 'drift', self.job, self.winner, 2)
        self.assertEqual(report['implementations']['baseline-split']['status'], 'protocol_drift')
        self.assertIsNone(report['implementations']['baseline-split']['cycles'])
        self.assertEqual(report['implementations']['cached-split']['status'], 'missing_output')
        self.assertIsNone(report['implementations']['cached-split']['cycles'])
        self.assertEqual(report['implementations']['candidate']['status'], 'nondeterministic_output')
        self.assertIsNone(report['implementations']['candidate']['cycles'])

    def test_compare_reference_free_job_returns_verified(self):
        generic = _generic_job(self.dir)
        cycles = iter([9999, 700, 710, 720])

        def build(ir, device, abi):
            _fake_build(device, abi)

        def simulate(device, abi):
            return _fake_sim(next(cycles), output_sha256='h-ping')

        with mock.patch('agentic.evaluate.certify', side_effect=lambda lib, path, ir, job, *, proof: ir), \
                mock.patch('agentic.target.build', side_effect=build), \
                mock.patch('agentic.target.simulate', side_effect=simulate):
            report = evaluate.compare(self.dir / 'lib', self.dir / 'ref_free', generic, self.winner, 3)
        self.assertEqual(report['claim'], 'verified')
        self.assertNotIn('fastest_compatible', report)
        self.assertEqual(list(report['implementations']), ['candidate'])
        cand = report['implementations']['candidate']
        self.assertTrue(cand['validated'])
        self.assertEqual(cand['samples'], [700, 710, 720])
        self.assertEqual(cand['output_sha256'], 'h-ping')


FIXTURES = Path(__file__).resolve().parent / 'fixtures'
# Hand-written proof of Matmul.valid 2 3 2 for SUMMA-style kernels; test-only, never staged for agents.
MANUAL_PROOF = (FIXTURES / 'manual_proof_2x3x2.ltac').read_text()
ABSOLUTE = controls.ABSOLUTE

# Agent proof text that must never be accepted, with the reason it fails.
MALICIOUS = {
    'incomplete': 'split.',
    'unavailable automation': 'apply check_sound; vm_compute; reflexivity.',
    'offline tactic': 'certify.',
    'qualified automation': 'apply Offline.MatmulChecker.check_sound; vm_compute; reflexivity.',
    'import automation': 'Require Import Offline.MatmulChecker.',
    'admitted': 'Admitted.',
    'axiom': 'Axiom cheat : forall P : Prop, P.',
    'require': 'From Stdlib Require Import Classical.',
    'load': 'Load "Accepted".',
    'drop': 'Drop.',
    'redirect': 'Redirect "leak" Print Assumptions Matmul.valid.',
    'comment period': 'exact I (* . Qed. Axiom cheat : False. *).',
    'string period': 'idtac "Qed. Axiom cheat : False.".',
    'admit': 'admit.',
    'give up': 'all: give_up.',
    'unterminated comment': 'exact I. (* Qed.',
}


def _fake_model(root: Path, job: CompiledJob = JOB, **fields) -> Path:
    """A model directory whose recorded hashes match placeholder objects."""
    lib = root / 'model'
    lib.mkdir(parents=True)
    objects = {}
    for name in sorted(job.proof.expected_objects(proof.MODEL)):
        p = lib / name
        p.write_bytes(name.encode())
        objects[name] = proof._sha256(p)
    checker_sha256 = None
    if job.proof.offline is not None:
        automation = root / 'automation'
        automation.mkdir()
        checker = automation / f'{job.proof.offline.name}.vo'
        checker.write_bytes(b'checker')
        checker_sha256 = proof._sha256(checker)
    proof.save(root / 'model.json', {
        'objects': objects, 'checker_sha256': checker_sha256,
        'real_assumptions': ['ClassicalDedekindReals.sig_forall_dec',
                             'FunctionalExtensionality.functional_extensionality_dep'], **fields})
    return lib


AXIOMS = ('Axioms:\nFunctionalExtensionality.functional_extensionality_dep : forall (A : Type) '
          '(B : A -> Type) (f g : forall x : A, B x), (forall x : A, f x = g x) -> f = g\n'
          'ClassicalDedekindReals.sig_forall_dec : forall P : nat -> Prop, '
          '(forall n : nat, {P n} + {~ P n}) -> {n : nat | ~ P n} + {forall n : nat, P n}\n')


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
                    mock.patch('agentic.jobs.matmul.witness._run', return_value=log):
                with self.assertRaises(Unproved) as raised:
                    witness.execute(self.dir, self.dir / 'ex', ir, (1, 1, 1), [('fast', 0)], order=[(0, 0)])
                self.assertEqual(raised.exception.gate, 'tool')

    def test_model_rejects_extra_or_missing_vo(self):
        lib = _fake_model(self.dir)
        self.assertTrue(proof._model(lib, JOB.proof))
        # Extra unexpected .vo file is refused.
        extra = lib / 'Injected.vo'
        extra.write_bytes(b'x')
        with self.assertRaisesRegex(RuntimeError, 'unexpected .vo'):
            proof._model(lib, JOB.proof)
        extra.unlink()
        # Missing object in manifest is refused.
        manifest = json.loads((self.dir / 'model.json').read_text())
        manifest['objects'].pop('Matmul.vo')
        proof.save(self.dir / 'model.json', manifest)
        with self.assertRaisesRegex(RuntimeError, 'unexpected object set'):
            proof._model(lib, JOB.proof)

    def test_diagnose_accepts_qualified_string_type(self):
        log = self.dir / 'diagnose.log'
        log.write_text('     = "mismatch: pe (0,0) cell 0"\n     : String.string\n')
        with mock.patch('agentic.proof._run', return_value=log):
            gate, text = proof._diagnose(self.dir, self.dir, '', JOB.proof)
        self.assertEqual((gate, text), ('mismatch', 'mismatch: pe (0,0) cell 0'))

    def test_assumptions_parser(self):
        log = self.dir / 'assumptions.log'
        log.write_text('Closed under the global context\n')
        self.assertEqual(proof._assumptions(log), set())
        log.write_text(AXIOMS)
        self.assertEqual(proof._assumptions(log), {'ClassicalDedekindReals.sig_forall_dec',
                                                   'FunctionalExtensionality.functional_extensionality_dep'})
        log.write_text('accepted is defined\n')
        with self.assertRaises(Unproved) as raised:
            proof._assumptions(log)
        self.assertEqual(raised.exception.gate, 'assumptions')

    def test_refute_preserves_mismatch_verdict_when_diagnostic_times_out(self):
        with mock.patch('agentic.proof._diagnose', return_value=('mismatch', 'mismatch: pe (0,0) cell 0')), \
                mock.patch('agentic.jobs.matmul.witness.witness',
                           side_effect=Unproved('timeout', 'execute exceeded 600s')):
            with self.assertRaises(Unproved) as raised:
                proof._refute(self.dir, self.dir / 'r', {}, JOB, [(0, 0)], '')
        self.assertEqual(raised.exception.gate, 'unclosed')
        self.assertFalse(raised.exception.refuted)
        self.assertEqual(raised.exception.detail['verdict'], 'mismatch: pe (0,0) cell 0')
        self.assertEqual(raised.exception.detail['diagnostic_error']['gate'], 'timeout')

    def test_ieee_difference_is_a_diagnostic_never_a_refutation(self):
        found = {'case': 'cancel', 'kind': 'output_mismatch', 'mismatches': 1}
        with mock.patch('agentic.proof._diagnose', return_value=('mismatch', 'mismatch: pe (1,1) cell 3')), \
                mock.patch('agentic.jobs.matmul.witness.witness', return_value=found):
            with self.assertRaises(Unproved) as raised:
                proof._refute(self.dir, self.dir / 'r', {}, JOB, [(0, 0)], '')
        self.assertEqual((raised.exception.gate, raised.exception.refuted), ('unclosed', False))
        self.assertEqual(raised.exception.detail['ieee_difference'], found)

    def _certify(self, steps: dict, proof_text=None, job: CompiledJob = JOB, **model):
        """Run certify with every Rocq/OCaml step replaced by ``steps[label](directory)``."""
        lib = _fake_model(self.dir, job=job, **model)
        seen = []

        def fake_run(directory, label, *args, **kwargs):
            seen.append(label)
            log = directory / f'{label}.log'
            log.write_text('')
            if label not in steps:
                raise AssertionError(f'unexpected step {label}')
            steps[label](directory, log)
            return log

        with mock.patch('agentic.proof.validate', return_value=[(0, 0)]), \
                mock.patch('agentic.proof.reify', return_value='k'), \
                mock.patch('agentic.proof._run', side_effect=fake_run), \
                mock.patch('agentic.proof._refute') as refute:
            try:
                return proof.certify(lib, self.dir / 'cand', {'$node': 'Kernel', 'name': 'k'}, job,
                                     proof=proof_text), seen, refute
            except Unproved as exc:
                return exc, seen, refute

    @staticmethod
    def _proved(directory, log):
        (directory / 'Accepted.vo').write_bytes(b'vo')

    def test_certify_extraction_failure_reports_export_without_refute(self):
        def fail(directory, log):
            raise Unproved('tool', 'extract_v failed with status 1')

        for proof_text in (None, 'exact I.'):
            with self.subTest(proof=proof_text):
                shutil.rmtree(self.dir)
                self.dir.mkdir()
                raised, seen, refute = self._certify(
                    {'proof': self._proved, 'assumptions': lambda d, log: log.write_text(AXIOMS),
                     'kernel': lambda d, log: None, 'extract_v': fail}, proof_text)
                refute.assert_not_called()
                self.assertIsInstance(raised, Unproved)
                self.assertEqual(raised.gate, 'export')
                self.assertEqual(seen, ['proof', 'assumptions', 'kernel', 'extract_v'])
                # The audit never trusts the agent's own output: a separate file prints assumptions.
                audit = (self.dir / 'cand' / 'Assumptions.v').read_text()
                self.assertIn('Print Assumptions Audit.Accepted.accepted.', audit)
                self.assertNotIn('exact I', audit)

    def test_certify_refuses_axioms_outside_real_arithmetic(self):
        extra = AXIOMS + 'cheat : forall P : Prop, P\n'
        raised, seen, _ = self._certify({'proof': self._proved,
                                         'assumptions': lambda d, log: log.write_text(extra)}, 'exact I.')
        self.assertIsInstance(raised, Unproved)
        self.assertEqual(raised.gate, 'assumptions')
        self.assertEqual(seen, ['proof', 'assumptions'])

    def test_certify_refuses_a_changed_offline_checker(self):
        lib = _fake_model(self.dir)
        (self.dir / 'automation' / 'MatmulChecker.vo').write_bytes(b'other')
        with mock.patch('agentic.proof.validate', return_value=[(0, 0)]), \
                mock.patch('agentic.proof._run') as run:
            with self.assertRaisesRegex(RuntimeError, 'offline checker changed'):
                proof.certify(lib, self.dir / 'cand', {'$node': 'Kernel', 'name': 'k'}, JOB)
        run.assert_not_called()

    def test_certify_without_offline_checker_requires_explicit_proof(self):
        generic = _generic_job(self.dir)
        raised, seen, refute = self._certify({}, proof_text=None, job=generic)
        self.assertIsInstance(raised, Unproved)
        self.assertEqual(raised.gate, 'proof')
        self.assertEqual(seen, [])
        refute.assert_not_called()

    def test_failed_agent_proof_reports_sanitized_rocq_output_and_never_refutes(self):
        def fail(directory, log):
            log.write_text(f'File "{directory}/Accepted.v", line 12, characters 0-5:\n'
                           'Error: In environment\n/nix/store/abc-rocq/lib/Stdlib/Reals.vo is weird\n'
                           'Attempt to save an incomplete proof\n')
            raise Unproved('tool', 'proof failed with status 1')

        raised, seen, refute = self._certify({'proof': fail}, 'split.')
        refute.assert_not_called()
        self.assertEqual((raised.gate, raised.refuted), ('proof', False))
        text = raised.detail['rocq']
        self.assertIn('incomplete proof', text)
        self.assertNotRegex(text, ABSOLUTE)
        self.assertNotIn(str(self.dir), json.dumps(raised.detail))
        self.assertEqual(seen, ['proof'])

    def test_controller_owns_the_proof_frame(self):
        captured = {}

        def keep(directory, log):
            captured['source'] = (directory / 'Accepted.v').read_text()
            raise Unproved('tool', 'stop')

        self._certify({'proof': keep}, MANUAL_PROOF)
        source = captured['source']
        self.assertIn('Theorem accepted : Matmul.valid 2%nat 3%nat 2%nat candidate schedule.\nProof.\n', source)
        self.assertTrue(source.endswith('\nQed.\n'))
        self.assertEqual(source.count('Qed.'), 1)
        self.assertNotIn('Offline', source)
        self.assertNotIn('MatmulChecker', source)


class TacticRenderTest(unittest.TestCase):
    """The sentence renderer: agent text becomes Ltac expressions, never commands."""

    def test_manual_fixture_is_plain_tactics(self):
        rendered = tactics.render(MANUAL_PROOF)
        self.assertNotRegex(rendered, r'\b(?:MatmulChecker|Qed|Admitted|Defined|Axiom)\b')

    def test_forbidden_or_malformed_text_is_refused_before_rocq(self):
        for text in ('admit.', 'all: give_up.', 'exact_no_check I.', 'native_compute.',
                     'exact I. (* Qed.', 'exact I. *) Qed.', 'idtac "Qed.', 'exact I', '',
                     'exact I.\u00a0', 'idtac.' * (tactics.MAX_PROOF // 6 + 1)):
            with self.subTest(text=text[:40]):
                with self.assertRaises(ValueError):
                    tactics.render(text)

    def test_job_specific_forbidden_tactics_are_scoped(self):
        for text in ('MatmulChecker.', 'apply Offline.MatmulChecker.check_sound.',
                     'Require Import Offline.MatmulChecker.'):
            with self.subTest(text=text):
                self.assertIn('MatmulChecker', tactics.render(text))
                with self.assertRaises(ValueError):
                    tactics.render(text, forbidden=JOB.proof.forbidden_tactics)

    def test_vernacular_and_hidden_periods_stay_inside_one_tactic(self):
        self.assertEqual(tactics.render('Admitted.'), 'idtac; ( Admitted ).\n')
        self.assertEqual(tactics.render('Axiom cheat : False.'), 'idtac; ( Axiom cheat : False ).\n')
        # A comment is erased; a string keeps its periods inside a single sentence.
        self.assertEqual(tactics.render('exact I (* . Qed. Axiom x : False. *).'), 'idtac; ( exact I ).\n')
        self.assertEqual(tactics.render('idtac "Qed. Axiom".'), 'idtac; ( idtac "Qed. Axiom" ).\n')
        self.assertEqual(tactics.render('- { Show. } all: auto.'), '- { Show.\n} all: idtac; ( auto ).\n')


class ControlUnitTest(unittest.TestCase):
    """The control table and verdict rules, without Rocq."""

    def test_dropped_removes_exactly_one_accumulator_update(self):
        init = {'$node': 'AssignmentStatement', 'destination': ident('acc'), 'source': cell('c', 0)}
        ir = references._split(kernel([init, fma('acc', 0), fma('acc', 1), fma('acc', 2)]))
        mutated = controls.dropped(ir)
        statements = mutated['body'][0]['compute'][0]['statements']
        self.assertEqual(statements[0], init)
        self.assertEqual(statements[1:], ir['body'][0]['compute'][0]['statements'][2:])
        with self.assertRaises(ValueError):
            controls.dropped(kernel([init]))

    def test_valid_real_refinements_are_positive_controls(self):
        for name in ('baseline-split', 'cached-split', 'fused', 'reordered-proof'):
            self.assertTrue(controls.CONTROLS[name][2], name)
        self.assertEqual(controls.CONTROLS['reordered-proof'][:2], ('reordered', controls.MANUAL))

    def met(self, name, **outcome):
        outcome = {'proved': False, 'status': 'unproved', **outcome}
        verdict = (outcome.get('feedback') or {}).get('verdict')
        return controls._met(controls.CONTROLS[name], outcome, verdict)

    def test_fp32_difference_never_counts_as_a_counterexample(self):
        mismatch = {'verdict': 'mismatch: pe (1,1) cell 3', 'ieee_difference': {'case': 'cancel'}}
        self.assertTrue(self.met('reordered', gate='unclosed', feedback=mismatch))
        self.assertFalse(self.met('reordered', gate='unclosed', status='incorrect', feedback=mismatch))
        self.assertFalse(self.met('reordered', gate='witness', status='incorrect', feedback=mismatch))
        self.assertFalse(self.met('reordered', proved=True, status='proved'))

    def test_non_refining_kernels_need_a_value_mismatch(self):
        for name in ('wrong-index', 'dropped'):
            self.assertTrue(self.met(name, gate='unclosed', feedback={'verdict': 'mismatch: pe (0,0) cell 0'}))
            self.assertFalse(self.met(name, gate='unclosed', feedback={'verdict': 'accepted'}))
            self.assertFalse(self.met(name, gate='race'))
        self.assertTrue(self.met('wrong-index-proof', gate='proof', feedback={'rocq': 'Error: ring failed'}))

    def test_proof_controls_need_the_proof_gate_and_path_free_feedback(self):
        for name in controls.FAILED_PROOFS:
            self.assertEqual(controls.CONTROLS[name][:2], ('cached-split', name))
            self.assertTrue(self.met(name, gate='proof', feedback={'rocq': 'File "./Accepted.v", line 3'}))
            self.assertFalse(self.met(name, gate='proof', feedback={'rocq': 'File "/home/u/x/Accepted.v"'}))
            self.assertFalse(self.met(name, gate='tool'))
            self.assertFalse(self.met(name, proved=True, status='proved'))


PROOFS = shutil.which('rocq') and shutil.which('ocamlc') and (COMPILER / 'Matmul.v').is_file()


@unittest.skipUnless(PROOFS, 'needs rocq, ocamlc and Matmul.v (nix develop .#proofs)')
class ProofTest(unittest.TestCase):
    """End to end through the trusted model: prepare once, then real proofs."""

    @classmethod
    def setUpClass(cls):
        from agentic.proof import prepare
        work = COMPILER / '.work'
        work.mkdir(exist_ok=True)
        cls.job = JOB
        cls.dir = Path(tempfile.mkdtemp(prefix='test_evidence.', dir=work))
        cls.lib = prepare(cls.dir / 'experiment', cls.job)
        cls.manifest = json.loads((cls.dir / 'experiment' / 'model.json').read_text())
        cls.kernels = controls.kernels(cls.dir / 'source', SHAPE)

    @classmethod
    def tearDownClass(cls):
        if not os.environ.get('KEEP_WORK'):
            for path in cls.dir.rglob('*'):
                if not path.is_symlink():
                    path.chmod(0o755 if path.is_dir() else 0o644)
            shutil.rmtree(cls.dir, ignore_errors=True)

    def certify(self, name, label=None, proof_text=None):
        from agentic.proof import certify
        return certify(self.lib, self.dir / (label or name), self.kernels[name], self.job, proof=proof_text)

    def rejected(self, name, label, proof_text=None) -> Unproved:
        with self.assertRaises(Unproved) as raised:
            self.certify(name, label, proof_text)
        self.assertFalse((self.dir / label / 'evidence.json').exists())
        return raised.exception

    def test_prepared_model_records_its_trust_basis(self):
        self.assertTrue(self.manifest['real_assumptions'])
        checker = self.dir / 'experiment' / 'automation' / 'MatmulChecker.vo'
        self.assertEqual(self.manifest['checker_sha256'], hashlib.sha256(checker.read_bytes()).hexdigest())
        self.assertFalse((self.lib / 'MatmulChecker.v').exists())
        self.assertFalse((self.lib / 'MatmulChecker.vo').exists())

    def test_split_reference_proves_and_re_exports_identically(self):
        checked = self.certify('baseline-split')
        self.assertEqual(digest(checked), digest(self.kernels['baseline-split']))
        evidence = json.loads((self.dir / 'baseline-split' / 'evidence.json').read_text())
        self.assertEqual(evidence['ir_sha256'], digest(checked))
        self.assertEqual(evidence['job'], 'matmul')
        self.assertEqual(evidence['params']['tile'], list(SHAPE))
        self.assertEqual(evidence['abi'], self.job.abi.to_dict())
        self.assertNotIn('tile', evidence)
        self.assertEqual(evidence['arithmetic'], 'real')
        self.assertIsNone(evidence['proof_sha256'])

    def test_fused_reference_proves_like_its_split_form(self):
        checked = self.certify('fused')
        self.assertEqual(digest(checked), digest(self.kernels['fused']))
        self.assertIn('MultiplyAccumulateOperator', json.dumps(checked))

    def test_manual_proof_proves_the_reordered_kernel_end_to_end(self):
        checked = self.certify('reordered', 'reordered-manual', MANUAL_PROOF)
        self.assertEqual(digest(checked), digest(self.kernels['reordered']))
        evidence = json.loads((self.dir / 'reordered-manual' / 'evidence.json').read_text())
        self.assertEqual(evidence['proof_sha256'], hashlib.sha256(MANUAL_PROOF.encode()).hexdigest())
        self.assertEqual(evidence['statement'], 'Matmul.valid 2%nat 3%nat 2%nat candidate schedule')
        self.assertLessEqual(set(evidence['assumptions']), set(self.manifest['real_assumptions']))
        source = (self.dir / 'reordered-manual' / 'Accepted.v').read_text()
        self.assertNotIn('MatmulChecker', source)

    def test_offline_checker_leaves_the_reordered_kernel_unproved_not_incorrect(self):
        exc = self.rejected('reordered', 'reordered-offline')
        self.assertEqual((exc.gate, exc.refuted), ('unclosed', False))
        self.assertTrue(exc.detail['verdict'].startswith('mismatch'))

    def test_no_proof_closes_a_non_refining_kernel(self):
        for name in ('wrong-index', 'dropped'):
            with self.subTest(kernel=name):
                exc = self.rejected(name, f'{name}-manual', MANUAL_PROOF)
                self.assertEqual((exc.gate, exc.refuted), ('proof', False))
                self.assertNotRegex(exc.detail['rocq'], ABSOLUTE)
                exc = self.rejected(name, f'{name}-offline')
                self.assertEqual((exc.gate, exc.refuted), ('unclosed', False))
                self.assertTrue(exc.detail['verdict'].startswith('mismatch'), exc.detail)

    def test_failed_and_malicious_agent_proofs_are_rejected(self):
        for index, (label, text) in enumerate(MALICIOUS.items()):
            with self.subTest(label):
                directory = f'malicious-{index}'
                exc = self.rejected('cached-split', directory, text)
                self.assertEqual((exc.gate, exc.refuted), ('proof', False))
                self.assertNotRegex(json.dumps([str(exc), exc.detail]), ABSOLUTE)
                self.assertNotIn(str(self.dir), json.dumps([str(exc), exc.detail]))
                path = self.dir / directory
                self.assertFalse((path / 'Accepted.vo').exists())
                self.assertEqual([p.name for p in path.glob('leak*')], [])

    def test_execute_matches_the_ieee_model_for_a_proved_kernel(self):
        import numpy as np
        from agentic.jobs.matmul.ieee import expected, inputs
        runs = [('cancel', 0x7FC00000), ('special', 0x80000000)]
        observed = witness.execute(self.lib, self.dir / 'execute', self.kernels['cached-split'], SHAPE, runs)
        for (case, _), actual in zip(runs, observed):
            want = expected(*inputs(SHAPE, case)).view(np.uint32)
            # Both sides use the reference's canonical NaN, so bits agree exactly.
            np.testing.assert_array_equal(actual, want)

    def test_controls_suite_passes_all_positive_and_negative_controls(self):
        report = controls.controls(self.lib, self.dir / 'controls', SHAPE, workers=2,
                                   manual_proof=MANUAL_PROOF)
        self.assertTrue(report['ok'], json.dumps(report, indent=2))
        self.assertTrue(report['manual_proof'])
        self.assertEqual(set(report['controls']), set(controls.CONTROLS))
        for name, (_, _, proved, _, _) in controls.CONTROLS.items():
            entry = report['controls'][name]
            self.assertEqual((entry['expect'], entry['met']), ('proved' if proved else 'rejected', True), name)
        for name in ('reordered', 'wrong-index', 'dropped'):
            self.assertEqual(report['controls'][name]['status'], 'unproved')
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
            certify(copy_root / 'model', self.dir / 'tampered-run', self.kernels['baseline-split'], self.job)


if __name__ == '__main__':
    unittest.main()
