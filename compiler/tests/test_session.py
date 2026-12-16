import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import threading
import unittest
from unittest import mock

from agentic import search, session
from agentic.proof import digest, save
from agentic.search import BudgetExhausted

ROOT = Path(__file__).resolve().parents[1]
ROCQ = shutil.which('rocq')
CONTRACT = '(* BEGIN PUBLIC CONTRACT *)\nDefinition contract := tt.\n(* END PUBLIC CONTRACT *)\n'


class FakeWorkspace:
    """Workspace stand-in: the root body is the JSON IR it materializes."""

    def __init__(self, path, lib):
        self.path = Path(path)
        self.path.mkdir(parents=True, exist_ok=True)
        self.revisions = [{}]

    @property
    def revision(self):
        return len(self.revisions) - 1

    def _next(self, revision, change):
        if revision != self.revision:
            raise ValueError(f'stale revision {revision}; current is {self.revision}')
        definitions = dict(self.revisions[-1])
        change(definitions)
        self.revisions.append(definitions)
        return {'revision': self.revision}

    def edit(self, name, revision, type, body):
        if body == 'bad':
            raise ValueError(f'cannot elaborate {name}')
        out = self._next(revision, lambda d: d.__setitem__(name, (type, body)))
        return {**out, 'name': name, 'dependencies': [], 'dependents': []}

    def remove(self, name, revision):
        return self._next(revision, lambda d: d.pop(name))

    def snapshot(self, revision=None):
        definitions = self.revisions[self.revision if revision is None else revision]
        return {'format': 'agentic.workspace.v1', 'revision': self.revision if revision is None else revision,
                'definitions': [{'name': n, 'type': t, 'body': b} for n, (t, b) in definitions.items()]}

    def restore(self, snapshot):
        definitions = {d['name']: (d['type'], d['body']) for d in snapshot['definitions']}
        self.revisions.append(definitions)
        return {'revision': self.revision}

    def check(self, revision, root):
        if revision > self.revision:
            raise ValueError(f'unknown revision {revision}')
        return json.loads(self.revisions[revision][root][1])


def kernel(cycles=None, proved=True, ok=True, tag=''):
    return {'$node': 'Kernel', 'name': f'k{tag}', 'cycles': cycles, 'proved': proved, 'ok': ok}


class Evaluator:
    """evaluate() stand-in honoring the real gate order and side effects."""

    def __init__(self):
        self.calls = []

    def __call__(self, lib, path, ir, shape, reserve, *, proof_only=False, fast_profile=True):
        self.calls.append({'ir': ir, 'fast_profile': fast_profile})
        path.mkdir(parents=True)
        save(path / 'proposal.json', ir)
        evidence = {'ir_hash': digest(ir), 'proved': False, 'validated': False, 'cycles': None}
        if 'proved' not in ir:
            evidence.update(status='incorrect', gate='ir:abi', error='ir:abi: missing a field c',
                            feedback={'advice': 'the kernel does not match the a/b/c interface'})
            return evidence
        if not ir['proved']:
            evidence.update(status='unproved', error=f'proof: failed in {path}/proof/Accepted.v')
            return evidence
        evidence['proved'] = True
        save(path / 'checked.json', ir)
        (path / 'device').mkdir()
        reserve()
        if not ir['ok']:
            evidence.update(status='target_mismatch', observation={
                'mismatches': 1, 'run_dir': str(path / 'device' / 'runs' / '000-fast'),
                'artifacts': {'log': str(path / 'sim.log')},
                'errors': [f'error: assertion failed in {path}/device/out/runner.py']})
            return evidence
        if fast_profile:
            evidence['profile'] = {'cycles': ir['cycles'], 'pe_cycles': {'max': ir['cycles'] // 2},
                                   'artifact': 'device/profile.json'}
        evidence.update(status='measured', validated=True, cycles=ir['cycles'])
        return evidence


class Budget:
    def __init__(self, launches=10, seconds=60):
        self.left, self.seconds = launches, seconds

    def __call__(self):
        if self.left <= 0:
            raise BudgetExhausted('simulator launch budget exhausted')
        self.left -= 1

    def remaining(self):
        return {'tokens': 1000, 'launches': self.left, 'seconds': self.seconds}


class CampaignTest(unittest.TestCase):
    def setUp(self):
        self.directory = Path(tempfile.mkdtemp(prefix='test-session.'))
        self.addCleanup(shutil.rmtree, self.directory, ignore_errors=True)
        (self.directory / 'model').mkdir()
        (self.directory / 'model' / 'Matmul.v').write_text(CONTRACT)
        (self.directory / 'api').mkdir()
        (self.directory / 'api' / 'SpadaIR.vo').write_bytes(b'')
        self.evaluate = Evaluator()
        self.diagnose = mock.Mock(return_value={
            'question': 'exec', 'target': 'pe:0,0', 'cached': False, 'launches': 1,
            'findings': [{'region': 'pe:0,0', 'inferred': 'mostly idle', 'next_probe': 'try wait:'}],
            'artifact': 'diagnostics/1'})
        for name, value in (('Workspace', FakeWorkspace), ('evaluate', self.evaluate),
                            ('validate', lambda ir, shape: [] if ir.get('proved') is not None
                             else (_ for _ in ()).throw(ValueError('missing a field c')))):
            patcher = mock.patch.object(session, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)
        patcher = mock.patch.object(session.profiling, 'diagnose', self.diagnose)
        patcher.start()
        self.addCleanup(patcher.stop)

    def campaign(self, feedback='deep'):
        return session.Campaign(self.directory, (2, 3, 2), feedback=feedback)

    def write(self, worker, ir, root='main'):
        revision = worker.workspace.revision
        result = worker('edit', {'revision': revision, 'definitions': [
            {'name': root, 'type': 'kernel', 'body': json.dumps(ir)}]})
        self.assertNotIn('error', result, result)
        return result['revision']

    def submit(self, worker, ir, hypothesis='try'):
        revision = self.write(worker, ir)
        return worker('submit', {'revision': revision, 'root': 'main', 'hypothesis': hypothesis,
                                 'prediction': 'proves'})

    def test_schemas_use_only_native_keywords(self):
        normalized, _ = search.normalize_tools(session.TOOLS)
        self.assertEqual(len(normalized), len(session.TOOLS))
        names = [t['function']['name'] for t in session.tools('fast')]
        self.assertNotIn('diagnose', names)
        self.assertIn('diagnose', [t['function']['name'] for t in session.tools('deep')])
        with self.assertRaises(ValueError):
            session.tools('verbose')

    def test_prompt_is_cold(self):
        text = session.prompt((2, 3, 2)) + session.EXAMPLE + self.campaign().contract
        for word in ('summa', 'baseline', 'reference kernel:', 'cached', 'broadcast', 'cannon'):
            self.assertNotIn(word, text.lower().replace('no reference kernels', ''))
        self.assertIn('a[i+k*2] = A[y*2+i][x*3+k]', text)
        self.assertIn('LOCAL tile dimensions', text)
        self.assertIn('Gates, in order:', text)
        self.assertIn('store destination index', text)
        self.assertNotIn('diagnose', session.prompt((2, 3, 2), 'cycles'))

    def test_independent_workers_cannot_see_or_fork(self):
        campaign = self.campaign()
        first, second = campaign(0, Budget(), False), campaign(1, Budget(), False)
        result = self.submit(first, kernel(500))
        self.assertEqual(result['candidate']['id'], 'w0.0')
        absent = second('profile', {'kernel': 'w9.9'})['error']
        for tool, args in (('profile', {'kernel': 'w0.0'}), ('checkout', {'kernel': 'w0.0'}),
                           ('inspect', {'subject': 'candidate', 'target': 'w0.0'}),
                           ('inspect', {'subject': 'ir', 'target': 'w0.0'}),
                           ('diagnose', {'kernel': 'w0.0', 'region': 'exec:pe:0,0'})):
            self.assertEqual(second(tool, args)['error'], absent.replace('w9.9', 'w0.0'), tool)
        history = second('history', {})
        self.assertEqual(history['candidates'], [])
        self.assertIsNone(history['best'])
        # Identical IR is evaluated again: a dedup hit would reveal the other worker's work.
        again = self.submit(second, kernel(500))
        self.assertEqual(again['candidate']['id'], 'w1.0')
        self.assertNotIn('duplicate', again)
        self.assertEqual(len(self.evaluate.calls), 2)
        self.assertNotIn('versus', again)

    def test_shared_workers_branch_and_deduplicate(self):
        campaign = self.campaign()
        first, second = campaign(0, Budget(), True), campaign(1, Budget(), True)
        self.submit(first, kernel(500))
        checkout = second('checkout', {'kernel': 'w0.0'})
        self.assertEqual(checkout['root'], 'main')
        self.assertEqual(second.workspace.revision, checkout['revision'])
        duplicate = second('submit', {'revision': checkout['revision'], 'root': 'main',
                                      'hypothesis': 'same', 'prediction': 'same'})
        self.assertEqual(duplicate['candidate']['id'], 'w0.0')
        self.assertIn('duplicate', duplicate)
        self.assertEqual(len(self.evaluate.calls), 1)
        better = self.submit(second, kernel(400))
        self.assertEqual(better['candidate']['parent'], 'w0.0')
        self.assertEqual(better['versus']['parent']['cycles_delta'], -100)
        self.assertIn('profile', better)
        self.assertNotIn('artifact', better['profile'])
        record = json.loads((self.directory / 'archive' / 'w0.0' / 'record.json').read_text())
        self.assertEqual(record['resubmissions'][0]['hypothesis'], 'same')
        lines = first('history', {})['candidates']
        self.assertTrue(any(line.startswith('w1.0 <- w0.0: 400 cycles') for line in lines), lines)

    def test_best_spans_workers_and_survives_reopen(self):
        campaign = self.campaign()
        first, second = campaign(0, Budget(), False), campaign(1, Budget(), False)
        self.submit(first, kernel(900, tag='a'))
        self.submit(first, kernel(100, ok=False, tag='b'))
        self.submit(first, kernel(None, proved=False, tag='c'))
        self.submit(second, kernel(700, tag='d'))
        rejected = self.submit(second, {'$node': 'Kernel'})  # structurally invalid
        self.assertEqual((rejected['gate'], rejected['candidate']['status']), ('ir:abi', 'incorrect'))
        self.assertIn('a/b/c', rejected['detail']['advice'])
        best = campaign.best()
        self.assertEqual(best.name, 'w1.0')
        self.assertTrue((best / 'checked.json').is_file())
        self.assertFalse((self.directory / 'archive' / 'w0.2' / 'checked.json').exists())
        self.assertEqual(session.best(self.directory), best)
        stats = campaign.stats()
        self.assertEqual((stats['evaluated'], stats['proved'], stats['measured']), (5, 3, 2))
        self.assertEqual(stats['by_status']['incorrect'], 1)
        reopened = self.campaign()
        self.assertEqual(reopened.best(), best)
        worker = reopened(0, Budget(), False)
        self.assertEqual(self.submit(worker, kernel(50, tag='e'))['candidate']['id'], 'w0.3')
        self.assertEqual(reopened.best().name, 'w0.3')
        self.assertEqual(self.submit(worker, kernel(900, tag='a'))['candidate']['id'], 'w0.0')

    def test_submission_is_replayable_and_immutable(self):
        campaign = self.campaign()
        worker = campaign(0, Budget(), False)
        self.submit(worker, kernel(300))
        self.write(worker, kernel(200))  # later edits must not touch the frozen snapshot
        saved = json.loads((self.directory / 'archive' / 'w0.0' / 'submission.json').read_text())
        self.assertEqual(saved['snapshot']['revision'], 1)
        self.assertEqual(json.loads(saved['snapshot']['definitions'][0]['body'])['cycles'], 300)
        self.assertEqual(saved['ir_hash'], digest(kernel(300)))
        result = session.replay(self.directory / 'archive' / 'w0.0', self.directory, (2, 3, 2))
        self.assertEqual((result['replayed'], result['cycles']), ('w0.0', 300))
        with self.assertRaises(ValueError):
            session.replay(self.directory / 'archive' / 'w0.0', self.directory, (2, 2, 2))

    def test_budget_exhaustion_keeps_the_candidate(self):
        campaign = self.campaign()
        worker = campaign(0, Budget(launches=0), False)
        with self.assertRaises(BudgetExhausted) as caught:
            self.submit(worker, kernel(300))
        self.assertEqual(caught.exception.result['candidate']['status'], 'budget_exhausted')
        self.assertTrue(caught.exception.result['candidate']['proved'])
        self.assertIsNone(campaign.best())
        # A budget stop is not an outcome of the program: a reopened campaign evaluates it again.
        worker = self.campaign()(0, Budget(), False)
        retried = self.submit(worker, kernel(300))
        self.assertEqual((retried['candidate']['id'], retried['candidate']['status']), ('w0.1', 'measured'))

    def test_no_evaluation_after_the_deadline(self):
        campaign = self.campaign()
        worker = campaign(0, Budget(seconds=0), False)
        with self.assertRaises(BudgetExhausted):
            self.submit(worker, kernel(300))
        self.assertEqual(self.evaluate.calls, [])
        self.assertEqual(list((self.directory / 'archive').iterdir()), [])
        with self.assertRaises(ValueError):
            campaign(0, Budget(), True)  # a worker ID keeps its visibility

    def test_failed_launch_observation_has_no_host_paths(self):
        worker = self.campaign()(0, Budget(), False)
        result = self.submit(worker, kernel(300, ok=False))
        self.assertEqual(result['candidate']['status'], 'target_mismatch')
        self.assertIn('mismatches', result['observation'])
        self.assertNotIn(str(self.directory), json.dumps(result))
        self.assertNotIn('run_dir', result['observation'])

    def test_regions_hide_lowering_in_cycles_arm(self):
        calls = []
        with mock.patch.object(session.profiling, 'regions',
                               lambda ir, directory: calls.append(directory) or {'regions': []}):
            arm = self.campaign('cycles')
            worker = arm(0, Budget(), False)
            self.submit(worker, kernel(300))
            device = self.directory / 'archive' / 'w0.0' / 'evaluation' / 'device'
            (device / 'layout.csl').write_text('')
            worker('inspect', {'subject': 'regions', 'target': 'w0.0'})
            fast = self.campaign('fast')(0, Budget(), False)
            fast('inspect', {'subject': 'regions', 'target': 'w0.0'})
            (device / 'layout.csl').unlink()  # e.g. build_failed: no lowered layout
            fast('inspect', {'subject': 'regions', 'target': 'w0.0'})
        self.assertEqual(calls, [None, device, None])

    def test_feedback_levels(self):
        cycles = self.campaign('cycles')(0, Budget(), False)
        result = self.submit(cycles, kernel(300))
        self.assertFalse(self.evaluate.calls[-1]['fast_profile'])
        self.assertNotIn('profile', result)
        self.assertIn('unknown tool', cycles('diagnose', {'kernel': 'w0.0', 'region': 'exec:kernel'})['error'])

    def test_diagnose_spends_budget_and_records(self):
        campaign = self.campaign()
        budget = Budget()
        worker = campaign(0, budget, False)
        self.submit(worker, kernel(300))
        result = worker('diagnose', {'kernel': 'w0.0', 'region': 'exec:pe:0,0'})
        self.assertEqual(result['findings'][0]['inferred'], 'mostly idle')
        self.assertNotIn('artifact', result)
        directory, region, ir, shape, reserve = self.diagnose.call_args.args
        self.assertEqual(directory, self.directory / 'archive' / 'w0.0' / 'evaluation' / 'device')
        self.assertEqual((region, ir['cycles'], shape), ('exec:pe:0,0', 300, (2, 3, 2)))
        reserve()
        self.assertEqual(budget.left, 8)
        history = worker('history', {})
        self.assertEqual(history['budget']['launches'], 8)
        self.assertIn('mostly idle', history['findings'][0])
        self.submit(worker, kernel(None, proved=False, tag='x'))
        self.assertIn('no measurement', worker('diagnose', {'kernel': 'w0.1', 'region': 'exec:kernel'})['error'])

    def test_edit_batches_and_reports_first_failure(self):
        worker = self.campaign()(0, Budget(), False)
        result = worker('edit', {'revision': 0, 'definitions': [
            {'name': 'one', 'type': 'nat', 'body': '1'}, {'name': 'two', 'type': 'nat', 'body': 'bad'},
            {'name': 'three', 'type': 'nat', 'body': '3'}]})
        self.assertEqual((result['revision'], result['applied'], result['failed']), (1, ['one'], 'two'))
        self.assertIn('stale revision 0', worker('edit', {'revision': 0, 'remove': ['one']})['error'])
        result = worker('edit', {'revision': 1, 'definitions': [
            {'name': 'main', 'type': 'kernel', 'body': json.dumps(kernel(1))}], 'remove': ['one'],
            'root': 'main'})
        self.assertEqual((result['revision'], result['removed']), (3, ['one']))
        self.assertTrue(result['check']['valid'])
        self.assertIn('Kernel', worker('inspect', {'subject': 'ir'})['ir'])

    def test_errors_hide_paths_and_concurrent_duplicates_evaluate_once(self):
        campaign = self.campaign()
        workers = [campaign(index, Budget(), True) for index in range(4)]
        revisions = [self.write(worker, kernel(None, proved=False)) for worker in workers]
        results = [None] * 4

        def run(index):
            results[index] = workers[index]('submit', {'revision': revisions[index], 'root': 'main',
                                                       'hypothesis': 'h', 'prediction': 'p'})

        threads = [threading.Thread(target=run, args=(index,)) for index in range(4)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        self.assertEqual(len(self.evaluate.calls), 1)
        self.assertEqual(len({r['candidate']['id'] for r in results}), 1)
        error = next(r['error'] for r in results if 'duplicate' not in r)
        self.assertNotIn(str(self.directory), error)
        self.assertIn('<path>', error)


@unittest.skipUnless(ROCQ, 'rocq not on PATH; run inside nix develop')
class RocqExample(unittest.TestCase):
    def test_public_example_checks(self):
        (ROOT / '.work').mkdir(exist_ok=True)
        stage = Path(tempfile.mkdtemp(prefix='test-session.', dir=ROOT / '.work'))
        self.addCleanup(shutil.rmtree, stage, ignore_errors=True)
        lib = stage / 'api'
        lib.mkdir()
        shutil.copyfile(ROOT.parent / 'verif' / 'SpadaIR.v', lib / 'SpadaIR.v')
        subprocess.run([ROCQ, 'compile', '-q', '-Q', '.', 'SpatialCSL', 'SpadaIR.v'],
                       cwd=lib, check=True, capture_output=True)
        workspace = session.Workspace(stage / 'workspace', lib)
        for definition in session.EXAMPLE_DEFINITIONS:
            workspace.edit(definition['name'], workspace.revision, definition['type'], definition['body'])
        ir = workspace.check(workspace.revision, 'ping')
        self.assertEqual(ir['name'], 'ping')
        self.assertIn('Send', session._render(ir))
        self.assertEqual(session._summary(ir)['statements'], {'send': 1, 'receive': 1, 'for': 1})


if __name__ == '__main__':
    unittest.main()
