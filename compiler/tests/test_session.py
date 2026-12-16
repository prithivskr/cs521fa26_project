import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import threading
import unittest
from unittest import mock

from agentic import search, session
from agentic.job import CompiledJob, FieldSpec, GridABI, ProofSpec
from agentic.jobs.matmul import matmul_job
from agentic.proof import MAX_PROOF, digest, save
from agentic.search import BudgetExhausted

ROOT = Path(__file__).resolve().parents[1]
ROCQ = shutil.which('rocq')
CONTRACT = '(* BEGIN PUBLIC CONTRACT *)\nDefinition contract := tt.\n(* END PUBLIC CONTRACT *)\n'
PROOF = 'unfold Matmul.valid. (* proof body *)\n  reflexivity.\n'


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

    def __call__(self, lib, path, ir, job, reserve, *, proof=None, proof_only=False, fast_profile=True):
        self.calls.append({'ir': ir, 'proof': proof, 'fast_profile': fast_profile})
        path.mkdir(parents=True)
        save(path / 'proposal.json', ir)
        evidence = {'ir_hash': digest(ir), 'proved': False, 'validated': False, 'cycles': None}
        if 'proved' not in ir:
            evidence.update(status='incorrect', gate='ir:abi', error='ir:abi: missing a field c',
                            feedback={'advice': 'the kernel does not match the a/b/c interface'})
            return evidence
        if not ir['proved'] or (proof and proof.strip() == 'Show.'):
            evidence.update(status='unproved', gate='proof', error=f'proof: failed in {path}/proof/Accepted.v',
                            feedback={'diagnostic': f'{path}/proof/Accepted.v: goal: Matmul.valid'})
            return evidence
        evidence['proved'] = True
        save(path / 'checked.json', ir)
        if proof_only:
            evidence['status'] = 'proved'
            return evidence
        (path / 'device').mkdir()
        reserve()
        if not ir['ok']:
            evidence.update(status='simulation_failed', observation={
                'status': 'runtime_error', 'stage': 'done',
                'run_dir': str(path / 'device' / 'runs' / '000-run'),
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
        self.job = matmul_job((2, 3, 2))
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
                            ('proof_context', lambda ir, order, job:
                             f'Definition candidate := {ir["name"]}.\nDefinition schedule := {order}.\n'
                             f'Theorem accepted : {session.proof_goal(job)}.\nProof.\n'),
                            ('validate', lambda ir, abi: [(0, 0), (1, 0)] if ir.get('proved') is not None
                             else (_ for _ in ()).throw(ValueError('missing a field c')))):
            patcher = mock.patch.object(session, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)
        patcher = mock.patch.object(session.profiling, 'diagnose', self.diagnose)
        patcher.start()
        self.addCleanup(patcher.stop)

    def campaign(self, feedback='deep'):
        return session.Campaign(self.directory, self.job, feedback=feedback)

    def write(self, worker, ir, root='main'):
        revision = worker.workspace.revision
        result = worker('edit', {'revision': revision, 'definitions': [
            {'name': root, 'type': 'kernel', 'body': json.dumps(ir)}]})
        self.assertNotIn('error', result, result)
        return result['revision']

    def submit(self, worker, ir, hypothesis='try', proof=PROOF):
        revision = self.write(worker, ir)
        return worker('submit', {'revision': revision, 'root': 'main', 'hypothesis': hypothesis,
                                 'proof': proof, 'prediction': 'proves'})

    def seed(self, campaign):
        ir = kernel(300)
        source = self.directory / 'reference'
        outcome = Evaluator()(None, source, ir, campaign.job, Budget())
        save(source / 'outcome.json', outcome)
        device = source / 'device'
        (device / 'lowered').mkdir()
        (device / 'lowered' / 'code_0_0.csl').write_text('raw output')
        (device / 'code_0_0.csl').write_text('adapted for host')
        run = device / 'runs' / '000-run'
        run.mkdir(parents=True)
        save(run / 'result.json', {'cycles': 300})
        (run / 'sim.log').write_text('large log')
        snapshot = {'format': 'agentic.workspace.v1', 'revision': 1, 'definitions': [
            {'name': 'summa', 'type': 'kernel', 'body': json.dumps(ir)}]}
        campaign.install_seed('split-round', source, snapshot)
        return source

    def test_schemas_use_only_native_keywords(self):
        normalized, _ = search.normalize_tools(session.TOOLS)
        self.assertEqual(len(normalized), len(session.TOOLS))
        names = [t['function']['name'] for t in session.tools('fast')]
        self.assertNotIn('diagnose', names)
        self.assertIn('diagnose', [t['function']['name'] for t in session.tools('deep')])
        with self.assertRaises(ValueError):
            session.tools('verbose')

    def test_submit_requires_proof_in_schema_and_session(self):
        worker = self.campaign()(0, Budget(), False)
        args = {'revision': self.write(worker, kernel(300)), 'root': 'main',
                'hypothesis': 'test', 'prediction': '300'}
        _, schemas = search.normalize_tools(worker.campaign.tools)
        for request in (args, *({**args, 'proof': p} for p in (None, {}, '', 'a' * (MAX_PROOF + 1)))):
            self.assertIn('proof', search.validate(schemas['submit'], request))
            self.assertIn('proof', worker('submit', request)['error'])
        self.assertIn('proof', worker('submit', {**args, 'proof': '  '})['error'])
        self.assertFalse(self.evaluate.calls)
        self.assertEqual(worker('history', {})['candidates'], [])

    def test_prompt_is_cold(self):
        text = session.prompt(self.job) + session.EXAMPLE + self.campaign().contract
        for word in ('summa', 'baseline', 'reference kernel:', 'cached', 'broadcast', 'cannon'):
            self.assertNotIn(word, text.lower().replace('no reference kernels', ''))
        self.assertIn('a[i + k*mt] = A[y*mt + i][x*kt + k]', text)
        self.assertIn('Gates, in order:', text)
        self.assertIn('Matmul.valid', text)
        self.assertIn('refinement proof', text)
        self.assertIn('real_ops', text)
        self.assertNotIn('RN32', text)
        self.assertIn('inspect("context")', text)
        self.assertIn('inspect("model"', text)
        self.assertNotIn('prove it automatically', text)
        self.assertIn('store destination index', text)
        self.assertNotIn('diagnose', session.prompt(self.job, 'cycles'))

    def test_prompt_and_tools_are_problem_agnostic(self):
        spec_file = self.directory / 'PingSpec.v'
        spec_file.write_text('(* BEGIN PUBLIC CONTRACT *)\nDefinition ping_ok := True.\n(* END PUBLIC CONTRACT *)\n')
        generic = CompiledJob(
            name='ping',
            abi=GridABI(
                width=2, height=1,
                fields=(FieldSpec('u', 4, 'f32', 'input', False),
                        FieldSpec('v', 4, 'f32', 'output', False)),
            ),
            proof=ProofSpec(
                spec_file=spec_file,
                spec_module='PingSpec',
                goal_expr='PingSpec.Spec.valid candidate schedule',
                header='From SpatialCSL Require Import SpadaIR PingSpec.\n',
            ),
            contract_file=spec_file,
        )
        forbidden = re.compile(
            r'\b(?:matmul|summa(?:_[a-z0-9_]+)?|mt|kt|nt|2x2|tolerance|error\s+budget|fp32\s+error)\b',
            re.IGNORECASE,
        )
        for optimize in (False, True):
            text = session.prompt(generic, 'deep', optimize=optimize)
            schema_text = json.dumps(session.tools('deep', optimize=optimize))
            combined = text + '\n' + schema_text
            self.assertIsNone(forbidden.search(combined), f'leaked matmul term: {forbidden.findall(combined)}')
            for literal in ('matmul', '2x2', 'error budget', 'tolerance'):
                self.assertNotIn(literal, combined.lower())
            self.assertIn('Job: ping on a 2x1 PE rectangle', text)
            self.assertIn('PingSpec.Spec.valid candidate schedule', text)
            self.assertIn('u[4]', text)
            self.assertIn('v[4]', text)

    def test_optimization_prompt_and_schemas_are_opt_in(self):
        prompt = session.prompt(self.job, 'cycles', optimize=True)
        self.assertIn('revision 1', prompt)
        self.assertIn('summa', prompt)
        self.assertIn('inspect("csl", "spada")', prompt)
        self.assertNotIn('diagnose', prompt)
        self.assertNotIn('no reference kernels', prompt)
        for optimize in (True, False):
            schema = session.tools('fast', optimize=optimize)
            search.normalize_tools(schema)
            functions = {t['function']['name']: t['function'] for t in schema}
            self.assertNotIn('diagnose', functions)
            subjects = functions['inspect']['parameters']['properties']['subject']['enum']
            self.assertEqual('csl' in subjects, optimize)

    def test_seed_is_editable_but_not_an_agent_challenger(self):
        campaign = self.campaign()
        self.seed(campaign)
        first = campaign(0, Budget(), False)
        second = campaign(1, Budget(), False)
        self.assertIsNone(campaign.best())
        self.assertIsNone(session.best(self.directory))
        stats = campaign.stats()
        self.assertEqual((stats['evaluated'], stats['measured'], stats['launches']), (0, 0, 0))
        for worker in (first, second):
            self.assertEqual(worker('history', {})['best'], 'spada')
            self.assertEqual(worker('history', {})['workspace'], {'revision': 1, 'base': 'spada'})
            check = worker('check', {'root': 'summa', 'revision': 1})
            self.assertEqual(check['duplicate_of'], 'spada')
            self.assertEqual(worker('profile', {'kernel': 'spada'})['profile']['cycles'], 300)
            self.assertEqual(worker('inspect', {'subject': 'ir', 'target': 'spada:cycles'})['ir'], '300')
            self.assertIn('no submitted proof', worker('inspect', {'subject': 'proof', 'target': 'spada'})['error'])
            submitted = worker('submit', {'root': 'summa', 'revision': 1, 'proof': 'Show.',
                                          'hypothesis': f'private{worker.worker}', 'prediction': '300'})
            self.assertIn('no new proof checked', submitted['duplicate'])
            self.assertEqual(submitted['candidate']['worker'], -1)
        self.assertFalse(self.evaluate.calls)
        changed = self.write(first, kernel(400), 'summa')
        checked = first('check', {'revision': changed, 'root': 'summa'})
        self.assertEqual(checked['changed_from'], {'base': 'spada', 'paths': ['cycles']})
        slow = first('submit', {'revision': changed, 'root': 'summa', 'proof': PROOF,
                                'hypothesis': 'alternative', 'prediction': 'faster'})
        self.assertEqual(slow['candidate']['parent'], 'spada')
        self.assertEqual(slow['versus']['parent']['cycles_delta'], 100)
        self.assertEqual(slow['versus']['best']['id'], 'spada')
        self.assertEqual(first('history', {})['best'], 'spada')
        self.assertEqual(first('checkout', {'kernel': 'spada'})['root'], 'summa')
        self.assertEqual(first.workspace.check(first.workspace.revision, 'summa'), kernel(300))
        self.assertEqual(second.workspace.check(1, 'summa'), kernel(300))
        view = second('inspect', {'subject': 'candidate', 'target': 'spada'})
        self.assertEqual(view['children'], [])
        self.assertEqual(view['resubmitted_hypotheses'], ['private1'])
        stats = campaign.stats()
        self.assertEqual((stats['evaluated'], stats['proved'], stats['measured']), (1, 1, 1))
        self.assertEqual(campaign.best().name, 'w0.0')
        self.assertEqual(session.best(self.directory), campaign.best())
        reopened = self.campaign()
        self.assertEqual(reopened.best(), campaign.best())
        third = reopened(2, Budget(), True)
        self.assertNotIn('resubmitted_hypotheses', third('inspect', {'subject': 'candidate', 'target': 'spada'}))
        self.assertIn('duplicate', self.submit(third, kernel(300)))
        self.assertEqual(self.submit(third, kernel(200))['versus']['parent']['cycles_delta'], -100)
        self.assertEqual(third('history', {})['best'], 'w2.0')
        self.assertEqual(session.best(self.directory).name, 'w2.0')
        result = session.replay(campaign.archive / 'spada', self.directory, campaign.job)
        self.assertEqual((result['replayed'], result['cycles']), ('spada', 300))
        self.assertIsNone(self.evaluate.calls[-1]['proof'])

    def test_model_reads_only_listed_sources_in_exact_pages(self):
        model = self.directory / 'model'
        text = 'A\r\n' + 'x' * (session.MAX_TEXT + 4) + '\nExample.\n'
        (model / 'SpadaIR.v').write_bytes(text.encode())
        (model / 'SpadaExamples.v').write_text('Example.\n')
        private = model / 'MatmulChecker.v'
        private.write_text('private tactics')
        (model / 'SpadaRaces.v').symlink_to(private)
        (model / 'Other.v').write_text('not a verification source')
        worker = self.campaign()(0, Budget(), False)

        def read(target=''):
            return worker('inspect', {'subject': 'model', 'target': target})

        self.assertEqual(read(), {'compiled': ['Matmul.v', 'SpadaIR.v'], 'examples': ['SpadaExamples.v']})
        self.assertEqual(read('Matmul.v')['model'], CONTRACT)
        self.assertEqual(read('SpadaExamples.v')['model'], 'Example.\n')
        self.assertEqual(read('SpadaIR.v:1-1')['model'], 'A\r\n')
        page = read('SpadaIR.v:2-2')
        self.assertEqual(len(page['model']), session.MAX_TEXT)
        self.assertEqual(read(page['next'])['model'], 'xxxx\n')
        page, parts = read('SpadaIR.v'), []
        while True:
            parts.append(page['model'])
            self.assertLessEqual(len(parts), 4)
            if 'next' not in page:
                break
            page = read(page['next'])
        self.assertEqual(''.join(parts), text)
        for bad in ('MatmulChecker.v', 'SpadaRaces.v', 'Other.v', 'SpadaIR.vo', './Matmul.v',
                    '../model/SpadaIR.v', str(model / 'Matmul.v'), 'Matmul.v:0', 'Matmul.v:4',
                    'Matmul.v:2-1', 'Matmul.v:1+99999', 'Matmul.v:foo'):
            result = read(bad)
            self.assertIn('error', result, bad)
            self.assertNotIn(str(self.directory), str(result))
            self.assertNotIn('private tactics', str(result))
        (model / 'Matmul.v').unlink()
        (model / 'Matmul.v').symlink_to(private)
        self.assertIn('error', read('Matmul.v'))
        with self.assertRaises(FileNotFoundError):
            self.campaign()

    def test_context_follows_valid_check_and_survives_failed_proof(self):
        worker = self.campaign()(0, Budget(), False)
        context = {'subject': 'context'}
        self.assertIn('error', worker('inspect', context))
        ir = kernel(300, tag='x' * (session.MAX_TEXT + 1))
        revision = self.write(worker, ir)
        args = {'revision': revision, 'root': 'main'}
        result = worker('check', args)
        self.assertIn('Matmul.valid', result['goal'])
        self.assertEqual(result['schedule'], [(0, 0), (1, 0)])
        full = session.proof_context(ir, result['schedule'], worker.campaign.job)
        first = worker('inspect', context)
        self.assertEqual(first['revision'], revision)
        second = worker('inspect', {**context, 'target': first['next']})
        self.assertEqual(first['context'] + second['context'], full)
        worker('submit', {**args, 'proof': 'Show.', 'hypothesis': 'goals', 'prediction': 'fails'})
        tail = worker('inspect', {**context, 'target': '3-4'})
        self.assertEqual(tail['context'], f'Theorem accepted : {result["goal"]}.\nProof.\n')
        invalid = self.write(worker, {'$node': 'Kernel'})
        self.assertFalse(worker('check', {'revision': invalid, 'root': 'main'})['valid'])
        self.assertIn('error', worker('inspect', context))

    def test_csl_is_bounded_and_confined_to_visible_raw_output(self):
        campaign = self.campaign('cycles')
        source = self.seed(campaign)
        raw = source / 'device' / 'lowered' / 'code_0_0.csl'
        raw.write_text('other experiment')
        first, second = campaign(0, Budget(), False), campaign(1, Budget(), False)

        def read(worker, target):
            return worker('inspect', {'subject': 'csl', 'target': target})

        self.assertEqual(read(first, 'spada/code_0_0.csl')['csl'], 'raw output')
        self.assertNotIn('profile', first('profile', {'kernel': 'spada'}))
        self.submit(first, kernel(200))
        lowered = campaign.archive / 'w0.0' / 'evaluation' / 'device' / 'lowered'
        lowered.mkdir()
        (lowered / 'layout.csl').write_text('x' * session.MAX_TEXT + 'end')
        (lowered / 'secret.csl').symlink_to(raw)
        (lowered / 'data.json').write_text('private')
        self.assertEqual(read(first, 'w0.0')['files'], ['layout.csl'])
        page = read(first, 'w0.0/layout.csl')
        self.assertEqual(page['csl'], 'x' * session.MAX_TEXT)
        self.assertEqual(read(first, page['next'])['csl'], 'end')
        for path in ('secret.csl', '../layout.csl', 'data.json', 'layout.csl:-1', 'layout.csl:99999999'):
            self.assertIn('error', read(first, f'w0.0/{path}'))
        for target in ('w0.0', 'w0.0/layout.csl'):
            self.assertEqual(read(second, target)['error'], 'unknown candidate "w0.0"')
        self.assertEqual(read(self.campaign()(2, Budget(), False), 'spada/code_0_0.csl')['csl'], 'raw output')

    def test_seed_diagnostics_keep_independent_caches_and_findings_private(self):
        campaign = self.campaign()
        source = self.seed(campaign)
        shared = campaign(0, Budget(), True)
        independent = campaign(1, Budget(), False)
        other = campaign(2, Budget(), False)
        args = {'kernel': 'spada', 'region': 'exec:kernel'}

        def diagnose(device, region, ir, abi, reserve):
            run = device / 'runs' / '000-run'
            self.assertTrue((run / 'result.json').is_file())
            self.assertFalse((run / 'sim.log').exists())
            cache = device / 'diagnose' / 'finding.json'
            cached = cache.exists()
            if not cached:
                reserve()
                cache.parent.mkdir(exist_ok=True)
                cache.write_text(f'sample-{self.diagnose.call_count}')
            return {'cached': cached, 'findings': [{'inferred': cache.read_text()}]}

        self.diagnose.side_effect = diagnose
        for worker in (shared, independent, other):
            self.assertNotIn('findings', worker('history', {}))
            self.assertFalse(worker('diagnose', args)['cached'])
            self.assertEqual(worker.launches, 1)
        self.assertTrue(independent('diagnose', args)['cached'])
        self.assertEqual(independent.launches, 1)
        for index, worker in enumerate((shared, independent, other), 1):
            findings = worker('history', {})['findings']
            self.assertEqual(set(findings), {f'spada exec:kernel: sample-{index}'})
        peer = campaign(3, Budget(), True)
        self.assertTrue(peer('diagnose', args)['cached'])
        self.assertFalse((source / 'device' / 'diagnose').exists())

    def test_independent_workers_cannot_see_or_fork(self):
        campaign = self.campaign()
        first, second = campaign(0, Budget(), False), campaign(1, Budget(), False)
        result = self.submit(first, kernel(500))
        self.assertEqual(result['candidate']['id'], 'w0.0')
        absent = second('profile', {'kernel': 'w9.9'})['error']
        for tool, args in (('profile', {'kernel': 'w0.0'}), ('checkout', {'kernel': 'w0.0'}),
                           ('inspect', {'subject': 'candidate', 'target': 'w0.0'}),
                           ('inspect', {'subject': 'proof', 'target': 'w0.0:1-2'}),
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
                                      'proof': 'Show.', 'hypothesis': 'same', 'prediction': 'same'})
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

    def test_repair_same_ir_across_workers_and_reopen(self):
        campaign = self.campaign()
        first, peer = campaign(0, Budget(), True), campaign(1, Budget(), True)
        ir = kernel(300)
        failure = self.submit(first, ir, proof='Show.')
        self.assertEqual((failure['gate'], failure['candidate']['status']), ('proof', 'unproved'))
        self.assertIn('Matmul.valid', failure['detail']['diagnostic'])
        self.assertNotIn(str(self.directory), json.dumps(failure))
        self.assertEqual(peer('inspect', {'subject': 'proof', 'target': 'w0.0'})['proof'], 'Show.')
        self.assertIn('duplicate', self.submit(peer, ir, proof='Show.'))
        args = {'revision': peer.workspace.revision, 'root': 'main'}
        self.assertNotIn('duplicate_of', peer('check', args))
        changed = peer('submit', {**args, 'proof': 'Show.\n', 'hypothesis': 'again', 'prediction': 'fails'})
        self.assertNotIn('duplicate', changed)
        self.assertEqual(changed['candidate']['id'], 'w1.0')
        self.assertEqual(campaign.stats()['launches'], 0)
        for cid, script in (('w0.0', 'Show.'), ('w1.0', 'Show.\n')):
            folder = campaign.archive / cid
            submission = json.loads((folder / 'submission.json').read_text())
            self.assertEqual(submission['proof'], script)
            self.assertEqual(submission['proof_sha256'], hashlib.sha256(script.encode()).hexdigest())
            self.assertFalse((folder / 'checked.json').exists())
        reopened = self.campaign()
        worker = reopened(2, Budget(), True)
        self.assertEqual(self.submit(worker, ir, proof='Show.')['candidate']['id'], 'w0.0')
        self.assertEqual(self.submit(worker, ir, proof='Show.\n')['candidate']['id'], 'w1.0')
        repaired = worker('submit', {'revision': worker.workspace.revision, 'root': 'main',
                                     'proof': PROOF, 'hypothesis': 'fixed', 'prediction': '300'})
        self.assertEqual(repaired['candidate']['status'], 'measured')
        self.assertEqual(repaired['candidate']['parent'], 'w1.0')
        self.assertEqual(reopened.stats()['launches'], 1)
        other = self.campaign()(3, Budget(), True)
        duplicate = self.submit(other, ir, proof='Show.')
        self.assertIn('no new proof checked', duplicate['duplicate'])
        self.assertEqual(duplicate['candidate']['id'], 'w2.0')
        self.assertEqual(other('inspect', {'subject': 'proof', 'target': 'w2.0:2-2'})['proof'],
                         '  reflexivity.\n')
        self.assertEqual([call['proof'] for call in self.evaluate.calls], ['Show.', 'Show.\n', PROOF])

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
        self.assertEqual(saved['job'], 'matmul')
        self.assertEqual(saved['abi'], self.job.abi.to_dict())
        self.assertEqual(saved['params'], self.job.params)
        self.assertNotIn('shape', saved)
        self.assertEqual(saved['snapshot']['revision'], 1)
        self.assertEqual(json.loads(saved['snapshot']['definitions'][0]['body'])['cycles'], 300)
        self.assertEqual(saved['ir_hash'], digest(kernel(300)))
        self.assertEqual(saved['proof'], PROOF)
        self.assertEqual(saved['proof_sha256'], hashlib.sha256(PROOF.encode()).hexdigest())
        record = json.loads((campaign.archive / 'w0.0' / 'record.json').read_text())
        self.assertEqual(record['proof_sha256'], saved['proof_sha256'])
        result = session.replay(self.directory / 'archive' / 'w0.0', self.directory, self.job)
        self.assertEqual((result['replayed'], result['cycles']), ('w0.0', 300))
        self.assertEqual(self.evaluate.calls[-1]['proof'], PROOF)
        with self.assertRaises(ValueError):
            session.replay(self.directory / 'archive' / 'w0.0', self.directory, matmul_job((2, 2, 2)))

    def test_replay_rejects_missing_null_or_tampered_proof_and_preserves_legacy(self):
        campaign = self.campaign()
        worker = campaign(0, Budget(), False)
        self.submit(worker, kernel(300), proof='Show.')
        source = campaign.archive / 'w0.0'
        submission = json.loads((source / 'submission.json').read_text())
        for key, value in (('proof', None), ('proof', PROOF), ('proof_sha256', 'bad')):
            save(source / 'submission.json', {**submission, key: value})
            with self.assertRaises(ValueError):
                session.replay(source, self.directory, campaign.job)
        for keys in (('proof',), ('proof_sha256',), ('proof', 'proof_sha256')):
            save(source / 'submission.json', {k: v for k, v in submission.items() if k not in keys})
            with self.assertRaises(ValueError):
                session.replay(source, self.directory, campaign.job)
        self.assertEqual(len(self.evaluate.calls), 1)
        save(source / 'submission.json', submission)
        replayed = session.replay(source, self.directory, campaign.job, proof_only=True)
        self.assertEqual(replayed['status'], 'unproved')
        self.assertEqual(self.evaluate.calls[-1]['proof'], 'Show.')

        legacy = self.directory / 'legacy'
        legacy.mkdir()
        saved = {k: v for k, v in submission.items() if k not in ('proof', 'proof_sha256')}
        save(legacy / 'submission.json', {**saved, 'format': 'agentic.submission.v1', 'id': 'w0.1'})
        self.assertEqual(session.replay(legacy, self.directory, campaign.job, proof_only=True)['status'], 'proved')
        self.assertIsNone(self.evaluate.calls[-1]['proof'])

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
        self.assertEqual(result['candidate']['status'], 'simulation_failed')
        self.assertIn('runtime_error', result['observation'])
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
        directory, region, ir, abi, reserve = self.diagnose.call_args.args
        self.assertEqual(directory, self.directory / 'archive' / 'w0.0' / 'evaluation' / 'device')
        self.assertEqual((region, ir['cycles'], abi), ('exec:pe:0,0', 300, self.job.abi))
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
                                                       'proof': PROOF, 'hypothesis': 'h', 'prediction': 'p'})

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

    def test_concurrent_distinct_proofs_measure_one_ir_once(self):
        campaign = self.campaign()
        workers = [campaign(index, Budget(), True) for index in range(4)]
        start = threading.Barrier(len(workers))
        results = [None] * len(workers)

        def run(index):
            start.wait()
            results[index] = self.submit(workers[index], kernel(300), proof=f'(* {index} *) {PROOF}')

        threads = [threading.Thread(target=run, args=(index,)) for index in range(len(workers))]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        self.assertEqual(len(self.evaluate.calls), 1)
        self.assertEqual(campaign.stats()['launches'], 1)
        self.assertEqual(len({r['candidate']['id'] for r in results}), 1)
        self.assertEqual(sum('duplicate' in r for r in results), 3)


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
