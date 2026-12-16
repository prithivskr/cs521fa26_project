"""CLI policy: staging, budgets, endpoint selection, winner freezing and no fallback.

No model, proof or simulator runs: the expensive collaborators are replaced
by recorders so the controller's decisions can be checked deterministically.
"""

import contextlib
import io
import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from types import ModuleType
from unittest import mock

from agentic import __main__ as cli
from agentic import search
from agentic.proof import digest

IR = {'$node': 'Kernel', 'name': 'k'}


def candidate(root: Path, name: str, *, proved=True, validated=True, ir=IR, cycles=900) -> Path:
    """Session archive layout: archive/<id>/{checked,submission}.json + evaluation/outcome.json."""
    path = root / name
    (path / 'evaluation').mkdir(parents=True)
    (path / 'checked.json').write_text(json.dumps(ir))
    (path / 'submission.json').write_text('{"root": "main"}')
    (path / 'evaluation' / 'outcome.json').write_text(json.dumps({
        'proved': proved, 'validated': validated, 'cycles': cycles, 'ir_hash': digest(IR)}))
    return path


def unlock(path: Path) -> None:
    for item in [path, *path.rglob('*')]:
        item.chmod(0o755 if item.is_dir() else 0o644)


class Grammar(unittest.TestCase):
    def parse(self, *argv):
        with contextlib.redirect_stderr(io.StringIO()):
            return cli.parser().parse_args(argv)

    def test_budgets_cannot_exceed_long_pilot_caps(self):
        for flag, value in (('--tokens', '500001'), ('--launches', '51'), ('--seconds', '7201')):
            with self.subTest(flag=flag), self.assertRaises(SystemExit):
                self.parse('search', flag, value)
        args = self.parse('search')
        self.assertEqual((args.tokens, args.launches, args.seconds), (500_000, 50, 7200.0))

    def test_tile(self):
        self.assertEqual(self.parse('calibrate', '--shape', '4,4,4').tile, (4, 4, 4))
        self.assertIsNone(self.parse('replay', 'x.json').tile)
        for bad in ('2,3', '2,0,2', 'a,b,c'):
            with self.subTest(bad=bad), self.assertRaises(SystemExit):
                self.parse('controls', '--tile', bad)

    def test_unknown_strategy_is_a_usage_error(self):
        with contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(cli.main(['search', '--strategy', 'serial,greedy']), 2)

    def test_parallel_strategies_need_workers(self):
        with contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(cli.main(['search', '--strategy', 'shared', '--workers', '1']), 2)


class Staging(unittest.TestCase):
    def test_only_new_directories_below_work(self):
        outside = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, outside)
        for bad in (outside / 'x', cli.WORK, cli.WORK / '..' / 'escape'):
            with self.subTest(bad=bad), self.assertRaises(cli.Usage):
                cli._stage('t', bad)
        fresh = cli._stage('test-cli', None)
        self.addCleanup(shutil.rmtree, fresh)
        self.assertEqual(fresh.parent, cli.WORK)
        with self.assertRaises(cli.Usage):
            cli._stage('t', fresh)


class Endpoint(unittest.TestCase):
    ACCOUNT = {'CLOUDFLARE_ACCOUNT_ID': 'abc123', 'PATH': '/usr/bin'}

    def test_auto_prefers_cli_session_without_credentials(self):
        chosen = cli.endpoint('auto', None, dict(self.ACCOUNT))
        self.assertEqual((chosen['transport'], chosen['model']), ('cf', cli.DEFAULT_MODEL))

    def test_credentials_select_sdk_and_never_appear(self):
        secret = 'cf-secret-0123456789'
        chosen = cli.endpoint('auto', None, {**self.ACCOUNT, 'CLOUDFLARE_API_TOKEN': secret})
        self.assertEqual(chosen['transport'], 'openai')
        self.assertNotIn(secret, json.dumps(chosen))
        custom = cli.endpoint('auto', 'm', {'OPENAI_BASE_URL': 'http://127.0.0.1:9/v1',
                                            'OPENAI_API_KEY': secret, 'OPENAI_MODEL': 'x'})
        self.assertEqual(custom['model'], 'm')
        self.assertNotIn(secret, json.dumps(custom))

    def test_fail_closed(self):
        for transport, environ in (
                ('cf', {**self.ACCOUNT, 'OPENAI_API_KEY': 'k' * 12}),
                ('cf', {}),
                ('auto', {'OPENAI_BASE_URL': 'http://127.0.0.1:9/v1', 'CLOUDFLARE_API_TOKEN': 't' * 12}),
                ('openai', {})):
            with self.subTest(transport=transport, names=sorted(environ)), self.assertRaises(cli.Usage):
                cli.endpoint(transport, None, environ)


class Freeze(unittest.TestCase):
    def setUp(self):
        self.root = Path(tempfile.mkdtemp())
        self.addCleanup(lambda: (unlock(self.root), shutil.rmtree(self.root)))

    def test_frozen_copy_is_read_only_and_hashed(self):
        record = cli.freeze(candidate(self.root, 'c1'), self.root / 'winner')
        self.assertEqual(record['ir_hash'], digest(IR))
        with self.assertRaises(PermissionError):
            (self.root / 'winner' / 'checked.json').write_text('{}')
        # `validate` re-freezes an already frozen winner (flat layout).
        again = cli.freeze(self.root / 'winner', self.root / 'again')
        self.assertEqual(again['checked_sha256'], record['checked_sha256'])

    def test_refuses_unmeasured_or_tampered(self):
        for name, kwargs in (('unproved', {'proved': False}), ('unvalidated', {'validated': False}),
                             ('tampered', {'ir': {**IR, 'name': 'other'}})):
            with self.subTest(name=name), self.assertRaises(RuntimeError):
                cli.freeze(candidate(self.root, name, **kwargs), self.root / f'{name}-winner')


class Verdict(unittest.TestCase):
    def test_no_winner_never_claims(self):
        report = {'claim': 'no_candidate', 'fastest_compatible': 'cached-split',
                  'implementations': {'cached-split': {'cycles': 100}}}
        self.assertEqual(cli.verdict(None, report), ('no verified implementation', None))

    def test_speedup_only_with_matched_claim(self):
        winner = {'path': 'w'}
        report = {'claim': 'candidate_unqualified', 'median_speedup': 2.0,
                  'implementations': {'candidate': {'status': 'target_mismatch'}}}
        text, speedup = cli.verdict(winner, report)
        self.assertIsNone(speedup)
        self.assertIn('target_mismatch', text)
        text, speedup = cli.verdict(winner, {'claim': 'loss', 'fastest_compatible': 'b',
                                             'median_speedup': 0.8, 'implementations': {}})
        self.assertEqual((text, speedup), ('loss to b', 0.8))


class Redaction(unittest.TestCase):
    def test_account_id_and_url_credentials_are_scrubbed(self):
        env = {'CLOUDFLARE_ACCOUNT_ID': 'acct12345', 'CLOUDFLARE_API_TOKEN': 'tok-0123456789',
               'OPENAI_API_KEY': 'sk-0123456789'}
        message = ('401 for https://api.cloudflare.com/client/v4/accounts/acct12345/ai/v1 '
                   'with Bearer tok-0123456789 and https://u:p@proxy/v1 key sk-0123456789')
        cleaned = cli.redact(message, env)
        for secret in ('acct12345', 'tok-0123456789', 'sk-0123456789', 'u:p'):
            self.assertNotIn(secret, cleaned)


class SearchCommand(unittest.TestCase):
    """End-to-end controller flow with recorded collaborators."""

    def run_cli(self, outcome, *argv):
        compares, campaigns = [], []

        def prepare(directory):
            (directory / 'model').mkdir(parents=True)
            (directory / 'api').mkdir()
            (directory / 'model.json').write_text('{}')
            return directory / 'model'

        class Campaign:
            tools = []

            def __init__(self, arm, shape, feedback):
                self.arm, self.best_path = arm, None
                campaigns.append(self)

            def __call__(self, worker, reserve, shared):
                raise AssertionError('not called by the fake search')

            def best(self):
                return self.best_path

            def stats(self):
                return {'submissions': 1}

        async def fake_search(**kwargs):
            campaign = kwargs['session_factory']
            self.assertLessEqual(kwargs['tokens'], 500_000)
            return outcome(campaign, kwargs)

        def compare(lib, directory, shape, winner, repeats, *, proof_only=False, cases=None):
            compares.append(winner)
            self.cases.append(cases)
            implementations = {'cached-split': {'status': 'qualified', 'proved': True,
                                                'validated': True, 'cycles': 1000, 'samples': [1000]}}
            claim = 'no_candidate'
            if winner is not None:
                implementations['candidate'] = {'status': 'qualified', 'proved': True,
                                                'validated': True, 'cycles': 500, 'samples': [500]}
                claim = 'win'
            return {'claim': claim, 'fastest_compatible': 'cached-split', 'median_speedup':
                    2.0 if winner else None, 'implementations': implementations, 'cases': []}

        session = ModuleType('agentic.session')
        session.Campaign, session.prompt = Campaign, lambda shape, feedback: 'system'
        evaluate = ModuleType('agentic.evaluate')
        evaluate.compare = compare
        evaluate.sealed_cases = lambda: ('fast', 'special', f'random:{len(self.cases)}')
        self.cases = []
        work = cli.WORK / f'test-cli-{next(tempfile._get_candidate_names())}'
        self.addCleanup(lambda: work.exists() and (unlock(work), shutil.rmtree(work)))
        out = io.StringIO()
        with mock.patch.dict(sys.modules, {'agentic.session': session, 'agentic.evaluate': evaluate}), \
                mock.patch('agentic.proof.prepare', prepare), mock.patch.object(search, 'search', fake_search), \
                mock.patch.dict('os.environ', {'CLOUDFLARE_ACCOUNT_ID': 'abc123'}, clear=True), \
                contextlib.redirect_stdout(out), contextlib.redirect_stderr(io.StringIO()):
            status = cli.main(['search', '--work', str(work), '--transport', 'cf', *argv])
        manifest = json.loads((work / 'manifest.json').read_text())
        return status, manifest, compares, campaigns, out.getvalue()

    def test_no_winner_still_validates_baselines_without_fallback(self):
        status, manifest, compares, _, out = self.run_cli(lambda c, k: {'stop_reason': 'tokens'})
        self.assertEqual(status, 0)
        self.assertEqual(compares, [None])
        step = manifest['steps']['serial']
        self.assertEqual((step['verdict'], step['speedup'], step['winner']),
                         ('no verified implementation', None, None))
        self.assertIn('no verified implementation', out)

    def test_search_error_keeps_measured_winner(self):
        def outcome(campaign, kwargs):
            campaign.best_path = candidate(campaign.arm / 'archive', 'c7')
            raise search.EndpointError('endpoint lost tool support')

        status, manifest, compares, _, _ = self.run_cli(outcome, '--strategy', 'serial,shared',
                                                        '--workers', '2')
        self.assertEqual(status, 1)
        self.assertEqual(len(compares), 2)
        for strategy in ('serial', 'shared'):
            step = manifest['steps'][strategy]
            self.assertIn('EndpointError', step['error'])
            self.assertTrue(step['winner']['path'].endswith(f'arms/{strategy}/winner'))
            self.assertEqual(step['speedup'], 2.0)
        self.assertFalse(manifest['ok'])

    def test_freeze_failure_is_not_reported_as_no_candidate(self):
        from agentic.oracle import FINAL_CASES
        sealed = cli.WORK / f'test-cli-cases-{next(tempfile._get_candidate_names())}.json'
        sealed.write_text(json.dumps(list(FINAL_CASES)))
        self.addCleanup(sealed.unlink)

        def outcome(campaign, kwargs):
            campaign.best_path = candidate(campaign.arm / 'archive', 'c8', validated=False)
            return {'stop_reason': 'model_stop'}

        status, manifest, compares, _, out = self.run_cli(outcome, '--cases', str(sealed))
        self.assertEqual((status, compares), (1, []))
        step = manifest['steps']['serial']
        self.assertIn('not proved and measured', step['freeze_error'])
        self.assertIn('could not freeze', step['verdict'])
        self.assertNotIn('no verified implementation', out)

    def test_arms_share_budget_and_are_isolated(self):
        seen = []

        def outcome(campaign, kwargs):
            seen.append((kwargs['strategy'], kwargs['workers'], kwargs['tokens'], kwargs['launches'],
                         kwargs['seconds'], kwargs['directory']))
            return {'stop_reason': 'model_stop'}

        self.run_cli(outcome, '--strategy', 'serial,independent,shared', '--workers', '3',
                     '--tokens', '1000', '--launches', '2', '--seconds', '60')
        self.assertEqual([s[:5] for s in seen], [('serial', 1, 1000, 2, 60.0),
                                                ('independent', 3, 1000, 2, 60.0),
                                                ('shared', 3, 1000, 2, 60.0)])
        self.assertEqual(len({s[5] for s in seen}), 3)
        # One sealed case set, drawn once, validates every arm.
        self.assertEqual(self.cases, [('fast', 'special', 'random:0')] * 3)

    def test_cases_file_is_used_verbatim(self):
        from agentic.oracle import FINAL_CASES
        sealed = cli.WORK / f'test-cli-cases-{next(tempfile._get_candidate_names())}.json'
        sealed.write_text(json.dumps([*FINAL_CASES, 'bits:9']))
        self.addCleanup(sealed.unlink)
        _, manifest, _, _, _ = self.run_cli(lambda c, k: {}, '--cases', str(sealed))
        self.assertEqual(self.cases, [(*FINAL_CASES, 'bits:9')])
        self.assertEqual(manifest['steps']['cases']['origin'], str(sealed.resolve()))

    def test_bad_cases_rejected_before_prepare_and_search(self):
        from agentic.oracle import FINAL_CASES
        sealed = cli.WORK / f'test-cli-cases-{next(tempfile._get_candidate_names())}.json'
        self.addCleanup(sealed.unlink)
        called = []
        for content in (FINAL_CASES[:-1], (*FINAL_CASES, 'fast'), (*FINAL_CASES, 'bogus'),
                        (*FINAL_CASES, 'random:01')):
            sealed.write_text(json.dumps(list(content)))
            with mock.patch('agentic.proof.prepare', lambda d: called.append(d)), \
                    mock.patch.object(search, 'search', lambda **k: called.append(k)), \
                    contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(cli.main(['search', '--work', str(cli.WORK / 'never'),
                                           '--cases', str(sealed)]), 2)
            self.assertEqual(called, [])
            self.assertFalse((cli.WORK / 'never').exists())


class ValidateCommand(unittest.TestCase):
    """`validate` re-selects the winner with the real session ranking and never calls a model."""

    def test_fastest_eligible_archive_entry_is_frozen(self):
        from agentic import session
        arm = Path(tempfile.mkdtemp(dir=cli.WORK, prefix='test-cli-arm-'))
        self.addCleanup(shutil.rmtree, arm)
        records = (('c1', 'measured', 900), ('c2', 'measured', 700), ('c3', 'target_mismatch', 10))
        for seq, (cid, status, cycles) in enumerate(records):
            path = candidate(arm / 'archive', cid, cycles=cycles, validated=status == 'measured')
            (path / 'record.json').write_text(json.dumps({
                'id': cid, 'submitted_seconds': seq, 'status': status, 'proved': True,
                'validated': status == 'measured', 'cycles': cycles}))
        self.assertEqual(session.best(arm), arm / 'archive' / 'c2')
        work = cli.WORK / f'test-cli-validate-{next(tempfile._get_candidate_names())}'
        self.addCleanup(lambda: work.exists() and (unlock(work), shutil.rmtree(work)))
        seen = []

        def compare(lib, directory, shape, winner, repeats, *, proof_only=False, cases=None):
            seen.append(json.loads((winner / 'outcome.json').read_text())['cycles'])
            return {'claim': 'loss', 'fastest_compatible': 'cached-split', 'median_speedup': 0.5,
                    'cases': list(cases), 'implementations': {}}

        def prepare(directory):
            (directory / 'model').mkdir()
            (directory / 'model.json').write_text('{}')
            return directory / 'model'

        with mock.patch('agentic.evaluate.compare', compare), mock.patch('agentic.proof.prepare', prepare), \
                contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            status = cli.main(['validate', str(arm), '--work', str(work)])
        self.assertEqual((status, seen), (0, [700]))
        manifest = json.loads((work / 'manifest.json').read_text())
        self.assertEqual(manifest['steps']['arm']['verdict'], 'loss to cached-split')
        self.assertEqual(manifest['steps']['arm']['winner']['source'], str(arm / 'archive' / 'c2'))


if __name__ == '__main__':
    unittest.main()
