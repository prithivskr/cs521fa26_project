"""CLI policy: staging, budgets, endpoint selection and kernel selection.

No model, proof or simulator runs: the expensive collaborators are replaced
by recorders so the controller's decisions can be checked deterministically.
"""

import contextlib
import hashlib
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
from agentic.job import CompiledJob, FieldSpec, GridABI, ProofSpec
from agentic.proof import digest

IR = {'$node': 'Kernel', 'name': 'k'}
SCRIPT = '(* λ *)\r\n  exact I.\r\n'
SCRIPT_HASH = hashlib.sha256(SCRIPT.encode()).hexdigest()


def candidate(root: Path, name: str, *, proved=True, validated=True, ir=IR, cycles=900,
              manual=False) -> Path:
    """Session archive layout: archive/<id>/{checked,submission}.json + evaluation/outcome.json."""
    path = root / name
    (path / 'evaluation').mkdir(parents=True)
    (path / 'checked.json').write_text(json.dumps(ir))
    submission = {'root': 'main'}
    outcome = {'proved': proved, 'validated': validated, 'cycles': cycles, 'ir_hash': digest(IR)}
    if manual:
        submission.update(format='agentic.submission.v2', proof=SCRIPT, proof_sha256=SCRIPT_HASH)
        outcome['proof_sha256'] = SCRIPT_HASH
        (path / 'evaluation' / 'proof.v').write_bytes(SCRIPT.encode())
    (path / 'submission.json').write_text(json.dumps(submission))
    (path / 'evaluation' / 'outcome.json').write_text(json.dumps(outcome))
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

    def test_spec_and_spec_module_grammar_and_tile_rejection(self):
        args = self.parse('search', '--spec', 'examples/PingDouble.v', '--spec-module', 'CustomSpec')
        self.assertEqual(args.spec, Path('examples/PingDouble.v'))
        self.assertEqual(args.spec_module, 'CustomSpec')
        self.assertIsNone(args.tile)
        spec_path, spec_mod, _, tile = cli._resolve_job_args(args)
        self.assertEqual(spec_path, Path('examples/PingDouble.v').resolve())
        self.assertEqual(spec_mod, 'CustomSpec')
        self.assertIsNone(tile)
        for cmd in ('search', 'compile', 'public'):
            with self.subTest(cmd=cmd), contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(cli.main([cmd, '--spec', 'foo.v', '--tile', '2,3,2']), 2)
        with contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(cli.main(['search', '--spec', 'foo.v', '--start', 'spada']), 2)

    def test_compile_grammar(self):
        args = self.parse('compile', '--spec', 'examples/PingDouble.v', '--spec-module', 'Spec',
                          '--ir', 'k.json', '--proof', 'p.ltac', '--output', 'bundle', '--proof-only')
        self.assertEqual(args.spec, Path('examples/PingDouble.v'))
        self.assertEqual(args.spec_module, 'Spec')
        self.assertEqual(args.ir, Path('k.json'))
        self.assertEqual(args.proof, Path('p.ltac'))
        self.assertEqual(args.output, Path('bundle'))
        self.assertTrue(args.proof_only)
        self.assertEqual(args.repeats, 1)

        pos = self.parse('compile', 'MySpec.v', '--tokens', '1000000',
                         '--launches', '100', '--seconds', '14400', '-o', 'out_dir')
        self.assertEqual(pos.spec_file, Path('MySpec.v'))
        self.assertEqual((pos.tokens, pos.launches, pos.seconds), (1_000_000, 100, 14400.0))
        spec, mod, _, _ = cli._resolve_job_args(pos)
        self.assertEqual((spec, mod), (Path('MySpec.v').resolve(), 'Spec'))

        both = self.parse('compile', 'A.v', '--spec', 'B.v')
        with self.assertRaises(cli.Usage):
            cli._resolve_job_args(both)

        with mock.patch.dict('os.environ', {'SPADA_TOKENS': '123456', 'SPADA_LAUNCHES': '7',
                                            'SPADA_SECONDS': '900'}):
            env_args = self.parse('compile', 'MySpec.v')
        self.assertEqual((env_args.tokens, env_args.launches, env_args.seconds), (123456, 7, 900.0))

        with contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(cli.main(['compile', '--proof', 'p.ltac']), 2)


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

    def test_claude_subscription_isolated_from_api_keys(self):
        token = 'sk-ant-oat01-cli-test'
        env = {'CLAUDE_CODE_OAUTH_TOKEN': f' {token}\n', 'ANTHROPIC_MODEL': 'anthropic/claude-opus-4.8'}
        selected = cli.endpoint('auto', None, env)
        self.assertEqual((selected['transport'], selected['model']), ('claude', 'claude-opus-4-8'))
        env.update(OPENAI_BASE_URL='https://example.invalid/v1', OPENAI_API_KEY='unrelated-api-key')
        self.assertEqual(cli.endpoint('auto', 'gpt-test', env)['transport'], 'openai')
        chosen = cli.endpoint('claude', 'claude-sonnet-4-6', env)
        self.assertEqual(chosen['host'], 'https://api.anthropic.com/v1/messages')
        self.assertEqual(chosen['model'], 'claude-sonnet-4-6')
        self.assertNotIn(token, json.dumps(chosen))
        self.assertNotIn(token, cli.redact(f'invalid {token}', env))
        with self.assertRaises(cli.Usage):
            cli.endpoint('claude', 'gpt-test', env)

    def test_claude_never_falls_back_to_api_credentials(self):
        for token in (None, '', 'sk-ant-api03-not-oauth', 'sk-ant-oat01-whitespace here'):
            env = {'OPENAI_API_KEY': 'unrelated-api-key', 'CLOUDFLARE_ACCOUNT_ID': 'abc123'}
            if token is not None:
                env['CLAUDE_CODE_OAUTH_TOKEN'] = token
            with self.subTest(token=token), self.assertRaisesRegex(cli.Usage, 'claude setup-token'):
                cli.endpoint('claude', None, env)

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
        record = cli.freeze(candidate(self.root, 'c1', manual=True), self.root / 'winner')
        self.assertEqual(record['proof_sha256'], SCRIPT_HASH)
        self.assertEqual((self.root / 'winner' / 'proof.v').stat().st_mode & 0o777, 0o444)
        self.assertEqual(record['ir_hash'], digest(IR))
        with self.assertRaises(PermissionError):
            (self.root / 'winner' / 'checked.json').write_text('{}')
        # `validate` re-freezes an already frozen winner (flat layout).
        again = cli.freeze(self.root / 'winner', self.root / 'again')
        self.assertEqual(again['checked_sha256'], record['checked_sha256'])
        self.assertEqual((self.root / 'again' / 'proof.v').read_bytes(), SCRIPT.encode())

    def test_freeze_rejects_missing_or_conflicting_scripts(self):
        for name in ('missing', 'changed', 'submission', 'outcome', 'record'):
            with self.subTest(name=name):
                path = candidate(self.root, name, manual=True)
                script = path / 'evaluation' / 'proof.v'
                if name == 'missing':
                    script.unlink()
                elif name == 'changed':
                    script.write_bytes(SCRIPT.replace('\r\n', '\n').encode())
                elif name == 'submission':
                    (path / 'submission.json').write_text(json.dumps({
                        'format': 'agentic.submission.v2', 'proof': 'auto.', 'proof_sha256': SCRIPT_HASH}))
                elif name == 'outcome':
                    outcome = path / 'evaluation' / 'outcome.json'
                    data = json.loads(outcome.read_bytes())
                    del data['proof_sha256']
                    outcome.write_text(json.dumps(data))
                else:
                    (path / 'record.json').write_text('{"proof_sha256": null}')
                with self.assertRaisesRegex(ValueError, 'proof'):
                    cli.freeze(path, self.root / 'winner')

    def test_standalone_winner_replay_requires_original_proof(self):
        source = candidate(self.root, 'qualified', manual=True) / 'evaluation'
        (source / 'checked.json').write_text(json.dumps(IR))
        winner = self.root / 'winner'
        cli.freeze(source, winner)
        with mock.patch.object(cli, 'WORK', self.root), \
                mock.patch.object(cli, '_prepare', return_value=self.root / 'model'), \
                mock.patch('agentic.evaluate.certify', return_value=IR) as certify, \
                contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            work = self.root / 'fresh'
            self.assertEqual(cli.main(['replay', str(winner), '--proof-only', '--work', str(work)]), 0)
            self.assertEqual(certify.call_args.kwargs['proof'], SCRIPT)
            self.assertEqual((work / 'replay' / 'proof.v').read_bytes(), SCRIPT.encode())
            unlock(winner)
            (winner / 'proof.v').unlink()
            self.assertEqual(cli.main(['replay', str(winner / 'checked.json'), '--proof-only']), 2)
            certify.assert_called_once()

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
                  'implementations': {'candidate': {'status': 'simulation_failed'}}}
        text, speedup = cli.verdict(winner, report)
        self.assertIsNone(speedup)
        self.assertIn('simulation_failed', text)
        text, speedup = cli.verdict(winner, {'claim': 'loss', 'fastest_compatible': 'b',
                                             'median_speedup': 0.8, 'implementations': {}})
        self.assertEqual((text, speedup), ('loss to b', 0.8))

    def test_verified_claim_for_reference_free_job(self):
        winner = {'path': 'w'}
        report = {'claim': 'verified', 'implementations': {'candidate': {'cycles': 400}}}
        self.assertEqual(cli.verdict(winner, report), ('verified (no reference baseline)', None))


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

    def run_cli(self, outcome, *argv, optimize=False, result='win'):
        compares, campaigns = [], []

        def prepare(directory, spec):
            (directory / 'model').mkdir(parents=True)
            (directory / 'api').mkdir()
            (directory / 'model.json').write_text('{}')
            return directory / 'model'

        class Campaign:
            tools = []

            def __init__(self, arm, job, feedback, *, proof_only=False):
                self.arm, self.job, self.best_path, self.proof_only = arm, job, None, proof_only
                campaigns.append(self)

            def install_seed(self, **seed):
                (self.arm / 'archive' / 'spada').mkdir(parents=True)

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

        def compare(lib, directory, job, winner, repeats, *, proof_only=False):
            compares.append(winner)
            implementations = {'cached-split': {'status': 'qualified', 'proved': True,
                                                'validated': True, 'cycles': 1000, 'samples': [1000]}}
            claim = 'no_candidate'
            if winner is not None:
                implementations['candidate'] = {'status': 'qualified', 'proved': True,
                                                'validated': True, 'cycles': 500, 'samples': [500]}
                claim = 'win'
            base = 'cached-split'
            if optimize:
                if winner is not None:
                    claim = result
                if result == 'no_compatible_reference':
                    base = None
                    implementations['cached-split']['validated'] = False
                if result == 'candidate_unqualified':
                    implementations['candidate'].update(status='simulation_failed', validated=False)
                for label, entry in implementations.items():
                    dest = directory / label
                    dest.mkdir(parents=True)
                    ir = IR if label == 'candidate' else {**IR, 'name': label}
                    (dest / 'checked.json').write_text(json.dumps(ir))
                    (dest / 'outcome.json').write_text(json.dumps({**entry, 'ir_hash': digest(ir)}))
            return {'claim': claim, 'fastest_compatible': base, 'median_speedup':
                    2.0 if winner else None, 'implementations': implementations}

        session = ModuleType('agentic.session')
        session.Campaign, session.prompt = Campaign, lambda job, feedback, optimize: 'system'
        work = cli.WORK / f'test-cli-{next(tempfile._get_candidate_names())}'
        self.addCleanup(lambda: work.exists() and (unlock(work), shutil.rmtree(work)))
        out = io.StringIO()
        with mock.patch.dict(sys.modules, {'agentic.session': session}), \
                mock.patch('agentic.evaluate.compare', compare), \
                mock.patch('agentic.proof.prepare', prepare), mock.patch.object(search, 'search', fake_search), \
                mock.patch('agentic.evaluate.prepare_seed', return_value={'label': 'baseline-split'}), \
                mock.patch.dict('os.environ', {'CLOUDFLARE_ACCOUNT_ID': 'abc123'}, clear=True), \
                contextlib.redirect_stdout(out), contextlib.redirect_stderr(io.StringIO()):
            mode = [] if optimize else ['--start', 'cold']
            status = cli.main(['search', '--work', str(work), '--transport', 'cf', *mode, *argv])
        manifest = json.loads((work / 'manifest.json').read_text())
        return status, manifest, compares, campaigns, out.getvalue()

    def test_only_a_fresh_win_replaces_spada(self):
        def outcome(campaign, kwargs):
            campaign.best_path = candidate(campaign.arm / 'archive', 'c1', cycles=1)
            return {'stop_reason': 'tokens'}

        for result in ('win', 'tie', 'loss', 'insufficient_samples', 'candidate_unqualified',
                       'unmatched_protocol', 'identical_reference', 'no_compatible_reference'):
            with self.subTest(result=result):
                status, manifest, compares, _, _ = self.run_cli(outcome, optimize=True, result=result)
                step = manifest['steps']['serial']
                self.assertEqual(compares[0].name, 'challenger')
                self.assertEqual(step['report']['claim'], result)
                if result == 'no_compatible_reference':
                    self.assertEqual(status, 1)
                    self.assertIsNone(step['winner'])
                    self.assertFalse((compares[0].parent / 'winner').exists())
                    continue
                self.assertEqual(status, 0)
                winner = Path(step['winner']['path'])
                ir = json.loads((winner / 'checked.json').read_text())
                self.assertEqual(ir['name'], 'k' if result == 'win' else 'cached-split')
                self.assertEqual(step['speedup'], 2.0 if result == 'win' else None)

    def test_tampered_challenger_is_reported_and_never_displaces_spada(self):
        def outcome(campaign, kwargs):
            campaign.best_path = candidate(campaign.arm / 'archive', 'c1', ir={**IR, 'name': 'other'})
            return {'stop_reason': 'tokens'}

        status, manifest, compares, _, _ = self.run_cli(outcome, optimize=True)
        self.assertEqual((status, compares), (1, [None]))
        step = manifest['steps']['serial']
        self.assertIn('hash', step['freeze_error'])
        self.assertEqual(step['winner']['implementation'], 'cached-split')

    def test_no_rewrite_keeps_fastest_fresh_reference_not_initial_seed(self):
        status, manifest, compares, _, _ = self.run_cli(lambda c, k: {'stop_reason': 'tokens'},
                                                       optimize=True)
        self.assertEqual((status, compares), (0, [None]))
        self.assertEqual(manifest['steps']['seed']['parent'], 'baseline-split')
        step = manifest['steps']['serial']
        self.assertEqual(step['winner']['implementation'], 'cached-split')
        self.assertIsNone(step['speedup'])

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
        def outcome(campaign, kwargs):
            campaign.best_path = candidate(campaign.arm / 'archive', 'c8', validated=False)
            return {'stop_reason': 'model_stop'}

        status, manifest, compares, _, out = self.run_cli(outcome)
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


class ValidateCommand(unittest.TestCase):
    """`validate` re-selects the winner with the real session ranking and never calls a model."""

    def test_revalidation_uses_challenger_not_retained_baseline(self):
        arm = Path(tempfile.mkdtemp(dir=cli.WORK, prefix='test-cli-arm-'))
        self.addCleanup(lambda: (unlock(arm), shutil.rmtree(arm)))
        candidate(arm, 'winner', cycles=900)
        candidate(arm, 'challenger', cycles=950)
        work = cli.WORK / f'test-cli-validate-{next(tempfile._get_candidate_names())}'
        self.addCleanup(lambda: (unlock(work), shutil.rmtree(work)))
        seen = []

        def compare(lib, directory, job, winner, repeats, *, proof_only=False):
            seen.append(json.loads((winner / 'outcome.json').read_text())['cycles'])
            candidate(directory, 'cached-split', cycles=880)
            return {'claim': 'loss', 'fastest_compatible': 'cached-split', 'median_speedup': 0.9,
                    'implementations': {'cached-split': {'cycles': 880}}}

        with mock.patch('agentic.evaluate.compare', compare), \
                mock.patch.object(cli, '_prepare', return_value=work / 'model'), \
                contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            status = cli.main(['validate', str(arm), '--work', str(work)])
        self.assertEqual((status, seen), (0, [950]))
        self.assertEqual(json.loads((work / 'winner' / 'outcome.json').read_text())['cycles'], 880)

    def test_fastest_eligible_archive_entry_is_frozen(self):
        from agentic import session
        arm = Path(tempfile.mkdtemp(dir=cli.WORK, prefix='test-cli-arm-'))
        self.addCleanup(shutil.rmtree, arm)
        records = (('c1', 'measured', 900), ('c2', 'measured', 700), ('c3', 'simulation_failed', 10))
        for seq, (cid, status, cycles) in enumerate(records):
            path = candidate(arm / 'archive', cid, cycles=cycles, validated=status == 'measured')
            (path / 'record.json').write_text(json.dumps({
                'id': cid, 'submitted_seconds': seq, 'status': status, 'proved': True,
                'validated': status == 'measured', 'cycles': cycles}))
        self.assertEqual(session.best(arm), arm / 'archive' / 'c2')
        work = cli.WORK / f'test-cli-validate-{next(tempfile._get_candidate_names())}'
        self.addCleanup(lambda: work.exists() and (unlock(work), shutil.rmtree(work)))
        seen = []

        def compare(lib, directory, job, winner, repeats, *, proof_only=False):
            seen.append(json.loads((winner / 'outcome.json').read_text())['cycles'])
            return {'claim': 'loss', 'fastest_compatible': 'cached-split', 'median_speedup': 0.5,
                    'implementations': {}}

        def prepare(directory, spec):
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


class CompileCommand(unittest.TestCase):
    """`compile` direct mode emits standalone program bundles for any Rocq spec."""

    def setUp(self):
        self.root = Path(tempfile.mkdtemp(prefix='test-cli-compile-'))
        self.addCleanup(shutil.rmtree, self.root, ignore_errors=True)
        self.spec_file = self.root / 'PingDouble.v'
        self.spec_file.write_text('(* BEGIN PUBLIC CONTRACT *)\nDefinition spec := True.\n(* END PUBLIC CONTRACT *)\n')
        self.ir_file = self.root / 'ping.json'
        self.ir_file.write_text(json.dumps(IR))
        self.proof_file = self.root / 'ping.ltac'
        self.proof_file.write_text(SCRIPT)
        self.job = CompiledJob(
            name='PingDouble',
            abi=GridABI(
                width=2, height=1,
                fields=(FieldSpec('u', 4, 'f32', 'input', False),
                        FieldSpec('v', 4, 'f32', 'output', False)),
            ),
            proof=ProofSpec(
                spec_file=self.spec_file,
                spec_module='PingDouble',
                goal_expr='PingDouble.Spec.valid candidate schedule',
                header='From SpatialCSL Require Import SpadaIR PingDouble.\n',
            ),
            contract_file=self.spec_file,
            source_files=(self.spec_file,),
            params={'spec': 'PingDouble.v', 'module': 'Spec'},
        )

    def _run_direct(self, *, proof_only: bool = False):
        work = cli.WORK / f'test-cli-compile-{next(tempfile._get_candidate_names())}'
        self.addCleanup(lambda: work.exists() and (unlock(work), shutil.rmtree(work)))
        output = self.root / f'bundle-{"proof" if proof_only else "full"}'

        def fake_prepare_rocq_spec(directory, spec, *, spec_module='Spec'):
            self.assertEqual(spec, self.spec_file.resolve())
            self.assertEqual(spec_module, 'Spec')
            (directory / 'model').mkdir(parents=True)
            (directory / 'model.json').write_text('{}')
            return directory / 'model', self.job

        def fake_evaluate(lib, path, ir, job, reserve, *, proof=None, proof_only=False, fast_profile=True):
            self.assertEqual(ir, IR)
            self.assertEqual(job, self.job)
            self.assertEqual(proof, SCRIPT)
            path.mkdir(parents=True)
            (path / 'checked.json').write_text(json.dumps(IR))
            (path / 'proof').mkdir()
            (path / 'proof' / 'evidence.json').write_text(json.dumps({'job': job.name, 'ir_sha256': digest(IR)}))
            (path / 'proof.v').write_bytes(proof.encode())
            if proof_only:
                return {'status': 'proved', 'proved': True, 'validated': False, 'cycles': None, 'ir_hash': digest(IR)}
            device = path / 'device'
            (device / 'out').mkdir(parents=True)
            (device / 'layout.csl').write_text('// layout')
            (device / 'code_0_0.csl').write_text('// pe')
            (device / 'out' / 'out.json').write_text('{}')
            (device / 'build.json').write_text(json.dumps({'abi': job.abi.to_dict()}))
            (path / 'run.json').write_text(json.dumps({'ok': True, 'cycles': 420}))
            reserve()
            return {'status': 'measured', 'proved': True, 'validated': True, 'cycles': 420, 'ir_hash': digest(IR)}

        argv = ['compile', '--spec', str(self.spec_file), '--ir', str(self.ir_file),
                '--proof', str(self.proof_file), '--output', str(output), '--work', str(work)]
        if proof_only:
            argv.append('--proof-only')
        with mock.patch.object(cli, 'prepare_rocq_spec', fake_prepare_rocq_spec), \
                mock.patch('agentic.evaluate.evaluate', fake_evaluate), \
                contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            status = cli.main(argv)
        manifest = json.loads((work / 'manifest.json').read_text())
        return status, output, manifest

    def test_direct_compile_emits_bundle_from_spec_ir_and_proof(self):
        status, output, manifest = self._run_direct(proof_only=False)
        self.assertEqual(status, 0)
        self.assertTrue(manifest['ok'])
        self.assertEqual(manifest['settings']['mode'], 'direct')
        self.assertEqual(json.loads((output / 'ir.json').read_text()), IR)
        self.assertEqual(json.loads((output / 'abi.json').read_text()), self.job.abi.to_dict())
        self.assertEqual(json.loads((output / 'evidence.json').read_text())['job'], 'PingDouble')
        self.assertEqual((output / 'proof.v').read_bytes(), SCRIPT.encode())
        self.assertEqual((output / 'layout.csl').read_text(), '// layout')
        self.assertEqual((output / 'code_0_0.csl').read_text(), '// pe')
        self.assertTrue((output / 'out' / 'out.json').is_file())
        self.assertTrue((output / 'build.json').is_file())
        self.assertTrue((output / 'run.json').is_file())
        for name in ('ir.json', 'abi.json', 'evidence.json', 'proof.v', 'layout.csl', 'out/'):
            self.assertIn(name, manifest['steps']['bundle']['files'])

    def test_direct_compile_proof_only_omits_device_artifacts(self):
        status, output, manifest = self._run_direct(proof_only=True)
        self.assertEqual(status, 0)
        self.assertTrue(manifest['ok'])
        for name in ('ir.json', 'abi.json', 'evidence.json', 'proof.v'):
            self.assertTrue((output / name).is_file(), name)
        self.assertFalse((output / 'layout.csl').exists())
        self.assertFalse((output / 'out').exists())

    def test_compile_rejects_existing_output_directory(self):
        existing = self.root / 'already-exists'
        existing.mkdir()
        with contextlib.redirect_stderr(io.StringIO()):
            status = cli.main(['compile', '--spec', str(self.spec_file), '--ir', str(self.ir_file),
                               '--output', str(existing)])
        self.assertEqual(status, 2)

    def test_synthesize_compile_proof_only_with_positional_spec(self):
        work = self.root / 'synth-work'
        output = self.root / 'synth-out'

        def fake_prepare_rocq_spec(directory, spec, *, spec_module='Spec'):
            self.assertEqual(spec, self.spec_file.resolve())
            (directory / 'model').mkdir(parents=True)
            (directory / 'api').mkdir(parents=True)
            (directory / 'model.json').write_text('{}')
            return directory / 'model', self.job

        async def fake_search_arm(args, job, strategy, arm, model, seed, *, proof_only=False):
            self.assertTrue(proof_only)
            cand = candidate(arm / 'archive', 'w0.0', proved=True, validated=False, cycles=None, manual=True)
            return {'stop_reason': 'model_stop', 'stats': {'tokens': {'used': 500, 'limit': args.tokens},
                                                           'launches': {'used': 0, 'limit': args.launches}}}, cand, {}

        def fake_compare(lib, directory, job, winner, repeats, *, proof_only=False):
            self.assertTrue(proof_only)
            self.assertIsNotNone(winner)
            cand_dir = directory / 'candidate'
            (cand_dir / 'proof').mkdir(parents=True)
            (cand_dir / 'checked.json').write_text(json.dumps(IR))
            (cand_dir / 'proof' / 'evidence.json').write_text(json.dumps({'job': job.name}))
            (cand_dir / 'proof.v').write_bytes(SCRIPT.encode())
            return {'claim': 'proof_only', 'implementations': {'candidate': {'status': 'proved', 'proved': True,
                                                                             'validated': False, 'cycles': None}}}

        with mock.patch.object(cli, 'WORK', self.root), \
                mock.patch.object(cli, 'prepare_rocq_spec', fake_prepare_rocq_spec), \
                mock.patch.object(cli, 'endpoint', return_value={'transport': 'openai',
                                                                 'model': 'gpt-test', 'host': 'https://api.example/v1'}), \
                mock.patch.object(cli, '_search_arm', fake_search_arm), \
                mock.patch('agentic.evaluate.compare', fake_compare), \
                contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            status = cli.main(['compile', str(self.spec_file), '--proof-only',
                               '--tokens', '100000', '--launches', '0', '--seconds', '300',
                               '-o', str(output), '--work', str(work)])
        self.assertEqual(status, 0)
        self.assertEqual(json.loads((output / 'ir.json').read_text()), IR)
        self.assertEqual(json.loads((output / 'abi.json').read_text()), self.job.abi.to_dict())
        self.assertEqual((output / 'proof.v').read_bytes(), SCRIPT.encode())
        self.assertFalse((output / 'layout.csl').exists())


if __name__ == '__main__':
    unittest.main()
