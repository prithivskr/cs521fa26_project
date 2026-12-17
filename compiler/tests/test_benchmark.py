"""Benchmark driver: arm supervision, recovery without double spending, report hygiene.

Uses a fake `./run` that writes the CLI's on-disk layout; no model, proof or SDK.
"""
import contextlib
import io
import json
import os
import shutil
import sys
import tempfile
import textwrap
import time
import unittest
import uuid
from pathlib import Path
from unittest import mock

import benchmark

SECRET = 'sk-test-' + uuid.uuid4().hex
PROMPT = 'PRIVATE PROMPT TEXT that must never reach the report'

FAKE = textwrap.dedent(r'''
    import json, os, signal, sys, time
    from pathlib import Path
    argv = sys.argv[1:]
    if argv[0] == '--help':
        print('usage'); sys.exit(0)
    if argv[0] == 'public':
        print('prompt for', argv[2]); sys.exit(0)
    def opt(name):
        return argv[argv.index(name) + 1]
    config = Path(os.environ['FAKE_CONFIG'])
    work = Path(opt('--work'))
    tile = opt('--tile')
    def write(path, value):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(value))
    def report(winner):
        impl = {'baseline-split': {'status': 'qualified', 'proved': True, 'validated': True,
                                   'cycles': 1000, 'samples': [990, 1000, 1010]},
                'cached-split': {'status': 'qualified', 'proved': True, 'validated': True,
                                 'cycles': 900, 'samples': [890, 900, 905]}}
        if winner:
            impl['candidate'] = {'status': 'qualified', 'proved': True, 'validated': True,
                                 'cycles': 600, 'samples': [598, 600, 603]}
        return {'claim': 'win' if winner else None,
                'fastest_compatible': 'cached-split', 'median_speedup': 1.5 if winner else None,
                'clear_win': bool(winner), 'implementations': impl}
    winner = {'source': str(work), 'path': str(work / 'winner'), 'ir_hash': 'abc',
              'checked_sha256': 'def', 'search_cycles': 601}
    if argv[0] == 'validate':
        work.mkdir(parents=True)
        step = {'directory': argv[1], 'winner': winner, 'verdict': 'clear win over cached-split',
                'speedup': 1.5, 'report': report(True)}
        (work / 'validation' / 'baseline-split' / 'device' / 'runs' / '000-fast').mkdir(parents=True)
        write(work / 'manifest.json', {'work': str(work), 'settings': {}, 'steps': {'arm': step}})
        sys.exit(0)
    strategy = opt('--strategy')
    key = f'{tile}-{strategy}'
    plan = json.loads(config.read_text())
    mode = plan[key].pop(0) if len(plan[key]) > 1 else plan[key][0]
    config.write_text(json.dumps(plan))
    if mode == 'usage':
        print('usage error', file=sys.stderr); sys.exit(2)
    work.mkdir(parents=True)
    endpoint = {'transport': 'openai', 'model': '@cf/zai-org/glm-5.3',
                'host': 'cloudflare-workers-ai'}
    manifest = {'work': str(work), 'settings': {'endpoint': endpoint}, 'steps': {}}
    write(work / 'manifest.json', manifest)
    if mode == 'no_records':
        sys.exit(1)
    arm = work / 'arms' / strategy
    rec = arm / 'records'
    log = rec / 'workers' / 'w000' / 'requests.jsonl'
    log.parent.mkdir(parents=True)
    lines = [{'kind': 'request', 'call': 1, 'messages': [{'role': 'user', 'content': os.environ['FAKE_PROMPT']}],
              'reserved_tokens': 5000},
             {'kind': 'response', 'call': 1, 'usage': {'prompt_tokens': 1200, 'completion_tokens': 300}},
             {'kind': 'request', 'call': 2, 'messages': [], 'reserved_tokens': 7000}]
    log.write_text(''.join(json.dumps(l) + '\n' for l in lines))
    (rec / 'events.jsonl').write_text(json.dumps({'kind': 'launch'}) + '\n')
    if mode == 'hang':
        def stop(*_):
            manifest['steps'][strategy] = {'interrupted': True}
            write(work / 'manifest.json', manifest)
            sys.exit(130)
        signal.signal(signal.SIGTERM, stop)
        (work / 'ready').touch()
        time.sleep(60)
        sys.exit(0)
    if mode == 'spent_crash':
        os.kill(os.getpid(), signal.SIGKILL)
    stats = {'tokens': {'limit': 500000, 'used': 2000, 'input': 1600, 'output': 400,
                        'unknown_usage_calls': 0}, 'launches': {'limit': 50, 'used': 1},
             'seconds': {'limit': 7200, 'elapsed': 12.5}, 'inference_calls': 2, 'submissions': 2,
             'proved': 1, 'proof_rate': 0.5, 'first_proved_s': 3.0}
    candidates = [{'id': 'c1', 'worker': 0, 'status': 'unproved', 'proved': False, 'cycles': None,
                   'hypothesis': os.environ['FAKE_PROMPT']},
                  {'id': 'c2', 'worker': 0, 'status': 'measured', 'proved': True, 'validated': True,
                   'cycles': 601}]
    error = ('failed at ' + str(arm) + ' key ' + os.environ['TEST_API_TOKEN']
             if mode == 'search_error' else None)
    write(arm / 'search.json', {'directory': str(arm), 'stop_reason': 'error' if error else 'model_stop',
                                'error': error, 'best_id': 'c2', 'candidates': candidates, 'stats': stats})
    step = {'directory': str(arm), 'stats': stats, 'campaign': {'proved': 1, 'blob': 'x' * 500},
            'winner': winner}
    if mode == 'search_error':
        step.update(error=error, verdict='no verified implementation', report=report(False))
        manifest['steps'][strategy] = step
        write(work / 'manifest.json', manifest)
        sys.exit(1)
    if mode == 'freeze_error':
        step.update(winner=None, freeze_error='checked.json sha mismatch', verdict='no verified implementation',
                    report=report(False))
        manifest['steps'][strategy] = step
        write(work / 'manifest.json', manifest)
        sys.exit(1)
    manifest['steps'][strategy] = step
    write(work / 'manifest.json', manifest)
    if mode == 'validation_crash':
        sys.exit(1)
    if mode == 'validation_sigterm':
        step['interrupted'] = True
        write(work / 'manifest.json', manifest)
        sys.exit(130)
    (work / 'validation' / strategy / 'candidate' / 'device' / 'runs' / '000-fast').mkdir(parents=True)
    step.update(verdict='clear win over cached-split', speedup=1.5, report=report(True))
    if mode == 'fallback':
        step['winner'] = dict(winner, implementation='cached-split', cycles=900)
        step.update(verdict='kept SpaDA cached-split (challenger: tie)', speedup=None)
        step['report'].update(claim='tie', clear_win=False, median_speedup=1.01)
        step['report']['implementations']['candidate'].update(cycles=891, samples=[880, 891, 910])
    write(work / 'manifest.json', manifest)
    sys.exit(0)
''')


class DriverTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.name = f'test-{uuid.uuid4().hex[:10]}'
        self.bench = benchmark.bench_dir(self.name)
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.addCleanup(shutil.rmtree, self.bench, True)
        self.cli = self.tmp / 'run'
        self.cli.write_text(f'#!{sys.executable}\n' + FAKE)
        self.cli.chmod(0o755)
        self.config = self.tmp / 'config.json'
        env = mock.patch.dict(os.environ, {'FAKE_CONFIG': str(self.config), 'FAKE_PROMPT': PROMPT,
                                           'TEST_API_TOKEN': SECRET})
        env.start()
        self.addCleanup(env.stop)
        for patch in (mock.patch.object(benchmark, 'QUALIFICATION', self.tmp / 'missing.json'),
                      # Other owners edit the live tree; freeze the observed sources per test.
                      mock.patch.object(benchmark, 'source_hashes',
                                        lambda: {'compiler/agentic/search.py': 'current'})):
            patch.start()
            self.addCleanup(patch.stop)

    def init(self, modes: dict, *extra: str):
        self.config.write_text(json.dumps(modes))
        args = benchmark.parser().parse_args(['init', '--bench', self.name, '--large', '3,3,3', *extra])
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(benchmark.cmd_init(args), 0)

    def driver(self):
        return benchmark.Driver(self.bench, self.cli, limits=False, poll=0.02, grace=2.0)

    def state(self):
        return json.loads((self.bench / 'state.json').read_text())

    def report(self):
        out = self.tmp / 'results.json'
        benchmark.write_report(self.bench, out)
        text = out.read_text()
        return json.loads(text), text

    def test_recovery_and_report(self):
        self.init({'2,3,2-serial': ['ok'], '2,3,2-independent': ['validation_crash'],
                   '2,3,2-shared': ['search_error', 'ok'], '3,3,3-serial': ['spent_crash', 'ok'],
                   '3,3,3-independent': ['ok'], '3,3,3-shared': ['no_records', 'ok']})
        self.assertEqual(self.driver().run(set()), 0)
        arms = self.state()['arms']
        self.assertEqual([a['status'] for a in arms['large-shared']['attempts']], ['not_started', 'complete'])
        self.assertEqual([(a['kind'], a['status']) for a in arms['small-independent']['attempts']],
                         [('search', 'needs_validation'), ('validate', 'complete')])
        # Spent but unfinished: never rerun without an explicit request.
        self.assertEqual([a['status'] for a in arms['large-serial']['attempts']], ['spent_incomplete'])
        spent = arms['large-serial']['attempts'][0]['spend']
        self.assertEqual(spent['source'], 'records')
        self.assertEqual(spent['tokens_used'], 1500 + 7000)  # unanswered request charged its reservation
        self.assertEqual(spent['unknown_usage_calls'], 1)
        args = arms['small-independent']['attempts'][0]['argv']
        self.assertEqual(args[args.index('--workers') + 1], '2')
        for arm in arms.values():
            for attempt in arm['attempts']:
                self.assertNotIn('--cases', attempt['argv'])
        self.assertEqual(list(self.bench.glob('cases-*.json')), [])
        plan = json.loads((self.bench / 'plan.json').read_text())
        self.assertNotIn('sealed_cases', plan)
        self.assertNotIn('numeric_policy', plan)
        self.assertNotIn('--workers', arms['small-serial']['attempts'][0]['argv'])

        report, text = self.report()
        self.assertEqual(report['status'], 'incomplete')
        self.assertEqual(report['pending_arms'], ['small-shared', 'large-serial'])
        self.assertNotIn('sealed_cases', report['protocol'])
        self.assertNotIn('numeric_policy', report['protocol'])
        self.assertNotIn('sealed_cases', report)
        self.assertNotIn('numeric_policy', report)
        for needle in (str(Path.home()), SECRET, PROMPT, str(benchmark.REPO)):
            self.assertNotIn(needle, text)
        arm = {a['id']: a for a in report['arms']}
        small = arm['small-independent']
        self.assertTrue(small['speed']['qualifying'])
        self.assertEqual(small['validation']['median_speedup'], 1.5)
        self.assertEqual(small['search']['proof_failures'], 1)
        self.assertNotIn('hypothesis', small['search']['candidates'][0])
        self.assertNotIn('blob', small['search']['campaign'])
        self.assertFalse(arm['large-serial']['speed']['qualifying'])
        # A run error (endpoint/protocol) is spent-but-incomplete, never a qualifying result.
        self.assertEqual(arm['small-shared']['status'], 'spent_incomplete')
        self.assertFalse(arm['small-shared']['speed']['qualifying'])
        self.assertIn('run error', arm['small-shared']['speed']['label'])
        self.assertIn('[REDACTED]', arm['small-shared']['search']['error'])
        self.assertEqual(arm['large-independent']['speed']['workload_kind'], 'unqualified')
        self.assertFalse(arm['large-independent']['speed']['qualifying'])
        self.assertTrue(arm['large-independent']['speed']['nonqualifying_timing_samples'])
        self.assertEqual(report['totals']['tokens_all_attempts'], 5 * 2000 + 8500)

        # Explicit rerun of the spent arms: all attempts stay on the record.
        self.assertEqual(self.driver().run({'large-serial', 'small-shared'}), 0)
        report, _ = self.report()
        arms_out = {a['id']: a for a in report['arms']}
        serial, shared = arms_out['large-serial'], arms_out['small-shared']
        self.assertEqual([a['status'] for a in serial['attempts']], ['spent_incomplete', 'complete'])
        self.assertTrue(serial['retried_after_spend'])
        self.assertEqual(serial['tokens_all_attempts'], 8500 + 2000)
        self.assertEqual([a['status'] for a in shared['attempts']], ['spent_incomplete', 'complete'])
        self.assertTrue(shared['speed']['qualifying'])
        self.assertEqual(report['status'], 'complete')

    def test_spent_retry_respects_aggregate_cap(self):
        self.init({'2,3,2-serial': ['spent_crash', 'ok'], '3,3,3-serial': ['spent_crash']},
                  '--strategies', 'serial', '--tokens', '9000')
        self.assertEqual(self.driver().run(set()), 0)
        # 2 arms x 9000 cap; small-serial spent 8500 and large-serial 8500: 500 left < 9000.
        self.assertEqual(self.driver().run({'small-serial'}), 0)
        self.assertEqual(len(self.state()['arms']['small-serial']['attempts']), 1)

    def test_usage_error_stops_scheduling_without_spending(self):
        self.init({'2,3,2-serial': ['usage', 'ok'], '3,3,3-serial': ['ok']}, '--strategies', 'serial',
                  '--parallel', '1')
        self.assertEqual(self.driver().run(set()), 2)
        arms = self.state()['arms']
        self.assertEqual(arms['small-serial']['status'], 'usage_error')
        self.assertEqual(arms['large-serial']['attempts'], [])
        self.assertEqual(self.driver().run(set()), 0)
        self.assertEqual(self.state()['arms']['small-serial']['status'], 'complete')

    def test_watchdog_terminates_and_keeps_partial_spend(self):
        self.init({'2,3,2-serial': ['hang'], '3,3,3-serial': ['ok']}, '--strategies', 'serial',
                  '--seconds', '1', '--validation-allowance', '-1797')
        self.assertEqual(self.driver().run(set()), 0)
        attempt = self.state()['arms']['small-serial']['attempts'][0]
        self.assertEqual((attempt['killed_by'], attempt['status'], attempt['exit']),
                         ('watchdog', 'spent_incomplete', 130))
        self.assertEqual(attempt['spend']['model_calls'], 2)

    def test_restarted_driver_adopts_live_attempt(self):
        self.init({'2,3,2-serial': ['hang'], '3,3,3-serial': ['ok']}, '--strategies', 'serial')
        first = self.driver()
        first.start('small-serial', 'search')
        child = first.children['small-serial']
        self.addCleanup(child.popen.kill)
        ready = benchmark.REPO / child.attempt['work'] / 'ready'
        for _ in range(500):
            if ready.exists():
                break
            time.sleep(0.02)
        # Stand-in for a crashed driver: a new one must supervise, not relaunch.
        second = self.driver()
        second.adopt()
        self.assertIs(second.children['small-serial'].popen, None)
        second.children['small-serial'].terminate('stop')
        child.popen.wait(10)
        second.reap()
        attempts = self.state()['arms']['small-serial']['attempts']
        self.assertEqual([(a['status'], a['killed_by']) for a in attempts], [('spent_incomplete', 'stop')])

    def test_validation_sigterm_revalidates_without_new_search(self):
        self.init({'2,3,2-serial': ['validation_sigterm'], '3,3,3-serial': ['ok']},
                  '--strategies', 'serial')
        self.assertEqual(self.driver().run(set()), 0)
        attempts = self.state()['arms']['small-serial']['attempts']
        self.assertEqual([(a['kind'], a['status']) for a in attempts],
                         [('search', 'needs_validation'), ('validate', 'complete')])
        report, _ = self.report()
        self.assertEqual(report['status'], 'complete')

    def test_freeze_error_is_nonqualifying_and_retryable(self):
        self.init({'2,3,2-serial': ['freeze_error', 'ok'], '3,3,3-serial': ['ok']},
                  '--strategies', 'serial')
        self.assertEqual(self.driver().run(set()), 0)
        self.assertEqual(self.state()['arms']['small-serial']['status'], 'freeze_failed')
        report, _ = self.report()
        arm = {a['id']: a for a in report['arms']}['small-serial']
        self.assertFalse(arm['speed']['qualifying'])
        self.assertIn('frozen', arm['speed']['label'])
        self.assertEqual(report['pending_arms'], ['small-serial'])
        self.assertEqual(self.driver().run({'small-serial'}), 0)
        self.assertEqual(self.state()['arms']['small-serial']['status'], 'complete')

    def test_pid_reuse_and_cgroup_retry_are_safe(self):
        self.init({'2,3,2-serial': ['ok']})
        attempt = {'pid': os.getpid(), 'pid_start': 'stale', 'unit': 'spadabench_missing_unit'}
        child = benchmark.Child(attempt, None, 10.0)
        self.assertIsNone(child._own_pid())
        child.terminate('stop')
        self.assertEqual(attempt['killed_by'], 'stop')  # bookkeeping only; no signal was sent
        child.sample()
        self.assertIsNone(child.cgroup)  # not cached as permanently missing

    def test_argument_bounds_and_credentials(self):
        parse = benchmark.parser().parse_args
        args = parse(['init', '--bench', self.name, '--strategies', 'serial,serial,shared'])
        self.assertEqual(args.strategies, ['serial', 'shared'])
        for extra in (['--repeats', '0'], ['--repeats', '21'], ['--parallel', '0'],
                      ['--workers', '17'], ['--workers', '1']):
            self.assertEqual(benchmark.main(['init', '--bench', self.name + '-x', *extra]), 2, extra)
        env = {'CLOUDFLARE_ACCOUNT_ID': 'acct', 'CLOUDFLARE_API_TOKEN': 'tok'}
        self.assertTrue(benchmark.credentials_ok('auto', env))
        self.assertTrue(benchmark.credentials_ok('cf', {'CLOUDFLARE_ACCOUNT_ID': 'acct'}))
        self.assertFalse(benchmark.credentials_ok('openai', {'CLOUDFLARE_ACCOUNT_ID': 'acct'}))
        self.assertTrue(benchmark.credentials_ok('openai', {'OPENAI_BASE_URL': 'http://x', 'OPENAI_API_KEY': 'k'}))
        self.assertFalse(benchmark.credentials_ok('cf', {'OPENAI_API_KEY': 'k'}))
        self.assertFalse(benchmark.credentials_ok('claude', env))
        for transport in ('auto', 'claude'):
            self.assertTrue(benchmark.credentials_ok(transport, {'CLAUDE_CODE_OAUTH_TOKEN': 'token'}))
        self.init({'2,3,2-serial': ['ok']})
        driver = self.driver()
        self.assertNotIn('TEST_API_TOKEN', driver.child_env(self.tmp / 'a'))
        self.assertIn('TEST_API_TOKEN', driver.child_env(self.tmp / 'b', secrets=True))

    def test_small_only_then_extend(self):
        self.config.write_text(json.dumps({'2,3,2-serial': ['ok'], '3,3,3-serial': ['ok']}))
        args = benchmark.parser().parse_args(['init', '--bench', self.name, '--small-only',
                                              '--strategies', 'serial'])
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(benchmark.cmd_init(args), 0)
        self.assertEqual(self.driver().run(set()), 0)
        report, _ = self.report()
        self.assertEqual(report['status'], 'incomplete')
        self.assertIn('large (awaiting frozen.tile)', report['pending_arms'])
        ext = benchmark.parser().parse_args(['extend', '--bench', self.name, '--large', '3,3,3'])
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(benchmark.cmd_extend(ext), 0)
        self.assertEqual(self.driver().run(set()), 0)
        report, _ = self.report()
        self.assertEqual(report['status'], 'complete')
        self.assertEqual(len(self.state()['arms']['small-serial']['attempts']), 1)
        self.assertEqual(self.state()['arms']['large-serial']['status'], 'complete')
        plan = json.loads((self.bench / 'plan.json').read_text())
        self.assertEqual(plan['aggregate_token_cap'], 2 * plan['budgets_per_arm']['tokens'])
        report, _ = self.report()
        self.assertEqual(report['protocol']['aggregate_token_cap'], plan['aggregate_token_cap'])

    def test_retained_spada_is_not_reported_as_an_agent_speedup(self):
        self.init({'2,3,2-serial': ['fallback'], '3,3,3-serial': ['ok']}, '--strategies', 'serial')
        self.assertEqual(self.driver().run(set()), 0)
        report, _ = self.report()
        small = next(row for row in report['summary'] if row['arm'] == 'small-serial')
        self.assertEqual(small['winner_median_cycles'], 900)
        self.assertIsNone(small['median_speedup'])
        self.assertFalse(small['speed_qualifying'])
        self.assertIn('kept SpaDA', small['speed_label'])

    def test_selected_arms_with_live_results(self):
        self.init({'2,3,2-serial': ['ok'], '3,3,3-serial': ['ok']}, '--strategies', 'serial')
        out = self.tmp / 'live.json'
        driver = benchmark.Driver(self.bench, self.cli, limits=False, poll=0.02, output=out,
                                  arms=['small-serial'])
        self.assertEqual(driver.run(set()), 0)
        live = json.loads(out.read_text())
        self.assertEqual((live['status'], live['pending_arms']), ('incomplete', ['large-serial']))
        self.assertEqual(self.state()['arms']['large-serial']['attempts'], [])
        # A completed arm is never relaunched.
        self.assertEqual(self.driver().run(set()), 0)
        self.assertEqual(len(self.state()['arms']['small-serial']['attempts']), 1)

    def test_source_change_is_refused_unless_accepted(self):
        self.init({'2,3,2-serial': ['ok'], '3,3,3-serial': ['ok']}, '--strategies', 'serial')
        self.assertEqual(self.driver().run(set()), 0)
        state = self.state()
        state['frozen']['sha256'] = '0' * 64
        state['frozen']['sources']['compiler/agentic/search.py'] = 'stale'
        (self.bench / 'state.json').write_text(json.dumps(state))
        with self.assertRaisesRegex(benchmark.Refused, 'search.py'):
            self.driver().run(set())
        driver = self.driver()
        driver.state['accept_change'] = True
        self.assertEqual(driver.run(set()), 0)
        self.assertEqual(self.state()['source_changes'][0]['changed'], ['compiler/agentic/search.py'])

    def test_lock_and_frozen_plan(self):
        self.init({'2,3,2-serial': ['ok']})
        handle = benchmark.lock(self.bench)
        self.addCleanup(handle.close)
        with self.assertRaises(benchmark.Refused):
            benchmark.lock(self.bench)
        args = benchmark.parser().parse_args(['init', '--bench', self.name, '--large', '3,3,3'])
        with self.assertRaises(benchmark.Refused):
            benchmark.cmd_init(args)

    def test_large_must_match_frozen_qualification(self):
        qual = self.tmp / 'qual.json'
        qual.write_text(json.dumps({'frozen': {'tile': [4, 4, 4], 'kind': 'qualified', 'repeats': 5}}))
        with mock.patch.object(benchmark, 'QUALIFICATION', qual):
            parse = benchmark.parser().parse_args
            with self.assertRaisesRegex(benchmark.Refused, 'differs'):
                benchmark.make_plan(parse(['init', '--bench', self.name, '--large', '3,3,3']))
            plan = benchmark.make_plan(parse(['init', '--bench', self.name]))
        self.assertEqual(plan['workloads']['large'], {'tile': [4, 4, 4], 'kind': 'qualified',
                                                      'global_mkn': [8, 8, 8]})
        self.assertEqual(plan['aggregate_token_cap'], 3_000_000)


if __name__ == '__main__':
    unittest.main()
