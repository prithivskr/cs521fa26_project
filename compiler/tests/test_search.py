"""Deterministic protocol and budget tests for the search controller (no model calls)."""

import asyncio
import json
from pathlib import Path
import tempfile
import threading
import time
from types import SimpleNamespace
import unittest
from unittest import mock

import httpx

from agentic import search as S

SECRET = 'sk-test-0123456789abcdef'

TOOLS = [
    {'type': 'function', 'function': {
        'name': 'inspect', 'description': 'read',
        'parameters': {'type': 'object', 'properties': {'subject': {'type': 'string'}},
                       'required': ['subject'], 'additionalProperties': False}}},
    {'type': 'function', 'function': {
        'name': 'submit', 'description': 'submit',
        'parameters': {'type': 'object', 'properties': {
            'revision': {'type': 'integer', 'minimum': 0}, 'root': {'type': 'string'},
            'hypothesis': {'type': 'string'}, 'prediction': {'type': 'string'}},
            'required': ['revision', 'root', 'hypothesis', 'prediction'],
            'additionalProperties': False}}},
]


def call(name, args, cid):
    raw = args if isinstance(args, str) else json.dumps(args)
    return SimpleNamespace(id=cid, type='function', function=SimpleNamespace(name=name, arguments=raw))


def completion(*calls, content=None, usage=(100, 10)):
    message = SimpleNamespace(content=content, tool_calls=list(calls) or None)
    return SimpleNamespace(
        choices=[SimpleNamespace(message=message, finish_reason='tool_calls' if calls else 'stop')],
        usage=None if usage is None else SimpleNamespace(prompt_tokens=usage[0], completion_tokens=usage[1]))


def worker_of(messages):
    return int(messages[1]['content'].split('worker ')[1].split('.')[0])


class Script:
    """Fake transport: `reply(worker, n, messages)` gives the n-th response of a worker."""

    def __init__(self, reply):
        self.reply, self.requests, self.counts = reply, [], {}

    async def __call__(self, *, messages, tools, tool_choice, max_tokens, timeout):
        w = worker_of(messages)
        n = self.counts[w] = self.counts.get(w, 0) + 1
        self.requests.append({'worker': w, 'n': n, 'messages': json.loads(json.dumps(messages)),
                              'tool_choice': tool_choice, 'max_tokens': max_tokens})
        out = self.reply(w, n, messages)
        if asyncio.iscoroutine(out):
            out = await out
        if isinstance(out, BaseException):
            raise out
        return out

    def endpoint(self, request_bytes=None):
        return S.Endpoint(self, 'fake-model', 'fake', (SECRET,), request_bytes)


class Sessions:
    """Fake session factory recording calls; submit returns a scripted candidate."""

    def __init__(self, candidate=None, launches_per_submit=1, result_size=0):
        self.made, self.calls, self.closed = [], [], []
        self.candidate, self.launches_per_submit, self.result_size = candidate, launches_per_submit, result_size
        self.lock = threading.Lock()

    def __call__(self, worker, reserve_launch, shared):
        with self.lock:
            self.made.append((worker, shared))

        def tool(name, args):
            with self.lock:
                self.calls.append((worker, name, args))
            if name == 'submit':
                cand = self.candidate(worker, args) if self.candidate else None
                for _ in range(self.launches_per_submit):
                    try:
                        reserve_launch()
                    except S.BudgetExhausted as exc:
                        raise S.BudgetExhausted(str(exc), {'candidate': cand}) from None
                return {'candidate': cand, 'private': {'path': '/hidden'}}
            return {'text': f'{SECRET} subject {args["subject"]}', 'blob': 'x' * self.result_size}

        tool.close = lambda: self.closed.append(worker)
        return tool


def measured(worker, args, cycles=1000):
    return {'id': f'w{worker}-r{args["revision"]}', 'parent': None, 'status': 'measured',
            'proved': True, 'validated': True, 'cycles': cycles - args['revision'],
            'ir_hash': f'h{worker}-{args["revision"]}', 'structure': 'grid'}


def submit(rev, cid='s'):
    return call('submit', {'revision': rev, 'root': 'main', 'hypothesis': f'h{rev}', 'prediction': 'p'}, cid)


_TMP = tempfile.TemporaryDirectory()


def tearDownModule():
    _TMP.cleanup()


def fresh() -> Path:
    return Path(tempfile.mkdtemp(dir=_TMP.name))


def run(**kw):
    tmp = fresh()
    params = dict(strategy='serial', workers=1, directory=tmp / 'run', system='You compile kernels.',
                  tools=TOOLS, tokens=100_000, launches=10, seconds=30.0, backoff=0.0,
                  max_output=1000, min_output=100)
    params.update(kw)
    return asyncio.run(S.search(**params)), params['directory']


def records(directory, name):
    return [json.loads(line) for line in (directory / 'records' / name).read_text().splitlines()]


def check_pairing(test, messages):
    pending = set()
    for m in messages:
        if m['role'] == 'tool':
            test.assertIn(m['tool_call_id'], pending)
            pending.discard(m['tool_call_id'])
        else:
            test.assertFalse(pending, 'tool results must directly follow their assistant message')
            if m['role'] == 'assistant':
                pending = {c['id'] for c in m.get('tool_calls', [])}


class ProtocolTest(unittest.TestCase):
    def test_seed_resubmission_is_not_a_discovery(self):
        script = Script(lambda w, n, m: completion(submit(1)) if n == 1 else completion(content='stop'))
        sessions = Sessions(lambda w, a: {**measured(w, a), 'id': 'spada', 'worker': -1},
                            launches_per_submit=0)
        result, _ = run(session_factory=sessions, endpoint=script.endpoint())
        self.assertEqual(len(sessions.calls), 1)
        self.assertIsNone(result['best_id'])
        self.assertEqual(result['stats']['proved'], 0)

    def test_serial_records_rank_and_redact(self):
        def reply(w, n, messages):
            return {1: completion(call('inspect', {'subject': 'contract'}, 'a1'), submit(1, 'a2')),
                    2: completion(content='done'),
                    3: completion(submit(5, 'b1')),
                    4: completion(content='stop'),
                    5: completion(content='really stop')}[n]
        script = Script(reply)
        sessions = Sessions(measured)
        out, d = run(session_factory=sessions, endpoint=script.endpoint())
        self.assertEqual(out['best_id'], 'w0-r5')
        self.assertEqual([e['id'] for e in out['ranked']], ['w0-r5', 'w0-r1'])
        self.assertEqual(out['stop_reason'], 'model_stop')
        self.assertEqual(sessions.made, [(0, False)])
        self.assertEqual(sessions.closed, [0])
        self.assertEqual(out['stats']['launches']['used'], 2)
        self.assertEqual(out['stats']['tokens']['used'], 5 * 110)
        self.assertEqual(out['stats']['trajectories'], 3)
        self.assertEqual(out['ranked'][0]['hypothesis'], 'h5')
        self.assertEqual([r['tool_choice'] for r in script.requests], ['required'] + ['auto'] * 4)
        # Serial keeps one persistent conversation across trajectories.
        last = script.requests[-1]['messages']
        self.assertIn('a1', json.dumps(last))
        check_pairing(self, last)
        tool_text = json.dumps([m for m in last if m['role'] == 'tool'])
        self.assertNotIn(SECRET, tool_text)
        self.assertNotIn('/hidden', tool_text)
        self.assertIn('budget', tool_text)
        for path in (d / 'records').rglob('*'):
            if path.is_file():
                self.assertNotIn(SECRET, path.read_text())
        tools = records(d, 'workers/w000/tools.jsonl')
        self.assertEqual(tools[1]['result']['private'], {'path': '/hidden'})
        self.assertEqual(json.loads((d / 'search.json').read_text())['best_id'], 'w0-r5')

    def test_invalid_calls_are_not_executed(self):
        bad = [call('inspect', '{"subject": ', 'x1'), call('nope', {}, 'x2'),
               call('inspect', {'subject': 3}, 'x3'), call('inspect', {'subject': 'a', 'z': 1}, 'x4'),
               call('submit', {'revision': -1, 'root': 'm', 'hypothesis': 'h', 'prediction': 'p'}, 'x5')]
        script = Script(lambda w, n, m: completion(*bad))
        sessions = Sessions()
        out, d = run(session_factory=sessions, endpoint=script.endpoint())
        self.assertEqual(sessions.calls, [])
        self.assertEqual(out['slot_outcomes'], ['protocol'])
        self.assertEqual(out['stats']['invalid_calls'], 5)
        self.assertEqual(len(script.requests), 1)
        tools = records(d, 'workers/w000/tools.jsonl')
        self.assertTrue(all('invalid' in t for t in tools))

    def test_endpoint_without_tool_calls_fails_visibly(self):
        script = Script(lambda w, n, m: completion(content='I will call inspect(contract)'))
        tmp = fresh()
        with self.assertRaises(S.EndpointError):
            asyncio.run(S.search(strategy='serial', workers=1, directory=tmp, system='s', tools=TOOLS,
                                 session_factory=Sessions(), endpoint=script.endpoint(), max_output=500,
                                 min_output=100))
        self.assertIn('EndpointError', json.loads((tmp / 'search.json').read_text())['error'])

    def test_fatal_error_is_free_and_redacted(self):
        class Unauthorized(Exception):
            status_code = 401
        script = Script(lambda w, n, m: Unauthorized(f'bad key {SECRET}'))
        with self.assertRaises(S.EndpointError) as caught:
            run(session_factory=Sessions(), endpoint=script.endpoint())
        self.assertNotIn(SECRET, str(caught.exception))
        self.assertIsNone(caught.exception.__cause__)
        self.assertTrue(caught.exception.__suppress_context__)

    def test_transient_errors_charge_retry_and_end(self):
        class Overloaded(Exception):
            status_code = 503
        # Never answered: an unusable endpoint fails visibly after bounded retries.
        script = Script(lambda w, n, m: Overloaded('busy'))
        with self.assertRaises(S.EndpointError):
            run(session_factory=Sessions(), endpoint=script.endpoint(), retries=2)
        self.assertEqual(len(script.requests), 3)
        # After a completion, the same failures end only the worker, each charged in full.
        script = Script(lambda w, n, m: completion(call('inspect', {'subject': 'c'}, 'i1'))
                        if n == 1 else Overloaded('busy'))
        out, _ = run(session_factory=Sessions(), endpoint=script.endpoint(), retries=2)
        self.assertEqual(out['stop_reason'], 'api_error')
        self.assertEqual(out['stats']['tokens']['unknown_usage_calls'], 3)
        self.assertGreater(out['stats']['tokens']['used'], 3 * 1000 + 110)

    def test_failed_cli_run_is_charged_but_rate_limit_is_not(self):
        class RateLimited(Exception):
            status_code = 429
        for exc, charged in ((RuntimeError('bunx cf ai run exited 1'), True), (RateLimited('slow'), False)):
            script = Script(lambda w, n, m, exc=exc: exc if n == 2 else
                            completion(content='end') if n >= 3 else
                            completion(call('inspect', {'subject': 'c'}, 'i1')))
            out, d = run(session_factory=Sessions(), endpoint=script.endpoint(), retries=1)
            tokens = out['stats']['tokens']
            # inspect, the failed call (charged or free), then the stop and the final stop.
            self.assertEqual(len(script.requests), 4)
            self.assertEqual(tokens['unknown_usage_calls'], int(charged))
            failed = records(d, 'workers/w000/requests.jsonl')[2]
            self.assertEqual(failed['kind'], 'request')
            self.assertEqual(tokens['used'], 3 * 110 + (failed['reserved_tokens'] if charged else 0))

    def test_bogus_usage_charges_reservation(self):
        for usage in ((0, 0), (True, 5), (-3, 2)):
            script = Script(lambda w, n, m, u=usage: completion(content='end', usage=u) if n > 1 else
                            completion(call('inspect', {'subject': 'c'}, 'i1'), usage=u))
            out, _ = run(session_factory=Sessions(), endpoint=script.endpoint())
            self.assertGreaterEqual(out['stats']['tokens']['used'], len(script.requests) * 1000)

    def test_wire_normalization_and_resume(self):
        def reply(w, n, messages):
            if n == 1:  # decoded arguments, missing and duplicate ids
                calls = [SimpleNamespace(id='', type=None, function=SimpleNamespace(
                             name='inspect', arguments={'subject': 'a'})),
                         SimpleNamespace(id='dup', type='function', function=SimpleNamespace(
                             name='inspect', arguments='{"subject": "b"}')),
                         SimpleNamespace(id='dup', type='function', function=SimpleNamespace(
                             name='inspect', arguments=None))]
                return completion(*calls)
            if n == 2:
                return completion()  # content None, no calls: stop
            return completion(content='end')
        script = Script(reply)
        sessions = Sessions()
        out, _ = run(session_factory=sessions, endpoint=script.endpoint())
        self.assertEqual([c[2] for c in sessions.calls], [{'subject': 'a'}, {'subject': 'b'}])
        self.assertEqual(out['stats']['invalid_calls'], 1)  # missing required subject
        resumed = script.requests[2]['messages']
        check_pairing(self, resumed)
        ids = [c['id'] for m in resumed if m['role'] == 'assistant' for c in m.get('tool_calls', [])]
        self.assertEqual(len(ids), len(set(ids)))
        self.assertTrue(all(isinstance(m['content'], str) for m in resumed
                            if m['role'] == 'assistant' and not m.get('tool_calls')))

    def test_truncated_first_turn_is_retried(self):
        def reply(w, n, messages):
            if n == 1:
                c = completion(content='thinking...')
                c.choices[0].finish_reason = 'length'
                return c
            return completion(call('inspect', {'subject': 'a'}, 'i')) if n == 2 else completion(content='end')
        script = Script(reply)
        out, _ = run(session_factory=Sessions(), endpoint=script.endpoint())
        self.assertEqual(out['stats']['truncated_turns'], 1)
        self.assertEqual([r['tool_choice'] for r in script.requests[:3]], ['required', 'required', 'auto'])
        self.assertIn('output token limit', json.dumps(script.requests[1]['messages']))


class BudgetTest(unittest.TestCase):
    def test_token_reservation_refuses_before_dispatch(self):
        script = Script(lambda w, n, m: completion(call('inspect', {'subject': 'c'}, f'c{n}'), usage=(400, 100)))
        out, _ = run(session_factory=Sessions(), endpoint=script.endpoint(), tokens=3000,
                     max_output=500, min_output=500, context_tokens=4000)
        used = out['stats']['tokens']['used']
        self.assertEqual(out['stop_reason'], 'tokens')
        self.assertLessEqual(used, 3000)
        self.assertEqual(used, 500 * len(script.requests))
        self.assertGreater(3000 - used, 0)
        self.assertTrue(all(r['max_tokens'] <= 500 for r in script.requests))

    def test_unknown_usage_charges_reservation(self):
        script = Script(lambda w, n, m: completion(content='bye', usage=None) if n > 1 else
                        completion(call('inspect', {'subject': 'c'}, 'c1'), usage=None))
        out, _ = run(session_factory=Sessions(), endpoint=script.endpoint())
        # inspect, stop, then a resumed trajectory that stops without a call.
        self.assertEqual(out['stats']['tokens']['unknown_usage_calls'], 3)
        self.assertGreaterEqual(out['stats']['tokens']['used'], 3 * 1000)

    def test_launch_exhaustion_keeps_measured_winner(self):
        def reply(w, n, messages):
            return completion(submit(n, f'c{n}'))
        script = Script(reply)
        sessions = Sessions(measured, launches_per_submit=2)
        out, d = run(session_factory=sessions, endpoint=script.endpoint(), launches=3)
        self.assertEqual(out['stop_reason'], 'launches')
        self.assertEqual(out['stats']['launches']['used'], 3)
        self.assertEqual(out['stats']['launches']['refused'], 1)
        self.assertEqual(len(script.requests), 2)
        # The second submit's candidate came back through BudgetExhausted and still ranks first.
        self.assertEqual(out['best_id'], 'w0-r2')
        self.assertEqual(len(records(d, 'archive.jsonl')), 2)

    def test_waits_for_reservations_instead_of_quitting(self):
        # Two workers; the budget fits only one full reservation at a time, but actual usage is small.
        async def reply(w, n, messages):
            if w >= 2:
                return completion(call('nope', {}, f'x{w}'))
            await asyncio.sleep(0.05)
            return completion(call('inspect', {'subject': 'c'}, f'i{w}')) if n == 1 else completion(content='end')
        script = Script(reply)
        out, _ = run(strategy='independent', workers=2, session_factory=Sessions(),
                     endpoint=script.endpoint(), tokens=2500, max_output=1000, min_output=500,
                     context_tokens=8000, max_invalid=1)
        self.assertEqual({r['worker'] for r in script.requests if r['n'] == 1} >= {0, 1}, True)
        self.assertNotIn('tokens', out['slot_outcomes'])
        self.assertLessEqual(out['stats']['tokens']['used'], 2000)

    def test_deadline_reaps_tool_processes(self):
        import subprocess

        def factory(worker, reserve_launch, shared):
            def tool(name, args):
                proc = subprocess.Popen(['sleep', '30'], start_new_session=True)
                return {'pid': proc.pid, 'returncode': proc.wait()}
            return tool
        script = Script(lambda w, n, m: completion(call('inspect', {'subject': 'c'}, 'i')))
        out, d = run(session_factory=factory, endpoint=script.endpoint(), seconds=0.5, grace=5.0)
        self.assertEqual(out['stop_reason'], 'seconds')
        self.assertLess(out['stats']['seconds']['elapsed'], 5)
        self.assertGreaterEqual(out['stats']['reaped_processes'], 1)
        self.assertEqual(out['stats']['abandoned_tools'], 0)
        result = records(d, 'workers/w000/tools.jsonl')[0]['result']
        self.assertEqual(result['returncode'], -9)  # the tool observed the kill and returned

    def test_reap_ignores_unrelated_concurrent_children(self):
        import os
        import signal
        import subprocess
        unrelated = []
        spawned = threading.Event()

        def bystander():
            proc = subprocess.Popen(['sleep', '30'], start_new_session=True)
            unrelated.append(proc)
            spawned.set()

        def factory(worker, reserve_launch, shared):
            def tool(name, args):
                proc = subprocess.Popen(['sleep', '30'], start_new_session=True)
                return {'pid': proc.pid, 'returncode': proc.wait()}
            return tool
        script = Script(lambda w, n, m: completion(call('inspect', {'subject': 'c'}, 'i')))
        side = threading.Thread(target=bystander)
        side.start()
        spawned.wait(5)
        try:
            out, _ = run(session_factory=factory, endpoint=script.endpoint(), seconds=0.5, grace=5.0)
            self.assertEqual(out['stop_reason'], 'seconds')
            self.assertEqual(unrelated[0].poll(), None)  # another thread's child is untouched
            os.killpg(unrelated[0].pid, signal.SIGKILL)
            unrelated[0].wait(5)
        finally:
            side.join(5)
            for proc in unrelated:
                if proc.poll() is None:
                    proc.kill()
                    proc.wait(5)

    def test_hung_tool_thread_does_not_block_shutdown(self):
        release = threading.Event()

        def factory(worker, reserve_launch, shared):
            return lambda name, args: release.wait(30) and {}
        script = Script(lambda w, n, m: completion(call('inspect', {'subject': 'c'}, 'i')))
        start = time.monotonic()
        try:
            out, _ = run(session_factory=factory, endpoint=script.endpoint(), seconds=0.3, grace=0.2)
        finally:
            release.set()
        self.assertLess(time.monotonic() - start, 5)
        self.assertEqual(out['stats']['abandoned_tools'], 1)

    def test_deadline_cancels_inference(self):
        async def slow(w, n, m):
            await asyncio.sleep(10)
        script = Script(slow)
        out, _ = run(session_factory=Sessions(), endpoint=script.endpoint(), seconds=0.3)
        self.assertEqual(out['stop_reason'], 'seconds')
        self.assertLess(out['stats']['seconds']['elapsed'], 5)

    def test_compaction_keeps_valid_bounded_context(self):
        def reply(w, n, messages):
            return completion(call('inspect', {'subject': 'c'}, f'i{n}'), submit(n, f's{n}')) \
                if n < 12 else completion(content='end')
        script = Script(reply)
        sessions = Sessions(measured, result_size=3000)
        out, d = run(session_factory=sessions, endpoint=script.endpoint(request_bytes=24000),
                     context_tokens=6000, tokens=10**6, launches=100)
        self.assertGreater(out['stats']['compactions'], 0)
        for r in script.requests:
            check_pairing(self, r['messages'])
            self.assertLessEqual(len(json.dumps(r['messages'], ensure_ascii=False)), 24000)
        last = json.dumps(script.requests[-1]['messages'])
        self.assertIn('Controller summary', last)
        self.assertIn('w0-r1', last)  # early candidate survives as a finding
        self.assertEqual(len(records(d, 'workers/w000/tools.jsonl')), 22)

    def test_context_rejection_compacts_and_retries(self):
        class TooLarge(Exception):
            status_code = 413
        def reply(w, n, messages):
            if n <= 3:
                return completion(call('inspect', {'subject': 'c'}, f'i{n}'))
            if n == 4:
                return TooLarge('payload')
            return completion(content='end')
        script = Script(reply)
        out, _ = run(session_factory=Sessions(result_size=2000), endpoint=script.endpoint(),
                     context_tokens=20000)
        self.assertEqual(out['stats']['failed_calls'], 1)
        self.assertLess(len(json.dumps(script.requests[4]['messages'])),
                        len(json.dumps(script.requests[3]['messages'])))
        check_pairing(self, script.requests[4]['messages'])


class StrategyTest(unittest.TestCase):
    def two_workers(self, strategy):
        registered = asyncio.Event()

        async def reply(w, n, messages):
            if w >= 2:  # later cold restarts end their slots with an invalid call
                return completion(call('nope', {}, f'w{w}x'))
            if w == 0:
                if n == 1:
                    return completion(submit(1, 'w0s'))
                registered.set()
                return completion(content='stop')
            if n == 1:
                return completion(call('inspect', {'subject': 'contract'}, 'w1i'))
            if n == 2:
                await registered.wait()
                return completion(call('inspect', {'subject': 'more'}, 'w1j'))
            return completion(content='stop')
        script = Script(reply)
        sessions = Sessions(measured)
        out, _ = run(strategy=strategy, workers=2, session_factory=sessions, endpoint=script.endpoint(),
                     max_invalid=1)
        return out, script, sessions

    def test_independent_histories_are_isolated(self):
        out, script, sessions = self.two_workers('independent')
        self.assertEqual(sorted(sessions.made), [(0, False), (1, False), (2, False), (3, False)])
        for r in script.requests:
            text = json.dumps(r['messages'])
            self.assertNotIn('w1i' if r['worker'] == 0 else 'w0-r1', text)
        self.assertEqual(out['best_id'], 'w0-r1')

    def test_shared_archive_notices(self):
        out, script, sessions = self.two_workers('shared')
        self.assertTrue(all(shared for _, shared in sessions.made))
        w1 = [r for r in script.requests if r['worker'] == 1]
        self.assertNotIn('w0-r1', json.dumps(w1[0]['messages']))
        self.assertIn('Shared archive update', json.dumps(w1[2]['messages']))
        self.assertIn('w0-r1', json.dumps(w1[2]['messages']))
        check_pairing(self, w1[2]['messages'])
        # A later cold start in shared mode sees the archive at kickoff.
        later = [r for r in script.requests if r['worker'] >= 2 and r['n'] == 1]
        self.assertTrue(later and all('w0-r1' in r['messages'][1]['content'] for r in later))

    def test_serial_requires_one_worker(self):
        with self.assertRaises(ValueError):
            run(workers=2, session_factory=Sessions(), endpoint=Script(None).endpoint())


class ArchiveTest(unittest.TestCase):
    base = {'parent': None, 'status': 'measured', 'proved': True, 'validated': True, 'structure': 's'}

    def add(self, a, actor, cid, **fields):
        cand = {'id': cid, **self.base, **fields}
        return a.add(worker=actor, trajectory=1, args={'hypothesis': f'by {actor}'},
                     candidate={**cand, 'worker': cand.get('worker', actor)}, elapsed=actor)

    def test_qualification_and_update(self):
        a = S.Archive()
        self.add(a, 0, 'a', cycles=50, ir_hash='h')
        self.add(a, 1, 'c', cycles=45, ir_hash='k', validated=False)
        self.add(a, 1, 'd', cycles=True, ir_hash='m')
        self.add(a, 1, 'e', cycles=30, ir_hash='n', status='controller_error')
        self.assertEqual([e['id'] for e in a.ranked()], ['a'])
        a.add(worker=1, trajectory=2, args={}, candidate={'id': 'c', 'validated': True}, elapsed=4)
        self.assertEqual([e['id'] for e in a.ranked()], ['c', 'a'])
        self.assertEqual(a.first_proved, 0)

    def test_failed_evaluation_never_shadows_same_ir(self):
        a = S.Archive()
        self.add(a, 0, 'x', cycles=None, ir_hash='h', status='budget_exhausted', validated=False)
        self.add(a, 0, 'y', cycles=60, ir_hash='h')
        self.add(a, 1, 'z', cycles=55, ir_hash='h')  # independent re-evaluation, jitter
        self.assertEqual([e['id'] for e in a.ranked()], ['z'])
        self.assertEqual(a.by_id['y']['duplicate_of'], 'z')
        self.assertIsNone(a.by_id['x']['duplicate_of'])

    def test_ownership_comes_from_candidate(self):
        a = S.Archive()
        # Worker 1's dedup hit is registered before the author's own result returns.
        self.add(a, 1, 'w0.1', worker=0, cycles=40, ir_hash='h')
        self.add(a, 0, 'w0.1', worker=0, cycles=40, ir_hash='h')
        e = a.by_id['w0.1']
        self.assertEqual((e['worker'], e['hypothesis']), (0, 'by 0'))
        self.assertIsNone(a.notice(0, 0)[0])
        self.assertIn('w0.1', a.notice(1, 0)[0])


class ClaudeSubscriptionTest(unittest.TestCase):
    token = 'sk-ant-oat01-transport-test'

    def search(self, handler, **kwargs):
        env = {'CLAUDE_CODE_OAUTH_TOKEN': f' {self.token}\n',
               'OPENAI_BASE_URL': 'https://other.invalid/', 'OPENAI_API_KEY': SECRET,
               'ANTHROPIC_API_KEY': 'unrelated-api-key', 'ANTHROPIC_BASE_URL': 'https://other.invalid/'}
        transport = httpx.MockTransport(handler)
        with mock.patch.dict('os.environ', env, clear=True), \
                mock.patch.object(httpx.AsyncHTTPTransport, 'handle_async_request', transport.handle_async_request):
            return run(transport='claude', model='anthropic/claude-sonnet-4.6', **kwargs)

    def test_tool_results_truncation_and_cached_token_budget(self):
        requests = []
        submit_input = {'revision': 3, 'root': 'main', 'hypothesis': 'h', 'prediction': 'p'}

        def respond(request):
            requests.append(request)
            if len(requests) == 1:
                # Partial calls at the output limit must not spend a launch.
                content = [{'type': 'tool_use', 'id': 'partial', 'name': 'submit', 'input': submit_input}]
                reason = 'max_tokens'
            elif len(requests) == 2:
                content = [{'type': 'text', 'text': 'Checking both.'},
                           {'type': 'tool_use', 'id': 'a', 'name': 'inspect', 'input': {'subject': 'contract'}},
                           {'type': 'tool_use', 'id': 'b', 'name': 'inspect', 'input': {'subject': 'syntax'}}]
                reason = 'tool_use'
            else:
                content = [{'type': 'tool_use', 'id': 's', 'name': 'submit', 'input': submit_input}]
                reason = 'tool_use'
            return httpx.Response(200, json={
                'id': 'msg_test', 'model': 'claude-sonnet-4-6', 'stop_reason': reason, 'content': content,
                'usage': {'input_tokens': 3, 'cache_creation_input_tokens': 5,
                          'cache_read_input_tokens': 7, 'output_tokens': 11}})

        sessions = Sessions(measured)
        result, directory = self.search(respond, session_factory=sessions, launches=1)
        self.assertEqual(result['best_id'], 'w0-r3')
        self.assertEqual(result['stats']['tokens']['used'], 78)
        self.assertEqual(result['stats']['truncated_turns'], 1)
        self.assertEqual(len(requests), 3)
        for request in requests:
            self.assertEqual(str(request.url), 'https://api.anthropic.com/v1/messages')
            self.assertEqual(request.headers['authorization'], f'Bearer {self.token}')
            self.assertNotIn('x-api-key', request.headers)
            self.assertIn('oauth-2025-04-20', request.headers['anthropic-beta'])
            self.assertEqual(request.headers['x-app'], 'cli')
        bodies = [json.loads(request.content) for request in requests]
        self.assertEqual([b['tool_choice']['type'] for b in bodies], ['any', 'any', 'auto'])
        self.assertEqual(bodies[0]['model'], 'claude-sonnet-4-6')
        self.assertEqual(bodies[0]['max_tokens'], 1000)
        self.assertEqual(bodies[0]['tools'][0]['input_schema'], TOOLS[0]['function']['parameters'])
        self.assertIn('Claude Code', bodies[0]['system'][0]['text'])
        self.assertEqual(bodies[0]['system'][1]['text'], 'You compile kernels.')
        assistant, user = bodies[-1]['messages'][-2:]
        self.assertEqual(assistant['content'][1]['input'], {'subject': 'contract'})
        self.assertEqual(user['role'], 'user')
        self.assertEqual([r['tool_use_id'] for r in user['content']], ['a', 'b'])
        self.assertIn('subject syntax', user['content'][1]['content'])
        self.assertNotIn(SECRET, json.dumps(bodies))
        self.assertNotIn(self.token, (directory / 'records' / 'workers' / 'w000' / 'requests.jsonl').read_text())

    def test_unforced_model_is_asked_for_calls_and_charged_for_each_attempt(self):
        from agentic import claude
        requests = []

        def respond(request):
            body = json.loads(request.content)
            requests.append(body)
            if body['tool_choice']['type'] == 'any':
                return httpx.Response(400, json={'type': 'error', 'error': {
                    'type': 'invalid_request_error',
                    'message': 'tool_choice: type "tool" and "any" are not supported for this model.'}})
            nudged = body['messages'][-1]['content'][-1].get('text') == claude.NUDGE
            content = ([{'type': 'tool_use', 'id': 't', 'name': 'inspect', 'input': {'subject': 'contract'}}]
                       if nudged else [{'type': 'text', 'text': 'Thinking aloud.'}])
            return httpx.Response(200, json={
                'id': 'm', 'model': 'claude-opus-5-5', 'stop_reason': 'tool_use' if nudged else 'end_turn',
                'content': content, 'usage': {'input_tokens': 10, 'output_tokens': 2}})

        transport = httpx.MockTransport(respond)
        messages = [{'role': 'system', 'content': 's'}, {'role': 'user', 'content': 'go'}]

        async def twice():
            ep = claude.subscription('claude-opus-5.5', {'CLAUDE_CODE_OAUTH_TOKEN': self.token}, (self.token,))
            try:
                return [await ep.call(messages=messages, tools=TOOLS, tool_choice='required',
                                      max_tokens=64, timeout=5) for _ in range(2)]
            finally:
                await ep.aclose()

        with mock.patch.object(httpx.AsyncHTTPTransport, 'handle_async_request', transport.handle_async_request):
            completions = asyncio.run(twice())
        # The model's refusal of "any" is remembered; later required turns go straight to "auto".
        self.assertEqual([b['tool_choice']['type'] for b in requests], ['any'] + ['auto'] * 4)
        self.assertEqual([m['role'] for m in requests[2]['messages']], ['user', 'assistant', 'user'])
        self.assertEqual(requests[2]['messages'][1]['content'], [{'type': 'text', 'text': 'Thinking aloud.'}])
        for completion in completions:
            self.assertEqual(completion.choices[0].message.tool_calls[0].function.name, 'inspect')
            self.assertEqual(completion.usage.total_tokens, 24)

    def test_concurrent_workers_all_recover_when_forced_choice_is_rejected(self):
        from agentic import claude
        requests = []

        async def respond(request):
            body = json.loads(request.content)
            requests.append(body['tool_choice']['type'])
            await asyncio.sleep(0.01)  # every worker's first request is in flight together
            if body['tool_choice']['type'] == 'any':
                return httpx.Response(400, json={'type': 'error', 'error': {
                    'type': 'invalid_request_error',
                    'message': 'tool_choice: type "tool" and "any" are not supported for this model.'}})
            return httpx.Response(200, json={
                'id': 'm', 'model': 'claude-opus-5-5', 'stop_reason': 'tool_use',
                'content': [{'type': 'tool_use', 'id': 't', 'name': 'inspect', 'input': {'subject': 'contract'}}],
                'usage': {'input_tokens': 10, 'output_tokens': 2}})

        transport = httpx.MockTransport(respond)
        messages = [{'role': 'system', 'content': 's'}, {'role': 'user', 'content': 'go'}]

        async def workers():
            ep = claude.subscription('claude-opus-5.5', {'CLAUDE_CODE_OAUTH_TOKEN': self.token}, (self.token,))
            try:
                return await asyncio.gather(*(ep.call(messages=messages, tools=TOOLS, tool_choice='required',
                                                      max_tokens=64, timeout=5) for _ in range(4)))
            finally:
                await ep.aclose()

        with mock.patch.object(httpx.AsyncHTTPTransport, 'handle_async_request', transport.handle_async_request):
            completions = asyncio.run(workers())
        self.assertEqual(sorted(requests), ['any'] * 4 + ['auto'] * 4)
        for completion in completions:
            self.assertEqual(completion.choices[0].message.tool_calls[0].function.name, 'inspect')

    def test_rate_limits_are_waited_out_then_reported(self):
        from agentic import claude
        statuses = []

        def respond(request):
            statuses.append(len(statuses))
            if len(statuses) <= limited:
                return httpx.Response(429, headers={'retry-after': '0'}, text='rate limited')
            return httpx.Response(200, json={
                'id': 'm', 'model': 'claude-opus-5-5', 'stop_reason': 'tool_use',
                'content': [{'type': 'tool_use', 'id': 't', 'name': 'inspect', 'input': {'subject': 'contract'}}],
                'usage': {'input_tokens': 10, 'output_tokens': 2}})

        transport = httpx.MockTransport(respond)
        messages = [{'role': 'system', 'content': 's'}, {'role': 'user', 'content': 'go'}]

        async def once():
            ep = claude.subscription('claude-opus-5-5', {'CLAUDE_CODE_OAUTH_TOKEN': self.token}, (self.token,))
            try:
                return await ep.call(messages=messages, tools=TOOLS, tool_choice='auto', max_tokens=64, timeout=5)
            finally:
                await ep.aclose()

        with mock.patch.object(httpx.AsyncHTTPTransport, 'handle_async_request', transport.handle_async_request):
            limited = 2  # cleared within the waits: the call succeeds
            completion = asyncio.run(once())
            self.assertEqual(len(statuses), 3)
            self.assertEqual(completion.choices[0].message.tool_calls[0].function.name, 'inspect')
            statuses.clear()
            limited = claude.RATE_LIMIT_WAITS + 1  # never cleared: the 429 reaches the controller
            with self.assertRaisesRegex(Exception, 'HTTP 429'):
                asyncio.run(once())
            self.assertEqual(len(statuses), claude.RATE_LIMIT_WAITS + 1)

    def test_auth_failures_and_redirects_stop_without_spending_or_leaking(self):
        for status in (401, 403, 307):
            requests = []

            def reject(request):
                requests.append(request)
                return httpx.Response(status, text=self.token, headers={'location': 'https://other.invalid/'})

            directory = fresh()
            with self.subTest(status=status), self.assertRaisesRegex(S.EndpointError, f'HTTP {status}'):
                self.search(reject, session_factory=Sessions(), directory=directory)
            self.assertEqual(len(requests), 1)
            result = json.loads((directory / 'search.json').read_text())
            self.assertEqual(result['stats']['tokens']['used'], 0)
            self.assertNotIn(self.token, json.dumps(result))
            self.assertNotIn(self.token, (directory / 'records' / 'events.jsonl').read_text())


class ConfigTest(unittest.TestCase):
    def test_endpoint_resolution_fails_closed(self):
        with self.assertRaises(ValueError):
            S.endpoint_from_environ(environ={'OPENAI_BASE_URL': 'http://x', 'CLOUDFLARE_API_TOKEN': SECRET})
        with self.assertRaises(ValueError):
            S.endpoint_from_environ(environ={'CLOUDFLARE_API_TOKEN': SECRET})
        with self.assertRaises(ValueError):
            S.endpoint_from_environ(transport='cf', environ={'OPENAI_API_KEY': SECRET})
        env = {'CLOUDFLARE_ACCOUNT_ID': 'abc123', 'CLOUDFLARE_API_TOKEN': SECRET}
        e = S.endpoint_from_environ(environ=env)
        self.assertEqual((e.model, e.label, e.secrets), (S.DEFAULT_MODEL, 'cloudflare-workers-ai', (SECRET,)))
        e = S.endpoint_from_environ(model='m', environ={
            'OPENAI_BASE_URL': 'https://user:pw@proxy.local:8443/v1?k=1', 'OPENAI_API_KEY': SECRET})
        self.assertEqual((e.model, e.label), ('m', 'https://proxy.local:8443/v1'))
        e = S.endpoint_from_environ(environ={
            'OPENAI_BASE_URL': 'https://user:hunter22@proxy.local/v1?key=querysecret1', 'OPENAI_API_KEY': SECRET})
        self.assertTrue({'hunter22', 'querysecret1', SECRET} <= set(e.secrets))
        with self.assertRaises(ValueError):
            S.endpoint_from_environ(transport='cf', environ={})
        with self.assertRaises(ValueError):
            S.endpoint_from_environ(transport='cf', model='gpt', environ={'CLOUDFLARE_ACCOUNT_ID': 'abc'})
        e = S.endpoint_from_environ(transport='cf', environ={
            'OPENAI_MODEL': '@cf/x', 'CLOUDFLARE_ACCOUNT_ID': 'abc123'})
        self.assertEqual(e.model, '@cf/x')
        self.assertIsNotNone(e.request_bytes)

    def test_openai_reasoning_effort_override(self):
        seen = []

        class FakeCompletions:
            async def create(self, **kwargs):
                seen.append(kwargs)
                return completion(content='ok')

        class FakeClient:
            chat = type('Chat', (), {'completions': FakeCompletions()})()

        import asyncio
        ep_default = S.openai_endpoint(FakeClient(), 'gpt-4o', 'custom')
        ep_high = S.openai_endpoint(FakeClient(), 'gpt-4o', 'custom', reasoning_effort='high')
        ep_off = S.openai_endpoint(FakeClient(), '@cf/zai-org/glm-5.3', 'cf', reasoning_effort='none')
        for ep in (ep_default, ep_high, ep_off):
            asyncio.run(ep.call(messages=[], tools=[], tool_choice='auto', max_tokens=64, timeout=5))
        self.assertNotIn('reasoning_effort', seen[0])
        self.assertEqual(seen[1].get('reasoning_effort'), 'high')
        self.assertNotIn('reasoning_effort', seen[2])

    def test_scrubbed_environ(self):
        env = {'PATH': '/bin', 'OPENAI_API_KEY': 'k', 'CLOUDFLARE_API_TOKEN': 't', 'OPENAI_BASE_URL': 'u',
               'GITHUB_TOKEN': 'g', 'CLAUDE_CODE_OAUTH_TOKEN': 'sk-ant-oat01-test', 'HOME': '/h'}
        self.assertEqual(S.scrubbed_environ(env), {'PATH': '/bin', 'HOME': '/h'})

    def test_schema_validation(self):
        with self.assertRaises(ValueError):
            S.normalize_tools([{'name': 't', 'parameters': {'type': 'object', 'patternProperties': {}}}])
        tools, schemas = S.normalize_tools([{'name': 't', 'parameters': {
            'type': 'object', 'properties': {'k': {'enum': [1, 'a']}, 'l': {'type': 'array', 'items': {'type': 'number'}}}}}])
        self.assertEqual(tools[0]['type'], 'function')
        self.assertEqual(S.parse_arguments('', schemas['t']), ({}, None))
        self.assertIsNotNone(S.parse_arguments('{"k": true}', schemas['t'])[1])
        self.assertIsNotNone(S.parse_arguments('{"l": [NaN]}', schemas['t'])[1])
        self.assertIsNotNone(S.parse_arguments('[1]', schemas['t'])[1])
        self.assertEqual(S.parse_arguments('{"k": "a", "l": [1, 2.5]}', schemas['t']), ({'k': 'a', 'l': [1, 2.5]}, None))


if __name__ == '__main__':
    unittest.main()
