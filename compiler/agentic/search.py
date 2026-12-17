"""Budgeted native tool-calling search over private agent sessions.

The controller owns every authoritative record: the conversation sent to the
model, the candidate archive, the ranking and the budget ledger. The model only
emits native tool calls; there is no text-action parser.
"""

import asyncio
from collections import Counter
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import logging
import math
import os
from pathlib import Path
import re
import signal
import threading
import time
import traceback
from typing import Any
from urllib.parse import parse_qsl, urlsplit

STRATEGIES = ('serial', 'independent', 'shared')
DEFAULT_MODEL = '@cf/zai-org/glm-5.3'
CLOUDFLARE_BASE = 'https://api.cloudflare.com/client/v4/accounts/{account}/ai/v1'
SECRET_NAMES = ('OPENAI_API_KEY', 'CLOUDFLARE_API_TOKEN', 'CLOUDFLARE_API_KEY', 'CLAUDE_CODE_OAUTH_TOKEN')
LOG = logging.getLogger('agentic.search')

_TOOL_NAME = re.compile(r'[A-Za-z0-9_-]{1,64}')
_SECRET_ENV = re.compile(r'API_KEY|TOKEN|SECRET|PASSWORD|CREDENTIAL|^OPENAI_|^CLOUDFLARE_|^CF_')
_CONTEXT_MARKERS = ('context length', 'context window', 'maximum context', 'context_length',
                    'too long', 'too many tokens', 'body limit')
_TRANSIENT_NAMES = {'APITimeoutError', 'APIConnectionError'}
_SCHEMA_KEYS = {'type', 'properties', 'required', 'additionalProperties', 'items', 'enum',
                'const', 'anyOf', 'minimum', 'maximum', 'minLength', 'maxLength', 'minItems',
                'maxItems', 'description', 'title', 'default'}
_TYPES = {'object', 'array', 'string', 'integer', 'number', 'boolean', 'null'}


class BudgetExhausted(RuntimeError):
    """A search budget refused new work. `result` may carry a finished tool result."""

    def __init__(self, message: str, result: dict | None = None):
        super().__init__(message)
        self.result = result


class EndpointError(RuntimeError):
    """The inference endpoint cannot serve this protocol (fatal for the search)."""


# --------------------------------------------------------------------------- endpoint

@dataclass(frozen=True)
class Endpoint:
    """One Chat Completions transport.

    `call(messages=, tools=, tool_choice=, max_tokens=, timeout=)` returns a
    ChatCompletion-shaped object. `label` and records never contain credentials.
    """
    call: Callable[..., Awaitable[Any]]
    model: str
    label: str
    secrets: tuple[str, ...] = ()
    request_bytes: int | None = None
    aclose: Callable[[], Awaitable[None]] | None = None


def _secrets(env) -> tuple[str, ...]:
    """Every credential value the controller could see, longest first, for redaction."""
    values = [v for k in SECRET_NAMES if len(v := (env.get(k) or '').strip()) >= 8]
    if base := env.get('OPENAI_BASE_URL'):
        part = urlsplit(base)
        values += [v for v in (part.username, part.password) if v and len(v) >= 4]
        values += [v for _, v in parse_qsl(part.query) if len(v) >= 8]
    return tuple(sorted(set(values), key=len, reverse=True))


def _url_label(url: str) -> str:
    part = urlsplit(url)
    host = part.hostname or ''
    port = f':{part.port}' if part.port else ''
    return f'{part.scheme}://{host}{port}{part.path}'


def openai_endpoint(client, model: str, label: str, secrets: tuple[str, ...] = (),
                    *, reasoning_effort: str | None = None) -> Endpoint:
    """Wrap an `openai.AsyncOpenAI`-compatible client."""
    if reasoning_effort is not None:
        effort = reasoning_effort.strip()
        extra = {} if not effort or effort.lower() in ('none', 'off') else {'reasoning_effort': effort}
    else:
        extra = {'reasoning_effort': 'low'} if model.endswith('zai-org/glm-5.3') else {}

    async def call(*, messages, tools, tool_choice, max_tokens, timeout):
        return await client.chat.completions.create(
            model=model, messages=messages, tools=tools, tool_choice=tool_choice,
            max_tokens=max_tokens, timeout=timeout, **extra)

    return Endpoint(call, model, label, secrets)


def endpoint_from_environ(*, transport: str = 'openai', model: str | None = None, environ=None,
                          max_retries: int = 0) -> Endpoint:
    """Build only the selected transport. The controller owns retries and charges every attempt."""
    env = os.environ if environ is None else environ
    secrets = _secrets(env)
    if transport == 'claude':
        from .claude import subscription
        return subscription(model, env, secrets)
    model = model or env.get('OPENAI_MODEL') or DEFAULT_MODEL
    if transport == 'cf':
        if env.get('OPENAI_BASE_URL') or env.get('OPENAI_API_KEY'):
            raise ValueError('--transport cf cannot be combined with OPENAI_BASE_URL/OPENAI_API_KEY; unset them')
        if not re.fullmatch(r'[0-9A-Za-z]+', env.get('CLOUDFLARE_ACCOUNT_ID') or ''):
            raise ValueError('--transport cf needs CLOUDFLARE_ACCOUNT_ID (see bunx cf auth whoami --json)')
        if not model.startswith('@cf/'):
            raise ValueError('--transport cf needs a Workers AI model ID starting with @cf/')
        from . import cloudflare

        async def call(*, messages, tools, tool_choice, max_tokens, timeout):
            return await cloudflare.complete(messages=messages, tools=tools, max_tokens=max_tokens,
                                             model=model, timeout=timeout, tool_choice=tool_choice)

        # cloudflare.complete passes the body as one argv string (32 pages).
        limit = 32 * os.sysconf('SC_PAGE_SIZE') - 4096
        return Endpoint(call, model, 'bunx cf ai run', secrets, limit)
    if transport != 'openai':
        raise ValueError(f'unknown transport: {transport}')
    base, key = env.get('OPENAI_BASE_URL'), env.get('OPENAI_API_KEY')
    if base:
        if not key:
            raise ValueError('OPENAI_BASE_URL is set without OPENAI_API_KEY; refusing to send other credentials there')
        label = _url_label(base)
    else:
        account = env.get('CLOUDFLARE_ACCOUNT_ID') or ''
        if not re.fullmatch(r'[0-9A-Za-z]+', account):
            raise ValueError('set CLOUDFLARE_ACCOUNT_ID, or OPENAI_BASE_URL with OPENAI_API_KEY')
        base, label = CLOUDFLARE_BASE.format(account=account), 'cloudflare-workers-ai'
        key = key or env.get('CLOUDFLARE_API_TOKEN')
        if not key:
            raise ValueError('set CLOUDFLARE_API_TOKEN or OPENAI_API_KEY for the Workers AI endpoint')
    from openai import AsyncOpenAI
    client = AsyncOpenAI(api_key=key, base_url=base, max_retries=max_retries)
    return openai_endpoint(client, model, label, secrets,
                           reasoning_effort=env.get('OPENAI_REASONING_EFFORT'))


def scrubbed_environ(environ=None) -> dict[str, str]:
    """A copy of the environment without inference endpoints or credentials."""
    env = os.environ if environ is None else environ
    return {k: v for k, v in env.items() if not _SECRET_ENV.search(k)}


# --------------------------------------------------------------------------- tools

def _check_schema(schema, path: str) -> None:
    if not isinstance(schema, dict):
        raise ValueError(f'{path}: schema must be an object')
    if unknown := set(schema) - _SCHEMA_KEYS:
        raise ValueError(f'{path}: unsupported schema keywords {sorted(unknown)}')
    types = schema.get('type', [])
    for t in [types] if isinstance(types, str) else types:
        if t not in _TYPES:
            raise ValueError(f'{path}: unknown type {t!r}')
    for name, sub in schema.get('properties', {}).items():
        _check_schema(sub, f'{path}.{name}')
    extra = schema.get('additionalProperties', True)
    if isinstance(extra, dict):
        _check_schema(extra, f'{path}.*')
    elif not isinstance(extra, bool):
        raise ValueError(f'{path}: additionalProperties must be a boolean or schema')
    if 'items' in schema:
        _check_schema(schema['items'], f'{path}[]')
    for i, sub in enumerate(schema.get('anyOf', [])):
        _check_schema(sub, f'{path}|{i}')


def _is_type(value, t: str) -> bool:
    match t:
        case 'object': return isinstance(value, dict)
        case 'array': return isinstance(value, list)
        case 'string': return isinstance(value, str)
        case 'boolean': return isinstance(value, bool)
        case 'null': return value is None
        case 'integer': return isinstance(value, int) and not isinstance(value, bool)
        case 'number': return isinstance(value, (int, float)) and not isinstance(value, bool)
    return False


def _same(a, b) -> bool:
    return type(a) is type(b) and a == b


def validate(schema: dict, value, path: str = '$') -> str | None:
    """Return the first violation of `schema` by a parsed JSON `value`, or None."""
    if 'anyOf' in schema and all(validate(s, value, path) for s in schema['anyOf']):
        return f'{path}: matches none of the allowed forms'
    if 'const' in schema and not _same(value, schema['const']):
        return f'{path}: must be {json.dumps(schema["const"])}'
    if 'enum' in schema and not any(_same(value, e) for e in schema['enum']):
        return f'{path}: must be one of {json.dumps(schema["enum"])}'
    if 'type' in schema:
        types = [schema['type']] if isinstance(schema['type'], str) else schema['type']
        if not any(_is_type(value, t) for t in types):
            return f'{path}: expected {" or ".join(types)}'
    if isinstance(value, dict):
        for name in schema.get('required', []):
            if name not in value:
                return f'{path}: missing required field {name!r}'
        props, extra = schema.get('properties', {}), schema.get('additionalProperties', True)
        for name, item in value.items():
            if name in props:
                sub = props[name]
            elif extra is False:
                return f'{path}: unexpected field {name!r}'
            else:
                sub = extra if isinstance(extra, dict) else {}
            if error := validate(sub, item, f'{path}.{name}'):
                return error
    elif isinstance(value, list):
        if len(value) < schema.get('minItems', 0) or len(value) > schema.get('maxItems', math.inf):
            return f'{path}: array length {len(value)} out of bounds'
        for i, item in enumerate(value):
            if error := validate(schema.get('items', {}), item, f'{path}[{i}]'):
                return error
    elif isinstance(value, str):
        if len(value) < schema.get('minLength', 0) or len(value) > schema.get('maxLength', math.inf):
            return f'{path}: string length {len(value)} out of bounds'
    elif _is_type(value, 'number'):
        if value < schema.get('minimum', -math.inf) or value > schema.get('maximum', math.inf):
            return f'{path}: {value} out of bounds'
    return None


def normalize_tools(tools: list[dict]) -> tuple[list[dict], dict[str, dict]]:
    """Return OpenAI-format tool definitions and their parameter schemas by name."""
    out, schemas = [], {}
    for tool in tools:
        fn = tool['function'] if tool.get('type') == 'function' else tool
        name, params = fn.get('name'), fn.get('parameters', {'type': 'object', 'properties': {}})
        if not isinstance(name, str) or not _TOOL_NAME.fullmatch(name) or name in schemas:
            raise ValueError(f'invalid or duplicate tool name {name!r}')
        _check_schema(params, name)
        if params.get('type') != 'object':
            raise ValueError(f'{name}: parameters must be an object schema')
        schemas[name] = params
        out.append({'type': 'function', 'function': {**fn, 'parameters': params}})
    if not out:
        raise ValueError('at least one tool is required')
    return out, schemas


def _reject_constant(name):
    raise ValueError(f'non-JSON constant {name}')


def parse_arguments(raw, schema: dict) -> tuple[dict | None, str | None]:
    """Parse and validate native tool-call arguments."""
    if raw is None or (isinstance(raw, str) and not raw.strip()):
        raw = '{}'
    if not isinstance(raw, str):
        return None, 'arguments must be a JSON string'
    try:
        args = json.loads(raw, parse_constant=_reject_constant)
    except ValueError as exc:
        return None, f'arguments are not valid JSON: {exc}'
    if not isinstance(args, dict):
        return None, 'arguments must be a JSON object'
    if error := validate(schema, args):
        return None, error
    return args, None


# --------------------------------------------------------------------------- state

class Ledger:
    """Aggregate budgets shared by every worker of one strategy run."""

    def __init__(self, tokens: int, launches: int, seconds: float):
        self.lock = threading.Lock()
        self.start = time.monotonic()
        self.deadline = self.start + seconds
        self.tokens_limit, self.launches_limit, self.seconds_limit = tokens, launches, seconds
        self.tokens_used = self.tokens_reserved = self.input_tokens = self.output_tokens = 0
        self.unknown_usage = self.overruns = 0
        self.launches_used = self.launches_refused = 0
        self.worker_launches = Counter()
        self.stop_reason: str | None = None

    def elapsed(self) -> float:
        return time.monotonic() - self.start

    def remaining(self) -> float:
        return self.deadline - time.monotonic()

    def stop(self, reason: str) -> None:
        with self.lock:
            self.stop_reason = self.stop_reason or reason

    @property
    def stopped(self) -> bool:
        if self.stop_reason is None and self.remaining() <= 0:
            self.stop('seconds')
        return self.stop_reason is not None

    def reserve_tokens(self, prompt: int, low: int, high: int) -> int:
        """Atomically reserve `prompt` plus the largest output in [low, high]; 0 if none fits."""
        with self.lock:
            out = min(high, self.tokens_limit - self.tokens_used - self.tokens_reserved - prompt)
            if out < low:
                return 0
            self.tokens_reserved += prompt + out
            return out

    def reservations(self) -> int:
        with self.lock:
            return self.tokens_reserved

    def settle_tokens(self, reserved: int, prompt: int | None, completion: int | None, charge: int) -> None:
        """Release a reservation and charge actual usage, or `charge` when unknown."""
        with self.lock:
            self.tokens_reserved -= reserved
            if prompt is None or completion is None:
                if charge:  # a definite rejection consumed nothing
                    self.unknown_usage += 1
                self.tokens_used += charge
                return
            self.input_tokens += prompt
            self.output_tokens += completion
            self.tokens_used += prompt + completion
            self.overruns += prompt + completion > reserved

    def reserve_launch(self, worker: int) -> None:
        with self.lock:
            if self.stop_reason is None and time.monotonic() >= self.deadline:
                self.stop_reason = 'seconds'
            if self.stop_reason is None and self.launches_used >= self.launches_limit:
                self.stop_reason = 'launches'
            if self.stop_reason is not None:
                self.launches_refused += 1
                raise BudgetExhausted(f'search stopped ({self.stop_reason}); no simulator launch reserved')
            self.launches_used += 1
            self.worker_launches[worker] += 1
            if self.launches_used >= self.launches_limit:
                # The last launch may finish; nothing else can be measured.
                self.stop_reason = 'launches'

    def view(self) -> dict:
        with self.lock:
            return {'tokens': max(0, self.tokens_limit - self.tokens_used - self.tokens_reserved),
                    'launches': max(0, self.launches_limit - self.launches_used),
                    'seconds': max(0, int(self.deadline - time.monotonic()))}

    def stats(self) -> dict:
        with self.lock:
            return {
                'tokens': {'limit': self.tokens_limit, 'used': self.tokens_used,
                           'input': self.input_tokens, 'output': self.output_tokens,
                           'unknown_usage_calls': self.unknown_usage, 'overrun_calls': self.overruns},
                'launches': {'limit': self.launches_limit, 'used': self.launches_used,
                             'refused': self.launches_refused,
                             'by_worker': {str(k): v for k, v in sorted(self.worker_launches.items())}},
                'seconds': {'limit': self.seconds_limit, 'elapsed': round(time.monotonic() - self.start, 3)},
            }


class Recorder:
    """Append-only JSON records with every known secret redacted."""

    def __init__(self, root: Path, secrets: tuple[str, ...], ledger: Ledger):
        self.root, self.secrets, self.ledger = root, secrets, ledger
        self.lock = threading.Lock()
        self.files: dict[str, Any] = {}

    def redact(self, text: str) -> str:
        for secret in self.secrets:
            text = text.replace(secret, '[REDACTED]')
            text = text.replace(json.dumps(secret, ensure_ascii=False)[1:-1], '[REDACTED]')
        return text

    def text(self, value) -> str:
        return self.redact(json.dumps(value, ensure_ascii=False, default=str))

    def append(self, name: str, value) -> None:
        line = self.text(value) + '\n'
        with self.lock:
            if (f := self.files.get(name)) is None:
                path = self.root / name
                path.parent.mkdir(parents=True, exist_ok=True)
                f = self.files[name] = path.open('a', encoding='utf-8')
            f.write(line)
            f.flush()

    def event(self, kind: str, /, **fields) -> None:
        record = {'time': datetime.now(timezone.utc).isoformat(timespec='milliseconds'),
                  'elapsed': round(self.ledger.elapsed(), 3), 'kind': kind, **fields}
        self.append('events.jsonl', record)
        LOG.info('%s %s', kind, self.text(fields))

    def write(self, path: Path, value) -> None:
        tmp = path.with_name(path.name + '.tmp')
        tmp.write_text(json.dumps(json.loads(self.text(value)), indent=2, ensure_ascii=False) + '\n')
        tmp.replace(path)

    def close(self) -> None:
        with self.lock:
            for f in self.files.values():
                f.close()
            self.files.clear()


def _clip(value, n: int):
    return value[:n] + '…' if isinstance(value, str) and len(value) > n else value


class Archive:
    """Controller-owned candidate records, qualification and ranking."""

    def __init__(self):
        self.entries: list[dict] = []
        self.by_id: dict[str, dict] = {}
        self.first_proved: float | None = None

    def add(self, *, worker: int, trajectory: int, args: dict, candidate: dict, elapsed: float) -> dict | None:
        """Register or update a candidate. Ownership comes from `candidate['worker']` when given:
        a deduplicated resubmission by another worker returns the original owner's candidate."""
        cid = candidate.get('id')
        if not isinstance(cid, str) or not cid:
            return None
        owner = candidate.get('worker')
        owner = owner if type(owner) is int else worker
        entry = self.by_id.get(cid)
        if entry is None:
            entry = self.by_id[cid] = {
                'id': cid, 'seq': len(self.entries), 'worker': owner, 'trajectory': None,
                'hypothesis': None, 'prediction': None, 'submitted_s': round(elapsed, 3),
                'duplicate_of': None}
            self.entries.append(entry)
        if owner == worker and entry['trajectory'] is None:
            entry.update(trajectory=trajectory, hypothesis=args.get('hypothesis'),
                         prediction=args.get('prediction'))
        for key in ('parent', 'status', 'ir_hash', 'structure'):
            if key in candidate or key not in entry:
                entry[key] = candidate.get(key)
        for key in ('proved', 'validated'):
            entry[key] = candidate.get(key) is True or (key not in candidate and entry.get(key) is True)
        cycles = candidate.get('cycles', entry.get('cycles'))
        entry['cycles'] = cycles if type(cycles) is int and cycles > 0 else None
        # Same rule as session._eligible: a measured, proved and target-validated run.
        entry['qualifies'] = (entry['status'] == 'measured' and entry['proved'] and entry['validated']
                              and entry['cycles'] is not None)
        if entry['proved'] and self.first_proved is None:
            self.first_proved = round(elapsed, 3)
        return entry

    def ranked(self) -> list[dict]:
        """Fastest qualifying entry per IR hash, fastest first (earliest wins ties).

        Failed or retried evaluations never shadow a later qualifying one with the same IR.
        Other qualifying entries with the same IR get `duplicate_of` set to the kept one.
        """
        kept: dict[str, dict] = {}
        for e in self.entries:
            e['duplicate_of'] = None
        for e in sorted((e for e in self.entries if e['qualifies']), key=lambda e: (e['cycles'], e['seq'])):
            h = e['ir_hash'] if isinstance(e['ir_hash'], str) and e['ir_hash'] else f'id:{e["id"]}'
            if h in kept:
                e['duplicate_of'] = kept[h]['id']
            else:
                kept[h] = e
        return list(kept.values())

    @staticmethod
    def brief(e: dict) -> dict:
        return {'id': e['id'], 'worker': e['worker'], 'parent': e['parent'],
                'hypothesis': _clip(e['hypothesis'], 300), 'status': e['status'],
                'proved': e['proved'], 'cycles': e['cycles'], 'structure': e['structure']}

    def notice(self, worker: int, seen: int, limit: int = 8) -> tuple[str | None, int]:
        """Findings of other workers since `seq` index `seen`, plus distinct standing leaders."""
        fresh = [e for e in self.entries[seen:] if e['worker'] != worker]
        if not fresh:
            return None, len(self.entries)
        leaders: dict[Any, dict] = {}
        for e in self.ranked():
            leaders.setdefault(e['structure'], e)
        body = {'new_candidates': [self.brief(e) for e in fresh[-limit:]],
                'omitted': max(0, len(fresh) - limit),
                'best_per_structure': [self.brief(e) for e in list(leaders.values())[:4]]}
        text = ('Shared archive update (immutable candidates from other workers in this job; '
                'you may inspect or branch from them):\n' + json.dumps(body, ensure_ascii=False))
        return text, len(self.entries)


# --------------------------------------------------------------------------- run

def _classify(exc: BaseException) -> str:
    status = getattr(exc, 'status_code', None)
    text = str(exc).lower()
    if status == 413 or (status in (None, 400) and any(m in text for m in _CONTEXT_MARKERS)):
        return 'context'
    if isinstance(exc, TimeoutError) or any(c.__name__ in _TRANSIENT_NAMES for c in type(exc).__mro__):
        return 'transient'
    if isinstance(status, int):
        return 'transient' if status in (408, 409, 429) or status >= 500 else 'fatal'
    if isinstance(exc, (RuntimeError, OSError)) and not isinstance(exc, NotImplementedError):
        return 'transient'  # e.g. a failed `bunx cf` process: cause unknown, retried a bounded number of times
    return 'fatal'


def _may_have_run(exc: BaseException, kind: str) -> bool:
    """Whether a failed call may have consumed model tokens. Only definite rejections are free."""
    if kind == 'context':
        return False
    status = getattr(exc, 'status_code', None)
    if isinstance(status, int):
        return status == 408 or status >= 500
    return kind != 'fatal'  # timeouts, dropped connections, failed CLI runs: charge the reservation


def _descendants(root: int, include_root: bool = False) -> dict[int, int]:
    """pid -> process group of every live descendant of `root` (Linux /proc; empty elsewhere)."""
    parent: dict[int, tuple[int, int]] = {}
    try:
        names = os.listdir('/proc')
    except OSError:
        return {}
    for name in names:
        if not name.isdigit():
            continue
        try:
            with open(f'/proc/{name}/stat', 'rb') as f:
                stat = f.read()
        except OSError:
            continue
        fields = stat[stat.rfind(b')') + 2:].split()
        parent[int(name)] = (int(fields[1]), int(fields[2]))
    children: dict[int, list[int]] = {}
    for pid, (ppid, _) in parent.items():
        children.setdefault(ppid, []).append(pid)
    out, stack = {}, [root]
    while stack:
        for pid in children.get(stack.pop(), []):
            if pid not in out:
                out[pid] = parent[pid][1]
                stack.append(pid)
    if include_root and root in parent:
        out[root] = parent[root][1]
    return out


def _thread_children(tid: int) -> list[int]:
    """Pids directly spawned by one thread of this process (Linux /proc; empty elsewhere)."""
    try:
        with open(f'/proc/{os.getpid()}/task/{tid}/children', 'rb') as f:
            return [int(x) for x in f.read().split() if x.isdigit()]
    except OSError:
        return []


def _size(value) -> int:
    return len(json.dumps(value, ensure_ascii=False, separators=(',', ':')).encode())


@dataclass
class _Config:
    strategy: str
    system: str
    tools: list[dict]
    schemas: dict[str, dict]
    session_factory: Callable
    endpoint: Endpoint
    call_timeout: float
    max_output: int
    min_output: int
    context_tokens: int
    max_result_chars: int
    turns: int | None
    retries: int
    max_invalid: int
    backoff: float
    grace: float
    reap: bool


class _Run:
    def __init__(self, cfg: _Config, ledger: Ledger, recorder: Recorder):
        self.cfg, self.ledger, self.rec = cfg, ledger, recorder
        self.archive = Archive()
        self.tools_bytes = _size(cfg.tools)
        self.workers = self.trajectories = 0
        self.counts = Counter()
        self.settled = asyncio.Event()
        self.inflight: set[asyncio.Future] = set()
        self.tool_threads: set[threading.Thread] = set()

    def spawn(self, fn: Callable, *args) -> asyncio.Future:
        """Run `fn(*args)` in a daemon thread: an abandoned tool never blocks interpreter or loop shutdown."""
        loop = asyncio.get_running_loop()
        future = loop.create_future()

        def settle(value, error):
            if not future.done():
                future.set_exception(error) if error is not None else future.set_result(value)

        def target():
            value = error = None
            try:
                value = fn(*args)
            except BaseException as exc:
                error = exc
            finally:
                self.tool_threads.discard(thread)
            try:
                loop.call_soon_threadsafe(settle, value, error)
            except RuntimeError:  # loop closed after the search returned
                pass

        self.inflight.add(future)
        future.add_done_callback(self.inflight.discard)
        thread = threading.Thread(target=target, daemon=True, name='agentic-search-tool')
        self.tool_threads.add(thread)
        thread.start()
        return future

    def reap(self) -> None:
        """Kill processes spawned by this search's own tool threads that are still running.

        Ownership is exact: only direct children of the live tool threads we created (Linux
        per-thread /proc children) and their descendants are considered. Children of other
        threads or libraries in this process are never touched, nor are pre-existing children.
        """
        if not self.cfg.reap:
            return
        own = os.getpgrp()
        found: dict[int, int] = {}
        for thread in list(self.tool_threads):
            tid = thread.native_id
            if tid is None or not thread.is_alive():
                continue
            for child in _thread_children(tid):
                found.update(_descendants(child, include_root=True))
        for group in {g for g in found.values() if g != own}:
            try:
                os.killpg(group, signal.SIGKILL)
            except (ProcessLookupError, PermissionError):
                pass
        for pid, group in found.items():
            if group == own:
                try:
                    os.kill(pid, signal.SIGKILL)
                except (ProcessLookupError, PermissionError):
                    pass
        if found:
            self.counts['reaped_processes'] += len(found)
            self.rec.event('reap', processes=len(found))

    async def drain(self, timeout: float) -> int:
        """Wait up to `timeout` for tool threads; return how many are still running."""
        if self.inflight:
            await asyncio.wait(set(self.inflight), timeout=timeout)
        return sum(not f.done() for f in self.inflight)

    def new_worker(self) -> int:
        self.workers += 1
        return self.workers - 1

    def reserve_launch(self, worker: int) -> None:
        try:
            self.ledger.reserve_launch(worker)
        except BudgetExhausted:
            self.rec.event('launch_refused', worker=worker, reason=self.ledger.stop_reason)
            raise
        self.rec.event('launch', worker=worker, used=self.ledger.launches_used)

    def budget_text(self) -> str:
        v = self.ledger.view()
        return (f'{v["tokens"]} model tokens, {v["launches"]} simulator launches and {v["seconds"]} s '
                'remain, shared by every worker of this search')


class _LaunchHook:
    """`reserve_launch()` for one worker; `remaining()` reports the shared budget."""

    def __init__(self, run: _Run, worker: int):
        self.run, self.worker = run, worker

    def __call__(self) -> None:
        self.run.reserve_launch(self.worker)

    def remaining(self) -> dict:
        return self.run.ledger.view()

    def deadline(self) -> float:
        """`time.monotonic()` value at which the search stops; clamp subprocess timeouts to it."""
        return self.run.ledger.deadline


class _Agent:
    """One model-facing session with its own context, workspace and records."""

    def __init__(self, run: _Run, worker: int, shared: bool, session):
        self.run, self.worker, self.shared, self.session = run, worker, shared, session
        self.dir = f'workers/w{worker:03d}'
        self.context_tokens = run.cfg.context_tokens
        self.request_bytes = run.cfg.endpoint.request_bytes
        self.findings: list[str] = []
        self.errors: list[str] = []
        self.seen = 0
        self.busy = False
        self.summary: dict | None = None
        kickoff = (f'Start of worker {worker}. Act only through the native tools; text is never '
                   f'parsed as an action. {run.budget_text()}; every tool result reports what remains. '
                   'The controller verifies and ranks candidates. Reply without a tool call to end '
                   'your trajectory.')
        if shared:
            text, self.seen = run.archive.notice(worker, 0)
            if text:
                kickoff += '\n\n' + text
        self.head = [{'role': 'system', 'content': run.cfg.system}, {'role': 'user', 'content': kickoff}]
        self.body: list[dict] = []

    @classmethod
    async def create(cls, run: _Run, shared: bool) -> '_Agent':
        worker = run.new_worker()
        session = await run.spawn(run.cfg.session_factory, worker, _LaunchHook(run, worker), shared)
        run.counts['sessions'] += 1
        run.rec.event('session', worker=worker, shared=shared)
        return cls(run, worker, shared, session)

    def close(self) -> None:
        if self.busy:  # a tool thread outlived the deadline; never close under it
            return
        if close := getattr(self.session, 'close', None):
            try:
                close()
            except Exception:
                self.run.rec.event('session_close_error', worker=self.worker, traceback=traceback.format_exc())

    @property
    def messages(self) -> list[dict]:
        return self.head + ([self.summary] if self.summary else []) + self.body

    # -- context ------------------------------------------------------------

    def _fits(self, size: int, scale: float = 1.0) -> bool:
        total = size + self.run.tools_bytes + 256
        if math.ceil(total / 3) > self.context_tokens * scale:
            return False
        return self.request_bytes is None or total <= self.request_bytes * scale

    def _summarize(self, dropped: list[dict]) -> dict:
        prior = self.summary['content'] if self.summary else ''
        recent = [f'{m.get("tool_call_id")}: {_clip(m["content"], 600)}'
                  for m in dropped if m['role'] == 'tool'][-3:]
        text = ('Controller summary of earlier turns removed from this context (exact transcripts, '
                'submissions and tool results are retained by the controller).\n'
                'Your candidates:\n' + ('\n'.join(self.findings[-30:]) or '(none)') +
                '\nRecent tool errors:\n' + ('\n'.join(self.errors[-5:]) or '(none)') +
                '\nLast removed tool results (truncated):\n' + ('\n'.join(recent) or '(none)'))
        if not recent and prior:
            text = prior
        return {'role': 'user', 'content': text}

    def _fit(self) -> bool:
        """Compact old turns so the request fits. False if even the minimum does not fit."""
        if self._fits(_size(self.messages)):
            return True
        sizes = [_size(m) + 1 for m in self.body]
        starts = [i for i, m in enumerate(self.body) if m['role'] == 'assistant' and i > 0]
        head = _size(self.head)
        summary = self._summarize(self.body)
        base = head + _size(summary)
        cut = len(self.body)
        for i in starts:
            if self._fits(base + sum(sizes[i:]), 0.5):
                cut = i
                break
        self.summary = self._summarize(self.body[:cut])
        self.body = self.body[cut:]
        self.run.counts['compactions'] += 1
        self.run.rec.event('compact', worker=self.worker, dropped=cut, kept=len(self.body),
                           bytes=_size(self.messages))
        return self._fits(_size(self.messages))

    # -- inference ----------------------------------------------------------

    def _settle(self, reserved: int, prompt: int | None, output: int | None, charge: int) -> None:
        self.run.ledger.settle_tokens(reserved, prompt, output, charge)
        self.run.settled.set()

    async def _infer(self, tool_choice: str):
        """One model turn: a list of tool calls, None to retry the turn, or an outcome string."""
        cfg, ledger, rec = self.run.cfg, self.run.ledger, self.run.rec
        failures = shrinks = 0
        while True:
            if ledger.stopped:
                return 'stopped'
            if not self._fit():
                rec.event('context_exhausted', worker=self.worker)
                return 'context'
            messages = self.messages
            prompt = math.ceil((_size(messages) + self.run.tools_bytes) / 3) + 16
            out = ledger.reserve_tokens(prompt, cfg.min_output, cfg.max_output)
            if not out:
                if not ledger.reservations():
                    rec.event('tokens_refused', worker=self.worker, prompt_estimate=prompt)
                    return 'tokens'
                # Other workers hold reservations that may settle below their estimate.
                self.run.settled.clear()
                try:
                    await asyncio.wait_for(self.run.settled.wait(), max(0.0, ledger.remaining()))
                except TimeoutError:
                    ledger.stop('seconds')
                continue
            reserved = prompt + out
            timeout = min(cfg.call_timeout, ledger.remaining())
            if timeout <= 0:
                self._settle(reserved, None, None, 0)
                ledger.stop('seconds')
                return 'stopped'
            self.run.counts['inference_calls'] += 1
            call = self.run.counts['inference_calls']
            rec.append(f'{self.dir}/requests.jsonl', {
                'kind': 'request', 'call': call, 'model': cfg.endpoint.model, 'messages': messages,
                'tools_sha256': self.run.tools_sha, 'tool_choice': tool_choice, 'max_tokens': out,
                'timeout': timeout, 'reserved_tokens': reserved})
            try:
                completion = await asyncio.wait_for(
                    cfg.endpoint.call(messages=messages, tools=cfg.tools, tool_choice=tool_choice,
                                      max_tokens=out, timeout=timeout), timeout)
            except asyncio.CancelledError:
                self._settle(reserved, None, None, reserved)
                raise
            except Exception as exc:
                kind = _classify(exc)
                status = getattr(exc, 'status_code', None)
                ran = _may_have_run(exc, kind)
                self._settle(reserved, None, None, reserved if ran else 0)
                self.run.counts['failed_calls'] += 1
                message = rec.redact(_clip(str(exc), 500))
                rec.event('inference_error', worker=self.worker, call=call, category=kind, charged=ran,
                          error=type(exc).__name__, status=status, message=message)
                if kind == 'fatal':
                    # Raised without the original exception: its text or request may hold credentials.
                    raise EndpointError(f'endpoint rejected the request: {type(exc).__name__}: '
                                        f'{_clip(message, 300)}') from None
                if ledger.remaining() <= 0:
                    ledger.stop('seconds')
                    return 'stopped'
                if kind == 'context':
                    shrinks += 1
                    if shrinks > 3:
                        return 'context'
                    # The endpoint refused this size: aim well below what was just sent.
                    self.context_tokens = min(self.context_tokens, prompt) * 3 // 4
                    continue
                failures += 1
                if failures > cfg.retries:
                    if not self.run.counts['completions']:
                        raise EndpointError(f'endpoint failed {failures} times before any completion: '
                                            f'{type(exc).__name__}: {_clip(message, 300)}') from None
                    return 'api_error'
                await asyncio.sleep(min(cfg.backoff * 2 ** (failures - 1), max(0.0, ledger.remaining())))
                continue
            return self._accept(completion, call, reserved, tool_choice)

    def _accept(self, completion, call: int, reserved: int, tool_choice: str):
        rec = self.run.rec
        usage = getattr(completion, 'usage', None)
        prompt = getattr(usage, 'prompt_tokens', None)
        output = getattr(usage, 'completion_tokens', None)
        # Zero, negative or boolean usage is not a measurement: charge the reservation instead.
        if not (type(prompt) is int and type(output) is int and prompt > 0 and output >= 0):
            prompt = output = None
        self._settle(reserved, prompt, output, reserved)
        self.run.counts['completions'] += 1
        choices = getattr(completion, 'choices', None) or []
        if not choices or getattr(choices[0], 'message', None) is None:
            raise EndpointError('endpoint returned no completion choice')
        choice = choices[0]
        message = choice.message
        finish = getattr(choice, 'finish_reason', None)
        content = getattr(message, 'content', None)
        content = content if isinstance(content, str) else None
        calls, ids = [], set()
        for i, tc in enumerate(getattr(message, 'tool_calls', None) or []):
            fn = getattr(tc, 'function', None)
            name = getattr(fn, 'name', None)
            if (getattr(tc, 'type', None) or 'function') != 'function' or not isinstance(name, str) or not name:
                raise EndpointError('endpoint returned a tool call that is not a named function call')
            arguments = getattr(fn, 'arguments', None)
            if arguments is None:
                arguments = '{}'
            elif not isinstance(arguments, str):  # some providers return decoded JSON
                arguments = json.dumps(arguments, ensure_ascii=False, default=str)
            cid = getattr(tc, 'id', None)
            if not isinstance(cid, str) or not cid or cid in ids:
                cid = f'call_{call}_{i}'  # results must pair with a unique id on the next request
            ids.add(cid)
            calls.append({'id': cid, 'type': 'function', 'function': {'name': name, 'arguments': arguments}})
        raw = completion.model_dump(mode='json') if hasattr(completion, 'model_dump') else None
        rec.append(f'{self.dir}/requests.jsonl', {
            'kind': 'response', 'call': call, 'finish_reason': finish, 'content': content,
            'tool_calls': calls, 'usage': {'prompt_tokens': prompt, 'completion_tokens': output},
            'raw': raw})
        if not calls and finish == 'length':
            # The output cap (reasoning included) ran out before a call: not a deliberate stop.
            self.run.counts['truncated_turns'] += 1
            self.body.append({'role': 'assistant', 'content': content or ''})
            self.body.append({'role': 'user', 'content': (
                'Controller: your reply reached the output token limit before any tool call. '
                'Think briefly and reply with one concise tool call.')})
            return None
        if not calls and tool_choice == 'required':
            raise EndpointError('endpoint returned no native tool call under tool_choice="required"; '
                                'it cannot run this tool protocol')
        # Providers reject a null assistant content without tool calls.
        assistant = {'role': 'assistant', 'content': content if calls else content or ''}
        if calls:
            assistant['tool_calls'] = calls
        self.body.append(assistant)
        return calls

    # -- tools --------------------------------------------------------------

    async def _execute(self, call: dict, trajectory: int) -> bool:
        """Run one tool call and append its result message. Returns True if the call was valid."""
        run, ledger, rec = self.run, self.run.ledger, self.run.rec
        name, raw = call['function']['name'], call['function']['arguments']
        schema = run.cfg.schemas.get(name)
        args, error = (None, f'unknown tool {name!r}; use one of {sorted(run.cfg.schemas)}') \
            if schema is None else parse_arguments(raw, schema)
        record = {'call_id': call['id'], 'trajectory': trajectory, 'name': name, 'arguments': raw}
        if error:
            run.counts['invalid_calls'] += 1
            self.errors.append(f'{name}: {error}')
            rec.append(f'{self.dir}/tools.jsonl', {**record, 'invalid': error})
            self._reply(call, {'ok': False, 'error': f'invalid call: {error}'})
            return False
        if ledger.stopped:
            rec.append(f'{self.dir}/tools.jsonl', {**record, 'skipped': ledger.stop_reason})
            self._reply(call, {'ok': False, 'error': f'not executed: search stopped ({ledger.stop_reason})'})
            return True
        run.counts['tool_calls'] += 1
        launches = ledger.worker_launches[self.worker]
        start = time.monotonic()
        result, failure = None, None
        future = run.spawn(self.session, name, args)
        self.busy = True
        done, _ = await asyncio.wait({future}, timeout=max(0.0, ledger.remaining()))
        if not done:
            # Deadline: kill the tools' processes so their threads finish and record outcomes.
            ledger.stop('seconds')
            run.reap()
            done, _ = await asyncio.wait({future}, timeout=run.cfg.grace)
        if not done:
            run.counts['abandoned_tools'] += 1
            failure = 'time budget exhausted before the tool finished'
        else:
            self.busy = False
            try:
                result = future.result()
            except BudgetExhausted as exc:
                result, failure = exc.result, str(exc)
            except Exception:
                run.counts['tool_errors'] += 1
                failure = ('time budget exhausted before the tool finished' if ledger.remaining() <= 0
                           else 'internal tool error (recorded for the operator)')
                record['traceback'] = traceback.format_exc()
        if result is not None and not isinstance(result, dict):
            run.counts['tool_errors'] += 1
            failure, result = f'internal tool error: non-dict result {type(result).__name__}', None
        visible = None if result is None else {k: v for k, v in result.items() if k != 'private'}
        entry = None
        # Profiling or resubmitting the common parent isn't an agent discovery.
        if (visible is not None and isinstance(visible.get('candidate'), dict)
                and visible['candidate'].get('id') != 'spada'):
            entry = run.archive.add(worker=self.worker, trajectory=trajectory, args=args,
                                    candidate=visible['candidate'], elapsed=ledger.elapsed())
            if entry:
                self.findings.append(json.dumps(Archive.brief(entry), ensure_ascii=False))
                rec.append('archive.jsonl', entry)
                rec.event('candidate', worker=self.worker, id=entry['id'], status=entry['status'],
                          proved=entry['proved'], cycles=entry['cycles'], qualifies=entry['qualifies'])
        rec.append(f'{self.dir}/tools.jsonl', {
            **record, 'args': args, 'result': result, 'failure': failure,
            'launches': ledger.worker_launches[self.worker] - launches,
            'seconds': round(time.monotonic() - start, 3)})
        payload = {'ok': failure is None}
        if failure:
            self.errors.append(f'{name}: {failure}')
            payload['error'] = failure
        if visible is not None:
            payload['result'] = visible
        self._reply(call, payload)
        return True

    def _reply(self, call: dict, payload: dict) -> None:
        payload['budget'] = self.run.ledger.view()
        text = self.run.rec.text(payload)
        limit = self.run.cfg.max_result_chars
        if len(text) > limit:
            text = self.run.rec.text({
                'ok': payload['ok'], 'truncated': True,
                'note': 'result exceeds the context limit; the full result is retained by the controller',
                'prefix': text[:max(0, limit - 400)], 'budget': payload['budget']})
        self.body.append({'role': 'tool', 'tool_call_id': call['id'], 'content': text})

    # -- trajectory ---------------------------------------------------------

    def resume(self, reason: str) -> None:
        self.body.append({'role': 'user', 'content': (
            f'Controller: your trajectory ended ({reason}). {self.run.budget_text()}. Continue improving '
            'from your own candidates with the tools, or reply without a tool call to end the search.')})

    async def trajectory(self, number: int, cold: bool) -> tuple[str, int]:
        cfg, run = self.run.cfg, self.run
        valid = streak = turns = 0
        called = not cold
        run.rec.event('trajectory', worker=self.worker, trajectory=number, cold=cold)
        while True:
            if cfg.turns is not None and turns >= cfg.turns:
                return 'turns', valid
            if self.shared:
                text, self.seen = run.archive.notice(self.worker, self.seen)
                if text:
                    self.body.append({'role': 'user', 'content': text})
            result = await self._infer('auto' if called else 'required')
            if isinstance(result, str):
                return result, valid
            turns += 1
            if result is None:  # truncated before any call
                streak += 1
                if streak >= cfg.max_invalid:
                    return 'protocol', valid
                continue
            if not result:
                return 'model_stop', valid
            called = True
            for call in result:
                if await self._execute(call, number):
                    valid += 1
                    streak = 0
                else:
                    streak += 1
            if streak >= cfg.max_invalid:
                return 'protocol', valid


async def _slot(run: _Run, index: int) -> str:
    strategy = run.cfg.strategy
    agent: _Agent | None = None
    outcome = None
    try:
        while not run.ledger.stopped:
            if agent is not None and strategy == 'serial':
                agent.resume(outcome)
                cold = False
            else:
                if agent is not None:
                    agent.close()
                agent = None
                agent = await _Agent.create(run, shared=strategy == 'shared')
                cold = True
            run.trajectories += 1
            outcome, valid = await agent.trajectory(run.trajectories, cold)
            run.rec.event('trajectory_end', slot=index, worker=agent.worker, outcome=outcome, valid_calls=valid)
            if outcome not in ('model_stop', 'protocol', 'turns') or valid == 0:
                break
    finally:
        if agent is not None:
            agent.close()
    return run.ledger.stop_reason if outcome in (None, 'stopped') else outcome


async def search(*, strategy: str, workers: int, directory: Path, system: str, tools: list[dict],
                 session_factory: Callable, tokens: int = 500_000, launches: int = 50,
                 seconds: float = 7200.0, transport: str | None = None, model: str | None = None,
                 endpoint: Endpoint | None = None,
                 call_timeout: float = 600.0, max_output: int = 16384, min_output: int = 2048,
                 context_tokens: int = 32_000, max_result_chars: int = 12_000,
                 turns: int | None = None, retries: int = 2, max_invalid: int = 5,
                 backoff: float = 2.0, grace: float = 30.0, reap: bool = True) -> dict:
    """Run one search strategy under aggregate budgets and return its ranked outcome.

    `session_factory(worker, reserve_launch, shared)` returns a synchronous
    `(tool_name, args) -> dict` callable for one session. Its tools must call
    `reserve_launch()` before every simulator launch; it raises BudgetExhausted.
    On the deadline, an error or cancellation, processes spawned by tools during the search
    are killed (`reap`) and tool threads get `grace` seconds to record their outcome.
    """
    if strategy not in STRATEGIES:
        raise ValueError(f'strategy must be one of {STRATEGIES}')
    if not isinstance(workers, int) or workers < 1 or (strategy == 'serial' and workers != 1):
        raise ValueError('workers must be a positive integer, and exactly 1 for the serial strategy')
    if tokens <= 0 or launches < 0 or seconds <= 0 or min_output < 1 or max_output < min_output:
        raise ValueError('budgets must be positive and min_output <= max_output')
    if endpoint is not None and (transport or model):
        raise ValueError('pass either endpoint, or transport/model')
    tool_defs, schemas = normalize_tools(tools)
    owns_endpoint = endpoint is None
    endpoint = endpoint or endpoint_from_environ(transport=transport or 'openai', model=model)
    head = math.ceil((_size([{'role': 'system', 'content': system}]) + _size(tool_defs) + 4096) / 3)
    if head + min_output > tokens or head > context_tokens // 2 or \
            (endpoint.request_bytes is not None and 3 * head > endpoint.request_bytes // 2):
        raise ValueError('system prompt and tool schemas leave no room for a turn under the context limits')
    directory = Path(directory).resolve()
    directory.mkdir(parents=True, exist_ok=True)
    root = directory / 'records'
    if root.exists() or (directory / 'search.json').exists():
        raise ValueError(f'{directory} already holds a search; use a fresh directory')
    root.mkdir()
    cfg = _Config(strategy, system, tool_defs, schemas, session_factory, endpoint, call_timeout,
                  max_output, min_output, context_tokens, max_result_chars, turns, retries,
                  max_invalid, backoff, grace, reap)
    ledger = Ledger(tokens, launches, seconds)
    rec = Recorder(root, endpoint.secrets, ledger)
    run = _Run(cfg, ledger, rec)
    run.tools_sha = hashlib.sha256(json.dumps(tool_defs, sort_keys=True).encode()).hexdigest()
    config = {'strategy': strategy, 'workers': workers, 'model': endpoint.model, 'endpoint': endpoint.label,
              'limits': {'tokens': tokens, 'launches': launches, 'seconds': seconds},
              'call_timeout': call_timeout, 'max_output': max_output, 'min_output': min_output,
              'context_tokens': context_tokens, 'max_result_chars': max_result_chars, 'turns': turns,
              'system': system, 'tools': tool_defs, 'tools_sha256': run.tools_sha}
    rec.write(root / 'config.json', config)
    rec.event('start', strategy=strategy, workers=workers, model=endpoint.model, endpoint=endpoint.label)

    tasks = [asyncio.create_task(_slot(run, i)) for i in range(workers)]
    error: BaseException | None = None
    try:
        done, pending = await asyncio.wait(tasks, return_when=asyncio.FIRST_EXCEPTION)
        failed = [t for t in done if not t.cancelled() and t.exception()]
        if failed:
            error = failed[0].exception()
            ledger.stop('error')
            for t in pending:
                t.cancel()
            await asyncio.gather(*pending, return_exceptions=True)
    except BaseException as exc:  # cancelled or interrupted from outside
        error = exc
        ledger.stop('error')
        for t in tasks:
            t.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
    finally:
        if owns_endpoint and endpoint.aclose is not None:
            await endpoint.aclose()
    if run.inflight:  # only after a deadline, error or cancellation
        run.reap()
        if await run.drain(grace):
            rec.event('abandoned_tools', threads=len(run.inflight))
    abandoned = len(run.inflight)
    outcomes = [t.result() for t in tasks if t.done() and not t.cancelled() and not t.exception()]
    if ledger.stop_reason:
        stop_reason = ledger.stop_reason
    elif 'tokens' in outcomes:
        stop_reason = 'tokens'
    else:
        stop_reason = '+'.join(sorted(set(outcomes))) or 'none'
    ranked = run.archive.ranked()
    entries = run.archive.entries
    proved = sum(e['proved'] for e in entries)
    result = {
        'strategy': strategy, 'workers': workers, 'model': endpoint.model, 'endpoint': endpoint.label,
        'directory': str(directory), 'stop_reason': stop_reason, 'slot_outcomes': outcomes,
        'error': None if error is None else f'{type(error).__name__}: {_clip(str(error), 500)}',
        'best_id': ranked[0]['id'] if ranked else None,
        'best': ranked[0] if ranked else None, 'ranked': ranked, 'candidates': entries,
        'stats': {**ledger.stats(), **{k: run.counts[k] for k in (
                      'inference_calls', 'completions', 'failed_calls', 'truncated_turns', 'tool_calls',
                      'invalid_calls', 'tool_errors', 'compactions', 'sessions', 'reaped_processes')},
                  'abandoned_tools': abandoned,
                  'trajectories': run.trajectories, 'submissions': len(entries), 'proved': proved,
                  'qualifying': len(ranked), 'proof_rate': proved / len(entries) if entries else None,
                  'first_proved_s': run.archive.first_proved},
    }
    rec.event('finish', stop_reason=stop_reason, best_id=result['best_id'], error=result['error'])
    rec.write(directory / 'search.json', result)
    rec.close()
    if error is not None:
        text = str(error)
        if rec.redact(text) != text:  # never propagate a credential in an exception message
            raise RuntimeError(f'{type(error).__name__}: {rec.redact(text)}') from None
        raise error
    return json.loads(rec.text(result))
