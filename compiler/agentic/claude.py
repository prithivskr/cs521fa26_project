"""Claude Code setup-token transport for the compiler's native tool loop."""

import asyncio
import json
import re
import time

import httpx
from openai.types.chat import ChatCompletion

from .search import Endpoint

MESSAGES_URL = 'https://api.anthropic.com/v1/messages'
DEFAULT_MODEL = 'claude-fable-5-2'
# Newer models (Fable 5.2, Opus 5.5) reject tool_choice "any": ask for a call instead.
NUDGES = 2
NUDGE = 'Controller: this turn needs a tool call. Reply by calling one of the provided tools.'
# Subscription rate limits (429) and overload (529) clear within minutes. They
# cost no tokens, so wait them out here instead of spending controller retries.
RATE_LIMIT_WAITS = 6


def _retry_after(response: httpx.Response, attempt: int) -> float:
    try:
        return min(max(float(response.headers['retry-after']), 0.0), 120.0)
    except (KeyError, ValueError):
        return min(5.0 * 2 ** attempt, 60.0)


class _RequestError(Exception):
    """Expose HTTP status to the controller without recording request or response bodies."""

    def __init__(self, response: httpx.Response):
        self.status_code = response.status_code
        detail = response.reason_phrase
        if self.status_code in (401, 403):
            detail = 'check subscription access and renew CLAUDE_CODE_OAUTH_TOKEN with claude setup-token'
        elif self.status_code == 400 and 'prompt is too long' in response.text.lower():
            detail = 'prompt is too long'
        super().__init__(f'Claude subscription HTTP {self.status_code}: {detail}')


def _turns(messages: list[dict]) -> list[dict]:
    """Group parallel tool results in the user turn immediately after their tool_use blocks."""
    turns = []
    for message in messages:
        role = message['role']
        if role == 'system':
            continue
        if role == 'tool':
            role = 'user'
            blocks = [{'type': 'tool_result', 'tool_use_id': message['tool_call_id'],
                       'content': message['content']}]
        else:
            blocks = []
            if text := message.get('content'):
                blocks.append({'type': 'text', 'text': text})
            for call in message.get('tool_calls', ()):
                fn = call['function']
                blocks.append({'type': 'tool_use', 'id': call['id'], 'name': fn['name'],
                               'input': json.loads(fn['arguments'])})
        if not blocks:  # a truncated assistant turn can be empty
            continue
        if turns and turns[-1]['role'] == role:
            turns[-1]['content'].extend(blocks)
        else:
            turns.append({'role': role, 'content': blocks})
    return turns


def _completion(reply: dict) -> ChatCompletion:
    reason = reply['stop_reason']
    truncated = reason in ('max_tokens', 'model_context_window_exceeded')
    text, calls = [], []
    for block in reply['content']:
        if block['type'] == 'text':
            text.append(block['text'])
        elif block['type'] == 'tool_use' and not truncated:
            # Never execute a partial submission when generation hit the output cap.
            calls.append({'id': block['id'], 'type': 'function', 'function': {
                'name': block['name'], 'arguments': json.dumps(block['input'], ensure_ascii=False)}})
    usage = reply.get('usage') or {}
    counts = (usage.get('input_tokens'), usage.get('cache_creation_input_tokens', 0),
              usage.get('cache_read_input_tokens', 0), usage.get('output_tokens'))
    measured = None
    if all(type(n) is int and n >= 0 for n in counts):
        measured = {'prompt_tokens': sum(counts[:3]), 'completion_tokens': counts[3],
                    'total_tokens': sum(counts)}
    return ChatCompletion.model_validate({
        'id': reply['id'], 'object': 'chat.completion', 'model': reply['model'], 'created': int(time.time()),
        'choices': [{'index': 0, 'finish_reason': 'length' if truncated else 'tool_calls' if calls else 'stop',
                     'message': {'role': 'assistant', 'content': '\n'.join(text) or None,
                                 'tool_calls': calls or None}}],
        'usage': measured,
    })


def subscription(model: str | None, env, secrets: tuple[str, ...]) -> Endpoint:
    token = env.get('CLAUDE_CODE_OAUTH_TOKEN', '').strip()
    if not re.fullmatch(r'sk-ant-oat[!-~]+', token):
        raise ValueError('set CLAUDE_CODE_OAUTH_TOKEN to the OAuth token from claude setup-token')
    model = (model or env.get('ANTHROPIC_MODEL') or DEFAULT_MODEL).removeprefix('anthropic/')
    model = re.sub(r'(?<=\d)\.(?=\d)', '-', model)
    if not re.fullmatch(r'claude-[a-zA-Z0-9-]+', model):
        raise ValueError('--transport claude needs a Claude model ID, e.g. claude-fable-5-2')

    # Fixed origin, no redirects, proxy environment, API-key fallback or client-side retries.
    client = httpx.AsyncClient(trust_env=False, follow_redirects=False, headers={
        'authorization': f'Bearer {token}', 'anthropic-version': '2023-06-01',
        'anthropic-beta': 'claude-code-20250219,oauth-2025-04-20', 'x-app': 'cli',
        'user-agent': 'claude-cli/2.1.322 (external, spada-compiler)',
    })

    forced = True  # until the model rejects tool_choice "any"

    async def post(body, timeout):
        for attempt in range(RATE_LIMIT_WAITS + 1):
            try:
                response = await client.post(MESSAGES_URL, json=body, timeout=timeout)
            except httpx.TransportError as exc:
                raise OSError(f'Claude subscription connection failed: {type(exc).__name__}') from None
            if response.status_code not in (429, 529) or attempt == RATE_LIMIT_WAITS:
                return response
            await asyncio.sleep(_retry_after(response, attempt))

    async def call(*, messages, tools, tool_choice, max_tokens, timeout):
        nonlocal forced
        required = tool_choice == 'required'
        body = {
            'model': model, 'max_tokens': max_tokens,
            'system': [{'type': 'text', 'text': "You are Claude Code, Anthropic's official CLI for Claude."},
                       {'type': 'text', 'text': messages[0]['content']}],
            'messages': _turns(messages), 'cache_control': {'type': 'ephemeral'},
            'tools': [{'name': fn['name'], 'description': fn.get('description', ''),
                       'input_schema': fn['parameters']} for fn in (t['function'] for t in tools)],
            'tool_choice': {'type': 'any' if required and forced else 'auto'},
        }
        response = await post(body, timeout)
        # Decide on what this request sent: concurrent workers share [forced].
        if (body['tool_choice']['type'] == 'any' and response.status_code == 400
                and 'tool_choice' in response.text and 'not supported' in response.text):
            forced = False
            body['tool_choice'] = {'type': 'auto'}
            response = await post(body, timeout)
        enforced = body['tool_choice']['type'] == 'any'
        totals = [0, 0, 0, 0]
        for attempt in range(NUDGES + 1):
            if not response.is_success:
                raise _RequestError(response)
            try:
                reply = response.json()
                usage = reply.get('usage') or {}
                counts = (usage.get('input_tokens'), usage.get('cache_creation_input_tokens', 0),
                          usage.get('cache_read_input_tokens', 0), usage.get('output_tokens'))
                if totals is not None and all(type(n) is int and n >= 0 for n in counts):
                    totals = [a + b for a, b in zip(totals, counts)]
                else:
                    totals = None
                called = any(block['type'] == 'tool_use' for block in reply['content'])
                done = (not required or enforced or called or attempt == NUDGES
                        or reply['stop_reason'] in ('max_tokens', 'model_context_window_exceeded'))
                if done:
                    # Charge every attempt, not just the reply the controller sees.
                    reply['usage'] = None if totals is None else dict(zip(
                        ('input_tokens', 'cache_creation_input_tokens', 'cache_read_input_tokens',
                         'output_tokens'), totals))
                    return _completion(reply)
                text = '\n'.join(b['text'] for b in reply['content'] if b['type'] == 'text')
            except (ValueError, KeyError, TypeError, AttributeError):
                raise RuntimeError('invalid Claude Messages response') from None
            messages = [*messages, {'role': 'assistant', 'content': text}, {'role': 'user', 'content': NUDGE}]
            body['messages'] = _turns(messages)
            response = await post(body, timeout)

    return Endpoint(call, model, MESSAGES_URL, secrets, aclose=client.aclose)
