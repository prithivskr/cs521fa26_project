"""Render agent proof steps, never agent-supplied Rocq commands.

Only the controller can start or end a proof. Each sentence is embedded in
an Ltac1 expression. Keep sentence boundaries unambiguous: periods are
allowed only inside qualified identifiers/strings or as terminators.
"""

from collections.abc import Iterable
import re

MAX_PROOF = 60_000

# Tokenize the parts of Ltac which can hide a period. Comments are erased
# rather than forwarded, so they cannot alter the generated command stream.
_LEX = re.compile(r'''\(\*|\*\)|"(?:[^"]|"")*+"|"|[A-Za-z_][A-Za-z_0-9']*(?:\.[A-Za-z_][A-Za-z_0-9']*)*|\.''')
_FOCUS = re.compile(r'\s*([{}]|-+|\++|\*+)')
_RANGE = r'[0-9]+(?:\s*-\s*[0-9]+)?'
_SELECTOR = re.compile(rf'(all|!|{_RANGE}(?:\s*,\s*{_RANGE})*)\s*:(?![=:])')
_FORBIDDEN = frozenset({
    'admit', 'give_up', 'external', 'ltac2', 'native_compute', 'exact_no_check',
    'vm_cast_no_check', 'native_cast_no_check', 'change_no_check',
})


def _step(text: str, terminated: bool) -> str:
    # Bullets and focus braces are separate proof commands, not Ltac terms.
    parts = []
    pos = 0
    while match := _FOCUS.match(text, pos):
        parts.append(match[1])
        pos = match.end()
    body = text[pos:].strip()
    if not terminated:
        if body:
            raise ValueError('end each tactic with a period')
    elif body == 'Show':
        parts.append('Show.')
    else:
        if selector := _SELECTOR.match(body):
            parts.append(selector[1] + ':')
            body = body[selector.end():].strip()
            if body.startswith('{'):  # "2: {" focuses the selected goal
                parts.append('{')
                body = body[1:].strip()
        if not body:
            raise ValueError('empty tactic')
        # Even a declaration or Qed in the input must parse as a tactic.
        parts.append(f'idtac; ( {body} ).')
    return ' '.join(parts)


def render(proof: str, *, forbidden: Iterable[str] = ()) -> str:
    if not isinstance(proof, str) or not proof.strip() or len(proof) > MAX_PROOF:
        raise ValueError(f'provide 1..{MAX_PROOF} characters of proof tactics')
    if not proof.isascii() or re.search(r'[^\t\n\r -~]', proof):
        raise ValueError('use printable ASCII tactics')
    blocked = _FORBIDDEN | frozenset(forbidden)
    steps = []
    fragments = []
    depth = start = 0
    for match in _LEX.finditer(proof):
        token = match[0]
        if token == '(*':
            if not depth:
                fragments.append(proof[start:match.start()])
            depth += 1
        elif token == '*)':
            if not depth:
                raise ValueError('unexpected end of comment')
            depth -= 1
            if not depth:
                fragments.append(' ')
                start = match.end()
        elif depth:
            continue
        elif token == '"':
            raise ValueError('unterminated string')
        elif token == '.':
            fragments.append(proof[start:match.start()])
            steps.append(_step(''.join(fragments), True))
            fragments.clear()
            start = match.end()
        elif not token.startswith('"') and blocked.intersection(token.split('.')):
            raise ValueError(f'{token} is not available in independent proofs')
    if depth:
        raise ValueError('unterminated comment')
    fragments.append(proof[start:])
    steps.append(_step(''.join(fragments), False))
    return '\n'.join(steps)
