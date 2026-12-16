"""Allowlisted Gallina term syntax for agent workspaces.

Agent text is parsed into a small AST and reprinted with fully qualified names
and full parenthesization. Raw agent text never reaches Rocq, so no vernacular,
tactic, notation, attribute or path can be smuggled in.
"""

from dataclasses import dataclass
import re

MAX_TEXT = 65536
MAX_TOKENS = 20000
MAX_DEPTH = 128  # parser and printer recursion; well inside Python's frame limit
MAX_STRING = 256
MAX_NUMBER = 24
NAME = re.compile(r'[a-z][A-Za-z0-9_]{0,63}')
PRELUDE_MODULE = 'WorkspacePrelude'

# Surface name, qualified Rocq path, kind, implicit type parameters, signature.
_SPADA = 'SpatialCSL.SpadaIR.Spada.'
_DT = 'Corelib.Init.Datatypes.'
_NAT = 'Stdlib.Arith.PeanoNat.Nat.'
_ZZ = 'Stdlib.ZArith.BinInt.Z.'
_LIST = 'Stdlib.Lists.List.'
_LDEF = 'Corelib.Lists.ListDef.'
_STR = 'Stdlib.Strings.String.'

TYPES = {  # surface -> (path, arity)
    'nat': (_DT + 'nat', 0), 'Z': ('Corelib.Numbers.BinNums.Z', 0),
    'bool': (_DT + 'bool', 0), 'string': (_STR + 'string', 0), 'unit': (_DT + 'unit', 0),
    'list': (_DT + 'list', 1), 'option': (_DT + 'option', 1),
}
for _name in ('scalar identifier unary binary literal expression dtype typed_id subgrid '
              'field channel hops routing stream_source stream_decl completion statement '
              'block argument kernel').split():
    TYPES[_name] = (_SPADA + _name, 0)


@dataclass(frozen=True)
class Global:
    surface: str
    path: str
    constructor: bool
    params: str
    signature: str
    group: str


def _table():
    rows = []

    def add(group, constructor, prefix, params, spec, alias=None, bare=True):
        for line in spec.strip().splitlines():
            names, signature = line.split(' : ', 1)
            for name in names.split():
                if bare:
                    rows.append(Global(name, prefix + name, constructor, params, signature.strip(), group))
                if alias:
                    rows.append(Global(alias + name, prefix + name, constructor, params,
                                       signature.strip(), group))

    core = 'Core datatypes'
    add(core, True, _DT, '', '''
O : nat
S : nat -> nat
true false : bool
tt : unit''')
    add(core, True, _DT, 'A', '''
nil : list A
cons : A -> list A -> list A
None : option A
Some : A -> option A''')
    add(core, True, _DT, 'A B', 'pair : A -> B -> A * B')
    add(core, False, _DT, 'A B', '''
fst : A * B -> A
snd : A * B -> B
option_map : (A -> B) -> option A -> option B''')
    add(core, False, _DT, '', '''
negb : bool -> bool
andb orb xorb : bool -> bool -> bool''')
    lists = 'Lists (also as List.<name>)'
    add(lists, False, _LDEF, 'A B', 'map : (A -> B) -> list A -> list B', 'List.')
    add(lists, False, _LIST, 'A B', '''
flat_map : (A -> list B) -> list A -> list B
fold_left : (A -> B -> A) -> list B -> A -> A
combine : list A -> list B -> list (A * B)
list_prod : list A -> list B -> list (A * B)''', 'List.')
    add(lists, False, _LIST, 'A B', 'fold_right : (B -> A -> A) -> A -> list B -> A', 'List.')
    add(lists, False, _LDEF, '', 'seq : nat -> nat -> list nat', 'List.')
    add(lists, False, _LDEF, 'A', '''
nth : nat -> list A -> A -> A
repeat : A -> nat -> list A
firstn skipn : nat -> list A -> list A''', 'List.')
    add(lists, False, _DT, 'A', '''
app : list A -> list A -> list A
length : list A -> nat''', 'List.')
    add(lists, False, _LIST, 'A', '''
nth_error : list A -> nat -> option A
rev : list A -> list A
concat : list (list A) -> list A
filter : (A -> bool) -> list A -> list A
existsb forallb : (A -> bool) -> list A -> bool
hd : A -> list A -> A
last : list A -> A -> A
tl : list A -> list A''', 'List.')
    add('Natural numbers', False, _NAT, '', '''
Nat.add Nat.sub Nat.mul Nat.div Nat.modulo Nat.min Nat.max Nat.pow : nat -> nat -> nat
Nat.eqb Nat.ltb Nat.leb : nat -> nat -> bool
Nat.pred : nat -> nat
Nat.even Nat.odd : nat -> bool'''.replace('Nat.', ''), 'Nat.', bare=False)
    add('Integers', False, _ZZ, '', '''
add sub mul div modulo min max pow : Z -> Z -> Z
eqb ltb leb : Z -> Z -> bool
opp abs : Z -> Z
of_nat : nat -> Z
to_nat : Z -> nat''', 'Z.', bare=False)
    add('Strings', False, _STR, '', '''
append : string -> string -> string
eqb : string -> string -> bool
length : string -> nat''', 'String.', bare=False)
    add('Strings', False, PRELUDE_MODULE + '.', '', '''
string_of_nat : nat -> string
string_of_Z : Z -> string''')

    spada = 'SpaDA IR (also as Spada.<name>)'
    add(spada, True, _SPADA, '', '''
I8 I16 I32 U8 U16 U32 F16 F32 F64 Bool : scalar
Id : string -> nat -> identifier
Positive Negative LogicalNot BitNot : unary
Plus Minus Times Divide Modulo Equal NotEqual Less LessEqual Greater GreaterEqual ShiftLeft ShiftRight BitAnd BitOr BitXor LogicalAnd LogicalOr Power : binary
Integer FloatBits : Z -> literal
BooleanValue : bool -> literal
EVar : identifier -> expression
Constant : scalar -> literal -> expression
EParam : string -> option Z -> expression
Unary : unary -> expression -> expression
Binary : expression -> binary -> expression -> expression
Select FusedMultiplyAdd : expression -> expression -> expression -> expression
Slice : identifier -> list expression -> expression
Range : expression -> option expression -> option expression -> expression
Scalar : scalar -> dtype
Stream : scalar -> option expression -> dtype
Array : dtype -> list expression -> dtype
Typed : dtype -> identifier -> typed_id
Grid : expression -> expression -> subgrid
Field : dtype -> identifier -> bool -> field
AutoChannel : channel
Channel : expression -> channel
AutoHops : hops
Hops : list (Z * Z) -> hops
Route : hops -> channel -> routing
Relative Multicast : expression -> expression -> routing -> stream_source
ExternalInput ExternalOutput : routing -> stream_source
StreamDecl : dtype -> identifier -> stream_source -> stream_decl
Assign : expression -> expression -> statement
Send Receive : expression -> expression -> completion -> statement
Close : expression -> completion -> statement
Foreach : list typed_id -> list expression -> typed_id -> expression -> list statement -> completion -> statement
Map : list typed_id -> list expression -> list statement -> completion -> statement
For : list typed_id -> list expression -> list statement -> statement
Async : list statement -> completion -> statement
Await : identifier -> statement
AwaitAll : statement
Place : list typed_id -> subgrid -> list field -> block
Dataflow : list typed_id -> subgrid -> list stream_decl -> block
Compute : list typed_id -> subgrid -> list statement -> block
Phase : list block -> block
MetaFor : list typed_id -> list expression -> list block -> block
Argument : dtype -> identifier -> bool -> bool -> bool -> argument
Kernel : string -> list (string * option Z) -> list argument -> list block -> kernel''', 'Spada.')
    add(spada, False, _SPADA, '', '''
named : string -> identifier
name : identifier -> string
version : identifier -> nat
int : Z -> expression
var : string -> expression
interval : Z -> Z -> expression
coord : string -> typed_id
typ : typed_id -> dtype
ident : typed_id -> identifier
rectangle : Z -> Z -> subgrid
xrange yrange : subgrid -> expression
field_type : field -> dtype
field_id : field -> identifier
external : field -> bool
auto_route : routing
route_hops : routing -> hops
route_channel : routing -> channel
stream_type : stream_decl -> dtype
stream_id : stream_decl -> identifier
source : stream_decl -> stream_source
argument_type : argument -> dtype
argument_id : argument -> identifier
readonly writeonly compiletime : argument -> bool
kernel_name : kernel -> string
parameters : kernel -> list (string * option Z)
arguments : kernel -> list argument
blocks : kernel -> list block''', 'Spada.')
    return rows


GLOBALS = _table()
TERMS = {g.surface: g for g in GLOBALS}
for _name, (_path, _arity) in list(TYPES.items()):
    if _path.startswith(_SPADA):
        TYPES['Spada.' + _name] = (_path, _arity)
CONSTRUCTORS = {g.surface for g in GLOBALS if g.constructor}
KEYWORDS = {'fun', 'let', 'in', 'if', 'then', 'else', 'match', 'with', 'end', 'fix', 'struct', 'mod'}
FORBIDDEN = {'as', 'at', 'cofix', 'exists', 'exists2', 'for', 'forall', 'IF', 'return', 'using',
             'where', 'Type', 'Prop', 'Set', 'SProp', 'Definition', 'Fixpoint', 'Eval', 'ltac',
             'is', 'Theorem', 'Lemma', 'Axiom', 'Parameter', 'Require', 'Import'}
RESERVED = KEYWORDS | FORBIDDEN | set(TERMS) | set(TYPES)
SCOPES = {'nat', 'Z', 'list', 'string', 'bool'}

PRELUDE = f'''From Stdlib Require Import ZArith List String Bool Arith DecimalString.
From SpatialCSL Require Import SpadaIR.
Import ListNotations.
Open Scope string_scope.
Open Scope nat_scope.
Open Scope list_scope.
Module {PRELUDE_MODULE}.
Definition string_of_nat (n : nat) : string := NilZero.string_of_uint (Nat.to_uint n).
Definition string_of_Z (z : Z) : string := NilZero.string_of_int (Z.to_int z).
End {PRELUDE_MODULE}.
'''


_SYMBOLS = sorted([':=', '=>', '->', '::', '++', '=?', '<=?', '<?', '&&', '||', '(', ')', '[',
                   ']', ';', ',', ':', '|', "'", '+', '-', '*', '/', '%', '{', '}'],
                  key=len, reverse=True)
_IDENT = re.compile(r"[A-Za-z_][A-Za-z0-9_']*(?:\.[A-Za-z_][A-Za-z0-9_']*)*")
_NUMBER = re.compile(r'0x[0-9a-fA-F]+|[0-9]+')


@dataclass(frozen=True)
class Token:
    kind: str  # ident, number, string, symbol, keyword, eof
    text: str
    line: int
    column: int


def tokenize(text: str) -> list[Token]:
    if len(text) > MAX_TEXT:
        raise ValueError(f'text exceeds {MAX_TEXT} characters')
    tokens, i, line, start = [], 0, 1, 0

    def fail(message):
        raise ValueError(f'line {line}, column {i - start + 1}: {message}')

    while i < len(text):
        if len(tokens) > MAX_TOKENS:
            fail('too many tokens')
        c = text[i]
        if c == '\n':
            i, line, start = i + 1, line + 1, i + 1
            continue
        if c in ' \t\r':
            i += 1
            continue
        if text.startswith('(*', i):
            depth, i = 1, i + 2
            while depth:
                if i >= len(text):
                    fail('unterminated comment')
                if text.startswith('(*', i):
                    depth, i = depth + 1, i + 2
                elif text.startswith('*)', i):
                    depth, i = depth - 1, i + 2
                else:
                    if text[i] == '\n':
                        line, start = line + 1, i + 1
                    i += 1
            continue
        column = i - start + 1
        if c == '"':
            j, value = i + 1, []
            while True:
                if j >= len(text):
                    fail('unterminated string')
                if text[j] == '"':
                    if text.startswith('""', j):
                        value.append('"')
                        j += 2
                        continue
                    break
                if not ' ' <= text[j] <= '~':
                    fail('string literals may contain printable ASCII only')
                value.append(text[j])
                j += 1
            if len(value) > MAX_STRING:
                fail(f'string literal longer than {MAX_STRING} characters')
            tokens.append(Token('string', ''.join(value), line, column))
            i = j + 1
            continue
        if m := _NUMBER.match(text, i):
            if len(m.group()) > MAX_NUMBER:
                fail('numeral too long')
            if (end := m.end()) < len(text) and (text[end].isalnum() or text[end] in "_'."):
                fail('malformed numeral')
            tokens.append(Token('number', m.group(), line, column))
            i = m.end()
            continue
        if m := _IDENT.match(text, i):
            word = m.group()
            if m.end() < len(text) and text[m.end()] == '.':
                fail(f"unexpected '.' after {word!r}")
            kind = 'keyword' if word in KEYWORDS else 'ident'
            if word in FORBIDDEN:
                fail(f'{word!r} is not part of the workspace syntax')
            tokens.append(Token(kind, word, line, column))
            i = m.end()
            continue
        for symbol in _SYMBOLS:
            if text.startswith(symbol, i):
                tokens.append(Token('symbol', symbol, line, column))
                i += len(symbol)
                break
        else:
            fail(f'unexpected character {c!r}')
    if len(tokens) > MAX_TOKENS:
        fail('too many tokens')
    tokens.append(Token('eof', '', line, i - start + 1))
    return tokens


# AST nodes are tuples: (tag, ...). Terms are printed fully parenthesized with
# qualified global paths, so Rocq's precedence and name resolution cannot
# disagree with this parser.
class Parser:
    def __init__(self, text: str, definitions: frozenset[str], self_name: str | None = None):
        self.tokens = tokenize(text)
        self.position = 0
        self.definitions = definitions
        self.self_name = self_name
        self.references: set[str] = set()
        self.depth = 0

    # -- token helpers
    @property
    def token(self) -> Token:
        return self.tokens[self.position]

    def fail(self, message: str, token: Token | None = None):
        token = token or self.token
        raise ValueError(f'line {token.line}, column {token.column}: {message}')

    def at(self, *texts: str) -> bool:
        token = self.token
        return token.kind in ('symbol', 'keyword') and token.text in texts

    def take(self, text: str) -> Token:
        if not self.at(text):
            found = self.token.text or 'end of input'
            self.fail(f'expected {text!r}, found {found!r}')
        token = self.token
        self.position += 1
        return token

    def accept(self, text: str) -> bool:
        if self.at(text):
            self.position += 1
            return True
        return False

    def nest(self):
        self.depth += 1
        if self.depth > MAX_DEPTH:
            self.fail('term nested too deeply')

    def finish(self):
        if self.token.kind != 'eof':
            self.fail(f'unexpected {self.token.text!r}')

    # -- names
    def binder_name(self) -> str:
        token = self.token
        if token.kind != 'ident':
            self.fail('expected a variable name')
        if token.text == '_':
            self.position += 1
            return '_'
        if not re.fullmatch(r"[a-z_][A-Za-z0-9_']{0,63}", token.text) or token.text in CONSTRUCTORS:
            self.fail(f'{token.text!r} cannot be a variable name (use a lowercase name that is not a constructor)')
        self.position += 1
        return token.text

    # -- types
    def type_(self):
        self.nest()
        left = self.type_product()
        if self.accept('->'):
            left = ('arrow', left, self.type_())
        self.depth -= 1
        return left

    def type_product(self):
        depth = self.depth
        left = self.type_application()
        while self.accept('*'):
            self.nest()
            left = ('prod', left, self.type_application())
        self.depth = depth
        return left

    def type_application(self):
        token = self.token
        if token.kind == 'ident' and token.text in TYPES and TYPES[token.text][1] == 1:
            self.position += 1
            return ('tapp', TYPES[token.text][0], self.type_atom())
        return self.type_atom()

    def type_atom(self):
        token = self.token
        if self.accept('('):
            inner = self.type_()
            self.take(')')
            return inner
        if token.kind == 'ident' and token.text in TYPES:
            path, arity = TYPES[token.text]
            if arity:
                self.fail(f'type {token.text!r} needs an argument')
            self.position += 1
            return ('tname', path)
        self.fail(f'unknown type {token.text!r}' if token.text else 'expected a type')

    # -- terms
    def term(self, scope: frozenset[str]):
        self.nest()
        token = self.token
        if self.accept('fun'):
            binders, scope2 = self.binders(scope, ('=>',))
            if not binders:
                self.fail('fun needs at least one binder', token)
            self.take('=>')
            result = ('fun', binders, self.term(scope2))
        elif self.accept('let'):
            result = self.let(scope)
        elif self.accept('if'):
            condition = self.term(scope)
            self.take('then')
            yes = self.term(scope)
            self.take('else')
            result = ('if', condition, yes, self.term(scope))
        elif self.accept('fix'):
            result = self.fix(scope)
        else:
            result = self.comparison(scope)
        self.depth -= 1
        return result

    def binders(self, scope, stop):
        """Binders up to (not including) a token in ``stop``. Returns new scope."""
        binders, names = [], set()

        def bind(name):
            if name != '_':
                if name in names:
                    self.fail(f'variable {name!r} bound twice')
                names.add(name)

        while not self.at(*stop) and not self.at(':'):
            if self.accept("'"):
                pattern, bound = self.quoted_pattern()
                for name in bound:
                    bind(name)
                binders.append(('pattern', pattern))
            elif self.accept('('):
                group = [self.binder_name()]
                while not self.at(':'):
                    group.append(self.binder_name())
                self.take(':')
                annotation = self.type_()
                self.take(')')
                for name in group:
                    bind(name)
                    binders.append(('name', name, annotation))
            else:
                name = self.binder_name()
                bind(name)
                binders.append(('name', name, None))
        if self.at(':') and binders and ':' not in stop:
            # fun x y : T => e
            self.take(':')
            annotation = self.type_()
            if any(b[0] != 'name' or b[2] is not None for b in binders):
                self.fail('a trailing type annotation applies to plain names only')
            binders = [('name', b[1], annotation) for b in binders]
        return binders, scope | names

    def quoted_pattern(self):
        if not self.at('('):
            self.fail("expected '(' after quote")
        pattern, bound = self.pattern_atom()
        return pattern, bound

    def let(self, scope):
        if self.accept("'"):
            pattern, bound = self.quoted_pattern()
            self.take(':=')
            value = self.term(scope)
            self.take('in')
            return ('letpattern', pattern, value, self.term(scope | bound))
        name = self.binder_name()
        binders, inner = self.binders(scope, (':=', ':'))
        annotation = None
        if self.accept(':'):
            annotation = self.type_()
        self.take(':=')
        value = self.term(inner)
        self.take('in')
        return ('let', name, binders, annotation, value, self.term(scope | {name}))

    def fix(self, scope):
        name = self.binder_name()
        if name == '_':
            self.fail('fix needs a name')
        binders, inner = self.binders(scope | {name}, (':=', ':', '{'))
        if not binders or any(b[0] != 'name' for b in binders):
            self.fail('fix needs named binders')
        struct = None
        if self.accept('{'):
            self.take('struct')
            struct = self.binder_name()
            if struct not in {b[1] for b in binders}:
                self.fail(f'struct argument {struct!r} is not a binder')
            self.take('}')
        annotation = None
        if self.accept(':'):
            annotation = self.type_()
        self.take(':=')
        return ('fix', name, binders, struct, annotation, self.term(inner))

    _COMPARE = ('=?', '<?', '<=?')

    def comparison(self, scope):
        left = self.cons(scope)
        if self.at(*self._COMPARE):
            op = self.take(self.token.text).text
            left = ('binop', op, left, self.cons(scope))
            if self.at(*self._COMPARE):
                self.fail('comparisons do not associate; add parentheses')
        return left

    def cons(self, scope):
        left = self.additive(scope)
        if self.at('::', '++'):
            op = self.take(self.token.text).text
            self.nest()
            left = ('binop', op, left, self.cons(scope))
            self.depth -= 1
        return left

    def additive(self, scope):
        return self.left_chain(scope, self.multiplicative, ('+', '-', '||'))

    def multiplicative(self, scope):
        return self.left_chain(scope, self.unary, ('*', '/', 'mod', '&&'))

    def left_chain(self, scope, operand, operators):
        # Each operator deepens the (left-nested) tree, so it counts toward MAX_DEPTH.
        depth = self.depth
        left = operand(scope)
        while self.at(*operators):
            op = self.take(self.token.text).text
            self.nest()
            left = ('binop', op, left, operand(scope))
        self.depth = depth
        return left

    def unary(self, scope):
        if self.accept('-'):
            self.nest()
            result = ('neg', self.unary(scope))
            self.depth -= 1
            return result
        return self.application(scope)

    def application(self, scope):
        head = self.atom(scope)
        arguments = []
        while self.starts_atom():
            arguments.append(self.atom(scope))
        return ('app', head, arguments) if arguments else head

    def starts_atom(self) -> bool:
        token = self.token
        return token.kind in ('ident', 'number', 'string') or self.at('(', '[', 'match')

    def atom(self, scope):
        self.nest()
        token = self.token
        if token.kind == 'ident':
            self.position += 1
            result = self.reference(token, scope)
        elif token.kind == 'number':
            self.position += 1
            result = ('number', token.text)
        elif token.kind == 'string':
            self.position += 1
            result = ('string', token.text)
        elif self.accept('('):
            first = self.term(scope)
            if self.accept(':'):
                result = ('cast', first, self.type_())
            elif self.at(','):
                items = [first]
                while self.accept(','):
                    items.append(self.term(scope))
                result = ('tuple', items)
            else:
                result = first
            self.take(')')
        elif self.accept('['):
            items = []
            if not self.at(']'):
                items.append(self.term(scope))
                while self.accept(';'):
                    items.append(self.term(scope))
            self.take(']')
            result = ('list', items)
        elif self.accept('match'):
            result = self.match(scope)
        else:
            self.fail(f'unexpected {token.text!r}' if token.text else 'unexpected end of input')
        if self.accept('%'):
            key = self.token
            if key.kind != 'ident' or key.text not in SCOPES:
                self.fail(f'scope must be one of {", ".join(sorted(SCOPES))}')
            self.position += 1
            result = ('scope', result, key.text)
        self.depth -= 1
        return result

    def reference(self, token: Token, scope):
        name = token.text
        if name == '_':
            self.fail("'_' is only allowed in patterns and binders", token)
        if name in scope:
            return ('local', name)
        if name in self.definitions:
            self.references.add(name)
            return ('definition', name)
        if name in TERMS:
            return ('global', TERMS[name].path)
        if name == self.self_name:
            self.fail(f'{name!r} cannot refer to itself; use a local fix', token)
        self.fail(f'unknown name {name!r} (see the workspace syntax guide)', token)

    def match(self, scope):
        scrutinees = [self.term(scope)]
        while self.accept(','):
            scrutinees.append(self.term(scope))
        self.take('with')
        branches = []
        self.accept('|')
        while not self.at('end'):
            patterns, bound = [], set()
            while True:
                pattern, names = self.pattern()
                if names & bound:
                    self.fail('pattern variable bound twice')
                bound |= names
                patterns.append(pattern)
                if not self.accept(','):
                    break
            if len(patterns) != len(scrutinees):
                self.fail(f'expected {len(scrutinees)} comma-separated patterns')
            self.take('=>')
            branches.append((patterns, self.term(scope | bound)))
            if not self.accept('|'):
                break
        self.take('end')
        if not branches:
            self.fail('match needs at least one branch')
        return ('match', scrutinees, branches)

    # -- patterns: return (pattern, bound names)
    def pattern(self):
        self.nest()
        left, bound = self.pattern_application()
        if self.accept('::'):
            right, more = self.pattern()
            if bound & more:
                self.fail('pattern variable bound twice')
            left, bound = ('pcons', left, right), bound | more
        self.depth -= 1
        return left, bound

    def pattern_application(self):
        token = self.token
        if token.kind == 'ident' and token.text in CONSTRUCTORS:
            self.position += 1
            arguments, bound = [], set()
            while self.token.kind in ('ident', 'number') or self.at('(', '['):
                argument, names = self.pattern_atom()
                if bound & names:
                    self.fail('pattern variable bound twice')
                arguments.append(argument)
                bound |= names
            return ('pconstructor', TERMS[token.text].path, arguments), bound
        return self.pattern_atom()

    def pattern_atom(self):
        self.nest()
        token = self.token
        if token.kind == 'ident':
            if token.text in CONSTRUCTORS:
                self.position += 1
                result = ('pconstructor', TERMS[token.text].path, []), set()
            else:
                name = self.binder_name()
                result = (('wild',), set()) if name == '_' else (('pvar', name), {name})
        elif token.kind == 'number':
            self.position += 1
            result = ('pnumber', token.text), set()
        elif self.accept('('):
            items, bound = [], set()
            while True:
                item, names = self.pattern()
                if bound & names:
                    self.fail('pattern variable bound twice')
                items.append(item)
                bound |= names
                if not self.accept(','):
                    break
            self.take(')')
            result = (items[0] if len(items) == 1 else ('ptuple', items)), bound
        elif self.accept('['):
            items, bound = [], set()
            if not self.at(']'):
                while True:
                    item, names = self.pattern()
                    if bound & names:
                        self.fail('pattern variable bound twice')
                    items.append(item)
                    bound |= names
                    if not self.accept(';'):
                        break
            self.take(']')
            result = ('plist', items), bound
        else:
            self.fail(f'unexpected {token.text!r} in pattern' if token.text else 'expected a pattern')
        self.depth -= 1
        return result


# -- printing (Rocq text from AST only)
def _string(value: str) -> str:
    return '"' + value.replace('"', '""') + '"'


def print_type(node) -> str:
    tag = node[0]
    if tag == 'tname':
        return node[1]
    if tag == 'tapp':
        return f'({node[1]} {print_type(node[2])})'
    if tag == 'prod':
        return f'({print_type(node[1])} * {print_type(node[2])})'
    return f'({print_type(node[1])} -> {print_type(node[2])})'


def _binder(binder) -> str:
    if binder[0] == 'pattern':
        return "'" + _pattern(binder[1], True)
    _, name, annotation = binder
    return f'({name} : {print_type(annotation)})' if annotation else name


def _pattern(node, wrap=False) -> str:
    tag = node[0]
    if tag == 'wild':
        return '_'
    if tag == 'pvar':
        return node[1]
    if tag == 'pnumber':
        return node[1]
    if tag == 'pconstructor':
        text = ' '.join([node[1], *(_pattern(a) for a in node[2])])
        return f'({text})' if node[2] or wrap else text
    if tag == 'ptuple':
        return '(' + ', '.join(_pattern(a) for a in node[1]) + ')'
    if tag == 'plist':
        return '[' + '; '.join(_pattern(a) for a in node[1]) + ']'
    return f'({_pattern(node[1])} :: {_pattern(node[2])})'


def print_term(node) -> str:
    tag = node[0]
    if tag in ('local', 'definition', 'global'):
        return node[1]
    if tag == 'number':
        return node[1]
    if tag == 'string':
        return _string(node[1])
    if tag == 'app':
        return '(' + ' '.join([print_term(node[1]), *map(print_term, node[2])]) + ')'
    if tag == 'binop':
        return f'({print_term(node[2])} {node[1]} {print_term(node[3])})'
    if tag == 'neg':
        return f'(- {print_term(node[1])})'
    if tag == 'scope':
        return f'({print_term(node[1])})%{node[2]}'
    if tag == 'cast':
        return f'({print_term(node[1])} : {print_type(node[2])})'
    if tag == 'tuple':
        return '(' + ', '.join(map(print_term, node[1])) + ')'
    if tag == 'list':
        return '[' + '; '.join(map(print_term, node[1])) + ']'
    if tag == 'fun':
        return '(fun ' + ' '.join(map(_binder, node[1])) + f' => {print_term(node[2])})'
    if tag == 'let':
        _, name, binders, annotation, value, body = node
        head = ' '.join([name, *map(_binder, binders)])
        if annotation:
            head += f' : {print_type(annotation)}'
        return f'(let {head} := {print_term(value)} in {print_term(body)})'
    if tag == 'letpattern':
        return f"(let '{_pattern(node[1], True)} := {print_term(node[2])} in {print_term(node[3])})"
    if tag == 'if':
        return f'(if {print_term(node[1])} then {print_term(node[2])} else {print_term(node[3])})'
    if tag == 'fix':
        _, name, binders, struct, annotation, body = node
        head = ' '.join([name, *map(_binder, binders)])
        if struct:
            head += f' {{struct {struct}}}'
        if annotation:
            head += f' : {print_type(annotation)}'
        return f'(fix {head} := {print_term(body)})'
    if tag == 'match':
        _, scrutinees, branches = node
        arms = ' '.join('| ' + ', '.join(_pattern(p) for p in patterns) + f' => {print_term(rhs)}'
                        for patterns, rhs in branches)
        return '(match ' + ', '.join(map(print_term, scrutinees)) + f' with {arms} end)'
    raise AssertionError(tag)


@dataclass(frozen=True)
class Parsed:
    name: str
    type: str          # agent text, kept for inspection
    body: str
    rocq: str          # one-line Rocq definition generated from the AST
    references: frozenset[str]
    is_kernel: bool


def check_name(name: str) -> None:
    if not isinstance(name, str) or not NAME.fullmatch(name):
        raise ValueError('definition names must match [a-z][A-Za-z0-9_]{0,63}')
    if name in RESERVED or name in ('string_of_nat', 'string_of_Z'):
        raise ValueError(f'{name!r} is reserved by the workspace syntax')


def parse_definition(name: str, type_text: str, body_text: str,
                     definitions: frozenset[str]) -> Parsed:
    """Parse one definition against the names of the other workspace definitions."""
    check_name(name)
    if not isinstance(type_text, str) or not isinstance(body_text, str):
        raise ValueError('type and body must be strings')
    others = definitions - {name}
    try:
        parser = Parser(type_text, others)
        annotation = parser.type_()
        parser.finish()
    except ValueError as error:
        raise ValueError(f'type of {name!r}: {error}') from None
    try:
        parser = Parser(body_text, others, name)
        term = parser.term(frozenset())
        parser.finish()
    except ValueError as error:
        raise ValueError(f'body of {name!r}: {error}') from None
    rocq = f'Definition {name} : {print_type(annotation)} := {print_term(term)}.'
    return Parsed(name, type_text.strip(), body_text.strip(), rocq,
                  frozenset(parser.references), annotation == ('tname', TYPES['kernel'][0]))


def _guide() -> str:
    lines = ['''WORKSPACE GALLINA SYNTAX

A workspace is a set of named, non-recursive Gallina definitions
`name : type := body`. Each edit supplies the type and body text only; there
are no commands, imports, tactics, notations, attributes or proofs. A body may
reference other workspace definitions (no cycles; a definition may not refer to
itself; use a local `fix` for recursion). The root passed to check must have
type `kernel` (Spada.kernel); check returns its Spada.export JSON.

Names: definitions match [a-z][A-Za-z0-9_]{0,63} and must not collide with a
library name below; local variables start with a lowercase letter or `_` and
may not be constructor names.

Types:   T ::= nat | Z | bool | string | unit | list T | option T | T * T | T -> T
             | <SpaDA type> | ( T )
Terms:   e ::= fun BINDERS => e | let x BINDERS [: T] := e in e
             | let '(PAT) := e in e | if e then e else e
             | fix f BINDERS [{struct x}] [: T] := e
             | e e ... (application) | e OP e | - e | ( e ) | ( e : T )
             | ( e , e , ... ) | [] | [ e ; e ; ... ]
             | match e [, e ...] with [|] PATS => e | ... end
             | name | numeral | "string" | ( e )%SCOPE
BINDERS: x | _ | (x y : T) | '(PAT) ; `fun x y : T => e` is also accepted.
PAT:     _ | x | Constructor PAT ... | ( PAT , PAT ... ) | [] | [ PAT ; ... ]
             | PAT :: PAT | decimal numeral (nat)
Numerals: decimal or 0x-hex. They are nat by default, Z where a Z argument is
expected (e.g. `int 3`, `Integer 0x7f800000`) or under `( ... )%Z`.
Strings: printable ASCII, double a quote to escape it ("a""b").
Comments (* ... *) are ignored. Matches must be exhaustive and fix must be
structurally recursive (checked by Rocq).

Operators, loosest first (as in Rocq):
  =? <? <=?   (level 70, nat or Z booleans; use %Z for Z)
  :: ++       (level 60, right; list cons and list append)
  + - ||      (level 50, left)
  * / mod &&  (level 40, left)
  - e         (Z negation, level 35)
Arithmetic follows the current scope: nat by default, Z under ( ... )%Z.
`++` is list append; use String.append or ( ... )%string for strings.
Scopes: %nat %Z %list %string %bool.

Types available (SpaDA types also as Spada.<name>): '''
             + ', '.join(sorted(n for n in TYPES if not n.startswith('Spada.'))) + '.\n']
    seen, group = set(), None
    for entry in GLOBALS:
        if entry.path in seen:
            continue
        seen.add(entry.path)
        if entry.group != group:
            group = entry.group
            lines.append(f'\n{group}:')
        params = f'{{{entry.params}}} ' if entry.params else ''
        kind = ' (constructor)' if entry.constructor else ''
        lines.append(f'  {entry.surface} : {params}{entry.signature}{kind}')
    lines.append('''
Type parameters in braces are implicit and inferred. `completion` is
`option identifier`. A kernel is `Kernel name parameters arguments blocks`.

Example:
  cell : string -> nat -> expression :=
    fun s i => Slice (named s) [int (Z.of_nat i)]
  stores : list statement :=
    map (fun i => Assign (cell "c" i) (Constant F32 (FloatBits 0))) (seq 0 4)
''')
    return '\n'.join(lines)


GUIDE = _guide()
