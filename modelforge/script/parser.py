"""MFScript parser: token stream -> statement/expression AST.

Statements are plain dicts (compact, easy to lint and to serialize for
debugging).  Every statement and call node carries a ``line`` for error
reporting.

Statement shapes::

    {'type': 'scene',   'name': str, 'line': int}
    {'type': 'let',     'name': str, 'expr': expr, 'line': int}
    {'type': 'verb',    'verb': str, 'as': str|None, 'on': str|None,
     'pos': expr|None,  'params': {k: expr, ...}, 'line': int}
    {'type': 'repeat',  'count': expr, 'var': str, 'body': [stmts], 'line': int}
    {'type': 'for',     'var': str, 'start': expr, 'stop': expr,
     'step': expr|None, 'body': [stmts], 'line': int}
    {'type': 'if',      'cond': expr, 'body': [stmts],
     'orelse': [stmts]|None, 'line': int}
    {'type': 'fn',      'name': str, 'params': [str], 'body': [stmts],
     'line': int}
    {'type': 'call',    'name': str, 'args': [expr],
     'kwargs': {k: expr}, 'line': int}
    {'type': 'return',  'expr': expr|None, 'line': int}
    {'type': 'print',   'expr': expr, 'line': int}

Expression shapes (key ``k``):: num, str, name, tuple, list, bin, cmp,
bool, not, neg, call.  ``call`` is only valid for builtin functions.
"""

from .lexer import (KEYWORDS, MFScriptSyntaxError, tokenize)

__all__ = ['parse', 'parse_expression']

_VERBS = frozenset((
    'box', 'sphere', 'icosphere', 'cylinder', 'cone', 'torus', 'plane',
    'grid', 'circle', 'lathe', 'sweep', 'tube', 'loft', 'merge', 'move',
    'rotate', 'resize', 'paint', 'material', 'subdiv', 'smooth',
    'solidify', 'mirror', 'array', 'displace', 'extrude', 'inset',
    'bevel', 'light', 'camera', 'terrain', 'scatter', 'render', 'export',
    'bend', 'twist', 'taper', 'stretch', 'bulge', 'wave', 'spherify',
    'shear',
))

_CMP_OPS = ('==', '!=', '>=', '<=', '<', '>')


class _Parser(object):
    def __init__(self, tokens):
        self.tokens = tokens
        self.pos = 0

    # -- token helpers -------------------------------------------------
    def peek(self, offset=0):
        index = min(self.pos + offset, len(self.tokens) - 1)
        return self.tokens[index]

    def next(self):
        token = self.tokens[self.pos]
        if token.kind != 'EOF':
            self.pos += 1
        return token

    def expect(self, kind, value=None):
        token = self.next()
        if token.kind != kind or (value is not None
                                  and token.value != value):
            wanted = value if value is not None else kind
            raise MFScriptSyntaxError(
                'expected %r, found %r' % (wanted, token.value), token.line)
        return token

    def accept(self, kind, value=None):
        token = self.peek()
        if token.kind == kind and (value is None or token.value == value):
            return self.next()
        return None

    # -- statements ----------------------------------------------------
    def parse_program(self):
        statements = []
        while self.peek().kind != 'EOF':
            statements.extend(self.parse_statement())
        return statements

    def parse_statement(self):
        """Parse one simple statement or a whole block construct."""
        token = self.peek()
        if token.kind == 'NEWLINE':
            self.next()
            return []
        if token.kind == 'KEYWORD':
            if token.value in ('scene', 'let', 'set'):
                return [self.parse_scene_or_let()]
            if token.value == 'repeat':
                return [self.parse_repeat()]
            if token.value == 'for':
                return [self.parse_for()]
            if token.value == 'if':
                return [self.parse_if()]
            if token.value == 'fn':
                return [self.parse_fn()]
            if token.value == 'call':
                return [self.parse_call()]
            if token.value == 'return':
                return [self.parse_return()]
            if token.value == 'print':
                return [self.parse_print()]
            raise MFScriptSyntaxError(
                'unexpected keyword %r' % token.value, token.line)
        if token.kind == 'NAME' and token.value in _VERBS:
            return [self.parse_verb()]
        raise MFScriptSyntaxError(
            'unknown statement starting with %r (see docs/MFSCRIPT.md for '
            'the verb list)' % (token.value,), token.line)

    def parse_scene_or_let(self):
        token = self.next()
        line = token.line
        if token.value == 'scene':
            name = self.expect('STRING')
            self._end_line()
            return {'type': 'scene', 'name': name.value, 'line': line}
        name = self.expect('NAME')
        self.expect('OP', '=')
        expr = self.parse_expression()
        self._end_line()
        return {'type': 'let', 'name': name.value, 'expr': expr,
                'line': line}

    def _end_line(self):
        token = self.peek()
        if token.kind == 'NEWLINE':
            self.next()
            return
        if token.kind == 'EOF':
            return
        raise MFScriptSyntaxError(
            'unexpected %r at end of statement' % (token.value,), token.line)

    def _parse_block(self, opener_line):
        """Parse an indented block after ':' NEWLINE."""
        colon = self.expect('OP', ':')
        self.expect('NEWLINE')
        indent = self.peek()
        if indent.kind != 'INDENT':
            raise MFScriptSyntaxError(
                'expected an indented block', opener_line)
        self.next()
        body = []
        while True:
            token = self.peek()
            if token.kind == 'DEDENT':
                self.next()
                break
            if token.kind == 'EOF':
                break
            body.extend(self.parse_statement())
        return body

    def parse_repeat(self):
        token = self.next()          # 'repeat'
        count = self.parse_expression()
        var = None
        if self.accept('KEYWORD', 'as'):
            var = self.expect('NAME').value
        body = self._parse_block(token.line)
        return {'type': 'repeat', 'count': count, 'var': var,
                'body': body, 'line': token.line}

    def parse_for(self):
        token = self.next()          # 'for'
        var = self.expect('NAME').value
        self.expect('KEYWORD', 'in')
        self.expect('KEYWORD', 'range')
        self.expect('OP', '(')
        start = self.parse_expression()
        stop = None
        step = None
        if self.accept('OP', ','):
            stop = self.parse_expression()
            if self.accept('OP', ','):
                step = self.parse_expression()
        self.expect('OP', ')')
        body = self._parse_block(token.line)
        return {'type': 'for', 'var': var, 'start': start,
                'stop': stop if stop is not None else start, 'step': step,
                'body': body, 'line': token.line}

    def parse_if(self):
        token = self.next()          # 'if'
        cond = self.parse_expression()
        body = self._parse_block(token.line)
        orelse = None
        save = self.pos
        token_else = self.accept('KEYWORD', 'else')
        if token_else is not None:
            try:
                orelse = self._parse_block(token_else.line)
            except MFScriptSyntaxError:
                self.pos = save
                raise
        return {'type': 'if', 'cond': cond, 'body': body,
                'orelse': orelse, 'line': token.line}

    def parse_fn(self):
        token = self.next()          # 'fn'
        name = self.expect('NAME').value
        self.expect('OP', '(')
        params = []
        while True:
            parameter = self.accept('NAME')
            if parameter is None:
                break
            params.append(parameter.value)
            if not self.accept('OP', ','):
                break
        self.expect('OP', ')')
        body = self._parse_block(token.line)
        return {'type': 'fn', 'name': name, 'params': params,
                'body': body, 'line': token.line}

    def parse_call(self):
        token = self.next()          # 'call'
        name = self.expect('NAME').value
        self.expect('OP', '(')
        args, kwargs = self._parse_arg_list()
        self._end_line()
        return {'type': 'call', 'name': name, 'args': args,
                'kwargs': kwargs, 'line': token.line}

    def _parse_arg_list(self):
        args = []
        kwargs = {}
        while True:
            token = self.peek()
            if token.kind == 'OP' and token.value == ')':
                self.next()
                break
            if token.kind == 'NAME' and self.peek(1).kind == 'OP' \
                    and self.peek(1).value == '=':
                self.next()
                self.next()
                kwargs[token.value] = self.parse_expression()
            else:
                args.append(self.parse_expression())
            if self.accept('OP', ','):
                continue
            closing = self.expect('OP', ')')
            break
        return args, kwargs

    def parse_return(self):
        token = self.next()
        expr = None
        if self.peek().kind not in ('NEWLINE', 'EOF'):
            expr = self.parse_expression()
        self._end_line()
        return {'type': 'return', 'expr': expr, 'line': token.line}

    def parse_print(self):
        token = self.next()
        if self.peek().kind in ('NEWLINE', 'EOF'):
            expr = {'k': 'str', 'v': ''}
        else:
            expr = self.parse_expression()
        self._end_line()
        return {'type': 'print', 'expr': expr, 'line': token.line}

    def parse_verb(self):
        token = self.next()          # verb NAME
        verb = token.value
        line = token.line
        as_name = None
        on_name = None
        positional = None
        # clauses may combine, in any order:  verb as "N" on "T" "path"
        for _ in range(3):
            if self.accept('KEYWORD', 'as'):
                as_name = self.expect('STRING').value
            elif self.accept('KEYWORD', 'on'):
                on_name = self.expect('STRING').value
            elif positional is None and self.peek().kind == 'STRING':
                positional = self.next().value
            else:
                break
        params = {}
        while True:
            token = self.peek()
            if token.kind in ('NEWLINE', 'EOF'):
                if token.kind == 'NEWLINE':
                    self.next()
                break
            if token.kind == 'NAME':
                self.next()
                self.expect('OP', '=')
                params[token.value] = self.parse_expression()
            else:
                raise MFScriptSyntaxError(
                    'expected a name=value parameter, found %r'
                    % (token.value,), token.line)
        return {'type': 'verb', 'verb': verb, 'as': as_name, 'on': on_name,
                'pos': positional, 'params': params, 'line': line}

    # -- expressions ----------------------------------------------------
    def parse_expression(self):
        return self._parse_or()

    def _parse_or(self):
        left = self._parse_and()
        while self.accept('KEYWORD', 'or'):
            right = self._parse_and()
            left = {'k': 'bool', 'op': 'or', 'a': left, 'b': right}
        return left

    def _parse_and(self):
        left = self._parse_not()
        while self.accept('KEYWORD', 'and'):
            right = self._parse_not()
            left = {'k': 'bool', 'op': 'and', 'a': left, 'b': right}
        return left

    def _parse_not(self):
        if self.accept('KEYWORD', 'not'):
            return {'k': 'not', 'a': self._parse_not()}
        return self._parse_comparison()

    def _parse_comparison(self):
        left = self._parse_additive()
        token = self.peek()
        if token.kind == 'OP' and token.value in _CMP_OPS:
            self.next()
            right = self._parse_additive()
            return {'k': 'cmp', 'op': token.value, 'a': left, 'b': right}
        return left

    def _parse_additive(self):
        left = self._parse_multiplicative()
        while True:
            token = self.peek()
            if token.kind == 'OP' and token.value in ('+', '-'):
                self.next()
                right = self._parse_multiplicative()
                left = {'k': 'bin', 'op': token.value, 'a': left,
                        'b': right}
            else:
                break
        return left

    def _parse_multiplicative(self):
        left = self._parse_unary()
        while True:
            token = self.peek()
            if token.kind == 'OP' and token.value in ('*', '/'):
                self.next()
                right = self._parse_unary()
                left = {'k': 'bin', 'op': token.value, 'a': left,
                        'b': right}
            else:
                break
        return left

    def _parse_unary(self):
        token = self.peek()
        if token.kind == 'OP' and token.value == '-':
            self.next()
            return {'k': 'neg', 'a': self._parse_unary()}
        if token.kind == 'OP' and token.value == '+':
            self.next()
            return self._parse_unary()
        return self._parse_atom()

    def _parse_atom(self):
        token = self.next()
        if token.kind == 'NUMBER':
            return {'k': 'num', 'v': token.value}
        if token.kind == 'STRING':
            return {'k': 'str', 'v': token.value}
        if token.kind == 'KEYWORD' and token.value in ('True', 'False',
                                                       'None'):
            return {'k': 'const',
                    'v': {'True': True, 'False': False,
                          'None': None}[token.value]}
        if token.kind == 'NAME':
            name = token.value
            if name == 'range':
                raise MFScriptSyntaxError(
                    'range() is only valid after "for ... in"', token.line)
            if self.peek().kind == 'OP' and self.peek().value == '(':
                self.next()
                args, kwargs = self._parse_arg_list()
                if kwargs:
                    raise MFScriptSyntaxError(
                        'function calls take positional arguments only',
                        token.line)
                return {'k': 'call', 'name': name, 'args': args,
                        'line': token.line}
            return {'k': 'name', 'v': name}
        if token.kind == 'OP' and token.value == '(':
            items = []
            if not (self.peek().kind == 'OP' and self.peek().value == ')'):
                items.append(self.parse_expression())
                while self.accept('OP', ','):
                    if self.peek().kind == 'OP' and self.peek().value == ')':
                        break
                    items.append(self.parse_expression())
            self.expect('OP', ')')
            if not items:
                return {'k': 'tuple', 'items': []}
            if len(items) == 1:
                return items[0]
            return {'k': 'tuple', 'items': items}
        if token.kind == 'OP' and token.value == '[':
            items = []
            if not (self.peek().kind == 'OP' and self.peek().value == ']'):
                items.append(self.parse_expression())
                while self.accept('OP', ','):
                    if self.peek().kind == 'OP' and self.peek().value == ']':
                        break
                    items.append(self.parse_expression())
            self.expect('OP', ']')
            return {'k': 'list', 'items': items}
        raise MFScriptSyntaxError(
            'unexpected %r in expression' % (token.value,), token.line)


def parse(source):
    """Parse MFScript *source* into the statement AST (a list of dicts)."""
    tokens = tokenize(source)
    parser = _Parser(tokens)
    return parser.parse_program()


def parse_expression_source(text):
    """Parse a standalone expression string (used for ``{...}`` slots)."""
    tokens = tokenize(text)
    parser = _Parser(tokens)
    expr = parser.parse_expression()
    if parser.peek().kind not in ('NEWLINE', 'EOF'):
        raise MFScriptSyntaxError('trailing tokens after expression',
                                  parser.peek().line)
    return expr


assert not (set(_VERBS) & KEYWORDS), 'verbs must not collide with keywords'
