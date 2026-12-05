"""MFScript lexer: turns .mf source text into a token stream.

MFScript is a line-based language; indentation (4 spaces or 1 tab per
level) opens and closes blocks exactly like Python, so AI models that
already write Python produce valid MFScript naturally.  Comments start
with ``#`` and run to end of line (a ``#`` inside a string literal is
kept).  Strings are single- or double-quoted with no escape sequences —
keep them simple.

Token kinds: NAME, KEYWORD, NUMBER, STRING, OP, NEWLINE, INDENT, DEDENT,
EOF.  Every token carries its 1-based source line for good error
messages.
"""

__all__ = ['Token', 'MFScriptSyntaxError', 'tokenize', 'KEYWORDS']

KEYWORDS = frozenset((
    'scene', 'let', 'set', 'as', 'on', 'repeat', 'for', 'in', 'range',
    'if', 'else', 'fn', 'call', 'return', 'print', 'and', 'or', 'not',
    'True', 'False', 'None',
))

_OPERATORS = ('>=', '<=', '==', '!=', '=', '(', ')', '[', ']', ',', ':',
              '+', '-', '*', '/', '<', '>')


class MFScriptSyntaxError(Exception):
    """Raised for lexing or parsing problems; carries the source line."""

    def __init__(self, message, line=None):
        self.line = line
        if line is not None:
            message = 'line %d: %s' % (line, message)
        super(MFScriptSyntaxError, self).__init__(message)


class Token(object):
    __slots__ = ('kind', 'value', 'line')

    def __init__(self, kind, value, line):
        self.kind = kind      # NAME/KEYWORD/NUMBER/STRING/OP/NEWLINE/...
        self.value = value
        self.line = line

    def __repr__(self):
        return 'Token(%s, %r, line=%d)' % (self.kind, self.value, self.line)


def _split_comment(line_text):
    """Remove a trailing ``#`` comment, ignoring ``#`` inside strings."""
    in_string = None
    for i, ch in enumerate(line_text):
        if in_string is not None:
            if ch == in_string:
                in_string = None
        elif ch in ('"', "'"):
            in_string = ch
        elif ch == '#':
            return line_text[:i]
    return line_text


def _string_token(text, start, line):
    """Read a quoted string starting at *start*; returns (value, end)."""
    quote = text[start]
    end = text.find(quote, start + 1)
    if end < 0:
        raise MFScriptSyntaxError('unterminated string literal', line)
    return text[start + 1:end], end + 1


def tokenize(source):
    """Lex *source* into a list of tokens ending with an EOF token."""
    tokens = []
    indents = [0]
    if isinstance(source, bytes):
        source = source.decode('utf-8')
    text = source.replace('\r\n', '\n').replace('\r', '\n')
    for raw_line_no, raw_line in enumerate(text.split('\n'), start=1):
        line_no = raw_line_no
        line = _split_comment(raw_line)
        stripped = line.strip()
        if not stripped:
            continue
        # indentation (tabs count as 4 spaces)
        expanded = line.replace('\t', '    ')
        indent = len(expanded) - len(expanded.lstrip(' '))
        if indent > indents[-1]:
            indents.append(indent)
            tokens.append(Token('INDENT', indent, line_no))
        else:
            while indent < indents[-1]:
                indents.pop()
                tokens.append(Token('DEDENT', indent, line_no))
            if indent != indents[-1]:
                raise MFScriptSyntaxError(
                    'unindent does not match any outer indentation level',
                    line_no)
        i = 0
        text_line = stripped
        n = len(text_line)
        while i < n:
            ch = text_line[i]
            if ch in ' \t':
                i += 1
                continue
            if ch in ('"', "'"):
                value, i = _string_token(text_line, i, line_no)
                tokens.append(Token('STRING', value, line_no))
                continue
            if ch.isdigit() or (ch == '.' and i + 1 < n
                                and text_line[i + 1].isdigit()):
                j = i
                seen_dot = False
                while j < n and (text_line[j].isdigit()
                                 or (text_line[j] == '.' and not seen_dot)):
                    if text_line[j] == '.':
                        seen_dot = True
                    j += 1
                literal = text_line[i:j]
                try:
                    number = float(literal)
                except ValueError:
                    raise MFScriptSyntaxError(
                        'bad number literal %r' % literal, line_no)
                tokens.append(Token('NUMBER', number, line_no))
                i = j
                continue
            if ch.isalpha() or ch == '_':
                j = i
                while j < n and (text_line[j].isalnum()
                                 or text_line[j] == '_'):
                    j += 1
                word = text_line[i:j]
                kind = 'KEYWORD' if word in KEYWORDS else 'NAME'
                tokens.append(Token(kind, word, line_no))
                i = j
                continue
            for op in _OPERATORS:
                if text_line.startswith(op, i):
                    tokens.append(Token('OP', op, line_no))
                    i += len(op)
                    break
            else:
                raise MFScriptSyntaxError(
                    'unexpected character %r' % ch, line_no)
        tokens.append(Token('NEWLINE', '\n', line_no))
    while indents[-1] > 0:
        indents.pop()
        tokens.append(Token('DEDENT', 0, len(text.split('\n'))))
    tokens.append(Token('EOF', None, len(text.split('\n'))))
    return tokens
