"""Single-source regex lexer for Mnemo (.mn) with exact Span tracking."""

from __future__ import annotations

import re
from typing import Final

from core.errors import LexError, Span
from core.tokens import KEYWORDS, Token, TokenKind

# Ordered lexical rules (single source of truth audited by scripts/audit.py)
LEXICAL_RULES: Final[list[tuple[str, str]]] = [
    ("WHITESPACE", r"[ \t\r\n]+"),
    ("LINE_COMMENT", r"//[^\n]*"),
    ("BLOCK_COMMENT", r"/\*[\s\S]*?\*/"),
    ("FLOAT", r"\d+\.\d+"),
    ("INT", r"\d+"),
    ("STRING", r'"(?:\\.|[^"\\])*"'),
    ("DOT_AT", r"\.@"),
    ("ARROW", r"->"),
    ("EQ", r"=="),
    ("NEQ", r"!="),
    ("LTE", r"<="),
    ("GTE", r">="),
    ("AND", r"&&"),
    ("OR", r"\|\|"),
    ("LPAREN", r"\("),
    ("RPAREN", r"\)"),
    ("LBRACE", r"\{"),
    ("RBRACE", r"\}"),
    ("LBRACKET", r"\["),
    ("RBRACKET", r"\]"),
    ("COMMA", r","),
    ("COLON", r":"),
    ("SEMI", r";"),
    ("DOT", r"\."),
    ("AT", r"@"),
    ("LT", r"<"),
    ("GT", r">"),
    ("ASSIGN", r"="),
    ("BANG", r"!"),
    ("PLUS", r"\+"),
    ("MINUS", r"-"),
    ("STAR", r"\*"),
    ("SLASH", r"/"),
    ("IDENT", r"[A-Za-z_][A-Za-z0-9_]*"),
]

_MASTER_REGEX = re.compile(
    "|".join(f"(?P<{name}>{pattern})" for name, pattern in LEXICAL_RULES)
)

_ESCAPE_MAP: Final[dict[str, str]] = {
    "n": "\n",
    "r": "\r",
    "t": "\t",
    '"': '"',
    "\\": "\\",
}


def _unescape_string(raw: str, span: Span, source: str) -> str:
    body = raw[1:-1]
    out: list[str] = []
    i = 0
    while i < len(body):
        ch = body[i]
        if ch == "\\":
            if i + 1 >= len(body):
                raise LexError(
                    "unterminated escape sequence in string literal",
                    span=span,
                    source=source,
                )
            nxt = body[i + 1]
            if nxt not in _ESCAPE_MAP:
                raise LexError(
                    f"invalid escape sequence '\\{nxt}' in string literal",
                    span=span,
                    source=source,
                    fix_hint="supported escapes are \\n, \\r, \\t, \\\", and \\\\",
                )
            out.append(_ESCAPE_MAP[nxt])
            i += 2
        else:
            out.append(ch)
            i += 1
    return "".join(out)


def tokenize(source: str, filename: str = "<input>") -> list[Token]:
    """Tokenize Mnemo source text into a list of Tokens terminated by EOF."""
    tokens: list[Token] = []
    pos = 0
    line = 1
    col = 1
    n = len(source)

    while pos < n:
        match = _MASTER_REGEX.match(source, pos)
        if match is None:
            ch = source[pos]
            span = Span(filename, line, col, line, col + 1)
            if ch == '"':
                raise LexError(
                    "unterminated string literal",
                    span=span,
                    source=source,
                    fix_hint='close the string literal with a matching "',
                )
            if source[pos : pos + 2] == "/*":
                raise LexError(
                    "unterminated block comment",
                    span=span,
                    source=source,
                    fix_hint="close the block comment with */",
                )
            raise LexError(
                f"unexpected character {ch!r}",
                span=span,
                source=source,
            )

        kind_name = match.lastgroup
        assert kind_name is not None
        lexeme = match.group(0)

        start_line, start_col = line, col
        newlines = lexeme.count("\n")
        if newlines:
            line += newlines
            col = len(lexeme) - lexeme.rfind("\n")
        else:
            col += len(lexeme)
        end_line, end_col = line, col
        span = Span(filename, start_line, start_col, end_line, end_col)
        pos = match.end()

        if kind_name in ("WHITESPACE", "LINE_COMMENT", "BLOCK_COMMENT"):
            continue

        if kind_name == "INT":
            tokens.append(Token(TokenKind.INT, lexeme, int(lexeme), span))
        elif kind_name == "FLOAT":
            tokens.append(Token(TokenKind.FLOAT, lexeme, float(lexeme), span))
        elif kind_name == "STRING":
            val = _unescape_string(lexeme, span, source)
            tokens.append(Token(TokenKind.STRING, lexeme, val, span))
        elif kind_name == "IDENT":
            kw = KEYWORDS.get(lexeme)
            if kw is not None:
                val: object = lexeme
                if kw == TokenKind.KW_TRUE:
                    val = True
                elif kw == TokenKind.KW_FALSE:
                    val = False
                tokens.append(Token(kw, lexeme, val, span))
            else:
                tokens.append(Token(TokenKind.IDENT, lexeme, lexeme, span))
        else:
            tokens.append(Token(TokenKind[kind_name], lexeme, lexeme, span))

    eof_span = Span(filename, line, col, line, col)
    tokens.append(Token(TokenKind.EOF, "", None, eof_span))
    return tokens


def lexical_rules_table() -> list[tuple[str, str]]:
    """Return a copy of the ordered lexical rules table for docs and audit."""
    return list(LEXICAL_RULES)
