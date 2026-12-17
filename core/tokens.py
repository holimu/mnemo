"""Token definitions and fixed reserved keyword table for Mnemo."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any

from core.errors import Span


class TokenKind(str, Enum):
    # Literals & Identifiers
    INT = "INT"
    FLOAT = "FLOAT"
    STRING = "STRING"
    IDENT = "IDENT"

    # Primitive Type & Boolean Keywords (6)
    KW_INT = "KW_INT"
    KW_FLOAT = "KW_FLOAT"
    KW_BOOL = "KW_BOOL"
    KW_STRING = "KW_STRING"
    KW_TRUE = "KW_TRUE"
    KW_FALSE = "KW_FALSE"

    # Structure & Control Flow Keywords (10)
    KW_LET = "KW_LET"
    KW_CONST = "KW_CONST"
    KW_STRUCT = "KW_STRUCT"
    KW_FUNC = "KW_FUNC"
    KW_IF = "KW_IF"
    KW_ELSE = "KW_ELSE"
    KW_FOR = "KW_FOR"
    KW_IN = "KW_IN"
    KW_RETURN = "KW_RETURN"
    KW_PRINT = "KW_PRINT"

    # Memory & Region Keywords (3)
    KW_MEMORY = "KW_MEMORY"
    KW_PRIVATE = "KW_PRIVATE"
    KW_TENANT = "KW_TENANT"

    # Memory View & Algebra Keywords (6)
    KW_VIEW = "KW_VIEW"
    KW_COMPACT = "KW_COMPACT"
    KW_PRESERVING = "KW_PRESERVING"
    KW_ASSERT = "KW_ASSERT"
    KW_SUPERSEDE = "KW_SUPERSEDE"
    KW_RETRACT = "KW_RETRACT"

    # Multi-Agent, Sandbox, Guards & Effects Keywords (11)
    KW_LATTICE = "KW_LATTICE"
    KW_AGENT = "KW_AGENT"
    KW_TOOL = "KW_TOOL"
    KW_WORKFLOW = "KW_WORKFLOW"
    KW_USING = "KW_USING"
    KW_SANDBOX = "KW_SANDBOX"
    KW_PARALLEL = "KW_PARALLEL"
    KW_EFFECTS = "KW_EFFECTS"
    KW_PERFORM = "KW_PERFORM"
    KW_DECLASSIFY = "KW_DECLASSIFY"
    KW_REQUIRES = "KW_REQUIRES"

    # Operators & Punctuation
    LPAREN = "LPAREN"          # (
    RPAREN = "RPAREN"          # )
    LBRACE = "LBRACE"          # {
    RBRACE = "RBRACE"          # }
    LBRACKET = "LBRACKET"      # [
    RBRACKET = "RBRACKET"      # ]
    COMMA = "COMMA"            # ,
    COLON = "COLON"            # :
    SEMI = "SEMI"              # ;
    DOT_AT = "DOT_AT"          # .@
    DOT = "DOT"                # .
    AT = "AT"                  # @
    ARROW = "ARROW"            # ->
    EQ = "EQ"                  # ==
    NEQ = "NEQ"                # !=
    LTE = "LTE"                # <=
    GTE = "GTE"                # >=
    LT = "LT"                  # <
    GT = "GT"                  # >
    ASSIGN = "ASSIGN"          # =
    AND = "AND"                # &&
    OR = "OR"                  # ||
    BANG = "BANG"              # !
    PLUS = "PLUS"              # +
    MINUS = "MINUS"            # -
    STAR = "STAR"              # *
    SLASH = "SLASH"            # /

    EOF = "EOF"


# Fixed reserved keyword table (36 keywords; single source of truth for audit.py)
KEYWORDS: dict[str, TokenKind] = {
    # Primitive types & boolean literals (6)
    "int": TokenKind.KW_INT,
    "float": TokenKind.KW_FLOAT,
    "bool": TokenKind.KW_BOOL,
    "string": TokenKind.KW_STRING,
    "true": TokenKind.KW_TRUE,
    "false": TokenKind.KW_FALSE,
    # Core structure & control flow (10)
    "let": TokenKind.KW_LET,
    "const": TokenKind.KW_CONST,
    "struct": TokenKind.KW_STRUCT,
    "func": TokenKind.KW_FUNC,
    "if": TokenKind.KW_IF,
    "else": TokenKind.KW_ELSE,
    "for": TokenKind.KW_FOR,
    "in": TokenKind.KW_IN,
    "return": TokenKind.KW_RETURN,
    "print": TokenKind.KW_PRINT,
    # Memory & region keywords (3)
    "memory": TokenKind.KW_MEMORY,
    "private": TokenKind.KW_PRIVATE,
    "tenant": TokenKind.KW_TENANT,
    # Memory views & algebra (6)
    "view": TokenKind.KW_VIEW,
    "compact": TokenKind.KW_COMPACT,
    "preserving": TokenKind.KW_PRESERVING,
    "assert": TokenKind.KW_ASSERT,
    "supersede": TokenKind.KW_SUPERSEDE,
    "retract": TokenKind.KW_RETRACT,
    # Multi-agent, sandbox, guards & effects (11)
    "lattice": TokenKind.KW_LATTICE,
    "agent": TokenKind.KW_AGENT,
    "tool": TokenKind.KW_TOOL,
    "workflow": TokenKind.KW_WORKFLOW,
    "using": TokenKind.KW_USING,
    "sandbox": TokenKind.KW_SANDBOX,
    "parallel": TokenKind.KW_PARALLEL,
    "effects": TokenKind.KW_EFFECTS,
    "perform": TokenKind.KW_PERFORM,
    "declassify": TokenKind.KW_DECLASSIFY,
    "requires": TokenKind.KW_REQUIRES,
}

# Contextual keywords recognized only inside specific declaration headers
CONTEXTUAL_KEYWORDS: frozenset[str] = frozenset(
    {
        "rule",
        "fact",
        "lesson",
        "episode",
        "pinned",
        "key",
        "on_write",
        "half_life",
        "reads",
        "writes",
        "caps",
    }
)


@dataclass(frozen=True)
class Token:
    kind: TokenKind
    lexeme: str
    value: Any
    span: Span

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind.value,
            "lexeme": self.lexeme,
            "value": self.value,
            "span": self.span.to_dict(),
        }
