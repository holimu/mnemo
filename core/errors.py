"""Diagnostic error hierarchy with precise source spans and AI-friendly JSON output."""

from __future__ import annotations

from dataclasses import dataclass
import json
from typing import Any


@dataclass(frozen=True)
class Span:
    """1-based line/column source location span."""

    file: str
    line: int
    col: int
    end_line: int | None = None
    end_col: int | None = None

    def __post_init__(self) -> None:
        if self.end_line is None:
            object.__setattr__(self, "end_line", self.line)
        if self.end_col is None:
            object.__setattr__(self, "end_col", self.col + 1)

    def merge(self, other: Span) -> Span:
        """Return the smallest span covering both self and other."""
        if (self.line, self.col) <= (other.line, other.col):
            start_line, start_col = self.line, self.col
        else:
            start_line, start_col = other.line, other.col

        self_end = (self.end_line or self.line, self.end_col or (self.col + 1))
        other_end = (other.end_line or other.line, other.end_col or (other.col + 1))
        if self_end >= other_end:
            end_line, end_col = self_end
        else:
            end_line, end_col = other_end
        return Span(
            file=self.file,
            line=start_line,
            col=start_col,
            end_line=end_line,
            end_col=end_col,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "file": self.file,
            "line": self.line,
            "col": self.col,
            "end_line": self.end_line,
            "end_col": self.end_col,
        }


class MnemoError(Exception):
    """Base diagnostic exception for all Mnemo compiler and runtime errors."""

    code: str = "E0000"
    category: str = "MnemoError"
    exit_code: int = 1

    def __init__(
        self,
        message: str,
        *,
        span: Span | None = None,
        source: str | None = None,
        expected: str | None = None,
        actual: str | None = None,
        fix_hint: str | None = None,
        code: str | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.span = span
        self.source = source
        self.expected = expected
        self.actual = actual
        self.fix_hint = fix_hint
        if code is not None:
            self.code = code

    def with_source(self, source: str) -> MnemoError:
        """Attach source text if missing for rich diagnostic rendering."""
        if self.source is None:
            self.source = source
        return self

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "code": self.code,
            "category": self.category,
            "message": self.message,
            "exit_code": self.exit_code,
        }
        if self.span is not None:
            payload["span"] = self.span.to_dict()
        if self.expected is not None:
            payload["expected"] = self.expected
        if self.actual is not None:
            payload["actual"] = self.actual
        if self.fix_hint is not None:
            payload["fix_hint"] = self.fix_hint
        return payload

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False, indent=2)

    def render(self, source: str | None = None) -> str:
        """Render a human-readable diagnostic with exact source caret underline."""
        src = source if source is not None else self.source
        header = f"{self.category}[{self.code}]: {self.message}"
        lines = [header]

        if self.span is not None:
            loc = f"  --> {self.span.file}:{self.span.line}:{self.span.col}"
            lines.append(loc)
            if src is not None:
                src_lines = src.splitlines()
                if 1 <= self.span.line <= len(src_lines):
                    line_text = src_lines[self.span.line - 1]
                    gutter = str(self.span.line)
                    pad = " " * len(gutter)
                    start_col = max(1, self.span.col)
                    if self.span.end_line == self.span.line and self.span.end_col is not None:
                        width = max(1, self.span.end_col - start_col)
                    else:
                        width = max(1, len(line_text) - start_col + 1)
                    caret = " " * (start_col - 1) + "^" * width
                    lines.append(f"  {pad} |")
                    lines.append(f"  {gutter} | {line_text}")
                    lines.append(f"  {pad} | {caret}")

        if self.expected is not None:
            lines.append(f"  expected: {self.expected}")
        if self.actual is not None:
            lines.append(f"  actual:   {self.actual}")
        if self.fix_hint is not None:
            lines.append(f"  hint:     {self.fix_hint}")
        return "\n".join(lines)

    def __str__(self) -> str:
        return self.render()


# ---------------------------------------------------------------------------
# Phase 1: Frontend Errors (exit_code = 1)
# ---------------------------------------------------------------------------


class LexError(MnemoError):
    code = "E1001"
    category = "LexError"


class ParseError(MnemoError):
    code = "E1002"
    category = "ParseError"


# ---------------------------------------------------------------------------
# Phase 2: Static Analysis & Safety Errors (exit_code = 1)
# ---------------------------------------------------------------------------


class LatticeError(MnemoError):
    code = "E2001"
    category = "LatticeError"


class TypeCheckError(MnemoError):
    code = "E2002"
    category = "TypeCheckError"


class MemorySchemaError(MnemoError):
    code = "E2003"
    category = "MemorySchemaError"


class RegionIsolationError(MnemoError):
    code = "E2004"
    category = "RegionIsolationError"


class MemoryAccessError(MnemoError):
    code = "E2005"
    category = "MemoryAccessError"


class CompactionSafetyError(MnemoError):
    code = "E2006"
    category = "CompactionSafetyError"


class PurityError(MnemoError):
    code = "E2007"
    category = "PurityError"


class ResourceEscapeError(MnemoError):
    code = "E2008"
    category = "ResourceEscapeError"


class CapabilityError(MnemoError):
    code = "E2009"
    category = "CapabilityError"


class AffineResourceError(MnemoError):
    code = "E2010"
    category = "AffineResourceError"


class VersionMismatchError(MnemoError):
    code = "E2011"
    category = "VersionMismatchError"


class UnhandledEffectError(MnemoError):
    code = "E2012"
    category = "UnhandledEffectError"


# ---------------------------------------------------------------------------
# Phase 3 & 4: Runtime Errors (exit_code = 2)
# ---------------------------------------------------------------------------


class MnemoRuntimeError(MnemoError):
    code = "E3001"
    category = "MnemoRuntimeError"
    exit_code = 2


class BudgetExhaustedError(MnemoRuntimeError):
    code = "E3002"
    category = "BudgetExhaustedError"


class SandboxAbortedError(MnemoRuntimeError):
    code = "E3003"
    category = "SandboxAbortedError"


class OnWriteRejectedError(MnemoRuntimeError):
    code = "E3004"
    category = "OnWriteRejectedError"
