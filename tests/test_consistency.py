"""Phase 6 consistency, independent EBNF/lexer differential, and pure-stdlib audit tests."""

from __future__ import annotations

import ast
from pathlib import Path
import re
import sys

from core.lexer import lexical_rules_table, tokenize
from core.parser import grammar
from core.tokens import CONTEXTUAL_KEYWORDS, KEYWORDS, TokenKind
from scripts.audit import MANUAL_PATH, audit_all, find_duplicate_paragraphs


ROOT = Path(__file__).resolve().parent.parent


def _extract_block(text: str, tag: str) -> str:
    m = re.search(rf"<!-- BEGIN:{tag} -->\n(.*?)\n<!-- END:{tag} -->", text, re.DOTALL)
    assert m is not None, f"Missing block markers for {tag}"
    return m.group(1)


def test_zero_third_party_runtime_dependencies():
    """AST import audit: mnemo.py and core/**/*.py must import ONLY stdlib and core.*."""
    stdlib = set(sys.stdlib_module_names) | {"__future__"}
    runtime_files = [ROOT / "mnemo.py", *sorted((ROOT / "core").rglob("*.py"))]
    assert len(runtime_files) >= 12

    violations: list[str] = []
    for py_file in runtime_files:
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".")[0]
                    if top != "core" and top not in stdlib:
                        violations.append(f"{py_file.relative_to(ROOT)}:{node.lineno} imports '{alias.name}'")
            elif isinstance(node, ast.ImportFrom):
                if node.level > 0:
                    continue
                if node.module:
                    top = node.module.split(".")[0]
                    if top != "core" and top not in stdlib:
                        violations.append(f"{py_file.relative_to(ROOT)}:{node.lineno} imports from '{node.module}'")
    assert violations == [], f"Forbidden third-party imports found: {violations}"


def test_independent_ebnf_differential_validation():
    """Independently parse EBNF from the reference manual and cross-check every symbol & terminal."""
    manual = MANUAL_PATH.read_text(encoding="utf-8")
    ebnf_block = _extract_block(manual, "EBNF")
    m = re.search(r"```ebnf\n(.*?)\n```", ebnf_block, re.DOTALL)
    assert m is not None, "Missing ```ebnf fenced block in manual"
    doc_ebnf = m.group(1).strip()

    # Exact match with parser.grammar()
    assert doc_ebnf == grammar().strip()

    # Independently parse every `lhs ::= rhs ;` production
    productions: dict[str, str] = {}
    for line in doc_ebnf.splitlines():
        line = line.strip()
        if not line:
            continue
        assert "::=" in line and line.endswith(";"), f"Malformed EBNF line: {line}"
        lhs, rhs = line[:-1].split("::=", 1)
        lhs = lhs.strip()
        assert re.fullmatch(r"[a-z][a-z0-9_]*", lhs), f"Invalid non-terminal name: {lhs}"
        assert lhs not in productions, f"Duplicate EBNF production: {lhs}"
        productions[lhs] = rhs.strip()

    # Extract all non-terminals & quoted terminals from every RHS
    token_terminals = {"EOF", "IDENT", "INT", "FLOAT", "STRING"}
    allowed_word_terminals = set(KEYWORDS.keys()) | set(CONTEXTUAL_KEYWORDS) | {"global", "shared"}

    for lhs, rhs in productions.items():
        # Verify balanced brackets/braces/parens outside quoted strings
        stripped = re.sub(r'"(?:\\.|[^"\\])*"', '""', rhs)
        assert stripped.count("(") == stripped.count(")"), f"Unbalanced () in {lhs}"
        assert stripped.count("[") == stripped.count("]"), f"Unbalanced [] in {lhs}"
        assert stripped.count("{") == stripped.count("}"), f"Unbalanced {{}} in {lhs}"

        # Check all quoted terminals are valid keywords or lexable punctuation/operators
        for qm in re.finditer(r'"((?:\\.|[^"\\])*)"', rhs):
            terminal = qm.group(1)
            if re.fullmatch(r"[a-z_]+", terminal):
                assert terminal in allowed_word_terminals, (
                    f"EBNF rule '{lhs}' references unknown word terminal '{terminal}'"
                )
            else:
                toks = tokenize(terminal, "ebnf_check.mn")
                assert len(toks) == 2 and toks[1].kind == TokenKind.EOF, (
                    f"EBNF punctuation terminal '{terminal}' in '{lhs}' did not lex to a single token"
                )

        # Check every bare identifier on RHS is either a defined non-terminal or a known token terminal
        for ident in re.findall(r"\b[A-Za-z_][A-Za-z0-9_]*\b", stripped):
            assert ident in productions or ident in token_terminals, (
                f"EBNF rule '{lhs}' references undefined symbol '{ident}'"
            )

    assert "program" in productions
    assert len(productions) >= 40


def test_independent_lexical_rules_and_keywords_differential():
    """Independently parse the manual's keyword & lexical tables and diff against core code."""
    manual = MANUAL_PATH.read_text(encoding="utf-8")

    # 1. Keyword table check
    kw_block = _extract_block(manual, "KEYWORDS")
    parsed_kws: dict[str, str] = {}
    for line in kw_block.splitlines():
        m = re.match(r"^\|\s*\d+\s*\|\s*`([^`]+)`\s*\|\s*`([^`]+)`\s*\|$", line.strip())
        if m:
            parsed_kws[m.group(1)] = m.group(2)
    expected_kws = {k: v.value for k, v in KEYWORDS.items()}
    assert parsed_kws == expected_kws

    # 2. Lexical rules table check
    lex_block = _extract_block(manual, "LEXICAL_RULES")
    parsed_rules: list[tuple[str, str]] = []
    for line in lex_block.splitlines():
        m = re.match(r"^\|\s*\d+\s*\|\s*`([^`]+)`\s*\|\s*`(.+)`\s*\|$", line.strip())
        if m:
            name = m.group(1)
            pattern = m.group(2).replace("\\|", "|")
            re.compile(pattern)  # Must compile as valid Python regex
            parsed_rules.append((name, pattern))
    assert parsed_rules == lexical_rules_table()


def test_manual_audit_has_zero_drift_and_zero_duplicate_paragraphs():
    errors = audit_all()
    assert errors == [], f"Audit drift detected: {errors}"
    manual = MANUAL_PATH.read_text(encoding="utf-8")
    assert find_duplicate_paragraphs(manual) == []
