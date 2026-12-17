#!/usr/bin/env python3
"""Mnemo CLI — static checker, durable VM runner, memory inspector, and GC."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

from core.ast_nodes import ast_to_dict
from core.errors import MnemoError
from core.parser import parse_source


def _emit_error(err: MnemoError, *, as_json: bool) -> int:
    if as_json:
        print(json.dumps({"ok": False, "error": err.to_dict()}, ensure_ascii=False, indent=2))
    else:
        print(err.render(), file=sys.stderr)
    return err.exit_code


def _cmd_dump_ast(args: argparse.Namespace) -> int:
    path = Path(args.file)
    source = path.read_text(encoding="utf-8")
    try:
        prog = parse_source(source, filename=str(path))
    except MnemoError as err:
        return _emit_error(err.with_source(source), as_json=args.json)

    payload: Any = ast_to_dict(prog)
    if args.json:
        print(json.dumps({"ok": True, "ast": payload}, ensure_ascii=False, indent=2))
    else:
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="mnemo.py",
        description="Mnemo memory-first multi-agent language toolchain",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_ast = sub.add_parser("dump-ast", help="Parse a .mn file and dump its AST")
    p_ast.add_argument("file", help="Path to .mn source file")
    p_ast.add_argument("--json", action="store_true", help="Emit machine-readable JSON output")
    p_ast.set_defaults(func=_cmd_dump_ast)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
