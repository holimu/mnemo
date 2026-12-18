#!/usr/bin/env python3
"""Mnemo CLI — static checker, durable VM runner, memory inspector, and GC."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

from core.ast_nodes import ast_to_dict
from core.backends import SQLiteMemoryBackend
from core.errors import MnemoError
from core.gc import SemanticGC
from core.interpreter import resume_checkpoint, run_source
from core.memgraph import MemoryGraph
from core.parser import parse_source
from core.runtime import OpenAICompatibleProvider, create_provider
from core.typechecker import check_source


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


def _cmd_check(args: argparse.Namespace) -> int:
    path = Path(args.file)
    source = path.read_text(encoding="utf-8")
    try:
        result = check_source(source, filename=str(path))
    except MnemoError as err:
        return _emit_error(err.with_source(source), as_json=args.json)

    if args.json:
        print(json.dumps(result.to_dict(), ensure_ascii=False, indent=2))
    else:
        print(
            f"OK: {path} (lattice={result.lattice.name}, "
            f"memories={len(result.memories)}, agents={len(result.agents)}, "
            f"workflows={sum(1 for c in result.callables.values() if c.kind == 'workflow')})"
        )
    return 0


def _cmd_run(args: argparse.Namespace) -> int:
    path = Path(args.file)
    source = path.read_text(encoding="utf-8")
    entry_args = json.loads(args.args) if args.args else {}
    try:
        provider = create_provider(
            args.provider,
            base_url=args.base_url,
            model=args.model,
            timeout=args.timeout,
        )
        res = run_source(
            source,
            filename=str(path),
            workflow_name=args.entry,
            entry_args=entry_args,
            db_path=args.db,
            vault_path=args.vault,
            checkpoint_path=args.checkpoint,
            provider=provider,
            trace_enabled=args.trace,
        )
    except MnemoError as err:
        return _emit_error(err.with_source(source), as_json=args.json)

    if args.json:
        print(json.dumps(res.to_dict(), ensure_ascii=False, indent=2))
    else:
        for line in res.prints:
            print(line)
        if args.trace and res.trace:
            print("--- TRACE ---")
            for ev in res.trace:
                print(json.dumps(ev, ensure_ascii=False))
        if res.status == "suspended":
            ckpt_msg = f" -> saved checkpoint to {args.checkpoint}" if args.checkpoint else ""
            print(f"[SUSPENDED] effect={res.checkpoint.suspended_effect} key={res.checkpoint.suspended_key}{ckpt_msg}")
    return res.exit_code


def _cmd_resume(args: argparse.Namespace) -> int:
    try:
        human_input = json.loads(args.input)
    except json.JSONDecodeError:
        human_input = args.input
    try:
        provider = create_provider(
            args.provider,
            base_url=args.base_url,
            model=args.model,
            timeout=args.timeout,
        )
        res = resume_checkpoint(
            args.checkpoint,
            human_input=human_input,
            db_path=args.db,
            vault_path=args.vault,
            provider=provider,
            trace_enabled=args.trace,
        )
    except MnemoError as err:
        return _emit_error(err, as_json=args.json)

    if args.json:
        print(json.dumps(res.to_dict(), ensure_ascii=False, indent=2))
    else:
        for line in res.prints:
            print(line)
        if args.trace and res.trace:
            print("--- TRACE ---")
            for ev in res.trace:
                print(json.dumps(ev, ensure_ascii=False))
        if res.status == "suspended":
            print(f"[SUSPENDED] effect={res.checkpoint.suspended_effect} key={res.checkpoint.suspended_key}")
    return res.exit_code


def _cmd_models(args: argparse.Namespace) -> int:
    try:
        provider = OpenAICompatibleProvider(base_url=args.base_url, timeout=args.timeout)
        models = provider.list_models()
    except MnemoError as err:
        return _emit_error(err, as_json=args.json)

    if args.json:
        print(
            json.dumps(
                {"ok": True, "models_url": provider.models_url, "models": models},
                ensure_ascii=False,
                indent=2,
            )
        )
    else:
        print(f"Endpoint: {provider.models_url} ({len(models)} models)")
        for mid in models:
            print(f"  - {mid}")
    return 0


def _cmd_inspect_mem(args: argparse.Namespace) -> int:
    backend = SQLiteMemoryBackend(args.db)
    graph = MemoryGraph(backend)
    layer_filter = args.layer
    kind_map = {"rules": "rule", "facts": "fact", "lessons": "lesson", "episodes": "episode"}
    nodes = graph.all_nodes()
    if layer_filter != "all":
        want_kind = kind_map.get(layer_filter, layer_filter)
        nodes = [n for n in nodes if n.layer_kind == want_kind or n.layer == layer_filter]

    edges = graph.all_edges() if args.graph else []
    tombstones = graph.all_tombstones() if args.graph else []
    payload = {
        "ok": True,
        "db": str(args.db),
        "snapshot_hash": graph.snapshot_hash(),
        "node_count": len(nodes),
        "nodes": [n.to_dict() for n in nodes],
        "edges": [e.to_dict() for e in edges],
        "tombstones": [t.to_dict() for t in tombstones],
    }
    if args.json:
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    else:
        print(f"Memory DB: {args.db} (nodes={len(nodes)}, hash={payload['snapshot_hash'][:12]})")
        for n in nodes:
            print(
                f"  - [{n.layer_kind.upper()}] {n.node_id} ({n.layer}) status={n.status} "
                f"prov=@{n.provenance} strength={n.strength} v{n.version} payload={n.payload}"
            )
        if args.graph:
            print(f"Edges ({len(edges)}):")
            for e in edges:
                print(f"  - {e.src_id} -[{e.kind}]-> {e.dst_id}")
            if tombstones:
                print(f"Tombstones ({len(tombstones)}):")
                for t in tombstones:
                    print(f"  - {t.layer} {t.key_fingerprint} (node={t.node_id}, reason={t.reason})")
    return 0


def _cmd_gc(args: argparse.Namespace) -> int:
    backend = SQLiteMemoryBackend(args.db)
    graph = MemoryGraph(backend)
    report = SemanticGC(graph).run(
        decay_steps=args.decay_steps,
        archive_threshold=args.threshold,
    )
    if args.json:
        print(json.dumps({"ok": True, "report": report.to_dict()}, ensure_ascii=False, indent=2))
    else:
        print(
            f"Semantic GC complete: decayed={len(report.decayed_nodes)}, "
            f"archived={len(report.archived_node_ids)}, "
            f"contradictions={len(report.unresolved_contradictions)}, "
            f"cleaned_snapshots={report.cleaned_orphan_snapshots}"
        )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="mnemo.py",
        description="Mnemo memory-first multi-agent language toolchain",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_check = sub.add_parser("check", help="Parse and statically verify a .mn file")
    p_check.add_argument("file", help="Path to .mn source file")
    p_check.add_argument("--json", action="store_true", help="Emit machine-readable JSON output")
    p_check.set_defaults(func=_cmd_check)

    p_run = sub.add_parser("run", help="Verify and execute a Mnemo workflow")
    p_run.add_argument("file", help="Path to .mn source file")
    p_run.add_argument("--db", default=None, help="Path to SQLite memory database")
    p_run.add_argument("--vault", default=None, help="Directory path for MarkdownVault export")
    p_run.add_argument("--checkpoint", default="checkpoint.json", help="Checkpoint file path on AskHuman suspend")
    p_run.add_argument("--entry", default=None, help="Workflow entrypoint name (default: main or first workflow)")
    p_run.add_argument("--args", default=None, help="JSON object of workflow entry arguments")
    p_run.add_argument(
        "--provider",
        default="offline",
        choices=["offline", "openai"],
        help="Model provider (default: offline; use 'openai' for INTERN_BASE_URL/INTERN_API_KEY)",
    )
    p_run.add_argument("--model", default=None, help="Model ID for --provider openai (overrides INTERN_MODEL)")
    p_run.add_argument("--base-url", default=None, help="Base URL override for --provider openai")
    p_run.add_argument("--timeout", type=float, default=60.0, help="HTTP timeout seconds for --provider openai")
    p_run.add_argument("--trace", action="store_true", help="Include execution trace events")
    p_run.add_argument("--json", action="store_true", help="Emit machine-readable JSON output")
    p_run.set_defaults(func=_cmd_run)

    p_resume = sub.add_parser("resume", help="Resume a suspended workflow from checkpoint.json")
    p_resume.add_argument("checkpoint", help="Path to saved checkpoint.json")
    p_resume.add_argument("--input", required=True, help="Human decision JSON or string")
    p_resume.add_argument("--db", default=None, help="Override SQLite memory database path")
    p_resume.add_argument("--vault", default=None, help="Override MarkdownVault directory path")
    p_resume.add_argument(
        "--provider",
        default="offline",
        choices=["offline", "openai"],
        help="Model provider (default: offline; use 'openai' for INTERN_BASE_URL/INTERN_API_KEY)",
    )
    p_resume.add_argument("--model", default=None, help="Model ID for --provider openai (overrides INTERN_MODEL)")
    p_resume.add_argument("--base-url", default=None, help="Base URL override for --provider openai")
    p_resume.add_argument("--timeout", type=float, default=60.0, help="HTTP timeout seconds for --provider openai")
    p_resume.add_argument("--trace", action="store_true", help="Include execution trace events")
    p_resume.add_argument("--json", action="store_true", help="Emit machine-readable JSON output")
    p_resume.set_defaults(func=_cmd_resume)

    p_models = sub.add_parser("models", help="List available models from INTERN_BASE_URL / OPENAI_BASE_URL")
    p_models.add_argument("--base-url", default=None, help="Override INTERN_BASE_URL / OPENAI_BASE_URL")
    p_models.add_argument("--timeout", type=float, default=30.0, help="HTTP timeout seconds")
    p_models.add_argument("--json", action="store_true", help="Emit machine-readable JSON output")
    p_models.set_defaults(func=_cmd_models)

    p_inspect = sub.add_parser("inspect-mem", help="Inspect a SQLite memory graph database")
    p_inspect.add_argument("db", help="Path to SQLite memory DB")
    p_inspect.add_argument(
        "--layer",
        default="all",
        choices=["all", "rules", "facts", "lessons", "episodes"],
        help="Filter by epistemic layer",
    )
    p_inspect.add_argument("--graph", action="store_true", help="Include edges and tombstones")
    p_inspect.add_argument("--json", action="store_true", help="Emit machine-readable JSON output")
    p_inspect.set_defaults(func=_cmd_inspect_mem)

    p_gc = sub.add_parser("gc", help="Run Semantic GC (decay, contradiction audit, snapshot cleanup)")
    p_gc.add_argument("db", help="Path to SQLite memory DB")
    p_gc.add_argument("--decay-steps", type=int, default=1, help="Number of decay steps to apply")
    p_gc.add_argument("--threshold", type=float, default=0.25, help="Archive threshold for lesson strength")
    p_gc.add_argument("--json", action="store_true", help="Emit machine-readable JSON output")
    p_gc.set_defaults(func=_cmd_gc)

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
