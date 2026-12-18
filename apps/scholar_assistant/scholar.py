#!/usr/bin/env python3
"""Mnemo Scholar Assistant — A Memory-First Scientific Literature Research CLI.

Orchestrates real Mnemo (.mn) workflows for:
- Critical paper ingestion with pure declassify validation & automatic contradiction tracking
- Grounded literature Q&A under out-of-band provenance hiding & blind-review views
- Dual-perspective parallel survey synthesis with durable AskHuman approval & Witness<v, r> merge
- Anti-zombie paper retraction (tombstones) and Semantic GC lesson decay
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

# Ensure repo root is importable regardless of current working directory
APP_DIR = Path(__file__).resolve().parent
REPO_ROOT = APP_DIR.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from core.backends import SQLiteMemoryBackend
from core.errors import MnemoError
from core.gc import SemanticGC
from core.interpreter import resume_checkpoint, run_source
from core.memgraph import MemoryGraph
from core.runtime import create_provider


WORKFLOWS_DIR = APP_DIR / "workflows"
SAMPLE_PAPERS_PATH = APP_DIR / "sample_papers.json"


def _paths(data_dir: str | Path) -> tuple[Path, Path, Path]:
    root = Path(data_dir)
    root.mkdir(parents=True, exist_ok=True)
    return root / "scholar.sqlite", root / "vault", root / "survey_ckpt.json"


def _emit_error(err: MnemoError, *, as_json: bool) -> int:
    if as_json:
        print(json.dumps({"ok": False, "error": err.to_dict()}, ensure_ascii=False, indent=2))
    else:
        print(err.render(), file=sys.stderr)
    return err.exit_code


def _build_provider(args: argparse.Namespace) -> Any:
    return create_provider(
        args.provider,
        base_url=getattr(args, "base_url", None),
        model=getattr(args, "model", None),
        timeout=getattr(args, "timeout", 60.0),
    )


def _run_workflow(
    wf_filename: str,
    *,
    entry_args: dict[str, Any],
    data_dir: str | Path,
    provider: Any,
    checkpoint_path: Path | None = None,
    trace: bool = False,
) -> Any:
    wf_path = WORKFLOWS_DIR / wf_filename
    source = wf_path.read_text(encoding="utf-8")
    db_path, vault_path, default_ckpt = _paths(data_dir)
    return run_source(
        source,
        filename=str(wf_path),
        entry_args=entry_args,
        db_path=db_path,
        vault_path=vault_path,
        checkpoint_path=checkpoint_path or default_ckpt,
        provider=provider,
        trace_enabled=trace,
    )


def cmd_init(args: argparse.Namespace) -> int:
    papers = json.loads(SAMPLE_PAPERS_PATH.read_text(encoding="utf-8"))
    provider = _build_provider(args)
    results: list[dict[str, Any]] = []
    for paper in papers:
        try:
            res = _run_workflow(
                "ingest_paper.mn",
                entry_args=paper,
                data_dir=args.data_dir,
                provider=provider,
                trace=args.trace,
            )
        except MnemoError as err:
            return _emit_error(err, as_json=args.json)
        results.append(
            {
                "paper_id": paper["paper_id"],
                "topic": paper["topic"],
                "exit_code": res.exit_code,
                "prints": res.prints,
            }
        )

    db_path, vault_path, _ = _paths(args.data_dir)
    graph = MemoryGraph(SQLiteMemoryBackend(db_path))
    conflicts = [e.to_dict() for e in graph.all_edges() if e.kind == "contradicts"]
    summary = {
        "ok": True,
        "ingested_papers": len(results),
        "db": str(db_path),
        "vault": str(vault_path),
        "contradictions_detected": len(conflicts),
        "results": results,
    }
    if args.json:
        print(json.dumps(summary, ensure_ascii=False, indent=2))
    else:
        print(f"Initialized Scholar Assistant in {args.data_dir} ({len(results)} sample papers ingested)")
        for item in results:
            print(f"  - {item['paper_id']} [{item['topic']}]")
        print(f"Automatic contradictions detected: {len(conflicts)}")
        print(f"SQLite DB:      {db_path}")
        print(f"Markdown Vault: {vault_path}")
    return 0


def cmd_ingest(args: argparse.Namespace) -> int:
    abstract = args.abstract or ""
    if args.file:
        abstract = Path(args.file).read_text(encoding="utf-8")
    if not abstract:
        abstract = f"Paper {args.paper_id} on {args.topic}: {args.finding} ({args.metric})"

    try:
        provider = _build_provider(args)
        res = _run_workflow(
            "ingest_paper.mn",
            entry_args={
                "topic": args.topic,
                "paper_id": args.paper_id,
                "finding": args.finding,
                "metric": args.metric,
                "author": args.author,
                "abstract": abstract,
                "lesson_advice": args.lesson,
            },
            data_dir=args.data_dir,
            provider=provider,
            trace=args.trace,
        )
    except MnemoError as err:
        return _emit_error(err, as_json=args.json)

    if args.json:
        print(json.dumps(res.to_dict(), ensure_ascii=False, indent=2))
    else:
        for line in res.prints:
            print(line)
    return res.exit_code


def cmd_ask(args: argparse.Namespace) -> int:
    try:
        provider = _build_provider(args)
        res = _run_workflow(
            "ask_question.mn",
            entry_args={"topic": args.topic, "question": args.question},
            data_dir=args.data_dir,
            provider=provider,
            trace=args.trace,
        )
    except MnemoError as err:
        return _emit_error(err, as_json=args.json)

    if args.json:
        print(json.dumps(res.to_dict(), ensure_ascii=False, indent=2))
    else:
        for line in res.prints:
            print(line)
    return res.exit_code


def cmd_survey(args: argparse.Namespace) -> int:
    _, _, default_ckpt = _paths(args.data_dir)
    ckpt_path = Path(args.checkpoint) if args.checkpoint else default_ckpt
    try:
        provider = _build_provider(args)
        res = _run_workflow(
            "synthesize_survey.mn",
            entry_args={
                "topic": args.topic,
                "total": {"tokens": args.budget_tokens, "calls": args.budget_calls},
            },
            data_dir=args.data_dir,
            provider=provider,
            checkpoint_path=ckpt_path,
            trace=args.trace,
        )
    except MnemoError as err:
        return _emit_error(err, as_json=args.json)

    if args.json:
        out = res.to_dict()
        out["checkpoint_path"] = str(ckpt_path)
        print(json.dumps(out, ensure_ascii=False, indent=2))
    else:
        if res.status == "suspended" and res.checkpoint is not None:
            print(f"[HUMAN APPROVAL REQUIRED] Dual-branch survey suspended for topic '{args.topic}'.")
            print(f"Checkpoint saved to: {ckpt_path}")
            print(f"Live synthesizer calls before gate: {res.live_agent_calls} (will NOT be re-invoked on approve!)")
            payload = res.checkpoint.suspended_payload
            if isinstance(payload, dict) and "changes" in payload:
                draft_diff = payload["changes"].get("survey_draft.md", {})
                print("\n--- Candidate 1 (branch_method, blind label) ---")
                print(str(draft_diff.get("candidate_1", ""))[:600])
                print("\n--- Candidate 2 (branch_empirical, blind label) ---")
                print(str(draft_diff.get("candidate_2", ""))[:600])
            print(
                f"\nNext step: approve with\n"
                f"  python3 apps/scholar_assistant/scholar.py approve {ckpt_path} "
                f"--choice branch_method --provider {args.provider}"
            )
        else:
            for line in res.prints:
                print(line)
    return res.exit_code


def cmd_approve(args: argparse.Namespace) -> int:
    try:
        provider = _build_provider(args)
        res = resume_checkpoint(
            args.checkpoint,
            human_input={"choice": args.choice},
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
        print(
            f"(Replayed pre-gate synthesizer calls: {res.replayed_agent_calls}, "
            f"new blind-review calls: {res.live_agent_calls}, open_sandboxes: {res.open_sandboxes})"
        )
    return res.exit_code


def cmd_retract(args: argparse.Namespace) -> int:
    try:
        res = _run_workflow(
            "retract_paper.mn",
            entry_args={
                "node_id": args.node_id,
                "reason": args.reason,
                "decay_steps": args.decay_steps,
            },
            data_dir=args.data_dir,
            provider=create_provider("offline"),
            trace=args.trace,
        )
    except MnemoError as err:
        return _emit_error(err, as_json=args.json)

    if args.json:
        print(json.dumps(res.to_dict(), ensure_ascii=False, indent=2))
    else:
        for line in res.prints:
            print(line)
    return res.exit_code


def cmd_conflicts(args: argparse.Namespace) -> int:
    db_path, _, _ = _paths(args.data_dir)
    graph = MemoryGraph(SQLiteMemoryBackend(db_path))
    report = SemanticGC(graph).run(decay_steps=0)
    active_claims = [n.to_dict() for n in graph.all_nodes() if n.layer_kind == "fact" and n.status == "Active"]
    retracted_claims = [n.to_dict() for n in graph.all_nodes() if n.layer_kind == "fact" and n.status == "Retracted"]
    active_lessons = [n.to_dict() for n in graph.all_nodes() if n.layer_kind == "lesson" and n.status == "Active"]
    payload = {
        "ok": True,
        "db": str(db_path),
        "active_claims": active_claims,
        "retracted_claims": retracted_claims,
        "active_lessons": active_lessons,
        "unresolved_contradictions": report.unresolved_contradictions,
        "tombstones": [t.to_dict() for t in graph.all_tombstones()],
    }
    if args.json:
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    else:
        print(f"Scholar Memory DB: {db_path}")
        print(f"Active Claims ({len(active_claims)}):")
        for c in active_claims:
            p = c["payload"]
            print(f"  - {c['node_id']} [{p.get('claim_key')}] {p.get('paper_id')} (@{c['provenance']}): {p.get('finding')}")
        print(f"\nUnresolved Contradictions ({len(report.unresolved_contradictions)}):")
        for c in report.unresolved_contradictions:
            print(f"  - {c['src_id']} <CONFLICTS> {c['dst_id']} on {c['key_fingerprint']}")
            print(f"      A: {c['src_payload'].get('paper_id')}: {c['src_payload'].get('finding')}")
            print(f"      B: {c['dst_payload'].get('paper_id')}: {c['dst_payload'].get('finding')}")
        if retracted_claims:
            print(f"\nRetracted / Tombstoned Claims ({len(retracted_claims)}):")
            for r in retracted_claims:
                print(f"  - {r['node_id']} ({r['key_fingerprint']}) status=Retracted")
        print(f"\nActive Distilled Lessons ({len(active_lessons)}):")
        for ls in active_lessons:
            print(f"  - {ls['node_id']} strength={ls['strength']}: {ls['payload']}")
    return 0


def cmd_gc(args: argparse.Namespace) -> int:
    db_path, vault_path, _ = _paths(args.data_dir)
    graph = MemoryGraph(SQLiteMemoryBackend(db_path))
    report = SemanticGC(graph).run(decay_steps=args.decay_steps, archive_threshold=args.threshold)
    # Also refresh vault metadata after decay
    from core.backends import MarkdownVaultBackend

    graph.flush_to(MarkdownVaultBackend(vault_path))
    if args.json:
        print(json.dumps({"ok": True, "report": report.to_dict()}, ensure_ascii=False, indent=2))
    else:
        print(
            f"Scholar GC complete: decayed={len(report.decayed_nodes)}, "
            f"archived={len(report.archived_node_ids)}, "
            f"unresolved_contradictions={len(report.unresolved_contradictions)}"
        )
    return 0


def _add_common_flags(p: argparse.ArgumentParser, *, with_provider: bool = True) -> None:
    p.add_argument("--data-dir", default="scholar_data", help="Directory for scholar.sqlite, vault/, and checkpoints")
    if with_provider:
        p.add_argument("--provider", default="offline", choices=["offline", "openai"], help="Model provider")
        p.add_argument("--model", default=None, help="Model ID for --provider openai (overrides INTERN_MODEL)")
        p.add_argument("--base-url", default=None, help="Base URL override for --provider openai")
        p.add_argument("--timeout", type=float, default=60.0, help="HTTP timeout in seconds")
    p.add_argument("--trace", action="store_true", help="Include Mnemo VM execution trace")
    p.add_argument("--json", action="store_true", help="Emit JSON output")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="scholar.py",
        description="Mnemo Scholar Assistant — Memory-First Scientific Literature Research Tool",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_init = sub.add_parser("init", help="Seed the literature memory graph with 3 sample papers")
    _add_common_flags(p_init)
    p_init.set_defaults(func=cmd_init)

    p_ingest = sub.add_parser("ingest", help="Ingest a new paper with declassify validation & critical reading")
    p_ingest.add_argument("--topic", required=True, help="Logical claim key / topic (same key enables conflict detection)")
    p_ingest.add_argument("--paper-id", required=True, help="Citation or arXiv ID (e.g. arXiv:2501.00001)")
    p_ingest.add_argument("--finding", required=True, help="Core experimental or theoretical claim")
    p_ingest.add_argument("--metric", default="N/A", help="Quantitative metric or evaluation result")
    p_ingest.add_argument("--author", default="unknown", help="Author(s) (stripped in blind views)")
    p_ingest.add_argument("--abstract", default="", help="Inline abstract text")
    p_ingest.add_argument("--file", default=None, help="Path to local .md/.txt paper abstract or notes")
    p_ingest.add_argument("--lesson", default="", help="Optional methodological lesson to distill")
    _add_common_flags(p_ingest)
    p_ingest.set_defaults(func=cmd_ingest)

    p_ask = sub.add_parser("ask", help="Ask a grounded research question over active claims & distilled lessons")
    p_ask.add_argument("question", help="Research question")
    p_ask.add_argument("--topic", required=True, help="Topic key to retrieve active paper claims")
    _add_common_flags(p_ask)
    p_ask.set_defaults(func=cmd_ask)

    p_survey = sub.add_parser("survey", help="Run dual-branch parallel survey synthesis and suspend at human gate")
    p_survey.add_argument("--topic", required=True, help="Topic key to synthesize")
    p_survey.add_argument("--checkpoint", default=None, help="Custom checkpoint file path")
    p_survey.add_argument("--budget-tokens", type=int, default=4000, help="Total token budget")
    p_survey.add_argument("--budget-calls", type=int, default=10, help="Total tool/model call budget")
    _add_common_flags(p_survey)
    p_survey.set_defaults(func=cmd_survey)

    p_approve = sub.add_parser("approve", help="Resume suspended survey, run blind Witness<v,r> review, and commit")
    p_approve.add_argument("checkpoint", help="Path to saved survey_ckpt.json")
    p_approve.add_argument(
        "--choice",
        required=True,
        choices=["branch_method", "branch_empirical"],
        help="Selected synthesis branch",
    )
    _add_common_flags(p_approve)
    p_approve.set_defaults(func=cmd_approve)

    p_retract = sub.add_parser("retract", help="Retract/tombstone a paper claim to prevent zombie write-back")
    p_retract.add_argument("node_id", help="Memory node ID (from `scholar.py conflicts`)")
    p_retract.add_argument("--reason", default="paper_retracted", help="Retraction reason")
    p_retract.add_argument("--decay-steps", type=int, default=0, help="Optional lesson decay steps")
    _add_common_flags(p_retract, with_provider=False)
    p_retract.set_defaults(func=cmd_retract)

    p_conflicts = sub.add_parser("conflicts", help="Inspect active claims, cross-paper contradictions, and tombstones")
    _add_common_flags(p_conflicts, with_provider=False)
    p_conflicts.set_defaults(func=cmd_conflicts)

    p_gc = sub.add_parser("gc", help="Run Semantic GC (lesson half-life decay + contradiction audit)")
    p_gc.add_argument("--decay-steps", type=int, default=1, help="Decay steps to apply")
    p_gc.add_argument("--threshold", type=float, default=0.25, help="Archive strength threshold")
    _add_common_flags(p_gc, with_provider=False)
    p_gc.set_defaults(func=cmd_gc)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
