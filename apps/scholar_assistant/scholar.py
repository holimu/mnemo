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
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
from typing import Any

# Ensure repo root is importable regardless of current working directory
APP_DIR = Path(__file__).resolve().parent
REPO_ROOT = APP_DIR.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

from core.backends import SQLiteMemoryBackend
from core.errors import MnemoError
from core.gc import SemanticGC
from core.interpreter import resume_checkpoint, run_source
from core.memgraph import MemoryGraph
from core.runtime import create_provider
from core.typechecker import check_source
from html_report import render_lineage_html
from kb_loader import load_local_kb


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
        max_tokens=getattr(args, "max_tokens", 1024),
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


def _extract_tagged_block(prints: list[str], start_tag: str, end_tag: str) -> str:
    collecting = False
    lines: list[str] = []
    for line in prints:
        if line.strip() == start_tag:
            collecting = True
            continue
        if line.strip() == end_tag:
            collecting = False
            continue
        if collecting:
            lines.append(line)
    return "\n".join(lines).strip()


def cmd_lineage(args: argparse.Namespace) -> int:
    """End-to-end Mnemo pipeline: Local KB init -> Topic parse & Cluster -> Chronological Lineage -> HTML."""
    wf_names = ("kb_ingest.mn", "topic_cluster.mn", "lineage_report.mn")
    # 1. Static safety verification of all 3 Mnemo workflows before execution
    try:
        for wfn in wf_names:
            wfp = WORKFLOWS_DIR / wfn
            check_source(wfp.read_text(encoding="utf-8"), filename=str(wfp))
    except MnemoError as err:
        return _emit_error(err, as_json=args.json)

    db_path, vault_path, _ = _paths(args.data_dir)
    if args.fresh and db_path.exists():
        db_path.unlink()

    # 2. Load local Obsidian KB papers sorted strictly chronologically by published_at
    kb_papers = load_local_kb(args.kb)
    if not kb_papers:
        print(f"No paper notes found under {args.kb}", file=sys.stderr)
        return 2

    # 3. Stage 1: Deterministic Mnemo KB ingestion via kb_ingest.mn (pure declassify -> assert)
    existing_citekeys: set[str] = set()
    if db_path.exists():
        g_existing = MemoryGraph(SQLiteMemoryBackend(db_path))
        existing_citekeys = {
            str(n.payload.get("citekey"))
            for n in g_existing.all_nodes()
            if n.layer == "ScholarMem.papers" and n.status == "Active" and isinstance(n.payload, dict)
        }

    offline_provider = create_provider("offline")
    ingested_count = 0
    kb_wf_path = WORKFLOWS_DIR / "kb_ingest.mn"
    kb_wf_src = kb_wf_path.read_text(encoding="utf-8")
    for p in kb_papers:
        if p.citekey in existing_citekeys:
            continue
        try:
            run_source(
                kb_wf_src,
                filename=str(kb_wf_path),
                entry_args=p.to_ingest_args(),
                db_path=db_path,
                vault_path=vault_path,
                provider=offline_provider,
                trace_enabled=False,
            )
            ingested_count += 1
        except MnemoError as err:
            return _emit_error(err, as_json=args.json)

    # 4. Stage 2: Theme parsing & clustering via topic_cluster.mn
    try:
        provider = _build_provider(args)
        res_cluster = _run_workflow(
            "topic_cluster.mn",
            entry_args={
                "theme": args.theme,
                "total": {"tokens": 64000, "calls": 16},
            },
            data_dir=args.data_dir,
            provider=provider,
            trace=True,
        )
    except MnemoError as err:
        return _emit_error(err, as_json=args.json)

    topic_parsing_raw = _extract_tagged_block(res_cluster.prints, "===TOPIC_PARSING_START===", "===TOPIC_PARSING_END===")
    clustering_raw = _extract_tagged_block(res_cluster.prints, "===CLUSTERING_START===", "===CLUSTERING_END===")

    # 5. Stage 3: Parallel chronological lineage + tensions + blind Witness<v, r> merge via lineage_report.mn
    try:
        res_lineage = _run_workflow(
            "lineage_report.mn",
            entry_args={
                "theme": args.theme,
                "clustering_context": clustering_raw,
                "total": {"tokens": 64000, "calls": 16},
            },
            data_dir=args.data_dir,
            provider=provider,
            trace=True,
        )
    except MnemoError as err:
        return _emit_error(err, as_json=args.json)

    chronology_raw = _extract_tagged_block(res_lineage.prints, "===CHRONOLOGY_START===", "===CHRONOLOGY_END===")
    tensions_raw = _extract_tagged_block(res_lineage.prints, "===TENSIONS_START===", "===TENSIONS_END===")

    # Extract witness details from VM prints + provider verify call_log (zero modification)
    verify_logs = [c for c in getattr(provider, "call_log", []) if c.method == "verify"]
    witnesses: list[dict[str, Any]] = []
    for idx, (prefix, branch_label) in enumerate(
        [("WITNESS_CHRONO:", "branch_chronology (chronology.md)"), ("WITNESS_TENSIONS:", "branch_tensions (tensions.md)")]
    ):
        line = next((ln for ln in res_lineage.prints if ln.startswith(prefix)), "")
        parts = line.split()
        notes = ""
        if idx < len(verify_logs) and isinstance(verify_logs[idx].response, dict):
            notes = str(verify_logs[idx].response.get("notes", ""))
        witnesses.append(
            {
                "branch": branch_label,
                "verdict": parts[1] if len(parts) > 1 else "unknown",
                "state_version": parts[2] if len(parts) > 2 else "",
                "rule_version": parts[3] if len(parts) > 3 else "",
                "state_hash": parts[4] if len(parts) > 4 else "",
                "rule_hash": parts[5] if len(parts) > 5 else "",
                "merged": parts[6] if len(parts) > 6 else "",
                "notes": notes,
            }
        )

    # Read final chronological paper catalog directly from SQLite MemoryGraph
    final_graph = MemoryGraph(SQLiteMemoryBackend(db_path))
    db_papers = [
        n.payload
        for n in final_graph.all_nodes()
        if n.layer == "ScholarMem.papers" and n.status == "Active" and isinstance(n.payload, dict)
    ]
    db_papers.sort(key=lambda d: (str(d.get("published_at", "")), str(d.get("citekey", ""))))

    combined_trace = list(res_cluster.trace) + list(res_lineage.trace)
    model_used = (
        getattr(provider, "_model", None)
        or args.model
        or ("DeterministicOfflineProvider" if args.provider == "offline" else "openai")
    )
    audit_metrics = {
        "static_checks": f"PASS ({', '.join(wf_names)})",
        "declassified_papers": len(db_papers),
        "stripped_fields": ["author"],
        "live_agent_calls": res_cluster.live_agent_calls + res_lineage.live_agent_calls,
        "open_sandboxes": res_lineage.open_sandboxes,
        "snapshot_hash": final_graph.snapshot_hash(),
    }

    html_text, raw_sha = render_lineage_html(
        theme=args.theme,
        kb_path=str(args.kb),
        model_id=str(model_used),
        generated_at=datetime.now(timezone.utc).astimezone().strftime("%Y-%m-%d %H:%M:%S %Z"),
        papers=db_papers,
        topic_parsing_raw=topic_parsing_raw,
        clustering_raw=clustering_raw,
        chronology_raw=chronology_raw,
        tensions_raw=tensions_raw,
        witnesses=witnesses,
        trace_events=combined_trace,
        audit_metrics=audit_metrics,
    )

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(html_text, encoding="utf-8")

    summary = {
        "ok": True,
        "theme": args.theme,
        "kb_path": str(args.kb),
        "total_papers_in_memory": len(db_papers),
        "newly_ingested": ingested_count,
        "model": str(model_used),
        "live_agent_calls": audit_metrics["live_agent_calls"],
        "open_sandboxes": audit_metrics["open_sandboxes"],
        "witnesses": witnesses,
        "raw_outputs_sha256": raw_sha,
        "output_html": str(out_path.resolve()),
        "db": str(db_path.resolve()),
        "vault": str(vault_path.resolve()),
    }
    if args.json:
        print(json.dumps(summary, ensure_ascii=False, indent=2))
    else:
        print(f"Lineage HTML report generated: {out_path.resolve()}")
        print(f"Papers in Mnemo memory graph:  {len(db_papers)} (newly ingested: {ingested_count})")
        print(f"Model / Live agent calls:      {model_used} / {audit_metrics['live_agent_calls']}")
        print(f"Open sandboxes after run:      {audit_metrics['open_sandboxes']}")
        for w in witnesses:
            print(f"  - {w['branch']}: verdict={w['verdict']} Witness<{w['state_version']},{w['rule_version']}> merged={w['merged']}")
        print(f"Raw outputs SHA-256:           {raw_sha}")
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

    p_lin = sub.add_parser(
        "lineage",
        help="Run full Local KB -> Topic Cluster -> Chronological Lineage -> HTML report pipeline",
    )
    p_lin.add_argument("--kb", required=True, help="Path to local Obsidian Markdown knowledge base")
    p_lin.add_argument("--theme", required=True, help="Target research theme (e.g. 'RSI（递归自我改进）+ 智能体')")
    p_lin.add_argument("--output", required=True, help="Destination path for generated Chinese HTML report")
    p_lin.add_argument("--max-tokens", type=int, default=6144, help="Max output tokens per LLM call")
    p_lin.add_argument("--fresh", action="store_true", help="Rebuild SQLite memory graph fresh from local KB")
    _add_common_flags(p_lin)
    p_lin.set_defaults(func=cmd_lineage)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
