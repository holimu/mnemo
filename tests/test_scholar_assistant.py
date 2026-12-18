"""End-to-end tests for the Mnemo Scholar Assistant application."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parent.parent
SCHOLAR_CLI = ROOT / "apps" / "scholar_assistant" / "scholar.py"


def _run_scholar(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(SCHOLAR_CLI), *args],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        check=False,
    )


def test_scholar_assistant_full_lifecycle_e2e(tmp_path):
    data_dir = tmp_path / "scholar_data"

    # 1. Init with 3 sample papers -> auto-detects cross-paper contradiction on long_context_vs_rag
    p_init = _run_scholar("init", "--data-dir", str(data_dir), "--json")
    assert p_init.returncode == 0, p_init.stderr
    init_data = json.loads(p_init.stdout)
    assert init_data["ok"] is True
    assert init_data["ingested_papers"] == 3
    assert init_data["contradictions_detected"] == 1
    assert (data_dir / "scholar.sqlite").exists()
    assert list((data_dir / "vault" / "facts").glob("*.md"))

    # 2. Conflicts inspection shows 3 active claims & 1 unresolved contradiction
    p_conf = _run_scholar("conflicts", "--data-dir", str(data_dir), "--json")
    assert p_conf.returncode == 0
    conf_data = json.loads(p_conf.stdout)
    assert len(conf_data["active_claims"]) == 3
    assert len(conf_data["unresolved_contradictions"]) == 1
    assert "long_context_vs_rag" in conf_data["unresolved_contradictions"][0]["key_fingerprint"]

    # 3. Grounded Q&A retrieves active claims + lessons under controlled view
    p_ask = _run_scholar(
        "ask",
        "When does long-context beat RAG?",
        "--topic",
        "long_context_vs_rag",
        "--data-dir",
        str(data_dir),
        "--json",
    )
    assert p_ask.returncode == 0, p_ask.stderr
    ask_data = json.loads(p_ask.stdout)
    assert ask_data["ok"] is True
    assert any("ACTIVE_CLAIMS: 2" in line for line in ask_data["prints"])

    # 4. Dual-branch parallel survey suspends at human gate with exit code 3
    ckpt = data_dir / "survey_ckpt.json"
    p_surv = _run_scholar(
        "survey",
        "--topic",
        "long_context_vs_rag",
        "--data-dir",
        str(data_dir),
        "--checkpoint",
        str(ckpt),
        "--json",
    )
    assert p_surv.returncode == 3, p_surv.stderr
    surv_data = json.loads(p_surv.stdout)
    assert surv_data["status"] == "suspended"
    assert surv_data["live_agent_calls"] == 2  # MethodSynthesizer + EmpiricalSynthesizer
    assert surv_data["open_sandboxes"] == 0
    assert ckpt.exists()

    # 5. Human approval resumes with ZERO re-invocation of the 2 pre-gate synthesizers + 1 blind review!
    p_app = _run_scholar(
        "approve",
        str(ckpt),
        "--choice",
        "branch_empirical",
        "--data-dir",
        str(data_dir),
        "--json",
    )
    assert p_app.returncode == 0, p_app.stderr
    app_data = json.loads(p_app.stdout)
    assert app_data["ok"] is True
    assert app_data["value"] == "branch_empirical"
    assert app_data["replayed_agent_calls"] == 2
    assert app_data["live_agent_calls"] == 1  # BlindReviewer.verify only!
    assert "SURVEY_APPROVED: branch_empirical MERGED: True" in app_data["prints"]

    # 6. Retract one of the conflicting claims -> resolves contradiction and tombstones key
    target_node = conf_data["active_claims"][0]["node_id"]
    p_ret = _run_scholar(
        "retract",
        target_node,
        "--reason",
        "retracted_due_to_benchmark_leakage",
        "--data-dir",
        str(data_dir),
        "--json",
    )
    assert p_ret.returncode == 0, p_ret.stderr

    p_conf2 = _run_scholar("conflicts", "--data-dir", str(data_dir), "--json")
    conf2 = json.loads(p_conf2.stdout)
    assert len(conf2["unresolved_contradictions"]) == 0
    assert len(conf2["tombstones"]) == 1

    # 7. Ingesting a new paper from a local file + lesson on the tombstoned key skips zombie lesson distillation!
    paper_file = tmp_path / "new_paper.md"
    paper_file.write_text("# New Paper\nEvaluates adaptive routing on noisy benchmarks.", encoding="utf-8")
    p_ing = _run_scholar(
        "ingest",
        "--topic",
        "long_context_vs_rag",
        "--paper-id",
        "arXiv:2505.99999",
        "--finding",
        "Adaptive router balances latency and recall",
        "--metric",
        "F1=84.2",
        "--author",
        "Zhang et al.",
        "--file",
        str(paper_file),
        "--lesson",
        "Try to resurrect tombstoned key",
        "--data-dir",
        str(data_dir),
        "--json",
    )
    assert p_ing.returncode == 0, p_ing.stderr
    ing_data = json.loads(p_ing.stdout)
    # Tombstoned key 'long_context_vs_rag' MUST skip lesson distillation (anti-zombie!)
    assert "DISTILLED_INSIGHTS: 0" in ing_data["prints"]

    # 8. Semantic GC runs cleanly and decays lessons
    p_gc = _run_scholar("gc", "--decay-steps", "5", "--data-dir", str(data_dir), "--json")
    assert p_gc.returncode == 0, p_gc.stderr
    gc_data = json.loads(p_gc.stdout)
    assert gc_data["ok"] is True
    assert gc_data["report"]["decayed_count"] >= 1


def test_scholar_lineage_pipeline_from_local_obsidian_kb_e2e(tmp_path):
    # Create a miniature Obsidian vault matching the selfKD schema
    kb_dir = tmp_path / "mini_kb"
    notes_dir = kb_dir / "Ai Note" / "2026"
    claims_dir = kb_dir / "AI Knowledge" / "Claims"
    notes_dir.mkdir(parents=True)
    claims_dir.mkdir(parents=True)

    (claims_dir / "可编辑元智能体承载跨域自我改进能力.md").write_text(
        "---\ntype: claim\n---\n# 可编辑元智能体承载跨域自我改进能力\n\n## 主张\n元智能体可跨域迁移自我改进能力。\n",
        encoding="utf-8",
    )
    (notes_dir / "paper_a.md").write_text(
        '---\ntype: paper\ntitle: "HyperAgents"\ntitle_zh: "HyperAgents 自指智能体"\ncitekey: "zhang2026hyperagents"\n'
        'authors:\n  - "Alice"\nyear: 2026\narxiv_id: "2603.19461"\nurl: "https://arxiv.org/abs/2603.19461"\n'
        'published_at: "2026-03-19"\ntopics:\n  - "[[自我改进]]"\nmethods:\n  - "[[DGM-H]]"\n'
        'claims:\n  - "[[可编辑元智能体承载跨域自我改进能力]]"\n---\n\n'
        "> [!warning] 证据边界\n> 固定任务分布与固定评估协议。\n\n"
        "## 1. 一句话结论\n可编辑元智能体在有限基准上实现跨域改进。\n",
        encoding="utf-8",
    )
    (notes_dir / "paper_b.md").write_text(
        '---\ntype: paper\ntitle: "AIDE2"\ntitle_zh: "AIDE2 递归自改进"\ncitekey: "srikanth2026recursive"\n'
        'authors:\n  - "Bob"\nyear: 2026\narxiv_id: "2609.26457"\nurl: "https://arxiv.org/abs/2609.26457"\n'
        'published_at: "2026-09-22"\ntopics:\n  - "[[自我改进]]"\nmethods:\n  - "[[AIDE2]]"\nclaims: []\n---\n\n'
        "> [!warning] 证据边界\n> 外层 ignition test 未证实加速。\n\n"
        "## 1. 一句话结论\n内层任务提升不等于外层递归自改进能力提升。\n",
        encoding="utf-8",
    )

    data_dir = tmp_path / "lineage_data"
    out_html = tmp_path / "rsi_report.html"
    proc = _run_scholar(
        "lineage",
        "--kb",
        str(kb_dir),
        "--theme",
        "RSI（递归自我改进）+ 智能体",
        "--output",
        str(out_html),
        "--data-dir",
        str(data_dir),
        "--fresh",
        "--json",
    )
    assert proc.returncode == 0, proc.stderr
    summary = json.loads(proc.stdout)
    assert summary["ok"] is True
    assert summary["total_papers_in_memory"] == 2
    assert summary["live_agent_calls"] == 6  # TopicParser + ClusterArchitect + 2 parallel synthesizers + 2 BlindReviewers
    assert summary["open_sandboxes"] == 0
    assert len(summary["witnesses"]) == 2
    assert all(w["verdict"] == "approved" and w["merged"] == "True" for w in summary["witnesses"])
    assert out_html.exists()
    html_body = out_html.read_text(encoding="utf-8")
    assert "RSI（递归自我改进）+ 智能体" in html_body
    assert "2026-03-19" in html_body
    assert "2026-09-22" in html_body
    assert summary["raw_outputs_sha256"] in html_body

