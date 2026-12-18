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
