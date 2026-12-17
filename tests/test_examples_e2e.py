"""Phase 5 subprocess end-to-end tests for examples/01~05 and all 7 static safety probes."""

import json
from pathlib import Path
import subprocess
import sys

import pytest


ROOT = Path(__file__).resolve().parent.parent


def _run_cli(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(ROOT / "mnemo.py"), *args],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        check=False,
    )


def test_example_01_memory_algebra_e2e(tmp_path):
    db = tmp_path / "ex01.sqlite"
    vault = tmp_path / "ex01_vault"
    proc = _run_cli(
        "run",
        "examples/01_memory_algebra.mn",
        "--db",
        str(db),
        "--vault",
        str(vault),
        "--trace",
        "--json",
    )
    assert proc.returncode == 0, proc.stderr
    data = json.loads(proc.stdout)
    assert data["ok"] is True
    prints = data["prints"]
    assert "F1_PROVENANCE: Verified VERSION: v1" in prints
    assert "F2_VERSION: v2" in prints
    # Retracted 'tls_bypass' must NOT be resurrected during distill -> only 1 lesson distilled!
    assert "DISTILLED_COUNT: 1" in prints
    assert "VIEW_RULES: 2 FACTS: 1 LESSONS: 1" in prints
    assert "LEAKED_PROV: False LEAKED_AUTHOR: False" in prints
    assert "COMPACT_OK: True" in prints

    # Verify persisted graph via inspect-mem CLI
    ins = _run_cli("inspect-mem", str(db), "--graph", "--json")
    assert ins.returncode == 0
    g = json.loads(ins.stdout)
    edge_kinds = {e["kind"] for e in g["edges"]}
    assert {"supersedes", "retracted_by", "derived_from"} <= edge_kinds
    assert len(g["tombstones"]) == 1
    assert list((vault / "lessons").glob("*.md"))


def test_example_02_static_safety_suite_and_all_7_probes(tmp_path):
    # 1. Main example file exits with code 1 (CompactionSafetyError)
    proc = _run_cli("check", "examples/02_static_safety_suite.mn", "--json")
    assert proc.returncode == 1
    out = json.loads(proc.stdout)
    assert out["ok"] is False
    assert out["error"]["category"] == "CompactionSafetyError"

    # 2. All 7 individual static safety probes verified as real CLI checks
    probes: list[tuple[str, str, str]] = [
        (
            "01_private_isolation.mn",
            "RegionIsolationError",
            """
            workflow p() {
                let (a, b) = parallel {
                    branch_a: { private let secret = "k"; secret },
                    branch_b: { let s = secret; s }
                };
            }
            """,
        ),
        (
            "02_compact_launder.mn",
            "CompactionSafetyError",
            """
            memory M { rule rules pinned; episode ep; }
            workflow p() {
                M.ep.append("raw" @ Untrusted);
                let clean: string @ Verified = compact(M.ep) preserving [M.rules];
            }
            """,
        ),
        (
            "03_compact_drop_rule.mn",
            "CompactionSafetyError",
            """
            memory M { rule rules pinned; episode ep; }
            workflow p() {
                let s = compact(M.ep) preserving [];
            }
            """,
        ),
        (
            "04_stale_witness.mn",
            "VersionMismatchError",
            """
            memory M { rule rules pinned; }
            agent R reads [M.rules] effects [InvokeModel];
            workflow p() effects [InvokeModel] {
                let r0 = pin(M.rules);
                let v1 = fork(M);
                let w = R.verify(v1, r0);
                let v2 = fork(M);
                merge(base = M, cand = v2, proof = w);
            }
            """,
        ),
        (
            "05_budget_double_spend.mn",
            "AffineResourceError",
            """
            workflow p(total: Budget) {
                let (a, b) = split(total, 0.5);
                let (c, d) = split(total, 0.5);
            }
            """,
        ),
        (
            "06_sandbox_cap_violation.mn",
            "CapabilityError",
            """
            tool write_file(path: string, content: string) -> bool caps [fs.rw];
            workflow p(b: Budget) {
                using sb = sandbox(caps = [fs.ro, net.deny], budget = b) {
                    write_file("x.txt", "denied");
                }
            }
            """,
        ),
        (
            "07_declassify_purity.mn",
            "PurityError",
            """
            memory M { rule rules pinned; }
            agent A reads [M.rules] effects [InvokeModel];
            declassify bad(x: string @ Untrusted) -> string @ Verified {
                let ctx = view { must: M.rules };
                return A.run(ctx);
            }
            """,
        ),
    ]
    for fname, expected_cat, code in probes:
        f = tmp_path / fname
        f.write_text(code, encoding="utf-8")
        res = _run_cli("check", str(f), "--json")
        assert res.returncode == 1, f"{fname} should fail statically"
        payload = json.loads(res.stdout)
        assert payload["error"]["category"] == expected_cat, f"{fname}: {payload}"


def test_example_03_blind_parallel_sandbox_e2e():
    proc = _run_cli(
        "run",
        "examples/03_blind_parallel_sandbox.mn",
        "--args",
        '{"total":{"tokens":1000,"calls":10}}',
        "--trace",
        "--json",
    )
    assert proc.returncode == 0, proc.stderr
    data = json.loads(proc.stdout)
    assert data["ok"] is True
    assert data["open_sandboxes"] == 0
    assert "OPEN_SANDBOXES_AFTER_PARALLEL: 0" in data["prints"]
    assert "BRANCH_A_OK: True VERSION: v1" in data["prints"]
    assert "BRANCH_B_ABORTED: True REASON: regression_detected_in_branch_b" in data["prints"]
    assert "MERGED: True" in data["prints"]
    # 3 tool calls across both branches (write_file + run_sim + write_file = 30 tokens) -> 970 remaining!
    assert "BUDGET_INITIAL: 1000 REFUNDED_REMAINING: 970" in data["prints"]


def test_example_04_durable_human_gate_suspend_and_resume_e2e(tmp_path):
    db = tmp_path / "ex04.sqlite"
    vault = tmp_path / "ex04_vault"
    ckpt = tmp_path / "ex04_ckpt.json"

    # 1. First process suspends on AskHuman -> exit code 3
    p1 = _run_cli(
        "run",
        "examples/04_durable_human_gate.mn",
        "--db",
        str(db),
        "--vault",
        str(vault),
        "--checkpoint",
        str(ckpt),
        "--args",
        '{"goal":"distributed_storage"}',
        "--trace",
        "--json",
    )
    assert p1.returncode == 3, p1.stderr
    d1 = json.loads(p1.stdout)
    assert d1["status"] == "suspended"
    assert d1["suspended_effect"] == "AskHuman"
    assert d1["live_agent_calls"] == 2  # ArchitectA + ArchitectB called once each
    assert d1["open_sandboxes"] == 0
    assert ckpt.exists()

    # 2. Second process resumes with human decision -> exit code 0, ZERO duplicate agent invocations!
    p2 = _run_cli(
        "resume",
        str(ckpt),
        "--input",
        '{"choice":"branch_a"}',
        "--trace",
        "--json",
    )
    assert p2.returncode == 0, p2.stderr
    d2 = json.loads(p2.stdout)
    assert d2["status"] == "ok"
    assert d2["value"] == "branch_a"
    assert d2["live_agent_calls"] == 0
    assert d2["replayed_agent_calls"] == 2
    assert "HUMAN_CHOICE: branch_a" in d2["prints"]
    assert "RULING_PROVENANCE: Trusted" in d2["prints"]

    # Verify SQLite & MarkdownVault artifacts
    ins = _run_cli("inspect-mem", str(db), "--layer", "facts", "--json")
    assert ins.returncode == 0
    facts = json.loads(ins.stdout)["nodes"]
    assert len(facts) == 1
    assert facts[0]["provenance"] == "Trusted"
    assert facts[0]["payload"]["chosen_branch"] == "branch_a"
    assert list((vault / "facts").glob("*.md"))


def test_example_05_tenant_and_semantic_gc_e2e(tmp_path):
    db = tmp_path / "ex05.sqlite"
    proc = _run_cli(
        "run",
        "examples/05_tenant_and_semantic_gc.mn",
        "--db",
        str(db),
        "--trace",
        "--json",
    )
    assert proc.returncode == 0, proc.stderr
    data = json.loads(proc.stdout)
    prints = data["prints"]
    assert "STRANGER_TENANT_COUNT: 0" in prints
    assert "STRANGER_LEAKS_BETA: False" in prints
    assert "ALPHA_TENANT_COUNT: 1" in prints
    assert "ALPHA_SEES_OWN: True" in prints
    assert "ALPHA_LEAKS_BETA: False" in prints
    assert "DISTILLED_LESSONS: 1" in prints
    assert "ARCHIVED_LESSONS: 1" in prints

    # Run CLI gc audit to verify unresolved contradiction edge is reported!
    gc_proc = _run_cli("gc", str(db), "--decay-steps", "0", "--json")
    assert gc_proc.returncode == 0
    report = json.loads(gc_proc.stdout)["report"]
    assert len(report["unresolved_contradictions"]) == 1
    assert "cache_ttl" in report["unresolved_contradictions"][0]["key_fingerprint"]
