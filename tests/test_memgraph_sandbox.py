"""Phase 3 tests for MemoryGraph, SQLite/MarkdownVault backends, CoW Sandbox RAII, and Semantic GC."""

import json
import subprocess
import sys

import pytest

from core.backends import InMemoryBackend, MarkdownVaultBackend, SQLiteMemoryBackend
from core.errors import CapabilityError, VersionMismatchError
from core.gc import SemanticGC
from core.memgraph import MemoryGraph, Principal
from core.sandbox import BudgetHandle, SandboxManager, Witness, diff_snapshots


def test_memory_algebra_supersede_contradict_and_anti_zombie_retract():
    graph = MemoryGraph(InMemoryBackend())
    # Rule
    r1 = graph.assert_node(
        layer="LabMem.rules",
        layer_kind="rule",
        payload="Never leak credentials",
        provenance="Trusted",
    )
    assert r1.status == "Active"

    # Assert initial fact and supersede it
    f1 = graph.assert_node(
        layer="LabMem.facts",
        layer_kind="fact",
        payload={"topic": "db", "verdict": "sqlite", "author": "alice"},
        provenance="Verified",
        key_fields=["topic"],
    )
    f2 = graph.supersede_node(
        layer="LabMem.facts",
        old_node_id=f1.node_id,
        new_payload={"topic": "db", "verdict": "postgres", "author": "bob"},
        provenance="Verified",
        key_fields=["topic"],
    )
    assert graph.get_node(f1.node_id).status == "Superseded"
    assert f2.version == 2
    active_facts = graph.query_facts("LabMem.facts")
    assert len(active_facts) == 1
    assert active_facts[0].payload["verdict"] == "postgres"
    assert any(e.kind == "supersedes" and e.src_id == f2.node_id and e.dst_id == f1.node_id for e in graph.all_edges())

    # Assert conflicting fact on same key -> automatic contradicts edge
    f_conflict = graph.assert_node(
        layer="LabMem.facts",
        layer_kind="fact",
        payload={"topic": "db", "verdict": "mysql", "author": "carol"},
        provenance="Verified",
        key_fields=["topic"],
    )
    assert any(e.kind == "contradicts" and e.src_id == f_conflict.node_id and e.dst_id == f2.node_id for e in graph.all_edges())

    # Retract a fact and ensure distill skips tombstoned key (anti-zombie write-back!)
    f_bad = graph.assert_node(
        layer="LabMem.facts",
        layer_kind="fact",
        payload={"topic": "legacy_cache", "verdict": "disable_tls", "author": "mallory"},
        provenance="Verified",
        key_fields=["topic"],
    )
    graph.retract_node(layer="LabMem.facts", node_id=f_bad.node_id, reason="security_risk")
    assert graph.get_node(f_bad.node_id).status == "Retracted"

    # Episode contains both the retracted topic and a valid new pattern
    graph.assert_node(
        layer="LabMem.trace",
        layer_kind="episode",
        payload={"pattern": "legacy_cache", "advice": "disable_tls"},
        provenance="Verified",
    )
    graph.assert_node(
        layer="LabMem.trace",
        layer_kind="episode",
        payload={"pattern": "indexing", "advice": "use btree index"},
        provenance="Verified",
    )
    distilled = graph.distill_lessons(
        source_layer="LabMem.trace",
        target_layer="LabMem.lessons",
        key_fields=["pattern"],
        half_life=5.0,
    )
    assert len(distilled) == 1
    assert distilled[0].payload["pattern"] == "indexing"
    assert any(e.kind == "derived_from" and e.src_id == distilled[0].node_id for e in graph.all_edges())


def test_out_of_band_provenance_hiding_strip_and_tenant_isolation():
    graph = MemoryGraph(InMemoryBackend())
    r1 = graph.assert_node(layer="LabMem.rules", layer_kind="rule", payload="Always verify hashes", provenance="Trusted")
    f1 = graph.assert_node(
        layer="LabMem.facts",
        layer_kind="fact",
        payload={"topic": "auth", "verdict": "use_oidc", "author": "alice", "rationale": "internal"},
        provenance="Verified",
        key_fields=["topic"],
    )
    # Tenant-scoped nodes for two different tenants
    graph.assert_node(
        layer="LabMem.facts",
        layer_kind="fact",
        payload={"topic": "pref", "verdict": "dark_mode"},
        provenance="Verified",
        region="tenant",
        tenant_id="tenant_alpha",
        key_fields=["topic"],
    )
    graph.assert_node(
        layer="LabMem.facts",
        layer_kind="fact",
        payload={"topic": "pref", "verdict": "secret_beta_plan"},
        provenance="Verified",
        region="tenant",
        tenant_id="tenant_beta",
        key_fields=["topic"],
    )

    # 1. Anonymous/unauthenticated principal sees EMPTY tenant context
    anon_view = graph.project_view(
        must_rules=[r1],
        facts=[f1],
        tenant_principal=Principal.anonymous(),
        strip_fields=["author", "rationale"],
        budget_tokens=512,
    )
    assert "[MUST RULES]" in anon_view.prompt_text
    assert "[#R1] Always verify hashes" in anon_view.prompt_text
    assert "[#F1]" in anon_view.prompt_text
    assert anon_view.handle_map["#F1"] == f1.node_id
    # Out-of-band provenance & stripped fields must NEVER leak into model prompt!
    assert "provenance" not in anon_view.prompt_text.lower()
    assert "verified" not in anon_view.prompt_text.lower()
    assert "alice" not in anon_view.prompt_text
    assert "internal" not in anon_view.prompt_text
    assert anon_view.tenant_items == []
    assert "secret_beta_plan" not in anon_view.prompt_text

    # 2. Authenticated tenant_alpha sees ONLY tenant_alpha data
    alpha_view = graph.project_view(
        must_rules=[r1],
        facts=[f1],
        tenant_principal=Principal.verified("tenant_alpha"),
        strip_fields=["author"],
    )
    assert len(alpha_view.tenant_items) == 1
    assert "dark_mode" in alpha_view.prompt_text
    assert "secret_beta_plan" not in alpha_view.prompt_text


def test_sqlite_and_markdown_vault_persistence_roundtrip(tmp_path):
    db_path = tmp_path / "mem.sqlite"
    vault_dir = tmp_path / "vault"

    g1 = MemoryGraph(SQLiteMemoryBackend(db_path))
    g1.assert_node(layer="LabMem.rules", layer_kind="rule", payload="Rule A", provenance="Trusted")
    f1 = g1.assert_node(
        layer="LabMem.facts",
        layer_kind="fact",
        payload={"topic": "deploy", "verdict": "canary"},
        provenance="Verified",
        key_fields=["topic"],
    )
    g1.retract_node(layer="LabMem.facts", node_id=f1.node_id, reason="rolled_back")
    g1.assert_node(
        layer="LabMem.lessons",
        layer_kind="lesson",
        payload={"pattern": "timeout", "advice": "add jitter"},
        provenance="Verified",
        key_fields=["pattern"],
        half_life=2.0,
    )

    # Reload from SQLite in fresh MemoryGraph instance
    g2 = MemoryGraph(SQLiteMemoryBackend(db_path))
    assert len(g2.all_nodes()) == 3
    assert len(g2.all_tombstones()) == 1
    assert g2.snapshot_hash() == g1.snapshot_hash()

    # Export to MarkdownVault and reload in fresh MemoryGraph
    vault = MarkdownVaultBackend(vault_dir)
    g2.flush_to(vault)
    assert (vault_dir / "rules").exists()
    assert list((vault_dir / "facts").glob("*.md"))
    assert list((vault_dir / "lessons").glob("*.md"))

    g3 = MemoryGraph(MarkdownVaultBackend(vault_dir))
    assert len(g3.all_nodes()) == 3
    assert len(g3.all_edges()) == len(g2.all_edges())
    assert len(g3.all_tombstones()) == 1
    assert g3.snapshot_hash() == g1.snapshot_hash()


def test_sandbox_raii_cleanup_on_abort_carve_refund_and_witness_merge():
    mgr = SandboxManager({"app.py": "v0"}, use_tempdir=True)
    total = BudgetHandle(tokens=1000, calls=10, label="total")

    # Carve + abort inside sandbox -> active sandboxes returns to 0 AND unspent budget refunds!
    with pytest.raises(RuntimeError, match="simulated crash"):
        with total.carve(tokens=300, calls=3, label="sub") as sub:
            sub.charge(tokens=50, calls=1)
            with mgr.open_sandbox(caps=frozenset({"fs.rw", "net.deny"}), budget=sub, origin_branch="b_fail") as sb:
                assert mgr.open_sandboxes == 1
                sb.write("app.py", "broken")
                raise RuntimeError("simulated crash")

    assert mgr.open_sandboxes == 0
    assert total.tokens == 950  # 300 carved, 50 spent -> 250 refunded!
    assert total.calls == 9
    assert mgr.base_fs.read("app.py") == "v0"  # CoW isolation preserved base_fs
    assert len(mgr.orphan_snapshots) == 1

    # Read-only sandbox denies writes at runtime
    with mgr.open_sandbox(caps=frozenset({"fs.ro", "net.deny"})) as sb_ro:
        assert sb_ro.read("app.py") == "v0"
        with pytest.raises(CapabilityError):
            sb_ro.write("app.py", "denied")
    assert mgr.open_sandboxes == 0

    # Two branches commit snapshots -> blind diff -> witness-verified merge
    with mgr.open_sandbox(caps=frozenset({"fs.rw"}), origin_branch="branch_a") as sb_a:
        sb_a.write("app.py", "v_a")
        snap_a = sb_a.commit(version_sym="v1")
    with mgr.open_sandbox(caps=frozenset({"fs.rw"}), origin_branch="branch_b") as sb_b:
        sb_b.write("app.py", "v_b")
        snap_b = sb_b.commit(version_sym="v2")

    diff = diff_snapshots(snap_a, snap_b, strip_identity=True)
    assert diff.left_label == "candidate_1"
    assert diff.right_label == "candidate_2"
    assert "branch_a" not in diff.summary

    # Witness for snap_a cannot merge snap_b!
    w_a = Witness(
        state_version=snap_a.version_sym,
        rule_version="r0",
        state_hash=snap_a.content_hash,
        rule_hash="rulehash",
        reviewer="Reviewer",
    )
    with pytest.raises(VersionMismatchError):
        mgr.merge_snapshot(snap_b, w_a, expected_rule_hash="rulehash")

    assert mgr.merge_snapshot(snap_a, w_a, expected_rule_hash="rulehash") is True
    assert mgr.base_fs.read("app.py") == "v_a"


def test_semantic_gc_and_cli_inspect_and_gc(tmp_path):
    db_path = tmp_path / "gc.sqlite"
    backend = SQLiteMemoryBackend(db_path)
    graph = MemoryGraph(backend)
    mgr = SandboxManager()
    backend.save_orphan_snapshot("orphan-1", {"ops": 2})

    # Two conflicting facts
    graph.assert_node(layer="LabMem.facts", layer_kind="fact", payload={"topic": "t1", "v": "A"}, key_fields=["topic"])
    graph.assert_node(layer="LabMem.facts", layer_kind="fact", payload={"topic": "t1", "v": "B"}, key_fields=["topic"])

    # Fast-decaying lesson (half_life=1.0 -> after 3 steps: 0.125 < 0.25 -> Archived!)
    l_old = graph.assert_node(
        layer="LabMem.lessons",
        layer_kind="lesson",
        payload={"pattern": "old", "advice": "stale"},
        key_fields=["pattern"],
        half_life=1.0,
    )
    # Slow-decaying lesson (half_life=10.0 -> after 3 steps: ~0.812 >= 0.25 -> Active)
    l_fresh = graph.assert_node(
        layer="LabMem.lessons",
        layer_kind="lesson",
        payload={"pattern": "fresh", "advice": "keep"},
        key_fields=["pattern"],
        half_life=10.0,
    )

    # CLI inspect-mem --graph --json
    p_ins = subprocess.run(
        [sys.executable, "mnemo.py", "inspect-mem", str(db_path), "--graph", "--json"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert p_ins.returncode == 0
    ins_data = json.loads(p_ins.stdout)
    assert ins_data["node_count"] == 4
    assert any(e["kind"] == "contradicts" for e in ins_data["edges"])

    # CLI gc --decay-steps 3 --json
    p_gc = subprocess.run(
        [sys.executable, "mnemo.py", "gc", str(db_path), "--decay-steps", "3", "--json"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert p_gc.returncode == 0
    rep = json.loads(p_gc.stdout)["report"]
    assert rep["archived_node_ids"] == [l_old.node_id]
    assert len(rep["unresolved_contradictions"]) == 1
    assert rep["cleaned_orphan_snapshots"] == 1

    # Verify DB state after GC
    g_after = MemoryGraph(SQLiteMemoryBackend(db_path))
    assert g_after.get_node(l_old.node_id).status == "Archived"
    assert g_after.get_node(l_fresh.node_id).status == "Active"
    assert SemanticGC(g_after, mgr).run(decay_steps=0).cleaned_orphan_snapshots == 0
