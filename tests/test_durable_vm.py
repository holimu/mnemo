"""Phase 4 tests for Durable Effect Replay VM, parallel branch isolation, and CLI run/resume."""

import json
import subprocess
import sys

from core.backends import MarkdownVaultBackend, SQLiteMemoryBackend
from core.interpreter import resume_checkpoint, run_source
from core.memgraph import MemoryGraph
from core.runtime import DeterministicOfflineProvider, SyncEffectHandler


DURABLE_WORKFLOW = """
memory LabMem {
    rule rules pinned = ["Always require human sign-off on diverging branches"];
    fact facts: DecisionRecord key(topic) {
        topic: string,
        chosen: string,
        author: string
    } on_write(item) {
        requires item.@provenance <= Verified;
    }
    episode trace;
}

agent ProposerA reads [LabMem.rules] writes [LabMem.trace] effects [InvokeModel];
agent ProposerB reads [LabMem.rules] writes [LabMem.trace] effects [InvokeModel];

workflow human_gate(goal: string) -> string effects [InvokeModel, AskHuman] {
    let ctx = view {
        must: LabMem.rules,
        budget: 1024
    };
    let (prop_a, prop_b) = parallel {
        branch_a: { ProposerA.propose(ctx, goal) },
        branch_b: { ProposerB.propose(ctx, goal) }
    };
    let d = diff(prop_a, prop_b, strip_identity = true);
    let decision = perform AskHuman(d);
    let rec = DecisionRecord {
        topic: goal,
        chosen: decision.choice,
        author: "human_reviewer"
    } @ Trusted;
    assert(LabMem.facts, rec);
    print("APPROVED:", decision.choice);
    return decision.choice;
}
"""


def test_durable_suspend_and_resume_never_reinvokes_pre_gate_agents(tmp_path):
    src_file = tmp_path / "gate.mn"
    src_file.write_text(DURABLE_WORKFLOW, encoding="utf-8")
    ckpt_file = tmp_path / "ckpt.json"
    db_file = tmp_path / "mem.sqlite"
    vault_dir = tmp_path / "vault"

    # Shared provider to count REAL invocations across both suspend + resume!
    provider = DeterministicOfflineProvider()

    # 1. First execution suspends at AskHuman with exit code 3
    res1 = run_source(
        DURABLE_WORKFLOW,
        filename=str(src_file),
        entry_args={"goal": "storage_engine"},
        db_path=db_file,
        vault_path=vault_dir,
        checkpoint_path=ckpt_file,
        provider=provider,
        trace_enabled=True,
    )
    assert res1.status == "suspended"
    assert res1.exit_code == 3
    assert res1.open_sandboxes == 0
    assert ckpt_file.exists()
    # Both ProposerA and ProposerB were invoked ONCE each before AskHuman
    assert provider.count_for("ProposerA", "propose") == 1
    assert provider.count_for("ProposerB", "propose") == 1
    assert res1.live_agent_calls == 2
    assert res1.replayed_agent_calls == 0
    # Transactional overlay: DB must NOT contain partial writes while suspended!
    assert len(MemoryGraph(SQLiteMemoryBackend(db_file)).query_facts("LabMem.facts")) == 0

    # Verify hierarchical effect keys in checkpoint journal
    ckpt_json = json.loads(ckpt_file.read_text(encoding="utf-8"))
    journal_keys = list(ckpt_json["journal"].keys())
    assert any("par#1.branch_a#0" in k for k in journal_keys)
    assert any("par#1.branch_b#0" in k for k in journal_keys)

    # 2. Resume with human decision -> replays journal, ZERO duplicate agent calls!
    res2 = resume_checkpoint(
        ckpt_file,
        human_input={"choice": "branch_a"},
        provider=provider,
        trace_enabled=True,
    )
    assert res2.status == "ok"
    assert res2.exit_code == 0
    assert res2.value == "branch_a"
    assert res2.open_sandboxes == 0
    # Strict invariant: pre-gate agents were NEVER called a second time!
    assert provider.count_for("ProposerA", "propose") == 1
    assert provider.count_for("ProposerB", "propose") == 1
    assert res2.live_agent_calls == 0
    assert res2.replayed_agent_calls == 2
    assert "APPROVED: branch_a" in res2.prints

    # Verified committed to BOTH SQLite and MarkdownVault with @Trusted provenance
    g_db = MemoryGraph(SQLiteMemoryBackend(db_file))
    facts = g_db.query_facts("LabMem.facts")
    assert len(facts) == 1
    assert facts[0].payload["chosen"] == "branch_a"
    assert facts[0].provenance == "Trusted"

    g_vault = MemoryGraph(MarkdownVaultBackend(vault_dir))
    assert len(g_vault.query_facts("LabMem.facts")) == 1


def test_two_subprocess_cli_suspend_and_resume_with_trace(tmp_path):
    src_file = tmp_path / "gate_cli.mn"
    src_file.write_text(DURABLE_WORKFLOW, encoding="utf-8")
    ckpt_file = tmp_path / "ckpt_cli.json"
    db_file = tmp_path / "cli.sqlite"
    vault_dir = tmp_path / "cli_vault"

    p1 = subprocess.run(
        [
            sys.executable,
            "mnemo.py",
            "run",
            str(src_file),
            "--db",
            str(db_file),
            "--vault",
            str(vault_dir),
            "--checkpoint",
            str(ckpt_file),
            "--trace",
            "--json",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert p1.returncode == 3
    out1 = json.loads(p1.stdout)
    assert out1["status"] == "suspended"
    assert out1["live_agent_calls"] == 2
    assert out1["open_sandboxes"] == 0

    p2 = subprocess.run(
        [
            sys.executable,
            "mnemo.py",
            "resume",
            str(ckpt_file),
            "--input",
            '{"choice":"branch_b"}',
            "--trace",
            "--json",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert p2.returncode == 0
    out2 = json.loads(p2.stdout)
    assert out2["status"] == "ok"
    assert out2["value"] == "branch_b"
    assert out2["live_agent_calls"] == 0
    assert out2["replayed_agent_calls"] == 2
    assert any(ev["event"] == "agent_invoke" and ev["replayed"] is True for ev in out2["trace"])


def test_sync_effect_handler_completes_without_suspending():
    handler = SyncEffectHandler(handlers={"AskHuman": lambda payload: {"choice": "sync_choice"}})
    res = run_source(DURABLE_WORKFLOW, effect_handler=handler)
    assert res.status == "ok"
    assert res.exit_code == 0
    assert res.value == "sync_choice"


def test_parallel_branch_abort_cleans_sandboxes_and_refunds_carved_budget():
    src = """
    memory LabMem {
        rule rules pinned = ["Validate before merge"];
    }
    agent Reviewer reads [LabMem.rules] effects [InvokeModel];
    tool write_file(path: string, content: string) -> bool caps [fs.rw];

    func blind_review<v, r>(cand: Snapshot<v>, rules: Pinned<r>) -> Witness<v, r> effects [InvokeModel] {
        let ctx = view { must: rules, strip: ["author"] };
        return Reviewer.verify(cand, ctx);
    }

    workflow race(total: Budget) -> bool effects [InvokeModel] {
        let r0 = pin(LabMem.rules);
        let before = total.tokens;
        using sub = carve(total, tokens = 400, calls = 4) {
            let (b1, b2) = split(sub, 0.5);
            let (res_a, res_b) = parallel {
                branch_a: using sb = sandbox(caps = [fs.rw, net.deny], budget = b1) {
                    write_file("solution.py", "print('ok')");
                    commit(sb)
                },
                branch_b: using sb = sandbox(caps = [fs.rw, net.deny], budget = b2) {
                    write_file("bad.py", "crash");
                    abort("branch_b_failed");
                    commit(sb)
                }
            };
            let active = open_sandboxes();
            print("OPEN_SANDBOXES:", active);
            print("BRANCH_B_ABORTED:", res_b.aborted);
            let proof = blind_review(res_a, r0);
            let ok = merge(base = LabMem, cand = res_a, proof = proof);
            print("MERGED:", ok);
        }
        print("BUDGET_BEFORE:", before, "AFTER:", total.tokens);
        return true;
    }
    """
    res = run_source(src, entry_args={"total": {"tokens": 1000, "calls": 10}}, trace_enabled=True)
    assert res.exit_code == 0
    assert res.open_sandboxes == 0
    assert "OPEN_SANDBOXES: 0" in res.prints
    assert "BRANCH_B_ABORTED: True" in res.prints
    assert "MERGED: True" in res.prints
    # Carve took 400, split 200+200 -> 2 write_file calls spent 20 tokens -> 380 refunded!
    assert "BUDGET_BEFORE: 1000 AFTER: 980" in res.prints
