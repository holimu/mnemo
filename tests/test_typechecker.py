"""Phase 2 tests for SecurityLattice and Mnemo static type & safety checker."""

import json
import subprocess
import sys

import pytest

from core.errors import (
    AffineResourceError,
    CapabilityError,
    CompactionSafetyError,
    LatticeError,
    MemoryAccessError,
    MemorySchemaError,
    PurityError,
    RegionIsolationError,
    ResourceEscapeError,
    UnhandledEffectError,
    VersionMismatchError,
)
from core.lattice import SecurityLattice
from core.typechecker import check_source


# ---------------------------------------------------------------------------
# Lattice algebra tests
# ---------------------------------------------------------------------------


def test_default_lattice_order_and_join():
    lat = SecurityLattice.default()
    assert lat.bottom == "Trusted"
    assert lat.top == "Untrusted"
    assert lat.leq("Trusted", "Verified")
    assert lat.leq("Verified", "Untrusted")
    assert not lat.leq("Untrusted", "Verified")
    assert lat.join("Trusted", "Empirical") == "Empirical"
    assert lat.join("Verified", "Untrusted") == "Untrusted"


def test_custom_diamond_lattice_valid():
    src = """
    lattice Diamond {
        Trusted < Internal < Untrusted;
        Trusted < External < Untrusted;
    }
    const X: int = 1;
    """
    res = check_source(src)
    assert res.lattice.join("Internal", "External") == "Untrusted"
    assert res.lattice.bottom == "Trusted"


def test_lattice_rejects_cycle():
    src = """
    lattice BadCycle {
        A < B < C < A;
    }
    """
    with pytest.raises(LatticeError) as exc:
        check_source(src)
    assert "cycle" in exc.value.message.lower()


def test_lattice_rejects_multiple_bottoms_and_ambiguous_lub():
    with pytest.raises(LatticeError):
        SecurityLattice("TwoBottoms", ["A", "B", "Top"], [("A", "Top"), ("B", "Top")])

    with pytest.raises(LatticeError):
        # A, B both have two incomparable minimal upper bounds U1 and U2
        SecurityLattice(
            "NoUniqueLub",
            ["Bot", "A", "B", "U1", "U2", "Top"],
            [
                ("Bot", "A"),
                ("Bot", "B"),
                ("A", "U1"),
                ("A", "U2"),
                ("B", "U1"),
                ("B", "U2"),
                ("U1", "Top"),
                ("U2", "Top"),
            ],
        )


# ---------------------------------------------------------------------------
# All 7+ static safety rejections
# ---------------------------------------------------------------------------


def test_reject_private_memory_cross_branch_isolation():
    src = """
    workflow leak_private() {
        let (a, b) = parallel {
            branch_a: {
                private let secret_a = "token-123";
                secret_a
            },
            branch_b: {
                let stolen = secret_a;
                stolen
            }
        };
    }
    """
    with pytest.raises(RegionIsolationError) as exc:
        check_source(src, "priv.mn")
    assert exc.value.code == "E2004"
    assert "branch_a" in exc.value.message


def test_reject_agent_reading_unauthorized_or_private_layer():
    src = """
    memory private VaultMem {
        rule rules pinned;
    }
    agent Intruder reads [VaultMem.rules] effects [InvokeModel];
    """
    with pytest.raises(RegionIsolationError):
        check_source(src)

    src_perm = """
    memory LabMem {
        rule rules pinned;
        fact facts: Claim key(topic) { topic: string, verdict: string }
    }
    agent Limited reads [LabMem.rules] effects [InvokeModel];
    workflow w() effects [InvokeModel] {
        let ctx = view {
            must: LabMem.rules,
            facts: LabMem.facts.active(topic == "db")
        };
        Limited.run(ctx);
    }
    """
    with pytest.raises(MemoryAccessError) as exc:
        check_source(src_perm)
    assert "LabMem.facts" in exc.value.message


def test_reject_compact_provenance_laundering():
    src = """
    memory LabMem {
        rule rules pinned;
        episode trace;
    }
    workflow launder() {
        LabMem.trace.append("untrusted web input" @ Untrusted);
        let clean: string @ Verified = compact(LabMem.trace) preserving [LabMem.rules];
    }
    """
    with pytest.raises(CompactionSafetyError) as exc:
        check_source(src)
    assert "non-amplification" in exc.value.message.lower()


def test_reject_compact_missing_pinned_rule():
    src = """
    memory LabMem {
        rule rules pinned;
        episode trace;
    }
    workflow drop_rule() {
        let s = compact(LabMem.trace) preserving [];
    }
    """
    with pytest.raises(CompactionSafetyError) as exc:
        check_source(src)
    assert "LabMem.rules" in exc.value.message


def test_reject_stale_witness_version_mismatch():
    src = """
    memory LabMem {
        rule rules pinned;
    }
    agent Reviewer reads [LabMem.rules] effects [InvokeModel];

    func blind_review<v, r>(cand: Snapshot<v>, rules: Pinned<r>) -> Witness<v, r> effects [InvokeModel] {
        let ctx = view { must: rules };
        return Reviewer.verify(cand, ctx);
    }

    workflow stale_merge() effects [InvokeModel] {
        let r0 = pin(LabMem.rules);
        let v1 = fork(LabMem);
        let proof = blind_review(v1, r0);
        let v2 = fork(LabMem);
        merge(base = LabMem, cand = v2, proof = proof);
    }
    """
    with pytest.raises(VersionMismatchError) as exc:
        check_source(src)
    assert exc.value.code == "E2011"
    assert "v2" in (exc.value.expected or "")
    assert "v1" in (exc.value.actual or "")


def test_reject_affine_budget_double_spend():
    src = """
    workflow double_spend(total: Budget) {
        let (b1, b2) = split(total, 0.5);
        let (b3, b4) = split(total, 0.5);
    }
    """
    with pytest.raises(AffineResourceError) as exc:
        check_source(src)
    assert exc.value.code == "E2010"


def test_reject_frozen_parent_budget_inside_carve():
    src = """
    workflow bad_borrow(total: Budget) {
        using sub = carve(total, tokens = 100, calls = 1) {
            let (a, b) = split(total, 0.5);
        }
    }
    """
    with pytest.raises(AffineResourceError) as exc:
        check_source(src)
    assert "borrowed" in exc.value.message.lower()


def test_reject_sandbox_capability_violation_and_escape():
    src_cap = """
    tool write_file(path: string, content: string) -> bool caps [fs.rw];
    workflow bad_cap(b: Budget) {
        using sb = sandbox(caps = [fs.ro, net.deny], budget = b) {
            write_file("out.txt", "boom");
        }
    }
    """
    with pytest.raises(CapabilityError) as exc:
        check_source(src_cap)
    assert "fs.rw" in exc.value.message

    src_escape = """
    workflow escape_sb(b: Budget) -> Sandbox {
        using sb = sandbox(caps = [fs.ro], budget = b) {
            return sb;
        }
    }
    """
    with pytest.raises(ResourceEscapeError) as exc:
        check_source(src_escape)
    assert exc.value.code == "E2008"


def test_reject_impure_declassify_guard():
    src = """
    memory LabMem {
        rule rules pinned;
    }
    agent Helper reads [LabMem.rules] effects [InvokeModel];
    declassify bad_guard(x: string @ Untrusted) -> string @ Verified {
        let ctx = view { must: LabMem.rules };
        let res = Helper.run(ctx);
        return res;
    }
    """
    with pytest.raises(PurityError) as exc:
        check_source(src)
    assert exc.value.code == "E2007"


def test_reject_unhandled_effect():
    src = """
    workflow no_effect() {
        let d = perform AskHuman("approve?");
    }
    """
    with pytest.raises(UnhandledEffectError) as exc:
        check_source(src)
    assert "AskHuman" in exc.value.message


def test_reject_invalid_memory_schema_and_on_write_provenance():
    src_key = """
    memory BadMem {
        fact facts: Claim key(nonexistent) {
            topic: string,
            verdict: string
        }
    }
    """
    with pytest.raises(MemorySchemaError):
        check_source(src_key)

    src_strip = """
    memory LabMem {
        fact facts: Claim key(topic) {
            topic: string,
            verdict: string
        }
    }
    workflow bad_view() {
        let ctx = view {
            facts: LabMem.facts.active(topic == "db"),
            strip: ["does_not_exist"]
        };
    }
    """
    with pytest.raises(MemorySchemaError):
        check_source(src_strip)

    src_on_write = """
    memory LabMem {
        fact facts: Claim key(topic) {
            topic: string,
            verdict: string
        } on_write(item) {
            requires item.@provenance <= Verified;
        }
    }
    workflow bad_write() {
        assert(LabMem.facts, Claim { topic: "db", verdict: "raw" } @ Untrusted);
    }
    """
    with pytest.raises(MemoryAccessError):
        check_source(src_on_write)


# ---------------------------------------------------------------------------
# Positive end-to-end static check & CLI check --json
# ---------------------------------------------------------------------------


def test_positive_full_program_with_carve_declassify_and_version_polymorphism():
    src = """
    lattice Trust { Trusted < Verified < Empirical < Untrusted; }

    memory LabMem {
        rule rules pinned = ["Never leak credentials"];
        fact facts: Claim key(topic) {
            topic: string,
            verdict: string,
            author: string
        } on_write(item) {
            requires item.@provenance <= Verified;
        }
        lesson lessons: Insight key(pattern) {
            pattern: string,
            advice: string
        } half_life(7);
        episode trace;
    }

    agent Reviewer reads [LabMem.rules, LabMem.facts, LabMem.lessons]
                   writes [LabMem.trace]
                   effects [InvokeModel];

    tool write_file(path: string, content: string) -> bool caps [fs.rw];

    declassify validate_claim(c: Claim @ Untrusted) -> Claim @ Verified {
        requires c.verdict != "";
        return c;
    }

    func blind_review<v, r>(
        cand: Snapshot<v>,
        rules: Pinned<r>,
        goal: string
    ) -> Witness<v, r> effects [InvokeModel] {
        let ctx = view {
            must:   rules,
            recall: LabMem.lessons.query(goal, top_k = 3),
            facts:  LabMem.facts.active(topic == goal),
            strip:  ["author"],
            budget: 2048
        };
        return Reviewer.verify(cand, ctx);
    }

    workflow main(goal: string, total: Budget) -> bool effects [InvokeModel, AskHuman] {
        let r0 = pin(LabMem.rules);
        let raw = Claim { topic: goal, verdict: "postgres", author: "alice" } @ Untrusted;
        let verified = validate_claim(raw);
        let ref1 = assert(LabMem.facts, verified);

        // Scoped borrow via carve unfreezes total after block exits
        for step in ["s1", "s2"] {
            using sub = carve(total, tokens = 100, calls = 1) {
                using sb = sandbox(caps = [fs.rw, net.deny], budget = sub) {
                    write_file("step.txt", step);
                }
            }
        }

        let (b1, b2) = split(total, 0.5);
        let (snap_a, snap_b) = parallel {
            branch_a: using sb = sandbox(caps = [fs.rw, net.deny], budget = b1) {
                private let draft = "a";
                write_file("patch.txt", draft);
                commit(sb)
            },
            branch_b: using sb = sandbox(caps = [fs.rw, net.deny], budget = b2) {
                write_file("patch.txt", "b");
                commit(sb)
            }
        };
        let d = diff(snap_a, snap_b, strip_identity = true);
        let decision = perform AskHuman(d);
        let proof = blind_review(snap_a, r0, goal);
        return merge(base = LabMem, cand = snap_a, proof = proof);
    }
    """
    res = check_source(src, "positive.mn")
    assert res.lattice.name == "Trust"
    assert "LabMem" in res.memories
    assert "blind_review" in res.callables


def test_cli_check_json_pass_and_fail(tmp_path):
    ok_file = tmp_path / "ok.mn"
    ok_file.write_text("const A: int = 1;\n", encoding="utf-8")
    p1 = subprocess.run(
        [sys.executable, "mnemo.py", "check", str(ok_file), "--json"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert p1.returncode == 0
    assert json.loads(p1.stdout)["ok"] is True

    bad_file = tmp_path / "bad.mn"
    bad_file.write_text("workflow w() { let x = perform AskHuman(\"hi\"); }\n", encoding="utf-8")
    p2 = subprocess.run(
        [sys.executable, "mnemo.py", "check", str(bad_file), "--json"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert p2.returncode == 1
    out = json.loads(p2.stdout)
    assert out["ok"] is False
    assert out["error"]["category"] == "UnhandledEffectError"
    assert out["error"]["code"] == "E2012"
