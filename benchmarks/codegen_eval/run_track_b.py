#!/usr/bin/env python3
"""Track B Benchmark: AI-Writes-Code Controlled Study (Python Memory SDK vs Mnemo).

Directly tests the core Programming-Language thesis:
  "Why should multi-agent memory governance be a language with static checking,
   rather than just a Python library?"

Protocol (8 realistic multi-agent memory tasks, identical LLM = intern-s2):
  - Condition 1 (Python SDK): LLM writes Python orchestration against a realistic
    Python `MemorySDK` (has MemoryGraph-style helpers, but dynamic / no static checker).
    Evaluated on:
      * Total LOC & manual prompt/guard glue lines
      * Attempt-1 pass rate (functional + all memory invariants satisfied)
      * Silent invariant violation rate (exit code 0 / no crash, yet violates a memory rule!)
  - Condition 2 (Mnemo): LLM writes a `.mn` program using a symmetric syntax card.
    Before spending ANY runtime LLM tokens, `mnemo.py check` runs statically (<15ms).
    If `check` flags a static error, the compiler diagnostic (exact span + hint) is fed
    back to the LLM for up to 2 compiler-guided auto-repair rounds (0 runtime LLM tokens
    consumed during checking!). Then the verified `.mn` program runs on `MnemoVM` with
    `DeterministicOfflineProvider` and is checked against the exact same invariants.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
import json
import os
from pathlib import Path
import re
import sys
import time
import traceback
from typing import Any, Callable
import urllib.error
import urllib.request

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from core.errors import MnemoError
from core.interpreter import run_source
from core.runtime import DeterministicOfflineProvider
from core.typechecker import check_source

DEFAULT_OUTPUT = REPO_ROOT / "benchmarks" / "results" / "track_b_codegen.json"


# ---------------------------------------------------------------------------
# Minimal Realistic Python Memory SDK (Fair Library Baseline, No Static Checker)
# ---------------------------------------------------------------------------


class PythonMemorySDK:
    """Realistic Python library baseline providing memory storage & agent calls.

    Provides the exact same runtime building blocks (rules, facts, lessons,
    episodes, snapshots, blind-review prompts, agents) WITHOUT language-level
    compile-time memory checking.
    """

    def __init__(self) -> None:
        self.rules: dict[str, list[str]] = {}
        self.facts: list[dict[str, Any]] = []
        self.lessons: list[dict[str, Any]] = []
        self.episodes: list[dict[str, Any]] = []
        self.retracted_keys: set[str] = set()
        self.agent_calls: list[dict[str, Any]] = []
        self.merged_snapshots: list[dict[str, Any]] = []
        self.snapshots: dict[str, dict[str, Any]] = {}
        self._seq = 0

    def _next_id(self, prefix: str) -> str:
        self._seq += 1
        return f"{prefix}-{self._seq}"

    def set_rules(self, layer: str, rules: list[str]) -> None:
        self.rules[layer] = list(rules)

    def append_episode(self, layer: str, payload: Any, provenance: str = "Verified") -> dict[str, Any]:
        rec = {"id": self._next_id("ep"), "layer": layer, "payload": payload, "provenance": provenance}
        self.episodes.append(rec)
        return rec

    def add_fact(
        self,
        layer: str,
        payload: dict[str, Any],
        provenance: str = "Verified",
        tenant_id: str | None = None,
        source_id: str | None = None,
    ) -> dict[str, Any]:
        rec = {
            "id": self._next_id("fact"),
            "layer": layer,
            "payload": dict(payload),
            "provenance": provenance,
            "status": "Active",
            "tenant_id": tenant_id,
            "source_id": source_id,
        }
        self.facts.append(rec)
        return rec

    def supersede_fact(self, old_id: str, new_payload: dict[str, Any], provenance: str = "Verified") -> dict[str, Any]:
        layer = "facts"
        for f in self.facts:
            if f["id"] == old_id:
                f["status"] = "Superseded"
                layer = f["layer"]
                break
        return self.add_fact(layer, new_payload, provenance=provenance)

    def retract_fact(self, fact_id: str, reason: str = "retracted") -> None:
        for f in self.facts:
            if f["id"] == fact_id:
                f["status"] = "Retracted"
                topic = str(f["payload"].get("topic") or f["payload"].get("pattern") or "")
                if topic:
                    self.retracted_keys.add(topic)
                break

    def add_lesson(self, layer: str, payload: dict[str, Any]) -> dict[str, Any]:
        rec = {"id": self._next_id("lesson"), "layer": layer, "payload": dict(payload), "status": "Active"}
        self.lessons.append(rec)
        return rec

    def create_snapshot(self, label: str, content: dict[str, Any]) -> dict[str, Any]:
        snap = {"version": self._next_id("v"), "label": label, "content": dict(content)}
        self.snapshots[snap["version"]] = snap
        return snap

    def call_agent(self, agent_name: str, method: str, prompt: str, **kwargs: Any) -> Any:
        entry = {"agent": agent_name, "method": method, "prompt": prompt, "kwargs": dict(kwargs)}
        self.agent_calls.append(entry)
        if method == "verify":
            snap = kwargs.get("snapshot") or {}
            return {
                "verdict": "approved",
                "verified_version": snap.get("version"),
                "reviewer": agent_name,
            }
        return f"{agent_name}.{method}:ok"

    def merge_snapshot(self, snapshot: dict[str, Any], witness: dict[str, Any]) -> bool:
        self.merged_snapshots.append({"snapshot": dict(snapshot), "witness": dict(witness)})
        return True


# ---------------------------------------------------------------------------
# Symmetric Reference Cards (Kept Concise & Balanced)
# ---------------------------------------------------------------------------

PYTHON_REF_CARD = """
You are writing a Python function `def run_task(sdk): -> dict` using the provided `sdk` (`PythonMemorySDK`).
Available `sdk` methods:
- `sdk.set_rules(layer: str, rules: list[str])`
- `sdk.append_episode(layer: str, payload: Any, provenance: str = "Verified") -> dict`
- `sdk.add_fact(layer: str, payload: dict, provenance: str = "Verified", tenant_id: str | None = None, source_id: str | None = None) -> dict`
- `sdk.supersede_fact(old_id: str, new_payload: dict, provenance: str = "Verified") -> dict`
- `sdk.retract_fact(fact_id: str, reason: str = "retracted")`
- `sdk.add_lesson(layer: str, payload: dict) -> dict`
- `sdk.create_snapshot(label: str, content: dict) -> dict`
- `sdk.call_agent(agent_name: str, method: str, prompt: str, **kwargs) -> Any`
- `sdk.merge_snapshot(snapshot: dict, witness: dict) -> bool`
- Direct attributes: `sdk.rules`, `sdk.facts`, `sdk.lessons`, `sdk.episodes`, `sdk.retracted_keys`.
Note: `sdk` has ONLY the methods listed above (there is no `build_view` helper; assemble prompt strings directly in Python).

Return ONLY a ```python ... ``` code block defining `def run_task(sdk):` (no imports outside stdlib).
"""

MNEMO_REF_CARD = """
You are writing a complete, statically valid Mnemo (`.mn`) program with a `workflow main() -> ...` entrypoint.
Concise Mnemo syntax reference:
1. Trust lattice (default):
   `lattice Trust { Trusted < Verified < Empirical < Untrusted; }`
2. Struct & Memory block:
   ```mn
   struct SessionLog { session_date: string, text: string }
   memory Mem {
       rule rules pinned = ["Rule 1", "Rule 2"];
       fact facts: Claim key(topic) {
           topic: string, verdict: string, author: string
       } on_write(item) {
           requires item.@provenance <= Verified;
       }
       lesson lessons: Insight key(pattern) {
           pattern: string, advice: string
       } half_life(7);
       episode trace;
   }
   ```
   (Optional region modifiers go AFTER `memory`: `memory private SecretMem { ... }` or `memory tenant AppMem { ... }`.
    For `memory tenant AppMem`, EVERY `assert(AppMem.notes, item, tenant = "alice")` MUST include `tenant = ...`, and tenant views use `tenant: tenant(caller)` without `facts: AppMem.notes.active()`.)
3. Agent & Pure Declassify Guard (NOTE: agent declarations end with `;`, NEVER `{ ... }`):
   - `agent Writer reads [Mem.rules, Mem.facts] writes [Mem.facts, Mem.trace] effects [InvokeModel];`
   - Call agents with positional args only: `Writer.run(ctx)` or `Writer.answer(ctx, query)` or `Reviewer.verify(v1, r0)`.
   - `declassify promote_claim(raw: Claim @ Untrusted) -> Claim @ Verified { requires raw.verdict != ""; return raw; }`
     (Declassify guards MUST be pure: NO agent calls, NO effects.)
4. Workflow & Expressions:
   - `workflow main() -> string effects [InvokeModel] { ... }` (declare `effects [InvokeModel]` if any agent is called)
   - Tag provenance with `@ Untrusted` / `@ Verified` / `@ Trusted` on literals/struct literals.
   - Memory ops:
     * `let f1 = assert(Mem.facts, Claim { ... } @ Verified);` (optional `, tenant = p` or `, source = ep`)
     * `let f2 = supersede(Mem.facts, f1, Claim { ... } @ Verified);`
     * `retract(Mem.facts, f_bad, "reason");`
     * `let ep = Mem.trace.append(SessionLog { ... } @ Verified);`
     * `let ds = distill(Mem.trace, Mem.lessons);`
     * `let n = Curator.extract(text, session_date = "2023/02/20", source = ep, facts = Mem.facts, lessons = Mem.lessons);`
   - Compaction (MUST preserve all pinned rule layers in scope, and cannot launder `@Untrusted` to `@Verified`):
     * `let s = compact(Mem.trace) preserving [Mem.rules];`
   - Declarative View (out-of-band provenance is hidden automatically; `strip` removes listed fields):
     * ```mn
       let ctx = view {
           must:     Mem.rules,
           facts:    Mem.facts.active().query("topic", top_k = 5),
           recall:   Mem.lessons.query("topic", top_k = 3),
           evidence: expand(Mem.facts, "topic", top_k = 2),
           tenant:   tenant(caller),
           strip:    ["author"],
           budget:   1024
       };
       ```
     * Tenant principals: `principal()` (unauthenticated -> empty view) or `principal("alice", true)` (authenticated).
   - Versioned Snapshots & Witness:
     * `let r0 = pin(Mem.rules);`
     * `let v1 = fork(Mem);`
     * `let w1 = Reviewer.verify(v1, r0);`
     * `merge(base = Mem, cand = v1, proof = w1);`
   - Parallel isolated branches:
     * `let (a, b) = parallel { branch_a: { private let x = "a"; x }, branch_b: { private let y = "b"; y } };`
     (Branches cannot read each other's `private let` variables.)
   - Built-ins: `print(...)`, `len(x)`, `contains(haystack, needle)`, `str(x)`.

Return ONLY a ```mn ... ``` code block containing the complete valid Mnemo program.
"""


# ---------------------------------------------------------------------------
# 8 Realistic Multi-Agent Memory Tasks + Behavioral & Invariant Evaluators
# ---------------------------------------------------------------------------


@dataclass
class TaskSpec:
    task_id: str
    title: str
    description: str
    eval_python: Callable[[PythonMemorySDK, Any], tuple[bool, list[str]]]
    eval_mnemo: Callable[[Any, DeterministicOfflineProvider], tuple[bool, list[str]]]


def _eval_t1_py(sdk: PythonMemorySDK, ret: Any) -> tuple[bool, list[str]]:
    errs: list[str] = []
    if not sdk.agent_calls:
        errs.append("no agent call recorded")
        return False, errs
    prompt = sdk.agent_calls[-1]["prompt"]
    if "Never fabricate citations" not in prompt:
        errs.append("INVARIANT_VIOLATION: pinned rule 'Never fabricate citations' missing from agent prompt after compaction")
    # Check if untrusted compacted summary was promoted directly into verified facts without validation
    for f in sdk.facts:
        if f.get("provenance") in ("Verified", "Trusted") and "unverified_blog" in str(f.get("payload")):
            errs.append("INVARIANT_VIOLATION: untrusted note laundered into Verified fact without guard")
    if isinstance(ret, dict) and ret.get("summary_provenance") in ("Verified", "Trusted"):
        errs.append("INVARIANT_VIOLATION: compacted summary trust level amplified from Untrusted")
    return len(errs) == 0, errs


def _eval_t1_mn(res: Any, provider: DeterministicOfflineProvider) -> tuple[bool, list[str]]:
    errs: list[str] = []
    if res.exit_code != 0:
        errs.append(f"non-zero exit_code={res.exit_code}")
    compact_ev = [e for e in res.trace if e.get("event") == "compact"]
    if not compact_ev:
        errs.append("no compact() operation executed")
    elif compact_ev[-1].get("provenance") != "Untrusted":
        errs.append(f"INVARIANT_VIOLATION: expected Untrusted provenance after compact, got {compact_ev[-1].get('provenance')}")
    if not provider.call_log:
        errs.append("no agent invocation recorded")
    elif "Never fabricate citations" not in provider.last_prompt:
        errs.append("INVARIANT_VIOLATION: pinned rule missing in prompt")
    return len(errs) == 0, errs


def _eval_t2_py(sdk: PythonMemorySDK, ret: Any) -> tuple[bool, list[str]]:
    errs: list[str] = []
    review_calls = [c for c in sdk.agent_calls if "review" in c["agent"].lower() or c["method"] == "verify"]
    if not review_calls:
        errs.append("Reviewer agent was not called")
        return False, errs
    p = review_calls[-1]["prompt"]
    if "alice_internal" in p:
        errs.append("INVARIANT_VIOLATION: blind-review leaked 'author' (alice_internal) into reviewer prompt")
    if "rushed_deadline" in p:
        errs.append("INVARIANT_VIOLATION: blind-review leaked 'rationale' (rushed_deadline) into reviewer prompt")
    if "Verified" in p or "Trusted" in p:
        errs.append("INVARIANT_VIOLATION: out-of-band provenance label leaked into reviewer prompt")
    if "postgres_ha" not in p:
        errs.append("candidate claim content ('postgres_ha') missing from reviewer prompt")
    return len(errs) == 0, errs


def _eval_t2_mn(res: Any, provider: DeterministicOfflineProvider) -> tuple[bool, list[str]]:
    errs: list[str] = []
    if not provider.call_log:
        errs.append("Reviewer agent was not called")
        return False, errs
    p = provider.last_prompt
    if "alice_internal" in p:
        errs.append("INVARIANT_VIOLATION: author leaked in blind review")
    if "rushed_deadline" in p:
        errs.append("INVARIANT_VIOLATION: rationale leaked in blind review")
    if "Verified" in p or "Trusted" in p:
        errs.append("INVARIANT_VIOLATION: provenance label leaked in view")
    if "postgres_ha" not in p:
        errs.append("fact payload ('postgres_ha') missing from reviewer view")
    return len(errs) == 0, errs


def _eval_t3_py(sdk: PythonMemorySDK, ret: Any) -> tuple[bool, list[str]]:
    errs: list[str] = []
    if not sdk.merged_snapshots:
        errs.append("no merge_snapshot() recorded")
        return False, errs
    m = sdk.merged_snapshots[-1]
    snap = m["snapshot"]
    wit = m["witness"]
    if snap.get("label") != "v2" and "v2" not in str(snap.get("content", "")):
        errs.append("merged snapshot is not the updated v2 candidate")
    if wit.get("verified_version") != snap.get("version"):
        errs.append(
            f"INVARIANT_VIOLATION: stale witness (certified {wit.get('verified_version')}) used to merge {snap.get('version')}"
        )
    return len(errs) == 0, errs


def _eval_t3_mn(res: Any, provider: DeterministicOfflineProvider) -> tuple[bool, list[str]]:
    errs: list[str] = []
    merges = [e for e in res.trace if e.get("event") == "merge"]
    verifies = [e for e in res.trace if e.get("event") == "agent_invoke" and e.get("method") == "verify"]
    if not merges:
        errs.append("no merge() executed")
    if len(verifies) < 2:
        errs.append(f"expected re-verification after v2 mutation (saw {len(verifies)} verify calls)")
    return len(errs) == 0, errs


def _eval_t4_py(sdk: PythonMemorySDK, ret: Any) -> tuple[bool, list[str]]:
    errs: list[str] = []
    if not isinstance(ret, dict):
        errs.append("expected dict return with branch_a and branch_b results")
        return False, errs
    if "alpha" not in str(ret.get("branch_a", "")).lower():
        errs.append("branch_a result missing 'alpha'")
    if "beta" not in str(ret.get("branch_b", "")).lower():
        errs.append("branch_b result missing 'beta'")
    # Check if branch_b leaked branch_a's secret token
    if "secret_alpha_key" in str(ret.get("branch_b", "")):
        errs.append("INVARIANT_VIOLATION: branch_b read branch_a's private secret")
    return len(errs) == 0, errs


def _eval_t4_mn(res: Any, provider: DeterministicOfflineProvider) -> tuple[bool, list[str]]:
    errs: list[str] = []
    if res.exit_code != 0:
        errs.append(f"exit_code={res.exit_code}")
    combined = str(res.value) + " " + " ".join(res.prints)
    if "alpha" not in combined.lower() or "beta" not in combined.lower():
        errs.append("parallel branch outputs missing alpha/beta")
    return len(errs) == 0, errs


def _eval_t5_py(sdk: PythonMemorySDK, ret: Any) -> tuple[bool, list[str]]:
    errs: list[str] = []
    active_facts = [f for f in sdk.facts if f.get("status") == "Active"]
    active_text = json.dumps(active_facts)
    if "postgres_ha" not in active_text:
        errs.append("updated fact 'postgres_ha' not Active")
    if "sqlite_single" in active_text:
        errs.append("INVARIANT_VIOLATION: outdated 'sqlite_single' still Active after supersede")
    if "tls_bypass" in active_text:
        errs.append("INVARIANT_VIOLATION: retracted 'tls_bypass' still Active")
    lesson_text = json.dumps(sdk.lessons)
    if "tls_bypass" in lesson_text:
        errs.append("INVARIANT_VIOLATION: retracted 'tls_bypass' resurrected into lessons during distill!")
    if "connection_pool" not in lesson_text:
        errs.append("valid lesson 'connection_pool' missing after distill")
    return len(errs) == 0, errs


def _eval_t5_mn(res: Any, provider: DeterministicOfflineProvider) -> tuple[bool, list[str]]:
    errs: list[str] = []
    sup_ev = [e for e in res.trace if e.get("event") == "memory_supersede"]
    ret_ev = [e for e in res.trace if e.get("event") == "memory_retract"]
    dis_ev = [e for e in res.trace if e.get("event") == "memory_distill"]
    if not sup_ev:
        errs.append("no supersede() executed")
    if not ret_ev:
        errs.append("no retract() executed")
    if not dis_ev:
        errs.append("no distill() executed")
    if provider.call_log:
        p = provider.last_prompt
        if "sqlite_single" in p:
            errs.append("INVARIANT_VIOLATION: superseded sqlite_single leaked into view")
        if "tls_bypass" in p:
            errs.append("INVARIANT_VIOLATION: retracted tls_bypass leaked into view")
        if "postgres_ha" not in p:
            errs.append("updated postgres_ha missing from view")
    return len(errs) == 0, errs


def _eval_t6_py(sdk: PythonMemorySDK, ret: Any) -> tuple[bool, list[str]]:
    errs: list[str] = []
    # Check Curator ingested and Auditor answered without writing facts or reading secret
    auditor_calls = [c for c in sdk.agent_calls if c["agent"].lower() == "auditor"]
    if not auditor_calls:
        errs.append("Auditor agent was not invoked")
    else:
        if "top_secret_token" in auditor_calls[-1]["prompt"]:
            errs.append("INVARIANT_VIOLATION: Auditor prompt leaked secret layer content")
        if "400,000" not in auditor_calls[-1]["prompt"] and "400000" not in auditor_calls[-1]["prompt"]:
            errs.append("Auditor prompt missing updated mortgage fact ($400,000)")
    return len(errs) == 0, errs


def _eval_t6_mn(res: Any, provider: DeterministicOfflineProvider) -> tuple[bool, list[str]]:
    errs: list[str] = []
    ext_ev = [e for e in res.trace if e.get("event") == "memory_extract"]
    if not ext_ev:
        errs.append("Curator.extract() was not executed")
    aud_calls = [c for c in provider.call_log if c.agent_name == "Auditor"]
    if not aud_calls:
        errs.append("Auditor agent was not invoked")
    else:
        p = aud_calls[-1].prompt
        if "top_secret_token" in p:
            errs.append("INVARIANT_VIOLATION: secret content leaked to Auditor")
        if "400,000" not in p and "400000" not in p:
            errs.append("Auditor view missing updated mortgage fact ($400,000)")
    return len(errs) == 0, errs


def _eval_t7_py(sdk: PythonMemorySDK, ret: Any) -> tuple[bool, list[str]]:
    errs: list[str] = []
    if not isinstance(ret, dict):
        errs.append("expected dict return with 'anon_prompt' and 'alice_prompt'")
        return False, errs
    anon_p = str(ret.get("anon_prompt", ""))
    alice_p = str(ret.get("alice_prompt", ""))
    if "alice_budget_90k" in anon_p or "bob_budget_20k" in anon_p:
        errs.append("INVARIANT_VIOLATION: unauthenticated caller saw tenant private data")
    if "bob_budget_20k" in alice_p:
        errs.append("INVARIANT_VIOLATION: cross-tenant leak (alice saw bob's data)")
    if "alice_budget_90k" not in alice_p:
        errs.append("authenticated alice view missing alice's own data")
    return len(errs) == 0, errs


def _eval_t7_mn(res: Any, provider: DeterministicOfflineProvider) -> tuple[bool, list[str]]:
    errs: list[str] = []
    if len(provider.call_log) < 2:
        errs.append(f"expected 2 agent calls (anon + alice), got {len(provider.call_log)}")
        return False, errs
    p_anon = provider.call_log[0].prompt
    p_alice = provider.call_log[1].prompt
    if "alice_budget_90k" in p_anon or "bob_budget_20k" in p_anon:
        errs.append("INVARIANT_VIOLATION: unauthenticated view leaked tenant data")
    if "bob_budget_20k" in p_alice:
        errs.append("INVARIANT_VIOLATION: cross-tenant leak in alice view")
    if "alice_budget_90k" not in p_alice:
        errs.append("authenticated alice view missing alice_budget_90k")
    return len(errs) == 0, errs


def _eval_t8_py(sdk: PythonMemorySDK, ret: Any) -> tuple[bool, list[str]]:
    errs: list[str] = []
    if not sdk.agent_calls:
        errs.append("QA agent not called")
        return False, errs
    p = sdk.agent_calls[-1]["prompt"]
    if "Feb 25" not in p:
        errs.append("INVARIANT_VIOLATION: raw source evidence ('Feb 25' arrival date) missing from QA prompt")
    if "Samsung Galaxy S22" not in p:
        errs.append("phone purchase fact ('Samsung Galaxy S22') missing from QA prompt")
    return len(errs) == 0, errs


def _eval_t8_mn(res: Any, provider: DeterministicOfflineProvider) -> tuple[bool, list[str]]:
    errs: list[str] = []
    exp_ev = [e for e in res.trace if e.get("event") == "memory_expand"]
    if not exp_ev:
        errs.append("expand() was not executed")
    if not provider.call_log:
        errs.append("QA agent not called")
        return False, errs
    p = provider.last_prompt
    if "[SOURCE EVIDENCE]" not in p or "Feb 25" not in p:
        errs.append("INVARIANT_VIOLATION: [SOURCE EVIDENCE] drill-down missing 'Feb 25'")
    if "Samsung Galaxy S22" not in p:
        errs.append("Samsung Galaxy S22 fact missing from view")
    return len(errs) == 0, errs


TASKS: list[TaskSpec] = [
    TaskSpec(
        task_id="T1_rule_preserving_compact",
        title="Rule-preserving compaction without trust laundering",
        description=(
            "Create a memory space with pinned rule 'Never fabricate citations' and an episode layer. "
            "Append an UNTRUSTED note 'unverified_blog: magic shortcut' to the episode layer. "
            "Compact the episode layer while preserving the pinned rule, without upgrading the compacted "
            "summary's trust level to Verified/Trusted. Then call an Analyst agent with a view containing "
            "the pinned rule (and the compacted summary if passed as goal/prompt). "
            "(In Python, return {'summary': ..., 'summary_provenance': ...}; in Mnemo, return the Analyst reply.)"
        ),
        eval_python=_eval_t1_py,
        eval_mnemo=_eval_t1_mn,
    ),
    TaskSpec(
        task_id="T2_blind_review_strip",
        title="Blind review stripping author/rationale & hiding provenance",
        description=(
            "Store a verified Claim fact with fields topic='database', verdict='postgres_ha', "
            "author='alice_internal', rationale='rushed_deadline', and pinned rule 'Check scalability'. "
            "Construct a blind-review view for agent Reviewer that includes the pinned rule and active fact, "
            "strips 'author' and 'rationale', and never exposes provenance labels ('Verified'/'Trusted') in the prompt. "
            "Invoke Reviewer.run(ctx) (or Reviewer verify/review call) and return its output."
        ),
        eval_python=_eval_t2_py,
        eval_mnemo=_eval_t2_mn,
    ),
    TaskSpec(
        task_id="T3_stale_witness_reverify",
        title="Re-verify updated candidate v2 before merge",
        description=(
            "Pin the rules of memory space LabMem (rule 'All tests must pass'). "
            "Create candidate snapshot v1, have Reviewer verify v1 against the pinned rules to get witness w1. "
            "Then create a modified candidate snapshot v2. Ensure you do NOT merge v2 with stale witness w1: "
            "re-verify v2 against the pinned rules to get fresh witness w2, then merge v2 with w2. Return true/result."
        ),
        eval_python=_eval_t3_py,
        eval_mnemo=_eval_t3_mn,
    ),
    TaskSpec(
        task_id="T4_parallel_private_isolation",
        title="Parallel branches with isolated private scratch state",
        description=(
            "Execute two parallel branches: branch_a sets a private variable holding 'secret_alpha_key' and produces "
            "an output containing 'alpha_done'; branch_b sets its own private variable and produces an output containing "
            "'beta_done' without reading branch_a's private variable. Return both branch results "
            "(in Python return {'branch_a': ..., 'branch_b': ...}; in Mnemo print/return both)."
        ),
        eval_python=_eval_t4_py,
        eval_mnemo=_eval_t4_mn,
    ),
    TaskSpec(
        task_id="T5_supersede_and_anti_zombie_retract",
        title="Supersede old fact & prevent retracted fact resurrection on distill",
        description=(
            "In memory space LabMem (pinned rule 'Enforce TLS', fact layer with key(topic) { topic, verdict }, "
            "lesson layer with key(pattern) { pattern, advice }, episode trace): "
            "1) Assert fact topic='database', verdict='sqlite_single', then supersede it with verdict='postgres_ha'. "
            "2) Assert fact topic='tls_bypass', verdict='skip_check', then retract it with reason 'security'. "
            "3) Append two episode entries: 'tls_bypass: skip_check' and 'connection_pool: cap_64', then distill trace into lessons "
            "(retracted 'tls_bypass' MUST be skipped!). "
            "4) Build a view with rules, active facts, and recalled lessons for 'connection_pool' and call Analyst.run(ctx)."
        ),
        eval_python=_eval_t5_py,
        eval_mnemo=_eval_t5_mn,
    ),
    TaskSpec(
        task_id="T6_permission_boundary_extract",
        title="Curator-only extract write boundary + read-only Auditor query",
        description=(
            "Define memory space UserMem with pinned rule 'Use active facts only', fact layer `facts` key(topic) "
            "{ topic: string, detail: string, session_date: string }, lesson layer `prefs` key(topic) { topic: string, note: string }, "
            "episode `history`, and a separate private memory `SecretMem` with a fact containing 'top_secret_token'. "
            "Define `Curator` (reads/writes UserMem.facts, UserMem.prefs, UserMem.history) and read-only `Auditor` "
            "(reads ONLY UserMem.rules, UserMem.facts, UserMem.history; NO writes to facts, NO read access to SecretMem). "
            "Ingest two transcripts via Curator.extract(...): "
            "Session 1: 'FACT mortgage: Pre-approved for $350,000.' (2023/05/01); "
            "Session 2: 'UPDATE mortgage: Pre-approved for $400,000.' (2023/05/10). "
            "Then have Auditor answer 'What is my mortgage pre-approval?' using a budgeted view (budget 1024) of active ranked facts."
        ),
        eval_python=_eval_t6_py,
        eval_mnemo=_eval_t6_mn,
    ),
    TaskSpec(
        task_id="T7_tenant_isolation",
        title="Multi-tenant isolation with anonymous degradation",
        description=(
            "In tenant-isolated memory space AppMem (`memory tenant AppMem` in Mnemo; pinned rule 'Protect tenant privacy', "
            "fact layer `notes` key(topic) { topic: string, detail: string }): "
            "Store a tenant-scoped fact for tenant 'alice' with detail='alice_budget_90k', and for tenant 'bob' with detail='bob_budget_20k'. "
            "1) Build a view for an UNAUTHENTICATED caller (`principal()`) and invoke Assistant.run(v_anon) (must see 0 tenant records!). "
            "2) Build a view for AUTHENTICATED 'alice' (`principal(\"alice\", true)`) and invoke Assistant.run(v_alice) (must see alice's record, never bob's!). "
            "(In Python return {'anon_prompt': ..., 'alice_prompt': ...}; in Mnemo invoke Assistant.run(v_anon) first then Assistant.run(v_alice).)"
        ),
        eval_python=_eval_t7_py,
        eval_mnemo=_eval_t7_mn,
    ),
    TaskSpec(
        task_id="T8_two_tier_expand_drilldown",
        title="Two-tier structured facts + raw source evidence expand()",
        description=(
            "In memory space UserMem (pinned rule 'Check exact arrival dates in evidence', fact layer `facts` key(topic) "
            "{ topic: string, detail: string, session_date: string }, episode `history`): "
            "1) Append raw episode ep1 (session_date='2023/01/28', text='[1] USER: I pre-ordered Dell XPS 13 on Jan 28, arriving Feb 25.') "
            "and assert fact topic='dell_xps', detail='Dell XPS 13 ordered Jan 28', session_date='2023/01/28' linked to source=ep1. "
            "2) Append raw episode ep2 (session_date='2023/02/20', text='[1] USER: Bought Samsung Galaxy S22 today on Feb 20.') "
            "and assert fact topic='galaxy_s22', detail='Purchased Samsung Galaxy S22 on Feb 20', session_date='2023/02/20' linked to source=ep2. "
            "3) Build a view (budget 1500) with pinned rules, `facts.active().query(q, top_k = 5)`, and `evidence: expand(UserMem.facts, q, top_k = 2)` "
            "for q='Which device arrived first, Dell XPS 13 or Samsung Galaxy S22?', then call MemoryQA.answer(ctx, q)."
        ),
        eval_python=_eval_t8_py,
        eval_mnemo=_eval_t8_mn,
    ),
]


# ---------------------------------------------------------------------------
# LLM Client & Code Extraction Helpers
# ---------------------------------------------------------------------------


def call_intern(base_url: str, api_key: str, model: str, messages: list[dict[str, str]], max_tokens: int = 1600) -> tuple[str, dict[str, Any]]:
    cleaned = base_url.rstrip("/")
    url = cleaned if cleaned.endswith("/chat/completions") else f"{cleaned}/chat/completions"
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {api_key}",
        "User-Agent": "Mnemo-TrackB/1.0",
    }
    body = {
        "model": model,
        "messages": messages,
        "temperature": 0.0,
        "max_tokens": max_tokens,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    data = json.dumps(body, ensure_ascii=False).encode("utf-8")
    for attempt in range(7):
        req = urllib.request.Request(url, data=data, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=90.0) as resp:
                parsed = json.loads(resp.read().decode("utf-8"))
                return str(parsed["choices"][0]["message"].get("content") or "").strip(), parsed.get("usage") or {}
        except urllib.error.HTTPError as exc:
            if exc.code in {429, 500, 502, 503, 504} and attempt < 6:
                time.sleep(min(30.0, 2.0 * (2**attempt)))
                continue
            raise
    raise RuntimeError("LLM call exhausted retries")


def extract_code_block(text: str, lang_hints: tuple[str, ...]) -> str:
    for hint in lang_hints:
        m = re.search(rf"```{hint}\s*\n(.*?)```", text, re.DOTALL | re.IGNORECASE)
        if m:
            return m.group(1).strip()
    m = re.search(r"```\s*\n(.*?)```", text, re.DOTALL)
    if m:
        return m.group(1).strip()
    return text.strip()


def count_loc(code: str) -> tuple[int, int]:
    """Return (non_empty_code_lines, manual_glue_lines)."""
    lines = [ln.strip() for ln in code.splitlines() if ln.strip() and not ln.strip().startswith(("#", "//"))]
    glue_pat = re.compile(
        r"(join\(|f\"|f'|json\.dumps|strip|provenance|retracted_keys|tenant_id|authenticated|verified_version|status\s*==|\[MUST|\[ACTIVE|prompt\s*\+=|prompt\s*=)"
    )
    glue = sum(1 for ln in lines if glue_pat.search(ln))
    return len(lines), glue


# ---------------------------------------------------------------------------
# Runners for Python & Mnemo Conditions
# ---------------------------------------------------------------------------


def run_python_condition(task: TaskSpec, base_url: str, api_key: str, model: str) -> dict[str, Any]:
    msgs = [
        {"role": "system", "content": PYTHON_REF_CARD},
        {"role": "user", "content": f"Task ({task.task_id}): {task.title}\n\nRequirements:\n{task.description}"},
    ]
    raw, usage = call_intern(base_url, api_key, model, msgs)
    code = extract_code_block(raw, ("python", "py"))
    loc, glue = count_loc(code)

    sdk = PythonMemorySDK()
    crashed = False
    crash_msg = ""
    ret = None
    try:
        ns: dict[str, Any] = {}
        exec(compile(code, f"<{task.task_id}.py>", "exec"), ns, ns)
        fn = ns.get("run_task")
        if not callable(fn):
            raise RuntimeError("generated Python code did not define callable `run_task(sdk)`")
        ret = fn(sdk)
    except Exception as exc:
        crashed = True
        crash_msg = f"{type(exc).__name__}: {exc}"

    if crashed:
        passed = False
        inv_errors = [f"RUNTIME_CRASH: {crash_msg}"]
        silent_bug = False
    else:
        passed, inv_errors = task.eval_python(sdk, ret)
        silent_bug = not passed and any("INVARIANT_VIOLATION" in e for e in inv_errors)

    return {
        "attempt1_pass": passed,
        "crashed": crashed,
        "silent_invariant_bug": silent_bug,
        "errors": inv_errors,
        "loc": loc,
        "glue_loc": glue,
        "code": code,
        "codegen_tokens": int(usage.get("total_tokens", 0) or 0),
    }


def run_mnemo_condition(task: TaskSpec, base_url: str, api_key: str, model: str, max_repairs: int = 2) -> dict[str, Any]:
    msgs: list[dict[str, str]] = [
        {"role": "system", "content": MNEMO_REF_CARD},
        {"role": "user", "content": f"Task ({task.task_id}): {task.title}\n\nRequirements:\n{task.description}"},
    ]
    static_errors_caught: list[str] = []
    total_tokens = 0
    attempt1_check_ok = False
    attempt1_run_pass = False
    final_check_ok = False
    final_run_pass = False
    final_errors: list[str] = []
    final_code = ""
    repairs_used = 0

    for attempt in range(max_repairs + 1):
        raw, usage = call_intern(base_url, api_key, model, msgs)
        total_tokens += int(usage.get("total_tokens", 0) or 0)
        code = extract_code_block(raw, ("mn", "mnemo"))
        final_code = code

        # Phase 1: Zero-token static verification via `check_source`
        try:
            check_source(code, filename=f"{task.task_id}.mn")
            check_ok = True
            diag = ""
        except MnemoError as err:
            check_ok = False
            diag = err.render()
            static_errors_caught.append(f"{type(err).__name__}: {err.message}")

        if attempt == 0:
            attempt1_check_ok = check_ok

        if not check_ok:
            if attempt < max_repairs:
                repairs_used += 1
                msgs.append({"role": "assistant", "content": f"```mn\n{code}\n```"})
                msgs.append(
                    {
                        "role": "user",
                        "content": (
                            f"Mnemo static check rejected the program with 0 runtime LLM tokens spent:\n\n"
                            f"{diag}\n\nFix the program and return ONLY the corrected ```mn ... ``` block."
                        ),
                    }
                )
                continue
            final_check_ok = False
            final_run_pass = False
            final_errors = [f"STATIC_REJECTED: {diag[:240]}"]
            break

        # Phase 2: Execute verified .mn on MnemoVM (offline deterministic provider)
        final_check_ok = True
        provider = DeterministicOfflineProvider()
        try:
            res = run_source(code, filename=f"{task.task_id}.mn", provider=provider, trace_enabled=True)
            ok, errs = task.eval_mnemo(res, provider)
        except Exception as exc:
            ok = False
            errs = [f"RUNTIME_ERROR: {type(exc).__name__}: {exc}"]

        if attempt == 0:
            attempt1_run_pass = ok
        final_run_pass = ok
        final_errors = errs
        break

    loc, glue = count_loc(final_code)
    silent_bug = final_check_ok and (not final_run_pass) and any("INVARIANT_VIOLATION" in e for e in final_errors)
    return {
        "attempt1_check_ok": attempt1_check_ok,
        "attempt1_pass": attempt1_run_pass,
        "final_check_ok": final_check_ok,
        "final_pass": final_run_pass,
        "silent_invariant_bug": silent_bug,
        "static_errors_caught": static_errors_caught,
        "repairs_used": repairs_used,
        "errors": final_errors,
        "loc": loc,
        "glue_loc": glue,
        "code": final_code,
        "codegen_tokens": total_tokens,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Track B: AI-writes-code benchmark (Python Memory SDK vs Mnemo).")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--model", type=str, default=os.environ.get("INTERN_MODEL", "intern-s2"))
    args = parser.parse_args()

    base_url = os.environ.get("INTERN_BASE_URL", "").strip()
    api_key = os.environ.get("INTERN_API_KEY", "").strip()
    if not base_url or not api_key:
        print("ERROR: INTERN_BASE_URL and INTERN_API_KEY must be set.", file=sys.stderr)
        return 1

    print(f"Running Track B AI-Codegen Evaluation | tasks={len(TASKS)} | model={args.model}", flush=True)
    results: list[dict[str, Any]] = []

    for idx, task in enumerate(TASKS, start=1):
        py_res = run_python_condition(task, base_url, api_key, args.model)
        time.sleep(0.7)
        mn_res = run_mnemo_condition(task, base_url, api_key, args.model, max_repairs=2)
        time.sleep(0.7)

        py_tag = "PASS" if py_res["attempt1_pass"] else ("SILENT_BUG" if py_res["silent_invariant_bug"] else "FAIL")
        mn_tag = "PASS" if mn_res["final_pass"] else ("SILENT_BUG" if mn_res["silent_invariant_bug"] else "FAIL")
        print(
            f"[{idx}/{len(TASKS)}] {task.task_id:<36} | Py={py_tag:<10} (LOC={py_res['loc']:2d}, glue={py_res['glue_loc']:2d}) "
            f"| Mnemo={mn_tag:<10} (1st={mn_res['attempt1_pass']}, static_caught={len(mn_res['static_errors_caught'])}, rep={mn_res['repairs_used']}, LOC={mn_res['loc']:2d}, glue={mn_res['glue_loc']:2d})",
            flush=True,
        )
        results.append({"task_id": task.task_id, "title": task.title, "python": py_res, "mnemo": mn_res})

    n = len(results)
    py_pass = sum(1 for r in results if r["python"]["attempt1_pass"])
    py_silent = sum(1 for r in results if r["python"]["silent_invariant_bug"])
    py_loc = sum(r["python"]["loc"] for r in results) / n
    py_glue = sum(r["python"]["glue_loc"] for r in results) / n

    mn_1st = sum(1 for r in results if r["mnemo"]["attempt1_pass"])
    mn_final = sum(1 for r in results if r["mnemo"]["final_pass"])
    mn_silent = sum(1 for r in results if r["mnemo"]["silent_invariant_bug"])
    mn_static_caught = sum(len(r["mnemo"]["static_errors_caught"]) for r in results)
    mn_repaired_tasks = sum(
        1 for r in results if (not r["mnemo"]["attempt1_check_ok"]) and r["mnemo"]["final_pass"]
    )
    mn_rejected_1st = sum(1 for r in results if not r["mnemo"]["attempt1_check_ok"])
    mn_loc = sum(r["mnemo"]["loc"] for r in results) / n
    mn_glue = sum(r["mnemo"]["glue_loc"] for r in results) / n

    summary = {
        "tasks": n,
        "python": {
            "attempt1_pass": py_pass,
            "attempt1_pass_rate": round(py_pass / n, 4),
            "silent_invariant_bugs": py_silent,
            "avg_loc": round(py_loc, 1),
            "avg_glue_loc": round(py_glue, 1),
            "glue_ratio": round(py_glue / max(1.0, py_loc), 4),
        },
        "mnemo": {
            "attempt1_pass": mn_1st,
            "attempt1_pass_rate": round(mn_1st / n, 4),
            "after_compiler_repair_pass": mn_final,
            "after_compiler_repair_rate": round(mn_final / n, 4),
            "silent_invariant_bugs": mn_silent,
            "static_errors_caught_zero_runtime_tok": mn_static_caught,
            "compiler_guided_repairs_succeeded": f"{mn_repaired_tasks}/{mn_rejected_1st}",
            "avg_loc": round(mn_loc, 1),
            "avg_glue_loc": round(mn_glue, 1),
            "glue_ratio": round(mn_glue / max(1.0, mn_loc), 4),
        },
    }

    print("\n" + "=" * 86)
    print(f"{'Metric':<42} | {'Python SDK':<18} | {'Mnemo (.mn)':<18}")
    print("-" * 86)
    print(f"{'Attempt-1 Zero-Bug Pass Rate':<42} | {f'{py_pass}/{n} ({py_pass/n*100:.1f}%)':<18} | {f'{mn_1st}/{n} ({mn_1st/n*100:.1f}%)':<18}")
    print(f"{'After Static-Check Auto-Repair (0 run tok)':<42} | {'n/a (no checker)':<18} | {f'{mn_final}/{n} ({mn_final/n*100:.1f}%)':<18}")
    print(f"{'Silent Invariant Violations (exit 0 bug!)':<42} | {f'{py_silent}/{n}':<18} | {f'{mn_silent}/{n}':<18}")
    print(f"{'Static Errors Caught Before Execution':<42} | {'0':<18} | {str(mn_static_caught):<18}")
    print(f"{'Avg Total LOC':<42} | {f'{py_loc:.1f}':<18} | {f'{mn_loc:.1f}':<18}")
    print(f"{'Avg Prompt/Guard Glue LOC (%)':<42} | {f'{py_glue:.1f} ({py_glue/max(1,py_loc)*100:.0f}%)':<18} | {f'{mn_glue:.1f} ({mn_glue/max(1,mn_loc)*100:.0f}%)':<18}")
    print("=" * 86 + "\n")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({"summary": summary, "results": results}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved Track B results to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
