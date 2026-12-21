"""Tests for Mnemo v2 memory primitives:
1. Active-only ranked fact retrieval: `facts.query(...)` and `facts.active().query(...)`
2. Two-tier raw source drill-down: `expand(...)` + `view { ..., evidence: ... }`
3. Schema-enforced write-side ingestion inside `.mn`: `Agent.extract(...)` with static
   permission checks, on_write guards, source_refs linking, and automatic JSON retry.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from core.backends import SQLiteMemoryBackend
from core.errors import MemoryAccessError, MemorySchemaError, UnhandledEffectError
from core.interpreter import run_source
from core.memgraph import MemoryGraph
from core.runtime import DeterministicOfflineProvider, OpenAICompatibleProvider
from core.typechecker import check_source


FULL_MN_WORKFLOW = """
lattice Trust {
    Trusted < Verified < Empirical < Untrusted;
}

struct SessionLog {
    session_date: string,
    text: string
}

memory UserMem {
    rule policy pinned = [
        "Answer strictly from provided memory.",
        "Check source evidence when exact dates or wording matter."
    ];
    fact facts: UserFact key(topic) {
        topic: string,
        detail: string,
        session_date: string
    } on_write(item) {
        requires item.@provenance <= Verified;
    }
    lesson prefs: UserNote key(topic) {
        topic: string,
        note: string,
        session_date: string
    } half_life(30);
    episode history;
}

agent Curator reads [UserMem.policy, UserMem.facts, UserMem.history]
              writes [UserMem.facts, UserMem.prefs, UserMem.history]
              effects [InvokeModel];

agent MemoryQA reads [UserMem.policy, UserMem.facts, UserMem.prefs, UserMem.history]
               writes [UserMem.history]
               effects [InvokeModel];

workflow ingest_session(session_date: string, transcript: string) -> int effects [InvokeModel] {
    let ep = UserMem.history.append(
        SessionLog { session_date: session_date, text: transcript } @ Verified
    );
    let n = Curator.extract(
        transcript,
        session_date = session_date,
        source = ep,
        facts = UserMem.facts,
        lessons = UserMem.prefs
    );
    return n;
}

workflow answer_question(question: string, question_date: string) -> string effects [InvokeModel] {
    let ctx = view {
        must:     UserMem.policy,
        facts:    UserMem.facts.active().query(question, top_k = 5),
        recall:   UserMem.prefs.query(question, top_k = 3),
        evidence: expand(UserMem.facts, question, top_k = 2),
        budget:   1500
    };
    print("VIEW_COUNTS:", ctx.fact_count, ctx.lesson_count, ctx.evidence_count);
    let ans = MemoryQA.answer(ctx, "Question Date: " + question_date + " | Question: " + question);
    return ans;
}
"""


def test_full_mn_write_and_read_lifecycle_with_expand_and_supersede(tmp_path: Path) -> None:
    """100% .mn ingest + supersede + retract + facts.active().query + expand() over SQLite."""
    db_path = tmp_path / "mem.sqlite"
    provider = DeterministicOfflineProvider()

    # Session 1: initial facts + lesson
    s1 = (
        "=== Session Date: 2023/01/28 ===\n"
        "[1] USER: I pre-ordered the Dell XPS 13 today, estimated arrival is Feb 25.\n"
        "FACT mortgage_wells_fargo: Pre-approved for $350,000 from Wells Fargo.\n"
        "FACT laptop_order: Pre-ordered Dell XPS 13 on Jan 28 (arriving Feb 25).\n"
        "FACT old_gym_plan: Considering Gold's Gym membership.\n"
        "LESSON reply_style: Prefers concise bullet answers.\n"
    )
    r1 = run_source(
        FULL_MN_WORKFLOW,
        workflow_name="ingest_session",
        entry_args={"session_date": "2023/01/28", "transcript": s1},
        db_path=db_path,
        provider=provider,
        trace_enabled=True,
    )
    assert r1.exit_code == 0
    assert r1.value == 4  # 3 facts + 1 lesson

    # Session 2: supersede mortgage, retract gym plan, add phone purchase
    s2 = (
        "=== Session Date: 2023/02/20 ===\n"
        "[1] USER: Good news! Wells Fargo raised my pre-approval to $400,000, and I bought the Samsung Galaxy S22 today.\n"
        "UPDATE mortgage_wells_fargo: Pre-approved for $400,000 from Wells Fargo.\n"
        "RETRACT old_gym_plan: Decided to work out at home instead.\n"
        "FACT phone_purchase: Purchased Samsung Galaxy S22 on Feb 20.\n"
    )
    r2 = run_source(
        FULL_MN_WORKFLOW,
        workflow_name="ingest_session",
        entry_args={"session_date": "2023/02/20", "transcript": s2},
        db_path=db_path,
        provider=provider,
        trace_enabled=True,
    )
    assert r2.exit_code == 0
    assert r2.value == 3  # 1 supersede + 1 retract + 1 assert

    # Verify SQLite graph state: old mortgage is Superseded, gym plan is Retracted, derived_from edges exist
    graph = MemoryGraph(SQLiteMemoryBackend(db_path))
    active = graph.query_facts("UserMem.facts")
    active_topics = {n.payload["topic"]: n.payload["detail"] for n in active}
    assert active_topics["mortgage_wells_fargo"] == "Pre-approved for $400,000 from Wells Fargo."
    assert "old_gym_plan" not in active_topics
    assert "phone_purchase" in active_topics
    assert any(e.kind == "supersedes" for e in graph.all_edges())
    assert any(e.kind == "derived_from" for e in graph.all_edges())

    # Session 3: run answer_question workflow and verify view projection + expand()
    r3 = run_source(
        FULL_MN_WORKFLOW,
        workflow_name="answer_question",
        entry_args={
            "question": "What was my Wells Fargo mortgage pre-approval amount?",
            "question_date": "2023/03/01",
        },
        db_path=db_path,
        provider=provider,
        trace_enabled=True,
    )
    assert r3.exit_code == 0
    prompt = provider.last_prompt
    assert "$400,000" in prompt
    assert "$350,000" not in prompt  # Superseded fact excluded!
    assert "Gold's Gym" not in prompt  # Retracted fact excluded!
    assert "[SOURCE EVIDENCE]" in prompt  # expand() populated source evidence!
    assert "2023/02/20" in prompt
    assert any("VIEW_COUNTS:" in line and line.endswith(" 1") or line.endswith(" 2") for line in r3.prints)


def test_facts_ranked_query_under_scale_excludes_superseded_and_respects_top_k(tmp_path: Path) -> None:
    """When 20+ Active facts exist, facts.active().query(q, top_k=3) ranks by relevance & preserves chronology."""
    db_path = tmp_path / "scale.sqlite"
    graph = MemoryGraph(SQLiteMemoryBackend(db_path))
    for i in range(25):
        graph.assert_node(
            layer="UserMem.facts",
            layer_kind="fact",
            payload={"topic": f"noise_topic_{i}", "detail": f"Unrelated routine errand number {i}", "session_date": f"2023/01/{(i%28)+1:02d}"},
            provenance="Verified",
            key_fields=["topic"],
        )
    old = graph.assert_node(
        layer="UserMem.facts",
        layer_kind="fact",
        payload={"topic": "charity_5k_pb", "detail": "Personal best time in charity 5K run is 27:12.", "session_date": "2023/05/25"},
        provenance="Verified",
        key_fields=["topic"],
    )
    graph.supersede_node(
        layer="UserMem.facts",
        old_node_id=old.node_id,
        new_payload={"topic": "charity_5k_pb", "detail": "Personal best time in charity 5K run is 25:50.", "session_date": "2023/05/27"},
        provenance="Verified",
        key_fields=["topic"],
    )

    ranked = graph.query_facts_ranked("UserMem.facts", "What is my personal best time in the charity 5K run?", top_k=3)
    assert len(ranked) == 3
    details = [n.payload["detail"] for n in ranked]
    assert any("25:50" in d for d in details)
    assert not any("27:12" in d for d in details)


def test_static_checks_for_extract_and_fact_query() -> None:
    """Compile-time checks catch missing write permissions, rule-layer extract, and missing effects."""
    # 1. Agent without writes [M.facts] cannot call .extract(..., facts = M.facts)
    bad_write_perm = """
    memory M {
        rule rules pinned = ["r"];
        fact facts: F key(topic) { topic: string, detail: string };
    }
    agent Reader reads [M.rules, M.facts] writes [] effects [InvokeModel];
    workflow main(txt: string) -> int effects [InvokeModel] {
        return Reader.extract(txt, facts = M.facts);
    }
    """
    with pytest.raises(MemoryAccessError, match="lacks write permission"):
        check_source(bad_write_perm)

    # 2. Cannot target a pinned rule layer in extract()
    bad_rule_target = """
    memory M {
        rule rules pinned = ["r"];
        fact facts: F key(topic) { topic: string, detail: string };
    }
    agent Curator reads [M.rules, M.facts] writes [M.rules, M.facts] effects [InvokeModel];
    workflow main(txt: string) -> int effects [InvokeModel] {
        return Curator.extract(txt, facts = M.rules);
    }
    """
    with pytest.raises(MemoryAccessError, match="must be a fact layer"):
        check_source(bad_rule_target)

    # 3. Missing InvokeModel effect on workflow calling extract()
    bad_effect = """
    memory M {
        fact facts: F key(topic) { topic: string, detail: string };
    }
    agent Curator reads [M.facts] writes [M.facts] effects [InvokeModel];
    workflow main(txt: string) -> int {
        return Curator.extract(txt, facts = M.facts);
    }
    """
    with pytest.raises(UnhandledEffectError):
        check_source(bad_effect)

    # 4. .query() on rule layer is rejected statically
    bad_rule_query = """
    memory M { rule rules pinned = ["r"]; }
    workflow main() {
        let x = M.rules.query("r", top_k = 1);
    }
    """
    with pytest.raises(MemorySchemaError):
        check_source(bad_rule_query)

    # 5. Agent reading a view with facts.query() without read permission is rejected statically
    bad_read_perm = """
    memory M {
        rule rules pinned = ["r"];
        fact facts: F key(topic) { topic: string, detail: string };
    }
    agent Blind reads [M.rules] writes [] effects [InvokeModel];
    workflow main(q: string) -> string effects [InvokeModel] {
        let ctx = view {
            must: M.rules,
            facts: M.facts.active().query(q, top_k = 3),
            budget: 512
        };
        return Blind.answer(ctx);
    }
    """
    with pytest.raises(MemoryAccessError, match="lacks read permission"):
        check_source(bad_read_perm)


def test_openai_provider_extract_auto_retries_on_malformed_json(tmp_path: Path) -> None:
    """OpenAICompatibleProvider automatically retries extract() when the first JSON reply is truncated."""
    calls: list[dict[str, Any]] = []

    def fake_transport(
        url: str,
        method: str,
        headers: dict[str, str],
        body: dict[str, Any] | None,
        timeout: float,
    ) -> dict[str, Any]:
        calls.append(body or {})
        if len(calls) == 1:
            # Truncated invalid JSON on attempt 1
            return {
                "choices": [{"message": {"content": '{"assert": [{"topic": "car_gps", "detail": "GPS broke'}}],
                "usage": {"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120},
            }
        # Clean valid JSON on compact retry attempt 2
        return {
            "choices": [
                {
                    "message": {
                        "content": json.dumps(
                            {
                                "assert": [
                                    {
                                        "topic": "car_gps",
                                        "detail": "GPS malfunctioned on March 22 and was replaced.",
                                        "session_date": "2023/03/25",
                                    }
                                ],
                                "supersede": [],
                                "retract": [],
                                "lesson": [],
                            }
                        )
                    }
                }
            ],
            "usage": {"prompt_tokens": 110, "completion_tokens": 45, "total_tokens": 155},
        }

    provider = OpenAICompatibleProvider(
        base_url="https://example.invalid/v1",
        api_key="test-key",
        model="test-model",
        transport=fake_transport,
    )
    db_path = tmp_path / "retry.sqlite"
    res = run_source(
        FULL_MN_WORKFLOW,
        workflow_name="ingest_session",
        entry_args={"session_date": "2023/03/25", "transcript": "My car GPS failed on March 22."},
        db_path=db_path,
        provider=provider,
        trace_enabled=True,
    )
    assert res.exit_code == 0
    assert res.value == 1
    assert len(calls) == 2
    assert "IMPORTANT: Keep the JSON compact" in calls[1]["messages"][1]["content"]
    graph = MemoryGraph(SQLiteMemoryBackend(db_path))
    facts = graph.query_facts("UserMem.facts")
    assert len(facts) == 1
    assert facts[0].payload["topic"] == "car_gps"
