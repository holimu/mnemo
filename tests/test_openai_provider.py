"""Unit tests for stdlib OpenAICompatibleProvider (INTERN_BASE_URL / INTERN_API_KEY)."""

from __future__ import annotations

import json
from typing import Any

import pytest

from core.errors import MnemoRuntimeError
from core.interpreter import resume_checkpoint, run_source
from core.runtime import OpenAICompatibleProvider, create_provider


def test_env_resolution_and_url_normalization(monkeypatch):
    monkeypatch.setenv("INTERN_BASE_URL", "https://chat.example.org/api/v1/")
    monkeypatch.setenv("INTERN_API_KEY", "sk-test-12345")
    monkeypatch.setenv("INTERN_MODEL", "intern-s1")

    seen: list[tuple[str, str, dict[str, str], dict[str, Any] | None]] = []

    def fake_transport(url, method, headers, body, timeout):
        seen.append((url, method, headers, body))
        return {
            "choices": [{"message": {"content": "hello from mock openai"}}],
            "usage": {"total_tokens": 42},
        }

    provider = OpenAICompatibleProvider(transport=fake_transport)
    assert provider.chat_url == "https://chat.example.org/api/v1/chat/completions"
    assert provider.models_url == "https://chat.example.org/api/v1/models"

    out = provider.invoke(
        agent_name="Analyst",
        method="run",
        prompt="[MUST RULES]\n[#R1] Be concise",
        context={"goal": "summarize"},
    )
    assert out == "hello from mock openai"
    assert len(seen) == 1
    url, method, headers, body = seen[0]
    assert url == "https://chat.example.org/api/v1/chat/completions"
    assert method == "POST"
    assert headers["Authorization"] == "Bearer sk-test-12345"
    assert body is not None
    assert body["model"] == "intern-s1"
    assert body["messages"][0]["role"] == "system"
    assert body["messages"][1]["role"] == "user"
    assert provider.call_log[0].context_summary["total_tokens"] == 42


def test_auto_discovers_model_via_models_endpoint_when_model_unset(monkeypatch):
    monkeypatch.setenv("INTERN_BASE_URL", "https://chat.example.org/api/v1/chat/completions")
    monkeypatch.setenv("INTERN_API_KEY", "sk-auto")
    monkeypatch.delenv("INTERN_MODEL", raising=False)
    monkeypatch.delenv("OPENAI_MODEL", raising=False)

    calls: list[tuple[str, str]] = []

    def fake_transport(url, method, headers, body, timeout):
        calls.append((method, url))
        if method == "GET":
            return {"data": [{"id": "internlm3-latest"}, {"id": "internlm2.5-latest"}]}
        assert body is not None and body["model"] == "internlm3-latest"
        return {"choices": [{"message": {"content": "auto-selected ok"}}]}

    provider = OpenAICompatibleProvider(transport=fake_transport)
    assert provider.invoke(agent_name="A", method="run", prompt="hi", context={}) == "auto-selected ok"
    # Second invoke reuses cached model without calling GET /models again
    assert provider.invoke(agent_name="A", method="run", prompt="hi2", context={}) == "auto-selected ok"
    assert calls == [
        ("GET", "https://chat.example.org/api/v1/models"),
        ("POST", "https://chat.example.org/api/v1/chat/completions"),
        ("POST", "https://chat.example.org/api/v1/chat/completions"),
    ]


def test_missing_env_raises_clear_runtime_error(monkeypatch):
    for var in ("INTERN_BASE_URL", "OPENAI_BASE_URL", "INTERN_API_KEY", "OPENAI_API_KEY"):
        monkeypatch.delenv(var, raising=False)
    with pytest.raises(MnemoRuntimeError, match="INTERN_BASE_URL"):
        create_provider("openai")

    monkeypatch.setenv("INTERN_BASE_URL", "https://chat.example.org/v1")
    with pytest.raises(MnemoRuntimeError, match="INTERN_API_KEY"):
        create_provider("openai")


def test_openai_provider_preserves_out_of_band_hiding_and_verify_witness():
    captured_payloads: list[dict[str, Any]] = []

    def fake_transport(url, method, headers, body, timeout):
        assert body is not None
        captured_payloads.append(body)
        return {
            "choices": [
                {
                    "message": {
                        "content": '```json\n{"verdict": "approved", "notes": "patch adheres to rules"}\n```'
                    }
                }
            ]
        }

    provider = OpenAICompatibleProvider(
        base_url="https://mock.intern/v1",
        api_key="sk-mock",
        model="intern-s1",
        transport=fake_transport,
    )
    src = """
    memory LabMem {
        rule rules pinned = ["Never leak credentials"];
        fact facts: Claim key(topic) {
            topic: string,
            verdict: string,
            author: string
        }
    }
    agent Reviewer reads [LabMem.rules, LabMem.facts] effects [InvokeModel];
    tool write_file(path: string, content: string) -> bool caps [fs.rw];

    workflow main(b: Budget) -> bool effects [InvokeModel] {
        let r0 = pin(LabMem.rules);
        assert(LabMem.facts, Claim { topic: "auth", verdict: "oidc", author: "secret_alice" } @ Verified);
        using sb = sandbox(caps = [fs.rw, net.deny], budget = b) {
            write_file("auth.py", "def login(): return oidc()");
            let snap = commit(sb);
            let ctx = view {
                must:  r0,
                facts: LabMem.facts.active(topic == "auth"),
                strip: ["author"]
            };
            let w = Reviewer.verify(snap, ctx);
            return merge(base = LabMem, cand = snap, proof = w);
        }
    }
    """
    res = run_source(src, provider=provider)
    assert res.exit_code == 0
    assert res.value is True
    assert len(captured_payloads) == 1
    sent_json = json.dumps(captured_payloads[0], ensure_ascii=False)
    # Candidate file content IS sent to real reviewer, while stripped author & provenance are NOT!
    assert "auth.py" in sent_json
    assert "Never leak credentials" in sent_json
    assert "secret_alice" not in sent_json
    assert "Verified" not in sent_json


def test_openai_provider_durable_replay_skips_http_calls_on_resume(tmp_path):
    http_calls = 0

    def fake_transport(url, method, headers, body, timeout):
        nonlocal http_calls
        http_calls += 1
        return {"choices": [{"message": {"content": f"proposal_{http_calls}"}}]}

    provider = OpenAICompatibleProvider(
        base_url="https://mock.intern/v1",
        api_key="sk-mock",
        model="intern-s1",
        transport=fake_transport,
    )
    src = """
    memory LabMem { rule rules pinned = ["Human sign-off required"]; }
    agent Architect reads [LabMem.rules] effects [InvokeModel];
    workflow main(goal: string) -> string effects [InvokeModel, AskHuman] {
        let ctx = view { must: LabMem.rules };
        let prop = Architect.propose(ctx, goal);
        let decision = perform AskHuman(prop);
        return decision.choice;
    }
    """
    mn_file = tmp_path / "gate.mn"
    mn_file.write_text(src, encoding="utf-8")
    ckpt = tmp_path / "ckpt.json"

    r1 = run_source(src, filename=str(mn_file), checkpoint_path=ckpt, provider=provider)
    assert r1.exit_code == 3
    assert http_calls == 1

    # Resume replays Architect.propose from journal -> ZERO additional HTTP calls!
    r2 = resume_checkpoint(ckpt, human_input={"choice": "accept_v1"}, provider=provider)
    assert r2.exit_code == 0
    assert r2.value == "accept_v1"
    assert http_calls == 1
    assert r2.replayed_agent_calls == 1
    assert r2.live_agent_calls == 0
