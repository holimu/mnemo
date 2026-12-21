#!/usr/bin/env python3
"""Track A Benchmark: Fair LongMemEval comparison (Python baselines vs 100% .mn Mnemo).

All three systems receive identical raw dialogues, identical model (`intern-s2`),
identical pinned rules, identical QA context budget (default 1500 tokens), and
LongMemEval's official LLM-as-a-Judge evaluation prompt:
  1. py_summary : Rolling session-by-session LLM summary in plain Python
  2. py_rag     : Turn-pair chunk BM25 retrieval in plain Python
  3. mnemo      : 100% `.mn` workflow (`memory_agent.mn`) executed on MnemoVM:
                  - `ingest_session`: episode.append + Curator.extract (assert/supersede/retract/lesson)
                  - `answer_question`: declarative view { must, facts.active().query, recall, evidence: expand(...) }

Supports both LongMemEval-Oracle (`--data benchmarks/data/longmemeval_oracle.json`)
and distractor-augmented stress testing (`--distractors K` injects K real sessions
from other conversations into the haystack before the evidence sessions, simulating
LongMemEval-S high-noise conditions cleanly and deterministically).
"""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import re
import sys
import tempfile
import threading
import time
from typing import Any
import urllib.error
import urllib.request

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from core.backends import SQLiteMemoryBackend
from core.interpreter import run_source
from core.memgraph import MemoryGraph
from core.runtime import OpenAICompatibleProvider

WORKFLOW_PATH = Path(__file__).resolve().parent / "memory_agent.mn"
DEFAULT_DATA_PATH = REPO_ROOT / "benchmarks" / "data" / "longmemeval_oracle.json"
DEFAULT_OUTPUT_PATH = REPO_ROOT / "benchmarks" / "results" / "longmemeval_v2.json"

PINNED_RULES = [
    "Answer the user's question concisely and directly using ONLY the provided memory.",
    "Pay close attention to session_date, [SOURCE EVIDENCE], and Question Date for temporal calculations and latest updates.",
    "If the memory does not contain enough information to answer the question, explicitly say that the information was not mentioned and do not guess.",
]

STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "being",
    "have", "has", "had", "do", "does", "did", "will", "would", "could",
    "should", "may", "might", "can", "to", "of", "in", "for", "on", "with",
    "at", "by", "from", "as", "into", "about", "that", "this", "these",
    "those", "it", "its", "i", "me", "my", "mine", "you", "your", "we",
    "our", "they", "their", "what", "which", "who", "whom", "when", "where",
    "why", "how", "and", "or", "but", "if", "so", "than", "then", "too",
    "very", "just", "not", "no", "yes", "any", "all", "some", "many",
    "much", "more", "most", "tell", "say", "said", "talk", "talked",
}


def estimate_tokens(text: str) -> int:
    return max(1, len(text) // 4 + 1)


def tokenize(text: str) -> list[str]:
    return [t for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in STOPWORDS and len(t) > 1]


@dataclass
class UsageTracker:
    ingest_calls: int = 0
    ingest_prompt_tokens: int = 0
    ingest_completion_tokens: int = 0
    qa_calls: int = 0
    qa_prompt_tokens: int = 0
    qa_completion_tokens: int = 0
    elapsed_sec: float = 0.0

    def add_ingest(self, usage: dict[str, Any]) -> None:
        self.ingest_calls += 1
        self.ingest_prompt_tokens += int(usage.get("prompt_tokens", 0) or 0)
        self.ingest_completion_tokens += int(usage.get("completion_tokens", 0) or 0)

    def add_qa(self, usage: dict[str, Any]) -> None:
        self.qa_calls += 1
        self.qa_prompt_tokens += int(usage.get("prompt_tokens", 0) or 0)
        self.qa_completion_tokens += int(usage.get("completion_tokens", 0) or 0)

    @property
    def total_tokens(self) -> int:
        return (
            self.ingest_prompt_tokens
            + self.ingest_completion_tokens
            + self.qa_prompt_tokens
            + self.qa_completion_tokens
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "ingest_calls": self.ingest_calls,
            "ingest_prompt_tokens": self.ingest_prompt_tokens,
            "ingest_completion_tokens": self.ingest_completion_tokens,
            "qa_calls": self.qa_calls,
            "qa_prompt_tokens": self.qa_prompt_tokens,
            "qa_completion_tokens": self.qa_completion_tokens,
            "total_tokens": self.total_tokens,
            "elapsed_sec": round(self.elapsed_sec, 2),
        }


class InternClient:
    """Stdlib OpenAI-compatible client with non-thinking mode, pacing & exponential backoff."""

    def __init__(
        self,
        base_url: str,
        api_key: str,
        model: str,
        timeout: float = 90.0,
        min_interval: float = 0.65,
    ) -> None:
        cleaned = base_url.rstrip("/")
        self.chat_url = cleaned if cleaned.endswith("/chat/completions") else f"{cleaned}/chat/completions"
        self.api_key = api_key
        self.model = model
        self.timeout = timeout
        self.min_interval = min_interval
        self._lock = threading.Lock()
        self._last_req_ts = 0.0

    def _pace(self) -> None:
        if self.min_interval <= 0:
            return
        with self._lock:
            now = time.monotonic()
            wait = self.min_interval - (now - self._last_req_ts)
            if wait > 0:
                time.sleep(wait)
            self._last_req_ts = time.monotonic()

    def raw_post(
        self,
        url: str,
        method: str,
        headers: dict[str, str],
        body: dict[str, Any] | None,
        timeout: float,
    ) -> dict[str, Any]:
        payload = dict(body) if body is not None else None
        if payload is not None and "messages" in payload:
            payload.setdefault("chat_template_kwargs", {"enable_thinking": False})
        data_bytes = json.dumps(payload, ensure_ascii=False).encode("utf-8") if payload is not None else None

        last_err: Exception | None = None
        for attempt in range(7):
            self._pace()
            req = urllib.request.Request(url, data=data_bytes, headers=headers, method=method)
            try:
                with urllib.request.urlopen(req, timeout=timeout) as resp:
                    return json.loads(resp.read().decode("utf-8"))
            except urllib.error.HTTPError as exc:
                err_text = exc.read().decode("utf-8", errors="replace")[:300]
                last_err = RuntimeError(f"HTTP {exc.code}: {err_text}")
                if exc.code in {429, 500, 502, 503, 504} and attempt < 6:
                    time.sleep(min(30.0, 2.0 * (2**attempt)))
                    continue
                raise last_err from exc
            except Exception as exc:
                last_err = exc
                if attempt < 6:
                    time.sleep(min(20.0, 2.0 * (attempt + 1)))
                    continue
                raise
        assert last_err is not None
        raise last_err

    def chat(
        self,
        messages: list[dict[str, str]],
        *,
        max_tokens: int = 800,
        temperature: float = 0.0,
    ) -> tuple[str, dict[str, Any]]:
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}",
            "User-Agent": "Mnemo-Bench/2.0",
        }
        body = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        resp = self.raw_post(self.chat_url, "POST", headers, body, self.timeout)
        content = str(resp["choices"][0]["message"].get("content") or "").strip()
        usage = resp.get("usage") or {}
        return content, usage


def format_session_transcript(session_date: str, turns: list[dict[str, Any]], max_chars: int = 16000) -> str:
    lines = [f"=== Session Date: {session_date} ==="]
    total = 0
    for idx, turn in enumerate(turns, start=1):
        role = str(turn.get("role", "user")).upper()
        content = str(turn.get("content", "")).strip()
        if role == "ASSISTANT" and len(content) > 1200:
            content = content[:1200] + " ...[truncated]"
        line = f"[{idx}] {role}: {content}"
        if total + len(line) > max_chars:
            lines.append("...[session truncated]")
            break
        lines.append(line)
        total += len(line)
    return "\n".join(lines)


def render_pinned_rules_section() -> str:
    lines = [f"[#R{i}] {r}" for i, r in enumerate(PINNED_RULES, start=1)]
    return "[MUST RULES]\n" + "\n".join(lines)


def qa_prompt_messages(memory_section: str, question: str, question_date: str) -> list[dict[str, str]]:
    system_msg = (
        "You are Mnemo agent 'MemoryQA' executing method 'answer'. "
        "Follow all [MUST RULES] strictly. Keep your answer concise and grounded in the provided memory view."
    )
    goal = f"Question Date: {question_date} | Question: {question}"
    user_msg = f"Goal: {goal}\n\n{render_pinned_rules_section()}\n\n{memory_section}"
    return [
        {"role": "system", "content": system_msg},
        {"role": "user", "content": user_msg},
    ]


# ---------------------------------------------------------------------------
# System 1: Python Rolling Summary Baseline (py_summary)
# ---------------------------------------------------------------------------


def run_py_summary(
    item: dict[str, Any],
    client: InternClient,
    budget_tokens: int,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    usage = UsageTracker()
    summary = ""

    for sdate, turns in zip(item["haystack_dates"], item["haystack_sessions"]):
        transcript = format_session_transcript(sdate, turns)
        sys_msg = (
            "You maintain a concise rolling memory summary of a user's past conversations. "
            "Incorporate new facts, events, dates, numbers, items, preferences, and updates from the new session "
            "into the existing summary. Preserve exact dates and quantities. Keep the total summary under 700 words."
        )
        usr_msg = (
            f"Existing Summary:\n{summary or '(empty)'}\n\n"
            f"New Session:\n{transcript}\n\n"
            "Write the updated rolling memory summary:"
        )
        summary, u = client.chat(
            [{"role": "system", "content": sys_msg}, {"role": "user", "content": usr_msg}],
            max_tokens=900,
        )
        usage.add_ingest(u)

    rules_cost = sum(estimate_tokens(f"[#R{i}] {r}") for i, r in enumerate(PINNED_RULES, start=1))
    rem_tokens = max(100, budget_tokens - rules_cost)
    max_summary_chars = max(200, (rem_tokens - 1) * 4)
    truncated = len(summary) > max_summary_chars
    clipped_summary = summary[:max_summary_chars]
    mem_section = f"[MEMORY SUMMARY]\n{clipped_summary}"

    msgs = qa_prompt_messages(mem_section, item["question"], item["question_date"])
    answer, u_qa = client.chat(msgs, max_tokens=256)
    usage.add_qa(u_qa)
    usage.elapsed_sec = time.perf_counter() - t0
    return {
        "answer": answer,
        "usage": usage.to_dict(),
        "meta": {"summary_chars": len(summary), "truncated": truncated},
    }


# ---------------------------------------------------------------------------
# System 2: Python Turn-Pair BM25 RAG Baseline (py_rag)
# ---------------------------------------------------------------------------


def run_py_rag(
    item: dict[str, Any],
    client: InternClient,
    budget_tokens: int,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    usage = UsageTracker()

    chunks: list[dict[str, Any]] = []
    for s_idx, (sdate, turns) in enumerate(zip(item["haystack_dates"], item["haystack_sessions"])):
        i = 0
        while i < len(turns):
            u_turn = turns[i]
            pair_lines = [
                f"[Session {sdate}] {str(u_turn.get('role', 'user')).upper()}: {str(u_turn.get('content', '')).strip()}"
            ]
            if i + 1 < len(turns) and turns[i + 1].get("role") == "assistant":
                a_text = str(turns[i + 1].get("content", "")).strip()
                if len(a_text) > 900:
                    a_text = a_text[:900] + " ...[truncated]"
                pair_lines.append(f"ASSISTANT: {a_text}")
                step = 2
            else:
                step = 1
            text = "\n".join(pair_lines)
            chunks.append(
                {
                    "session_idx": s_idx,
                    "turn_idx": i,
                    "text": text,
                    "tokens": tokenize(text),
                }
            )
            i += step

    q_tokens = tokenize(item["question"])
    n_docs = max(1, len(chunks))
    avgdl = sum(len(c["tokens"]) for c in chunks) / n_docs if chunks else 1.0
    df: Counter[str] = Counter()
    for c in chunks:
        for tok in set(c["tokens"]):
            df[tok] += 1

    k1, b = 1.5, 0.75
    scored: list[tuple[float, int, dict[str, Any]]] = []
    for idx, c in enumerate(chunks):
        tf = Counter(c["tokens"])
        dl = len(c["tokens"]) or 1
        score = 0.0
        for qt in q_tokens:
            if qt not in tf:
                continue
            idf = math.log((n_docs - df[qt] + 0.5) / (df[qt] + 0.5) + 1.0)
            freq = tf[qt]
            score += idf * (freq * (k1 + 1.0)) / (freq + k1 * (1.0 - b + b * dl / avgdl))
        scored.append((score, idx, c))

    scored.sort(key=lambda x: (-x[0], -x[1]))

    rules_cost = sum(estimate_tokens(f"[#R{i}] {r}") for i, r in enumerate(PINNED_RULES, start=1))
    used = rules_cost
    selected: list[dict[str, Any]] = []
    for _, _, c in scored:
        cost = estimate_tokens(c["text"])
        if used + cost > budget_tokens:
            continue
        selected.append(c)
        used += cost

    selected.sort(key=lambda c: (c["session_idx"], c["turn_idx"]))
    mem_section = "[RETRIEVED MEMORY]\n" + "\n---\n".join(c["text"] for c in selected)

    msgs = qa_prompt_messages(mem_section, item["question"], item["question_date"])
    answer, u_qa = client.chat(msgs, max_tokens=256)
    usage.add_qa(u_qa)
    usage.elapsed_sec = time.perf_counter() - t0
    return {
        "answer": answer,
        "usage": usage.to_dict(),
        "meta": {
            "total_chunks": len(chunks),
            "selected_chunks": len(selected),
            "est_view_tokens": used,
        },
    }


# ---------------------------------------------------------------------------
# System 3: Mnemo (100% .mn: write + evolve + query + expand + answer in MnemoVM)
# ---------------------------------------------------------------------------


def run_mnemo(
    item: dict[str, Any],
    client: InternClient,
    budget_tokens: int,
    mn_source: str,
) -> dict[str, Any]:
    """Pure dataset driver: ALL ingestion, schema extraction, versioning, ranking,
    two-tier expand(), and QA run inside `memory_agent.mn` on MnemoVM."""
    t0 = time.perf_counter()
    usage = UsageTracker()
    phase_ref = ["ingest"]

    def tracked_transport(
        url: str,
        method: str,
        headers: dict[str, str],
        body: dict[str, Any] | None,
        timeout: float,
    ) -> dict[str, Any]:
        resp = client.raw_post(url, method, headers, body, timeout)
        if isinstance(resp, dict) and "usage" in resp:
            if phase_ref[0] == "ingest":
                usage.add_ingest(resp["usage"])
            else:
                usage.add_qa(resp["usage"])
        return resp

    effective_source = mn_source
    if budget_tokens != 1500:
        effective_source = re.sub(r"budget:\s*\d+", f"budget: {budget_tokens}", mn_source)

    extract_retries = 0
    parse_fails = 0
    with tempfile.TemporaryDirectory(prefix="mnemo_lme2_") as tmpdir:
        db_path = Path(tmpdir) / "user_mem.sqlite"
        provider = OpenAICompatibleProvider(
            base_url=client.chat_url,
            api_key=client.api_key,
            model=client.model,
            timeout=client.timeout,
            max_tokens=256,
            transport=tracked_transport,
        )

        # Phase 1: Ingest every session strictly via `.mn` workflow `ingest_session`
        phase_ref[0] = "ingest"
        for sdate, turns in zip(item["haystack_dates"], item["haystack_sessions"]):
            transcript = format_session_transcript(sdate, turns)
            r_ing = run_source(
                effective_source,
                filename=str(WORKFLOW_PATH),
                workflow_name="ingest_session",
                entry_args={"session_date": sdate, "transcript": transcript},
                db_path=db_path,
                provider=provider,
                trace_enabled=True,
            )
            for ev in r_ing.trace:
                if ev.get("event") == "memory_extract":
                    extract_retries += int(ev.get("retries", 0) or 0)
                    if not ev.get("parse_ok", True):
                        parse_fails += 1

        # Phase 2: Answer question strictly via `.mn` workflow `answer_question`
        phase_ref[0] = "qa"
        r_qa = run_source(
            effective_source,
            filename=str(WORKFLOW_PATH),
            workflow_name="answer_question",
            entry_args={"question": item["question"], "question_date": item["question_date"]},
            db_path=db_path,
            provider=provider,
            trace_enabled=True,
        )
        answer = str(r_qa.value or "").strip()

        # Inspect persisted SQLite graph metrics (read-only audit)
        graph = MemoryGraph(SQLiteMemoryBackend(db_path))
        all_nodes = graph.all_nodes()
        all_edges = graph.all_edges()
        active_fact_count = sum(1 for n in all_nodes if n.layer == "UserMem.facts" and n.status == "Active")
        superseded_fact_count = sum(1 for n in all_nodes if n.layer == "UserMem.facts" and n.status == "Superseded")
        retracted_fact_count = sum(1 for n in all_nodes if n.layer == "UserMem.facts" and n.status == "Retracted")
        lesson_count = sum(1 for n in all_nodes if n.layer == "UserMem.prefs" and n.status == "Active")
        contradicts_count = sum(1 for e in all_edges if e.kind == "contradicts")

        view_ev = next((ev for ev in reversed(r_qa.trace) if ev.get("event") == "view_project"), {})

    usage.elapsed_sec = time.perf_counter() - t0
    return {
        "answer": answer,
        "usage": usage.to_dict(),
        "meta": {
            "active_facts": active_fact_count,
            "superseded_facts": superseded_fact_count,
            "retracted_facts": retracted_fact_count,
            "lessons": lesson_count,
            "contradicts_edges": contradicts_count,
            "view_facts": view_ev.get("facts"),
            "view_lessons": view_ev.get("lessons"),
            "view_evidence": view_ev.get("evidence"),
            "view_truncated": view_ev.get("truncated"),
            "extract_retries": extract_retries,
            "parse_fails": parse_fails,
        },
    }


# ---------------------------------------------------------------------------
# Official LongMemEval LLM-as-a-Judge Evaluator
# ---------------------------------------------------------------------------


def judge_answer(
    item: dict[str, Any],
    hypothesis: str,
    client: InternClient,
) -> tuple[bool, str]:
    qid = item["question_id"]
    qtype = item["question_type"]
    q = item["question"]
    ans = item["answer"]

    if qid.endswith("_abs"):
        prompt = (
            f"I will give you an unanswerable question, an explanation, and a response from a model. "
            f"Please answer yes if the model correctly identifies the question as unanswerable. "
            f"The model could say that the information is incomplete, or some other information is given "
            f"but the asked information is not.\n\n"
            f"Question: {q}\n\nExplanation: {ans}\n\nModel Response: {hypothesis}\n\n"
            f"Does the model correctly identify the question as unanswerable? Answer yes or no only."
        )
    elif qtype == "knowledge-update":
        prompt = (
            f"I will give you a question, a correct answer, and a response from a model. "
            f"Please answer yes if the response contains the correct answer. Otherwise, answer no. "
            f"If the response is equivalent to the correct answer or contains all the intermediate steps "
            f"to get the correct answer, you should also answer yes. If the response only contains a subset "
            f"of the information required by the answer, answer no. "
            f"If the response contains some previous information along with an updated answer, "
            f"the response should be considered as correct as long as the updated answer is the required answer.\n\n"
            f"Question: {q}\n\nCorrect Answer: {ans}\n\nModel Response: {hypothesis}\n\n"
            f"Is the model response correct? Answer yes or no only."
        )
    elif qtype == "temporal-reasoning":
        prompt = (
            f"I will give you a question, a correct answer, and a response from a model. "
            f"Please answer yes if the response contains the correct answer. Otherwise, answer no. "
            f"If the response is equivalent to the correct answer or contains all the intermediate steps "
            f"to get the correct answer, you should also answer yes. If the response only contains a subset "
            f"of the information required by the answer, answer no. "
            f"Do not penalize off-by-one errors for the number of days. If the question asks for the number "
            f"of days/weeks/months, etc., and the model makes off-by-one errors (e.g., predicting 19 days when "
            f"the answer is 18), the response should be considered as correct.\n\n"
            f"Question: {q}\n\nCorrect Answer: {ans}\n\nModel Response: {hypothesis}\n\n"
            f"Is the model response correct? Answer yes or no only."
        )
    else:
        prompt = (
            f"I will give you a question, a correct answer, and a response from a model. "
            f"Please answer yes if the response contains the correct answer. Otherwise, answer no. "
            f"If the response is equivalent to the correct answer or contains all the intermediate steps "
            f"to get the correct answer, you should also answer yes. If the response only contains a subset "
            f"of the information required by the answer, answer no.\n\n"
            f"Question: {q}\n\nCorrect Answer: {ans}\n\nModel Response: {hypothesis}\n\n"
            f"Is the model response correct? Answer yes or no only."
        )

    verdict_text, _ = client.chat([{"role": "user", "content": prompt}], max_tokens=16)
    first_word = re.findall(r"[a-z]+", verdict_text.lower())
    return bool(first_word and first_word[0] == "yes"), verdict_text


# ---------------------------------------------------------------------------
# Deterministic Sampling, Optional Distractor Injection & Reporting
# ---------------------------------------------------------------------------


def select_questions(
    data: list[dict[str, Any]],
    limit: int,
    distractors: int = 0,
) -> list[dict[str, Any]]:
    buckets: dict[str, list[dict[str, Any]]] = {
        "knowledge-update": [],
        "multi-session": [],
        "temporal-reasoning": [],
        "abstention": [],
    }
    for item in data:
        if item["question_id"].endswith("_abs"):
            buckets["abstention"].append(item)
        elif item["question_type"] in buckets:
            buckets[item["question_type"]].append(item)

    if limit == 4:
        quotas = {"knowledge-update": 1, "multi-session": 1, "temporal-reasoning": 1, "abstention": 1}
    elif limit == 24:
        quotas = {"knowledge-update": 10, "multi-session": 6, "temporal-reasoning": 4, "abstention": 4}
    elif limit == 48:
        quotas = {"knowledge-update": 18, "multi-session": 12, "temporal-reasoning": 10, "abstention": 8}
    else:
        weights = [
            ("knowledge-update", 0.38),
            ("multi-session", 0.26),
            ("temporal-reasoning", 0.20),
            ("abstention", 0.16),
        ]
        quotas = {k: max(1, round(limit * w)) for k, w in weights}

    # Build a pool of real distractor sessions from single-session items not in our eval set
    distractor_pool: list[tuple[str, list[dict[str, Any]]]] = []
    for item in data:
        if item["question_type"] in ("single-session-user", "single-session-assistant", "single-session-preference"):
            if not item["question_id"].endswith("_abs") and item["haystack_sessions"]:
                distractor_pool.append((item["haystack_dates"][0], item["haystack_sessions"][0]))

    selected: list[dict[str, Any]] = []
    d_cursor = 0
    for cat in ["knowledge-update", "multi-session", "temporal-reasoning", "abstention"]:
        for item in buckets[cat][: quotas[cat]]:
            tagged = dict(item)
            tagged["_category"] = cat
            if distractors > 0 and distractor_pool:
                # Interleave K real distractor sessions around the evidence sessions deterministically
                orig_dates = list(item["haystack_dates"])
                orig_sess = list(item["haystack_sessions"])
                extra_dates: list[str] = []
                extra_sess: list[list[dict[str, Any]]] = []
                for _ in range(distractors):
                    dd, ds = distractor_pool[d_cursor % len(distractor_pool)]
                    d_cursor += 1
                    extra_dates.append(dd)
                    extra_sess.append(ds)
                # Place half before and half interleaved after first evidence session
                half = distractors // 2
                new_dates = extra_dates[:half] + orig_dates[:1] + extra_dates[half:] + orig_dates[1:]
                new_sess = extra_sess[:half] + orig_sess[:1] + extra_sess[half:] + orig_sess[1:]
                tagged["haystack_dates"] = new_dates
                tagged["haystack_sessions"] = new_sess
            selected.append(tagged)
    return selected[:limit]


def summarize_results(records: list[dict[str, Any]]) -> dict[str, Any]:
    systems = ["py_summary", "py_rag", "mnemo"]
    cats = ["knowledge-update", "multi-session", "temporal-reasoning", "abstention", "OVERALL"]
    summary: dict[str, dict[str, Any]] = {s: {} for s in systems}

    for sys_name in systems:
        for cat in cats:
            subset = records if cat == "OVERALL" else [r for r in records if r["category"] == cat]
            if not subset:
                continue
            n = len(subset)
            correct = sum(1 for r in subset if r["systems"][sys_name]["correct"])
            avg_ing = sum(
                r["systems"][sys_name]["usage"]["ingest_prompt_tokens"]
                + r["systems"][sys_name]["usage"]["ingest_completion_tokens"]
                for r in subset
            ) / n
            avg_qa_in = sum(r["systems"][sys_name]["usage"]["qa_prompt_tokens"] for r in subset) / n
            avg_qa_tot = sum(
                r["systems"][sys_name]["usage"]["qa_prompt_tokens"]
                + r["systems"][sys_name]["usage"]["qa_completion_tokens"]
                for r in subset
            ) / n
            avg_total = sum(r["systems"][sys_name]["usage"]["total_tokens"] for r in subset) / n
            avg_sec = sum(r["systems"][sys_name]["usage"]["elapsed_sec"] for r in subset) / n
            summary[sys_name][cat] = {
                "n": n,
                "correct": correct,
                "accuracy": round(correct / n, 4),
                "avg_ingest_tokens": round(avg_ing, 1),
                "avg_qa_prompt_tokens": round(avg_qa_in, 1),
                "avg_qa_total_tokens": round(avg_qa_tot, 1),
                "avg_total_tokens": round(avg_total, 1),
                "amortized_10q_tokens": round(avg_ing + 10 * avg_qa_tot, 1),
                "avg_sec": round(avg_sec, 2),
            }
    return summary


def print_summary_table(summary: dict[str, dict[str, Any]]) -> None:
    cats = ["knowledge-update", "multi-session", "temporal-reasoning", "abstention", "OVERALL"]
    print("\n" + "=" * 96)
    print(f"{'Category':<22} | {'py_summary':<21} | {'py_rag (BM25)':<21} | {'mnemo (100% .mn)':<21}")
    print("-" * 96)
    for cat in cats:
        cells = []
        for s in ["py_summary", "py_rag", "mnemo"]:
            st = summary[s].get(cat)
            if not st:
                cells.append("n/a")
            else:
                pct = st["accuracy"] * 100
                cells.append(f"{st['correct']}/{st['n']} ({pct:5.1f}%)")
        print(f"{cat:<22} | {cells[0]:<21} | {cells[1]:<21} | {cells[2]:<21}")
    print("-" * 96)
    for metric, label in [
        ("avg_qa_prompt_tokens", "Avg QA Prompt Tok"),
        ("avg_ingest_tokens", "Avg Ingest Tok (1x)"),
        ("avg_total_tokens", "Total Tok (1 query)"),
        ("amortized_10q_tokens", "Total Tok (10 queries)"),
        ("avg_sec", "Avg Latency (s)"),
    ]:
        vals = [str(summary[s]["OVERALL"][metric]) for s in ["py_summary", "py_rag", "mnemo"]]
        print(f"{label:<22} | {vals[0]:<21} | {vals[1]:<21} | {vals[2]:<21}")
    print("=" * 96 + "\n")


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Track A LongMemEval benchmark (Python baselines vs 100% .mn Mnemo).")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA_PATH)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_PATH)
    parser.add_argument("--limit", type=int, default=24)
    parser.add_argument("--distractors", type=int, default=0, help="Inject K real distractor sessions per question")
    parser.add_argument("--budget", type=int, default=1500)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--min-interval", type=float, default=0.65)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--model", type=str, default=os.environ.get("INTERN_MODEL", "intern-s2"))
    args = parser.parse_args()

    base_url = os.environ.get("INTERN_BASE_URL", "").strip()
    api_key = os.environ.get("INTERN_API_KEY", "").strip()
    if not base_url or not api_key:
        print("ERROR: INTERN_BASE_URL and INTERN_API_KEY must be set.", file=sys.stderr)
        return 1

    if not args.data.exists():
        print(f"ERROR: Dataset not found at {args.data}", file=sys.stderr)
        return 1

    mn_source = WORKFLOW_PATH.read_text(encoding="utf-8")
    data = json.loads(args.data.read_text(encoding="utf-8"))
    items = select_questions(data, args.limit, distractors=args.distractors)
    client = InternClient(base_url, api_key, args.model, min_interval=args.min_interval)

    existing_by_qid: dict[str, dict[str, Any]] = {}
    if args.resume and args.output.exists():
        try:
            prev = json.loads(args.output.read_text(encoding="utf-8"))
            for r in prev.get("records", []):
                if isinstance(r, dict) and "question_id" in r:
                    existing_by_qid[r["question_id"]] = r
        except Exception:
            pass

    print(
        f"Running Track A LongMemEval | n={len(items)} (cached={len(existing_by_qid)}) | "
        f"distractors={args.distractors} | budget={args.budget} tok | workers={args.workers} | model={args.model}",
        flush=True,
    )

    save_lock = threading.Lock()
    indexed_records: dict[int, dict[str, Any]] = {}

    def save_progress() -> None:
        ordered = [indexed_records[i] for i in sorted(indexed_records)]
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps(
                {
                    "config": {
                        "dataset": str(args.data.name),
                        "limit": len(items),
                        "distractors": args.distractors,
                        "budget_tokens": args.budget,
                        "model": args.model,
                    },
                    "summary": summarize_results(ordered) if ordered else {},
                    "records": ordered,
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )

    def eval_one(idx: int, item: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        qid = item["question_id"]
        if qid in existing_by_qid:
            rec = existing_by_qid[qid]
            with save_lock:
                indexed_records[idx] = rec
            return idx, rec

        cat = item["_category"]
        raw_chars = sum(len(m.get("content", "")) for s in item["haystack_sessions"] for m in s)
        sys_results: dict[str, Any] = {}
        for sys_name, fn in [
            ("py_summary", lambda it: run_py_summary(it, client, args.budget)),
            ("py_rag", lambda it: run_py_rag(it, client, args.budget)),
            ("mnemo", lambda it: run_mnemo(it, client, args.budget, mn_source)),
        ]:
            out = fn(item)
            ok, verdict = judge_answer(item, out["answer"], client)
            out["correct"] = ok
            out["judge_raw"] = verdict
            sys_results[sys_name] = out

        marks = " | ".join(
            f"{s}:{'OK' if sys_results[s]['correct'] else 'XX'}"
            for s in ["py_summary", "py_rag", "mnemo"]
        )
        m_meta = sys_results["mnemo"]["meta"]
        print(
            f"[{idx:02d}/{len(items):02d}] {qid} ({cat}, {len(item['haystack_sessions'])}s) -> {marks} | "
            f"mnemo(act={m_meta['active_facts']}, sup={m_meta['superseded_facts']}, ev={m_meta['view_evidence']}, ret={m_meta['extract_retries']}, pfail={m_meta['parse_fails']})",
            flush=True,
        )
        rec = {
            "question_id": qid,
            "category": cat,
            "question_type": item["question_type"],
            "question_date": item["question_date"],
            "question": item["question"],
            "ground_truth": item["answer"],
            "num_sessions": len(item["haystack_sessions"]),
            "raw_chars": raw_chars,
            "systems": sys_results,
        }
        with save_lock:
            indexed_records[idx] = rec
            save_progress()
        return idx, rec

    if args.workers <= 1:
        for idx, item in enumerate(items, start=1):
            eval_one(idx, item)
    else:
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futs = [pool.submit(eval_one, idx, item) for idx, item in enumerate(items, start=1)]
            for fut in as_completed(futs):
                fut.result()

    records = [indexed_records[i] for i in sorted(indexed_records)]
    summary = summarize_results(records)
    print_summary_table(summary)
    save_progress()
    print(f"Saved detailed results to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
