# Mnemo — A Memory-First Multi-Agent Programming Language

**Mnemo** (`.mn`) is a zero-dependency programming language and runtime built around a simple premise: **in multi-agent systems, memory is the program's brain, not a pile of strings.**

## Why a New Language?

Traditional languages (C, Java, Python) assume *code drives execution and memory is passive storage*. In multi-agent AI applications, that relationship flips: **what you place inside an agent's context window directly determines what the agent does.**

Writing multi-agent systems in Python today forces a split between two disconnected worlds:
- Structured Python dicts, SQLite tables, and vector stores (which Python understands, but LLMs do not directly operate inside);
- Flat prompt strings concatenated via `f"..."` (which LLMs read, but Python treats as opaque `str`).

As workflows run over dozens of rounds and multiple roles, this split causes three structural problems:
1. **Context assembly turns into fragile string glue**: truncating long histories silently drops critical rules, stripping bias fields breaks on typos, and reading the code no longer tells you what each agent actually sees.
2. **Long-running memory inevitably degrades**: old and new conclusions contradict each other, deprecated policies sneak back during periodic summarization, and unverified guesses or external snippets get mixed into formal knowledge.
3. **Hard for AI to write and verify reliably**: when an LLM writes Python + framework glue code, memory-contract bugs are syntactically valid Python and only surface after spending tokens on live model calls.

## Three Core Language Pillars

1. **Declarative Two-Tier Memory Views (`view` + `facts.query` + `expand`) — Replace Manual Prompt Concatenation**
   Memory is built into the language in four distinct layers: `rule` (pinned instructions never dropped by truncation), `fact` (typed records with logical `key(...)` and `on_write` checks), `lesson` (experience with `half_life` decay), and `episode` (raw working logs). Calling an agent takes a declarative `view { must, facts, recall, evidence, tenant, strip, budget }`:
   - `facts: UserMem.facts.active().query(question, top_k = 12)` performs Active-only BM25 ranking (automatically excluding `Superseded` and `Retracted` facts) and restores chronological order.
   - `evidence: expand(UserMem.facts, question, top_k = 2)` traverses `source_refs` / `derived_from` edges on demand to drill back into the exact raw dialogue turns behind top active facts — unifying compact structured memory and raw-text RAG inside one budget-enforced view.
2. **Closed-Loop Memory Evolution Inside `.mn` (`Curator.extract`, `assert`, `supersede`, `retract`, `distill`, `compact`)**
   Both the read and write sides of memory live inside `.mn` without Python prompt glue. `Curator.extract(transcript, session_date = d, source = ep, facts = UserMem.facts, lessons = UserMem.prefs)` derives the extraction JSON schema directly from the `.mn` `memory` declaration, enforces `response_format` + automatic retry on malformed output, runs `on_write` guards, commits `assert`/`supersede`/`retract`/`lesson` updates, and links every written record back to its raw `source` episode. Built-in `compact(ep) preserving [rules]` and trust-level labels (`@Trusted`, `@Verified`, `@Empirical`, `@Untrusted`) prevent pinned-rule loss and unverified trust promotion without passing a pure `declassify` check.
3. **Compile-Time Memory Verification for AI-Authored Code**
   Designed for workflows written and iterated on by AI coding agents. Before spending a single token on an LLM call, `mnemo.py check --json` verifies layer schemas, `strip` field names, pinned-rule retention in `compact`, trust-level flow, agent `reads`/`writes` boundaries (including `extract()` write permissions and mandatory `tenant = ...` on tenant-isolated memories), and version matching — emitting structured JSON diagnostics with exact source spans and `fix_hint` guidance.

### Supporting Runtime Capabilities

To keep memory consistent in real-world execution, the runtime also provides:
- **Isolated Parallel Exploration & Versioned Merge**: `parallel` branches with private bindings, scoped copy-on-write sandboxes (`using sb = sandbox(...)`), budget ownership (`carve` / `split`), and version-bound review certificates (`Witness<v, r>`) so only verified snapshots merge back into shared memory.
- **Pause-and-Resume with Zero Duplicate Model Calls**: `perform AskHuman(...)` suspends cleanly (exit code `3` + `checkpoint.json`) and replays prior model calls from a deterministic log on `resume`, committing memory updates atomically to SQLite and human-readable Markdown Vaults.

## Architecture

```text
┌─────────────────────────────────────────────────────────────────────────┐
│ Layer 3: Pluggable Storage & Model Drivers                              │
│   MemoryBackend (InMemory / SQLite / MarkdownVault) | SandboxDriver     │
│   ModelProvider (DeterministicOffline / OpenAI-compatible) | Effects    │
├─────────────────────────────────────────────────────────────────────────┤
│ Layer 2: Versioned Memory Graph & Runtime (Mnemo VM)                    │
│   Content-Addressed Memory Graph | Declarative View Projection          │
│   Controlled Compaction & Evolution | Scoped Sandbox & Replay Runtime   │
├─────────────────────────────────────────────────────────────────────────┤
│ Layer 1: Core Language Frontend & Static Checker                        │
│   Lexer / LL(1) Parser (Single-Source EBNF) | Memory Schema & Views     │
│   Trust-Level Flow | Region Isolation | Witness<v,r> | Effect Checks    │
└─────────────────────────────────────────────────────────────────────────┘
```

## Quickstart

Requires Python 3.10+ (compiler and VM use **Python standard library only**; `pytest` is used for tests).

```bash
# Static check with structured JSON diagnostics (zero LLM calls)
python3 mnemo.py check examples/01_memory_algebra.mn --json

# Run a workflow with SQLite + MarkdownVault persistence (deterministic offline by default)
python3 mnemo.py run examples/01_memory_algebra.mn --db mem.sqlite --vault ./vault --trace

# Run with an OpenAI-compatible endpoint (reads INTERN_BASE_URL / INTERN_API_KEY / INTERN_MODEL)
python3 mnemo.py models
python3 mnemo.py run examples/01_memory_algebra.mn --provider openai --model intern-s2

# Pause for human decision (exit code 3) and resume without repeating prior model calls
python3 mnemo.py run examples/04_durable_human_gate.mn --checkpoint ckpt.json
python3 mnemo.py resume ckpt.json --input '{"choice":"branch_a"}' --db mem.sqlite --vault ./vault

# Inspect memory graph and clean up decayed lessons / conflicts
python3 mnemo.py inspect-mem mem.sqlite --graph
python3 mnemo.py gc mem.sqlite --decay-steps 1
```

## Empirical Evaluation (Dual-Track)

All benchmarks run locally with `intern-s2` (`temperature=0`, non-thinking mode) under identical inputs and budgets:

### Track A: Official LongMemEval (100% `.mn` `memory_agent.mn`, 1500-token QA budget, Official LLM-as-a-Judge)

- **LongMemEval-Oracle (48 questions, 2–4 sessions/q)**: `mnemo` achieves **70.8% (34/48)** vs `py_rag (BM25)` **66.7% (32/48)** and `py_summary` **77.1% (37/48)** — delivering **3× RAG accuracy on `multi-session` (50.0% vs 16.7%)** and **100% (8/8) on `abstention`**. (5 of Mnemo's 14 misses occurred before enabling `response_format: json_object`; excluding those 5, `mnemo` scored 79.1%.)
- **High-Noise Distractor Stress Test (16 questions × `+6` real distractor sessions = 8–10 sessions/q, ~100K–130K raw chars → 1500-token QA budget, with `response_format`)**:
  - `py_summary` collapses to **31.2% (5/16)** (`0/6` on `knowledge-update`, `0/4` on `multi-session`);
  - `py_rag (BM25)` scores **62.5% (10/16)** (`1/3 = 33.3%` on `temporal-reasoning`);
  - `mnemo` (100% `.mn`, **0 parse failures across ~140 sessions**) scores **62.5% (10/16)** — **2× `py_summary`** and **100% (3/3) on `temporal-reasoning`** via two-tier `expand()` source drill-down.

### Track B: AI-Writes-Code Controlled Study (8 Multi-Agent Memory Tasks, Python Memory SDK vs Mnemo)

| Metric | Python Memory SDK | Mnemo (`.mn`) |
| :--- | :---: | :---: |
| Attempt-1 Zero-Bug Pass Rate | 2/8 (25.0%) | 2/8 (25.0%) |
| After Static-Check Auto-Repair (0 runtime LLM tokens) | n/a (no static checker) | **6/8 (75.0%)** |
| Silent Invariant Violations (exit code 0, broke memory rule) | 1/8 (+ 5 crashes/errors) | **0/8 (0.0%)** |
| Static Errors Caught Before Execution (0 runtime tokens) | 0 | **11** |
| Avg Total LOC / Prompt-Guard Glue LOC | 38.5 / 3.6 (9%) | **36.1 / 2.0 (6%)** |

```bash
# Reproduce Track A (LongMemEval) and Track B (AI-Codegen Python vs Mnemo)
python3 benchmarks/longmemeval/run_benchmark.py --limit 16 --distractors 6 --budget 1500
python3 benchmarks/codegen_eval/run_track_b.py
```

## Documentation

- Reference Manual (LaTeX / PDF): [docs/Mnemo_语言参考手册.tex](docs/Mnemo_语言参考手册.tex) / [docs/Mnemo_语言参考手册.pdf](docs/Mnemo_语言参考手册.pdf)
- Reference Manual (Markdown, audited by `scripts/audit.py`): [docs/Mnemo_语言参考手册.md](docs/Mnemo_语言参考手册.md)
- Original Design Spec: [TASK_SPEC.md](TASK_SPEC.md)
