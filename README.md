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

1. **Declarative Memory Views (`view`) — Replace Manual Prompt Concatenation**
   Memory is built into the language in four distinct layers: `rule` (pinned instructions never dropped by truncation), `fact` (typed records with logical `key(...)` and `on_write` checks), `lesson` (experience with `half_life` decay), and `episode` (short-term working logs). Calling an agent takes a declarative `view { must, facts, recall, tenant, strip, budget }` — the code itself specifies exactly what the agent sees.
2. **Controlled Memory Evolution — Keep Long-Running State Clean and Traceable**
   Built-in operations (`assert`, `supersede`, `retract`, `distill`, `decay`, `compact ... preserving [...]`) govern how memory changes over time: tracking conflicts, superseding old facts, blocking retracted topics from creeping back during summarization, and preserving trust levels (`@Trusted`, `@Verified`, `@Empirical`, `@Untrusted`) so unverified inputs cannot silently become verified facts without passing a pure `declassify` check.
3. **Compile-Time Memory Verification for AI-Authored Code**
   Designed for workflows written and iterated on by AI coding agents. Before spending a single token on an LLM call, `mnemo.py check --json` verifies layer schemas, `strip` field names, pinned-rule retention in `compact`, trust-level flow, read/write permissions, and version matching — emitting structured JSON diagnostics with exact source spans and `fix_hint` guidance.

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

## Documentation

- Reference Manual (LaTeX / PDF): [docs/Mnemo_语言参考手册.tex](docs/Mnemo_语言参考手册.tex) / [docs/Mnemo_语言参考手册.pdf](docs/Mnemo_语言参考手册.pdf)
- Reference Manual (Markdown, audited by `scripts/audit.py`): [docs/Mnemo_语言参考手册.md](docs/Mnemo_语言参考手册.md)
- Original Design Spec: [TASK_SPEC.md](TASK_SPEC.md)
