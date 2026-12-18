# Mnemo — A Memory-First Multi-Agent Programming Language

**Mnemo** (`.mn`) is a zero-dependency, statically verified, memory-centric programming language and durable VM runtime designed specifically for **AI-authored and AI-executed multi-agent workflows**.

Instead of relying on fragile prompt conventions and scattered markdown scratchpads, Mnemo promotes **epistemic memory layers, provenance lattices, scoped sandboxes, affine/borrowed budgets, versioned witnesses, and durable algebraic effects** into first-class language primitives verified at compile time.

## Architecture

```text
┌─────────────────────────────────────────────────────────────────────────┐
│ Layer 3: Pluggable Drivers & App Bindings                               │
│   MemoryBackend (Memory / SQLite / MarkdownVault) | SandboxDriver (CoW) │
│   EffectHandler (CLI / JSON / Checkpoint-Resume)  | ModelProvider       │
├─────────────────────────────────────────────────────────────────────────┤
│ Layer 2: Versioned Memory Graph & Durable VM Microkernel                │
│   Content-Addressed Memory Graph | Out-of-Band Provenance & [#Ref]      │
│   RAII Sandbox & Budget GC | Non-Amplifying Compact | Durable Replay    │
├─────────────────────────────────────────────────────────────────────────┤
│ Layer 1: Core PL Frontend & Static Analyzer                             │
│   Lexer / Parser (Single-Source EBNF) | Typed Memory Schema & Keys      │
│   Region Isolation | Practical IFC Lattice | Witness<v,r> | Effects     │
└─────────────────────────────────────────────────────────────────────────┘
```

## Key Language Features

- **Four Epistemic Memory Layers**: `rule` (pinned, cannot be dropped in compaction), `fact` (typed schema + logical `key(...)` + `on_write` guard + `Active/Superseded/Retracted` lifecycle), `lesson` (`half_life` decay + `distill`), and `episode` (budgeted working trace).
- **Out-of-Band Provenance & Ephemeral Handles**: Models receive clean payloads with session-scoped handles (`[#F1]`, `[#L1]`) and stripped blind-review fields, while policies audit `record.@provenance` and `record.@version` out-of-band.
- **Anti-Laundering Compaction**: `compact(ep) preserving [Space.rules, ...]` statically verifies pinned rule preservation and prevents trust amplification without a pure `declassify` guard.
- **Scoped Sandboxes & Affine/Borrowed Budgets**: `using sb = sandbox(caps=[...], budget=b)` enforces lexical non-escape, capability checks (`fs.ro` vs `fs.rw`), RAII cleanup on abort, and budget non-duplication via `split`/`join_budget` and scoped `carve`.
- **Single-Level Version Polymorphism (`Witness<v, r>`)**: Compile-time nominal version tracking plus runtime SHA-256 verification prevents merging stale reviews against modified states.
- **Durable Algebraic Effects (`perform AskHuman`)**: Hierarchical lexical effect keys enable deterministic suspend (exit code `3` + `checkpoint.json`) and cross-process `resume` without re-invoking previously completed agents.
- **AI-Native JSON Diagnostics**: Every CLI command supports `--json` for compiler-in-the-loop self-repair.

## Quickstart

Requires Python 3.10+ (runtime uses **Python standard library only**; `pytest` is used for tests).

```bash
# Type-check & static safety verification
python3 mnemo.py check examples/01_memory_algebra.mn --json

# Run a workflow with SQLite + MarkdownVault persistence (deterministic offline by default)
python3 mnemo.py run examples/01_memory_algebra.mn --db mem.sqlite --vault ./vault --trace

# Run with an OpenAI-compatible endpoint (reads INTERN_BASE_URL / INTERN_API_KEY / INTERN_MODEL)
python3 mnemo.py models
python3 mnemo.py run examples/01_memory_algebra.mn --provider openai --model intern-s2

# Suspend on human gate (exit code 3) and resume deterministically
python3 mnemo.py run examples/04_durable_human_gate.mn --checkpoint ckpt.json
python3 mnemo.py resume ckpt.json --input '{"choice":"branch_a"}' --db mem.sqlite --vault ./vault

# Inspect memory graph and run Semantic GC
python3 mnemo.py inspect-mem mem.sqlite --graph
python3 mnemo.py gc mem.sqlite --decay-steps 1
```

## Applications Built with Mnemo

- **[Scholar Assistant](apps/scholar_assistant/README.md)**: A zero-dependency scientific literature research assistant powered by 4 statically verified `.mn` workflows (`ingest_paper.mn`, `ask_question.mn`, `synthesize_survey.mn`, `retract_paper.mn`), featuring automatic cross-paper contradiction tracking, blind-review `Witness<v, r>` survey synthesis, durable human approval gates, anti-zombie paper retraction, and SQLite + Markdown Vault persistence.

## Development & Specification

See [TASK_SPEC.md](TASK_SPEC.md) for the complete specification and [docs/Mnemo_语言参考手册.md](docs/Mnemo_语言参考手册.md) for the full language reference manual.
