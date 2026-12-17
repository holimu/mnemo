# Mnemo：以记忆为核心的多智能体基座语言——开发实现方案（TASK_SPEC）

本方案采用**“核心语言层（所有权、区域隔离、非放大血缘、版本见证、代数效应）+ 声明式记忆视图与代数层 + 可插拔版本化记忆图运行时”**的三层合成架构，构建面向 **AI 编写与执行（AI-Native）**、零第三方运行时依赖的原生多智能体基座语言与虚拟机原型 **Mnemo**（源文件扩展名 `.mn`）。

---

## 1. 设计准则与系统分层架构

**第一性准则**：记忆（Memory）是核心受管理资产，而非散落的文本文件；编译器是 AI 编程的确定性护栏。模型调用、沙箱执行与人类交互都是围绕“受控记忆视图的读取、验证、压缩、版本演化与蒸馏”展开的操作。

```text
┌─────────────────────────────────────────────────────────────────────────┐
│ Layer 3: 应用挂载与驱动插件层 (Pluggable Drivers & App Bindings)        │
│   MemoryBackend (Memory/SQLite/MarkdownVault) | SandboxDriver (CoW FS)  │
│   EffectHandler (CLI / JSON / Checkpoint-Resume) | ModelProvider        │
├─────────────────────────────────────────────────────────────────────────┤
│ Layer 2: 记忆图与可挂起运行时微内核 (Mnemo VM / Runtime)                │
│   内容寻址版本图存储 | 带外血缘 + 短句柄 | RAII 沙箱与预算 GC |         │
│   保真压缩器 (Compact) | 词法路径重放挂起/恢复 (Durable Replay) | GC    │
├─────────────────────────────────────────────────────────────────────────┤
│ Layer 1: 核心语言与静态验证前端 (Core PL Frontend & Static Analyzer)    │
│   Lexer / Parser (单一真源 EBNF) | 结构化记忆 Schema + key 检查 |       │
│   区域隔离 | 实用型非放大格 | 仿射/借用预算 | 版本多态 Witness<v,r>     │
└─────────────────────────────────────────────────────────────────────────┘
```

### 硬性工程约束

- **零第三方运行时依赖**：Python 3.10+（开发环境可使用 `uv` 管理 Python 3.11+ 与 `pytest`）；解释器核心与 CLI（`mnemo.py` 与 `core/`）严格仅使用 Python 标准库（`sqlite3`, `hashlib`, `json`, `dataclasses`, `pathlib`, `re`, `argparse` 等）。
- **AI-Native 结构化诊断**：CLI 所有核心命令支持 `--json` 输出；编译器诊断包含机器可读的 `code`、`span`、`message`、`expected`、`actual`、`fix_hint`，便于 AI 通过 Compiler-in-the-Loop 自修代码。
- **离线确定性**：默认提供确定性离线模型提供者与仿真工具，所有测试与示例无需联网或 API Key 即可稳定复现；同时通过抽象接口支持真实 LLM 与外部存储驱动接入。
- **规范与实现同步**：关键词表、词法规则、EBNF（从 `parser.py` docstring 单一真源导出）、静态检查探针和示例实录均由 `scripts/audit.py` 自动防漂移校验，并由 `tests/test_consistency.py` 独立差分验证。

---

## 2. 核心语言特性与静态类型规格（Layer 1）

### 2.1 结构化认识论记忆层级、逻辑主键与带外血缘

语言内建四类一等记忆资产，每条记录在运行时表示为 `(node_id, content_hash, layer, key, payload, meta)`：

- **`rule`（铁律/规范层）**：默认 `pinned`；投影给智能体时进入强制指令槽 `must`；编译期与运行期均禁止在 `compact` 压缩中丢弃或降级。
- **`fact`（事实层）**：声明强类型字段与逻辑主键 `key(...)`（例如 `fact Claim key(topic) { topic: string, verdict: string, author: string }`），具备生命周期状态 `Active | Superseded | Retracted`，写入经过声明式准入约束 `on_write(item)`，同 `key` 不同内容自动建立 `contradicts` 边，支持 `supersede` 与墓碑化 `retract`。
- **`lesson`（经验/教训层）**：声明强类型字段与逻辑主键 `key(...)` 及衰减半衰期 `half_life(n)`；由 `distill` 从历史轨迹沉淀，携带强度值 `strength: float`，支持关键词/标签召回与 `decay` 衰减。
- **`episode`（情景工作层）**：短期会话/任务轨迹，受 Token 预算约束，可被 `compact` 保真压缩。

**带外血缘与短引用句柄（Out-of-Band Provenance & Ephemeral Handles）**：

- `meta`（含 `provenance`、`author`、`version`、`source_refs`、`created_at`）存储在带外字段中。
- `view` 渲染给模型时默认只输出干净的 `payload` 和会话级短句柄（如 `[#F1]`、`[#L1]`），绝不泄露血缘标签或被 `strip` 脱敏的字段；表达式可通过 `record.@provenance`、`record.@version` 在控制流与策略中审计元数据。

### 2.2 记忆区域隔离与主体权限（Memory Regions）

- 区域分为四档：`global`、`shared`、`tenant(principal)`（未认证主体自动降级为空视图）、`private`。
- `agent` 必须显式声明 `reads [...]`、`writes [...]`（及 `effects [...]`）。
- 在 `parallel { branch_a: ..., branch_b: ... }` 中，分支间试图引用另一分支的 `private` 记忆或跨分支非法共享可变资源时，编译期抛出 `RegionIsolationError`。
- 无对应层写权限，或试图直接覆盖受保护层而不经过准入/变更原语时，编译期抛出 `MemoryAccessError`。

### 2.3 实用型非放大血缘格与保真压缩（Practical Anti-Laundering IFC）

采用**实用导向（Practical IFC）**策略：显式数据流传播与最小上界合并（`\sqcup`）+ 高危边界守卫（写入 `rule`/`fact`、`compact`、`declassify`、`merge`），避免对普通 `if/for` 局部控制流过度污点化导致 AI 频繁误报。默认格为 `Trusted < Verified < Empirical < Untrusted`（支持程序自定义 `lattice`）：

1. **保真性静态检查**：`compact(ep) preserving [Space.rules, ...]` 必须覆盖当前作用域内处于活跃状态的 `pinned` 规则层，遗漏则报 `CompactionSafetyError`。
2. **防血缘洗白检查**：`compact` 产物的静态血缘标签为所有参与压缩源血缘的上确界（`\bigsqcup \ell_i`）。禁止通过 `compact` 将 `@Untrusted` 洗白为 `@Verified` 或 `@Trusted`；信任提升必须经过确定性 `declassify` 守卫（静态禁止守卫内部调用 `agent` 或执行 `InvokeModel`，否则报 `PurityError`）。

### 2.4 作用域沙箱、能力降级与仿射/借用预算

- **作用域沙箱**：`using sb = sandbox(caps = [fs.ro | fs.rw, net.deny, sim.exec], budget = b) { ... }`
  - 词法作用域限定 `sb` 生命周期，逃逸（`return sb` 或赋给外层变量）报 `ResourceEscapeError`。
  - 静态能力检查：在 `fs.ro` 沙箱中调用写工具报 `CapabilityError`。
  - RAII 确定性回收：无论正常结束、提前 `return`、异常 `abort` 或挂起，离开作用域后活跃沙箱数必归零。
- **仿射与借用预算（Affine Split + Scoped Carve）**：
  - **所有权切分（Move）**：`let (b1, b2) = split(total, 0.5);` 消耗原绑定 `total`，重复使用 `total` 静态报 `AffineResourceError`；显式回收可用 `let b = join_budget(b1, b2);`。
  - **作用域划拨（Scoped Borrow）**：`using b_sub = carve(total, tokens = 500, calls = 2) { ... }` 在块内冻结 `total`，块退出时自动将 `b_sub` 剩余额度退回并解冻 `total`，自然支持循环与子任务借用。

### 2.5 单层版本多态与版本见证（`Witness<v, r>`）

- `fork(ws)`、`commit(sb)`、`pin(Space.rules)` 在静态环境中绑定新鲜不可变版本符号（如 `v1`, `v2`, `r0`）。
- 函数支持单层版本参数多态：`func blind_review<v, r>(cand: Snapshot<v>, rules: Pinned<r>) -> Witness<v, r>`，支持跨函数复用审校逻辑。
- `merge(base, cand, proof)` 与 `promote(cand, proof)` 静态要求 `proof` 的版本符号与 `cand` 及锁定规则符号完全一致，版本过期报 `VersionMismatchError`；运行时同时核对 SHA-256 内容哈希。

### 2.6 代数效应与词法路径可挂起恢复（Durable Effect Replay）

- 函数与 `workflow` 显式声明 `effects [InvokeModel, AskHuman, EmitEvent]`；未声明效应执行 `perform` 报 `UnhandledEffectError`。
- **词法路径效应键（Hierarchical Effect Key）**：每条非确定性效应按词法路径寻址（如 `main#0`, `main.par#1.branch_a#0`），确保即使在 `parallel` 分支中挂起也能 100% 确定性重放。
- **事务性记忆覆盖层（Overlay）**：挂起时导出 `{source_path, entry_args, journal, base_snapshot_hash, suspended_key, suspended_payload}` 至 `checkpoint.json` 并以退出码 `3` 退出；`resume` 注入人类决策并重放，已完成的模型/工具调用直接命中 journal（挂起前 Agent 调用次数严格为 `1`）。

---

## 3. 声明式记忆视图与变更代数（Layer 2）

### 3.1 核心保留字表（控制在 34 个以内）

由 `core/tokens.py` 定义并由 `scripts/audit.py` 锁定：
- 基础类型与字面量：`int`, `float`, `bool`, `string`, `true`, `false`
- 结构与控制流：`let`, `const`, `struct`, `func`, `if`, `else`, `for`, `in`, `return`, `print`
- 记忆层级与区域：`memory`, `rule`, `fact`, `lesson`, `episode`, `pinned`, `key`, `private`, `reads`, `writes`, `tenant`
- 视图与操作：`view`, `compact`, `preserving`, `assert`, `supersede`, `retract`
- 多智能体、沙箱与效应：`lattice`, `agent`, `tool`, `workflow`, `using`, `sandbox`, `parallel`, `effects`, `perform`, `declassify`, `requires`, `on_write`, `half_life`

*(内建原语如 `distill`, `decay`, `split`, `join_budget`, `carve`, `fork`, `commit`, `pin`, `merge`, `promote`, `diff`, `abort` 作为类型化内建函数，避免关键字膨胀。)*

### 3.2 声明式 `view` 子语法

```mnemo
let ctx = view {
    must:   LabMem.rules,
    recall: LabMem.lessons.query(goal, top_k = 3),
    facts:  LabMem.facts.active(topic == goal),
    tenant: tenant(caller),
    strip:  ["author"],
    budget: 2048
};
```

编译器静态校验 `facts.active(...)` 中的字段名与 `strip` 字段名在对应 `fact` Schema 中合法存在；运行时自动排序、去重、按 Token 预算截断、生成 `[#F1]` 短句柄并隐藏血缘元数据。

### 3.3 精确记忆变更代数

- `assert(layer, item)`：执行 `on_write` 校验；通过后写入 `Active` 节点；若存在同 `key` 但不同内容字段的活跃节点，自动建立 `contradicts` 边。
- `supersede(layer, old_ref, new_item)`：校验新项后将旧节点置为 `Superseded` 并建 `supersedes` 边。
- `retract(layer, ref, reason)`：将节点置为 `Retracted` 并写入 `retracted_by` 墓碑边，记录墓碑 `key`。
- `distill(episode, target_layer)`：从已验证轨迹提取结构化 `Lesson`，附加 `derived_from` 边，自动跳过所有已墓碑化 `key`。

---

## 4. 存储后端、沙箱、GC 与 CLI（Layer 2 & 3）

### 4.1 内容寻址版本化记忆图与可插拔后端

- `InMemoryBackend`：测试与轻量运行默认后端。
- `SQLiteMemoryBackend`：标准库 `sqlite3` 持久化、跨进程版本追踪与图查询。
- `MarkdownVaultBackend`：人类可读 Markdown 导出 + 受限扁平 Frontmatter（`key: value` + JSON payload 代码块）双向同步。

### 4.2 CoW 沙箱与 Semantic GC

- `SandboxDriver`：内存 CoW `VirtualFS`（支持可选 `TempDirSandbox`），跟踪 `open_sandboxes` 计数与能力守卫，提供 `diff(a, b, strip_identity=...)` 与 `merge`。
- `Semantic GC`：对未命中 `Lesson` 施加 `decay` 并归档低强度节点；报告未解决 `contradicts` 边；清理孤儿快照。

### 4.3 统一 CLI 与退出码规范（`mnemo.py`）

- 退出码：`0` 成功；`1` 词法/语法/静态检查错误；`2` 运行时错误；`3` 触发 `AskHuman` 效应并生成持久化检查点。
- 所有命令支持 `--json` 供 AI 工具链调用：

```bash
python3 mnemo.py check <file.mn> [--json]
python3 mnemo.py run <file.mn> [--db mem.sqlite] [--vault ./vault] [--checkpoint ckpt.json] [--trace] [--json]
python3 mnemo.py resume <ckpt.json> --input '{"choice":"branch_a"}' [--db mem.sqlite] [--vault ./vault] [--trace] [--json]
python3 mnemo.py inspect-mem <mem.sqlite> [--layer all|rules|facts|lessons] [--graph] [--json]
python3 mnemo.py gc <mem.sqlite> [--decay-steps 1] [--json]
python3 mnemo.py dump-ast <file.mn> [--json]
```

---

## 5. 五个核心端到端验证场景（`examples/01~05`）

| 示例文件 | 预期退出码 | 验证的核心语言优势 |
| --- | --- | --- |
| `01_memory_algebra.mn` | `0` | `rule` 强制注入、带外血缘隐藏与 `[#F1]` 短句柄、`supersede` 精确替换与 `retract` 墓碑防“诈尸写回”。 |
| `02_static_safety_suite.mn` | `1`（配合单测拆分为独立反例） | 编译期依次拦截：① 跨分支读取 `private` 记忆；② `compact` 血缘洗白；③ `compact` 遗漏 `pinned` 规则；④ 过时 `Witness<v1, r0>` 合并 `v2`；⑤ `Budget` 仿射双花；⑥ `fs.ro` 越权写；⑦ `declassify` 纯度违背。 |
| `03_blind_parallel_sandbox.mn` | `0` | 双分支 `parallel` 在私有记忆与独立 `using sandbox` 中竞速探索（一分支模拟 `abort`，验证活跃沙箱归零且 `carve` 预算退回）；盲审视图脱敏后通过泛型函数产出 `Witness<v, r>` 完成 `merge`。 |
| `04_durable_human_gate.mn` | 首次 `3`，`resume` 后 `0` | 多智能体分歧触发 `perform AskHuman(diff)` 保存 `checkpoint.json` 退出；二次 `resume` 注入人类裁决续跑（验证挂起前 Agent 调用次数严格为 `1`），以 `@Trusted` 落盘 SQLite 并导出 Markdown Vault。 |
| `05_tenant_and_semantic_gc.mn` | `0` | 多租户隔离（未认证主体自动降级为空视图）、同 `key` 冲突事实自动生成 `contradicts` 边，以及 `distill` + `decay` + `gc` 归档过时教训。 |

---

## 6. 分阶段交付与验收门禁

| 阶段 | 分支名 | 核心交付 | 里程碑 Tag |
| --- | --- | --- | --- |
| Phase 0 | `chore/init-repo` | 目录骨架、`.gitignore`、`pytest.ini`、`TASK_SPEC.md`、`README.md`、`core/errors.py`（Span + JSON 诊断） | — |
| Phase 1 | `feat/frontend-parser` | `tokens.py`, `lexer.py`, `ast_nodes.py`, `parser.py`（docstring 导出 EBNF）, `mnemo.py dump-ast` | `v0.1.0-frontend` |
| Phase 2 | `feat/memory-typechecker` | `lattice.py`, `typechecker.py`（全部 7 类静态拦截 + Schema + 版本多态 + 预算仿射/借用 + 效应）, `check` | `v0.2.0-typechecker` |
| Phase 3 | `feat/memgraph-and-sandbox` | `memgraph.py`, `backends.py`（Memory/SQLite/MarkdownVault）, `sandbox.py`, `gc.py`, `inspect-mem`/`gc` | `v0.3.0-storage` |
| Phase 4 | `feat/durable-vm` | `effects.py`（词法路径 Durable Replay）, `runtime.py`, `interpreter.py`, `run`/`resume` | `v0.4.0-runtime` |
| Phase 5 | `feat/examples-e2e` | `examples/01~05` 与 `tests/test_examples_e2e.py` 全量端到端验证 | `v0.5.0-e2e` |
| Phase 6 | `docs/reference-manual` | 五章《Mnemo 语言参考手册》、《scripts/audit.py》零漂移校验与 `tests/test_consistency.py` 差分测试 | `v1.0.0-mnemo` |
