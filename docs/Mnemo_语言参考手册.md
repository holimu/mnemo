# Mnemo 语言参考手册（v1.0）

**Mnemo**（源文件扩展名 `.mn`）是一门以**记忆为核心受管理资产（Memory-First）**、面向 **AI 编写与执行（AI-Native）** 的零第三方依赖多智能体基座语言与可挂起虚拟机运行时。本手册覆盖 Mnemo 的设计哲学、词法与 EBNF 文法、形式化记忆代数与安全类型语义、运行时微内核与 5 组实测实录，以及面向现有多智能体/记忆框架的调研对比与扩展指南。

---

## 第 1 章：设计哲学、系统架构与 AI-Native 定位

### 1.1 为什么多智能体软件需要“记忆优先”的语言

在当前主流多智能体框架中，记忆往往以散落的 Markdown 文件、自由文本向量库或隐式对话历史存在，由此衍生出五类高频系统性故障：

1. **规则遗忘与上下文挤压**：长会话摘要压缩（Compaction）常在不知不觉中丢弃安全铁律或系统约束。
2. **血缘洗白（Provenance Laundering）**：来自外部网页或未验证工具的 `@Untrusted` 文本经过一次摘要或转述后，被系统误当成可信事实写入长期知识库。
3. **“诈尸写回”（Zombie Memory Write-back）**：用户或审计员显式遗忘的错误结论，在回合末蒸馏（Distillation）或批量同步时被历史轨迹重新写回。
4. **多分支隐私串话与资源泄漏**：并行探索的智能体共享同一可变上下文或工作区，一分支异常中止后遗留未关闭沙箱并浪费全部预算。
5. **跨人类审批节点的重复计费与版本错配**：审批前已完成的昂贵模型调用在恢复时被重复执行，或旧审校结论被误用于合并再次修改过的候选补丁。

Mnemo 的第一性准则指出：**记忆是一等受管理资产，编译器是 AI 编程的确定性护栏**。借助静态类型与安全验证前端，Mnemo 在零 Token 成本的编译期即拦截上述 7 类错误，并通过结构化 `--json` 诊断（含 `code`、`span`、`expected`、`actual`、`fix_hint`）让 AI 编码智能体在一轮反馈内精准自修。

### 1.2 三层合成架构

```text
┌─────────────────────────────────────────────────────────────────────────┐
│ Layer 3: 应用挂载与驱动插件层 (Pluggable Drivers & App Bindings)        │
│   MemoryBackend (Memory / SQLite / MarkdownVault) | SandboxDriver (CoW) │
│   EffectHandler (CLI / JSON / Checkpoint-Resume)  | ModelProvider       │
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

### 1.3 零第三方依赖与离线确定性约束

- 解释器核心与 CLI（`mnemo.py` 与 `core/`）严格仅依赖 Python 3.10+ 标准库（`sqlite3`、`hashlib`、`json`、`dataclasses`、`pathlib`、`re`、`argparse` 等），可由 `tests/test_consistency.py` 通过 AST 静态导入审计持续验证。
- 内建 `DeterministicOfflineProvider` 保证全部示例与测试在无网络、无 API Key 环境下 100% 确定性复现，同时开放 `BaseModelProvider`、`BaseMemoryBackend` 与 `BaseEffectHandler` 抽象基类以便生产环境无缝挂载真实大模型与外部存储。

---

## 第 2 章：词法、文法与核心语法规范

本章中的保留字表、词法正则规则表与完整 EBNF 文法均由 `scripts/audit.py` 直接从 `core/tokens.py`、`core/lexer.py` 与 `core/parser.py` 单一真源自动同步并做零漂移审计。

### 2.1 固定保留字与上下文关键词

<!-- BEGIN:KEYWORDS -->
共 **36** 个保留字（另含 11 个仅在特定声明头生效的上下文关键词）：

| 序号 | 保留字 | TokenKind |
| --- | --- | --- |
| 1 | `int` | `KW_INT` |
| 2 | `float` | `KW_FLOAT` |
| 3 | `bool` | `KW_BOOL` |
| 4 | `string` | `KW_STRING` |
| 5 | `true` | `KW_TRUE` |
| 6 | `false` | `KW_FALSE` |
| 7 | `let` | `KW_LET` |
| 8 | `const` | `KW_CONST` |
| 9 | `struct` | `KW_STRUCT` |
| 10 | `func` | `KW_FUNC` |
| 11 | `if` | `KW_IF` |
| 12 | `else` | `KW_ELSE` |
| 13 | `for` | `KW_FOR` |
| 14 | `in` | `KW_IN` |
| 15 | `return` | `KW_RETURN` |
| 16 | `print` | `KW_PRINT` |
| 17 | `memory` | `KW_MEMORY` |
| 18 | `private` | `KW_PRIVATE` |
| 19 | `tenant` | `KW_TENANT` |
| 20 | `view` | `KW_VIEW` |
| 21 | `compact` | `KW_COMPACT` |
| 22 | `preserving` | `KW_PRESERVING` |
| 23 | `assert` | `KW_ASSERT` |
| 24 | `supersede` | `KW_SUPERSEDE` |
| 25 | `retract` | `KW_RETRACT` |
| 26 | `lattice` | `KW_LATTICE` |
| 27 | `agent` | `KW_AGENT` |
| 28 | `tool` | `KW_TOOL` |
| 29 | `workflow` | `KW_WORKFLOW` |
| 30 | `using` | `KW_USING` |
| 31 | `sandbox` | `KW_SANDBOX` |
| 32 | `parallel` | `KW_PARALLEL` |
| 33 | `effects` | `KW_EFFECTS` |
| 34 | `perform` | `KW_PERFORM` |
| 35 | `declassify` | `KW_DECLASSIFY` |
| 36 | `requires` | `KW_REQUIRES` |

上下文关键词（不占用全局标识符命名空间）：`caps`, `episode`, `fact`, `half_life`, `key`, `lesson`, `on_write`, `pinned`, `reads`, `rule`, `writes`。
<!-- END:KEYWORDS -->

### 2.2 词法规则表

词法器按自上而下顺序最长匹配；空白字符与 `//` 行注释、`/* ... */` 块注释在词法阶段跳过，同时精确维护 1-based 行列 `Span`。元属性访问符 `.@` 作为独立词法单元识别，避免与普通成员访问 `.` 及血缘标注 `@` 冲突。

<!-- BEGIN:LEXICAL_RULES -->
| 顺序 | 词法规则名 | 正则表达式 |
| --- | --- | --- |
| 1 | `WHITESPACE` | `[ \t\r\n]+` |
| 2 | `LINE_COMMENT` | `//[^\n]*` |
| 3 | `BLOCK_COMMENT` | `/\*[\s\S]*?\*/` |
| 4 | `FLOAT` | `\d+\.\d+` |
| 5 | `INT` | `\d+` |
| 6 | `STRING` | `"(?:\\.\|[^"\\])*"` |
| 7 | `DOT_AT` | `\.@` |
| 8 | `ARROW` | `->` |
| 9 | `EQ` | `==` |
| 10 | `NEQ` | `!=` |
| 11 | `LTE` | `<=` |
| 12 | `GTE` | `>=` |
| 13 | `AND` | `&&` |
| 14 | `OR` | `\\|\\|` |
| 15 | `LPAREN` | `\(` |
| 16 | `RPAREN` | `\)` |
| 17 | `LBRACE` | `\{` |
| 18 | `RBRACE` | `\}` |
| 19 | `LBRACKET` | `\[` |
| 20 | `RBRACKET` | `\]` |
| 21 | `COMMA` | `,` |
| 22 | `COLON` | `:` |
| 23 | `SEMI` | `;` |
| 24 | `DOT` | `\.` |
| 25 | `AT` | `@` |
| 26 | `LT` | `<` |
| 27 | `GT` | `>` |
| 28 | `ASSIGN` | `=` |
| 29 | `BANG` | `!` |
| 30 | `PLUS` | `\+` |
| 31 | `MINUS` | `-` |
| 32 | `STAR` | `\*` |
| 33 | `SLASH` | `/` |
| 34 | `IDENT` | `[A-Za-z_][A-Za-z0-9_]*` |
<!-- END:LEXICAL_RULES -->

### 2.3 单一真源完整 EBNF 文法

解析器在 `if` / `for` / `using` 头表达式中临时关闭结构体字面量消歧（`allow_struct_lit=False`），并在函数签名及类型位置限定版本参数 `<v, r>`，从而使全语言保持严格 LL(1) 无歧义结构。

<!-- BEGIN:EBNF -->
```ebnf
program ::= { top_decl } EOF ;
top_decl ::= lattice_decl | struct_decl | memory_decl | agent_decl | tool_decl | declassify_decl | func_decl | workflow_decl | const_decl ;
lattice_decl ::= "lattice" IDENT "{" { lattice_chain } "}" ;
lattice_chain ::= IDENT { "<" IDENT } ";" ;
struct_decl ::= "struct" IDENT "{" [ field_decl { "," field_decl } [ "," ] ] "}" ;
field_decl ::= IDENT ":" type_expr ;
memory_decl ::= "memory" [ region_mod ] IDENT "{" { layer_decl } "}" ;
layer_decl ::= rule_layer | fact_layer | lesson_layer | episode_layer ;
rule_layer ::= "rule" IDENT [ "pinned" ] [ "=" "[" [ expr { "," expr } [ "," ] ] "]" ] ";" ;
fact_layer ::= "fact" IDENT [ ":" IDENT ] [ "key" "(" ident_list ")" ] "{" [ field_decl { "," field_decl } [ "," ] ] "}" [ "on_write" "(" IDENT ")" block ] [ ";" ] ;
lesson_layer ::= "lesson" IDENT [ ":" IDENT ] [ "key" "(" ident_list ")" ] "{" [ field_decl { "," field_decl } [ "," ] ] "}" [ "half_life" "(" expr ")" ] [ ";" ] ;
episode_layer ::= "episode" IDENT [ "(" expr ")" ] ";" ;
agent_decl ::= "agent" IDENT [ "reads" "[" path_list "]" ] [ "writes" "[" path_list "]" ] [ "effects" "[" ident_list "]" ] ";" ;
tool_decl ::= "tool" IDENT "(" [ param_list ] ")" [ "->" type_expr ] [ "caps" "[" path_list "]" ] ";" ;
declassify_decl ::= "declassify" IDENT "(" [ param_list ] ")" "->" type_expr block ;
func_decl ::= "func" IDENT [ version_params ] "(" [ param_list ] ")" [ "->" type_expr ] [ "effects" "[" ident_list "]" ] block ;
workflow_decl ::= "workflow" IDENT [ version_params ] "(" [ param_list ] ")" [ "->" type_expr ] [ "effects" "[" ident_list "]" ] block ;
const_decl ::= "const" IDENT [ ":" type_expr ] "=" expr ";" ;
type_expr ::= ( tuple_type | named_type ) [ "@" IDENT ] ;
block ::= "{" { stmt } [ expr ] "}" ;
stmt ::= let_stmt | const_stmt | assign_stmt | using_stmt | if_stmt | for_stmt | return_stmt | requires_stmt | print_stmt | expr ";" ;
let_stmt ::= [ "private" ] "let" ( "(" ident_list ")" | IDENT [ ":" type_expr ] ) "=" expr ";" ;
const_stmt ::= "const" IDENT [ ":" type_expr ] "=" expr ";" ;
assign_stmt ::= IDENT "=" expr ";" ;
using_stmt ::= "using" IDENT "=" expr block ;
if_stmt ::= "if" expr block [ "else" ( if_stmt | block ) ] ;
for_stmt ::= "for" IDENT "in" expr block ;
return_stmt ::= "return" [ expr ] ";" ;
requires_stmt ::= "requires" expr [ "," expr ] ";" ;
print_stmt ::= "print" "(" [ arg_list ] ")" ";" ;
expr ::= logic_or ;
logic_or ::= logic_and { "||" logic_and } ;
logic_and ::= equality { "&&" equality } ;
equality ::= comparison { ( "==" | "!=" ) comparison } ;
comparison ::= term { ( "<" | "<=" | ">" | ">=" ) term } ;
term ::= factor { ( "+" | "-" ) factor } ;
factor ::= unary { ( "*" | "/" ) unary } ;
unary ::= ( "!" | "-" ) unary | provenance_expr ;
provenance_expr ::= postfix [ "@" IDENT ] ;
postfix ::= primary { "." IDENT | ".@" IDENT | "(" [ arg_list ] ")" | "[" expr "]" } ;
primary ::= INT | FLOAT | STRING | "true" | "false" | view_expr | compact_expr | perform_expr | sandbox_expr | tenant_expr | parallel_expr | assert_expr | supersede_expr | retract_expr | struct_lit | IDENT | list_lit | "(" expr_or_tuple ")" ;
struct_lit ::= IDENT "{" [ IDENT ":" expr { "," IDENT ":" expr } [ "," ] ] "}" ;
list_lit ::= "[" [ expr { "," expr } [ "," ] ] "]" ;
view_expr ::= "view" "{" [ view_clause { "," view_clause } [ "," ] ] "}" ;
view_clause ::= ( IDENT | "tenant" ) ":" expr ;
compact_expr ::= "compact" "(" expr ")" [ "preserving" "[" [ expr { "," expr } [ "," ] ] "]" ] ;
perform_expr ::= "perform" IDENT "(" [ arg_list ] ")" ;
sandbox_expr ::= "sandbox" "(" [ arg_list ] ")" ;
tenant_expr ::= "tenant" "(" expr ")" ;
assert_expr ::= "assert" "(" [ arg_list ] ")" ;
supersede_expr ::= "supersede" "(" [ arg_list ] ")" ;
retract_expr ::= "retract" "(" [ arg_list ] ")" ;
parallel_expr ::= "parallel" "{" [ parallel_branch { "," parallel_branch } [ "," ] ] "}" ;
parallel_branch ::= IDENT ":" ( block | using_stmt | expr ) ;
region_mod ::= "global" | "shared" | "tenant" | "private" ;
named_type ::= ( "int" | "float" | "bool" | "string" | IDENT ) [ "<" type_expr { "," type_expr } ">" ] ;
tuple_type ::= "(" [ type_expr { "," type_expr } [ "," ] ] ")" ;
version_params ::= "<" ident_list ">" ;
param_list ::= IDENT ":" type_expr { "," IDENT ":" type_expr } ;
ident_list ::= IDENT { "," IDENT } ;
path_ref ::= IDENT { "." IDENT } ;
path_list ::= path_ref { "," path_ref } ;
arg ::= [ ( IDENT | "tenant" ) "=" ] expr ;
arg_list ::= arg { "," arg } ;
expr_or_tuple ::= [ expr [ "," [ expr { "," expr } [ "," ] ] ] ] ;
```
<!-- END:EBNF -->

### 2.4 结构化记忆 Schema 与声明式 `view` 投影

开发者在 `memory` 块内声明四层认识论资产，其中 `fact` 与 `lesson` 支持强类型字段与逻辑主键 `key(...)`：

```mnemo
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
```

声明式 `view { must, recall, facts, tenant, strip, budget }` 在编译期校验查询谓词字段与 `strip` 字段是否合法存在于对应 Schema 中；运行期则自动按 Token 预算截断（`must` 铁律永不截断）、生成会话短句柄（`[#R1]`、`[#F1]`、`[#L1]`、`[#T1]`），并将全部血缘元数据与被 `strip` 字段严格留在带外，不进入模型上下文。

---

## 第 3 章：静态类型系统、记忆代数与形式化安全语义

### 3.1 四层认识论记忆代数与防“诈尸”语义

设记忆图为 $G = (V, E, T)$，其中节点 $n \in V$ 携带内容哈希 $h(n)$、层级 $\text{layer}(n)$、逻辑键指纹 $k(n)$、生命周期状态 $s(n) \in \{\text{Active}, \text{Superseded}, \text{Retracted}, \text{Archived}\}$ 与带外血缘 $\ell(n) \in \mathcal{L}$；边 $e \in E$ 的类型取自 $\{\text{derived\_from}, \text{supersedes}, \text{contradicts}, \text{retracted\_by}\}$；$T$ 为墓碑键集合。

1. **准入断言（`assert`）**：先执行纯 `on_write(item)` 守卫；通过后写入 `Active` 节点 $n$。若同层、同租户下存在活跃节点 $m$ 满足 $k(m) = k(n)$ 且 $\text{payload}(m) \neq \text{payload}(n)$，自动写入冲突边 $(n, m, \text{contradicts})$。
2. **精确替代（`supersede`）**：校验新节点后，将旧节点状态置为 `Superseded`，新节点版本递增并建立 $(n_{\text{new}}, n_{\text{old}}, \text{supersedes})$ 边。后续 `facts.active(...)` 仅返回 `Active` 节点，历史版本完整可追溯。
3. **墓碑遗忘（`retract`）**：将节点置为 `Retracted`，写入 `retracted_by` 边并将键指纹 $k(n)$ 注册至墓碑表 $T$。
4. **防诈尸蒸馏（`distill`）**：仅提取满足信任边界的轨迹条目，对任意候选 $c$ 若 $k(c) \in T$ 则确定性跳过，彻底阻断已遗忘记忆在回合末被自动写回。

### 3.2 实用型非放大血缘格（Practical Anti-Laundering IFC）

安全格 $(\mathcal{L}, \sqsubseteq, \bot, \sqcup)$ 需满足 DAG 无环性、唯一底元 $\bot$ 与任意对唯一最小上界 $\sqcup$（默认 `Trusted < Verified < Empirical < Untrusted`，底元 `Trusted` 为最高信任，上界 `Untrusted` 为最低信任）。Mnemo 采用面向 AI 友好的**实用导向 IFC**：通过显式数据流传播合并上确界，并在高危边界（`rule`/`fact` 写入、`compact`、`declassify`、`merge`）强制执行静态不变式，避免对普通局部 `if`/`for` 控制流过度污点化导致误报。

压缩非放大法则（Non-Amplification Law）形式化为：

$$\frac{\Gamma \vdash e : \tau @ \ell_e \quad \forall r \in \text{PinnedRules}(\Gamma),\; r \in P \quad \ell_{\text{out}} = \ell_e \sqcup \bigsqcup_{p \in P} \ell_p}{\Gamma \vdash \texttt{compact}(e)\;\texttt{preserving}\;[P] : \texttt{string} @ \ell_{\text{out}}}$$

若遗漏作用域内任何 `pinned` 规则层，或试图将 $\ell_{\text{out}} \not\sqsubseteq \ell_{\text{target}}$ 的结果赋给更高信任槽位，编译器抛出 `CompactionSafetyError`。信任提升必须经过静态纯度校验的 `declassify` 守卫（体内严禁调用 `agent`、工具或任何带效应函数，否则报 `PurityError`）。

### 3.3 区域隔离、作用域沙箱与仿射/借用预算守恒

- **区域隔离**：`parallel { branch_a: ..., branch_b: ... }` 为每个分支分配独立词法区域；跨分支引用 `private let`、跨分支修改外层变量或未经授权读取 `memory private` 均在编译期抛出 `RegionIsolationError`；Agent 读取未在 `reads [...]` 声明的层抛出 `MemoryAccessError`。
- **作用域沙箱**：`using sb = sandbox(caps = [...], budget = b) { ... }` 静态禁止 `sb` 通过 `return`、赋值或尾表达式逃逸（`ResourceEscapeError`）；调用 `tool` 时静态检查 $\text{caps}(\text{tool}) \subseteq \text{caps}(\text{sb})$（`fs.rw` 蕴含 `fs.ro`，违背则报 `CapabilityError`）。
- **仿射与借用预算守恒**：`split(b, ratio)` 消耗原绑定 `b` 并产出 `(b1, b2)`，重复使用 `b` 抛出 `AffineResourceError`；`using sub = carve(b, tokens = ..., calls = ...) { ... }` 在块内冻结 `b` 并借出子额度，离开块时（无论正常结束还是某分支 `abort`）将 `sub` 及其所有未花完子切分的余额自动退回 `b`，严格维持总量守恒 $B_{\text{init}} = B_{\text{spent}} + B_{\text{remaining}}$。

### 3.4 单层版本多态与双校验见证（`Witness<v, r>`）

`fork` 与 `commit(sb)` 为每次状态快照绑定新鲜不可变版本符号（`v1`, `v2`, ...），`pin(LabMem.rules)` 绑定规则版本符号（`r0`, ...）。函数支持单层版本参数多态：

```mnemo
func blind_review<v, r>(cand: Snapshot<v>, rules: Pinned<r>) -> Witness<v, r> effects [InvokeModel]
```

调用 `merge(base, cand, proof)` 与 `promote(cand, proof)` 时，编译期核对 `cand: Snapshot<v>` 与 `proof: Witness<v', r'>` 是否满足 $v = v'$ 且 $r' = r_{\text{active}}$（不匹配报 `VersionMismatchError`）；运行期同时比对 `Snapshot.content_hash` 与 `rules_hash` 的 SHA-256 摘要，保证跨进程恢复后版本一致性同样成立。

### 3.5 代数效应与词法路径 Durable Effect Replay

函数与 `workflow` 显式声明 `effects [...]`，未声明效应执行 `perform` 或调用带效应 Agent/函数报 `UnhandledEffectError`。运行时采用**词法结构路径键**（如 `main.par#1.branch_a#0:InvokeModel:ArchitectA.propose`）记录所有非确定性外部调用到 `ExecutionJournal`，即使在 `parallel` 分支中发生 `perform AskHuman` 挂起，重放时也能按路径 100% 确定性命中缓存，确保挂起前已完成的智能体调用严格只执行 1 次。

### 3.6 静态安全探针实测矩阵

以下 7 组反例由 `scripts/audit.py` 直接调用 `core.typechecker.check_source` 实时校验并同步：

<!-- BEGIN:STATIC_PROBES -->
| 探针场景 | 预期异常类 | 实测错误码 | 实测诊断摘要 |
| --- | --- | --- | --- |
| 跨分支读取 private 记忆 | `RegionIsolationError` | `E2004` | region 'parallel:branch_b' cannot read private variable 'secret' declared in sibling branch 'parallel:branch_a' |
| compact 血缘洗白 (@Untrusted -> @Verified) | `CompactionSafetyError` | `E2006` | non-amplification violation in let 'clean': compact() output has provenance 'Untrusted' and cannot be laundered to 'Verified' |
| compact 遗漏 pinned 规则层 | `CompactionSafetyError` | `E2006` | compact() must preserve all pinned rule layer(s) in scope; missing: M.rules |
| 过时 Witness<v1, r0> 合并更新后快照 v2 | `VersionMismatchError` | `E2011` | merge() rejected stale witness: candidate has version 'v2', but proof certifies 'v1' |
| Budget 仿射双花 | `AffineResourceError` | `E2010` | affine resource 'total' was already consumed at line 3 |
| fs.ro 沙箱越权调用写工具 | `CapabilityError` | `E2009` | tool 'write_file' requires capability [fs.rw], not granted by sandbox [fs.ro, net.deny] |
| declassify 守卫纯度违背 (调用 Agent) | `PurityError` | `E2007` | pure declassify/on_write guard cannot invoke agent 'A.run' |
<!-- END:STATIC_PROBES -->

---

## 第 4 章：运行时微内核、可插拔后端与 5 组实测运行实录

### 4.1 可插拔存储后端与事务性覆盖层

Mnemo VM 在执行开始时基于目标后端克隆一个**事务性内存覆盖层（Overlay）**：

- 仅当工作流正常结束（退出码 `0`）时，将覆盖层一次性 `flush_to` 持久化至 `SQLiteMemoryBackend`（可选同步导出至 `MarkdownVaultBackend`）。
- 若执行中途触发 `AskHuman` 挂起（退出码 `3`）或发生未捕获运行时异常（退出码 `2`），底层数据库不会产生任何脏写，且全部打开的 CoW 沙箱在 `finally` 块中确定性回收（`open_sandboxes == 0`）。
- `MarkdownVaultBackend` 按 `rules/`、`facts/`、`lessons/`、`episodes/` 分目录生成带受限扁平 Frontmatter 与标准 JSON payload 代码块的 Markdown 笔记，支持人类审查与无损反向装载。

### 4.2 Semantic GC 与统一 CLI 退出码规范

`mnemo.py gc <mem.sqlite> [--decay-steps N] [--threshold 0.25]` 执行三项治理维护：① 对活跃 `Lesson` 按 $s' = s \cdot 2^{-\Delta t / h}$ 指数衰减并将低于阈值的条目归档为 `Archived`；② 扫描并报告所有两端仍活跃的未解决 `contradicts` 边；③ 清理未提交孤儿快照。

CLI 统一退出码规范如下：

| 退出码 | 语义 | 触发场景 |
| --- | --- | --- |
| `0` | 成功 | 静态检查通过、工作流运行完成、恢复完成、记忆检查或 GC 完成 |
| `1` | 前端或静态安全错误 | `LexError`、`ParseError`、`LatticeError` 及全部 7 类静态拦截错误 |
| `2` | 运行时错误 | `OnWriteRejectedError`、`BudgetExhaustedError`、未捕获 `SandboxAbortedError` 等 |
| `3` | 可恢复挂起 | 触发 `perform AskHuman(...)` 且已将检查点序列化至 `checkpoint.json` |

### 4.3 五组核心端到端实测实录

以下 5 组终端实录由 `scripts/audit.py` 在独立临时目录中真实调用 `python3 mnemo.py` 子进程采集并校验零漂移，严禁手工伪造：

<!-- BEGIN:CLI_TRANSCRIPTS -->
#### 实录 1：`examples/01_memory_algebra.mn`

- 命令：`python3 mnemo.py run examples/01_memory_algebra.mn --db <tmp>/01.sqlite`
- 实测退出码：`0`

```text
F1_PROVENANCE: Verified VERSION: v1
F2_VERSION: v2
DISTILLED_COUNT: 1
VIEW_RULES: 2 FACTS: 1 LESSONS: 1
LEAKED_PROV: False LEAKED_AUTHOR: False
COMPACT_OK: True
ANALYST: Analyst.run:ok[[MUST RULES]]
```

#### 实录 2：`examples/02_static_safety_suite.mn`

- 命令：`python3 mnemo.py check examples/02_static_safety_suite.mn`
- 实测退出码：`1`

```text
CompactionSafetyError[E2006]: non-amplification violation in let 'laundered': compact() output has provenance 'Untrusted' and cannot be laundered to 'Verified'
  --> examples/02_static_safety_suite.mn:20:5
     |
  20 |     let laundered: string @ Verified = compact(LabMem.trace) preserving [LabMem.rules];
     |     ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  expected: <= Verified
  actual:   Untrusted
  hint:     pass the compacted summary through a pure 'declassify' guard to elevate trust
```

#### 实录 3：`examples/03_blind_parallel_sandbox.mn`

- 命令：`python3 mnemo.py run examples/03_blind_parallel_sandbox.mn --args '{"total":{"tokens":1000,"calls":10}}'`
- 实测退出码：`0`

```text
OPEN_SANDBOXES_AFTER_PARALLEL: 0
BRANCH_A_OK: True VERSION: v1
BRANCH_B_ABORTED: True REASON: regression_detected_in_branch_b
MERGED: True
BUDGET_INITIAL: 1000 REFUNDED_REMAINING: 970
```

#### 实录 4：`examples/04_durable_human_gate.mn`（挂起 + 跨进程恢复）

- 首次运行：`python3 mnemo.py run examples/04_durable_human_gate.mn --checkpoint <tmp>/04_ckpt.json --db <tmp>/04.sqlite --vault <tmp>/04_vault --args '{"goal":"distributed_storage"}'`
- 首次退出码：`3`

```text
[SUSPENDED] effect=AskHuman key=main#0:AskHuman -> saved checkpoint to <tmp>/04_ckpt.json
```

- 恢复运行：`python3 mnemo.py resume <tmp>/04_ckpt.json --input '{"choice":"branch_a"}'`
- 恢复退出码：`0`

```text
HUMAN_CHOICE: branch_a
RULING_PROVENANCE: Trusted
```

#### 实录 5：`examples/05_tenant_and_semantic_gc.mn`（多租户隔离 + 矛盾检测 + Semantic GC）

- 运行命令：`python3 mnemo.py run examples/05_tenant_and_semantic_gc.mn --db <tmp>/05.sqlite`
- 运行退出码：`0`

```text
STRANGER_TENANT_COUNT: 0
STRANGER_LEAKS_BETA: False
ALPHA_TENANT_COUNT: 1
ALPHA_SEES_OWN: True
ALPHA_LEAKS_BETA: False
DISTILLED_LESSONS: 1
ARCHIVED_LESSONS: 1
```

- 审计命令：`python3 mnemo.py gc <tmp>/05.sqlite --decay-steps 0`
- 审计退出码：`0`

```text
Semantic GC complete: decayed=0, archived=0, contradictions=1, cleaned_snapshots=0
```
<!-- END:CLI_TRANSCRIPTS -->

---

## 第 5 章：现有多智能体与记忆框架调研对比与扩展指南

### 5.1 与主流多智能体及记忆系统的架构对比

| 能力维度 | LangGraph / CrewAI / AutoGen | Mem0 / Letta (MemGPT) | SafeMAS (v1) | Mnemo (v1.0) |
| --- | --- | --- | --- | --- |
| 记忆抽象层级 | 通用字典 State / Prompt 拼接 | 向量摘要 / 分页上下文块 | 基础安全变量与工作流 | 四层认识论一等资产（`rule/fact/lesson/episode`）+ 强类型 Schema + `key` |
| 血缘防洗白 | 无内建静态血缘格 | 无编译期防洗白检查 | 安全格 IFC（无压缩代数） | 实用型安全格 + `compact` 规则保真与非放大编译期拦截 + 纯 `declassify` |
| 遗忘与防“诈尸” | 依赖应用手写删除 | 向量删除，难防轨迹重写 | 无版本化记忆图 | `supersede` / `retract` 墓碑表 + `distill` 自动跳过墓碑键 |
| 多租户与盲审 | 应用层手动过滤字段 | 元数据过滤（运行时） | 无租户视图原语 | `view` 静态检查 `strip` + 未认证 `tenant(caller)` 自动降级空视图 + 短句柄 `[#F1]` |
| 并行隔离与预算 | 线程/协程共享状态，靠限流兜底 | 无预算仿射类型 | 基础资源隔离 | `parallel` 区域隔离 + RAII CoW 沙箱 + 仿射 `split` 与自动退回 `carve` |
| 版本一致性见证 | 无编译期状态-审校绑定 | 无 | 无版本多态见证 | 单层版本多态 `Witness<v, r>` + 运行期 SHA-256 双校验 |
| 人机协同挂起恢复 | 图节点 Checkpointer（需外部编排） | 依赖外部服务持久化 | 同步执行为主 | 代数效应 `perform AskHuman` + 词法路径 Journal 重放（零重复调用） |
| AI 编写友好度 | 依赖大型 Python SDK 与样板代码 | API 驱动，无编译器反馈 | 终端文本诊断 | 36 保留字 LL(1) 紧凑文法 + 全命令 `--json` 结构化错误与 `fix_hint` |

### 5.2 挂载真实模型与自定义存储后端

Mnemo 将底层驱动抽象为三个零依赖基类，外部应用只需实现极简接口即可将 `.mn` 工作流接入生产环境：

1. **接入 OpenAI 协议真实大模型（内建零依赖 `core.runtime.OpenAICompatibleProvider`）**：
   Mnemo 已内建基于标准库 `urllib.request` 的 OpenAI Chat Completions 协议适配层，自动读取环境变量 `INTERN_BASE_URL`、`INTERN_API_KEY` 与可选 `INTERN_MODEL`（亦兼容 `OPENAI_BASE_URL` / `OPENAI_API_KEY` / `OPENAI_MODEL`；未指定模型时自动通过 `GET /models` 发现可用模型）：
   ```bash
   # 查看端点可用模型
   python3 mnemo.py models

   # 使用真实模型运行工作流（仍严格保持带外血缘隐藏、盲审脱敏与断点零重复调用）
   python3 mnemo.py run examples/01_memory_algebra.mn --provider openai --model intern-s2
   python3 mnemo.py run examples/03_blind_parallel_sandbox.mn --provider openai --model intern-s2
   ```
   也可在 Python 代码中直接使用或继承 `BaseModelProvider` 定制协议：
   ```python
   from core.runtime import OpenAICompatibleProvider
   from core.interpreter import run_source

   provider = OpenAICompatibleProvider(model="intern-s2")  # 自动读取 INTERN_BASE_URL / INTERN_API_KEY
   res = run_source(source, provider=provider, db_path="prod.sqlite", vault_path="./vault")
   ```
2. **接入自定义存储驱动（继承 `core.backends.BaseMemoryBackend`）**：实现 `load_nodes`、`load_edges`、`load_tombstones`、`save_node`、`save_edge`、`save_tombstone`、`save_orphan_snapshot`、`delete_orphan_snapshots` 即可无缝替换 SQLite（例如挂载 PostgreSQL 或分布式图存储）。
3. **接入同步人机交互宿主（继承 `core.runtime.BaseEffectHandler`）**：在 Web/IDE/IM 机器人中注册 `AskHuman` 处理器可直接同步返回人类决策，或在无状态 Worker 架构中保持默认挂起模式（退出码 `3` + `checkpoint.json`）交由异步队列唤醒 `resume_checkpoint`。
