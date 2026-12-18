# Mnemo Scholar Assistant（科研文献助手）

基于 **Mnemo 语言** 构建的零第三方依赖科研文献管理与多智能体综述助手。所有核心多智能体编排与记忆治理规则均由 7 个经过静态类型安全校验的 `.mn` 工作流驱动：

- `workflows/kb_ingest.mn`：批量将本地 Obsidian 知识库（`Ai Note/**/*.md` + `AI Knowledge/Claims/*.md`）经纯确定性 `declassify` 准入并按 `published_at` 升序写入 `ScholarMem.papers`。
- `workflows/topic_cluster.mn`：全库受控 `view`（剥离作者、隐藏带外血缘）下的主题解析与文献聚类。
- `workflows/lineage_report.mn`：双分支隔离沙箱并行撰写按时间节点演进的研究脉络与跨论文张力，经泛型盲审 `Witness<v, r>` 验证并 `merge`，直出中文 HTML 报告。
- `workflows/ingest_paper.mn`：外部论文摘录（`@Untrusted`）经纯确定性 `declassify` 准入校验后写入 `ScholarMem.claims`，同 `claim_key` 冲突自动建立 `contradicts` 边，完成批判性阅读、保真压缩与防“诈尸”蒸馏。
- `workflows/ask_question.mn`：在受控 `view`（强制注入学术铁律、仅检索 `Active` 事实、剥离作者防偏见、隐藏带外血缘）下回答科研问题。
- `workflows/synthesize_survey.mn`：双分支 `parallel` 在独立 CoW 沙箱与仿射预算下分别撰写“方法论演进”与“实验矛盾”两份综述，脱敏对比后触发 `perform AskHuman` 挂起（退出码 `3`）；人类选择后 `resume` 零重复调用、经泛型盲审 `Witness<v, r>` 验证并 `merge` 落盘。
- `workflows/retract_paper.mn`：对撤稿或被推翻论文执行 `retract` 墓碑化，永久阻止后续 `distill` 将撤稿结论重新写回笔记库。

## 快速上手

```bash
# 1. 初始化示例文献库（含 3 篇内置论文，其中 2 篇在 long_context_vs_rag 上存在实验冲突）
.venv/bin/python apps/scholar_assistant/scholar.py init --provider openai --model intern-s2

# 2. 查看自动发现的跨论文冲突与记忆图
.venv/bin/python apps/scholar_assistant/scholar.py conflicts

# 3. 基于受控记忆视图提问（不编造指标、不泄露血缘、自动标注已知冲突）
.venv/bin/python apps/scholar_assistant/scholar.py ask \
  "在什么条件下长上下文优于 RAG，什么条件下相反？" \
  --topic long_context_vs_rag --provider openai --model intern-s2

# 4. 启动双分支并行文献综述（触发人工审批门，退出码 3，保存 survey_ckpt.json）
.venv/bin/python apps/scholar_assistant/scholar.py survey \
  --topic long_context_vs_rag --provider openai --model intern-s2

# 5. 人类拍板恢复（零重复调用之前的两位综述 Agent，盲审产出 Witness<v, r> 并以 @Trusted 落盘）
.venv/bin/python apps/scholar_assistant/scholar.py approve scholar_data/survey_ckpt.json \
  --choice branch_empirical --provider openai --model intern-s2

# 6. 录入自己的新论文（支持 --file 传入本地 .md/.txt 摘要或笔记）
.venv/bin/python apps/scholar_assistant/scholar.py ingest \
  --topic long_context_vs_rag \
  --paper-id "arXiv:2505.12345" \
  --finding "Adaptive routing between long-context and RAG achieves Pareto frontier" \
  --metric "F1=84.2, 3.1x faster" \
  --author "Zhang et al." \
  --lesson "Use query-complexity router to combine RAG and long-context" \
  --provider openai --model intern-s2

# 7. 撤稿某条结论（防诈尸写回）与执行 Semantic GC 衰减老旧经验
.venv/bin/python apps/scholar_assistant/scholar.py retract fact-0001 --reason "superseded_by_erratum"
.venv/bin/python apps/scholar_assistant/scholar.py gc --decay-steps 2
# 8. 从本地 Obsidian 知识库一键生成时间演进研究脉络中文 HTML 报告（零人工润色直出）
.venv/bin/python apps/scholar_assistant/scholar.py lineage \
  --kb /Users/holimu/selfKD/selfKD \
  --theme "RSI（递归自我改进）+ 智能体" \
  --output scholar_data/rsi_agent_lineage_report.html \
  --provider openai --model intern-s2 --max-tokens 6144 --timeout 240 --fresh
```

所有持久化记忆均同时保存在 `scholar_data/scholar.sqlite`（图数据库）和 `scholar_data/vault/`（人类可读的 Markdown 笔记库，可直接用 Obsidian 或任意编辑器打开）。
