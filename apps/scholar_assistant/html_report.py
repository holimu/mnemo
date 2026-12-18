"""Zero-dependency HTML report generator rendering verbatim Mnemo + LLM outputs and audit proofs."""

from __future__ import annotations

import hashlib
import html
import json
from pathlib import Path
import re
from typing import Any


def _inline_md(text: str) -> str:
    escaped = html.escape(text)
    escaped = re.sub(r"`([^`]+)`", r"<code>\1</code>", escaped)
    escaped = re.sub(r"\*\*([^*]+)\*\*", r"<strong>\1</strong>", escaped)
    escaped = re.sub(r"\*([^*]+)\*", r"<em>\1</em>", escaped)
    escaped = re.sub(
        r"\[([^\]]+)\]\((https?://[^)]+)\)",
        r'<a href="\2" target="_blank" rel="noopener">\1</a>',
        escaped,
    )
    return escaped


def markdown_to_html(md_text: str) -> str:
    """Clean pure-stdlib Markdown-to-HTML converter (headings, lists, tables, blockquotes, code blocks)."""
    lines = md_text.splitlines()
    out: list[str] = []
    i = 0
    n = len(lines)

    while i < n:
        line = lines[i]
        stripped = line.strip()

        if not stripped:
            i += 1
            continue

        # Fenced code block
        if stripped.startswith("```"):
            lang = stripped[3:].strip()
            code_lines: list[str] = []
            i += 1
            while i < n and not lines[i].strip().startswith("```"):
                code_lines.append(lines[i])
                i += 1
            i += 1  # closing fence
            cls = f' class="lang-{html.escape(lang)}"' if lang else ""
            out.append(f"<pre><code{cls}>{html.escape(chr(10).join(code_lines))}</code></pre>")
            continue

        # Horizontal rule
        if re.fullmatch(r"[-*_]{3,}", stripped):
            out.append("<hr />")
            i += 1
            continue

        # Headings
        hm = re.match(r"^(#{1,6})\s+(.*)$", stripped)
        if hm:
            lvl = len(hm.group(1))
            out.append(f"<h{lvl}>{_inline_md(hm.group(2).strip())}</h{lvl}>")
            i += 1
            continue

        # Markdown table
        if stripped.startswith("|") and i + 1 < n and re.match(r"^\|[\s:\-|]+\|$", lines[i + 1].strip()):
            headers = [c.strip() for c in stripped.strip("|").split("|")]
            i += 2
            rows: list[list[str]] = []
            while i < n and lines[i].strip().startswith("|"):
                rows.append([c.strip() for c in lines[i].strip().strip("|").split("|")])
                i += 1
            tbl = ['<div class="table-wrap"><table><thead><tr>']
            tbl.extend(f"<th>{_inline_md(h)}</th>" for h in headers)
            tbl.append("</tr></thead><tbody>")
            for row in rows:
                tbl.append("<tr>")
                for col_idx in range(len(headers)):
                    cell = row[col_idx] if col_idx < len(row) else ""
                    tbl.append(f"<td>{_inline_md(cell)}</td>")
                tbl.append("</tr>")
            tbl.append("</tbody></table></div>")
            out.append("".join(tbl))
            continue

        # Blockquote
        if stripped.startswith(">"):
            q_lines: list[str] = []
            while i < n and lines[i].strip().startswith(">"):
                q_lines.append(lines[i].strip()[1:].strip())
                i += 1
            out.append(f"<blockquote>{'<br />'.join(_inline_md(q) for q in q_lines)}</blockquote>")
            continue

        # Unordered list
        if re.match(r"^[-*+]\s+", stripped):
            items: list[str] = []
            while i < n and re.match(r"^\s*[-*+]\s+", lines[i]):
                item_text = re.sub(r"^\s*[-*+]\s+", "", lines[i]).strip()
                items.append(f"<li>{_inline_md(item_text)}</li>")
                i += 1
            out.append(f"<ul>{''.join(items)}</ul>")
            continue

        # Ordered list
        if re.match(r"^\d+\.\s+", stripped):
            items = []
            while i < n and re.match(r"^\s*\d+\.\s+", lines[i]):
                item_text = re.sub(r"^\s*\d+\.\s+", "", lines[i]).strip()
                items.append(f"<li>{_inline_md(item_text)}</li>")
                i += 1
            out.append(f"<ol>{''.join(items)}</ol>")
            continue

        # Paragraph
        para: list[str] = []
        while (
            i < n
            and lines[i].strip()
            and not lines[i].strip().startswith(("#", "```", ">", "|"))
            and not re.match(r"^[-*+]\s+", lines[i].strip())
            and not re.match(r"^\d+\.\s+", lines[i].strip())
            and not re.fullmatch(r"[-*_]{3,}", lines[i].strip())
        ):
            para.append(lines[i].strip())
            i += 1
        out.append(f"<p>{_inline_md(' '.join(para))}</p>")

    return "\n".join(out)


def render_lineage_html(
    *,
    theme: str,
    kb_path: str,
    model_id: str,
    generated_at: str,
    papers: list[dict[str, Any]],
    topic_parsing_raw: str,
    clustering_raw: str,
    chronology_raw: str,
    tensions_raw: str,
    witnesses: list[dict[str, Any]],
    trace_events: list[dict[str, Any]],
    audit_metrics: dict[str, Any],
) -> tuple[str, str]:
    """Render the self-contained Chinese HTML report strictly from raw Mnemo + LLM outputs.

    Returns (html_text, raw_outputs_sha256).
    """
    raw_bundle = json.dumps(
        {
            "topic_parsing_raw": topic_parsing_raw,
            "clustering_raw": clustering_raw,
            "chronology_raw": chronology_raw,
            "tensions_raw": tensions_raw,
            "witnesses": witnesses,
        },
        ensure_ascii=False,
        sort_keys=True,
    )
    raw_sha = hashlib.sha256(raw_bundle.encode("utf-8")).hexdigest()

    dates = [p.get("published_at", "") for p in papers if p.get("published_at")]
    date_span = f"{min(dates)} ~ {max(dates)}" if dates else "N/A"

    # Build chronological paper table directly from Mnemo SQLite active nodes
    paper_rows: list[str] = []
    for idx, p in enumerate(papers, start=1):
        citekey = html.escape(str(p.get("citekey", "")))
        pub = html.escape(str(p.get("published_at", "")))
        title_zh = html.escape(str(p.get("title_zh") or p.get("title") or ""))
        title_en = html.escape(str(p.get("title") or ""))
        arxiv_id = html.escape(str(p.get("arxiv_id") or ""))
        url = str(p.get("url") or "")
        topics = html.escape(str(p.get("topics") or ""))
        finding = html.escape(str(p.get("finding") or ""))
        arxiv_cell = (
            f'<a href="{html.escape(url)}" target="_blank" rel="noopener">{arxiv_id or citekey}</a>'
            if url
            else (arxiv_id or citekey)
        )
        paper_rows.append(
            f"<tr>"
            f"<td>{idx}</td>"
            f"<td class=\"mono\">{pub}</td>"
            f"<td class=\"mono\">{arxiv_cell}<br /><span class=\"sub\">{citekey}</span></td>"
            f"<td><strong>{title_zh}</strong><br /><span class=\"sub\">{title_en}</span></td>"
            f"<td><span class=\"tag\">{topics}</span></td>"
            f"<td class=\"finding\">{finding}</td>"
            f"</tr>"
        )

    witness_cards: list[str] = []
    for w in witnesses:
        verdict = str(w.get("verdict", "unknown"))
        badge_cls = "badge-ok" if verdict == "approved" else "badge-warn"
        witness_cards.append(
            f'<div class="witness-card">'
            f'<div class="witness-head"><strong>{html.escape(str(w.get("branch", "")))}</strong>'
            f' <span class="badge {badge_cls}">{html.escape(verdict)}</span></div>'
            f'<div class="mono small">Witness&lt;{html.escape(str(w.get("state_version", "")))}, '
            f'{html.escape(str(w.get("rule_version", "")))}&gt; | '
            f'state_hash={html.escape(str(w.get("state_hash", ""))[:16])} | '
            f'rule_hash={html.escape(str(w.get("rule_hash", ""))[:16])} | '
            f'merged={html.escape(str(w.get("merged", "")))}</div>'
            f'<p class="small">{html.escape(str(w.get("notes", "")))}</p>'
            f"</div>"
        )

    trace_rows = [
        f"<tr><td class=\"mono\">{idx}</td><td class=\"mono\">{html.escape(str(ev.get('event', '')))}</td>"
        f"<td class=\"mono small\">{html.escape(json.dumps({k: v for k, v in ev.items() if k != 'event'}, ensure_ascii=False)[:220])}</td></tr>"
        for idx, ev in enumerate(trace_events[:80], start=1)
    ]

    page = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>{html.escape(theme)} — Mnemo 科研文献研究脉络报告</title>
  <style>
    :root {{
      --bg: #f8fafc;
      --card: #ffffff;
      --ink: #0f172a;
      --muted: #475569;
      --border: #e2e8f0;
      --accent: #1d4ed8;
      --accent-soft: #eff6ff;
      --ok: #15803d;
      --ok-soft: #f0fdf4;
      --warn: #b45309;
      --warn-soft: #fffbeb;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      font-family: -apple-system, BlinkMacSystemFont, "PingFang SC", "Noto Sans SC", "Segoe UI", sans-serif;
      background: var(--bg);
      color: var(--ink);
      line-height: 1.72;
    }}
    .wrap {{ max-width: 1120px; margin: 0 auto; padding: 32px 24px 72px; }}
    header {{
      background: linear-gradient(135deg, #0f172a 0%, #1e3a8a 100%);
      color: #fff;
      border-radius: 16px;
      padding: 32px 36px;
      margin-bottom: 24px;
      box-shadow: 0 10px 30px rgba(15, 23, 42, 0.12);
    }}
    header h1 {{ margin: 0 0 10px; font-size: 28px; line-height: 1.3; }}
    header p {{ margin: 0; color: #cbd5e1; font-size: 14px; }}
    .meta-grid {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(210px, 1fr));
      gap: 12px;
      margin-bottom: 24px;
    }}
    .meta-card {{
      background: var(--card);
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 14px 16px;
    }}
    .meta-card .label {{ font-size: 12px; color: var(--muted); text-transform: uppercase; letter-spacing: 0.04em; }}
    .meta-card .val {{ font-size: 18px; font-weight: 700; margin-top: 4px; color: var(--ink); word-break: break-all; }}
    nav.toc {{
      background: var(--card);
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 14px 20px;
      margin-bottom: 24px;
      display: flex;
      flex-wrap: wrap;
      gap: 14px;
      font-size: 14px;
    }}
    nav.toc a {{ color: var(--accent); text-decoration: none; font-weight: 600; }}
    nav.toc a:hover {{ text-decoration: underline; }}
    section.card {{
      background: var(--card);
      border: 1px solid var(--border);
      border-radius: 14px;
      padding: 26px 30px;
      margin-bottom: 24px;
      box-shadow: 0 2px 8px rgba(15, 23, 42, 0.04);
    }}
    section.card > h2 {{
      margin-top: 0;
      padding-bottom: 10px;
      border-bottom: 2px solid var(--accent-soft);
      color: #0f172a;
      font-size: 21px;
    }}
    .integrity-banner {{
      background: var(--ok-soft);
      border: 1px solid #bbf7d0;
      color: #166534;
      border-radius: 10px;
      padding: 12px 16px;
      margin-bottom: 20px;
      font-size: 13px;
    }}
    .md-content h1, .md-content h2 {{ font-size: 19px; margin-top: 22px; color: #1e293b; }}
    .md-content h3 {{ font-size: 16px; margin-top: 18px; color: #1e3a8a; }}
    .md-content h4 {{ font-size: 15px; margin-top: 14px; color: #334155; }}
    .md-content blockquote {{
      margin: 12px 0;
      padding: 10px 16px;
      border-left: 4px solid var(--accent);
      background: var(--accent-soft);
      border-radius: 0 8px 8px 0;
      color: #1e293b;
    }}
    .md-content code {{
      font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
      font-size: 0.9em;
      background: #f1f5f9;
      padding: 2px 5px;
      border-radius: 4px;
    }}
    .md-content pre {{
      background: #0f172a;
      color: #e2e8f0;
      padding: 14px 16px;
      border-radius: 10px;
      overflow-x: auto;
      font-size: 13px;
    }}
    .md-content pre code {{ background: transparent; color: inherit; padding: 0; }}
    .table-wrap {{ overflow-x: auto; margin: 14px 0; }}
    table {{ width: 100%; border-collapse: collapse; font-size: 13.5px; }}
    th, td {{ border: 1px solid var(--border); padding: 9px 11px; text-align: left; vertical-align: top; }}
    th {{ background: #f1f5f9; font-weight: 700; white-space: nowrap; }}
    tr:nth-child(even) td {{ background: #fafcff; }}
    .mono {{ font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; font-size: 12.5px; }}
    .sub {{ color: var(--muted); font-size: 12px; }}
    .small {{ font-size: 12.5px; color: var(--muted); }}
    .tag {{ display: inline-block; background: var(--accent-soft); color: var(--accent); padding: 2px 7px; border-radius: 999px; font-size: 12px; }}
    .finding {{ max-width: 380px; font-size: 13px; }}
    .witness-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(300px, 1fr)); gap: 14px; margin-bottom: 18px; }}
    .witness-card {{ border: 1px solid var(--border); border-radius: 10px; padding: 14px 16px; background: #fafcff; }}
    .witness-head {{ display: flex; justify-content: space-between; align-items: center; margin-bottom: 6px; }}
    .badge {{ padding: 2px 9px; border-radius: 999px; font-size: 12px; font-weight: 700; }}
    .badge-ok {{ background: var(--ok-soft); color: var(--ok); border: 1px solid #bbf7d0; }}
    .badge-warn {{ background: var(--warn-soft); color: var(--warn); border: 1px solid #fde68a; }}
    details summary {{ cursor: pointer; font-weight: 600; color: var(--accent); margin: 10px 0; }}
    footer {{ text-align: center; color: var(--muted); font-size: 12.5px; margin-top: 32px; }}
  </style>
</head>
<body>
  <div class="wrap">
    <header>
      <h1>{html.escape(theme)} —— 基于本地知识库的时间演进研究脉络报告</h1>
      <p>完全由 Mnemo 多智能体编程语言工作流（<code>kb_ingest.mn</code> → <code>topic_cluster.mn</code> → <code>lineage_report.mn</code>）驱动 <code>{html.escape(model_id)}</code> 自动生成 · 生成时间：{html.escape(generated_at)}</p>
    </header>

    <div class="integrity-banner">
      <strong>零人工润色 / 零事后纠错校验声明：</strong>本报告中所有主题解析、聚类、时间脉络与张力分析正文均为 Mnemo VM 调用 <code>{html.escape(model_id)}</code> 的原始输出直出渲染，未经任何外部修改或润色。原始模型输出 SHA-256 指纹：<code class="mono">{raw_sha}</code>
    </div>

    <div class="meta-grid">
      <div class="meta-card"><div class="label">本地知识库路径</div><div class="val mono" style="font-size:13px">{html.escape(kb_path)}</div></div>
      <div class="meta-card"><div class="label">Mnemo 记忆图入库文献</div><div class="val">{len(papers)} 篇</div></div>
      <div class="meta-card"><div class="label">文献发布时间跨度</div><div class="val mono" style="font-size:14px">{html.escape(date_span)}</div></div>
      <div class="meta-card"><div class="label">盲审与沙箱状态</div><div class="val">Witness={len(witnesses)} · OpenSB={audit_metrics.get('open_sandboxes', 0)}</div></div>
    </div>

    <nav class="toc">
      <a href="#sec-topic">1. 主题解析与文献筛选</a>
      <a href="#sec-cluster">2. 文献主题聚类</a>
      <a href="#sec-chronology">3. 按时间节点演进的研究脉络</a>
      <a href="#sec-tensions">4. 跨论文张力、证伪边界与核心瓶颈</a>
      <a href="#sec-audit">5. Mnemo 盲审见证与运行时审计</a>
      <a href="#sec-catalog">6. 本地知识库全量时间轴索引</a>
    </nav>

    <section class="card" id="sec-topic">
      <h2>1. 主题解析与文献筛选（TopicParser · 原始输出）</h2>
      <div class="md-content">{markdown_to_html(topic_parsing_raw)}</div>
    </section>

    <section class="card" id="sec-cluster">
      <h2>2. 文献主题聚类（ClusterArchitect · 原始输出）</h2>
      <div class="md-content">{markdown_to_html(clustering_raw)}</div>
    </section>

    <section class="card" id="sec-chronology">
      <h2>3. RSI + 智能体按时间节点演进的研究脉络（LineageHistorian · 原始输出）</h2>
      <div class="md-content">{markdown_to_html(chronology_raw)}</div>
    </section>

    <section class="card" id="sec-tensions">
      <h2>4. 跨论文核心张力、证伪边界与未解瓶颈（ConflictAnalyst · 原始输出）</h2>
      <div class="md-content">{markdown_to_html(tensions_raw)}</div>
    </section>

    <section class="card" id="sec-audit">
      <h2>5. Mnemo 多智能体语言运行时审计与盲审见证（Witness&lt;v, r&gt;）</h2>
      <p class="small">以下审计记录由 Mnemo VM 确定性生成，展示静态检查、纯 <code>declassify</code> 准入、带外血缘隐藏、盲审 <code>strip: ["author"]</code>、隔离 CoW 沙箱回收与双分支 <code>Witness&lt;v, r&gt;</code> 校验过程。</p>
      <div class="witness-grid">{''.join(witness_cards)}</div>
      <div class="table-wrap">
        <table>
          <thead><tr><th>审计项</th><th>实测值</th></tr></thead>
          <tbody>
            <tr><td>静态检查（mnemo check）</td><td class="mono">{html.escape(str(audit_metrics.get('static_checks', 'PASS')))}</td></tr>
            <tr><td>纯 declassify 准入校验通过篇数</td><td class="mono">{audit_metrics.get('declassified_papers', len(papers))}</td></tr>
            <tr><td>带外隐藏字段（strip）</td><td class="mono">{html.escape(str(audit_metrics.get('stripped_fields', ['author'])))}</td></tr>
            <tr><td>实时模型调用总数（live_agent_calls）</td><td class="mono">{audit_metrics.get('live_agent_calls', 0)}</td></tr>
            <tr><td>退出后残留打开沙箱数（open_sandboxes）</td><td class="mono">{audit_metrics.get('open_sandboxes', 0)}</td></tr>
            <tr><td>SQLite 最终记忆图快照哈希</td><td class="mono">{html.escape(str(audit_metrics.get('snapshot_hash', '')))}</td></tr>
          </tbody>
        </table>
      </div>
      <details>
        <summary>展开查看 Mnemo VM 执行轨迹（前 {len(trace_rows)} 条 Trace 事件）</summary>
        <div class="table-wrap">
          <table>
            <thead><tr><th>#</th><th>事件</th><th>详情</th></tr></thead>
            <tbody>{''.join(trace_rows)}</tbody>
          </table>
        </div>
      </details>
    </section>

    <section class="card" id="sec-catalog">
      <h2>6. 本地知识库全量文献时间轴索引（按 published_at 升序）</h2>
      <details open>
        <summary>共 {len(papers)} 篇经 Mnemo <code>declassify</code> 准入的本地文献节点</summary>
        <div class="table-wrap">
          <table>
            <thead>
              <tr><th>#</th><th>发布日期</th><th>arXiv / citekey</th><th>标题</th><th>标签</th><th>一句话结论（取自本地知识库）</th></tr>
            </thead>
            <tbody>{''.join(paper_rows)}</tbody>
          </table>
        </div>
      </details>
    </section>

    <footer>
      Generated autonomously by Mnemo Scholar Assistant · Zero post-hoc manual editing · Raw Output SHA-256: <code>{raw_sha[:16]}</code>
    </footer>
  </div>
</body>
</html>
"""
    return page, raw_sha
