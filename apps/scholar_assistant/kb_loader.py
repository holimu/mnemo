"""Zero-dependency Obsidian Markdown Knowledge Base parser for Mnemo Scholar Assistant."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import re
from typing import Any


@dataclass(frozen=True)
class LocalPaperNote:
    citekey: str
    published_at: str
    year: int
    title: str
    title_zh: str
    arxiv_id: str
    url: str
    authors: list[str]
    topics: list[str]
    methods: list[str]
    claims: list[str]
    finding: str
    evidence_boundary: str
    problem_statement: str
    source_file: str
    linked_claim_texts: list[str] = field(default_factory=list)

    def to_ingest_args(self) -> dict[str, Any]:
        finding_text = self.finding
        if self.linked_claim_texts:
            joined_claims = " | ".join(self.linked_claim_texts[:2])
            if joined_claims not in finding_text:
                finding_text = f"{finding_text} [关联主张: {joined_claims}]"
        return {
            "citekey": self.citekey,
            "published_at": self.published_at,
            "title": self.title,
            "title_zh": self.title_zh or self.title,
            "arxiv_id": self.arxiv_id,
            "url": self.url,
            "topics": ", ".join(self.topics),
            "methods": ", ".join(self.methods),
            "finding": finding_text[:480],
            "evidence_boundary": self.evidence_boundary[:320],
            "author": ", ".join(self.authors) if self.authors else "unknown",
        }


def _strip_quotes(val: str) -> str:
    s = val.strip()
    if len(s) >= 2 and ((s[0] == '"' and s[-1] == '"') or (s[0] == "'" and s[-1] == "'")):
        return s[1:-1].strip()
    return s


def _strip_wikilink(val: str) -> str:
    s = _strip_quotes(val)
    m = re.match(r"^\[\[([^\]|]+)(?:\|([^\]]+))?\]\]$", s)
    if m:
        return (m.group(2) or m.group(1)).strip()
    return s


def parse_frontmatter(text: str) -> tuple[dict[str, Any], str]:
    """Parse constrained Obsidian YAML frontmatter (scalars and simple lists) without PyYAML."""
    lines = text.splitlines()
    if not lines or lines[0].strip() != "---":
        return {}, text
    meta: dict[str, Any] = {}
    idx = 1
    current_list_key: str | None = None
    while idx < len(lines) and lines[idx].strip() != "---":
        line = lines[idx]
        idx += 1
        if not line.strip():
            continue
        list_m = re.match(r"^\s+-\s+(.*)$", line)
        if list_m and current_list_key is not None:
            meta[current_list_key].append(_strip_wikilink(list_m.group(1)))
            continue
        if ":" in line and not line[0].isspace():
            key, rest = line.split(":", 1)
            key = key.strip()
            val = rest.strip()
            if val == "":
                meta[key] = []
                current_list_key = key
            elif val == "[]":
                meta[key] = []
                current_list_key = None
            elif val.startswith("[") and val.endswith("]"):
                inner = val[1:-1].strip()
                meta[key] = [_strip_wikilink(x) for x in inner.split(",") if x.strip()] if inner else []
                current_list_key = None
            else:
                meta[key] = _strip_quotes(val)
                current_list_key = None
    body = "\n".join(lines[idx + 1 :]) if idx < len(lines) else ""
    return meta, body


def _extract_section(body: str, heading_pattern: str) -> str:
    """Extract the prose text under a Markdown level-2 heading."""
    m = re.search(rf"^##\s+{heading_pattern}\s*$", body, re.MULTILINE)
    if not m:
        return ""
    start = m.end()
    nxt = re.search(r"^##\s+", body[start:], re.MULTILINE)
    chunk = body[start : start + nxt.start()] if nxt else body[start:]
    cleaned_lines = [ln.strip() for ln in chunk.strip().splitlines() if ln.strip() and not ln.strip().startswith("<!--")]
    return " ".join(cleaned_lines)


def _extract_warning_callout(body: str) -> str:
    """Extract Obsidian `> [!warning] 证据边界` callout lines."""
    lines = body.splitlines()
    out: list[str] = []
    in_callout = False
    for line in lines:
        stripped = line.strip()
        if not in_callout:
            if stripped.startswith("> [!warning]") and ("证据边界" in stripped or "边界" in stripped):
                in_callout = True
            continue
        if stripped.startswith(">"):
            content = stripped[1:].strip()
            if content:
                out.append(content)
        else:
            break
    return " ".join(out)


def _load_claim_index(kb_root: Path) -> dict[str, str]:
    """Load atomic claim summaries from `<kb_root>/AI Knowledge/Claims/*.md`."""
    claims_dir = kb_root / "AI Knowledge" / "Claims"
    index: dict[str, str] = {}
    if not claims_dir.exists():
        return index
    for md in sorted(claims_dir.glob("*.md")):
        text = md.read_text(encoding="utf-8", errors="replace")
        _, body = parse_frontmatter(text)
        claim_body = _extract_section(body, r"主张")
        index[md.stem] = claim_body or md.stem
    return index


def _normalize_date(raw_date: Any, year: int) -> str:
    s = str(raw_date or "").strip()
    if re.fullmatch(r"\d{4}-\d{2}-\d{2}", s):
        return s
    if re.fullmatch(r"\d{4}-\d{2}", s):
        return f"{s}-01"
    if re.fullmatch(r"\d{4}", s):
        return f"{s}-01-01"
    return f"{year:04d}-01-01" if year > 0 else "2025-01-01"


def load_local_kb(kb_dir: str | Path) -> list[LocalPaperNote]:
    """Load all paper notes from an Obsidian research vault, sorted strictly by published_at ascending."""
    kb_root = Path(kb_dir)
    if not kb_root.exists():
        raise FileNotFoundError(f"Local knowledge base directory not found: {kb_root}")

    claim_index = _load_claim_index(kb_root)
    ai_note_dir = kb_root / "Ai Note"
    search_root = ai_note_dir if ai_note_dir.exists() else kb_root

    papers: list[LocalPaperNote] = []
    for md_path in sorted(search_root.rglob("*.md")):
        if md_path.name.startswith(".") or md_path.name.endswith(".bak"):
            continue
        text = md_path.read_text(encoding="utf-8", errors="replace")
        meta, body = parse_frontmatter(text)
        if meta.get("type") and meta.get("type") != "paper":
            continue

        citekey = str(meta.get("citekey") or md_path.stem).strip()
        try:
            year = int(meta.get("year") or 0)
        except (TypeError, ValueError):
            year = 0
        published_at = _normalize_date(meta.get("published_at"), year)
        if year == 0 and len(published_at) >= 4 and published_at[:4].isdigit():
            year = int(published_at[:4])

        title = str(meta.get("title") or citekey).strip()
        title_zh = str(meta.get("title_zh") or "").strip()
        arxiv_id = str(meta.get("arxiv_id") or "").strip()
        url = str(meta.get("url") or "").strip()
        authors = meta.get("authors") if isinstance(meta.get("authors"), list) else []
        topics = meta.get("topics") if isinstance(meta.get("topics"), list) else []
        methods = meta.get("methods") if isinstance(meta.get("methods"), list) else []
        claims = meta.get("claims") if isinstance(meta.get("claims"), list) else []

        one_line = _extract_section(body, r"1\.\s*一句话结论")
        problem = _extract_section(body, r"2\.\s*论文解决什么问题")
        boundary = _extract_warning_callout(body) or _extract_section(body, r"0\.\s*阅读范围与结论边界")
        finding = one_line or problem or title_zh or title

        linked_claims = [claim_index[c] for c in claims if c in claim_index]

        papers.append(
            LocalPaperNote(
                citekey=citekey,
                published_at=published_at,
                year=year,
                title=title,
                title_zh=title_zh,
                arxiv_id=arxiv_id,
                url=url,
                authors=[str(a) for a in authors],
                topics=[str(t) for t in topics],
                methods=[str(m) for m in methods],
                claims=[str(c) for c in claims],
                finding=finding,
                evidence_boundary=boundary,
                problem_statement=problem,
                source_file=str(md_path),
                linked_claim_texts=linked_claims,
            )
        )

    papers.sort(key=lambda p: (p.published_at, p.citekey))
    return papers
