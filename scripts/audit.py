"""Anti-drift documentation generator and verifier for Mnemo.

Usage:
    python3 -m scripts.audit            # Verify zero drift (exit 0 on pass, 1 on drift)
    python3 -m scripts.audit --update   # Regenerate all synced sections from code & live CLI runs
"""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path
import re
import subprocess
import sys
import tempfile

from core.errors import MnemoError
from core.lexer import lexical_rules_table
from core.parser import grammar
from core.tokens import CONTEXTUAL_KEYWORDS, KEYWORDS
from core.typechecker import check_source


ROOT = Path(__file__).resolve().parent.parent
MANUAL_PATH = ROOT / "docs" / "Mnemo_语言参考手册.md"


STATIC_PROBES: list[tuple[str, str, str]] = [
    (
        "跨分支读取 private 记忆",
        "RegionIsolationError",
        """
        workflow p() {
            let (a, b) = parallel {
                branch_a: { private let secret = "k"; secret },
                branch_b: { let s = secret; s }
            };
        }
        """,
    ),
    (
        "compact 血缘洗白 (@Untrusted -> @Verified)",
        "CompactionSafetyError",
        """
        memory M { rule rules pinned; episode ep; }
        workflow p() {
            M.ep.append("raw" @ Untrusted);
            let clean: string @ Verified = compact(M.ep) preserving [M.rules];
        }
        """,
    ),
    (
        "compact 遗漏 pinned 规则层",
        "CompactionSafetyError",
        """
        memory M { rule rules pinned; episode ep; }
        workflow p() {
            let s = compact(M.ep) preserving [];
        }
        """,
    ),
    (
        "过时 Witness<v1, r0> 合并更新后快照 v2",
        "VersionMismatchError",
        """
        memory M { rule rules pinned; }
        agent R reads [M.rules] effects [InvokeModel];
        workflow p() effects [InvokeModel] {
            let r0 = pin(M.rules);
            let v1 = fork(M);
            let w = R.verify(v1, r0);
            let v2 = fork(M);
            merge(base = M, cand = v2, proof = w);
        }
        """,
    ),
    (
        "Budget 仿射双花",
        "AffineResourceError",
        """
        workflow p(total: Budget) {
            let (a, b) = split(total, 0.5);
            let (c, d) = split(total, 0.5);
        }
        """,
    ),
    (
        "fs.ro 沙箱越权调用写工具",
        "CapabilityError",
        """
        tool write_file(path: string, content: string) -> bool caps [fs.rw];
        workflow p(b: Budget) {
            using sb = sandbox(caps = [fs.ro, net.deny], budget = b) {
                write_file("x.txt", "denied");
            }
        }
        """,
    ),
    (
        "declassify 守卫纯度违背 (调用 Agent)",
        "PurityError",
        """
        memory M { rule rules pinned; }
        agent A reads [M.rules] effects [InvokeModel];
        declassify bad(x: string @ Untrusted) -> string @ Verified {
            let ctx = view { must: M.rules };
            return A.run(ctx);
        }
        """,
    ),
]


def render_keywords_block() -> str:
    lines = [
        f"共 **{len(KEYWORDS)}** 个保留字（另含 {len(CONTEXTUAL_KEYWORDS)} 个仅在特定声明头生效的上下文关键词）：",
        "",
        "| 序号 | 保留字 | TokenKind |",
        "| --- | --- | --- |",
    ]
    for idx, (kw, kind) in enumerate(KEYWORDS.items(), start=1):
        lines.append(f"| {idx} | `{kw}` | `{kind.value}` |")
    lines.append("")
    ctx_list = ", ".join(f"`{w}`" for w in sorted(CONTEXTUAL_KEYWORDS))
    lines.append(f"上下文关键词（不占用全局标识符命名空间）：{ctx_list}。")
    return "\n".join(lines)


def render_lexical_rules_block() -> str:
    lines = [
        "| 顺序 | 词法规则名 | 正则表达式 |",
        "| --- | --- | --- |",
    ]
    for idx, (name, pattern) in enumerate(lexical_rules_table(), start=1):
        escaped = pattern.replace("|", "\\|")
        lines.append(f"| {idx} | `{name}` | `{escaped}` |")
    return "\n".join(lines)


def render_ebnf_block() -> str:
    return "```ebnf\n" + grammar() + "\n```"


def render_static_probes_block() -> str:
    lines = [
        "| 探针场景 | 预期异常类 | 实测错误码 | 实测诊断摘要 |",
        "| --- | --- | --- | --- |",
    ]
    for desc, expected_cls, src in STATIC_PROBES:
        try:
            check_source(src, "probe.mn")
        except MnemoError as err:
            assert err.category == expected_cls, f"Probe {desc!r} got {err.category}, expected {expected_cls}"
            msg = err.message.replace("|", "\\|")
            lines.append(f"| {desc} | `{err.category}` | `{err.code}` | {msg} |")
        else:
            raise AssertionError(f"Static probe {desc!r} unexpectedly passed check_source!")
    return "\n".join(lines)


def _run_cli_capture(*args: str) -> tuple[int, str]:
    proc = subprocess.run(
        [sys.executable, str(ROOT / "mnemo.py"), *args],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    combined = (proc.stdout + proc.stderr).strip()
    return proc.returncode, combined


def render_cli_transcripts_block() -> str:
    sections: list[str] = []
    with tempfile.TemporaryDirectory(prefix="mnemo_audit_") as tmp:
        tdir = Path(tmp)

        # 01
        rc1, out1 = _run_cli_capture("run", "examples/01_memory_algebra.mn", "--db", str(tdir / "01.sqlite"))
        sections.append(
            "#### 实录 1：`examples/01_memory_algebra.mn`\n\n"
            f"- 命令：`python3 mnemo.py run examples/01_memory_algebra.mn --db <tmp>/01.sqlite`\n"
            f"- 实测退出码：`{rc1}`\n\n"
            f"```text\n{out1}\n```"
        )

        # 02
        rc2, out2 = _run_cli_capture("check", "examples/02_static_safety_suite.mn")
        sections.append(
            "#### 实录 2：`examples/02_static_safety_suite.mn`\n\n"
            f"- 命令：`python3 mnemo.py check examples/02_static_safety_suite.mn`\n"
            f"- 实测退出码：`{rc2}`\n\n"
            f"```text\n{out2}\n```"
        )

        # 03
        rc3, out3 = _run_cli_capture(
            "run",
            "examples/03_blind_parallel_sandbox.mn",
            "--args",
            '{"total":{"tokens":1000,"calls":10}}',
        )
        sections.append(
            "#### 实录 3：`examples/03_blind_parallel_sandbox.mn`\n\n"
            f"- 命令：`python3 mnemo.py run examples/03_blind_parallel_sandbox.mn --args '{{\"total\":{{\"tokens\":1000,\"calls\":10}}}}'`\n"
            f"- 实测退出码：`{rc3}`\n\n"
            f"```text\n{out3}\n```"
        )

        # 04 suspend + resume
        ckpt4 = tdir / "04_ckpt.json"
        db4 = tdir / "04.sqlite"
        vault4 = tdir / "04_vault"
        rc4a, out4a = _run_cli_capture(
            "run",
            "examples/04_durable_human_gate.mn",
            "--db",
            str(db4),
            "--vault",
            str(vault4),
            "--checkpoint",
            str(ckpt4),
            "--args",
            '{"goal":"distributed_storage"}',
        )
        out4a_norm = out4a.replace(str(ckpt4), "<tmp>/04_ckpt.json")
        rc4b, out4b = _run_cli_capture("resume", str(ckpt4), "--input", '{"choice":"branch_a"}')
        sections.append(
            "#### 实录 4：`examples/04_durable_human_gate.mn`（挂起 + 跨进程恢复）\n\n"
            f"- 首次运行：`python3 mnemo.py run examples/04_durable_human_gate.mn --checkpoint <tmp>/04_ckpt.json --db <tmp>/04.sqlite --vault <tmp>/04_vault --args '{{\"goal\":\"distributed_storage\"}}'`\n"
            f"- 首次退出码：`{rc4a}`\n\n"
            f"```text\n{out4a_norm}\n```\n\n"
            f"- 恢复运行：`python3 mnemo.py resume <tmp>/04_ckpt.json --input '{{\"choice\":\"branch_a\"}}'`\n"
            f"- 恢复退出码：`{rc4b}`\n\n"
            f"```text\n{out4b}\n```"
        )

        # 05 run + gc
        db5 = tdir / "05.sqlite"
        rc5a, out5a = _run_cli_capture("run", "examples/05_tenant_and_semantic_gc.mn", "--db", str(db5))
        rc5b, out5b = _run_cli_capture("gc", str(db5), "--decay-steps", "0")
        sections.append(
            "#### 实录 5：`examples/05_tenant_and_semantic_gc.mn`（多租户隔离 + 矛盾检测 + Semantic GC）\n\n"
            f"- 运行命令：`python3 mnemo.py run examples/05_tenant_and_semantic_gc.mn --db <tmp>/05.sqlite`\n"
            f"- 运行退出码：`{rc5a}`\n\n"
            f"```text\n{out5a}\n```\n\n"
            f"- 审计命令：`python3 mnemo.py gc <tmp>/05.sqlite --decay-steps 0`\n"
            f"- 审计退出码：`{rc5b}`\n\n"
            f"```text\n{out5b}\n```"
        )

    return "\n\n".join(sections)


def expected_blocks() -> dict[str, str]:
    return {
        "KEYWORDS": render_keywords_block(),
        "LEXICAL_RULES": render_lexical_rules_block(),
        "EBNF": render_ebnf_block(),
        "STATIC_PROBES": render_static_probes_block(),
        "CLI_TRANSCRIPTS": render_cli_transcripts_block(),
    }


def _block_pattern(tag: str) -> re.Pattern[str]:
    return re.compile(
        rf"(<!-- BEGIN:{tag} -->\n)(.*?)(\n?<!-- END:{tag} -->)",
        re.DOTALL,
    )


def find_duplicate_paragraphs(markdown_text: str) -> list[str]:
    """Detect accidental duplicated prose paragraphs (outside code blocks & tables)."""
    in_fence = False
    paragraphs: list[str] = []
    cur: list[str] = []
    for line in markdown_text.splitlines():
        if line.strip().startswith("```"):
            in_fence = not in_fence
            if cur:
                paragraphs.append(" ".join(cur).strip())
                cur = []
            continue
        if in_fence:
            continue
        stripped = line.strip()
        if not stripped or stripped.startswith(("#", "|", "<!--", "-", ">")):
            if cur:
                paragraphs.append(" ".join(cur).strip())
                cur = []
            continue
        cur.append(stripped)
    if cur:
        paragraphs.append(" ".join(cur).strip())
    counts = Counter(p for p in paragraphs if len(p) >= 60)
    return [p for p, c in counts.items() if c > 1]


def update_manual(manual_path: Path = MANUAL_PATH) -> None:
    text = manual_path.read_text(encoding="utf-8")
    blocks = expected_blocks()
    for tag, content in blocks.items():
        pat = _block_pattern(tag)
        if not pat.search(text):
            raise RuntimeError(f"Missing sync markers <!-- BEGIN:{tag} --> / <!-- END:{tag} --> in {manual_path}")
        text = pat.sub(lambda m: f"{m.group(1)}{content}\n<!-- END:{tag} -->", text)
    manual_path.write_text(text, encoding="utf-8")


def audit_all(manual_path: Path = MANUAL_PATH) -> list[str]:
    errors: list[str] = []
    if not manual_path.exists():
        return [f"Manual not found: {manual_path}"]
    text = manual_path.read_text(encoding="utf-8")
    blocks = expected_blocks()
    for tag, expected in blocks.items():
        pat = _block_pattern(tag)
        m = pat.search(text)
        if not m:
            errors.append(f"Missing markers for block '{tag}' in {manual_path.name}")
            continue
        actual = m.group(2).rstrip("\n")
        if actual != expected:
            errors.append(
                f"Drift detected in block '{tag}' of {manual_path.name} "
                f"(actual_len={len(actual)}, expected_len={len(expected)}); run `python3 -m scripts.audit --update`"
            )
    dups = find_duplicate_paragraphs(text)
    for d in dups:
        errors.append(f"Duplicate prose paragraph detected in {manual_path.name}: {d[:80]!r}...")
    return errors


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Mnemo anti-drift documentation audit tool")
    parser.add_argument("--update", action="store_true", help="Regenerate synced blocks in reference manual")
    args = parser.parse_args(argv)
    if args.update:
        update_manual()
        print(f"Updated synced blocks in {MANUAL_PATH.relative_to(ROOT)}")
    errors = audit_all()
    if errors:
        for e in errors:
            print(f"DRIFT: {e}", file=sys.stderr)
        return 1
    print("AUDIT OK: 0 drift, 0 duplicate paragraphs.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
