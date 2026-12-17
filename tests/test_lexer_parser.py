"""Phase 1 tests for Mnemo tokens, lexer, AST, parser, EBNF export, and dump-ast CLI."""

import json
import subprocess
import sys

import pytest

from core.ast_nodes import (
    AgentDecl,
    AssertExpr,
    CompactExpr,
    DeclassifyDecl,
    EpisodeLayerDecl,
    FactLayerDecl,
    FuncDecl,
    LatticeDecl,
    LessonLayerDecl,
    LetStmt,
    MemoryDecl,
    MetaAccessExpr,
    ParallelExpr,
    PerformExpr,
    ProvenanceTagExpr,
    RetractExpr,
    RuleLayerDecl,
    SandboxExpr,
    StructLit,
    SupersedeExpr,
    TenantExpr,
    ToolDecl,
    TupleLetStmt,
    UsingStmt,
    ViewExpr,
    WorkflowDecl,
    ast_to_dict,
)
from core.errors import LexError, ParseError
from core.lexer import lexical_rules_table, tokenize
from core.parser import grammar, parse_source
from core.tokens import KEYWORDS, TokenKind


def test_keyword_inventory_is_compact_and_consistent():
    assert len(KEYWORDS) == 36
    assert "memory" in KEYWORDS
    assert "view" in KEYWORDS
    assert "compact" in KEYWORDS
    assert "preserving" in KEYWORDS
    assert "perform" in KEYWORDS
    assert "declassify" in KEYWORDS
    assert "using" in KEYWORDS
    assert "sandbox" in KEYWORDS
    assert "parallel" in KEYWORDS
    # Contextual words should NOT pollute the global reserved keyword table
    assert "key" not in KEYWORDS
    assert "caps" not in KEYWORDS


def test_lexer_handles_all_operators_comments_and_spans():
    src = """
    // single line comment
    /* block
       comment */
    let x = item.@provenance <= Verified && "hi\\n" @ Untrusted;
    """
    tokens = tokenize(src, "lex.mn")
    kinds = [t.kind for t in tokens]
    assert TokenKind.KW_LET in kinds
    assert TokenKind.DOT_AT in kinds
    assert TokenKind.LTE in kinds
    assert TokenKind.AND in kinds
    assert TokenKind.AT in kinds
    assert kinds[-1] == TokenKind.EOF
    str_tok = next(t for t in tokens if t.kind == TokenKind.STRING)
    assert str_tok.value == "hi\n"
    assert str_tok.span.line == 5


def test_lexer_errors_report_exact_location():
    with pytest.raises(LexError) as exc_info:
        tokenize('let s = "unterminated', "bad.mn")
    assert exc_info.value.span.line == 1
    assert exc_info.value.span.col == 9
    assert exc_info.value.code == "E1001"

    with pytest.raises(LexError):
        tokenize("let x = 1 $ 2;", "bad2.mn")


def test_parse_full_mnemo_program():
    src = """
    lattice Trust {
        Trusted < Verified < Empirical < Untrusted;
    }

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

    agent Reviewer reads [LabMem.rules, LabMem.facts, LabMem.lessons]
                   writes [LabMem.trace]
                   effects [InvokeModel];

    tool write_file(path: string, content: string) -> bool caps [fs.rw];

    declassify approve(item: Claim @ Untrusted) -> Claim @ Verified {
        requires item.verdict != "";
        return item;
    }

    func blind_review<v, r>(
        cand: Snapshot<v>,
        rules: Pinned<r>,
        goal: string
    ) -> Witness<v, r> effects [InvokeModel] {
        let ctx = view {
            must:   rules,
            recall: LabMem.lessons.query(goal, top_k = 3),
            facts:  LabMem.facts.active(topic == goal),
            tenant: tenant(caller),
            strip:  ["author"],
            budget: 2048
        };
        return Reviewer.verify(cand, ctx);
    }

    workflow main(goal: string, total: Budget) -> string effects [InvokeModel, AskHuman] {
        let rules_pin = pin(LabMem.rules);
        let (b1, b2) = split(total, 0.5);
        let f1 = assert(LabMem.facts, Claim { topic: goal, verdict: "v1", author: "a" } @ Verified);
        supersede(LabMem.facts, f1, Claim { topic: goal, verdict: "v2", author: "b" } @ Verified);
        retract(LabMem.facts, f1, "obsolete");
        let summary = compact(LabMem.trace) preserving [LabMem.rules];
        let (res_a, res_b) = parallel {
            branch_a: using sb = sandbox(caps = [fs.rw, net.deny], budget = b1) {
                private let note = "only a";
                commit(sb)
            },
            branch_b: using sb = sandbox(caps = [fs.ro, net.deny], budget = b2) {
                commit(sb)
            }
        };
        let choice = perform AskHuman(res_a);
        return choice;
    }
    """
    prog = parse_source(src, "full.mn")
    assert len(prog.declarations) == 7
    assert isinstance(prog.declarations[0], LatticeDecl)
    mem = prog.declarations[1]
    assert isinstance(mem, MemoryDecl)
    assert isinstance(mem.layers[0], RuleLayerDecl)
    assert isinstance(mem.layers[1], FactLayerDecl)
    assert mem.layers[1].key_fields == ["topic"]
    assert mem.layers[1].schema_name == "Claim"
    assert isinstance(mem.layers[2], LessonLayerDecl)
    assert isinstance(mem.layers[3], EpisodeLayerDecl)

    agent = prog.declarations[2]
    assert isinstance(agent, AgentDecl)
    assert [p.dotted for p in agent.reads] == ["LabMem.rules", "LabMem.facts", "LabMem.lessons"]

    tool = prog.declarations[3]
    assert isinstance(tool, ToolDecl)
    assert [p.dotted for p in tool.caps] == ["fs.rw"]

    decl = prog.declarations[4]
    assert isinstance(decl, DeclassifyDecl)
    assert decl.return_type.provenance == "Verified"

    fn = prog.declarations[5]
    assert isinstance(fn, FuncDecl)
    assert fn.version_params == ["v", "r"]
    assert isinstance(fn.body.statements[0], LetStmt)
    assert isinstance(fn.body.statements[0].value, ViewExpr)
    clauses = {c.name: c.value for c in fn.body.statements[0].value.clauses}
    assert isinstance(clauses["tenant"], TenantExpr)

    wf = prog.declarations[6]
    assert isinstance(wf, WorkflowDecl)
    stmts = wf.body.statements
    assert isinstance(stmts[1], TupleLetStmt)
    assert isinstance(stmts[2].value, AssertExpr)
    assert isinstance(stmts[2].value.args[1].value, ProvenanceTagExpr)
    assert isinstance(stmts[2].value.args[1].value.expr, StructLit)
    assert isinstance(stmts[3].expr, SupersedeExpr)
    assert isinstance(stmts[4].expr, RetractExpr)
    assert isinstance(stmts[5].value, CompactExpr)
    assert isinstance(stmts[6].value, ParallelExpr)
    assert isinstance(stmts[6].value.branches[0].body.statements[0], UsingStmt)
    assert isinstance(stmts[6].value.branches[0].body.statements[0].resource, SandboxExpr)
    assert isinstance(stmts[7].value, PerformExpr)

    # Ensure AST serializes cleanly to JSON
    serialized = json.dumps(ast_to_dict(prog))
    assert "WorkflowDecl" in serialized


def test_if_condition_does_not_collide_with_struct_literal():
    src = """
    func f(flag: bool) -> int {
        if flag {
            return 1;
        } else {
            return 0;
        }
    }
    """
    prog = parse_source(src, "if_test.mn")
    assert len(prog.declarations) == 1


def test_meta_access_and_provenance_precedence():
    src = """
    func f(x: string) -> bool {
        return x.@provenance <= Verified;
    }
    """
    prog = parse_source(src, "meta.mn")
    ret = prog.declarations[0].body.statements[0]
    assert isinstance(ret.value.left, MetaAccessExpr)
    assert ret.value.left.field == "provenance"


def test_parse_error_reports_span_and_hint():
    src = """
    func bad() {
        let x = 1 + 2
        return x;
    }
    """
    with pytest.raises(ParseError) as exc_info:
        parse_source(src, "err.mn")
    assert exc_info.value.code == "E1002"
    assert exc_info.value.span.line == 4
    assert "semicolon" in (exc_info.value.fix_hint or "")


def test_grammar_export_and_lexical_table():
    ebnf = grammar()
    assert "program ::=" in ebnf
    assert "view_expr ::=" in ebnf
    assert "compact_expr ::=" in ebnf
    assert "parallel_expr ::=" in ebnf
    assert "using_stmt ::=" in ebnf
    rules = dict(lexical_rules_table())
    assert "DOT_AT" in rules
    assert "IDENT" in rules


def test_cli_dump_ast_json_and_error(tmp_path):
    good = tmp_path / "good.mn"
    good.write_text("const X: int = 42;\n", encoding="utf-8")
    proc = subprocess.run(
        [sys.executable, "mnemo.py", "dump-ast", str(good), "--json"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0
    out = json.loads(proc.stdout)
    assert out["ok"] is True
    assert out["ast"]["node"] == "Program"

    bad = tmp_path / "bad.mn"
    bad.write_text("const X = ;\n", encoding="utf-8")
    proc_bad = subprocess.run(
        [sys.executable, "mnemo.py", "dump-ast", str(bad), "--json"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_bad.returncode == 1
    out_bad = json.loads(proc_bad.stdout)
    assert out_bad["ok"] is False
    assert out_bad["error"]["category"] == "ParseError"
