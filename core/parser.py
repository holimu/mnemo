"""Layered recursive-descent parser for Mnemo with single-source EBNF export."""

from __future__ import annotations

import inspect

from core.ast_nodes import (
    AgentDecl,
    Arg,
    AssertExpr,
    AssignStmt,
    BinaryExpr,
    Block,
    BoolLit,
    CallExpr,
    CompactExpr,
    ConstDecl,
    ConstStmt,
    DeclassifyDecl,
    EpisodeLayerDecl,
    Expr,
    ExprStmt,
    FactLayerDecl,
    FieldAccessExpr,
    FieldDecl,
    FloatLit,
    ForStmt,
    FuncDecl,
    IdentExpr,
    IfStmt,
    IndexExpr,
    IntLit,
    LatticeChain,
    LatticeDecl,
    LayerDecl,
    LessonLayerDecl,
    LetStmt,
    ListLit,
    MemoryDecl,
    MetaAccessExpr,
    NamedType,
    ParallelBranch,
    ParallelExpr,
    ParamDecl,
    PathRef,
    PerformExpr,
    PrintStmt,
    Program,
    ProvenanceTagExpr,
    RequiresStmt,
    RetractExpr,
    ReturnStmt,
    RuleLayerDecl,
    SandboxExpr,
    Stmt,
    StringLit,
    StructDecl,
    StructLit,
    StructLitField,
    SupersedeExpr,
    TenantExpr,
    ToolDecl,
    TopDecl,
    TupleLetStmt,
    TupleLit,
    TupleType,
    TypeExpr,
    UnaryExpr,
    UsingStmt,
    ViewClause,
    ViewExpr,
    WorkflowDecl,
)
from core.errors import ParseError, Span
from core.lexer import tokenize
from core.tokens import Token, TokenKind


_PRIMITIVE_TYPE_KINDS = frozenset(
    {
        TokenKind.KW_INT,
        TokenKind.KW_FLOAT,
        TokenKind.KW_BOOL,
        TokenKind.KW_STRING,
    }
)


class Parser:
    """Recursive-descent parser for Mnemo (.mn).

    Grammar methods carry ``EBNF:`` lines in their docstrings; ``grammar()``
    extracts them in declaration order as the single source of truth.
    """

    def __init__(self, tokens: list[Token], source: str = "") -> None:
        self.tokens = tokens
        self.source = source
        self.pos = 0

    # ------------------------------------------------------------------
    # Token stream helpers
    # ------------------------------------------------------------------

    @property
    def current(self) -> Token:
        return self.tokens[self.pos]

    def peek(self, offset: int = 1) -> Token:
        idx = self.pos + offset
        if idx >= len(self.tokens):
            return self.tokens[-1]
        return self.tokens[idx]

    def at(self, *kinds: TokenKind) -> bool:
        return self.current.kind in kinds

    def at_contextual(self, word: str) -> bool:
        return self.current.kind == TokenKind.IDENT and self.current.lexeme == word

    def advance(self) -> Token:
        tok = self.current
        if self.pos < len(self.tokens) - 1:
            self.pos += 1
        return tok

    def expect(self, kind: TokenKind, *, hint: str | None = None) -> Token:
        if self.current.kind != kind:
            if hint is None and kind == TokenKind.SEMI:
                hint = "add a terminating semicolon ';' at the end of the statement"
            raise ParseError(
                f"expected {kind.value}, found {self.current.kind.value} ({self.current.lexeme!r})",
                span=self.current.span,
                source=self.source,
                expected=kind.value,
                actual=self.current.kind.value,
                fix_hint=hint,
            )
        return self.advance()

    def expect_contextual(self, word: str) -> Token:
        if not self.at_contextual(word):
            raise ParseError(
                f"expected contextual keyword '{word}', found {self.current.lexeme!r}",
                span=self.current.span,
                source=self.source,
                expected=word,
                actual=self.current.lexeme or self.current.kind.value,
            )
        return self.advance()

    def match(self, *kinds: TokenKind) -> Token | None:
        if self.current.kind in kinds:
            return self.advance()
        return None

    # ------------------------------------------------------------------
    # Entry point & Top-Level Declarations
    # ------------------------------------------------------------------

    def parse_program(self) -> Program:
        """EBNF: program ::= { top_decl } EOF ;"""
        start = self.current.span
        decls: list[TopDecl] = []
        while not self.at(TokenKind.EOF):
            decls.append(self.parse_top_decl())
        end = self.current.span
        return Program(declarations=decls, span=start.merge(end))

    def parse_top_decl(self) -> TopDecl:
        """EBNF: top_decl ::= lattice_decl | struct_decl | memory_decl | agent_decl | tool_decl | declassify_decl | func_decl | workflow_decl | const_decl ;"""
        kind = self.current.kind
        if kind == TokenKind.KW_LATTICE:
            return self.parse_lattice_decl()
        if kind == TokenKind.KW_STRUCT:
            return self.parse_struct_decl()
        if kind == TokenKind.KW_MEMORY:
            return self.parse_memory_decl()
        if kind == TokenKind.KW_AGENT:
            return self.parse_agent_decl()
        if kind == TokenKind.KW_TOOL:
            return self.parse_tool_decl()
        if kind == TokenKind.KW_DECLASSIFY:
            return self.parse_declassify_decl()
        if kind == TokenKind.KW_FUNC:
            return self.parse_func_decl()
        if kind == TokenKind.KW_WORKFLOW:
            return self.parse_workflow_decl()
        if kind == TokenKind.KW_CONST:
            return self.parse_const_decl()
        raise ParseError(
            f"unexpected token {self.current.lexeme!r} at top level",
            span=self.current.span,
            source=self.source,
            expected="lattice | struct | memory | agent | tool | declassify | func | workflow | const",
            actual=self.current.lexeme or self.current.kind.value,
            fix_hint="top-level items must start with a declaration keyword",
        )

    def parse_lattice_decl(self) -> LatticeDecl:
        """EBNF: lattice_decl ::= "lattice" IDENT "{" { lattice_chain } "}" ;"""
        start = self.expect(TokenKind.KW_LATTICE).span
        name = self.expect(TokenKind.IDENT).lexeme
        self.expect(TokenKind.LBRACE)
        chains: list[LatticeChain] = []
        while not self.at(TokenKind.RBRACE, TokenKind.EOF):
            chains.append(self.parse_lattice_chain())
        end = self.expect(TokenKind.RBRACE).span
        return LatticeDecl(name=name, chains=chains, span=start.merge(end))

    def parse_lattice_chain(self) -> LatticeChain:
        """EBNF: lattice_chain ::= IDENT { "<" IDENT } ";" ;"""
        first = self.expect(TokenKind.IDENT)
        levels = [first.lexeme]
        while self.match(TokenKind.LT) is not None:
            levels.append(self.expect(TokenKind.IDENT).lexeme)
        end = self.expect(TokenKind.SEMI).span
        return LatticeChain(levels=levels, span=first.span.merge(end))

    def parse_struct_decl(self) -> StructDecl:
        """EBNF: struct_decl ::= "struct" IDENT "{" [ field_decl { "," field_decl } [ "," ] ] "}" ;"""
        start = self.expect(TokenKind.KW_STRUCT).span
        name = self.expect(TokenKind.IDENT).lexeme
        fields = self._parse_field_block()
        end = self.tokens[self.pos - 1].span
        return StructDecl(name=name, fields=fields, span=start.merge(end))

    def _parse_field_block(self) -> list[FieldDecl]:
        self.expect(TokenKind.LBRACE)
        fields: list[FieldDecl] = []
        while not self.at(TokenKind.RBRACE, TokenKind.EOF):
            fields.append(self.parse_field_decl())
            if self.match(TokenKind.COMMA) is None:
                break
        self.expect(TokenKind.RBRACE)
        return fields

    def parse_field_decl(self) -> FieldDecl:
        """EBNF: field_decl ::= IDENT ":" type_expr ;"""
        name_tok = self.expect(TokenKind.IDENT)
        self.expect(TokenKind.COLON)
        ty = self.parse_type_expr()
        return FieldDecl(name=name_tok.lexeme, type_expr=ty, span=name_tok.span.merge(ty.span))

    def parse_memory_decl(self) -> MemoryDecl:
        """EBNF: memory_decl ::= "memory" [ region_mod ] IDENT "{" { layer_decl } "}" ;"""
        start = self.expect(TokenKind.KW_MEMORY).span
        region = "shared"
        if self.at(TokenKind.KW_PRIVATE):
            region = "private"
            self.advance()
        elif self.at(TokenKind.KW_TENANT):
            region = "tenant"
            self.advance()
        elif self.at_contextual("global") or self.at_contextual("shared"):
            if self.peek().kind == TokenKind.IDENT:
                region = self.advance().lexeme
        name = self.expect(TokenKind.IDENT).lexeme
        self.expect(TokenKind.LBRACE)
        layers: list[LayerDecl] = []
        while not self.at(TokenKind.RBRACE, TokenKind.EOF):
            layers.append(self.parse_layer_decl())
        end = self.expect(TokenKind.RBRACE).span
        return MemoryDecl(name=name, region=region, layers=layers, span=start.merge(end))

    def parse_layer_decl(self) -> LayerDecl:
        """EBNF: layer_decl ::= rule_layer | fact_layer | lesson_layer | episode_layer ;"""
        if self.at_contextual("rule"):
            return self.parse_rule_layer()
        if self.at_contextual("fact"):
            return self.parse_fact_layer()
        if self.at_contextual("lesson"):
            return self.parse_lesson_layer()
        if self.at_contextual("episode"):
            return self.parse_episode_layer()
        raise ParseError(
            f"expected memory layer declaration (rule, fact, lesson, or episode), found {self.current.lexeme!r}",
            span=self.current.span,
            source=self.source,
            expected="rule | fact | lesson | episode",
            actual=self.current.lexeme or self.current.kind.value,
        )

    def parse_rule_layer(self) -> RuleLayerDecl:
        """EBNF: rule_layer ::= "rule" IDENT [ "pinned" ] [ "=" "[" [ expr { "," expr } [ "," ] ] "]" ] ";" ;"""
        start = self.expect_contextual("rule").span
        name = self.expect(TokenKind.IDENT).lexeme
        pinned = True
        if self.at_contextual("pinned"):
            self.advance()
            pinned = True
        initial_items: list[Expr] = []
        if self.match(TokenKind.ASSIGN) is not None:
            self.expect(TokenKind.LBRACKET)
            while not self.at(TokenKind.RBRACKET, TokenKind.EOF):
                initial_items.append(self.parse_expr())
                if self.match(TokenKind.COMMA) is None:
                    break
            self.expect(TokenKind.RBRACKET)
        end = self.expect(TokenKind.SEMI).span
        return RuleLayerDecl(
            name=name,
            pinned=pinned,
            initial_items=initial_items,
            span=start.merge(end),
        )

    def parse_fact_layer(self) -> FactLayerDecl:
        """EBNF: fact_layer ::= "fact" IDENT [ ":" IDENT ] [ "key" "(" ident_list ")" ] "{" [ field_decl { "," field_decl } [ "," ] ] "}" [ "on_write" "(" IDENT ")" block ] [ ";" ] ;"""
        start = self.expect_contextual("fact").span
        layer_name = self.expect(TokenKind.IDENT).lexeme
        schema_name = layer_name
        if self.match(TokenKind.COLON) is not None:
            schema_name = self.expect(TokenKind.IDENT).lexeme
        key_fields: list[str] = []
        if self.at_contextual("key"):
            self.advance()
            self.expect(TokenKind.LPAREN)
            key_fields = self._parse_ident_list()
            self.expect(TokenKind.RPAREN)
        fields = self._parse_field_block()
        on_write_param: str | None = None
        on_write_body: Block | None = None
        if self.at_contextual("on_write"):
            self.advance()
            self.expect(TokenKind.LPAREN)
            on_write_param = self.expect(TokenKind.IDENT).lexeme
            self.expect(TokenKind.RPAREN)
            on_write_body = self.parse_block()
        self.match(TokenKind.SEMI)
        end = self.tokens[self.pos - 1].span
        return FactLayerDecl(
            name=layer_name,
            schema_name=schema_name,
            key_fields=key_fields,
            fields=fields,
            on_write_param=on_write_param,
            on_write_body=on_write_body,
            span=start.merge(end),
        )

    def parse_lesson_layer(self) -> LessonLayerDecl:
        """EBNF: lesson_layer ::= "lesson" IDENT [ ":" IDENT ] [ "key" "(" ident_list ")" ] "{" [ field_decl { "," field_decl } [ "," ] ] "}" [ "half_life" "(" expr ")" ] [ ";" ] ;"""
        start = self.expect_contextual("lesson").span
        layer_name = self.expect(TokenKind.IDENT).lexeme
        schema_name = layer_name
        if self.match(TokenKind.COLON) is not None:
            schema_name = self.expect(TokenKind.IDENT).lexeme
        key_fields: list[str] = []
        if self.at_contextual("key"):
            self.advance()
            self.expect(TokenKind.LPAREN)
            key_fields = self._parse_ident_list()
            self.expect(TokenKind.RPAREN)
        fields = self._parse_field_block()
        half_life: Expr | None = None
        if self.at_contextual("half_life"):
            self.advance()
            self.expect(TokenKind.LPAREN)
            half_life = self.parse_expr()
            self.expect(TokenKind.RPAREN)
        self.match(TokenKind.SEMI)
        end = self.tokens[self.pos - 1].span
        return LessonLayerDecl(
            name=layer_name,
            schema_name=schema_name,
            key_fields=key_fields,
            fields=fields,
            half_life=half_life,
            span=start.merge(end),
        )

    def parse_episode_layer(self) -> EpisodeLayerDecl:
        """EBNF: episode_layer ::= "episode" IDENT [ "(" expr ")" ] ";" ;"""
        start = self.expect_contextual("episode").span
        name = self.expect(TokenKind.IDENT).lexeme
        budget: Expr | None = None
        if self.match(TokenKind.LPAREN) is not None:
            budget = self.parse_expr()
            self.expect(TokenKind.RPAREN)
        end = self.expect(TokenKind.SEMI).span
        return EpisodeLayerDecl(name=name, budget=budget, span=start.merge(end))

    def parse_agent_decl(self) -> AgentDecl:
        """EBNF: agent_decl ::= "agent" IDENT [ "reads" "[" path_list "]" ] [ "writes" "[" path_list "]" ] [ "effects" "[" ident_list "]" ] ";" ;"""
        start = self.expect(TokenKind.KW_AGENT).span
        name = self.expect(TokenKind.IDENT).lexeme
        reads: list[PathRef] = []
        writes: list[PathRef] = []
        effects: list[str] = []
        if self.at_contextual("reads"):
            self.advance()
            reads = self._parse_bracketed_paths()
        if self.at_contextual("writes"):
            self.advance()
            writes = self._parse_bracketed_paths()
        if self.match(TokenKind.KW_EFFECTS) is not None:
            effects = self._parse_bracketed_idents()
        end = self.expect(TokenKind.SEMI).span
        return AgentDecl(
            name=name,
            reads=reads,
            writes=writes,
            effects=effects,
            span=start.merge(end),
        )

    def parse_tool_decl(self) -> ToolDecl:
        """EBNF: tool_decl ::= "tool" IDENT "(" [ param_list ] ")" [ "->" type_expr ] [ "caps" "[" path_list "]" ] ";" ;"""
        start = self.expect(TokenKind.KW_TOOL).span
        name = self.expect(TokenKind.IDENT).lexeme
        params = self._parse_param_list()
        ret: TypeExpr | None = None
        if self.match(TokenKind.ARROW) is not None:
            ret = self.parse_type_expr()
        caps: list[PathRef] = []
        if self.at_contextual("caps"):
            self.advance()
            caps = self._parse_bracketed_paths()
        end = self.expect(TokenKind.SEMI).span
        return ToolDecl(
            name=name,
            params=params,
            return_type=ret,
            caps=caps,
            span=start.merge(end),
        )

    def parse_declassify_decl(self) -> DeclassifyDecl:
        """EBNF: declassify_decl ::= "declassify" IDENT "(" [ param_list ] ")" "->" type_expr block ;"""
        start = self.expect(TokenKind.KW_DECLASSIFY).span
        name = self.expect(TokenKind.IDENT).lexeme
        params = self._parse_param_list()
        self.expect(TokenKind.ARROW, hint="declassify guards must declare a target return type and provenance")
        ret = self.parse_type_expr()
        body = self.parse_block()
        return DeclassifyDecl(
            name=name,
            params=params,
            return_type=ret,
            body=body,
            span=start.merge(body.span),
        )

    def parse_func_decl(self) -> FuncDecl:
        """EBNF: func_decl ::= "func" IDENT [ version_params ] "(" [ param_list ] ")" [ "->" type_expr ] [ "effects" "[" ident_list "]" ] block ;"""
        start = self.expect(TokenKind.KW_FUNC).span
        name = self.expect(TokenKind.IDENT).lexeme
        vparams = self._parse_version_params()
        params = self._parse_param_list()
        ret: TypeExpr | None = None
        if self.match(TokenKind.ARROW) is not None:
            ret = self.parse_type_expr()
        effects: list[str] = []
        if self.match(TokenKind.KW_EFFECTS) is not None:
            effects = self._parse_bracketed_idents()
        body = self.parse_block()
        return FuncDecl(
            name=name,
            version_params=vparams,
            params=params,
            return_type=ret,
            effects=effects,
            body=body,
            span=start.merge(body.span),
        )

    def parse_workflow_decl(self) -> WorkflowDecl:
        """EBNF: workflow_decl ::= "workflow" IDENT [ version_params ] "(" [ param_list ] ")" [ "->" type_expr ] [ "effects" "[" ident_list "]" ] block ;"""
        start = self.expect(TokenKind.KW_WORKFLOW).span
        name = self.expect(TokenKind.IDENT).lexeme
        vparams = self._parse_version_params()
        params = self._parse_param_list()
        ret: TypeExpr | None = None
        if self.match(TokenKind.ARROW) is not None:
            ret = self.parse_type_expr()
        effects: list[str] = []
        if self.match(TokenKind.KW_EFFECTS) is not None:
            effects = self._parse_bracketed_idents()
        body = self.parse_block()
        return WorkflowDecl(
            name=name,
            version_params=vparams,
            params=params,
            return_type=ret,
            effects=effects,
            body=body,
            span=start.merge(body.span),
        )

    def parse_const_decl(self) -> ConstDecl:
        """EBNF: const_decl ::= "const" IDENT [ ":" type_expr ] "=" expr ";" ;"""
        start = self.expect(TokenKind.KW_CONST).span
        name = self.expect(TokenKind.IDENT).lexeme
        ty: TypeExpr | None = None
        if self.match(TokenKind.COLON) is not None:
            ty = self.parse_type_expr()
        self.expect(TokenKind.ASSIGN)
        val = self.parse_expr()
        end = self.expect(TokenKind.SEMI).span
        return ConstDecl(name=name, type_expr=ty, value=val, span=start.merge(end))

    # ------------------------------------------------------------------
    # Types & Parameter Lists
    # ------------------------------------------------------------------

    def parse_type_expr(self) -> TypeExpr:
        """EBNF: type_expr ::= ( tuple_type | named_type ) [ "@" IDENT ] ;"""
        if self.at(TokenKind.LPAREN):
            start = self.advance().span
            elems: list[TypeExpr] = []
            while not self.at(TokenKind.RPAREN, TokenKind.EOF):
                elems.append(self.parse_type_expr())
                if self.match(TokenKind.COMMA) is None:
                    break
            end = self.expect(TokenKind.RPAREN).span
            prov: str | None = None
            if self.match(TokenKind.AT) is not None:
                p_tok = self.expect(TokenKind.IDENT)
                prov = p_tok.lexeme
                end = p_tok.span
            return TupleType(elements=elems, provenance=prov, span=start.merge(end))

        if self.current.kind in _PRIMITIVE_TYPE_KINDS or self.at(TokenKind.IDENT):
            tok = self.advance()
            type_args: list[TypeExpr] = []
            end = tok.span
            if self.match(TokenKind.LT) is not None:
                while not self.at(TokenKind.GT, TokenKind.EOF):
                    type_args.append(self.parse_type_expr())
                    if self.match(TokenKind.COMMA) is None:
                        break
                end = self.expect(TokenKind.GT).span
            prov = None
            if self.match(TokenKind.AT) is not None:
                p_tok = self.expect(TokenKind.IDENT)
                prov = p_tok.lexeme
                end = p_tok.span
            return NamedType(
                name=tok.lexeme,
                type_args=type_args,
                provenance=prov,
                span=tok.span.merge(end),
            )

        raise ParseError(
            f"expected type name, found {self.current.lexeme!r}",
            span=self.current.span,
            source=self.source,
            expected="type expression",
            actual=self.current.lexeme or self.current.kind.value,
        )

    def _parse_version_params(self) -> list[str]:
        if self.match(TokenKind.LT) is None:
            return []
        names = self._parse_ident_list()
        self.expect(TokenKind.GT)
        return names

    def _parse_param_list(self) -> list[ParamDecl]:
        self.expect(TokenKind.LPAREN)
        params: list[ParamDecl] = []
        while not self.at(TokenKind.RPAREN, TokenKind.EOF):
            name_tok = self.expect(TokenKind.IDENT)
            self.expect(TokenKind.COLON)
            ty = self.parse_type_expr()
            params.append(ParamDecl(name=name_tok.lexeme, type_expr=ty, span=name_tok.span.merge(ty.span)))
            if self.match(TokenKind.COMMA) is None:
                break
        self.expect(TokenKind.RPAREN)
        return params

    def _parse_ident_list(self) -> list[str]:
        items: list[str] = []
        if self.at(TokenKind.IDENT):
            items.append(self.advance().lexeme)
            while self.match(TokenKind.COMMA) is not None:
                if not self.at(TokenKind.IDENT):
                    break
                items.append(self.advance().lexeme)
        return items

    def _parse_bracketed_idents(self) -> list[str]:
        self.expect(TokenKind.LBRACKET)
        items = self._parse_ident_list()
        self.expect(TokenKind.RBRACKET)
        return items

    def _parse_path_ref(self) -> PathRef:
        first = self.expect(TokenKind.IDENT)
        parts = [first.lexeme]
        end = first.span
        while self.match(TokenKind.DOT) is not None:
            nxt = self.expect(TokenKind.IDENT)
            parts.append(nxt.lexeme)
            end = nxt.span
        return PathRef(parts=parts, span=first.span.merge(end))

    def _parse_bracketed_paths(self) -> list[PathRef]:
        self.expect(TokenKind.LBRACKET)
        paths: list[PathRef] = []
        while not self.at(TokenKind.RBRACKET, TokenKind.EOF):
            paths.append(self._parse_path_ref())
            if self.match(TokenKind.COMMA) is None:
                break
        self.expect(TokenKind.RBRACKET)
        return paths

    # ------------------------------------------------------------------
    # Blocks & Statements
    # ------------------------------------------------------------------

    def parse_block(self) -> Block:
        """EBNF: block ::= "{" { stmt } [ expr ] "}" ;"""
        start = self.expect(TokenKind.LBRACE).span
        stmts: list[Stmt] = []
        tail_expr: Expr | None = None
        while not self.at(TokenKind.RBRACE, TokenKind.EOF):
            if self._starts_keyword_stmt():
                stmts.append(self.parse_stmt())
                continue
            # Check assignment statement: IDENT "=" expr ";"
            if self.at(TokenKind.IDENT) and self.peek().kind == TokenKind.ASSIGN:
                stmts.append(self.parse_assign_stmt())
                continue
            expr = self.parse_expr()
            if self.match(TokenKind.SEMI) is not None:
                stmts.append(ExprStmt(expr=expr, span=expr.span))
            elif self.at(TokenKind.RBRACE):
                tail_expr = expr
                break
            else:
                raise ParseError(
                    f"expected ';' after expression, found {self.current.lexeme!r}",
                    span=self.current.span,
                    source=self.source,
                    expected="';' or '}'",
                    actual=self.current.lexeme or self.current.kind.value,
                    fix_hint="add a semicolon ';' at the end of the statement",
                )
        end = self.expect(TokenKind.RBRACE).span
        return Block(statements=stmts, tail_expr=tail_expr, span=start.merge(end))

    def _starts_keyword_stmt(self) -> bool:
        return self.current.kind in (
            TokenKind.KW_PRIVATE,
            TokenKind.KW_LET,
            TokenKind.KW_CONST,
            TokenKind.KW_USING,
            TokenKind.KW_IF,
            TokenKind.KW_FOR,
            TokenKind.KW_RETURN,
            TokenKind.KW_REQUIRES,
            TokenKind.KW_PRINT,
        )

    def parse_stmt(self) -> Stmt:
        """EBNF: stmt ::= let_stmt | const_stmt | assign_stmt | using_stmt | if_stmt | for_stmt | return_stmt | requires_stmt | print_stmt | expr ";" ;"""
        kind = self.current.kind
        if kind in (TokenKind.KW_PRIVATE, TokenKind.KW_LET):
            return self.parse_let_stmt()
        if kind == TokenKind.KW_CONST:
            return self.parse_const_stmt()
        if kind == TokenKind.KW_USING:
            return self.parse_using_stmt()
        if kind == TokenKind.KW_IF:
            return self.parse_if_stmt()
        if kind == TokenKind.KW_FOR:
            return self.parse_for_stmt()
        if kind == TokenKind.KW_RETURN:
            return self.parse_return_stmt()
        if kind == TokenKind.KW_REQUIRES:
            return self.parse_requires_stmt()
        if kind == TokenKind.KW_PRINT:
            return self.parse_print_stmt()
        if kind == TokenKind.IDENT and self.peek().kind == TokenKind.ASSIGN:
            return self.parse_assign_stmt()
        expr = self.parse_expr()
        end = self.expect(TokenKind.SEMI).span
        return ExprStmt(expr=expr, span=expr.span.merge(end))

    def parse_let_stmt(self) -> Stmt:
        """EBNF: let_stmt ::= [ "private" ] "let" ( "(" ident_list ")" | IDENT [ ":" type_expr ] ) "=" expr ";" ;"""
        start = self.current.span
        is_private = self.match(TokenKind.KW_PRIVATE) is not None
        self.expect(TokenKind.KW_LET)
        if self.match(TokenKind.LPAREN) is not None:
            if is_private:
                raise ParseError(
                    "'private' modifier cannot be used with tuple destructuring",
                    span=start,
                    source=self.source,
                )
            names = self._parse_ident_list()
            self.expect(TokenKind.RPAREN)
            self.expect(TokenKind.ASSIGN)
            val = self.parse_expr()
            end = self.expect(TokenKind.SEMI).span
            return TupleLetStmt(names=names, value=val, span=start.merge(end))

        name = self.expect(TokenKind.IDENT).lexeme
        ty: TypeExpr | None = None
        if self.match(TokenKind.COLON) is not None:
            ty = self.parse_type_expr()
        self.expect(TokenKind.ASSIGN)
        val = self.parse_expr()
        end = self.expect(TokenKind.SEMI).span
        return LetStmt(
            name=name,
            type_expr=ty,
            value=val,
            is_private=is_private,
            span=start.merge(end),
        )

    def parse_const_stmt(self) -> ConstStmt:
        """EBNF: const_stmt ::= "const" IDENT [ ":" type_expr ] "=" expr ";" ;"""
        start = self.expect(TokenKind.KW_CONST).span
        name = self.expect(TokenKind.IDENT).lexeme
        ty: TypeExpr | None = None
        if self.match(TokenKind.COLON) is not None:
            ty = self.parse_type_expr()
        self.expect(TokenKind.ASSIGN)
        val = self.parse_expr()
        end = self.expect(TokenKind.SEMI).span
        return ConstStmt(name=name, type_expr=ty, value=val, span=start.merge(end))

    def parse_assign_stmt(self) -> AssignStmt:
        """EBNF: assign_stmt ::= IDENT "=" expr ";" ;"""
        target_tok = self.expect(TokenKind.IDENT)
        self.expect(TokenKind.ASSIGN)
        val = self.parse_expr()
        end = self.expect(TokenKind.SEMI).span
        return AssignStmt(target=target_tok.lexeme, value=val, span=target_tok.span.merge(end))

    def parse_using_stmt(self) -> UsingStmt:
        """EBNF: using_stmt ::= "using" IDENT "=" expr block ;"""
        start = self.expect(TokenKind.KW_USING).span
        name = self.expect(TokenKind.IDENT).lexeme
        self.expect(TokenKind.ASSIGN)
        resource = self.parse_expr(allow_struct_lit=False)
        body = self.parse_block()
        return UsingStmt(name=name, resource=resource, body=body, span=start.merge(body.span))

    def parse_if_stmt(self) -> IfStmt:
        """EBNF: if_stmt ::= "if" expr block [ "else" ( if_stmt | block ) ] ;"""
        start = self.expect(TokenKind.KW_IF).span
        cond = self.parse_expr(allow_struct_lit=False)
        then_block = self.parse_block()
        else_branch: IfStmt | Block | None = None
        end = then_block.span
        if self.match(TokenKind.KW_ELSE) is not None:
            if self.at(TokenKind.KW_IF):
                else_branch = self.parse_if_stmt()
                end = else_branch.span
            else:
                else_branch = self.parse_block()
                end = else_branch.span
        return IfStmt(
            condition=cond,
            then_block=then_block,
            else_branch=else_branch,
            span=start.merge(end),
        )

    def parse_for_stmt(self) -> ForStmt:
        """EBNF: for_stmt ::= "for" IDENT "in" expr block ;"""
        start = self.expect(TokenKind.KW_FOR).span
        var_name = self.expect(TokenKind.IDENT).lexeme
        self.expect(TokenKind.KW_IN)
        iterable = self.parse_expr(allow_struct_lit=False)
        body = self.parse_block()
        return ForStmt(var_name=var_name, iterable=iterable, body=body, span=start.merge(body.span))

    def parse_return_stmt(self) -> ReturnStmt:
        """EBNF: return_stmt ::= "return" [ expr ] ";" ;"""
        start = self.expect(TokenKind.KW_RETURN).span
        val: Expr | None = None
        if not self.at(TokenKind.SEMI):
            val = self.parse_expr()
        end = self.expect(TokenKind.SEMI).span
        return ReturnStmt(value=val, span=start.merge(end))

    def parse_requires_stmt(self) -> RequiresStmt:
        """EBNF: requires_stmt ::= "requires" expr [ "," expr ] ";" ;"""
        start = self.expect(TokenKind.KW_REQUIRES).span
        cond = self.parse_expr()
        msg: Expr | None = None
        if self.match(TokenKind.COMMA) is not None:
            msg = self.parse_expr()
        end = self.expect(TokenKind.SEMI).span
        return RequiresStmt(condition=cond, message=msg, span=start.merge(end))

    def parse_print_stmt(self) -> PrintStmt:
        """EBNF: print_stmt ::= "print" "(" [ arg_list ] ")" ";" ;"""
        start = self.expect(TokenKind.KW_PRINT).span
        args = self._parse_arg_list()
        end = self.expect(TokenKind.SEMI).span
        return PrintStmt(args=args, span=start.merge(end))

    # ------------------------------------------------------------------
    # Expressions (Precedence Climbing)
    # ------------------------------------------------------------------

    def parse_expr(self, *, allow_struct_lit: bool = True) -> Expr:
        """EBNF: expr ::= logic_or ;"""
        return self.parse_logic_or(allow_struct_lit=allow_struct_lit)

    def parse_logic_or(self, *, allow_struct_lit: bool = True) -> Expr:
        """EBNF: logic_or ::= logic_and { "||" logic_and } ;"""
        left = self.parse_logic_and(allow_struct_lit=allow_struct_lit)
        while self.match(TokenKind.OR) is not None:
            right = self.parse_logic_and(allow_struct_lit=allow_struct_lit)
            left = BinaryExpr(op="||", left=left, right=right, span=left.span.merge(right.span))
        return left

    def parse_logic_and(self, *, allow_struct_lit: bool = True) -> Expr:
        """EBNF: logic_and ::= equality { "&&" equality } ;"""
        left = self.parse_equality(allow_struct_lit=allow_struct_lit)
        while self.match(TokenKind.AND) is not None:
            right = self.parse_equality(allow_struct_lit=allow_struct_lit)
            left = BinaryExpr(op="&&", left=left, right=right, span=left.span.merge(right.span))
        return left

    def parse_equality(self, *, allow_struct_lit: bool = True) -> Expr:
        """EBNF: equality ::= comparison { ( "==" | "!=" ) comparison } ;"""
        left = self.parse_comparison(allow_struct_lit=allow_struct_lit)
        while self.at(TokenKind.EQ, TokenKind.NEQ):
            op = self.advance().lexeme
            right = self.parse_comparison(allow_struct_lit=allow_struct_lit)
            left = BinaryExpr(op=op, left=left, right=right, span=left.span.merge(right.span))
        return left

    def parse_comparison(self, *, allow_struct_lit: bool = True) -> Expr:
        """EBNF: comparison ::= term { ( "<" | "<=" | ">" | ">=" ) term } ;"""
        left = self.parse_term(allow_struct_lit=allow_struct_lit)
        while self.at(TokenKind.LT, TokenKind.LTE, TokenKind.GT, TokenKind.GTE):
            op = self.advance().lexeme
            right = self.parse_term(allow_struct_lit=allow_struct_lit)
            left = BinaryExpr(op=op, left=left, right=right, span=left.span.merge(right.span))
        return left

    def parse_term(self, *, allow_struct_lit: bool = True) -> Expr:
        """EBNF: term ::= factor { ( "+" | "-" ) factor } ;"""
        left = self.parse_factor(allow_struct_lit=allow_struct_lit)
        while self.at(TokenKind.PLUS, TokenKind.MINUS):
            op = self.advance().lexeme
            right = self.parse_factor(allow_struct_lit=allow_struct_lit)
            left = BinaryExpr(op=op, left=left, right=right, span=left.span.merge(right.span))
        return left

    def parse_factor(self, *, allow_struct_lit: bool = True) -> Expr:
        """EBNF: factor ::= unary { ( "*" | "/" ) unary } ;"""
        left = self.parse_unary(allow_struct_lit=allow_struct_lit)
        while self.at(TokenKind.STAR, TokenKind.SLASH):
            op = self.advance().lexeme
            right = self.parse_unary(allow_struct_lit=allow_struct_lit)
            left = BinaryExpr(op=op, left=left, right=right, span=left.span.merge(right.span))
        return left

    def parse_unary(self, *, allow_struct_lit: bool = True) -> Expr:
        """EBNF: unary ::= ( "!" | "-" ) unary | provenance_expr ;"""
        if self.at(TokenKind.BANG, TokenKind.MINUS):
            op_tok = self.advance()
            operand = self.parse_unary(allow_struct_lit=allow_struct_lit)
            return UnaryExpr(op=op_tok.lexeme, operand=operand, span=op_tok.span.merge(operand.span))
        return self.parse_provenance_expr(allow_struct_lit=allow_struct_lit)

    def parse_provenance_expr(self, *, allow_struct_lit: bool = True) -> Expr:
        """EBNF: provenance_expr ::= postfix [ "@" IDENT ] ;"""
        expr = self.parse_postfix(allow_struct_lit=allow_struct_lit)
        if self.match(TokenKind.AT) is not None:
            label_tok = self.expect(TokenKind.IDENT)
            return ProvenanceTagExpr(
                expr=expr,
                label=label_tok.lexeme,
                span=expr.span.merge(label_tok.span),
            )
        return expr

    def parse_postfix(self, *, allow_struct_lit: bool = True) -> Expr:
        """EBNF: postfix ::= primary { "." IDENT | ".@" IDENT | "(" [ arg_list ] ")" | "[" expr "]" } ;"""
        expr = self.parse_primary(allow_struct_lit=allow_struct_lit)
        while True:
            if self.match(TokenKind.DOT) is not None:
                field_tok = self.expect(TokenKind.IDENT)
                expr = FieldAccessExpr(obj=expr, field=field_tok.lexeme, span=expr.span.merge(field_tok.span))
            elif self.match(TokenKind.DOT_AT) is not None:
                meta_tok = self.expect(TokenKind.IDENT)
                expr = MetaAccessExpr(obj=expr, field=meta_tok.lexeme, span=expr.span.merge(meta_tok.span))
            elif self.at(TokenKind.LPAREN):
                args = self._parse_arg_list()
                end = self.tokens[self.pos - 1].span
                expr = CallExpr(callee=expr, args=args, span=expr.span.merge(end))
            elif self.match(TokenKind.LBRACKET) is not None:
                idx = self.parse_expr()
                end = self.expect(TokenKind.RBRACKET).span
                expr = IndexExpr(obj=expr, index=idx, span=expr.span.merge(end))
            else:
                break
        return expr

    def parse_primary(self, *, allow_struct_lit: bool = True) -> Expr:
        """EBNF: primary ::= INT | FLOAT | STRING | "true" | "false" | view_expr | compact_expr | perform_expr | sandbox_expr | tenant_expr | parallel_expr | assert_expr | supersede_expr | retract_expr | struct_lit | IDENT | list_lit | "(" expr_or_tuple ")" ;"""
        tok = self.current
        if tok.kind == TokenKind.INT:
            self.advance()
            return IntLit(value=tok.value, span=tok.span)
        if tok.kind == TokenKind.FLOAT:
            self.advance()
            return FloatLit(value=tok.value, span=tok.span)
        if tok.kind == TokenKind.STRING:
            self.advance()
            return StringLit(value=tok.value, span=tok.span)
        if tok.kind in (TokenKind.KW_TRUE, TokenKind.KW_FALSE):
            self.advance()
            return BoolLit(value=bool(tok.value), span=tok.span)
        if tok.kind == TokenKind.KW_VIEW:
            return self.parse_view_expr()
        if tok.kind == TokenKind.KW_COMPACT:
            return self.parse_compact_expr()
        if tok.kind == TokenKind.KW_PERFORM:
            return self.parse_perform_expr()
        if tok.kind == TokenKind.KW_SANDBOX:
            return self.parse_sandbox_expr()
        if tok.kind == TokenKind.KW_TENANT:
            return self.parse_tenant_expr()
        if tok.kind == TokenKind.KW_PARALLEL:
            return self.parse_parallel_expr()
        if tok.kind == TokenKind.KW_ASSERT:
            return self.parse_assert_expr()
        if tok.kind == TokenKind.KW_SUPERSEDE:
            return self.parse_supersede_expr()
        if tok.kind == TokenKind.KW_RETRACT:
            return self.parse_retract_expr()
        if tok.kind == TokenKind.LBRACKET:
            return self.parse_list_lit()
        if tok.kind == TokenKind.LPAREN:
            return self._parse_paren_or_tuple()
        if tok.kind == TokenKind.IDENT:
            if allow_struct_lit and self.peek().kind == TokenKind.LBRACE:
                return self.parse_struct_lit()
            self.advance()
            return IdentExpr(name=tok.lexeme, span=tok.span)

        raise ParseError(
            f"expected expression, found {tok.kind.value} ({tok.lexeme!r})",
            span=tok.span,
            source=self.source,
            expected="expression",
            actual=tok.lexeme or tok.kind.value,
        )

    def parse_struct_lit(self) -> StructLit:
        """EBNF: struct_lit ::= IDENT "{" [ IDENT ":" expr { "," IDENT ":" expr } [ "," ] ] "}" ;"""
        name_tok = self.expect(TokenKind.IDENT)
        self.expect(TokenKind.LBRACE)
        fields: list[StructLitField] = []
        while not self.at(TokenKind.RBRACE, TokenKind.EOF):
            f_tok = self.expect(TokenKind.IDENT)
            self.expect(TokenKind.COLON)
            val = self.parse_expr()
            fields.append(StructLitField(name=f_tok.lexeme, value=val, span=f_tok.span.merge(val.span)))
            if self.match(TokenKind.COMMA) is None:
                break
        end = self.expect(TokenKind.RBRACE).span
        return StructLit(type_name=name_tok.lexeme, fields=fields, span=name_tok.span.merge(end))

    def parse_list_lit(self) -> ListLit:
        """EBNF: list_lit ::= "[" [ expr { "," expr } [ "," ] ] "]" ;"""
        start = self.expect(TokenKind.LBRACKET).span
        elems: list[Expr] = []
        while not self.at(TokenKind.RBRACKET, TokenKind.EOF):
            elems.append(self.parse_expr())
            if self.match(TokenKind.COMMA) is None:
                break
        end = self.expect(TokenKind.RBRACKET).span
        return ListLit(elements=elems, span=start.merge(end))

    def _parse_paren_or_tuple(self) -> Expr:
        start = self.expect(TokenKind.LPAREN).span
        if self.at(TokenKind.RPAREN):
            end = self.advance().span
            return TupleLit(elements=[], span=start.merge(end))
        first = self.parse_expr()
        if self.match(TokenKind.COMMA) is not None:
            elems = [first]
            while not self.at(TokenKind.RPAREN, TokenKind.EOF):
                elems.append(self.parse_expr())
                if self.match(TokenKind.COMMA) is None:
                    break
            end = self.expect(TokenKind.RPAREN).span
            return TupleLit(elements=elems, span=start.merge(end))
        self.expect(TokenKind.RPAREN)
        return first

    def parse_view_expr(self) -> ViewExpr:
        """EBNF: view_expr ::= "view" "{" [ view_clause { "," view_clause } [ "," ] ] "}" ;"""
        start = self.expect(TokenKind.KW_VIEW).span
        self.expect(TokenKind.LBRACE)
        clauses: list[ViewClause] = []
        while not self.at(TokenKind.RBRACE, TokenKind.EOF):
            clauses.append(self.parse_view_clause())
            if self.match(TokenKind.COMMA) is None:
                break
        end = self.expect(TokenKind.RBRACE).span
        return ViewExpr(clauses=clauses, span=start.merge(end))

    def parse_view_clause(self) -> ViewClause:
        """EBNF: view_clause ::= ( IDENT | "tenant" ) ":" expr ;"""
        if self.at(TokenKind.IDENT, TokenKind.KW_TENANT):
            key_tok = self.advance()
        else:
            raise ParseError(
                f"expected view clause name (must, recall, facts, tenant, strip, budget), found {self.current.lexeme!r}",
                span=self.current.span,
                source=self.source,
            )
        self.expect(TokenKind.COLON)
        val = self.parse_expr()
        return ViewClause(name=key_tok.lexeme, value=val, span=key_tok.span.merge(val.span))

    def parse_compact_expr(self) -> CompactExpr:
        """EBNF: compact_expr ::= "compact" "(" expr ")" [ "preserving" "[" [ expr { "," expr } [ "," ] ] "]" ] ;"""
        start = self.expect(TokenKind.KW_COMPACT).span
        self.expect(TokenKind.LPAREN)
        src_expr = self.parse_expr()
        end = self.expect(TokenKind.RPAREN).span
        preserving: list[Expr] = []
        if self.match(TokenKind.KW_PRESERVING) is not None:
            self.expect(TokenKind.LBRACKET)
            while not self.at(TokenKind.RBRACKET, TokenKind.EOF):
                preserving.append(self.parse_expr())
                if self.match(TokenKind.COMMA) is None:
                    break
            end = self.expect(TokenKind.RBRACKET).span
        return CompactExpr(source=src_expr, preserving=preserving, span=start.merge(end))

    def parse_perform_expr(self) -> PerformExpr:
        """EBNF: perform_expr ::= "perform" IDENT "(" [ arg_list ] ")" ;"""
        start = self.expect(TokenKind.KW_PERFORM).span
        effect = self.expect(TokenKind.IDENT).lexeme
        args = self._parse_arg_list()
        end = self.tokens[self.pos - 1].span
        return PerformExpr(effect=effect, args=args, span=start.merge(end))

    def parse_sandbox_expr(self) -> SandboxExpr:
        """EBNF: sandbox_expr ::= "sandbox" "(" [ arg_list ] ")" ;"""
        start = self.expect(TokenKind.KW_SANDBOX).span
        args = self._parse_arg_list()
        end = self.tokens[self.pos - 1].span
        return SandboxExpr(args=args, span=start.merge(end))

    def parse_tenant_expr(self) -> TenantExpr:
        """EBNF: tenant_expr ::= "tenant" "(" expr ")" ;"""
        start = self.expect(TokenKind.KW_TENANT).span
        self.expect(TokenKind.LPAREN)
        principal = self.parse_expr()
        end = self.expect(TokenKind.RPAREN).span
        return TenantExpr(principal=principal, span=start.merge(end))

    def parse_assert_expr(self) -> AssertExpr:
        """EBNF: assert_expr ::= "assert" "(" [ arg_list ] ")" ;"""
        start = self.expect(TokenKind.KW_ASSERT).span
        args = self._parse_arg_list()
        end = self.tokens[self.pos - 1].span
        return AssertExpr(args=args, span=start.merge(end))

    def parse_supersede_expr(self) -> SupersedeExpr:
        """EBNF: supersede_expr ::= "supersede" "(" [ arg_list ] ")" ;"""
        start = self.expect(TokenKind.KW_SUPERSEDE).span
        args = self._parse_arg_list()
        end = self.tokens[self.pos - 1].span
        return SupersedeExpr(args=args, span=start.merge(end))

    def parse_retract_expr(self) -> RetractExpr:
        """EBNF: retract_expr ::= "retract" "(" [ arg_list ] ")" ;"""
        start = self.expect(TokenKind.KW_RETRACT).span
        args = self._parse_arg_list()
        end = self.tokens[self.pos - 1].span
        return RetractExpr(args=args, span=start.merge(end))

    def parse_parallel_expr(self) -> ParallelExpr:
        """EBNF: parallel_expr ::= "parallel" "{" [ parallel_branch { "," parallel_branch } [ "," ] ] "}" ;"""
        start = self.expect(TokenKind.KW_PARALLEL).span
        self.expect(TokenKind.LBRACE)
        branches: list[ParallelBranch] = []
        while not self.at(TokenKind.RBRACE, TokenKind.EOF):
            branches.append(self.parse_parallel_branch())
            if self.match(TokenKind.COMMA) is None:
                break
        end = self.expect(TokenKind.RBRACE).span
        return ParallelExpr(branches=branches, span=start.merge(end))

    def parse_parallel_branch(self) -> ParallelBranch:
        """EBNF: parallel_branch ::= IDENT ":" ( block | using_stmt | expr ) ;"""
        name_tok = self.expect(TokenKind.IDENT)
        self.expect(TokenKind.COLON)
        if self.at(TokenKind.LBRACE):
            body = self.parse_block()
        elif self.at(TokenKind.KW_USING):
            u = self.parse_using_stmt()
            body = Block(statements=[u], tail_expr=None, span=u.span)
        else:
            e = self.parse_expr()
            body = Block(statements=[], tail_expr=e, span=e.span)
        return ParallelBranch(name=name_tok.lexeme, body=body, span=name_tok.span.merge(body.span))

    def _parse_arg_list(self) -> list[Arg]:
        self.expect(TokenKind.LPAREN)
        args: list[Arg] = []
        while not self.at(TokenKind.RPAREN, TokenKind.EOF):
            if self.at(TokenKind.IDENT, TokenKind.KW_TENANT) and self.peek().kind == TokenKind.ASSIGN:
                k_tok = self.advance()
                self.advance()  # =
                val = self.parse_expr()
                args.append(Arg(name=k_tok.lexeme, value=val, span=k_tok.span.merge(val.span)))
            else:
                val = self.parse_expr()
                args.append(Arg(name=None, value=val, span=val.span))
            if self.match(TokenKind.COMMA) is None:
                break
        self.expect(TokenKind.RPAREN)
        return args


def parse_source(source: str, filename: str = "<input>") -> Program:
    """Lex and parse Mnemo source code into a Program AST."""
    tokens = tokenize(source, filename=filename)
    return Parser(tokens, source=source).parse_program()


def grammar() -> str:
    """Export the complete Mnemo EBNF grammar extracted from Parser docstrings."""
    ordered_rules: list[str] = []
    for member in Parser.__dict__.values():
        if callable(member):
            doc = inspect.getdoc(member) or ""
            for line in doc.splitlines():
                stripped = line.strip()
                if stripped.startswith("EBNF:"):
                    ordered_rules.append(stripped[len("EBNF:") :].strip())
    # Include helper meta-productions referenced by top-level rules
    ordered_rules.extend(
        [
            'region_mod ::= "global" | "shared" | "tenant" | "private" ;',
            'named_type ::= ( "int" | "float" | "bool" | "string" | IDENT ) [ "<" type_expr { "," type_expr } ">" ] ;',
            'tuple_type ::= "(" [ type_expr { "," type_expr } [ "," ] ] ")" ;',
            'version_params ::= "<" ident_list ">" ;',
            'param_list ::= IDENT ":" type_expr { "," IDENT ":" type_expr } ;',
            'ident_list ::= IDENT { "," IDENT } ;',
            'path_ref ::= IDENT { "." IDENT } ;',
            'path_list ::= path_ref { "," path_ref } ;',
            'arg ::= [ ( IDENT | "tenant" ) "=" ] expr ;',
            'arg_list ::= arg { "," arg } ;',
            'expr_or_tuple ::= [ expr [ "," [ expr { "," expr } [ "," ] ] ] ] ;',
        ]
    )
    return "\n".join(ordered_rules)
