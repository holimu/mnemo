"""AST node definitions and JSON serialization helpers for Mnemo."""

from __future__ import annotations

from dataclasses import dataclass, fields, is_dataclass
from typing import Any

from core.errors import Span


def ast_to_dict(obj: Any) -> Any:
    """Recursively convert AST dataclasses into JSON-serializable dicts."""
    if isinstance(obj, Span):
        return obj.to_dict()
    if is_dataclass(obj):
        result: dict[str, Any] = {"node": type(obj).__name__}
        for f in fields(obj):
            val = getattr(obj, f.name)
            result[f.name] = ast_to_dict(val)
        return result
    if isinstance(obj, list):
        return [ast_to_dict(item) for item in obj]
    if isinstance(obj, tuple):
        return [ast_to_dict(item) for item in obj]
    if isinstance(obj, dict):
        return {k: ast_to_dict(v) for k, v in obj.items()}
    return obj


# ---------------------------------------------------------------------------
# Type Expressions
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TypeExpr:
    span: Span


@dataclass(frozen=True)
class NamedType(TypeExpr):
    name: str
    type_args: list[TypeExpr]
    provenance: str | None = None


@dataclass(frozen=True)
class TupleType(TypeExpr):
    elements: list[TypeExpr]
    provenance: str | None = None


# ---------------------------------------------------------------------------
# Program & Top-Level Declarations
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Program:
    declarations: list[TopDecl]
    span: Span


@dataclass(frozen=True)
class TopDecl:
    span: Span


@dataclass(frozen=True)
class LatticeChain:
    levels: list[str]
    span: Span


@dataclass(frozen=True)
class LatticeDecl(TopDecl):
    name: str
    chains: list[LatticeChain]


@dataclass(frozen=True)
class FieldDecl:
    name: str
    type_expr: TypeExpr
    span: Span


@dataclass(frozen=True)
class StructDecl(TopDecl):
    name: str
    fields: list[FieldDecl]


@dataclass(frozen=True)
class LayerDecl:
    span: Span


@dataclass(frozen=True)
class RuleLayerDecl(LayerDecl):
    name: str
    pinned: bool
    initial_items: list[Expr]


@dataclass(frozen=True)
class FactLayerDecl(LayerDecl):
    name: str
    schema_name: str
    key_fields: list[str]
    fields: list[FieldDecl]
    on_write_param: str | None
    on_write_body: Block | None


@dataclass(frozen=True)
class LessonLayerDecl(LayerDecl):
    name: str
    schema_name: str
    key_fields: list[str]
    fields: list[FieldDecl]
    half_life: Expr | None


@dataclass(frozen=True)
class EpisodeLayerDecl(LayerDecl):
    name: str
    budget: Expr | None


@dataclass(frozen=True)
class MemoryDecl(TopDecl):
    name: str
    region: str  # "global" | "shared" | "tenant" | "private"
    layers: list[LayerDecl]


@dataclass(frozen=True)
class PathRef:
    parts: list[str]
    span: Span

    @property
    def dotted(self) -> str:
        return ".".join(self.parts)


@dataclass(frozen=True)
class AgentDecl(TopDecl):
    name: str
    reads: list[PathRef]
    writes: list[PathRef]
    effects: list[str]


@dataclass(frozen=True)
class ParamDecl:
    name: str
    type_expr: TypeExpr
    span: Span


@dataclass(frozen=True)
class ToolDecl(TopDecl):
    name: str
    params: list[ParamDecl]
    return_type: TypeExpr | None
    caps: list[PathRef]


@dataclass(frozen=True)
class DeclassifyDecl(TopDecl):
    name: str
    params: list[ParamDecl]
    return_type: TypeExpr
    body: Block


@dataclass(frozen=True)
class FuncDecl(TopDecl):
    name: str
    version_params: list[str]
    params: list[ParamDecl]
    return_type: TypeExpr | None
    effects: list[str]
    body: Block


@dataclass(frozen=True)
class WorkflowDecl(TopDecl):
    name: str
    version_params: list[str]
    params: list[ParamDecl]
    return_type: TypeExpr | None
    effects: list[str]
    body: Block


@dataclass(frozen=True)
class ConstDecl(TopDecl):
    name: str
    type_expr: TypeExpr | None
    value: Expr


# ---------------------------------------------------------------------------
# Statements & Blocks
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Stmt:
    span: Span


@dataclass(frozen=True)
class Block:
    statements: list[Stmt]
    tail_expr: Expr | None
    span: Span


@dataclass(frozen=True)
class LetStmt(Stmt):
    name: str
    type_expr: TypeExpr | None
    value: Expr
    is_private: bool = False


@dataclass(frozen=True)
class TupleLetStmt(Stmt):
    names: list[str]
    value: Expr


@dataclass(frozen=True)
class ConstStmt(Stmt):
    name: str
    type_expr: TypeExpr | None
    value: Expr


@dataclass(frozen=True)
class AssignStmt(Stmt):
    target: str
    value: Expr


@dataclass(frozen=True)
class UsingStmt(Stmt):
    name: str
    resource: Expr
    body: Block


@dataclass(frozen=True)
class IfStmt(Stmt):
    condition: Expr
    then_block: Block
    else_branch: IfStmt | Block | None


@dataclass(frozen=True)
class ForStmt(Stmt):
    var_name: str
    iterable: Expr
    body: Block


@dataclass(frozen=True)
class ReturnStmt(Stmt):
    value: Expr | None


@dataclass(frozen=True)
class RequiresStmt(Stmt):
    condition: Expr
    message: Expr | None


@dataclass(frozen=True)
class PrintStmt(Stmt):
    args: list[Arg]


@dataclass(frozen=True)
class ExprStmt(Stmt):
    expr: Expr


# ---------------------------------------------------------------------------
# Expressions
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Arg:
    name: str | None
    value: Expr
    span: Span


@dataclass(frozen=True)
class Expr:
    span: Span


@dataclass(frozen=True)
class IntLit(Expr):
    value: int


@dataclass(frozen=True)
class FloatLit(Expr):
    value: float


@dataclass(frozen=True)
class StringLit(Expr):
    value: str


@dataclass(frozen=True)
class BoolLit(Expr):
    value: bool


@dataclass(frozen=True)
class IdentExpr(Expr):
    name: str


@dataclass(frozen=True)
class ListLit(Expr):
    elements: list[Expr]


@dataclass(frozen=True)
class TupleLit(Expr):
    elements: list[Expr]


@dataclass(frozen=True)
class StructLitField:
    name: str
    value: Expr
    span: Span


@dataclass(frozen=True)
class StructLit(Expr):
    type_name: str
    fields: list[StructLitField]


@dataclass(frozen=True)
class UnaryExpr(Expr):
    op: str
    operand: Expr


@dataclass(frozen=True)
class BinaryExpr(Expr):
    op: str
    left: Expr
    right: Expr


@dataclass(frozen=True)
class ProvenanceTagExpr(Expr):
    expr: Expr
    label: str


@dataclass(frozen=True)
class FieldAccessExpr(Expr):
    obj: Expr
    field: str


@dataclass(frozen=True)
class MetaAccessExpr(Expr):
    obj: Expr
    field: str


@dataclass(frozen=True)
class IndexExpr(Expr):
    obj: Expr
    index: Expr


@dataclass(frozen=True)
class CallExpr(Expr):
    callee: Expr
    args: list[Arg]


@dataclass(frozen=True)
class ViewClause:
    name: str  # must | recall | facts | tenant | strip | budget
    value: Expr
    span: Span


@dataclass(frozen=True)
class ViewExpr(Expr):
    clauses: list[ViewClause]


@dataclass(frozen=True)
class CompactExpr(Expr):
    source: Expr
    preserving: list[Expr]


@dataclass(frozen=True)
class PerformExpr(Expr):
    effect: str
    args: list[Arg]


@dataclass(frozen=True)
class SandboxExpr(Expr):
    args: list[Arg]


@dataclass(frozen=True)
class TenantExpr(Expr):
    principal: Expr


@dataclass(frozen=True)
class AssertExpr(Expr):
    args: list[Arg]


@dataclass(frozen=True)
class SupersedeExpr(Expr):
    args: list[Arg]


@dataclass(frozen=True)
class RetractExpr(Expr):
    args: list[Arg]


@dataclass(frozen=True)
class ParallelBranch:
    name: str
    body: Block
    span: Span


@dataclass(frozen=True)
class ParallelExpr(Expr):
    branches: list[ParallelBranch]
