"""Static type, memory schema, region isolation, IFC, resource, version, and effect checker."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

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
    FloatLit,
    ForStmt,
    FuncDecl,
    IdentExpr,
    IfStmt,
    IndexExpr,
    IntLit,
    LatticeDecl,
    LessonLayerDecl,
    LetStmt,
    ListLit,
    MemoryDecl,
    MetaAccessExpr,
    NamedType,
    ParallelExpr,
    ParamDecl,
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
    SupersedeExpr,
    TenantExpr,
    ToolDecl,
    TupleLetStmt,
    TupleLit,
    TupleType,
    TypeExpr,
    UnaryExpr,
    UsingStmt,
    ViewExpr,
    WorkflowDecl,
)
from core.errors import (
    AffineResourceError,
    CapabilityError,
    CompactionSafetyError,
    MemoryAccessError,
    MemorySchemaError,
    PurityError,
    RegionIsolationError,
    ResourceEscapeError,
    Span,
    TypeCheckError,
    UnhandledEffectError,
    VersionMismatchError,
)
from core.lattice import SecurityLattice
from core.parser import parse_source


# ---------------------------------------------------------------------------
# Internal Type Representation
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class MnType:
    name: str
    args: tuple[MnType, ...] = ()

    def __str__(self) -> str:
        if self.name == "Tuple":
            return "(" + ", ".join(str(a) for a in self.args) + ")"
        if self.args:
            return f"{self.name}<{', '.join(str(a) for a in self.args)}>"
        return self.name


T_INT = MnType("int")
T_FLOAT = MnType("float")
T_BOOL = MnType("bool")
T_STRING = MnType("string")
T_VOID = MnType("void")
T_ANY = MnType("any")
T_BUDGET = MnType("Budget")
T_PRINCIPAL = MnType("Principal")
T_VIEW = MnType("View")
T_DIFF = MnType("Diff")
T_PROVENANCE = MnType("Provenance")
T_PENDING = MnType("Pending")


def T_LIST(elem: MnType) -> MnType:
    return MnType("List", (elem,))


def T_TUPLE(*elems: MnType) -> MnType:
    return MnType("Tuple", elems)


def T_SNAPSHOT(ver: str) -> MnType:
    return MnType("Snapshot", (MnType(ver),))


def T_PINNED(ver: str) -> MnType:
    return MnType("Pinned", (MnType(ver),))


def T_WITNESS(v: str, r: str) -> MnType:
    return MnType("Witness", (MnType(v), MnType(r)))


def T_REF(schema: str) -> MnType:
    return MnType("Ref", (MnType(schema),))


def T_SANDBOX() -> MnType:
    return MnType("Sandbox")


@dataclass
class TypedVal:
    ty: MnType
    prov: str
    is_scoped: bool = False
    scoped_kind: str | None = None  # "sandbox" | "carved_budget"
    caps: frozenset[str] = frozenset()
    pinned_layer: str | None = None
    pinned_version: str | None = None
    read_layers: frozenset[str] = frozenset()
    layer_path: str | None = None
    memory_name: str | None = None
    agent_name: str | None = None
    var_name: str | None = None


@dataclass
class VarBinding:
    name: str
    val: TypedVal
    span: Span
    is_const: bool = False
    is_private: bool = False
    owner_region: str = "root"
    consumed: bool = False
    consumed_span: Span | None = None
    frozen_by: str | None = None  # non-None while borrowed via `using sub = carve(b, ...)`


@dataclass
class SchemaInfo:
    name: str
    fields: dict[str, MnType]
    key_fields: list[str]
    span: Span


@dataclass
class LayerInfo:
    memory_name: str
    name: str
    kind: str  # "rule" | "fact" | "lesson" | "episode"
    region: str  # "global" | "shared" | "tenant" | "private"
    pinned: bool = False
    schema_name: str | None = None
    on_write_max_prov: str | None = None
    on_write_param: str | None = None
    on_write_body: Block | None = None
    span: Span | None = None

    @property
    def full_path(self) -> str:
        return f"{self.memory_name}.{self.name}"


@dataclass
class MemoryInfo:
    name: str
    region: str
    layers: dict[str, LayerInfo]
    span: Span


@dataclass
class AgentInfo:
    name: str
    reads: frozenset[str]
    writes: frozenset[str]
    effects: frozenset[str]
    span: Span


@dataclass
class ToolInfo:
    name: str
    params: list[tuple[str, MnType, str | None]]
    return_type: MnType
    caps: frozenset[str]
    span: Span


@dataclass
class CallableInfo:
    name: str
    kind: str  # "func" | "workflow" | "declassify"
    version_params: list[str]
    params: list[tuple[str, MnType, str | None]]
    return_type: MnType
    return_prov: str | None
    effects: frozenset[str]
    span: Span


@dataclass
class CheckResult:
    lattice: SecurityLattice
    memories: dict[str, MemoryInfo]
    schemas: dict[str, SchemaInfo]
    agents: dict[str, AgentInfo]
    tools: dict[str, ToolInfo]
    callables: dict[str, CallableInfo]
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": True,
            "lattice": self.lattice.name,
            "levels": list(self.lattice.nodes),
            "memories": sorted(self.memories.keys()),
            "agents": sorted(self.agents.keys()),
            "tools": sorted(self.tools.keys()),
            "functions": sorted(k for k, v in self.callables.items() if v.kind == "func"),
            "workflows": sorted(k for k, v in self.callables.items() if v.kind == "workflow"),
            "declassifiers": sorted(k for k, v in self.callables.items() if v.kind == "declassify"),
            "warnings": list(self.warnings),
        }


# ---------------------------------------------------------------------------
# TypeChecker Implementation
# ---------------------------------------------------------------------------


class TypeChecker:
    """Static analyzer enforcing Mnemo's type, memory, safety, resource, and effect rules."""

    def __init__(self, program: Program, *, source: str = "") -> None:
        self.program = program
        self.source = source
        self.lattice: SecurityLattice = SecurityLattice.default()
        self.schemas: dict[str, SchemaInfo] = {}
        self.memories: dict[str, MemoryInfo] = {}
        self.agents: dict[str, AgentInfo] = {}
        self.tools: dict[str, ToolInfo] = {}
        self.callables: dict[str, CallableInfo] = {}
        self.global_consts: dict[str, VarBinding] = {}
        self.episode_provenance: dict[str, str] = {}

        # Per-function analysis context
        self._scopes: list[dict[str, VarBinding]] = []
        self._region_stack: list[str] = ["root"]
        self._allowed_effects: frozenset[str] = frozenset()
        self._in_declassify: bool = False
        self._in_parallel: bool = False
        self._active_sandboxes: list[tuple[str, frozenset[str]]] = []
        self._active_pinned_rules: dict[str, str] = {}  # layer_path -> version_sym
        self._current_version_params: set[str] = set()
        self._expected_return: tuple[MnType, str | None] | None = None
        self._version_counter: int = 0
        self._rule_version_counter: int = 0
        self._sibling_privates: dict[str, str] = {}  # var_name -> owning branch name
        self._warnings: list[str] = []

    def check(self) -> CheckResult:
        self._collect_declarations()
        self._validate_declarations()
        self._check_bodies()
        return CheckResult(
            lattice=self.lattice,
            memories=self.memories,
            schemas=self.schemas,
            agents=self.agents,
            tools=self.tools,
            callables=self.callables,
            warnings=self._warnings,
        )

    # ------------------------------------------------------------------
    # Fresh version symbol generators
    # ------------------------------------------------------------------

    def _fresh_state_ver(self) -> str:
        self._version_counter += 1
        return f"v{self._version_counter}"

    def _fresh_rule_ver(self) -> str:
        val = f"r{self._rule_version_counter}"
        self._rule_version_counter += 1
        return val

    # ------------------------------------------------------------------
    # Type expression resolution
    # ------------------------------------------------------------------

    def _resolve_type(self, texpr: TypeExpr, *, version_params: set[str] | None = None) -> tuple[MnType, str | None]:
        vparams = version_params if version_params is not None else self._current_version_params
        if isinstance(texpr, TupleType):
            elems = [self._resolve_type(e, version_params=vparams)[0] for e in texpr.elements]
            prov = self.lattice.require_level(texpr.provenance, span=texpr.span, source=self.source) if texpr.provenance else None
            return T_TUPLE(*elems), prov
        assert isinstance(texpr, NamedType)
        prov = self.lattice.require_level(texpr.provenance, span=texpr.span, source=self.source) if texpr.provenance else None
        if texpr.name in vparams:
            return MnType(texpr.name), prov
        args: list[MnType] = []
        for a in texpr.type_args:
            if isinstance(a, NamedType) and not a.type_args and (a.name in vparams or texpr.name in ("Snapshot", "Pinned", "Witness")):
                args.append(MnType(a.name))
            else:
                args.append(self._resolve_type(a, version_params=vparams)[0])
        return MnType(texpr.name, tuple(args)), prov

    # ------------------------------------------------------------------
    # Pass 1: Collect top-level declarations
    # ------------------------------------------------------------------

    def _collect_declarations(self) -> None:
        # First pass: lattice declarations so provenance labels exist for all other decls
        lattice_decls = [d for d in self.program.declarations if isinstance(d, LatticeDecl)]
        if len(lattice_decls) > 1:
            raise TypeCheckError(
                "at most one custom lattice declaration is allowed per program",
                span=lattice_decls[1].span,
                source=self.source,
            )
        if lattice_decls:
            self.lattice = SecurityLattice.from_decl(lattice_decls[0], source=self.source)

        # Second pass: structs, memories, agents, tools, functions, workflows, declassifiers
        for decl in self.program.declarations:
            if isinstance(decl, LatticeDecl):
                continue
            elif isinstance(decl, StructDecl):
                fields = {f.name: self._resolve_type(f.type_expr)[0] for f in decl.fields}
                self.schemas[decl.name] = SchemaInfo(decl.name, fields, [], decl.span)
            elif isinstance(decl, MemoryDecl):
                layers: dict[str, LayerInfo] = {}
                for layer in decl.layers:
                    if isinstance(layer, RuleLayerDecl):
                        layers[layer.name] = LayerInfo(
                            memory_name=decl.name,
                            name=layer.name,
                            kind="rule",
                            region=decl.region,
                            pinned=layer.pinned,
                            span=layer.span,
                        )
                    elif isinstance(layer, FactLayerDecl):
                        fmap = {f.name: self._resolve_type(f.type_expr)[0] for f in layer.fields}
                        for k in layer.key_fields:
                            if k not in fmap:
                                raise MemorySchemaError(
                                    f"fact layer '{decl.name}.{layer.name}' declares key field '{k}' not present in schema '{layer.schema_name}'",
                                    span=layer.span,
                                    source=self.source,
                                    expected=", ".join(sorted(fmap.keys())),
                                    actual=k,
                                    fix_hint=f"add field '{k}: string' to {layer.schema_name} or remove '{k}' from key(...)",
                                )
                        self.schemas[layer.schema_name] = SchemaInfo(
                            layer.schema_name, fmap, list(layer.key_fields), layer.span
                        )
                        max_prov = self._extract_on_write_max_prov(layer.on_write_param, layer.on_write_body)
                        layers[layer.name] = LayerInfo(
                            memory_name=decl.name,
                            name=layer.name,
                            kind="fact",
                            region=decl.region,
                            schema_name=layer.schema_name,
                            on_write_max_prov=max_prov,
                            on_write_param=layer.on_write_param,
                            on_write_body=layer.on_write_body,
                            span=layer.span,
                        )
                    elif isinstance(layer, LessonLayerDecl):
                        fmap = {f.name: self._resolve_type(f.type_expr)[0] for f in layer.fields}
                        for k in layer.key_fields:
                            if k not in fmap:
                                raise MemorySchemaError(
                                    f"lesson layer '{decl.name}.{layer.name}' declares key field '{k}' not present in schema '{layer.schema_name}'",
                                    span=layer.span,
                                    source=self.source,
                                    expected=", ".join(sorted(fmap.keys())),
                                    actual=k,
                                )
                        self.schemas[layer.schema_name] = SchemaInfo(
                            layer.schema_name, fmap, list(layer.key_fields), layer.span
                        )
                        layers[layer.name] = LayerInfo(
                            memory_name=decl.name,
                            name=layer.name,
                            kind="lesson",
                            region=decl.region,
                            schema_name=layer.schema_name,
                            span=layer.span,
                        )
                    elif isinstance(layer, EpisodeLayerDecl):
                        layers[layer.name] = LayerInfo(
                            memory_name=decl.name,
                            name=layer.name,
                            kind="episode",
                            region=decl.region,
                            span=layer.span,
                        )
                        self.episode_provenance[f"{decl.name}.{layer.name}"] = self.lattice.bottom
                self.memories[decl.name] = MemoryInfo(decl.name, decl.region, layers, decl.span)
            elif isinstance(decl, AgentDecl):
                self.agents[decl.name] = AgentInfo(
                    name=decl.name,
                    reads=frozenset(p.dotted for p in decl.reads),
                    writes=frozenset(p.dotted for p in decl.writes),
                    effects=frozenset(decl.effects),
                    span=decl.span,
                )
            elif isinstance(decl, ToolDecl):
                params = [(p.name, *self._resolve_type(p.type_expr)) for p in decl.params]
                ret = self._resolve_type(decl.return_type)[0] if decl.return_type else T_VOID
                self.tools[decl.name] = ToolInfo(
                    name=decl.name,
                    params=params,
                    return_type=ret,
                    caps=frozenset(c.dotted for c in decl.caps),
                    span=decl.span,
                )
            elif isinstance(decl, DeclassifyDecl):
                params = [(p.name, *self._resolve_type(p.type_expr)) for p in decl.params]
                ret_ty, ret_prov = self._resolve_type(decl.return_type)
                if ret_prov is None:
                    raise TypeCheckError(
                        f"declassify guard '{decl.name}' must specify a target provenance label (e.g. '-> {ret_ty} @ Verified')",
                        span=decl.return_type.span,
                        source=self.source,
                        fix_hint=f"annotate the return type with '@ Verified' or '@ Trusted'",
                    )
                self.callables[decl.name] = CallableInfo(
                    name=decl.name,
                    kind="declassify",
                    version_params=[],
                    params=params,
                    return_type=ret_ty,
                    return_prov=ret_prov,
                    effects=frozenset(),
                    span=decl.span,
                )
            elif isinstance(decl, (FuncDecl, WorkflowDecl)):
                vset = set(decl.version_params)
                params = [(p.name, *self._resolve_type(p.type_expr, version_params=vset)) for p in decl.params]
                ret_ty, ret_prov = (
                    self._resolve_type(decl.return_type, version_params=vset)
                    if decl.return_type
                    else (T_VOID, None)
                )
                self.callables[decl.name] = CallableInfo(
                    name=decl.name,
                    kind="workflow" if isinstance(decl, WorkflowDecl) else "func",
                    version_params=list(decl.version_params),
                    params=params,
                    return_type=ret_ty,
                    return_prov=ret_prov,
                    effects=frozenset(decl.effects),
                    span=decl.span,
                )

    def _extract_on_write_max_prov(self, param: str | None, body: Block | None) -> str | None:
        """Statically extract simple provenance ceiling `requires item.@provenance <= Label;`."""
        if param is None or body is None:
            return None
        for stmt in body.statements:
            if isinstance(stmt, RequiresStmt) and isinstance(stmt.condition, BinaryExpr):
                cond = stmt.condition
                if (
                    cond.op == "<="
                    and isinstance(cond.left, MetaAccessExpr)
                    and isinstance(cond.left.obj, IdentExpr)
                    and cond.left.obj.name == param
                    and cond.left.field == "provenance"
                    and isinstance(cond.right, IdentExpr)
                    and self.lattice.has_level(cond.right.name)
                ):
                    return cond.right.name
        return None

    # ------------------------------------------------------------------
    # Pass 2: Validate cross-declaration references
    # ------------------------------------------------------------------

    def _validate_declarations(self) -> None:
        # Validate agent read/write paths
        for agent in self.agents.values():
            for path_str in agent.reads | agent.writes:
                parts = path_str.split(".")
                if len(parts) == 1:
                    if parts[0] not in self.memories:
                        raise MemoryAccessError(
                            f"agent '{agent.name}' references unknown memory '{parts[0]}'",
                            span=agent.span,
                            source=self.source,
                        )
                elif len(parts) == 2:
                    mem = self.memories.get(parts[0])
                    if mem is None or parts[1] not in mem.layers:
                        raise MemoryAccessError(
                            f"agent '{agent.name}' references unknown memory layer '{path_str}'",
                            span=agent.span,
                            source=self.source,
                        )
                    if mem.region == "private" and path_str in agent.reads:
                        # Private memory spaces cannot be shared by arbitrary agents unless same name
                        if agent.name != mem.name:
                            raise RegionIsolationError(
                                f"agent '{agent.name}' cannot declare read access to private memory '{mem.name}'",
                                span=agent.span,
                                source=self.source,
                                fix_hint="use a 'shared' or 'tenant' memory space for cross-agent access",
                            )

        # Evaluate top-level consts
        self._scopes = [{}]
        for decl in self.program.declarations:
            if isinstance(decl, ConstDecl):
                tv = self._check_expr(decl.value)
                if decl.type_expr is not None:
                    exp_ty, exp_prov = self._resolve_type(decl.type_expr)
                    self._check_assignable(exp_ty, exp_prov, tv, decl.span, context=f"const '{decl.name}'")
                binding = VarBinding(decl.name, tv, decl.span, is_const=True, owner_region="root")
                self.global_consts[decl.name] = binding
                self._scopes[0][decl.name] = binding

    # ------------------------------------------------------------------
    # Pass 3: Check bodies of on_write, declassify, func, workflow
    # ------------------------------------------------------------------

    def _check_bodies(self) -> None:
        for decl in self.program.declarations:
            if isinstance(decl, MemoryDecl):
                for layer in decl.layers:
                    if isinstance(layer, FactLayerDecl) and layer.on_write_body is not None:
                        self._check_on_write(layer)
            elif isinstance(decl, DeclassifyDecl):
                self._check_declassify_body(decl)
            elif isinstance(decl, (FuncDecl, WorkflowDecl)):
                self._check_callable_body(decl)

    def _check_on_write(self, layer: FactLayerDecl) -> None:
        assert layer.on_write_param is not None and layer.on_write_body is not None
        self._scopes = [dict(self.global_consts), {}]
        self._region_stack = ["on_write"]
        self._allowed_effects = frozenset()
        self._in_declassify = True  # on_write guards must also be pure
        self._in_parallel = False
        self._active_sandboxes = []
        self._active_pinned_rules = {}
        self._current_version_params = set()
        self._expected_return = None
        self._define_var(
            layer.on_write_param,
            TypedVal(MnType(layer.schema_name), self.lattice.top),
            layer.span,
        )
        self._check_block(layer.on_write_body)
        self._in_declassify = False

    def _check_declassify_body(self, decl: DeclassifyDecl) -> None:
        info = self.callables[decl.name]
        self._scopes = [dict(self.global_consts), {}]
        self._region_stack = [f"declassify:{decl.name}"]
        self._allowed_effects = frozenset()
        self._in_declassify = True
        self._in_parallel = False
        self._active_sandboxes = []
        self._active_pinned_rules = {}
        self._current_version_params = set()
        # Inside declassify body, return value is allowed to lift provenance to info.return_prov
        self._expected_return = (info.return_type, None)

        for p_ast, (p_name, p_ty, p_prov) in zip(decl.params, info.params):
            self._define_var(
                p_name,
                TypedVal(p_ty, p_prov or self.lattice.bottom),
                p_ast.span,
            )
        self._check_block(decl.body)
        self._in_declassify = False

    def _check_callable_body(self, decl: FuncDecl | WorkflowDecl) -> None:
        info = self.callables[decl.name]
        self._scopes = [dict(self.global_consts), {}]
        self._region_stack = [f"{info.kind}:{decl.name}"]
        self._allowed_effects = info.effects
        self._in_declassify = False
        self._in_parallel = False
        self._active_sandboxes = []
        self._active_pinned_rules = {}
        self._current_version_params = set(info.version_params)
        self._expected_return = (info.return_type, info.return_prov)

        for p_ast, (p_name, p_ty, p_prov) in zip(decl.params, info.params):
            tv = TypedVal(p_ty, p_prov or self.lattice.bottom, var_name=p_name)
            if p_ty.name == "Pinned" and len(p_ty.args) == 1:
                tv.pinned_version = p_ty.args[0].name
            self._define_var(p_name, tv, p_ast.span)

        tail = self._check_block(decl.body)
        if tail is not None and tail.is_scoped:
            raise ResourceEscapeError(
                f"scoped resource '{tail.var_name or tail.scoped_kind}' cannot escape '{decl.name}'",
                span=decl.body.tail_expr.span if decl.body.tail_expr else decl.span,
                source=self.source,
                fix_hint="extract a snapshot via commit(sb) or return a plain value instead of the scoped handle",
            )

    # ------------------------------------------------------------------
    # Scope helpers
    # ------------------------------------------------------------------

    def _define_var(
        self,
        name: str,
        val: TypedVal,
        span: Span,
        *,
        is_const: bool = False,
        is_private: bool = False,
    ) -> VarBinding:
        val.var_name = name
        binding = VarBinding(
            name=name,
            val=val,
            span=span,
            is_const=is_const,
            is_private=is_private,
            owner_region=self._region_stack[-1],
        )
        self._scopes[-1][name] = binding
        return binding

    def _lookup_var(self, name: str) -> VarBinding | None:
        for scope in reversed(self._scopes):
            if name in scope:
                return scope[name]
        return None

    def _consume_if_affine(self, expr: Expr, tv: TypedVal, *, context: str) -> None:
        """Consume an affine Budget variable on move/split/sandbox transfer."""
        if tv.ty != T_BUDGET:
            return
        if isinstance(expr, IdentExpr):
            b = self._lookup_var(expr.name)
            if b is None:
                return
            if b.frozen_by is not None:
                raise AffineResourceError(
                    f"budget '{expr.name}' is currently borrowed by scoped carve '{b.frozen_by}' and cannot be used directly",
                    span=expr.span,
                    source=self.source,
                    expected="unfrozen Budget handle",
                    actual=f"borrowed Budget (frozen by '{b.frozen_by}')",
                    fix_hint=f"use '{b.frozen_by}' inside the using block, or use '{expr.name}' after the block exits",
                )
            if b.consumed:
                line_note = f" (consumed at line {b.consumed_span.line})" if b.consumed_span else ""
                raise AffineResourceError(
                    f"budget '{expr.name}' has already been consumed{line_note}; cannot reuse in {context}",
                    span=expr.span,
                    source=self.source,
                    expected="live affine Budget",
                    actual=f"consumed Budget{line_note}",
                    fix_hint="use split(b, ratio) once to create distinct budgets, or use 'using sub = carve(b, ...) { ... }' for scoped borrowing",
                )
            b.consumed = True
            b.consumed_span = expr.span

    # ------------------------------------------------------------------
    # Statements & Blocks
    # ------------------------------------------------------------------

    def _check_block(self, block: Block, *, push_scope: bool = True) -> TypedVal | None:
        if push_scope:
            self._scopes.append({})
        last_val: TypedVal | None = None
        try:
            for stmt in block.statements:
                last_val = self._check_stmt(stmt)
            if block.tail_expr is not None:
                last_val = self._check_expr(block.tail_expr)
            return last_val
        finally:
            if push_scope:
                self._scopes.pop()

    def _check_stmt(self, stmt: Stmt) -> TypedVal | None:
        if isinstance(stmt, LetStmt):
            tv = self._check_expr(stmt.value)
            if stmt.type_expr is not None:
                exp_ty, exp_prov = self._resolve_type(stmt.type_expr)
                self._check_assignable(
                    exp_ty,
                    exp_prov,
                    tv,
                    stmt.span,
                    context=f"let '{stmt.name}'",
                    source_expr=stmt.value,
                )
                if exp_prov is not None:
                    # Keep the verified (possibly upcast) provenance
                    tv = TypedVal(
                        ty=tv.ty if tv.ty != T_ANY else exp_ty,
                        prov=self.lattice.join(tv.prov, exp_prov),
                        is_scoped=tv.is_scoped,
                        scoped_kind=tv.scoped_kind,
                        caps=tv.caps,
                        pinned_layer=tv.pinned_layer,
                        pinned_version=tv.pinned_version,
                        read_layers=tv.read_layers,
                    )
            if tv.is_scoped:
                raise ResourceEscapeError(
                    f"scoped resource '{tv.var_name or tv.scoped_kind}' cannot be rebound to variable '{stmt.name}'",
                    span=stmt.span,
                    source=self.source,
                    fix_hint="keep sandbox and carved budget handles confined inside their 'using' block",
                )
            if stmt.is_private and self._in_parallel:
                self._sibling_privates[stmt.name] = self._region_stack[-1]
            self._define_var(stmt.name, tv, stmt.span, is_private=stmt.is_private)
            return None

        if isinstance(stmt, TupleLetStmt):
            tv = self._check_expr(stmt.value)
            if tv.ty.name != "Tuple" or len(tv.ty.args) != len(stmt.names):
                raise TypeCheckError(
                    f"cannot unpack {tv.ty} into {len(stmt.names)} variables",
                    span=stmt.span,
                    source=self.source,
                    expected=f"{len(stmt.names)}-tuple",
                    actual=str(tv.ty),
                )
            for name, elem_ty in zip(stmt.names, tv.ty.args):
                self._define_var(name, TypedVal(elem_ty, tv.prov), stmt.span)
            return None

        if isinstance(stmt, ConstStmt):
            tv = self._check_expr(stmt.value)
            if stmt.type_expr is not None:
                exp_ty, exp_prov = self._resolve_type(stmt.type_expr)
                self._check_assignable(exp_ty, exp_prov, tv, stmt.span, context=f"const '{stmt.name}'", source_expr=stmt.value)
            self._define_var(stmt.name, tv, stmt.span, is_const=True)
            return None

        if isinstance(stmt, AssignStmt):
            binding = self._lookup_var(stmt.target)
            if binding is None:
                if stmt.target in self._sibling_privates:
                    raise RegionIsolationError(
                        f"cannot assign to private binding '{stmt.target}' owned by branch '{self._sibling_privates[stmt.target]}'",
                        span=stmt.span,
                        source=self.source,
                    )
                raise TypeCheckError(
                    f"assignment to undeclared variable '{stmt.target}'",
                    span=stmt.span,
                    source=self.source,
                )
            if binding.is_const:
                raise TypeCheckError(
                    f"cannot reassign constant '{stmt.target}'",
                    span=stmt.span,
                    source=self.source,
                )
            if self._in_parallel and binding.owner_region != self._region_stack[-1]:
                raise RegionIsolationError(
                    f"parallel branch '{self._region_stack[-1]}' cannot mutate outer variable '{stmt.target}' (owned by '{binding.owner_region}')",
                    span=stmt.span,
                    source=self.source,
                    fix_hint="return branch outputs from the parallel block instead of mutating shared outer state",
                )
            tv = self._check_expr(stmt.value)
            if tv.is_scoped:
                raise ResourceEscapeError(
                    f"scoped resource '{tv.var_name or tv.scoped_kind}' cannot escape via assignment to '{stmt.target}'",
                    span=stmt.span,
                    source=self.source,
                    fix_hint="extract a Snapshot via commit(sb) before leaving the 'using' scope",
                )
            self._check_assignable(binding.val.ty, None, tv, stmt.span, context=f"assignment to '{stmt.target}'", source_expr=stmt.value)
            binding.val = TypedVal(
                ty=tv.ty,
                prov=self.lattice.join(binding.val.prov, tv.prov),
                pinned_layer=tv.pinned_layer,
                pinned_version=tv.pinned_version,
                read_layers=tv.read_layers,
                var_name=stmt.target,
            )
            return None

        if isinstance(stmt, UsingStmt):
            return self._check_using_stmt(stmt)

        if isinstance(stmt, IfStmt):
            cond = self._check_expr(stmt.condition)
            if cond.ty not in (T_BOOL, T_ANY):
                raise TypeCheckError(
                    f"if condition must be bool, found {cond.ty}",
                    span=stmt.condition.span,
                    source=self.source,
                    expected="bool",
                    actual=str(cond.ty),
                )
            # Practical IFC: do not aggressively taint all locals on branch condition
            self._check_block(stmt.then_block)
            if isinstance(stmt.else_branch, IfStmt):
                self._check_stmt(stmt.else_branch)
            elif isinstance(stmt.else_branch, Block):
                self._check_block(stmt.else_branch)
            return None

        if isinstance(stmt, ForStmt):
            it = self._check_expr(stmt.iterable)
            elem_ty = it.ty.args[0] if it.ty.name == "List" and it.ty.args else T_ANY
            self._scopes.append({})
            try:
                self._define_var(stmt.var_name, TypedVal(elem_ty, it.prov), stmt.span)
                self._check_block(stmt.body, push_scope=False)
            finally:
                self._scopes.pop()
            return None

        if isinstance(stmt, ReturnStmt):
            if stmt.value is not None:
                tv = self._check_expr(stmt.value)
                if tv.is_scoped:
                    raise ResourceEscapeError(
                        f"scoped resource '{tv.var_name or tv.scoped_kind}' cannot escape via return",
                        span=stmt.value.span,
                        source=self.source,
                        fix_hint="commit(sb) produces a safe Snapshot<v> that can be returned",
                    )
                if self._expected_return is not None:
                    exp_ty, exp_prov = self._expected_return
                    if exp_ty != T_VOID:
                        self._check_assignable(exp_ty, exp_prov, tv, stmt.span, context="return statement", source_expr=stmt.value)
                return tv
            return None

        if isinstance(stmt, RequiresStmt):
            cond = self._check_expr(stmt.condition)
            if cond.ty not in (T_BOOL, T_ANY):
                raise TypeCheckError(
                    f"requires condition must be bool, found {cond.ty}",
                    span=stmt.condition.span,
                    source=self.source,
                )
            if stmt.message is not None:
                self._check_expr(stmt.message)
            return None

        if isinstance(stmt, PrintStmt):
            for arg in stmt.args:
                self._check_expr(arg.value)
            return None

        if isinstance(stmt, ExprStmt):
            return self._check_expr(stmt.expr)

        raise TypeCheckError(f"unsupported statement {type(stmt).__name__}", span=stmt.span, source=self.source)

    def _check_using_stmt(self, stmt: UsingStmt) -> TypedVal | None:
        # Case 1: using sb = sandbox(caps = [...], budget = b) { ... }
        if isinstance(stmt.resource, SandboxExpr):
            if self._in_declassify:
                raise PurityError(
                    "sandbox creation is forbidden inside pure declassify/on_write guards",
                    span=stmt.resource.span,
                    source=self.source,
                )
            sb_val = self._check_sandbox_expr(stmt.resource)
            sb_val.is_scoped = True
            sb_val.scoped_kind = "sandbox"
            self._scopes.append({})
            self._active_sandboxes.append((stmt.name, sb_val.caps))
            try:
                self._define_var(stmt.name, sb_val, stmt.span, is_const=True)
                tail = self._check_block(stmt.body, push_scope=False)
                if tail is not None and tail.is_scoped and tail.var_name == stmt.name:
                    raise ResourceEscapeError(
                        f"scoped sandbox '{stmt.name}' cannot escape its 'using' block",
                        span=stmt.body.tail_expr.span if stmt.body.tail_expr else stmt.span,
                        source=self.source,
                        fix_hint=f"call commit({stmt.name}) to return an immutable Snapshot<v>",
                    )
                return tail
            finally:
                self._active_sandboxes.pop()
                self._scopes.pop()

        # Case 2: using sub = carve(parent_budget, tokens = ..., calls = ...) { ... }
        if (
            isinstance(stmt.resource, CallExpr)
            and isinstance(stmt.resource.callee, IdentExpr)
            and stmt.resource.callee.name == "carve"
        ):
            if not stmt.resource.args:
                raise TypeCheckError(
                    "carve() requires a parent Budget as its first argument",
                    span=stmt.resource.span,
                    source=self.source,
                )
            parent_expr = stmt.resource.args[0].value
            parent_tv = self._check_expr(parent_expr)
            if parent_tv.ty != T_BUDGET:
                raise TypeCheckError(
                    f"carve() first argument must be Budget, found {parent_tv.ty}",
                    span=parent_expr.span,
                    source=self.source,
                    expected="Budget",
                    actual=str(parent_tv.ty),
                )
            for arg in stmt.resource.args[1:]:
                val = self._check_expr(arg.value)
                if val.ty not in (T_INT, T_FLOAT):
                    raise TypeCheckError(
                        f"carve() limit '{arg.name or 'arg'}' must be numeric, found {val.ty}",
                        span=arg.span,
                        source=self.source,
                    )
            parent_binding: VarBinding | None = None
            if isinstance(parent_expr, IdentExpr):
                parent_binding = self._lookup_var(parent_expr.name)
                if parent_binding is not None:
                    if parent_binding.consumed:
                        raise AffineResourceError(
                            f"cannot carve from already consumed budget '{parent_expr.name}'",
                            span=parent_expr.span,
                            source=self.source,
                        )
                    if parent_binding.frozen_by is not None:
                        raise AffineResourceError(
                            f"budget '{parent_expr.name}' is already borrowed by '{parent_binding.frozen_by}'",
                            span=parent_expr.span,
                            source=self.source,
                        )
                    parent_binding.frozen_by = stmt.name

            sub_val = TypedVal(T_BUDGET, parent_tv.prov, is_scoped=True, scoped_kind="carved_budget")
            self._scopes.append({})
            try:
                self._define_var(stmt.name, sub_val, stmt.span, is_const=True)
                tail = self._check_block(stmt.body, push_scope=False)
                if tail is not None and tail.is_scoped and tail.var_name == stmt.name:
                    raise ResourceEscapeError(
                        f"carved budget '{stmt.name}' cannot escape its 'using' block",
                        span=stmt.span,
                        source=self.source,
                    )
                return tail
            finally:
                self._scopes.pop()
                if parent_binding is not None:
                    parent_binding.frozen_by = None

        raise TypeCheckError(
            "'using' requires a scoped resource expression (sandbox(...) or carve(...))",
            span=stmt.resource.span,
            source=self.source,
            expected="sandbox(...) or carve(...)",
            actual=type(stmt.resource).__name__,
        )

    # ------------------------------------------------------------------
    # Expressions
    # ------------------------------------------------------------------

    def _check_expr(self, expr: Expr) -> TypedVal:
        if isinstance(expr, IntLit):
            return TypedVal(T_INT, self.lattice.bottom)
        if isinstance(expr, FloatLit):
            return TypedVal(T_FLOAT, self.lattice.bottom)
        if isinstance(expr, StringLit):
            return TypedVal(T_STRING, self.lattice.bottom)
        if isinstance(expr, BoolLit):
            return TypedVal(T_BOOL, self.lattice.bottom)

        if isinstance(expr, IdentExpr):
            return self._check_ident(expr)

        if isinstance(expr, ListLit):
            elem_ty = T_ANY
            prov = self.lattice.bottom
            for el in expr.elements:
                ev = self._check_expr(el)
                prov = self.lattice.join(prov, ev.prov, span=el.span, source=self.source)
                if elem_ty == T_ANY:
                    elem_ty = ev.ty
            return TypedVal(T_LIST(elem_ty), prov)

        if isinstance(expr, TupleLit):
            vals = [self._check_expr(e) for e in expr.elements]
            prov = self.lattice.join_all(v.prov for v in vals)
            return TypedVal(T_TUPLE(*(v.ty for v in vals)), prov)

        if isinstance(expr, StructLit):
            return self._check_struct_lit(expr)

        if isinstance(expr, UnaryExpr):
            ov = self._check_expr(expr.operand)
            if expr.op == "!":
                if ov.ty not in (T_BOOL, T_ANY):
                    raise TypeCheckError(f"operator '!' requires bool, found {ov.ty}", span=expr.span, source=self.source)
                return TypedVal(T_BOOL, ov.prov)
            if expr.op == "-":
                if ov.ty not in (T_INT, T_FLOAT, T_ANY):
                    raise TypeCheckError(f"unary '-' requires int or float, found {ov.ty}", span=expr.span, source=self.source)
                return TypedVal(ov.ty, ov.prov)
            return ov

        if isinstance(expr, BinaryExpr):
            return self._check_binary(expr)

        if isinstance(expr, ProvenanceTagExpr):
            base = self._check_expr(expr.expr)
            target = self.lattice.require_level(expr.label, span=expr.span, source=self.source)
            # Tagging an expression may only weaken (join) trust, never silently launder Untrusted -> Verified!
            if not self.lattice.leq(base.prov, target, span=expr.span, source=self.source):
                raise CompactionSafetyError(
                    f"cannot directly relabel provenance from '{base.prov}' to more trusted '{target}'",
                    span=expr.span,
                    source=self.source,
                    expected=f"provenance >= {base.prov}",
                    actual=target,
                    fix_hint="use a pure 'declassify' guard function to validate and promote provenance",
                )
            return TypedVal(
                ty=base.ty,
                prov=target,
                pinned_layer=base.pinned_layer,
                pinned_version=base.pinned_version,
                read_layers=base.read_layers,
            )

        if isinstance(expr, FieldAccessExpr):
            return self._check_field_access(expr)

        if isinstance(expr, MetaAccessExpr):
            ov = self._check_expr(expr.obj)
            if expr.field == "provenance":
                return TypedVal(T_PROVENANCE, self.lattice.bottom)
            if expr.field in ("version", "author", "ref", "node_id", "status", "created_at"):
                return TypedVal(T_STRING, self.lattice.bottom)
            if expr.field == "strength":
                return TypedVal(T_FLOAT, self.lattice.bottom)
            raise TypeCheckError(
                f"unknown out-of-band metadata attribute '.@{expr.field}'",
                span=expr.span,
                source=self.source,
                expected="provenance | version | author | ref | node_id | status | strength | created_at",
                actual=expr.field,
            )

        if isinstance(expr, IndexExpr):
            ov = self._check_expr(expr.obj)
            iv = self._check_expr(expr.index)
            if iv.ty not in (T_INT, T_STRING, T_ANY):
                raise TypeCheckError(f"index must be int or string, found {iv.ty}", span=expr.index.span, source=self.source)
            elem = ov.ty.args[0] if ov.ty.name == "List" and ov.ty.args else T_ANY
            return TypedVal(elem, self.lattice.join(ov.prov, iv.prov))

        if isinstance(expr, CallExpr):
            return self._check_call(expr)

        if isinstance(expr, ViewExpr):
            return self._check_view_expr(expr)

        if isinstance(expr, CompactExpr):
            return self._check_compact_expr(expr)

        if isinstance(expr, PerformExpr):
            return self._check_perform_expr(expr)

        if isinstance(expr, SandboxExpr):
            raise ResourceEscapeError(
                "sandbox(...) must be directly bound by a 'using sb = sandbox(...) { ... }' block",
                span=expr.span,
                source=self.source,
                fix_hint="wrap sandbox creation in 'using sb = sandbox(...) { ... }'",
            )

        if isinstance(expr, TenantExpr):
            pv = self._check_expr(expr.principal)
            return TypedVal(T_VIEW, pv.prov)

        if isinstance(expr, AssertExpr):
            return self._check_assert_expr(expr)

        if isinstance(expr, SupersedeExpr):
            return self._check_supersede_expr(expr)

        if isinstance(expr, RetractExpr):
            return self._check_retract_expr(expr)

        if isinstance(expr, ParallelExpr):
            return self._check_parallel_expr(expr)

        raise TypeCheckError(f"unsupported expression {type(expr).__name__}", span=expr.span, source=self.source)

    def _check_ident(self, expr: IdentExpr) -> TypedVal:
        # 1. Local/const variable
        binding = self._lookup_var(expr.name)
        if binding is not None:
            if binding.is_private and binding.owner_region != self._region_stack[-1]:
                raise RegionIsolationError(
                    f"region '{self._region_stack[-1]}' cannot access private binding '{expr.name}' owned by '{binding.owner_region}'",
                    span=expr.span,
                    source=self.source,
                    fix_hint="private bindings are strictly isolated to their declaring branch or scope",
                )
            if binding.consumed:
                line_note = f" at line {binding.consumed_span.line}" if binding.consumed_span else ""
                raise AffineResourceError(
                    f"affine resource '{expr.name}' was already consumed{line_note}",
                    span=expr.span,
                    source=self.source,
                    expected="live affine Budget",
                    actual=f"consumed Budget{line_note}",
                    fix_hint="do not reuse a Budget after split() or transferring it to a sandbox; use carve() for scoped borrowing",
                )
            if binding.frozen_by is not None:
                raise AffineResourceError(
                    f"budget '{expr.name}' is borrowed by '{binding.frozen_by}' and cannot be accessed inside the using block",
                    span=expr.span,
                    source=self.source,
                    fix_hint=f"use '{binding.frozen_by}' inside the block",
                )
            tv = binding.val
            return TypedVal(
                ty=tv.ty,
                prov=tv.prov,
                is_scoped=tv.is_scoped,
                scoped_kind=tv.scoped_kind,
                caps=tv.caps,
                pinned_layer=tv.pinned_layer,
                pinned_version=tv.pinned_version,
                read_layers=tv.read_layers,
                layer_path=tv.layer_path,
                memory_name=tv.memory_name,
                agent_name=tv.agent_name,
                var_name=expr.name,
            )

        # 2. Cross-branch private binding in parallel block?
        if expr.name in self._sibling_privates:
            owner = self._sibling_privates[expr.name]
            raise RegionIsolationError(
                f"region '{self._region_stack[-1]}' cannot read private variable '{expr.name}' declared in sibling branch '{owner}'",
                span=expr.span,
                source=self.source,
                expected=f"variable visible in '{self._region_stack[-1]}'",
                actual=f"private binding owned by '{owner}'",
                fix_hint="parallel branches have isolated private memory; exchange data via branch return values or shared memory",
            )

        # 3. Lattice level literal (e.g. Verified, Untrusted)
        if self.lattice.has_level(expr.name):
            return TypedVal(T_PROVENANCE, expr.name)

        # 4. Memory space reference
        if expr.name in self.memories:
            mem = self.memories[expr.name]
            if mem.region == "private" and self._in_parallel:
                raise RegionIsolationError(
                    f"private memory '{mem.name}' cannot be accessed directly across parallel branches",
                    span=expr.span,
                    source=self.source,
                )
            return TypedVal(MnType("Memory", (MnType(mem.name),)), self.lattice.bottom, memory_name=mem.name)

        # 5. Agent reference
        if expr.name in self.agents:
            return TypedVal(MnType("Agent", (MnType(expr.name),)), self.lattice.bottom, agent_name=expr.name)

        # 6. Tool / callable reference
        if expr.name in self.tools:
            return TypedVal(MnType("Tool", (MnType(expr.name),)), self.lattice.bottom)
        if expr.name in self.callables:
            return TypedVal(MnType("Callable", (MnType(expr.name),)), self.lattice.bottom)

        raise TypeCheckError(
            f"undeclared identifier '{expr.name}'",
            span=expr.span,
            source=self.source,
            fix_hint=f"declare '{expr.name}' with 'let' or check spelling",
        )

    def _check_struct_lit(self, expr: StructLit) -> TypedVal:
        schema = self.schemas.get(expr.type_name)
        if schema is None:
            raise MemorySchemaError(
                f"unknown struct or memory schema '{expr.type_name}'",
                span=expr.span,
                source=self.source,
            )
        provided: dict[str, TypedVal] = {}
        prov = self.lattice.bottom
        for f in expr.fields:
            if f.name not in schema.fields:
                raise MemorySchemaError(
                    f"schema '{schema.name}' has no field '{f.name}'",
                    span=f.span,
                    source=self.source,
                    expected=", ".join(sorted(schema.fields.keys())),
                    actual=f.name,
                )
            fv = self._check_expr(f.value)
            self._check_assignable(schema.fields[f.name], None, fv, f.span, context=f"field '{schema.name}.{f.name}'")
            provided[f.name] = fv
            prov = self.lattice.join(prov, fv.prov, span=f.span, source=self.source)

        missing = [fname for fname in schema.fields if fname not in provided]
        if missing:
            raise MemorySchemaError(
                f"missing required field(s) {', '.join(missing)} for schema '{schema.name}'",
                span=expr.span,
                source=self.source,
                expected=", ".join(schema.fields.keys()),
                actual=", ".join(provided.keys()),
            )
        return TypedVal(MnType(schema.name), prov)

    def _check_binary(self, expr: BinaryExpr) -> TypedVal:
        lv = self._check_expr(expr.left)
        rv = self._check_expr(expr.right)
        prov = self.lattice.join(lv.prov, rv.prov, span=expr.span, source=self.source)
        if expr.op in ("&&", "||"):
            if lv.ty not in (T_BOOL, T_ANY) or rv.ty not in (T_BOOL, T_ANY):
                raise TypeCheckError(f"operator '{expr.op}' requires bool operands", span=expr.span, source=self.source)
            return TypedVal(T_BOOL, prov)
        if expr.op in ("==", "!=", "<", "<=", ">", ">="):
            if lv.ty == T_PROVENANCE or rv.ty == T_PROVENANCE:
                if lv.ty != T_PROVENANCE or rv.ty != T_PROVENANCE:
                    raise TypeCheckError(
                        f"provenance comparison requires both operands to be provenance labels, found {lv.ty} and {rv.ty}",
                        span=expr.span,
                        source=self.source,
                    )
                return TypedVal(T_BOOL, self.lattice.bottom)
            return TypedVal(T_BOOL, prov)
        if expr.op == "+":
            if lv.ty == T_STRING or rv.ty == T_STRING:
                return TypedVal(T_STRING, prov)
            if lv.ty == T_FLOAT or rv.ty == T_FLOAT:
                return TypedVal(T_FLOAT, prov)
            return TypedVal(T_INT, prov)
        if expr.op in ("-", "*", "/"):
            if lv.ty == T_FLOAT or rv.ty == T_FLOAT:
                return TypedVal(T_FLOAT, prov)
            return TypedVal(T_INT, prov)
        return TypedVal(T_ANY, prov)

    def _check_field_access(self, expr: FieldAccessExpr) -> TypedVal:
        ov = self._check_expr(expr.obj)
        # Memory.layer access
        if ov.memory_name is not None:
            mem = self.memories[ov.memory_name]
            layer = mem.layers.get(expr.field)
            if layer is None:
                raise MemorySchemaError(
                    f"memory '{mem.name}' has no layer '{expr.field}'",
                    span=expr.span,
                    source=self.source,
                    expected=", ".join(sorted(mem.layers.keys())),
                    actual=expr.field,
                )
            prov = self.lattice.bottom
            if layer.kind == "episode":
                prov = self.episode_provenance.get(layer.full_path, self.lattice.bottom)
            return TypedVal(
                ty=MnType("Layer", (MnType(layer.kind), MnType(layer.full_path))),
                prov=prov,
                layer_path=layer.full_path,
                memory_name=mem.name,
                read_layers=frozenset({layer.full_path}),
            )

        # Struct / fact / lesson schema field access
        schema = self.schemas.get(ov.ty.name)
        if schema is not None:
            if expr.field not in schema.fields:
                raise MemorySchemaError(
                    f"schema '{schema.name}' has no field '{expr.field}'",
                    span=expr.span,
                    source=self.source,
                    expected=", ".join(sorted(schema.fields.keys())),
                    actual=expr.field,
                )
            return TypedVal(schema.fields[expr.field], ov.prov)

        # Known runtime record/view/diff/budget fields
        if ov.ty == T_BUDGET and expr.field in ("tokens", "calls"):
            return TypedVal(T_INT, self.lattice.bottom)
        if ov.ty in (T_VIEW, T_DIFF, T_ANY) or ov.ty.name in ("Snapshot", "Witness", "Ref", "Decision"):
            return TypedVal(T_ANY, ov.prov)

        raise TypeCheckError(
            f"type '{ov.ty}' has no field '{expr.field}'",
            span=expr.span,
            source=self.source,
        )

    def _check_call(self, expr: CallExpr) -> TypedVal:
        # Method call: obj.method(args)
        if isinstance(expr.callee, FieldAccessExpr):
            return self._check_method_call(expr.callee, expr.args, expr.span)

        if not isinstance(expr.callee, IdentExpr):
            raise TypeCheckError("callee must be a function, tool, or method name", span=expr.callee.span, source=self.source)

        name = expr.callee.name

        # Built-in primitives
        if name == "pin":
            return self._check_builtin_pin(expr.args, expr.span)
        if name == "fork":
            return self._check_builtin_fork(expr.args, expr.span)
        if name == "commit":
            return self._check_builtin_commit(expr.args, expr.span)
        if name == "pending":
            return self._check_builtin_pending(expr.args, expr.span)
        if name == "split":
            return self._check_builtin_split(expr.args, expr.span)
        if name == "join_budget":
            return self._check_builtin_join_budget(expr.args, expr.span)
        if name == "carve":
            raise ResourceEscapeError(
                "carve(...) must be bound inside a 'using sub = carve(...) { ... }' block",
                span=expr.span,
                source=self.source,
                fix_hint="write 'using sub = carve(budget, tokens = 500, calls = 2) { ... }'",
            )
        if name == "merge":
            return self._check_builtin_merge(expr.args, expr.span)
        if name == "promote":
            return self._check_builtin_promote(expr.args, expr.span)
        if name == "diff":
            return self._check_builtin_diff(expr.args, expr.span)
        if name == "distill":
            return self._check_builtin_distill(expr.args, expr.span)
        if name == "decay":
            return self._check_builtin_decay(expr.args, expr.span)
        if name == "expand":
            return self._check_builtin_expand(expr.args, expr.span)
        if name == "abort":
            for a in expr.args:
                self._check_expr(a.value)
            return TypedVal(T_VOID, self.lattice.bottom)
        if name == "budget":
            for a in expr.args:
                self._check_expr(a.value)
            return TypedVal(T_BUDGET, self.lattice.bottom)
        if name == "principal":
            for a in expr.args:
                self._check_expr(a.value)
            return TypedVal(T_PRINCIPAL, self.lattice.bottom)
        if name in ("len", "open_sandboxes"):
            for a in expr.args:
                self._check_expr(a.value)
            return TypedVal(T_INT, self.lattice.bottom)
        if name in ("str",):
            vals = [self._check_expr(a.value) for a in expr.args]
            return TypedVal(T_STRING, self.lattice.join_all(v.prov for v in vals))
        if name in ("contains",):
            vals = [self._check_expr(a.value) for a in expr.args]
            return TypedVal(T_BOOL, self.lattice.join_all(v.prov for v in vals))

        # Declared Tool call
        if name in self.tools:
            return self._check_tool_call(self.tools[name], expr.args, expr.span)

        # Declared Func / Workflow / Declassify call
        if name in self.callables:
            return self._check_user_call(self.callables[name], expr.args, expr.span)

        raise TypeCheckError(
            f"unknown function or tool '{name}'",
            span=expr.callee.span,
            source=self.source,
        )

    def _check_method_call(self, callee: FieldAccessExpr, args: list[Arg], span: Span) -> TypedVal:
        obj_val = self._check_expr(callee.obj)
        method = callee.field

        # 1. Agent method call: Reviewer.verify(...) / Reviewer.run(...) / Reviewer.propose(...)
        if obj_val.agent_name is not None:
            agent = self.agents[obj_val.agent_name]
            if self._in_declassify:
                raise PurityError(
                    f"pure declassify/on_write guard cannot invoke agent '{agent.name}.{method}'",
                    span=span,
                    source=self.source,
                    expected="deterministic pure expression (no agent/model calls)",
                    actual=f"{agent.name}.{method}(...)",
                    fix_hint="perform deterministic rule/schema checks inside declassify instead of calling an agent",
                )
            missing_effs = agent.effects - self._allowed_effects
            if missing_effs:
                raise UnhandledEffectError(
                    f"calling '{agent.name}.{method}' requires effect(s) [{', '.join(sorted(missing_effs))}] not declared in enclosing signature",
                    span=span,
                    source=self.source,
                    expected=f"effects [{', '.join(sorted(agent.effects))}]",
                    actual=f"effects [{', '.join(sorted(self._allowed_effects))}]",
                    fix_hint=f"add '{', '.join(sorted(missing_effs))}' to the enclosing function/workflow effects clause",
                )
            arg_vals = [self._check_expr(a.value) for a in args]
            for a, av in zip(args, arg_vals):
                self._consume_if_affine(a.value, av, context=f"agent call '{agent.name}.{method}'")
                # Verify agent read permissions for any View or Layer passed
                # Note: `lessons = ...` in `.extract(...)` is a write-only target (verified below)
                if method == "extract" and a.name == "lessons":
                    continue
                if av.read_layers:
                    unauthorized = [lp for lp in av.read_layers if not self._agent_can_read(agent, lp)]
                    if unauthorized:
                        # If any unauthorized layer belongs to a private memory, raise RegionIsolationError
                        for lp in unauthorized:
                            mname = lp.split(".")[0]
                            if mname in self.memories and self.memories[mname].region == "private":
                                raise RegionIsolationError(
                                    f"agent '{agent.name}' cannot read private memory layer '{lp}'",
                                    span=a.span,
                                    source=self.source,
                                )
                        raise MemoryAccessError(
                            f"agent '{agent.name}' lacks read permission for layer(s): {', '.join(unauthorized)}",
                            span=a.span,
                            source=self.source,
                            expected=f"reads within [{', '.join(sorted(agent.reads))}]",
                            actual=", ".join(unauthorized),
                            fix_hint=f"add {', '.join(unauthorized)} to agent '{agent.name}' reads [...] or remove it from the view",
                        )

            if method == "extract":
                # Schema-enforced extraction & versioned write into fact (and optional lesson) layers
                pos_a, kw_a = self._split_args(args)
                if not pos_a and "text" not in kw_a:
                    raise TypeCheckError(
                        f"{agent.name}.extract requires a source text/transcript argument",
                        span=span,
                        source=self.source,
                    )
                facts_arg = kw_a.get("facts") or (pos_a[1] if len(pos_a) > 1 else None)
                if facts_arg is None:
                    raise TypeCheckError(
                        f"{agent.name}.extract requires a target fact layer (e.g. facts = Mem.facts)",
                        span=span,
                        source=self.source,
                    )
                facts_idx = args.index(facts_arg)
                facts_v = arg_vals[facts_idx]
                if facts_v.layer_path is None:
                    raise MemoryAccessError(
                        f"{agent.name}.extract 'facts' target must be a fact memory layer",
                        span=facts_arg.span,
                        source=self.source,
                    )
                fm_name, fl_name = facts_v.layer_path.split(".")
                f_layer = self.memories[fm_name].layers[fl_name]
                if f_layer.kind != "fact":
                    raise MemoryAccessError(
                        f"{agent.name}.extract 'facts' target must be a fact layer, not '{f_layer.kind}' layer '{f_layer.full_path}'",
                        span=facts_arg.span,
                        source=self.source,
                    )
                if not self._agent_can_write(agent, f_layer.full_path):
                    raise MemoryAccessError(
                        f"agent '{agent.name}' lacks write permission for fact layer '{f_layer.full_path}'",
                        span=facts_arg.span,
                        source=self.source,
                        expected=f"writes including {f_layer.full_path}",
                        actual=f"writes [{', '.join(sorted(agent.writes))}]",
                        fix_hint=f"add {f_layer.full_path} to agent '{agent.name}' writes [...]",
                    )
                if "lessons" in kw_a:
                    l_arg = kw_a["lessons"]
                    l_v = arg_vals[args.index(l_arg)]
                    if l_v.layer_path is None:
                        raise MemoryAccessError(
                            f"{agent.name}.extract 'lessons' target must be a lesson memory layer",
                            span=l_arg.span,
                            source=self.source,
                        )
                    lm_name, ll_name = l_v.layer_path.split(".")
                    l_layer = self.memories[lm_name].layers[ll_name]
                    if l_layer.kind != "lesson":
                        raise MemoryAccessError(
                            f"{agent.name}.extract 'lessons' target must be a lesson layer, not '{l_layer.kind}' layer '{l_layer.full_path}'",
                            span=l_arg.span,
                            source=self.source,
                        )
                    if not self._agent_can_write(agent, l_layer.full_path):
                        raise MemoryAccessError(
                            f"agent '{agent.name}' lacks write permission for lesson layer '{l_layer.full_path}'",
                            span=l_arg.span,
                            source=self.source,
                            expected=f"writes including {l_layer.full_path}",
                            actual=f"writes [{', '.join(sorted(agent.writes))}]",
                            fix_hint=f"add {l_layer.full_path} to agent '{agent.name}' writes [...]",
                        )
                return TypedVal(T_INT, self.lattice.bottom)

            if method == "verify":
                # Reviewer.verify(cand: Snapshot<v>, ctx_or_rules) -> Witness<v, r>
                if len(arg_vals) < 2:
                    raise TypeCheckError(
                        f"{agent.name}.verify requires (cand: Snapshot<v>, ctx_or_rules)",
                        span=span,
                        source=self.source,
                    )
                cand_v = arg_vals[0]
                if cand_v.ty.name != "Snapshot" or len(cand_v.ty.args) != 1:
                    raise TypeCheckError(
                        f"{agent.name}.verify first argument must be Snapshot<v>, found {cand_v.ty}",
                        span=args[0].span,
                        source=self.source,
                    )
                state_sym = cand_v.ty.args[0].name
                second = arg_vals[1]
                rule_sym = second.pinned_version
                if rule_sym is None and second.ty.name == "Pinned" and second.ty.args:
                    rule_sym = second.ty.args[0].name
                if rule_sym is None:
                    # Fallback to any single active pinned rule in scope
                    if len(self._active_pinned_rules) == 1:
                        rule_sym = next(iter(self._active_pinned_rules.values()))
                    else:
                        rule_sym = self._fresh_rule_ver()
                return TypedVal(T_WITNESS(state_sym, rule_sym), self.lattice.join(self.lattice.bottom, "Verified") if self.lattice.has_level("Verified") else self.lattice.bottom)

            # Generic agent call returns Empirical string (or Empirical if in lattice)
            default_agent_prov = "Empirical" if self.lattice.has_level("Empirical") else self.lattice.top
            return TypedVal(T_STRING, default_agent_prov)

        # 2. Sandbox method call: sb.write(...), sb.read(...), sb.exec(tool, ...)
        if obj_val.ty == T_SANDBOX():
            if method == "exec":
                if not args or not isinstance(args[0].value, IdentExpr) or args[0].value.name not in self.tools:
                    raise TypeCheckError("sb.exec requires a declared tool as first argument", span=span, source=self.source)
                tool = self.tools[args[0].value.name]
                return self._check_tool_call(tool, args[1:], span, sandbox_caps=obj_val.caps)
            if method in ("write", "delete", "mkdir"):
                if "fs.rw" not in obj_val.caps:
                    raise CapabilityError(
                        f"sandbox method '{method}' requires capability 'fs.rw', but sandbox only grants [{', '.join(sorted(obj_val.caps))}]",
                        span=span,
                        source=self.source,
                        expected="fs.rw",
                        actual=", ".join(sorted(obj_val.caps)),
                        fix_hint="grant 'fs.rw' in sandbox(caps = [fs.rw, ...]) or use read-only operations",
                    )
                for a in args:
                    self._check_expr(a.value)
                return TypedVal(T_BOOL, self.lattice.bottom)
            if method in ("read", "list"):
                if "fs.ro" not in obj_val.caps and "fs.rw" not in obj_val.caps:
                    raise CapabilityError(
                        f"sandbox method '{method}' requires 'fs.ro' or 'fs.rw'",
                        span=span,
                        source=self.source,
                    )
                for a in args:
                    self._check_expr(a.value)
                return TypedVal(T_STRING, self.lattice.bottom)
            raise TypeCheckError(f"unknown sandbox method '{method}'", span=span, source=self.source)

        # 3. Memory layer methods: facts.active(...), lessons.query(...), trace.append(...)
        if obj_val.layer_path is not None:
            mname, lname = obj_val.layer_path.split(".")
            layer = self.memories[mname].layers[lname]
            if method == "active":
                if layer.kind != "fact":
                    raise MemorySchemaError(
                        f"'.active(...)' is only valid on fact layers, not '{layer.kind}' layer '{layer.full_path}'",
                        span=span,
                        source=self.source,
                    )
                assert layer.schema_name is not None
                schema = self.schemas[layer.schema_name]
                # Validate filter predicates in a scope containing the fact schema's fields
                self._scopes.append({})
                try:
                    for fname, fty in schema.fields.items():
                        self._define_var(fname, TypedVal(fty, self.lattice.bottom), span)
                    for a in args:
                        self._check_expr(a.value)
                finally:
                    self._scopes.pop()
                return TypedVal(
                    T_LIST(MnType(schema.name)),
                    self.lattice.bottom,
                    read_layers=frozenset({layer.full_path}),
                    layer_path=layer.full_path,
                )

            if method == "query":
                if layer.kind not in ("lesson", "fact"):
                    raise MemorySchemaError(
                        f"'.query(...)' is only valid on fact or lesson layers, not '{layer.kind}' layer '{layer.full_path}'",
                        span=span,
                        source=self.source,
                    )
                for a in args:
                    av = self._check_expr(a.value)
                    if a.name == "top_k" and av.ty != T_INT:
                        raise TypeCheckError(f"top_k must be int, found {av.ty}", span=a.span, source=self.source)
                assert layer.schema_name is not None
                return TypedVal(
                    T_LIST(MnType(layer.schema_name)),
                    self.lattice.bottom,
                    read_layers=frozenset({layer.full_path}),
                    layer_path=layer.full_path,
                )

            if method == "append":
                if layer.kind != "episode":
                    raise MemoryAccessError(
                        f"'.append(...)' is only valid on episode layers; use assert/supersede on '{layer.kind}' layer '{layer.full_path}'",
                        span=span,
                        source=self.source,
                    )
                prov = self.episode_provenance.get(layer.full_path, self.lattice.bottom)
                for a in args:
                    av = self._check_expr(a.value)
                    prov = self.lattice.join(prov, av.prov, span=a.span, source=self.source)
                self.episode_provenance[layer.full_path] = prov
                return TypedVal(
                    T_REF("Episode"),
                    prov,
                    layer_path=layer.full_path,
                    read_layers=frozenset({layer.full_path}),
                )

            raise TypeCheckError(
                f"unknown method '{method}' on memory layer '{layer.full_path}'",
                span=span,
                source=self.source,
            )

        # Generic method fallback on string/list/view
        arg_vals = [self._check_expr(a.value) for a in args]
        return TypedVal(T_ANY, self.lattice.join_all([obj_val.prov, *(v.prov for v in arg_vals)]))

    def _agent_can_read(self, agent: AgentInfo, layer_path: str) -> bool:
        if layer_path in agent.reads:
            return True
        mem_name = layer_path.split(".")[0]
        return mem_name in agent.reads

    def _agent_can_write(self, agent: AgentInfo, layer_path: str) -> bool:
        if layer_path in agent.writes:
            return True
        mem_name = layer_path.split(".")[0]
        return mem_name in agent.writes

    def _check_tool_call(
        self,
        tool: ToolInfo,
        args: list[Arg],
        span: Span,
        *,
        sandbox_caps: frozenset[str] | None = None,
    ) -> TypedVal:
        if self._in_declassify:
            raise PurityError(
                f"pure declassify guard cannot invoke tool '{tool.name}'",
                span=span,
                source=self.source,
            )
        if sandbox_caps is None:
            if not self._active_sandboxes:
                raise CapabilityError(
                    f"tool '{tool.name}' requires capabilities [{', '.join(sorted(tool.caps))}] but no active sandbox is in scope",
                    span=span,
                    source=self.source,
                    expected=f"active sandbox with [{', '.join(sorted(tool.caps))}]",
                    actual="no active sandbox",
                    fix_hint=f"invoke '{tool.name}' inside 'using sb = sandbox(caps = [{', '.join(sorted(tool.caps))}], ...) {{ ... }}'",
                )
            sandbox_caps = self._active_sandboxes[-1][1]

        missing = [c for c in tool.caps if not self._cap_satisfied(c, sandbox_caps)]
        if missing:
            raise CapabilityError(
                f"tool '{tool.name}' requires capability [{', '.join(sorted(missing))}], not granted by sandbox [{', '.join(sorted(sandbox_caps))}]",
                span=span,
                source=self.source,
                expected=", ".join(sorted(tool.caps)),
                actual=", ".join(sorted(sandbox_caps)),
                fix_hint=f"grant {', '.join(sorted(missing))} in sandbox(caps = [...]) or avoid calling '{tool.name}'",
            )

        arg_vals = [self._check_expr(a.value) for a in args]
        if len(arg_vals) != len(tool.params):
            raise TypeCheckError(
                f"tool '{tool.name}' expects {len(tool.params)} argument(s), got {len(arg_vals)}",
                span=span,
                source=self.source,
            )
        prov = self.lattice.bottom
        for a, av, (pname, pty, pprov) in zip(args, arg_vals, tool.params):
            self._check_assignable(pty, pprov, av, a.span, context=f"argument '{pname}' of tool '{tool.name}'")
            prov = self.lattice.join(prov, av.prov)
        return TypedVal(tool.return_type, prov)

    @staticmethod
    def _cap_satisfied(required: str, granted: frozenset[str]) -> bool:
        if required in granted:
            return True
        # fs.rw subsumes fs.ro
        if required == "fs.ro" and "fs.rw" in granted:
            return True
        return False

    def _check_user_call(self, fn: CallableInfo, args: list[Arg], span: Span) -> TypedVal:
        if self._in_declassify and fn.effects:
            raise PurityError(
                f"pure declassify guard cannot call effectful function '{fn.name}' (effects: [{', '.join(sorted(fn.effects))}])",
                span=span,
                source=self.source,
                fix_hint="declassify guards must only call pure deterministic helpers",
            )
        missing_effs = fn.effects - self._allowed_effects
        if missing_effs:
            raise UnhandledEffectError(
                f"calling '{fn.name}' requires effect(s) [{', '.join(sorted(missing_effs))}] not declared in enclosing signature",
                span=span,
                source=self.source,
                expected=f"effects [{', '.join(sorted(fn.effects))}]",
                actual=f"effects [{', '.join(sorted(self._allowed_effects))}]",
                fix_hint=f"add '{', '.join(sorted(missing_effs))}' to the enclosing function/workflow effects clause",
            )
        if len(args) != len(fn.params):
            raise TypeCheckError(
                f"function '{fn.name}' expects {len(fn.params)} argument(s), got {len(args)}",
                span=span,
                source=self.source,
            )

        # Single-level version polymorphism substitution map (e.g. v -> v1, r -> r0)
        subst: dict[str, str] = {}
        arg_vals: list[TypedVal] = []
        arg_provs: list[str] = []
        vparam_set = set(fn.version_params)

        for a, (pname, pty, pprov) in zip(args, fn.params):
            av = self._check_expr(a.value)
            self._consume_if_affine(a.value, av, context=f"call to '{fn.name}'")
            arg_vals.append(av)
            arg_provs.append(av.prov)
            self._unify_version_type(pty, av.ty, vparam_set, subst, a.span, context=f"argument '{pname}' of '{fn.name}'")
            if pprov is not None:
                if not self.lattice.leq(av.prov, pprov, span=a.span, source=self.source):
                    raise CompactionSafetyError(
                        f"argument '{pname}' to '{fn.name}' has provenance '{av.prov}', exceeding allowed '{pprov}'",
                        span=a.span,
                        source=self.source,
                        expected=f"<= {pprov}",
                        actual=av.prov,
                    )

        ret_ty = self._subst_type(fn.return_type, subst)
        if fn.kind == "declassify":
            assert fn.return_prov is not None
            return TypedVal(ret_ty, fn.return_prov)
        ret_prov = fn.return_prov if fn.return_prov is not None else self.lattice.join_all(arg_provs)
        return TypedVal(ret_ty, ret_prov)

    def _unify_version_type(
        self,
        expected: MnType,
        actual: MnType,
        vparams: set[str],
        subst: dict[str, str],
        span: Span,
        *,
        context: str,
    ) -> None:
        if expected == T_ANY or actual == T_ANY:
            return
        if expected.name != actual.name or len(expected.args) != len(actual.args):
            raise TypeCheckError(
                f"type mismatch in {context}: expected {expected}, found {actual}",
                span=span,
                source=self.source,
                expected=str(expected),
                actual=str(actual),
            )
        for ea, aa in zip(expected.args, actual.args):
            if ea.name in vparams and not ea.args:
                if ea.name in subst:
                    if subst[ea.name] != aa.name:
                        raise VersionMismatchError(
                            f"version parameter '{ea.name}' bound to '{subst[ea.name]}' conflicts with '{aa.name}' in {context}",
                            span=span,
                            source=self.source,
                            expected=subst[ea.name],
                            actual=aa.name,
                        )
                else:
                    subst[ea.name] = aa.name
            else:
                self._unify_version_type(ea, aa, vparams, subst, span, context=context)

    def _subst_type(self, ty: MnType, subst: dict[str, str]) -> MnType:
        if ty.name in subst and not ty.args:
            return MnType(subst[ty.name])
        if not ty.args:
            return ty
        return MnType(ty.name, tuple(self._subst_type(a, subst) for a in ty.args))

    # ------------------------------------------------------------------
    # Built-in domain primitive checks
    # ------------------------------------------------------------------

    def _check_builtin_pin(self, args: list[Arg], span: Span) -> TypedVal:
        if len(args) != 1:
            raise TypeCheckError("pin() expects exactly 1 rule layer argument", span=span, source=self.source)
        tv = self._check_expr(args[0].value)
        if tv.layer_path is None:
            raise TypeCheckError("pin() argument must be a memory rule layer (e.g. LabMem.rules)", span=args[0].span, source=self.source)
        mname, lname = tv.layer_path.split(".")
        layer = self.memories[mname].layers[lname]
        if layer.kind != "rule":
            raise MemoryAccessError(
                f"pin() only applies to rule layers, not '{layer.kind}' layer '{layer.full_path}'",
                span=args[0].span,
                source=self.source,
            )
        rver = self._fresh_rule_ver()
        self._active_pinned_rules[layer.full_path] = rver
        return TypedVal(
            ty=T_PINNED(rver),
            prov=self.lattice.bottom,
            pinned_layer=layer.full_path,
            pinned_version=rver,
            read_layers=frozenset({layer.full_path}),
        )

    def _check_builtin_fork(self, args: list[Arg], span: Span) -> TypedVal:
        if len(args) != 1:
            raise TypeCheckError("fork() expects 1 workspace/memory/snapshot argument", span=span, source=self.source)
        tv = self._check_expr(args[0].value)
        ver = self._fresh_state_ver()
        return TypedVal(T_SNAPSHOT(ver), tv.prov, memory_name=tv.memory_name)

    def _check_builtin_commit(self, args: list[Arg], span: Span) -> TypedVal:
        if len(args) != 1:
            raise TypeCheckError("commit() expects 1 sandbox handle", span=span, source=self.source)
        tv = self._check_expr(args[0].value)
        if tv.ty != T_SANDBOX():
            raise TypeCheckError(
                f"commit() expects a Sandbox handle, found {tv.ty}",
                span=args[0].span,
                source=self.source,
                expected="Sandbox",
                actual=str(tv.ty),
            )
        ver = self._fresh_state_ver()
        return TypedVal(T_SNAPSHOT(ver), tv.prov)

    def _check_builtin_pending(self, args: list[Arg], span: Span) -> TypedVal:
        if len(args) != 1:
            raise TypeCheckError("pending() expects 1 sandbox handle", span=span, source=self.source)
        tv = self._check_expr(args[0].value)
        if tv.ty != T_SANDBOX():
            raise TypeCheckError(f"pending() expects Sandbox, found {tv.ty}", span=args[0].span, source=self.source)
        return TypedVal(T_PENDING, tv.prov)

    def _check_builtin_split(self, args: list[Arg], span: Span) -> TypedVal:
        if len(args) != 2:
            raise TypeCheckError("split() expects (budget, ratio)", span=span, source=self.source)
        bv = self._check_expr(args[0].value)
        rv = self._check_expr(args[1].value)
        if bv.ty != T_BUDGET:
            raise TypeCheckError(f"split() first argument must be Budget, found {bv.ty}", span=args[0].span, source=self.source)
        if rv.ty not in (T_FLOAT, T_INT):
            raise TypeCheckError(f"split() ratio must be float, found {rv.ty}", span=args[1].span, source=self.source)
        self._consume_if_affine(args[0].value, bv, context="split()")
        return TypedVal(T_TUPLE(T_BUDGET, T_BUDGET), bv.prov)

    def _check_builtin_join_budget(self, args: list[Arg], span: Span) -> TypedVal:
        if len(args) != 2:
            raise TypeCheckError("join_budget() expects 2 Budget arguments", span=span, source=self.source)
        b1 = self._check_expr(args[0].value)
        b2 = self._check_expr(args[1].value)
        if b1.ty != T_BUDGET or b2.ty != T_BUDGET:
            raise TypeCheckError("join_budget() requires two Budget values", span=span, source=self.source)
        self._consume_if_affine(args[0].value, b1, context="join_budget()")
        self._consume_if_affine(args[1].value, b2, context="join_budget()")
        return TypedVal(T_BUDGET, self.lattice.join(b1.prov, b2.prov))

    def _check_builtin_merge(self, args: list[Arg], span: Span) -> TypedVal:
        # merge(base, cand, proof) or keyword args base=..., cand=..., proof=...
        pos, kw = self._split_args(args)
        base_arg = kw.get("base") or (pos[0] if len(pos) > 0 else None)
        cand_arg = kw.get("cand") or (pos[1] if len(pos) > 1 else None)
        proof_arg = kw.get("proof") or (pos[2] if len(pos) > 2 else None)
        rules_arg = kw.get("rules")
        if base_arg is None or cand_arg is None or proof_arg is None:
            raise TypeCheckError("merge() requires (base, cand, proof)", span=span, source=self.source)
        base_v = self._check_expr(base_arg.value)
        cand_v = self._check_expr(cand_arg.value)
        proof_v = self._check_expr(proof_arg.value)
        rules_v = self._check_expr(rules_arg.value) if rules_arg is not None else None
        self._verify_witness_match(cand_v, proof_v, rules_v, base_v.memory_name, span, op_name="merge")
        return TypedVal(T_BOOL, self.lattice.bottom)

    def _check_builtin_promote(self, args: list[Arg], span: Span) -> TypedVal:
        pos, kw = self._split_args(args)
        cand_arg = kw.get("cand") or (pos[0] if len(pos) > 0 else None)
        proof_arg = kw.get("proof") or (pos[1] if len(pos) > 1 else None)
        rules_arg = kw.get("rules")
        if cand_arg is None or proof_arg is None:
            raise TypeCheckError("promote() requires (cand, proof)", span=span, source=self.source)
        cand_v = self._check_expr(cand_arg.value)
        proof_v = self._check_expr(proof_arg.value)
        rules_v = self._check_expr(rules_arg.value) if rules_arg is not None else None
        self._verify_witness_match(cand_v, proof_v, rules_v, cand_v.memory_name, span, op_name="promote")
        return TypedVal(T_BOOL, self.lattice.bottom)

    def _verify_witness_match(
        self,
        cand_v: TypedVal,
        proof_v: TypedVal,
        rules_v: TypedVal | None,
        mem_name: str | None,
        span: Span,
        *,
        op_name: str,
    ) -> None:
        if cand_v.ty.name != "Snapshot" or len(cand_v.ty.args) != 1:
            raise TypeCheckError(
                f"{op_name}() candidate must be Snapshot<v>, found {cand_v.ty}",
                span=span,
                source=self.source,
            )
        if proof_v.ty.name != "Witness" or len(proof_v.ty.args) != 2:
            raise TypeCheckError(
                f"{op_name}() proof must be Witness<v, r>, found {proof_v.ty}",
                span=span,
                source=self.source,
            )
        cand_sym = cand_v.ty.args[0].name
        proof_v_sym = proof_v.ty.args[0].name
        proof_r_sym = proof_v.ty.args[1].name
        if cand_sym != proof_v_sym:
            raise VersionMismatchError(
                f"{op_name}() rejected stale witness: candidate has version '{cand_sym}', but proof certifies '{proof_v_sym}'",
                span=span,
                source=self.source,
                expected=f"Witness<{cand_sym}, {proof_r_sym}>",
                actual=f"Witness<{proof_v_sym}, {proof_r_sym}>",
                fix_hint="re-run verification on the latest candidate snapshot to obtain a fresh Witness",
            )
        expected_r: str | None = None
        if rules_v is not None and rules_v.ty.name == "Pinned" and rules_v.ty.args:
            expected_r = rules_v.ty.args[0].name
        elif mem_name is not None:
            for lp, rsym in self._active_pinned_rules.items():
                if lp.startswith(f"{mem_name}."):
                    expected_r = rsym
        if expected_r is not None and proof_r_sym != expected_r:
            raise VersionMismatchError(
                f"{op_name}() rejected rule version mismatch: active pinned rules are '{expected_r}', but witness certifies '{proof_r_sym}'",
                span=span,
                source=self.source,
                expected=f"Witness<{cand_sym}, {expected_r}>",
                actual=f"Witness<{proof_v_sym}, {proof_r_sym}>",
                fix_hint="re-verify the candidate against the latest pinned rules",
            )

    def _check_builtin_diff(self, args: list[Arg], span: Span) -> TypedVal:
        if len(args) < 2:
            raise TypeCheckError("diff() expects at least 2 arguments", span=span, source=self.source)
        vals = [self._check_expr(a.value) for a in args]
        return TypedVal(T_DIFF, self.lattice.join_all(v.prov for v in vals))

    def _check_builtin_distill(self, args: list[Arg], span: Span) -> TypedVal:
        if len(args) < 2:
            raise TypeCheckError("distill() expects (episode_or_source, target_lesson_layer)", span=span, source=self.source)
        src_v = self._check_expr(args[0].value)
        tgt_v = self._check_expr(args[1].value)
        if tgt_v.layer_path is None:
            raise MemoryAccessError("distill() target must be a lesson memory layer", span=args[1].span, source=self.source)
        mname, lname = tgt_v.layer_path.split(".")
        layer = self.memories[mname].layers[lname]
        if layer.kind != "lesson":
            raise MemoryAccessError(
                f"distill() target must be a lesson layer, found '{layer.kind}' layer '{layer.full_path}'",
                span=args[1].span,
                source=self.source,
            )
        for extra in args[2:]:
            self._check_expr(extra.value)
        assert layer.schema_name is not None
        return TypedVal(T_LIST(MnType(layer.schema_name)), src_v.prov)

    def _check_builtin_decay(self, args: list[Arg], span: Span) -> TypedVal:
        if not args:
            raise TypeCheckError("decay() expects a lesson memory layer", span=span, source=self.source)
        lv = self._check_expr(args[0].value)
        if lv.layer_path is None:
            raise MemoryAccessError("decay() target must be a lesson memory layer", span=args[0].span, source=self.source)
        mname, lname = lv.layer_path.split(".")
        if self.memories[mname].layers[lname].kind != "lesson":
            raise MemoryAccessError("decay() only applies to lesson layers", span=args[0].span, source=self.source)
        for extra in args[1:]:
            self._check_expr(extra.value)
        return TypedVal(T_INT, self.lattice.bottom)

    def _check_builtin_expand(self, args: list[Arg], span: Span) -> TypedVal:
        """Static check for expand(fact_or_layer[, query, top_k = k]) two-tier source drill-down."""
        if not args:
            raise TypeCheckError("expand() expects a fact layer, fact list, or fact ref", span=span, source=self.source)
        target_v = self._check_expr(args[0].value)
        read_layers: set[str] = set(target_v.read_layers)
        prov = target_v.prov
        if target_v.layer_path is not None:
            read_layers.add(target_v.layer_path)
            mname = target_v.layer_path.split(".")[0]
            if mname in self.memories:
                for linfo in self.memories[mname].layers.values():
                    if linfo.kind == "episode":
                        ep_prov = self.episode_provenance.get(linfo.full_path, self.lattice.bottom)
                        prov = self.lattice.join(prov, ep_prov, span=span, source=self.source)
        for extra in args[1:]:
            av = self._check_expr(extra.value)
            if extra.name == "top_k" and av.ty != T_INT:
                raise TypeCheckError(f"expand() top_k must be int, found {av.ty}", span=extra.span, source=self.source)
            prov = self.lattice.join(prov, av.prov, span=extra.span, source=self.source)
        return TypedVal(T_LIST(MnType("Evidence")), prov, read_layers=frozenset(read_layers))

    # ------------------------------------------------------------------
    # Memory view, compact, perform, sandbox, parallel, algebra exprs
    # ------------------------------------------------------------------

    def _check_view_expr(self, expr: ViewExpr) -> TypedVal:
        valid_clauses = {"must", "recall", "facts", "evidence", "tenant", "strip", "budget"}
        read_layers: set[str] = set()
        pinned_ver: str | None = None
        seen_fact_schemas: set[str] = set()
        strip_fields: list[tuple[str, Span]] = []

        for clause in expr.clauses:
            if clause.name not in valid_clauses:
                raise MemorySchemaError(
                    f"unknown view clause '{clause.name}'",
                    span=clause.span,
                    source=self.source,
                    expected=", ".join(sorted(valid_clauses)),
                    actual=clause.name,
                )
            cv = self._check_expr(clause.value)
            read_layers |= set(cv.read_layers)
            if clause.name == "must":
                if cv.pinned_version is not None:
                    pinned_ver = cv.pinned_version
                if cv.pinned_layer is not None:
                    read_layers.add(cv.pinned_layer)
            elif clause.name == "facts":
                if cv.ty.name == "List" and cv.ty.args:
                    seen_fact_schemas.add(cv.ty.args[0].name)
            elif clause.name == "budget":
                if cv.ty != T_INT:
                    raise TypeCheckError(f"view budget must be int, found {cv.ty}", span=clause.value.span, source=self.source)
            elif clause.name == "strip":
                if isinstance(clause.value, ListLit):
                    for el in clause.value.elements:
                        if isinstance(el, StringLit):
                            strip_fields.append((el.value, el.span))
                elif cv.ty != T_LIST(T_STRING):
                    raise TypeCheckError("view strip clause must be a list of field names", span=clause.value.span, source=self.source)

        # Validate strip fields against referenced fact schemas (or standard metadata names)
        standard_meta = {"author", "rationale", "provenance", "source", "branch", "identity"}
        if strip_fields and seen_fact_schemas:
            allowed_fields = set(standard_meta)
            for sname in seen_fact_schemas:
                if sname in self.schemas:
                    allowed_fields |= set(self.schemas[sname].fields.keys())
            for fname, fspan in strip_fields:
                if fname not in allowed_fields:
                    raise MemorySchemaError(
                        f"view strip field '{fname}' does not exist in referenced schema(s) [{', '.join(sorted(seen_fact_schemas))}]",
                        span=fspan,
                        source=self.source,
                        expected=", ".join(sorted(allowed_fields)),
                        actual=fname,
                    )

        return TypedVal(
            ty=T_VIEW,
            prov=self.lattice.bottom,
            pinned_version=pinned_ver,
            read_layers=frozenset(read_layers),
        )

    def _check_compact_expr(self, expr: CompactExpr) -> TypedVal:
        src_v = self._check_expr(expr.source)
        preserved_layers: set[str] = set()
        prov = src_v.prov
        for p_expr in expr.preserving:
            pv = self._check_expr(p_expr)
            if pv.layer_path is not None:
                preserved_layers.add(pv.layer_path)
            if pv.pinned_layer is not None:
                preserved_layers.add(pv.pinned_layer)
            prov = self.lattice.join(prov, pv.prov, span=p_expr.span, source=self.source)

        # Determine which pinned rule layers must be preserved
        required_rules: set[str] = set()
        if src_v.memory_name is not None:
            mem = self.memories[src_v.memory_name]
            for layer in mem.layers.values():
                if layer.kind == "rule" and layer.pinned:
                    required_rules.add(layer.full_path)
        else:
            # Check all pinned rules in declared memories
            for mem in self.memories.values():
                for layer in mem.layers.values():
                    if layer.kind == "rule" and layer.pinned:
                        required_rules.add(layer.full_path)

        missing_rules = sorted(required_rules - preserved_layers)
        if missing_rules:
            raise CompactionSafetyError(
                f"compact() must preserve all pinned rule layer(s) in scope; missing: {', '.join(missing_rules)}",
                span=expr.span,
                source=self.source,
                expected=f"preserving [{', '.join(missing_rules)}]",
                actual=f"preserving [{', '.join(sorted(preserved_layers))}]",
                fix_hint=f"add 'preserving [{', '.join(missing_rules)}]' to compact(...)",
            )

        return TypedVal(T_STRING, prov)

    def _check_perform_expr(self, expr: PerformExpr) -> TypedVal:
        if self._in_declassify:
            raise PurityError(
                f"pure declassify guard cannot perform effect '{expr.effect}'",
                span=expr.span,
                source=self.source,
            )
        if expr.effect not in self._allowed_effects:
            raise UnhandledEffectError(
                f"effect '{expr.effect}' performed without being declared in enclosing 'effects [...]' clause",
                span=expr.span,
                source=self.source,
                expected=f"effects [..., {expr.effect}]",
                actual=f"effects [{', '.join(sorted(self._allowed_effects))}]",
                fix_hint=f"declare 'effects [{expr.effect}]' on the enclosing function or workflow",
            )
        for a in expr.args:
            self._check_expr(a.value)
        # Human decisions are bottom-trust (@Trusted) because they come from an authorized human gate
        if expr.effect == "AskHuman":
            return TypedVal(MnType("Decision"), self.lattice.bottom)
        return TypedVal(T_ANY, self.lattice.bottom)

    def _check_sandbox_expr(self, expr: SandboxExpr) -> TypedVal:
        pos, kw = self._split_args(expr.args)
        caps: set[str] = set()
        caps_arg = kw.get("caps") or (pos[0] if pos else None)
        if caps_arg is None or not isinstance(caps_arg.value, ListLit):
            raise CapabilityError(
                "sandbox() must explicitly declare capability subset caps = [...]",
                span=expr.span,
                source=self.source,
                expected="caps = [fs.ro | fs.rw, net.deny, sim.exec]",
                actual="missing or non-list caps",
            )
        for cap_expr in caps_arg.value.elements:
            cap_str = self._extract_dotted_name(cap_expr)
            if cap_str is None:
                raise CapabilityError(
                    "sandbox capability entry must be a dotted identifier (e.g. fs.ro, fs.rw, net.deny, sim.exec)",
                    span=cap_expr.span,
                    source=self.source,
                )
            caps.add(cap_str)

        budget_arg = kw.get("budget") or (pos[1] if len(pos) > 1 else None)
        if budget_arg is not None:
            bv = self._check_expr(budget_arg.value)
            if bv.ty != T_BUDGET:
                raise TypeCheckError(
                    f"sandbox budget must be Budget, found {bv.ty}",
                    span=budget_arg.span,
                    source=self.source,
                )
            self._consume_if_affine(budget_arg.value, bv, context="sandbox(budget = ...)")

        return TypedVal(T_SANDBOX(), self.lattice.bottom, is_scoped=True, scoped_kind="sandbox", caps=frozenset(caps))

    def _extract_dotted_name(self, expr: Expr) -> str | None:
        if isinstance(expr, IdentExpr):
            return expr.name
        if isinstance(expr, FieldAccessExpr):
            prefix = self._extract_dotted_name(expr.obj)
            if prefix is not None:
                return f"{prefix}.{expr.field}"
        return None

    def _check_assert_expr(self, expr: AssertExpr) -> TypedVal:
        if len(expr.args) < 2:
            raise TypeCheckError("assert() expects (memory_layer, item)", span=expr.span, source=self.source)
        layer_v = self._check_expr(expr.args[0].value)
        item_v = self._check_expr(expr.args[1].value)
        for extra in expr.args[2:]:
            self._check_expr(extra.value)
        if layer_v.layer_path is None:
            raise MemoryAccessError("assert() first argument must be a memory layer", span=expr.args[0].span, source=self.source)
        mname, lname = layer_v.layer_path.split(".")
        layer = self.memories[mname].layers[lname]

        if self.memories[mname].region == "tenant" and layer.kind in ("fact", "lesson"):
            has_tenant_kw = any(a.name == "tenant" for a in expr.args[2:])
            if not has_tenant_kw:
                raise MemoryAccessError(
                    f"assert() into tenant-isolated memory '{layer.full_path}' requires an explicit 'tenant = ...' argument",
                    span=expr.span,
                    source=self.source,
                    expected="assert(layer, item, tenant = principal_or_id)",
                    actual="missing tenant argument",
                    fix_hint="pass 'tenant = \"alice\"' or 'tenant = caller' so the record cannot leak into shared memory",
                )

        if layer.kind == "rule":
            if not self.lattice.leq(item_v.prov, self.lattice.bottom, span=expr.args[1].span, source=self.source):
                raise MemoryAccessError(
                    f"cannot assert non-{self.lattice.bottom} item ('{item_v.prov}') into pinned rule layer '{layer.full_path}'",
                    span=expr.args[1].span,
                    source=self.source,
                    expected=self.lattice.bottom,
                    actual=item_v.prov,
                )
            return TypedVal(T_REF("Rule"), self.lattice.bottom)

        if layer.kind in ("fact", "lesson"):
            assert layer.schema_name is not None
            if item_v.ty.name != layer.schema_name and item_v.ty != T_ANY:
                raise MemorySchemaError(
                    f"layer '{layer.full_path}' expects schema '{layer.schema_name}', found '{item_v.ty}'",
                    span=expr.args[1].span,
                    source=self.source,
                    expected=layer.schema_name,
                    actual=str(item_v.ty),
                )
            if layer.on_write_max_prov is not None:
                if not self.lattice.leq(item_v.prov, layer.on_write_max_prov, span=expr.args[1].span, source=self.source):
                    raise MemoryAccessError(
                        f"on_write guard on '{layer.full_path}' requires provenance <= {layer.on_write_max_prov}, found '{item_v.prov}'",
                        span=expr.args[1].span,
                        source=self.source,
                        expected=f"<= {layer.on_write_max_prov}",
                        actual=item_v.prov,
                        fix_hint=f"pass the item through a pure 'declassify' guard to lift it to {layer.on_write_max_prov}",
                    )
            return TypedVal(T_REF(layer.schema_name), item_v.prov)

        raise MemoryAccessError(
            f"assert() is not supported on '{layer.kind}' layer '{layer.full_path}'",
            span=expr.args[0].span,
            source=self.source,
        )

    def _check_supersede_expr(self, expr: SupersedeExpr) -> TypedVal:
        if len(expr.args) < 3:
            raise TypeCheckError("supersede() expects (fact_layer, old_ref, new_item)", span=expr.span, source=self.source)
        layer_v = self._check_expr(expr.args[0].value)
        self._check_expr(expr.args[1].value)
        item_v = self._check_expr(expr.args[2].value)
        for extra in expr.args[3:]:
            self._check_expr(extra.value)
        if layer_v.layer_path is None:
            raise MemoryAccessError("supersede() first argument must be a memory layer", span=expr.args[0].span, source=self.source)
        mname, lname = layer_v.layer_path.split(".")
        layer = self.memories[mname].layers[lname]
        if layer.kind == "rule" and layer.pinned:
            raise MemoryAccessError(
                f"cannot supersede pinned rule layer '{layer.full_path}'",
                span=expr.span,
                source=self.source,
            )
        if layer.kind != "fact":
            raise MemoryAccessError(
                f"supersede() only applies to fact layers, found '{layer.kind}'",
                span=expr.args[0].span,
                source=self.source,
            )
        assert layer.schema_name is not None
        if item_v.ty.name != layer.schema_name and item_v.ty != T_ANY:
            raise MemorySchemaError(
                f"supersede() on '{layer.full_path}' expects '{layer.schema_name}', found '{item_v.ty}'",
                span=expr.args[2].span,
                source=self.source,
            )
        if layer.on_write_max_prov is not None:
            if not self.lattice.leq(item_v.prov, layer.on_write_max_prov, span=expr.args[2].span, source=self.source):
                raise MemoryAccessError(
                    f"on_write guard on '{layer.full_path}' requires provenance <= {layer.on_write_max_prov}, found '{item_v.prov}'",
                    span=expr.args[2].span,
                    source=self.source,
                )
        return TypedVal(T_REF(layer.schema_name), item_v.prov)

    def _check_retract_expr(self, expr: RetractExpr) -> TypedVal:
        if len(expr.args) < 2:
            raise TypeCheckError("retract() expects (layer, ref[, reason])", span=expr.span, source=self.source)
        layer_v = self._check_expr(expr.args[0].value)
        for a in expr.args[1:]:
            self._check_expr(a.value)
        if layer_v.layer_path is None:
            raise MemoryAccessError("retract() first argument must be a memory layer", span=expr.args[0].span, source=self.source)
        mname, lname = layer_v.layer_path.split(".")
        layer = self.memories[mname].layers[lname]
        if layer.kind == "rule" and layer.pinned:
            raise MemoryAccessError(
                f"cannot retract pinned rule layer '{layer.full_path}'",
                span=expr.span,
                source=self.source,
                fix_hint="pinned rules are immutable invariants and cannot be retracted",
            )
        return TypedVal(T_BOOL, self.lattice.bottom)

    def _check_parallel_expr(self, expr: ParallelExpr) -> TypedVal:
        if self._in_declassify:
            raise PurityError("parallel execution is forbidden inside pure declassify guards", span=expr.span, source=self.source)
        seen_names: set[str] = set()
        branch_types: list[MnType] = []
        branch_provs: list[str] = []
        prev_in_parallel = self._in_parallel
        prev_siblings = dict(self._sibling_privates)
        self._in_parallel = True
        self._sibling_privates = {}

        # Note: affine budgets consumed in one branch remain consumed in sibling branches!
        try:
            for branch in expr.branches:
                if branch.name in seen_names:
                    raise TypeCheckError(
                        f"duplicate parallel branch name '{branch.name}'",
                        span=branch.span,
                        source=self.source,
                    )
                seen_names.add(branch.name)
                self._region_stack.append(f"parallel:{branch.name}")
                try:
                    res = self._check_block(branch.body)
                    if res is not None and res.is_scoped:
                        raise ResourceEscapeError(
                            f"scoped resource '{res.var_name or res.scoped_kind}' cannot escape parallel branch '{branch.name}'",
                            span=branch.span,
                            source=self.source,
                        )
                    branch_types.append(res.ty if res is not None else T_VOID)
                    branch_provs.append(res.prov if res is not None else self.lattice.bottom)
                finally:
                    self._region_stack.pop()
        finally:
            self._in_parallel = prev_in_parallel
            self._sibling_privates = prev_siblings

        return TypedVal(
            ty=T_TUPLE(*branch_types),
            prov=self.lattice.join_all(branch_provs),
        )

    # ------------------------------------------------------------------
    # Assignability & Non-Amplification Checks
    # ------------------------------------------------------------------

    def _check_assignable(
        self,
        expected_ty: MnType,
        expected_prov: str | None,
        actual: TypedVal,
        span: Span,
        *,
        context: str,
        source_expr: Expr | None = None,
    ) -> None:
        if expected_ty != T_ANY and actual.ty != T_ANY:
            if not self._types_compatible(expected_ty, actual.ty):
                raise TypeCheckError(
                    f"type mismatch in {context}: expected {expected_ty}, found {actual.ty}",
                    span=span,
                    source=self.source,
                    expected=str(expected_ty),
                    actual=str(actual.ty),
                )
        if expected_prov is not None:
            if not self.lattice.leq(actual.prov, expected_prov, span=span, source=self.source):
                if isinstance(source_expr, CompactExpr):
                    raise CompactionSafetyError(
                        f"non-amplification violation in {context}: compact() output has provenance '{actual.prov}' and cannot be laundered to '{expected_prov}'",
                        span=span,
                        source=self.source,
                        expected=f"<= {expected_prov}",
                        actual=actual.prov,
                        fix_hint="pass the compacted summary through a pure 'declassify' guard to elevate trust",
                    )
                raise CompactionSafetyError(
                    f"provenance violation in {context}: cannot assign '{actual.prov}' value to '{expected_prov}' slot",
                    span=span,
                    source=self.source,
                    expected=f"<= {expected_prov}",
                    actual=actual.prov,
                    fix_hint="use a pure 'declassify' guard to validate and promote trust",
                )

    def _types_compatible(self, expected: MnType, actual: MnType) -> bool:
        if expected == actual or expected == T_ANY or actual == T_ANY:
            return True
        if expected == T_FLOAT and actual == T_INT:
            return True
        if expected.name == actual.name and len(expected.args) == len(actual.args):
            return all(self._types_compatible(e, a) for e, a in zip(expected.args, actual.args))
        return False

    @staticmethod
    def _split_args(args: list[Arg]) -> tuple[list[Arg], dict[str, Arg]]:
        pos: list[Arg] = []
        kw: dict[str, Arg] = {}
        for a in args:
            if a.name is not None:
                kw[a.name] = a
            else:
                pos.append(a)
        return pos, kw


def check_source(source: str, filename: str = "<input>") -> CheckResult:
    """Parse and statically verify Mnemo source code."""
    prog = parse_source(source, filename=filename)
    return TypeChecker(prog, source=source).check()
