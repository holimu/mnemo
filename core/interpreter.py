"""Mnemo VM: memory-first interpreter with transactional overlay, CoW sandboxes, and Durable Effect Replay."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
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
    LessonLayerDecl,
    LetStmt,
    ListLit,
    MemoryDecl,
    MetaAccessExpr,
    ParallelExpr,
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
    StructLit,
    SupersedeExpr,
    TenantExpr,
    ToolDecl,
    TupleLetStmt,
    TupleLit,
    UnaryExpr,
    UsingStmt,
    ViewExpr,
    WorkflowDecl,
)
from core.backends import (
    BaseMemoryBackend,
    InMemoryBackend,
    MarkdownVaultBackend,
    MemoryEdge,
    MemoryNode,
    SQLiteMemoryBackend,
    canonical_json,
)
from core.effects import CheckpointData, EffectPathStack, ExecutionJournal, SuspendExecution
from core.errors import (
    CapabilityError,
    MnemoRuntimeError,
    OnWriteRejectedError,
    SandboxAbortedError,
)
from core.gc import SemanticGC
from core.lattice import SecurityLattice
from core.memgraph import MemoryGraph, Principal, RenderedView
from core.parser import parse_source
from core.runtime import BaseEffectHandler, BaseModelProvider, DeterministicOfflineProvider
from core.sandbox import (
    BudgetHandle,
    DiffResult,
    SandboxHandle,
    SandboxManager,
    Snapshot,
    Witness,
    diff_snapshots,
)
from core.typechecker import CheckResult, TypeChecker


class _ReturnSignal(Exception):
    def __init__(self, value: RuntimeVal) -> None:
        self.value = value


@dataclass
class RuntimeVal:
    """Runtime value paired with out-of-band provenance and metadata."""

    value: Any
    provenance: str = "Trusted"
    meta: dict[str, Any] = field(default_factory=dict)

    def to_plain(self) -> Any:
        v = self.value
        if isinstance(v, RuntimeVal):
            return v.to_plain()
        if isinstance(v, list):
            return [x.to_plain() if isinstance(x, RuntimeVal) else x for x in v]
        if isinstance(v, tuple):
            return [x.to_plain() if isinstance(x, RuntimeVal) else x for x in v]
        if isinstance(v, dict):
            return {k: (val.to_plain() if isinstance(val, RuntimeVal) else val) for k, val in v.items()}
        if isinstance(v, (Snapshot, Witness, DiffResult, RenderedView, MemoryNode, BudgetHandle)):
            return v.to_dict()
        if isinstance(v, Principal):
            return {"tenant_id": v.tenant_id, "authenticated": v.authenticated, "name": v.name}
        if isinstance(v, PinnedRulesHandle):
            return {"layer": v.layer, "version_sym": v.version_sym, "rule_hash": v.rule_hash}
        if isinstance(v, AbortedBranchResult):
            return v.to_dict()
        return v


@dataclass(frozen=True)
class LayerHandle:
    memory_name: str
    layer_name: str
    layer_kind: str

    @property
    def full_path(self) -> str:
        return f"{self.memory_name}.{self.layer_name}"


@dataclass(frozen=True)
class MemorySpaceHandle:
    name: str


@dataclass(frozen=True)
class AgentHandle:
    name: str


@dataclass(frozen=True)
class PinnedRulesHandle:
    layer: str
    version_sym: str
    rule_hash: str
    rules: list[MemoryNode]


@dataclass(frozen=True)
class AbortedBranchResult:
    branch: str
    reason: str
    ok: bool = False
    aborted: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {"branch": self.branch, "reason": self.reason, "ok": False, "aborted": True}


@dataclass
class RunResult:
    status: str  # "ok" | "suspended"
    exit_code: int
    value: Any = None
    prints: list[str] = field(default_factory=list)
    trace: list[dict[str, Any]] = field(default_factory=list)
    checkpoint: CheckpointData | None = None
    open_sandboxes: int = 0
    live_agent_calls: int = 0
    replayed_agent_calls: int = 0
    snapshot_hash: str | None = None

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "ok": self.status == "ok",
            "status": self.status,
            "exit_code": self.exit_code,
            "value": self.value,
            "prints": list(self.prints),
            "open_sandboxes": self.open_sandboxes,
            "live_agent_calls": self.live_agent_calls,
            "replayed_agent_calls": self.replayed_agent_calls,
            "snapshot_hash": self.snapshot_hash,
        }
        if self.checkpoint is not None:
            out["suspended_key"] = self.checkpoint.suspended_key
            out["suspended_effect"] = self.checkpoint.suspended_effect
            out["suspended_payload"] = self.checkpoint.suspended_payload
        if self.trace:
            out["trace"] = list(self.trace)
        return out


class MnemoVM:
    """Executes statically verified Mnemo programs with durable effect replay."""

    def __init__(
        self,
        program: Program,
        check_result: CheckResult,
        *,
        source: str = "",
        source_path: str = "<input>",
        backend: BaseMemoryBackend | None = None,
        vault_backend: MarkdownVaultBackend | None = None,
        provider: BaseModelProvider | None = None,
        effect_handler: BaseEffectHandler | None = None,
        journal: ExecutionJournal | None = None,
        db_path: str | None = None,
        vault_path: str | None = None,
        trace_enabled: bool = False,
    ) -> None:
        self.program = program
        self.check_result = check_result
        self.lattice: SecurityLattice = check_result.lattice
        self.source = source
        self.source_path = source_path

        self.persistent_backend: BaseMemoryBackend = backend or InMemoryBackend()
        self.vault_backend = vault_backend
        self.base_graph = MemoryGraph(self.persistent_backend)
        self.graph: MemoryGraph = self.base_graph.clone_overlay()

        self.provider: BaseModelProvider = provider or DeterministicOfflineProvider()
        self.effect_handler = effect_handler
        self.journal: ExecutionJournal = journal or ExecutionJournal()
        self.db_path = db_path
        self.vault_path = vault_path
        self.trace_enabled = trace_enabled

        self.sandbox_manager = SandboxManager()
        self.effect_paths = EffectPathStack("main")

        # AST declaration indexes
        self._mem_decls: dict[str, MemoryDecl] = {}
        self._layer_decls: dict[str, Any] = {}
        self._agent_decls: dict[str, AgentDecl] = {}
        self._tool_decls: dict[str, ToolDecl] = {}
        self._func_decls: dict[str, FuncDecl | WorkflowDecl | DeclassifyDecl] = {}

        # Execution state
        self._scopes: list[dict[str, RuntimeVal]] = [{}]
        self._active_sandboxes: list[SandboxHandle] = []
        self._current_branch: str = "main"
        self._active_pinned_hashes: dict[str, str] = {}  # layer -> rule_hash
        self._rule_ver_seq: int = 0
        self._state_ver_seq: int = 0

        self.prints: list[str] = []
        self.trace: list[dict[str, Any]] = []
        self.live_agent_calls: int = 0
        self.replayed_agent_calls: int = 0

        self._index_declarations()

    def _index_declarations(self) -> None:
        for decl in self.program.declarations:
            if isinstance(decl, MemoryDecl):
                self._mem_decls[decl.name] = decl
                for layer in decl.layers:
                    self._layer_decls[f"{decl.name}.{layer.name}"] = layer
            elif isinstance(decl, AgentDecl):
                self._agent_decls[decl.name] = decl
            elif isinstance(decl, ToolDecl):
                self._tool_decls[decl.name] = decl
            elif isinstance(decl, (FuncDecl, WorkflowDecl, DeclassifyDecl)):
                self._func_decls[decl.name] = decl

    def _log(self, event: str, **fields: Any) -> None:
        self.trace.append({"event": event, **fields})

    def _seed_initial_memory_and_consts(self) -> None:
        # Evaluate top-level constants
        for decl in self.program.declarations:
            if isinstance(decl, ConstDecl):
                self._scopes[0][decl.name] = self._eval_expr(decl.value)

        # Seed initial pinned rules declared inline in memory blocks (idempotently)
        for decl in self.program.declarations:
            if isinstance(decl, MemoryDecl):
                for layer in decl.layers:
                    if isinstance(layer, RuleLayerDecl) and layer.initial_items:
                        full_path = f"{decl.name}.{layer.name}"
                        existing_payloads = {
                            canonical_json(n.payload) for n in self.graph.active_rules(full_path)
                        }
                        for expr in layer.initial_items:
                            val = self._eval_expr(expr)
                            if canonical_json(val.value) not in existing_payloads:
                                self.graph.assert_node(
                                    layer=full_path,
                                    layer_kind="rule",
                                    payload=val.value,
                                    provenance=self.lattice.bottom,
                                    region=decl.region,
                                )

    def run(
        self,
        *,
        workflow_name: str | None = None,
        entry_args: dict[str, Any] | None = None,
        checkpoint_path: str | Path | None = None,
    ) -> RunResult:
        # Find entry workflow
        workflows = [d for d in self.program.declarations if isinstance(d, WorkflowDecl)]
        if not workflows:
            raise MnemoRuntimeError("no workflow declaration found to execute")
        if workflow_name is not None:
            target = next((w for w in workflows if w.name == workflow_name), None)
            if target is None:
                raise MnemoRuntimeError(f"workflow '{workflow_name}' not found")
        else:
            target = next((w for w in workflows if w.name == "main"), workflows[0])

        self._seed_initial_memory_and_consts()
        base_hash = self.graph.snapshot_hash()
        self.effect_paths = EffectPathStack(target.name)

        raw_args = dict(entry_args or {})
        bound_args: list[RuntimeVal] = []
        for param in target.params:
            if param.name in raw_args:
                bound_args.append(self._coerce_entry_arg(param.type_expr, raw_args[param.name]))
            else:
                bound_args.append(self._default_entry_arg(param.type_expr, param.name))

        try:
            res_val = self._invoke_callable(target, bound_args)
            # Commit transactional overlay to persistent backends ONLY on clean completion!
            self.graph.flush_to(self.persistent_backend)
            if self.vault_backend is not None:
                self.graph.flush_to(self.vault_backend)
            return RunResult(
                status="ok",
                exit_code=0,
                value=res_val.to_plain(),
                prints=list(self.prints),
                trace=list(self.trace) if self.trace_enabled else [],
                open_sandboxes=self.sandbox_manager.open_sandboxes,
                live_agent_calls=self.live_agent_calls,
                replayed_agent_calls=self.replayed_agent_calls,
                snapshot_hash=self.graph.snapshot_hash(),
            )
        except SuspendExecution as susp:
            # Ensure zero sandbox leaks on suspend!
            self.sandbox_manager.close_all()
            ckpt = CheckpointData(
                source_path=str(self.source_path),
                workflow_name=target.name,
                entry_args=raw_args,
                journal=self.journal,
                base_snapshot_hash=base_hash,
                suspended_key=susp.effect_key,
                suspended_effect=susp.effect,
                suspended_payload=susp.payload,
                db_path=self.db_path,
                vault_path=self.vault_path,
                prior_agent_calls=self.live_agent_calls,
            )
            if checkpoint_path is not None:
                ckpt.save(checkpoint_path)
            self._log(
                "suspend",
                effect_key=susp.effect_key,
                effect=susp.effect,
                checkpoint=str(checkpoint_path) if checkpoint_path else None,
            )
            return RunResult(
                status="suspended",
                exit_code=3,
                value=None,
                prints=list(self.prints),
                trace=list(self.trace) if self.trace_enabled else [],
                checkpoint=ckpt,
                open_sandboxes=self.sandbox_manager.open_sandboxes,
                live_agent_calls=self.live_agent_calls,
                replayed_agent_calls=self.replayed_agent_calls,
                snapshot_hash=base_hash,
            )
        finally:
            self.sandbox_manager.close_all()

    def _coerce_entry_arg(self, texpr: Any, val: Any) -> RuntimeVal:
        tname = getattr(texpr, "name", "")
        if tname == "Budget":
            if isinstance(val, BudgetHandle):
                return RuntimeVal(val, self.lattice.bottom)
            if isinstance(val, dict):
                return RuntimeVal(
                    BudgetHandle(tokens=int(val.get("tokens", 4096)), calls=int(val.get("calls", 16))),
                    self.lattice.bottom,
                )
        if tname == "Principal":
            if isinstance(val, Principal):
                return RuntimeVal(val, self.lattice.bottom)
            if isinstance(val, dict):
                return RuntimeVal(
                    Principal(
                        tenant_id=val.get("tenant_id"),
                        authenticated=bool(val.get("authenticated", False)),
                        name=str(val.get("name", val.get("tenant_id") or "anonymous")),
                    ),
                    self.lattice.bottom,
                )
        return RuntimeVal(val, self.lattice.bottom)

    def _default_entry_arg(self, texpr: Any, name: str) -> RuntimeVal:
        tname = getattr(texpr, "name", "")
        if tname == "Budget":
            return RuntimeVal(BudgetHandle(tokens=4096, calls=16, label=name), self.lattice.bottom)
        if tname == "Principal":
            return RuntimeVal(Principal.anonymous(), self.lattice.bottom)
        if tname == "int":
            return RuntimeVal(0, self.lattice.bottom)
        if tname == "float":
            return RuntimeVal(0.0, self.lattice.bottom)
        if tname == "bool":
            return RuntimeVal(False, self.lattice.bottom)
        return RuntimeVal(f"default_{name}", self.lattice.bottom)

    # ------------------------------------------------------------------
    # Callable invocation & Blocks / Statements
    # ------------------------------------------------------------------

    def _invoke_callable(
        self,
        decl: FuncDecl | WorkflowDecl | DeclassifyDecl,
        args: list[RuntimeVal],
    ) -> RuntimeVal:
        self._scopes.append({})
        try:
            for p, val in zip(decl.params, args):
                self._scopes[-1][p.name] = val
            try:
                tail = self._eval_block(decl.body, push_scope=False)
                result = tail if tail is not None else RuntimeVal(None, self.lattice.bottom)
            except _ReturnSignal as ret:
                result = ret.value

            if isinstance(decl, DeclassifyDecl):
                # Lift provenance to declared target label after deterministic guard passes
                target_prov = decl.return_type.provenance or self.lattice.bottom
                result = RuntimeVal(result.value, target_prov, dict(result.meta))
                self._log("declassify", guard=decl.name, target_provenance=target_prov)
            return result
        finally:
            self._scopes.pop()

    def _eval_block(self, block: Block, *, push_scope: bool = True) -> RuntimeVal | None:
        if push_scope:
            self._scopes.append({})
        last: RuntimeVal | None = None
        try:
            for stmt in block.statements:
                last = self._eval_stmt(stmt)
            if block.tail_expr is not None:
                last = self._eval_expr(block.tail_expr)
            return last
        finally:
            if push_scope:
                self._scopes.pop()

    def _eval_stmt(self, stmt: Stmt) -> RuntimeVal | None:
        if isinstance(stmt, LetStmt):
            val = self._eval_expr(stmt.value)
            self._scopes[-1][stmt.name] = val
            return None

        if isinstance(stmt, TupleLetStmt):
            val = self._eval_expr(stmt.value)
            elems = val.value
            if not isinstance(elems, (tuple, list)) or len(elems) != len(stmt.names):
                raise MnemoRuntimeError(f"cannot unpack value into {len(stmt.names)} variables", span=stmt.span)
            for name, el in zip(stmt.names, elems):
                self._scopes[-1][name] = el if isinstance(el, RuntimeVal) else RuntimeVal(el, val.provenance)
            return None

        if isinstance(stmt, ConstStmt):
            self._scopes[-1][stmt.name] = self._eval_expr(stmt.value)
            return None

        if isinstance(stmt, AssignStmt):
            val = self._eval_expr(stmt.value)
            for scope in reversed(self._scopes):
                if stmt.target in scope:
                    scope[stmt.target] = val
                    return None
            raise MnemoRuntimeError(f"undefined variable '{stmt.target}'", span=stmt.span)

        if isinstance(stmt, UsingStmt):
            return self._eval_using_stmt(stmt)

        if isinstance(stmt, IfStmt):
            cond = self._eval_expr(stmt.condition)
            if bool(cond.value):
                return self._eval_block(stmt.then_block)
            if isinstance(stmt.else_branch, IfStmt):
                return self._eval_stmt(stmt.else_branch)
            if isinstance(stmt.else_branch, Block):
                return self._eval_block(stmt.else_branch)
            return None

        if isinstance(stmt, ForStmt):
            it_val = self._eval_expr(stmt.iterable)
            items = it_val.value if isinstance(it_val.value, (list, tuple)) else []
            for item in items:
                self._scopes.append({})
                try:
                    self._scopes[-1][stmt.var_name] = (
                        item if isinstance(item, RuntimeVal) else RuntimeVal(item, it_val.provenance)
                    )
                    self._eval_block(stmt.body, push_scope=False)
                finally:
                    self._scopes.pop()
            return None

        if isinstance(stmt, ReturnStmt):
            rv = self._eval_expr(stmt.value) if stmt.value is not None else RuntimeVal(None, self.lattice.bottom)
            raise _ReturnSignal(rv)

        if isinstance(stmt, RequiresStmt):
            cond = self._eval_expr(stmt.condition)
            if not bool(cond.value):
                msg = str(self._eval_expr(stmt.message).value) if stmt.message else "requires precondition failed"
                raise OnWriteRejectedError(msg, span=stmt.span, source=self.source)
            return None

        if isinstance(stmt, PrintStmt):
            parts = [str(self._eval_expr(a.value).to_plain()) for a in stmt.args]
            line = " ".join(parts)
            self.prints.append(line)
            self._log("print", text=line)
            return None

        if isinstance(stmt, ExprStmt):
            return self._eval_expr(stmt.expr)

        raise MnemoRuntimeError(f"unsupported statement {type(stmt).__name__}", span=stmt.span)

    def _eval_using_stmt(self, stmt: UsingStmt) -> RuntimeVal | None:
        # Case 1: using sb = sandbox(caps = [...], budget = b) { ... }
        if isinstance(stmt.resource, SandboxExpr):
            pos, kw = self._split_args(stmt.resource.args)
            caps_arg = kw.get("caps") or (pos[0] if pos else None)
            caps: set[str] = set()
            if caps_arg is not None and isinstance(caps_arg.value, ListLit):
                for el in caps_arg.value.elements:
                    dotted = self._extract_dotted(el)
                    if dotted:
                        caps.add(dotted)
            budget_arg = kw.get("budget") or (pos[1] if len(pos) > 1 else None)
            b_handle: BudgetHandle | None = None
            if budget_arg is not None:
                bv = self._eval_expr(budget_arg.value).value
                if isinstance(bv, BudgetHandle):
                    b_handle = bv

            with self.sandbox_manager.open_sandbox(
                caps=frozenset(caps),
                budget=b_handle,
                origin_branch=self._current_branch,
            ) as sb:
                self._log("sandbox_open", sandbox_id=sb.sandbox_id, branch=self._current_branch, caps=sorted(caps))
                self._active_sandboxes.append(sb)
                self._scopes.append({})
                try:
                    self._scopes[-1][stmt.name] = RuntimeVal(sb, self.lattice.bottom)
                    return self._eval_block(stmt.body, push_scope=False)
                finally:
                    self._scopes.pop()
                    self._active_sandboxes.pop()
                    self._log(
                        "sandbox_close",
                        sandbox_id=sb.sandbox_id,
                        committed=sb.committed,
                        open_sandboxes_after=self.sandbox_manager.open_sandboxes - 1,
                    )

        # Case 2: using sub = carve(parent_budget, tokens = ..., calls = ...) { ... }
        if (
            isinstance(stmt.resource, CallExpr)
            and isinstance(stmt.resource.callee, IdentExpr)
            and stmt.resource.callee.name == "carve"
        ):
            pos, kw = self._split_args(stmt.resource.args)
            parent_val = self._eval_expr(pos[0].value).value
            if not isinstance(parent_val, BudgetHandle):
                raise MnemoRuntimeError("carve() requires a Budget handle", span=stmt.resource.span)
            tokens = int(self._eval_expr(kw["tokens"].value).value) if "tokens" in kw else (
                int(self._eval_expr(pos[1].value).value) if len(pos) > 1 else 256
            )
            calls = int(self._eval_expr(kw["calls"].value).value) if "calls" in kw else (
                int(self._eval_expr(pos[2].value).value) if len(pos) > 2 else 2
            )
            with parent_val.carve(tokens=tokens, calls=calls, label=stmt.name) as sub:
                self._scopes.append({})
                try:
                    self._scopes[-1][stmt.name] = RuntimeVal(sub, self.lattice.bottom)
                    return self._eval_block(stmt.body, push_scope=False)
                finally:
                    self._scopes.pop()

        raise MnemoRuntimeError("unsupported resource in 'using' statement", span=stmt.span)

    # ------------------------------------------------------------------
    # Expressions
    # ------------------------------------------------------------------

    def _eval_expr(self, expr: Expr) -> RuntimeVal:
        if isinstance(expr, IntLit):
            return RuntimeVal(expr.value, self.lattice.bottom)
        if isinstance(expr, FloatLit):
            return RuntimeVal(expr.value, self.lattice.bottom)
        if isinstance(expr, StringLit):
            return RuntimeVal(expr.value, self.lattice.bottom)
        if isinstance(expr, BoolLit):
            return RuntimeVal(expr.value, self.lattice.bottom)

        if isinstance(expr, IdentExpr):
            for scope in reversed(self._scopes):
                if expr.name in scope:
                    return scope[expr.name]
            if self.lattice.has_level(expr.name):
                return RuntimeVal(expr.name, expr.name)
            if expr.name in self._mem_decls:
                return RuntimeVal(MemorySpaceHandle(expr.name), self.lattice.bottom)
            if expr.name in self._agent_decls:
                return RuntimeVal(AgentHandle(expr.name), self.lattice.bottom)
            raise MnemoRuntimeError(f"undefined identifier '{expr.name}'", span=expr.span)

        if isinstance(expr, ListLit):
            vals = [self._eval_expr(e) for e in expr.elements]
            prov = self.lattice.join_all(v.provenance for v in vals)
            return RuntimeVal([v.value for v in vals], prov)

        if isinstance(expr, TupleLit):
            vals = [self._eval_expr(e) for e in expr.elements]
            prov = self.lattice.join_all(v.provenance for v in vals)
            return RuntimeVal(tuple(vals), prov)

        if isinstance(expr, StructLit):
            data: dict[str, Any] = {}
            prov = self.lattice.bottom
            for f in expr.fields:
                fv = self._eval_expr(f.value)
                data[f.name] = fv.value
                prov = self.lattice.join(prov, fv.provenance)
            return RuntimeVal(data, prov, meta={"schema": expr.type_name})

        if isinstance(expr, UnaryExpr):
            ov = self._eval_expr(expr.operand)
            if expr.op == "!":
                return RuntimeVal(not bool(ov.value), ov.provenance)
            if expr.op == "-":
                return RuntimeVal(-ov.value, ov.provenance)
            return ov

        if isinstance(expr, BinaryExpr):
            return self._eval_binary(expr)

        if isinstance(expr, ProvenanceTagExpr):
            base = self._eval_expr(expr.expr)
            return RuntimeVal(base.value, expr.label, dict(base.meta))

        if isinstance(expr, FieldAccessExpr):
            return self._eval_field_access(expr)

        if isinstance(expr, MetaAccessExpr):
            ov = self._eval_expr(expr.obj)
            if expr.field == "provenance":
                if isinstance(ov.value, MemoryNode):
                    return RuntimeVal(ov.value.provenance, self.lattice.bottom)
                return RuntimeVal(ov.provenance, self.lattice.bottom)
            if isinstance(ov.value, MemoryNode):
                if expr.field == "version":
                    return RuntimeVal(f"v{ov.value.version}", self.lattice.bottom)
                if expr.field == "ref" or expr.field == "node_id":
                    return RuntimeVal(ov.value.node_id, self.lattice.bottom)
                return RuntimeVal(getattr(ov.value, expr.field, None), self.lattice.bottom)
            return RuntimeVal(ov.meta.get(expr.field), self.lattice.bottom)

        if isinstance(expr, IndexExpr):
            ov = self._eval_expr(expr.obj)
            iv = self._eval_expr(expr.index)
            return RuntimeVal(ov.value[iv.value], self.lattice.join(ov.provenance, iv.provenance))

        if isinstance(expr, CallExpr):
            return self._eval_call(expr)

        if isinstance(expr, ViewExpr):
            return self._eval_view_expr(expr)

        if isinstance(expr, CompactExpr):
            return self._eval_compact_expr(expr)

        if isinstance(expr, PerformExpr):
            return self._eval_perform_expr(expr)

        if isinstance(expr, TenantExpr):
            pv = self._eval_expr(expr.principal)
            if not isinstance(pv.value, Principal):
                return RuntimeVal(Principal.anonymous(), self.lattice.bottom)
            return pv

        if isinstance(expr, AssertExpr):
            return self._eval_assert_expr(expr)

        if isinstance(expr, SupersedeExpr):
            return self._eval_supersede_expr(expr)

        if isinstance(expr, RetractExpr):
            return self._eval_retract_expr(expr)

        if isinstance(expr, ParallelExpr):
            return self._eval_parallel_expr(expr)

        raise MnemoRuntimeError(f"unsupported expression {type(expr).__name__}", span=expr.span)

    def _eval_binary(self, expr: BinaryExpr) -> RuntimeVal:
        if expr.op == "&&":
            lv = self._eval_expr(expr.left)
            if not bool(lv.value):
                return RuntimeVal(False, lv.provenance)
            rv = self._eval_expr(expr.right)
            return RuntimeVal(bool(rv.value), self.lattice.join(lv.provenance, rv.provenance))
        if expr.op == "||":
            lv = self._eval_expr(expr.left)
            if bool(lv.value):
                return RuntimeVal(True, lv.provenance)
            rv = self._eval_expr(expr.right)
            return RuntimeVal(bool(rv.value), self.lattice.join(lv.provenance, rv.provenance))

        lv = self._eval_expr(expr.left)
        rv = self._eval_expr(expr.right)
        prov = self.lattice.join(lv.provenance, rv.provenance)

        # Provenance lattice comparisons (e.g. item.@provenance <= Verified)
        if (
            isinstance(lv.value, str)
            and isinstance(rv.value, str)
            and self.lattice.has_level(lv.value)
            and self.lattice.has_level(rv.value)
            and expr.op in ("<=", "<", ">=", ">", "==", "!=")
        ):
            a, b = lv.value, rv.value
            if expr.op == "<=":
                return RuntimeVal(self.lattice.leq(a, b), self.lattice.bottom)
            if expr.op == "<":
                return RuntimeVal(a != b and self.lattice.leq(a, b), self.lattice.bottom)
            if expr.op == ">=":
                return RuntimeVal(self.lattice.leq(b, a), self.lattice.bottom)
            if expr.op == ">":
                return RuntimeVal(a != b and self.lattice.leq(b, a), self.lattice.bottom)
            if expr.op == "==":
                return RuntimeVal(a == b, self.lattice.bottom)
            if expr.op == "!=":
                return RuntimeVal(a != b, self.lattice.bottom)

        a, b = lv.value, rv.value
        if expr.op == "==":
            return RuntimeVal(a == b, prov)
        if expr.op == "!=":
            return RuntimeVal(a != b, prov)
        if expr.op == "<":
            return RuntimeVal(a < b, prov)
        if expr.op == "<=":
            return RuntimeVal(a <= b, prov)
        if expr.op == ">":
            return RuntimeVal(a > b, prov)
        if expr.op == ">=":
            return RuntimeVal(a >= b, prov)
        if expr.op == "+":
            if isinstance(a, str) or isinstance(b, str):
                return RuntimeVal(f"{a}{b}", prov)
            return RuntimeVal(a + b, prov)
        if expr.op == "-":
            return RuntimeVal(a - b, prov)
        if expr.op == "*":
            return RuntimeVal(a * b, prov)
        if expr.op == "/":
            return RuntimeVal(a / b, prov)
        raise MnemoRuntimeError(f"unsupported operator '{expr.op}'", span=expr.span)

    def _eval_field_access(self, expr: FieldAccessExpr) -> RuntimeVal:
        ov = self._eval_expr(expr.obj)
        v = ov.value
        if isinstance(v, MemorySpaceHandle):
            layer_decl = self._layer_decls.get(f"{v.name}.{expr.field}")
            if layer_decl is None:
                raise MnemoRuntimeError(f"memory '{v.name}' has no layer '{expr.field}'", span=expr.span)
            kind = (
                "rule"
                if isinstance(layer_decl, RuleLayerDecl)
                else "fact"
                if isinstance(layer_decl, FactLayerDecl)
                else "lesson"
                if isinstance(layer_decl, LessonLayerDecl)
                else "episode"
            )
            return RuntimeVal(LayerHandle(v.name, expr.field, kind), self.lattice.bottom)
        if isinstance(v, dict):
            return RuntimeVal(v.get(expr.field), ov.provenance)
        if isinstance(v, MemoryNode):
            if isinstance(v.payload, dict) and expr.field in v.payload:
                return RuntimeVal(v.payload[expr.field], v.provenance)
            return RuntimeVal(getattr(v, expr.field, None), v.provenance)
        if isinstance(v, RenderedView):
            if expr.field == "tenant_count":
                return RuntimeVal(len(v.tenant_items), self.lattice.bottom)
            if expr.field == "fact_count":
                return RuntimeVal(len(v.facts), self.lattice.bottom)
            if expr.field == "lesson_count":
                return RuntimeVal(len(v.lessons), self.lattice.bottom)
            if expr.field == "rule_count":
                return RuntimeVal(len(v.rules), self.lattice.bottom)
            if expr.field == "evidence_count":
                return RuntimeVal(len(v.evidence), self.lattice.bottom)
            return RuntimeVal(getattr(v, expr.field, None), self.lattice.bottom)
        if isinstance(v, Snapshot):
            if expr.field == "ok":
                return RuntimeVal(True, ov.provenance)
            if expr.field == "aborted":
                return RuntimeVal(False, ov.provenance)
            if expr.field == "version":
                return RuntimeVal(v.version_sym, ov.provenance)
            return RuntimeVal(getattr(v, expr.field, None), ov.provenance)
        if isinstance(v, (BudgetHandle, DiffResult, Witness, AbortedBranchResult, Principal)):
            return RuntimeVal(getattr(v, expr.field, None), ov.provenance)
        raise MnemoRuntimeError(f"cannot access field '{expr.field}' on {type(v).__name__}", span=expr.span)

    # ------------------------------------------------------------------
    # Calls & Domain Primitives
    # ------------------------------------------------------------------

    def _eval_call(self, expr: CallExpr) -> RuntimeVal:
        if isinstance(expr.callee, FieldAccessExpr):
            return self._eval_method_call(expr.callee, expr.args, expr.span)
        assert isinstance(expr.callee, IdentExpr)
        name = expr.callee.name

        if name == "pin":
            lh = self._eval_expr(expr.args[0].value).value
            assert isinstance(lh, LayerHandle)
            self._rule_ver_seq += 1
            rver = f"r{self._rule_ver_seq - 1}"
            rules = self.graph.active_rules(lh.full_path)
            rhash = self.graph.rules_hash(lh.full_path)
            self._active_pinned_hashes[lh.full_path] = rhash
            self._log("pin", layer=lh.full_path, rule_version=rver, rule_hash=rhash[:12], rule_count=len(rules))
            return RuntimeVal(PinnedRulesHandle(lh.full_path, rver, rhash, rules), self.lattice.bottom)

        if name == "fork":
            self._state_ver_seq += 1
            snap = self.sandbox_manager.fork_workspace(
                origin_branch=self._current_branch,
                version_sym=f"v{self._state_ver_seq}",
            )
            return RuntimeVal(snap, self.lattice.bottom)

        if name == "commit":
            sb = self._eval_expr(expr.args[0].value).value
            assert isinstance(sb, SandboxHandle)
            self._state_ver_seq += 1
            snap = sb.commit(version_sym=f"v{self._state_ver_seq}")
            self._log("sandbox_commit", sandbox_id=sb.sandbox_id, version=snap.version_sym, hash=snap.content_hash[:12])
            return RuntimeVal(snap, self.lattice.bottom)

        if name == "pending":
            sb = self._eval_expr(expr.args[0].value).value
            assert isinstance(sb, SandboxHandle)
            return RuntimeVal(sb.pending_summary(), self.lattice.bottom)

        if name == "split":
            b = self._eval_expr(expr.args[0].value).value
            ratio = float(self._eval_expr(expr.args[1].value).value)
            assert isinstance(b, BudgetHandle)
            b1, b2 = b.split(ratio)
            return RuntimeVal((RuntimeVal(b1, self.lattice.bottom), RuntimeVal(b2, self.lattice.bottom)), self.lattice.bottom)

        if name == "join_budget":
            b1 = self._eval_expr(expr.args[0].value).value
            b2 = self._eval_expr(expr.args[1].value).value
            assert isinstance(b1, BudgetHandle) and isinstance(b2, BudgetHandle)
            return RuntimeVal(BudgetHandle.join(b1, b2), self.lattice.bottom)

        if name == "diff":
            pos, kw = self._split_args(expr.args)
            a = self._eval_expr(pos[0].value).value
            b = self._eval_expr(pos[1].value).value
            strip_id = bool(self._eval_expr(kw["strip_identity"].value).value) if "strip_identity" in kw else False
            if isinstance(a, Snapshot) and isinstance(b, Snapshot):
                res = diff_snapshots(a, b, strip_identity=strip_id)
            else:
                res = DiffResult(
                    left_label="candidate_1" if strip_id else "left",
                    right_label="candidate_2" if strip_id else "right",
                    strip_identity=strip_id,
                    changes={"value": {"left": a, "right": b}},
                    summary=f"diff({a} vs {b})",
                )
            return RuntimeVal(res, self.lattice.bottom)

        if name == "merge":
            pos, kw = self._split_args(expr.args)
            base_arg = kw.get("base") or pos[0]
            cand_arg = kw.get("cand") or pos[1]
            proof_arg = kw.get("proof") or pos[2]
            base_v = self._eval_expr(base_arg.value).value
            cand_v = self._eval_expr(cand_arg.value).value
            proof_v = self._eval_expr(proof_arg.value).value
            assert isinstance(cand_v, Snapshot) and isinstance(proof_v, Witness)
            expected_rule_hash = None
            if isinstance(base_v, MemorySpaceHandle):
                for lp, rh in self._active_pinned_hashes.items():
                    if lp.startswith(f"{base_v.name}."):
                        expected_rule_hash = rh
            ok = self.sandbox_manager.merge_snapshot(cand_v, proof_v, expected_rule_hash=expected_rule_hash)
            self._log(
                "merge",
                state_version=cand_v.version_sym,
                state_hash=cand_v.content_hash[:12],
                rule_version=proof_v.rule_version,
                files=sorted(cand_v.files.keys()),
            )
            return RuntimeVal(ok, self.lattice.bottom)

        if name == "promote":
            pos, kw = self._split_args(expr.args)
            cand_v = self._eval_expr((kw.get("cand") or pos[0]).value).value
            proof_v = self._eval_expr((kw.get("proof") or pos[1]).value).value
            assert isinstance(cand_v, Snapshot) and isinstance(proof_v, Witness)
            ok = self.sandbox_manager.merge_snapshot(cand_v, proof_v)
            return RuntimeVal(ok, self.lattice.bottom)

        if name == "distill":
            src = self._eval_expr(expr.args[0].value).value
            tgt = self._eval_expr(expr.args[1].value).value
            assert isinstance(src, LayerHandle) and isinstance(tgt, LayerHandle)
            ldecl = self._layer_decls[tgt.full_path]
            assert isinstance(ldecl, LessonLayerDecl)
            hl = float(self._eval_expr(ldecl.half_life).value) if ldecl.half_life is not None else 7.0
            lessons = self.graph.distill_lessons(
                source_layer=src.full_path,
                target_layer=tgt.full_path,
                key_fields=list(ldecl.key_fields),
                half_life=hl,
            )
            self._log("memory_distill", source=src.full_path, target=tgt.full_path, created=len(lessons))
            return RuntimeVal(lessons, self.lattice.bottom)

        if name == "decay":
            pos, kw = self._split_args(expr.args)
            tgt = self._eval_expr(pos[0].value).value
            assert isinstance(tgt, LayerHandle)
            steps = int(self._eval_expr(kw["steps"].value).value) if "steps" in kw else (
                int(self._eval_expr(pos[1].value).value) if len(pos) > 1 else 1
            )
            threshold = float(self._eval_expr(kw["threshold"].value).value) if "threshold" in kw else 0.25
            report = SemanticGC(self.graph, self.sandbox_manager).run(
                decay_steps=steps,
                archive_threshold=threshold,
                layer=tgt.full_path,
            )
            self._log(
                "memory_decay",
                layer=tgt.full_path,
                steps=steps,
                decayed=len(report.decayed_nodes),
                archived=len(report.archived_node_ids),
            )
            return RuntimeVal(len(report.archived_node_ids), self.lattice.bottom)

        if name == "expand":
            pos, kw = self._split_args(expr.args)
            target_rv = self._eval_expr(pos[0].value)
            query_text = ""
            if "query" in kw:
                query_text = str(self._eval_expr(kw["query"].value).value)
            elif len(pos) > 1:
                query_text = str(self._eval_expr(pos[1].value).value)
            top_k = int(self._eval_expr(kw["top_k"].value).value) if "top_k" in kw else 2
            max_chars = int(self._eval_expr(kw["max_chars"].value).value) if "max_chars" in kw else 900

            tv = target_rv.value
            if isinstance(tv, LayerHandle):
                ev_nodes = self.graph.expand_sources(
                    tv.full_path, query=query_text, top_k=top_k, max_snippet_chars=max_chars
                )
            elif isinstance(tv, (MemoryNode, list)):
                ev_nodes = self.graph.expand_sources(
                    tv, query=query_text, top_k=top_k, max_snippet_chars=max_chars
                )
            else:
                ev_nodes = []
            prov = target_rv.provenance
            for evn in ev_nodes:
                prov = self.lattice.join(prov, evn.provenance)
            self._log("memory_expand", count=len(ev_nodes), top_k=top_k)
            return RuntimeVal(ev_nodes, prov)

        if name == "abort":
            reason = str(self._eval_expr(expr.args[0].value).value) if expr.args else "aborted"
            self._log("sandbox_abort", branch=self._current_branch, reason=reason)
            raise SandboxAbortedError(reason, span=expr.span)

        if name == "budget":
            pos, kw = self._split_args(expr.args)
            tokens = int(self._eval_expr(kw["tokens"].value).value) if "tokens" in kw else (
                int(self._eval_expr(pos[0].value).value) if len(pos) > 0 else 1024
            )
            calls = int(self._eval_expr(kw["calls"].value).value) if "calls" in kw else (
                int(self._eval_expr(pos[1].value).value) if len(pos) > 1 else 8
            )
            return RuntimeVal(BudgetHandle(tokens=tokens, calls=calls, label="budget"), self.lattice.bottom)

        if name == "principal":
            pos, kw = self._split_args(expr.args)
            if not pos and not kw:
                return RuntimeVal(Principal.anonymous(), self.lattice.bottom)
            tid = self._eval_expr((kw.get("tenant_id") or pos[0]).value).value if (pos or "tenant_id" in kw) else None
            auth = bool(self._eval_expr(kw["authenticated"].value).value) if "authenticated" in kw else (
                bool(self._eval_expr(pos[1].value).value) if len(pos) > 1 else False
            )
            return RuntimeVal(Principal(tenant_id=tid, authenticated=auth, name=str(tid or "anonymous")), self.lattice.bottom)

        if name == "open_sandboxes":
            return RuntimeVal(self.sandbox_manager.open_sandboxes, self.lattice.bottom)

        if name == "len":
            v = self._eval_expr(expr.args[0].value).value
            return RuntimeVal(len(v), self.lattice.bottom)

        if name == "str":
            v = self._eval_expr(expr.args[0].value)
            return RuntimeVal(str(v.to_plain()), v.provenance)

        if name == "contains":
            a = self._eval_expr(expr.args[0].value)
            b = self._eval_expr(expr.args[1].value)
            return RuntimeVal(str(b.value) in str(a.value), self.lattice.join(a.provenance, b.provenance))

        if name in self._tool_decls:
            return self._eval_tool_call(self._tool_decls[name], expr.args, expr.span)

        if name in self._func_decls:
            arg_vals = [self._eval_expr(a.value) for a in expr.args]
            return self._invoke_callable(self._func_decls[name], arg_vals)

        raise MnemoRuntimeError(f"unknown callable '{name}'", span=expr.span)

    def _eval_tool_call(
        self,
        tool: ToolDecl,
        args: list[Arg],
        span: Any,
        *,
        sandbox: SandboxHandle | None = None,
    ) -> RuntimeVal:
        sb = sandbox or (self._active_sandboxes[-1] if self._active_sandboxes else None)
        if sb is None:
            raise CapabilityError(f"tool '{tool.name}' called outside any active sandbox", span=span)
        for cap_ref in tool.caps:
            sb.require_cap(cap_ref.dotted)

        arg_vals = [self._eval_expr(a.value) for a in args]
        if sb.budget is not None:
            sb.budget.charge(tokens=10, calls=1)

        if tool.name == "write_file" and len(arg_vals) >= 2:
            ok = sb.write(str(arg_vals[0].value), str(arg_vals[1].value))
            return RuntimeVal(ok, self.lattice.bottom)
        if tool.name == "read_file" and len(arg_vals) >= 1:
            content = sb.read(str(arg_vals[0].value))
            return RuntimeVal(content, self.lattice.bottom)
        if tool.name == "run_sim":
            cmd = str(arg_vals[0].value) if arg_vals else ""
            sb.ops.append({"op": "sim.exec", "cmd": cmd})
            return RuntimeVal(f"sim_ok:{cmd}", self.lattice.bottom)
        return RuntimeVal(f"{tool.name}_ok", self.lattice.bottom)

    def _eval_method_call(self, callee: FieldAccessExpr, args: list[Arg], span: Any) -> RuntimeVal:
        obj_val = self._eval_expr(callee.obj)
        v = obj_val.value
        method = callee.field

        # 1. Agent method call (journaled for deterministic Durable Replay!)
        if isinstance(v, AgentHandle):
            return self._eval_agent_call(v.name, method, args, span)

        # 2. Sandbox method call
        if isinstance(v, SandboxHandle):
            if method == "exec":
                tool_name = args[0].value.name if isinstance(args[0].value, IdentExpr) else ""
                return self._eval_tool_call(self._tool_decls[tool_name], args[1:], span, sandbox=v)
            if method == "write":
                p, c = self._eval_expr(args[0].value).value, self._eval_expr(args[1].value).value
                return RuntimeVal(v.write(str(p), str(c)), self.lattice.bottom)
            if method == "read":
                p = self._eval_expr(args[0].value).value
                return RuntimeVal(v.read(str(p)), self.lattice.bottom)
            if method == "delete":
                p = self._eval_expr(args[0].value).value
                return RuntimeVal(v.delete(str(p)), self.lattice.bottom)
            if method == "list":
                return RuntimeVal(v.list_files(), self.lattice.bottom)
            raise MnemoRuntimeError(f"unknown sandbox method '{method}'", span=span)

        # 3. Memory layer methods: facts.active(...), lessons.query(...), trace.append(...)
        if isinstance(v, LayerHandle):
            if method == "active":
                pred_expr = args[0].value if args else None
                if pred_expr is None:
                    nodes = self.graph.query_facts(v.full_path)
                else:
                    def _pred(record: dict[str, Any]) -> bool:
                        self._scopes.append({k: RuntimeVal(val, self.lattice.bottom) for k, val in record.items()})
                        try:
                            return bool(self._eval_expr(pred_expr).value)
                        finally:
                            self._scopes.pop()

                    nodes = self.graph.query_facts(v.full_path, predicate=_pred)
                return RuntimeVal(nodes, self.lattice.bottom, meta={"layer": v.full_path})

            if method == "query":
                pos, kw = self._split_args(args)
                query_text = str(self._eval_expr(pos[0].value).value) if pos else ""
                if v.layer_kind == "fact":
                    top_k = int(self._eval_expr(kw["top_k"].value).value) if "top_k" in kw else 12
                    nodes = self.graph.query_facts_ranked(v.full_path, query_text, top_k=top_k)
                else:
                    top_k = int(self._eval_expr(kw["top_k"].value).value) if "top_k" in kw else 3
                    nodes = self.graph.query_lessons(v.full_path, query_text, top_k=top_k)
                return RuntimeVal(nodes, self.lattice.bottom, meta={"layer": v.full_path})

            if method == "append":
                entry = self._eval_expr(args[0].value)
                node = self.graph.assert_node(
                    layer=v.full_path,
                    layer_kind="episode",
                    payload=entry.value,
                    provenance=entry.provenance,
                )
                self._log("episode_append", layer=v.full_path, node_id=node.node_id, provenance=entry.provenance)
                return RuntimeVal(node, entry.provenance)

        # 4. Chained .query(...) on a filtered active fact list (e.g. Mem.facts.active(...).query(q, top_k=10))
        if isinstance(v, list) and method == "query":
            pos, kw = self._split_args(args)
            query_text = str(self._eval_expr(pos[0].value).value) if pos else ""
            top_k = int(self._eval_expr(kw["top_k"].value).value) if "top_k" in kw else 12
            layer_path = str(obj_val.meta.get("layer", ""))
            nodes = self.graph.query_facts_ranked(layer_path, query_text, top_k=top_k, candidates=v)
            return RuntimeVal(nodes, obj_val.provenance, meta={"layer": layer_path})

        raise MnemoRuntimeError(f"unsupported method '{method}' on {type(v).__name__}", span=span)

    def _eval_agent_call(self, agent_name: str, method: str, args: list[Arg], span: Any) -> RuntimeVal:
        if method == "extract":
            return self._eval_agent_extract(agent_name, args, span)

        arg_vals = [self._eval_expr(a.value) for a in args]
        effect_key = self.effect_paths.next_key(f"InvokeModel:{agent_name}.{method}")

        if method == "verify":
            cand = arg_vals[0].value
            assert isinstance(cand, Snapshot)
            second = arg_vals[1].value
            prompt = second.prompt_text if isinstance(second, RenderedView) else str(second)
            rule_hash = (
                second.pinned_rule_hash
                if isinstance(second, RenderedView) and second.pinned_rule_hash
                else second.rule_hash
                if isinstance(second, PinnedRulesHandle)
                else "rules"
            )
            rule_ver = (
                second.version_sym
                if isinstance(second, PinnedRulesHandle)
                else "r0"
            )
            stripped = second.stripped_fields if isinstance(second, RenderedView) else []
            context = {
                "state_version": cand.version_sym,
                "state_hash": cand.content_hash,
                "rule_version": rule_ver,
                "rule_hash": rule_hash,
                "stripped_fields": stripped,
                "candidate_files": dict(cand.files),
            }
            hit, cached = self.journal.lookup(effect_key)
            if hit:
                self.replayed_agent_calls += 1
                resp = cached
                self._log("agent_invoke", agent=agent_name, method=method, effect_key=effect_key, replayed=True)
            else:
                self.live_agent_calls += 1
                resp = self.provider.invoke(agent_name=agent_name, method=method, prompt=prompt, context=context)
                self.journal.record(effect_key, "InvokeModel", {"agent": agent_name, "method": method}, resp)
                self._log("agent_invoke", agent=agent_name, method=method, effect_key=effect_key, replayed=False)

            verdict = resp.get("verdict", "approved") if isinstance(resp, dict) else str(resp)
            witness = Witness(
                state_version=cand.version_sym,
                rule_version=rule_ver,
                state_hash=cand.content_hash,
                rule_hash=rule_hash,
                reviewer=agent_name,
                verdict=verdict,
                blind_stripped=stripped,
            )
            prov = "Verified" if self.lattice.has_level("Verified") else self.lattice.bottom
            return RuntimeVal(witness, prov)

        # Standard agent call (run / propose / ask)
        prompt = ""
        context: dict[str, Any] = {}
        for av in arg_vals:
            if isinstance(av.value, RenderedView):
                prompt = av.value.prompt_text
                context["stripped_fields"] = av.value.stripped_fields
            elif isinstance(av.value, str):
                context.setdefault("goal", av.value)
                if not prompt:
                    prompt = av.value
            elif isinstance(av.value, BudgetHandle):
                av.value.charge(tokens=50, calls=1)

        hit, cached = self.journal.lookup(effect_key)
        if hit:
            self.replayed_agent_calls += 1
            resp = cached
            self._log("agent_invoke", agent=agent_name, method=method, effect_key=effect_key, replayed=True)
        else:
            self.live_agent_calls += 1
            resp = self.provider.invoke(agent_name=agent_name, method=method, prompt=prompt, context=context)
            self.journal.record(effect_key, "InvokeModel", {"agent": agent_name, "method": method}, resp)
            self._log("agent_invoke", agent=agent_name, method=method, effect_key=effect_key, replayed=False)

        prov = "Empirical" if self.lattice.has_level("Empirical") else self.lattice.top
        return RuntimeVal(resp, prov)

    def _eval_agent_extract(self, agent_name: str, args: list[Arg], span: Any) -> RuntimeVal:
        """Schema-enforced structured extraction and versioned commit inside MnemoVM."""
        pos, kw = self._split_args(args)
        text_arg = kw.get("text") or pos[0]
        facts_arg = kw.get("facts") or pos[1]
        lessons_arg = kw.get("lessons")
        source_arg = kw.get("source")
        sdate_arg = kw.get("session_date")

        transcript = str(self._eval_expr(text_arg.value).value)
        facts_lh = self._eval_expr(facts_arg.value).value
        assert isinstance(facts_lh, LayerHandle)
        lessons_lh = self._eval_expr(lessons_arg.value).value if lessons_arg is not None else None
        source_val = self._eval_expr(source_arg.value).value if source_arg is not None else None
        source_refs = [source_val.node_id] if isinstance(source_val, MemoryNode) else []
        sdate = str(self._eval_expr(sdate_arg.value).value) if sdate_arg is not None else ""

        f_decl = self._layer_decls[facts_lh.full_path]
        assert isinstance(f_decl, FactLayerDecl)
        fact_fields = [f.name for f in f_decl.fields]
        fact_keys = list(f_decl.key_fields) or ([fact_fields[0]] if fact_fields else ["topic"])

        lesson_fields: list[str] = []
        lesson_keys: list[str] = []
        lesson_hl = 7.0
        if isinstance(lessons_lh, LayerHandle):
            l_decl = self._layer_decls[lessons_lh.full_path]
            assert isinstance(l_decl, LessonLayerDecl)
            lesson_fields = [f.name for f in l_decl.fields]
            lesson_keys = list(l_decl.key_fields) or ([lesson_fields[0]] if lesson_fields else ["topic"])
            if l_decl.half_life is not None:
                lesson_hl = float(self._eval_expr(l_decl.half_life).value)

        active_facts = self.graph.query_facts(facts_lh.full_path)
        active_summaries: list[dict[str, Any]] = []
        for n in active_facts:
            entry = {"node_id": n.node_id}
            if isinstance(n.payload, dict):
                entry.update(n.payload)
            active_summaries.append(entry)

        context = {
            "fact_fields": fact_fields,
            "fact_keys": fact_keys,
            "lesson_fields": lesson_fields,
            "session_date": sdate,
            "active_facts": active_summaries,
        }
        effect_key = self.effect_paths.next_key(f"InvokeModel:{agent_name}.extract")
        hit, cached = self.journal.lookup(effect_key)
        if hit:
            self.replayed_agent_calls += 1
            ops = cached
            self._log("agent_invoke", agent=agent_name, method="extract", effect_key=effect_key, replayed=True)
        else:
            self.live_agent_calls += 1
            ops = self.provider.invoke(agent_name=agent_name, method="extract", prompt=transcript, context=context)
            self.journal.record(effect_key, "InvokeModel", {"agent": agent_name, "method": "extract"}, ops)
            self._log("agent_invoke", agent=agent_name, method="extract", effect_key=effect_key, replayed=False)

        if not isinstance(ops, dict):
            ops = {}

        write_prov = "Verified" if self.lattice.has_level("Verified") else self.lattice.bottom
        region = self._mem_decls[facts_lh.memory_name].region
        primary_key = fact_keys[0]
        active_by_id = {n.node_id: n for n in active_facts}
        active_by_key = {
            str(n.payload.get(primary_key, "")).strip().lower(): n
            for n in active_facts
            if isinstance(n.payload, dict)
        }

        def _normalize_payload(raw_item: dict[str, Any], schema_fields: list[str]) -> dict[str, Any]:
            out: dict[str, Any] = {}
            for fname in schema_fields:
                if fname in raw_item and raw_item[fname] is not None:
                    out[fname] = str(raw_item[fname]).strip() if isinstance(raw_item[fname], str) else raw_item[fname]
                elif fname == "session_date" and sdate:
                    out[fname] = sdate
                else:
                    out[fname] = ""
            return out

        def _link_source(node: MemoryNode) -> None:
            for ref_id in source_refs:
                self.graph._store_edge(
                    MemoryEdge(
                        src_id=node.node_id,
                        dst_id=ref_id,
                        kind="derived_from",
                        metadata={"layer": node.layer},
                    )
                )

        counts = {"assert": 0, "supersede": 0, "retract": 0, "lesson": 0}

        for raw in ops.get("supersede") or []:
            if not isinstance(raw, dict):
                continue
            old_id = str(raw.get("old_node_id", "")).strip()
            payload = _normalize_payload(raw, fact_fields)
            key_val = str(payload.get(primary_key, "")).strip()
            # Ensure non-empty payload beyond key/date
            if not any(str(v).strip() for k, v in payload.items() if k != "session_date"):
                continue
            target = active_by_id.get(old_id) or (active_by_key.get(key_val.lower()) if key_val else None)
            if target is not None and not key_val and isinstance(target.payload, dict):
                payload[primary_key] = str(target.payload.get(primary_key, ""))
            item_rv = RuntimeVal(payload, write_prov)
            self._run_on_write_guard(facts_lh.full_path, item_rv)
            if target is not None and target.status == "Active":
                node = self.graph.supersede_node(
                    layer=facts_lh.full_path,
                    old_node_id=target.node_id,
                    new_payload=payload,
                    provenance=write_prov,
                    key_fields=fact_keys,
                    author=agent_name,
                    source_refs=source_refs,
                )
                active_by_id[node.node_id] = node
                if payload.get(primary_key):
                    active_by_key[str(payload[primary_key]).lower()] = node
                counts["supersede"] += 1
            else:
                fp = self.graph.compute_key_fingerprint(payload, fact_keys)
                if self.graph.is_tombstoned(fp, layer=facts_lh.full_path):
                    continue
                node = self.graph.assert_node(
                    layer=facts_lh.full_path,
                    layer_kind="fact",
                    payload=payload,
                    provenance=write_prov,
                    region=region,
                    key_fields=fact_keys,
                    author=agent_name,
                    source_refs=source_refs,
                )
                _link_source(node)
                active_by_id[node.node_id] = node
                if payload.get(primary_key):
                    active_by_key[str(payload[primary_key]).lower()] = node
                counts["assert"] += 1

        for raw in ops.get("retract") or []:
            if not isinstance(raw, dict):
                continue
            nid = str(raw.get("node_id", "")).strip()
            reason = str(raw.get("reason", "retracted")).strip()
            target = active_by_id.get(nid)
            if target is not None and target.status == "Active":
                self.graph.retract_node(layer=facts_lh.full_path, node_id=target.node_id, reason=reason)
                counts["retract"] += 1

        for raw in ops.get("assert") or []:
            if not isinstance(raw, dict):
                continue
            payload = _normalize_payload(raw, fact_fields)
            key_val = str(payload.get(primary_key, "")).strip()
            if not key_val:
                continue
            fp = self.graph.compute_key_fingerprint(payload, fact_keys)
            if self.graph.is_tombstoned(fp, layer=facts_lh.full_path):
                continue
            item_rv = RuntimeVal(payload, write_prov)
            self._run_on_write_guard(facts_lh.full_path, item_rv)
            node = self.graph.assert_node(
                layer=facts_lh.full_path,
                layer_kind="fact",
                payload=payload,
                provenance=write_prov,
                region=region,
                key_fields=fact_keys,
                author=agent_name,
                source_refs=source_refs,
            )
            _link_source(node)
            active_by_id[node.node_id] = node
            active_by_key[key_val.lower()] = node
            counts["assert"] += 1

        if isinstance(lessons_lh, LayerHandle) and lesson_fields:
            l_key = lesson_keys[0]
            l_region = self._mem_decls[lessons_lh.memory_name].region
            for raw in ops.get("lesson") or []:
                if not isinstance(raw, dict):
                    continue
                payload = _normalize_payload(raw, lesson_fields)
                if not str(payload.get(l_key, "")).strip():
                    continue
                fp = self.graph.compute_key_fingerprint(payload, lesson_keys)
                if self.graph.is_tombstoned(fp):
                    continue
                node = self.graph.assert_node(
                    layer=lessons_lh.full_path,
                    layer_kind="lesson",
                    payload=payload,
                    provenance=write_prov,
                    region=l_region,
                    key_fields=lesson_keys,
                    author=agent_name,
                    half_life=lesson_hl,
                    source_refs=source_refs,
                )
                _link_source(node)
                counts["lesson"] += 1

        total_applied = sum(counts.values())
        self._log(
            "memory_extract",
            agent=agent_name,
            facts_layer=facts_lh.full_path,
            applied=total_applied,
            parse_ok=bool(ops.get("_parse_ok", True)),
            retries=int(ops.get("_retries", 0) or 0),
            **counts,
        )
        return RuntimeVal(total_applied, self.lattice.bottom)

    # ------------------------------------------------------------------
    # Memory View, Compact, Perform, Algebra, Parallel
    # ------------------------------------------------------------------

    def _eval_view_expr(self, expr: ViewExpr) -> RuntimeVal:
        must_rules: list[MemoryNode] = []
        facts: list[MemoryNode] = []
        lessons: list[MemoryNode] = []
        evidence: list[MemoryNode] = []
        tenant_principal: Principal | None = None
        strip_fields: list[str] = []
        budget_tokens = 2048
        pinned_ver: str | None = None

        for clause in expr.clauses:
            val = self._eval_expr(clause.value).value
            if clause.name == "must":
                if isinstance(val, PinnedRulesHandle):
                    must_rules.extend(val.rules)
                    pinned_ver = val.version_sym
                elif isinstance(val, LayerHandle):
                    must_rules.extend(self.graph.active_rules(val.full_path))
            elif clause.name == "facts":
                if isinstance(val, list):
                    facts.extend(val)
                elif isinstance(val, LayerHandle):
                    facts.extend(self.graph.query_facts(val.full_path))
            elif clause.name == "recall":
                if isinstance(val, list):
                    lessons.extend(val)
            elif clause.name == "evidence":
                if isinstance(val, list):
                    evidence.extend(val)
                elif isinstance(val, MemoryNode):
                    evidence.append(val)
            elif clause.name == "tenant":
                if isinstance(val, Principal):
                    tenant_principal = val
            elif clause.name == "strip":
                if isinstance(val, list):
                    strip_fields = [str(s) for s in val]
            elif clause.name == "budget":
                budget_tokens = int(val)

        rendered = self.graph.project_view(
            must_rules=must_rules,
            facts=facts,
            lessons=lessons,
            evidence=evidence,
            tenant_principal=tenant_principal,
            strip_fields=strip_fields,
            budget_tokens=budget_tokens,
        )
        self._log(
            "view_project",
            rules=len(rendered.rules),
            facts=len(rendered.facts),
            lessons=len(rendered.lessons),
            evidence=len(rendered.evidence),
            tenant_items=len(rendered.tenant_items),
            stripped=strip_fields,
            tokens=rendered.token_estimate,
            truncated=rendered.truncated_count,
        )
        return RuntimeVal(rendered, self.lattice.bottom, meta={"pinned_version": pinned_ver})

    def _eval_compact_expr(self, expr: CompactExpr) -> RuntimeVal:
        src = self._eval_expr(expr.source)
        prov = src.provenance
        entries: list[str] = []
        if isinstance(src.value, LayerHandle):
            for n in self.graph.all_nodes():
                if n.layer == src.value.full_path and n.status == "Active":
                    prov = self.lattice.join(prov, n.provenance)
                    entries.append(str(n.payload))
        else:
            entries.append(str(src.to_plain()))

        preserved_rules: list[str] = []
        for p_expr in expr.preserving:
            pv = self._eval_expr(p_expr)
            prov = self.lattice.join(prov, pv.provenance)
            if isinstance(pv.value, PinnedRulesHandle):
                preserved_rules.extend(str(r.payload) for r in pv.value.rules)
            elif isinstance(pv.value, LayerHandle):
                preserved_rules.extend(str(r.payload) for r in self.graph.active_rules(pv.value.full_path))
            else:
                preserved_rules.append(str(pv.to_plain()))

        summary = (
            f"COMPACT[rules={len(preserved_rules)}]: "
            + "; ".join(preserved_rules)
            + " | "
            + " ; ".join(entries[:5])
        )
        self._log("compact", provenance=prov, preserved_rules=len(preserved_rules), entry_count=len(entries))
        return RuntimeVal(summary, prov)

    def _eval_perform_expr(self, expr: PerformExpr) -> RuntimeVal:
        payload_vals = [self._eval_expr(a.value).to_plain() for a in expr.args]
        payload = payload_vals[0] if len(payload_vals) == 1 else payload_vals
        effect_key = self.effect_paths.next_key(expr.effect)

        hit, cached = self.journal.lookup(effect_key)
        if hit:
            self._log("effect_perform", effect=expr.effect, effect_key=effect_key, replayed=True, suspended=False)
            return RuntimeVal(cached, self.lattice.bottom)

        if self.effect_handler is not None:
            handled, res = self.effect_handler.handle(expr.effect, payload)
            if handled:
                self.journal.record(effect_key, expr.effect, payload, res)
                self._log("effect_perform", effect=expr.effect, effect_key=effect_key, replayed=False, suspended=False)
                return RuntimeVal(res, self.lattice.bottom)

        if expr.effect == "EmitEvent":
            self.journal.record(effect_key, expr.effect, payload, True)
            self._log("effect_perform", effect=expr.effect, effect_key=effect_key, replayed=False, suspended=False)
            return RuntimeVal(True, self.lattice.bottom)

        # Default durable suspend for AskHuman (or unhandled external effect)
        self._log("effect_perform", effect=expr.effect, effect_key=effect_key, replayed=False, suspended=True)
        raise SuspendExecution(effect_key=effect_key, effect=expr.effect, payload=payload)

    def _run_on_write_guard(self, layer_path: str, item_rv: RuntimeVal) -> None:
        ldecl = self._layer_decls.get(layer_path)
        if isinstance(ldecl, FactLayerDecl) and ldecl.on_write_body is not None and ldecl.on_write_param is not None:
            self._scopes.append({ldecl.on_write_param: item_rv})
            try:
                self._eval_block(ldecl.on_write_body, push_scope=False)
            finally:
                self._scopes.pop()

    def _eval_assert_expr(self, expr: AssertExpr) -> RuntimeVal:
        pos, kw = self._split_args(expr.args)
        lh = self._eval_expr(pos[0].value).value
        item_rv = self._eval_expr(pos[1].value)
        assert isinstance(lh, LayerHandle)

        self._run_on_write_guard(lh.full_path, item_rv)

        ldecl = self._layer_decls[lh.full_path]
        key_fields = list(getattr(ldecl, "key_fields", []))
        half_life = (
            float(self._eval_expr(ldecl.half_life).value)
            if isinstance(ldecl, LessonLayerDecl) and ldecl.half_life is not None
            else 7.0
        )
        tenant_id: str | None = None
        region = self._mem_decls[lh.memory_name].region
        if "tenant" in kw:
            t_val = self._eval_expr(kw["tenant"].value).value
            if isinstance(t_val, Principal) and t_val.authenticated:
                tenant_id = t_val.tenant_id
                region = "tenant"
            elif isinstance(t_val, str):
                tenant_id = t_val
                region = "tenant"

        source_refs: list[str] = []
        if "source" in kw:
            src_v = self._eval_expr(kw["source"].value).value
            if isinstance(src_v, MemoryNode):
                source_refs = [src_v.node_id]

        author = (
            str(item_rv.value.get("author", "system"))
            if isinstance(item_rv.value, dict)
            else "system"
        )
        node = self.graph.assert_node(
            layer=lh.full_path,
            layer_kind=lh.layer_kind,
            payload=item_rv.value,
            provenance=item_rv.provenance,
            region=region,
            tenant_id=tenant_id,
            key_fields=key_fields,
            author=author,
            half_life=half_life,
            source_refs=source_refs,
        )
        for ref_id in source_refs:
            self.graph._store_edge(
                MemoryEdge(src_id=node.node_id, dst_id=ref_id, kind="derived_from", metadata={"layer": lh.full_path})
            )
        self._log("memory_assert", layer=lh.full_path, node_id=node.node_id, provenance=node.provenance, tenant_id=tenant_id)
        return RuntimeVal(node, node.provenance, meta={"ref": node.node_id, "version": f"v{node.version}"})

    def _eval_supersede_expr(self, expr: SupersedeExpr) -> RuntimeVal:
        pos, kw = self._split_args(expr.args)
        lh = self._eval_expr(pos[0].value).value
        old_ref = self._eval_expr(pos[1].value).value
        new_rv = self._eval_expr(pos[2].value)
        assert isinstance(lh, LayerHandle)

        source_refs: list[str] = []
        if "source" in kw:
            src_v = self._eval_expr(kw["source"].value).value
            if isinstance(src_v, MemoryNode):
                source_refs = [src_v.node_id]

        self._run_on_write_guard(lh.full_path, new_rv)
        old_id = old_ref.node_id if isinstance(old_ref, MemoryNode) else str(old_ref)
        ldecl = self._layer_decls[lh.full_path]
        key_fields = list(getattr(ldecl, "key_fields", []))
        author = str(new_rv.value.get("author", "system")) if isinstance(new_rv.value, dict) else "system"
        node = self.graph.supersede_node(
            layer=lh.full_path,
            old_node_id=old_id,
            new_payload=new_rv.value,
            provenance=new_rv.provenance,
            key_fields=key_fields,
            author=author,
            source_refs=source_refs,
        )
        self._log("memory_supersede", layer=lh.full_path, old_id=old_id, new_id=node.node_id)
        return RuntimeVal(node, node.provenance, meta={"ref": node.node_id, "version": f"v{node.version}"})

    def _eval_retract_expr(self, expr: RetractExpr) -> RuntimeVal:
        lh = self._eval_expr(expr.args[0].value).value
        ref_val = self._eval_expr(expr.args[1].value).value
        reason = str(self._eval_expr(expr.args[2].value).value) if len(expr.args) > 2 else "retracted"
        assert isinstance(lh, LayerHandle)
        node_id = ref_val.node_id if isinstance(ref_val, MemoryNode) else str(ref_val)
        tomb = self.graph.retract_node(layer=lh.full_path, node_id=node_id, reason=reason)
        self._log("memory_retract", layer=lh.full_path, node_id=node_id, reason=reason, key_fp=tomb.key_fingerprint)
        return RuntimeVal(True, self.lattice.bottom)

    def _eval_parallel_expr(self, expr: ParallelExpr) -> RuntimeVal:
        par_scope = self.effect_paths.next_subscope_name("par")
        results: list[RuntimeVal] = []
        provs: list[str] = []

        with self.effect_paths.scope(par_scope):
            for branch in expr.branches:
                prev_branch = self._current_branch
                self._current_branch = branch.name
                with self.effect_paths.scope(branch.name):
                    try:
                        res = self._eval_block(branch.body)
                        rv = res if res is not None else RuntimeVal(None, self.lattice.bottom)
                    except SandboxAbortedError as abort_err:
                        rv = RuntimeVal(
                            AbortedBranchResult(branch=branch.name, reason=abort_err.message),
                            self.lattice.bottom,
                        )
                    finally:
                        self._current_branch = prev_branch
                results.append(rv)
                provs.append(rv.provenance)

        return RuntimeVal(tuple(results), self.lattice.join_all(provs))

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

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

    @classmethod
    def _extract_dotted(cls, expr: Expr) -> str | None:
        if isinstance(expr, IdentExpr):
            return expr.name
        if isinstance(expr, FieldAccessExpr):
            p = cls._extract_dotted(expr.obj)
            return f"{p}.{expr.field}" if p else None
        return None


# ---------------------------------------------------------------------------
# High-Level Run & Resume Convenience Entrypoints
# ---------------------------------------------------------------------------


def run_source(
    source: str,
    *,
    filename: str = "<input>",
    workflow_name: str | None = None,
    entry_args: dict[str, Any] | None = None,
    db_path: str | Path | None = None,
    vault_path: str | Path | None = None,
    checkpoint_path: str | Path | None = None,
    provider: BaseModelProvider | None = None,
    effect_handler: BaseEffectHandler | None = None,
    journal: ExecutionJournal | None = None,
    trace_enabled: bool = False,
) -> RunResult:
    """Parse, typecheck, and execute a Mnemo source string."""
    program = parse_source(source, filename=filename)
    check_res = TypeChecker(program, source=source).check()
    backend: BaseMemoryBackend = SQLiteMemoryBackend(db_path) if db_path else InMemoryBackend()
    vault = MarkdownVaultBackend(vault_path) if vault_path else None
    vm = MnemoVM(
        program,
        check_res,
        source=source,
        source_path=str(filename),
        backend=backend,
        vault_backend=vault,
        provider=provider,
        effect_handler=effect_handler,
        journal=journal,
        db_path=str(db_path) if db_path else None,
        vault_path=str(vault_path) if vault_path else None,
        trace_enabled=trace_enabled,
    )
    return vm.run(
        workflow_name=workflow_name,
        entry_args=entry_args,
        checkpoint_path=checkpoint_path,
    )


def resume_checkpoint(
    checkpoint_path: str | Path,
    *,
    human_input: Any,
    db_path: str | Path | None = None,
    vault_path: str | Path | None = None,
    provider: BaseModelProvider | None = None,
    effect_handler: BaseEffectHandler | None = None,
    trace_enabled: bool = False,
) -> RunResult:
    """Load a checkpoint.json, inject human decision into the journal, and replay seamlessly."""
    ckpt = CheckpointData.load(checkpoint_path)
    ckpt.journal.record(
        ckpt.suspended_key,
        ckpt.suspended_effect,
        ckpt.suspended_payload,
        human_input,
    )
    source_file = Path(ckpt.source_path)
    source = source_file.read_text(encoding="utf-8")
    effective_db = db_path if db_path is not None else ckpt.db_path
    effective_vault = vault_path if vault_path is not None else ckpt.vault_path
    return run_source(
        source,
        filename=str(source_file),
        workflow_name=ckpt.workflow_name,
        entry_args=ckpt.entry_args,
        db_path=effective_db,
        vault_path=effective_vault,
        checkpoint_path=checkpoint_path,
        provider=provider,
        effect_handler=effect_handler,
        journal=ckpt.journal,
        trace_enabled=trace_enabled,
    )
