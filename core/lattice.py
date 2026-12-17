"""Provenance security lattice algebra (DAG check, unique bottom, unique LUB)."""

from __future__ import annotations

from collections import deque
from typing import Iterable

from core.ast_nodes import LatticeDecl
from core.errors import LatticeError, Span


DEFAULT_LEVELS: tuple[str, ...] = ("Trusted", "Verified", "Empirical", "Untrusted")


class SecurityLattice:
    """Finite join-semilattice of provenance trust levels.

    Order convention:
        Trusted < Verified < Empirical < Untrusted
    where bottom (Trusted) is the highest trust / lowest taint, and joining two
    labels computes their least upper bound (less trusted / higher taint).
    """

    def __init__(
        self,
        name: str,
        nodes: Iterable[str],
        edges: Iterable[tuple[str, str]],
        *,
        span: Span | None = None,
        source: str | None = None,
    ) -> None:
        self.name = name
        self.span = span
        self.source = source
        self.nodes: list[str] = list(dict.fromkeys(nodes))
        self._node_set: set[str] = set(self.nodes)
        self._adj: dict[str, set[str]] = {n: set() for n in self.nodes}
        self._rev: dict[str, set[str]] = {n: set() for n in self.nodes}

        if not self.nodes:
            raise LatticeError(
                f"lattice '{name}' must define at least one level",
                span=span,
                source=source,
            )

        for lo, hi in edges:
            if lo not in self._node_set or hi not in self._node_set:
                raise LatticeError(
                    f"lattice edge {lo} < {hi} references undeclared level",
                    span=span,
                    source=source,
                )
            if lo == hi:
                raise LatticeError(
                    f"lattice '{name}' contains self-cycle on '{lo}'",
                    span=span,
                    source=source,
                    fix_hint="remove reflexive edge; lattice order must be strictly acyclic",
                )
            self._adj[lo].add(hi)
            self._rev[hi].add(lo)

        self._check_acyclic()
        self._closure: dict[str, set[str]] = self._compute_closure()
        self.bottom: str = self._find_unique_bottom()
        self._lub_table: dict[tuple[str, str], str] = self._compute_lub_table()
        self.top: str = self.join_all(self.nodes)

    @classmethod
    def default(cls) -> SecurityLattice:
        edges = [
            ("Trusted", "Verified"),
            ("Verified", "Empirical"),
            ("Empirical", "Untrusted"),
        ]
        return cls("Trust", DEFAULT_LEVELS, edges)

    @classmethod
    def from_decl(cls, decl: LatticeDecl, *, source: str | None = None) -> SecurityLattice:
        nodes: list[str] = []
        edges: list[tuple[str, str]] = []
        for chain in decl.chains:
            for lvl in chain.levels:
                if lvl not in nodes:
                    nodes.append(lvl)
            for i in range(len(chain.levels) - 1):
                edges.append((chain.levels[i], chain.levels[i + 1]))
        return cls(decl.name, nodes, edges, span=decl.span, source=source)

    def _check_acyclic(self) -> None:
        indegree = {n: len(self._rev[n]) for n in self.nodes}
        queue = deque(n for n in self.nodes if indegree[n] == 0)
        visited = 0
        while queue:
            cur = queue.popleft()
            visited += 1
            for nxt in self._adj[cur]:
                indegree[nxt] -= 1
                if indegree[nxt] == 0:
                    queue.append(nxt)
        if visited != len(self.nodes):
            cycle_nodes = sorted(n for n, deg in indegree.items() if deg > 0)
            raise LatticeError(
                f"lattice '{self.name}' contains a cycle involving {', '.join(cycle_nodes)}",
                span=self.span,
                source=self.source,
                fix_hint="ensure provenance hierarchy forms a directed acyclic graph (DAG)",
            )

    def _compute_closure(self) -> dict[str, set[str]]:
        closure: dict[str, set[str]] = {}
        for start in self.nodes:
            reachable = {start}
            stack = [start]
            while stack:
                cur = stack.pop()
                for nxt in self._adj[cur]:
                    if nxt not in reachable:
                        reachable.add(nxt)
                        stack.append(nxt)
            closure[start] = reachable
        return closure

    def _find_unique_bottom(self) -> str:
        minimals = [n for n in self.nodes if not self._rev[n]]
        if len(minimals) != 1:
            raise LatticeError(
                f"lattice '{self.name}' must have a unique bottom element, found: {', '.join(minimals)}",
                span=self.span,
                source=self.source,
                fix_hint="add a single most-trusted bottom level (e.g. Trusted) below all minimal levels",
            )
        return minimals[0]

    def _compute_lub_table(self) -> dict[tuple[str, str], str]:
        table: dict[tuple[str, str], str] = {}
        for a in self.nodes:
            for b in self.nodes:
                upper_bounds = self._closure[a] & self._closure[b]
                if not upper_bounds:
                    raise LatticeError(
                        f"lattice '{self.name}' has no upper bound for ({a}, {b})",
                        span=self.span,
                        source=self.source,
                        fix_hint=f"connect '{a}' and '{b}' to a common upper level (e.g. Untrusted)",
                    )
                minimals = [
                    u
                    for u in upper_bounds
                    if all(v == u or u not in self._closure[v] for v in upper_bounds)
                ]
                if len(minimals) != 1:
                    raise LatticeError(
                        f"lattice '{self.name}' has non-unique least upper bound for ({a}, {b}): {', '.join(sorted(minimals))}",
                        span=self.span,
                        source=self.source,
                        fix_hint=f"introduce a unique join node above '{a}' and '{b}'",
                    )
                table[(a, b)] = minimals[0]
        return table

    def has_level(self, level: str) -> bool:
        return level in self._node_set

    def require_level(self, level: str, *, span: Span | None = None, source: str | None = None) -> str:
        if level not in self._node_set:
            raise LatticeError(
                f"unknown provenance level '{level}' in lattice '{self.name}'",
                span=span,
                source=source or self.source,
                expected=" | ".join(self.nodes),
                actual=level,
            )
        return level

    def leq(self, a: str, b: str, *, span: Span | None = None, source: str | None = None) -> bool:
        """Return True iff a <= b in the lattice (a is at least as trusted as b)."""
        self.require_level(a, span=span, source=source)
        self.require_level(b, span=span, source=source)
        return b in self._closure[a]

    def join(self, a: str, b: str, *, span: Span | None = None, source: str | None = None) -> str:
        """Return the unique least upper bound a \\sqcup b."""
        self.require_level(a, span=span, source=source)
        self.require_level(b, span=span, source=source)
        return self._lub_table[(a, b)]

    def join_all(self, levels: Iterable[str], *, span: Span | None = None, source: str | None = None) -> str:
        acc = self.bottom
        for lvl in levels:
            acc = self.join(acc, lvl, span=span, source=source)
        return acc
