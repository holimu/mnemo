"""Pluggable storage backends for Mnemo's content-addressed versioned memory graph.

Includes:
- InMemoryBackend (default fast runtime / test backend)
- SQLiteMemoryBackend (stdlib sqlite3 cross-process persistent backend)
- MarkdownVaultBackend (human-readable Markdown export & constrained Frontmatter import)
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, field
import hashlib
import json
from pathlib import Path
import sqlite3
from typing import Any


def canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def sha256_hex(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


@dataclass
class MemoryNode:
    """Versioned, content-addressed memory asset with out-of-band provenance."""

    node_id: str
    content_hash: str
    layer: str              # e.g. "LabMem.facts"
    layer_kind: str         # "rule" | "fact" | "lesson" | "episode"
    region: str             # "global" | "shared" | "tenant" | "private"
    tenant_id: str | None
    status: str             # "Active" | "Superseded" | "Retracted" | "Archived"
    key_fingerprint: str
    payload: Any            # clean domain data (dict or str)
    provenance: str         # out-of-band lattice label (e.g. "Trusted", "Verified")
    strength: float = 1.0
    half_life: float = 7.0
    version: int = 1
    author: str = "system"
    source_refs: list[str] = field(default_factory=list)
    created_at: str = "1970-01-01T00:00:00Z"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> MemoryNode:
        return cls(**data)


@dataclass(frozen=True)
class MemoryEdge:
    """Directed lineage/conflict/tombstone edge in the memory graph."""

    src_id: str
    dst_id: str
    kind: str  # "derived_from" | "supersedes" | "contradicts" | "retracted_by"
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "src_id": self.src_id,
            "dst_id": self.dst_id,
            "kind": self.kind,
            "metadata": dict(self.metadata),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> MemoryEdge:
        return cls(
            src_id=data["src_id"],
            dst_id=data["dst_id"],
            kind=data["kind"],
            metadata=dict(data.get("metadata") or {}),
        )


@dataclass(frozen=True)
class Tombstone:
    """Tombstone record preventing retracted keys from zombie write-back during distill."""

    layer: str
    key_fingerprint: str
    node_id: str
    reason: str
    created_at: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Tombstone:
        return cls(**data)


class BaseMemoryBackend(ABC):
    """Abstract storage driver interface for Mnemo memory graphs."""

    @abstractmethod
    def load_nodes(self) -> list[MemoryNode]:
        ...

    @abstractmethod
    def load_edges(self) -> list[MemoryEdge]:
        ...

    @abstractmethod
    def load_tombstones(self) -> list[Tombstone]:
        ...

    @abstractmethod
    def save_node(self, node: MemoryNode) -> None:
        ...

    @abstractmethod
    def save_edge(self, edge: MemoryEdge) -> None:
        ...

    @abstractmethod
    def save_tombstone(self, tombstone: Tombstone) -> None:
        ...

    @abstractmethod
    def save_orphan_snapshot(self, snap_id: str, payload: dict[str, Any]) -> None:
        ...

    @abstractmethod
    def delete_orphan_snapshots(self) -> int:
        ...

    def replace_all(
        self,
        nodes: list[MemoryNode],
        edges: list[MemoryEdge],
        tombstones: list[Tombstone],
    ) -> None:
        for n in nodes:
            self.save_node(n)
        for e in edges:
            self.save_edge(e)
        for t in tombstones:
            self.save_tombstone(t)

    def snapshot_hash(self) -> str:
        nodes = sorted((n.to_dict() for n in self.load_nodes()), key=lambda d: d["node_id"])
        edges = sorted(
            (e.to_dict() for e in self.load_edges()),
            key=lambda d: (d["src_id"], d["dst_id"], d["kind"]),
        )
        tombs = sorted(
            (t.to_dict() for t in self.load_tombstones()),
            key=lambda d: (d["layer"], d["key_fingerprint"], d["node_id"]),
        )
        return sha256_hex(canonical_json({"nodes": nodes, "edges": edges, "tombstones": tombs}))


class InMemoryBackend(BaseMemoryBackend):
    """Fast in-memory backend used by default in tests and ephemeral runs."""

    def __init__(self) -> None:
        self._nodes: dict[str, MemoryNode] = {}
        self._edges: list[MemoryEdge] = []
        self._edge_keys: set[tuple[str, str, str]] = set()
        self._tombstones: dict[tuple[str, str], Tombstone] = {}
        self._orphan_snapshots: dict[str, dict[str, Any]] = {}

    def load_nodes(self) -> list[MemoryNode]:
        return [MemoryNode.from_dict(n.to_dict()) for n in self._nodes.values()]

    def load_edges(self) -> list[MemoryEdge]:
        return list(self._edges)

    def load_tombstones(self) -> list[Tombstone]:
        return list(self._tombstones.values())

    def save_node(self, node: MemoryNode) -> None:
        self._nodes[node.node_id] = MemoryNode.from_dict(node.to_dict())

    def save_edge(self, edge: MemoryEdge) -> None:
        key = (edge.src_id, edge.dst_id, edge.kind)
        if key not in self._edge_keys:
            self._edge_keys.add(key)
            self._edges.append(edge)

    def save_tombstone(self, tombstone: Tombstone) -> None:
        self._tombstones[(tombstone.layer, tombstone.key_fingerprint)] = tombstone

    def save_orphan_snapshot(self, snap_id: str, payload: dict[str, Any]) -> None:
        self._orphan_snapshots[snap_id] = dict(payload)

    def delete_orphan_snapshots(self) -> int:
        count = len(self._orphan_snapshots)
        self._orphan_snapshots.clear()
        return count


class SQLiteMemoryBackend(BaseMemoryBackend):
    """Persistent memory graph driver built exclusively on Python stdlib sqlite3."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS nodes (
                    node_id TEXT PRIMARY KEY,
                    content_hash TEXT NOT NULL,
                    layer TEXT NOT NULL,
                    layer_kind TEXT NOT NULL,
                    region TEXT NOT NULL,
                    tenant_id TEXT,
                    status TEXT NOT NULL,
                    key_fingerprint TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    provenance TEXT NOT NULL,
                    strength REAL NOT NULL,
                    half_life REAL NOT NULL,
                    version INTEGER NOT NULL,
                    author TEXT NOT NULL,
                    source_refs_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS edges (
                    src_id TEXT NOT NULL,
                    dst_id TEXT NOT NULL,
                    kind TEXT NOT NULL,
                    metadata_json TEXT NOT NULL,
                    PRIMARY KEY (src_id, dst_id, kind)
                );
                CREATE TABLE IF NOT EXISTS tombstones (
                    layer TEXT NOT NULL,
                    key_fingerprint TEXT NOT NULL,
                    node_id TEXT NOT NULL,
                    reason TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    PRIMARY KEY (layer, key_fingerprint)
                );
                CREATE TABLE IF NOT EXISTS orphan_snapshots (
                    snap_id TEXT PRIMARY KEY,
                    payload_json TEXT NOT NULL
                );
                """
            )

    def load_nodes(self) -> list[MemoryNode]:
        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM nodes ORDER BY node_id").fetchall()
        return [
            MemoryNode(
                node_id=r["node_id"],
                content_hash=r["content_hash"],
                layer=r["layer"],
                layer_kind=r["layer_kind"],
                region=r["region"],
                tenant_id=r["tenant_id"],
                status=r["status"],
                key_fingerprint=r["key_fingerprint"],
                payload=json.loads(r["payload_json"]),
                provenance=r["provenance"],
                strength=float(r["strength"]),
                half_life=float(r["half_life"]),
                version=int(r["version"]),
                author=r["author"],
                source_refs=json.loads(r["source_refs_json"]),
                created_at=r["created_at"],
            )
            for r in rows
        ]

    def load_edges(self) -> list[MemoryEdge]:
        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM edges ORDER BY src_id, dst_id, kind").fetchall()
        return [
            MemoryEdge(
                src_id=r["src_id"],
                dst_id=r["dst_id"],
                kind=r["kind"],
                metadata=json.loads(r["metadata_json"]),
            )
            for r in rows
        ]

    def load_tombstones(self) -> list[Tombstone]:
        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM tombstones ORDER BY layer, key_fingerprint").fetchall()
        return [
            Tombstone(
                layer=r["layer"],
                key_fingerprint=r["key_fingerprint"],
                node_id=r["node_id"],
                reason=r["reason"],
                created_at=r["created_at"],
            )
            for r in rows
        ]

    def save_node(self, node: MemoryNode) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO nodes (
                    node_id, content_hash, layer, layer_kind, region, tenant_id,
                    status, key_fingerprint, payload_json, provenance, strength,
                    half_life, version, author, source_refs_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    node.node_id,
                    node.content_hash,
                    node.layer,
                    node.layer_kind,
                    node.region,
                    node.tenant_id,
                    node.status,
                    node.key_fingerprint,
                    json.dumps(node.payload, ensure_ascii=False, sort_keys=True),
                    node.provenance,
                    node.strength,
                    node.half_life,
                    node.version,
                    node.author,
                    json.dumps(node.source_refs, ensure_ascii=False),
                    node.created_at,
                ),
            )

    def save_edge(self, edge: MemoryEdge) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO edges (src_id, dst_id, kind, metadata_json)
                VALUES (?, ?, ?, ?)
                """,
                (
                    edge.src_id,
                    edge.dst_id,
                    edge.kind,
                    json.dumps(edge.metadata, ensure_ascii=False, sort_keys=True),
                ),
            )

    def save_tombstone(self, tombstone: Tombstone) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO tombstones (layer, key_fingerprint, node_id, reason, created_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (
                    tombstone.layer,
                    tombstone.key_fingerprint,
                    tombstone.node_id,
                    tombstone.reason,
                    tombstone.created_at,
                ),
            )

    def save_orphan_snapshot(self, snap_id: str, payload: dict[str, Any]) -> None:
        with self._connect() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO orphan_snapshots (snap_id, payload_json) VALUES (?, ?)",
                (snap_id, json.dumps(payload, ensure_ascii=False, sort_keys=True)),
            )

    def delete_orphan_snapshots(self) -> int:
        with self._connect() as conn:
            cur = conn.execute("DELETE FROM orphan_snapshots")
            return int(cur.rowcount)


class MarkdownVaultBackend(BaseMemoryBackend):
    """Human-readable Markdown Vault backend with constrained flat Frontmatter + JSON payload.

    Directory structure:
        <vault_dir>/
            rules/<node_id>.md
            facts/<node_id>.md
            lessons/<node_id>.md
            episodes/<node_id>.md
            _graph.json   (edges + tombstones)
    """

    _SUBDIRS = {
        "rule": "rules",
        "fact": "facts",
        "lesson": "lessons",
        "episode": "episodes",
    }

    def __init__(self, vault_dir: str | Path) -> None:
        self.vault_dir = Path(vault_dir)
        self.vault_dir.mkdir(parents=True, exist_ok=True)
        for sub in self._SUBDIRS.values():
            (self.vault_dir / sub).mkdir(parents=True, exist_ok=True)
        self._orphan_snapshots: dict[str, dict[str, Any]] = {}

    def _graph_meta_path(self) -> Path:
        return self.vault_dir / "_graph.json"

    def _load_meta(self) -> dict[str, Any]:
        p = self._graph_meta_path()
        if not p.exists():
            return {"edges": [], "tombstones": []}
        return json.loads(p.read_text(encoding="utf-8"))

    def _save_meta(self, data: dict[str, Any]) -> None:
        self._graph_meta_path().write_text(
            json.dumps(data, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )

    @staticmethod
    def _render_markdown(node: MemoryNode) -> str:
        fm_lines = [
            "---",
            f"node_id: {node.node_id}",
            f"content_hash: {node.content_hash}",
            f"layer: {node.layer}",
            f"layer_kind: {node.layer_kind}",
            f"region: {node.region}",
            f"tenant_id: {node.tenant_id if node.tenant_id is not None else ''}",
            f"status: {node.status}",
            f"key_fingerprint: {node.key_fingerprint}",
            f"provenance: {node.provenance}",
            f"strength: {node.strength}",
            f"half_life: {node.half_life}",
            f"version: {node.version}",
            f"author: {node.author}",
            f"source_refs: {json.dumps(node.source_refs, ensure_ascii=False)}",
            f"created_at: {node.created_at}",
            "---",
            "",
            f"# {node.layer} ({node.node_id})",
            "",
            "```json",
            json.dumps(node.payload, ensure_ascii=False, indent=2, sort_keys=True),
            "```",
            "",
        ]
        return "\n".join(fm_lines)

    @staticmethod
    def _parse_markdown(text: str) -> MemoryNode:
        lines = text.splitlines()
        if not lines or lines[0].strip() != "---":
            raise ValueError("Markdown vault note missing opening frontmatter '---'")
        meta: dict[str, str] = {}
        idx = 1
        while idx < len(lines) and lines[idx].strip() != "---":
            line = lines[idx]
            if ":" in line:
                k, v = line.split(":", 1)
                meta[k.strip()] = v.strip()
            idx += 1
        body = "\n".join(lines[idx + 1 :])
        fence_start = body.find("```json")
        if fence_start == -1:
            raise ValueError("Markdown vault note missing ```json payload block")
        json_start = body.find("\n", fence_start) + 1
        fence_end = body.find("\n```", json_start)
        payload = json.loads(body[json_start:fence_end].strip())
        tenant_raw = meta.get("tenant_id", "")
        return MemoryNode(
            node_id=meta["node_id"],
            content_hash=meta["content_hash"],
            layer=meta["layer"],
            layer_kind=meta["layer_kind"],
            region=meta["region"],
            tenant_id=tenant_raw if tenant_raw else None,
            status=meta["status"],
            key_fingerprint=meta["key_fingerprint"],
            payload=payload,
            provenance=meta["provenance"],
            strength=float(meta["strength"]),
            half_life=float(meta["half_life"]),
            version=int(meta["version"]),
            author=meta["author"],
            source_refs=json.loads(meta.get("source_refs", "[]")),
            created_at=meta["created_at"],
        )

    def save_node(self, node: MemoryNode) -> None:
        subdir = self._SUBDIRS.get(node.layer_kind, "episodes")
        safe_name = node.node_id.replace("/", "_").replace(":", "_")
        target = self.vault_dir / subdir / f"{safe_name}.md"
        target.write_text(self._render_markdown(node), encoding="utf-8")

    def load_nodes(self) -> list[MemoryNode]:
        nodes: list[MemoryNode] = []
        for sub in self._SUBDIRS.values():
            folder = self.vault_dir / sub
            if not folder.exists():
                continue
            for md_file in sorted(folder.glob("*.md")):
                nodes.append(self._parse_markdown(md_file.read_text(encoding="utf-8")))
        nodes.sort(key=lambda n: n.node_id)
        return nodes

    def save_edge(self, edge: MemoryEdge) -> None:
        meta = self._load_meta()
        existing = {(e["src_id"], e["dst_id"], e["kind"]) for e in meta["edges"]}
        key = (edge.src_id, edge.dst_id, edge.kind)
        if key not in existing:
            meta["edges"].append(edge.to_dict())
            self._save_meta(meta)

    def load_edges(self) -> list[MemoryEdge]:
        meta = self._load_meta()
        return [MemoryEdge.from_dict(e) for e in meta.get("edges", [])]

    def save_tombstone(self, tombstone: Tombstone) -> None:
        meta = self._load_meta()
        tombs = [
            t
            for t in meta.get("tombstones", [])
            if not (t["layer"] == tombstone.layer and t["key_fingerprint"] == tombstone.key_fingerprint)
        ]
        tombs.append(tombstone.to_dict())
        meta["tombstones"] = tombs
        self._save_meta(meta)

    def load_tombstones(self) -> list[Tombstone]:
        meta = self._load_meta()
        return [Tombstone.from_dict(t) for t in meta.get("tombstones", [])]

    def save_orphan_snapshot(self, snap_id: str, payload: dict[str, Any]) -> None:
        self._orphan_snapshots[snap_id] = dict(payload)

    def delete_orphan_snapshots(self) -> int:
        count = len(self._orphan_snapshots)
        self._orphan_snapshots.clear()
        return count
