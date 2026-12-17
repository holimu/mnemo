"""Semantic GC / Memory Curator for decay, contradiction audits, and orphan snapshot cleanup."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from core.memgraph import MemoryGraph
from core.sandbox import SandboxManager


@dataclass
class GCReport:
    decay_steps: int
    archive_threshold: float
    decayed_nodes: list[dict[str, Any]] = field(default_factory=list)
    archived_node_ids: list[str] = field(default_factory=list)
    unresolved_contradictions: list[dict[str, Any]] = field(default_factory=list)
    cleaned_orphan_snapshots: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "decay_steps": self.decay_steps,
            "archive_threshold": self.archive_threshold,
            "decayed_count": len(self.decayed_nodes),
            "decayed_nodes": list(self.decayed_nodes),
            "archived_count": len(self.archived_node_ids),
            "archived_node_ids": list(self.archived_node_ids),
            "unresolved_contradictions": list(self.unresolved_contradictions),
            "cleaned_orphan_snapshots": self.cleaned_orphan_snapshots,
        }


class SemanticGC:
    """Performs deterministic semantic memory maintenance on a MemoryGraph.

    Operations:
    1. Exponential half-life decay on Active Lesson nodes; archive nodes below threshold.
    2. Scan and report unresolved `contradicts` edges whose endpoints are both still Active.
    3. Clean up orphan uncommitted sandbox/backend snapshots.
    """

    def __init__(self, graph: MemoryGraph, sandbox_manager: SandboxManager | None = None) -> None:
        self.graph = graph
        self.sandbox_manager = sandbox_manager

    def run(
        self,
        *,
        decay_steps: int = 1,
        archive_threshold: float = 0.25,
        layer: str | None = None,
    ) -> GCReport:
        report = GCReport(decay_steps=decay_steps, archive_threshold=archive_threshold)

        # 1. Decay & archive low-strength Active Lesson nodes
        for node in self.graph.all_nodes():
            if node.layer_kind != "lesson" or node.status != "Active":
                continue
            if layer is not None and node.layer != layer:
                continue
            old_strength = node.strength
            hl = max(0.001, float(node.half_life))
            if decay_steps > 0:
                new_strength = round(old_strength * (0.5 ** (decay_steps / hl)), 6)
            else:
                new_strength = old_strength
            node.strength = new_strength
            archived = False
            if node.strength < archive_threshold:
                node.status = "Archived"
                archived = True
                report.archived_node_ids.append(node.node_id)
            node.content_hash = self.graph.compute_content_hash(
                node.layer, node.key_fingerprint, node.payload, node.status
            )
            self.graph.backend.save_node(node)
            report.decayed_nodes.append(
                {
                    "node_id": node.node_id,
                    "layer": node.layer,
                    "old_strength": old_strength,
                    "new_strength": new_strength,
                    "archived": archived,
                }
            )

        # 2. Report unresolved contradicts edges (both endpoints still Active)
        for edge in self.graph.all_edges():
            if edge.kind != "contradicts":
                continue
            src = self.graph.get_node(edge.src_id)
            dst = self.graph.get_node(edge.dst_id)
            if src is not None and dst is not None and src.status == "Active" and dst.status == "Active":
                report.unresolved_contradictions.append(
                    {
                        "src_id": edge.src_id,
                        "dst_id": edge.dst_id,
                        "layer": src.layer,
                        "key_fingerprint": src.key_fingerprint,
                        "src_payload": src.payload,
                        "dst_payload": dst.payload,
                    }
                )

        # 3. Clean orphan snapshots in backend + sandbox manager
        cleaned = self.graph.backend.delete_orphan_snapshots()
        if self.sandbox_manager is not None:
            cleaned += self.sandbox_manager.cleanup_orphans()
        report.cleaned_orphan_snapshots = cleaned
        return report
