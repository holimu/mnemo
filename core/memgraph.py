"""Versioned MemoryGraph, declarative view projector, and memory mutation algebra."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
import math
import re
from typing import Any, Callable

from core.backends import (
    BaseMemoryBackend,
    InMemoryBackend,
    MemoryEdge,
    MemoryNode,
    Tombstone,
    canonical_json,
    sha256_hex,
)
from core.errors import MnemoRuntimeError


@dataclass(frozen=True)
class Principal:
    """External caller identity for tenant-isolated views."""

    tenant_id: str | None
    authenticated: bool = False
    name: str = "anonymous"

    @classmethod
    def anonymous(cls) -> Principal:
        return cls(tenant_id=None, authenticated=False, name="anonymous")

    @classmethod
    def verified(cls, tenant_id: str, name: str | None = None) -> Principal:
        return cls(tenant_id=tenant_id, authenticated=True, name=name or tenant_id)


_SEARCH_STOPWORDS = frozenset(
    {
        "a", "an", "the", "is", "are", "was", "were", "be", "been", "being",
        "have", "has", "had", "do", "does", "did", "will", "would", "could",
        "should", "may", "might", "can", "to", "of", "in", "for", "on", "with",
        "at", "by", "from", "as", "into", "about", "that", "this", "these",
        "those", "it", "its", "i", "me", "my", "mine", "you", "your", "we",
        "our", "they", "their", "what", "which", "who", "whom", "when", "where",
        "why", "how", "and", "or", "but", "if", "so", "than", "then", "too",
        "very", "just", "not", "no", "yes", "any", "all", "some", "many",
        "much", "more", "most", "tell", "say", "said", "talk", "talked",
    }
)


def _tokenize_search(text: str) -> list[str]:
    tokens = re.findall(r"[a-z0-9_]+", text.lower())
    filtered = [t for t in tokens if t not in _SEARCH_STOPWORDS and len(t) > 1]
    return filtered or tokens


@dataclass
class RenderedView:
    """Projected model-ready context with out-of-band provenance hidden and ephemeral handles."""

    prompt_text: str
    handle_map: dict[str, str]  # e.g. {"#F1": "fact-0001"}
    rules: list[dict[str, Any]]
    facts: list[dict[str, Any]]
    lessons: list[dict[str, Any]]
    tenant_items: list[dict[str, Any]]
    stripped_fields: list[str]
    token_estimate: int
    budget: int
    truncated_count: int = 0
    pinned_rule_hash: str | None = None
    evidence: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "prompt_text": self.prompt_text,
            "handle_map": dict(self.handle_map),
            "rules": list(self.rules),
            "facts": list(self.facts),
            "lessons": list(self.lessons),
            "tenant_items": list(self.tenant_items),
            "evidence": list(self.evidence),
            "stripped_fields": list(self.stripped_fields),
            "token_estimate": self.token_estimate,
            "budget": self.budget,
            "truncated_count": self.truncated_count,
            "pinned_rule_hash": self.pinned_rule_hash,
        }


class MemoryGraph:
    """Content-addressed versioned memory graph supporting Mnemo's memory algebra.

    Supports:
    - assert_node (with automatic same-key contradiction detection)
    - supersede_node (Active -> Superseded + supersedes edge)
    - retract_node (Active -> Retracted + tombstone preventing zombie write-back)
    - distill_lessons (verified extraction skipping tombstoned keys + derived_from edge)
    - project_view (out-of-band provenance hiding, strip blind-review, tenant isolation, token budget)
    - transactional cloning & commit to persistent backends
    """

    def __init__(self, backend: BaseMemoryBackend | None = None) -> None:
        self.backend: BaseMemoryBackend = backend or InMemoryBackend()
        self._nodes: dict[str, MemoryNode] = {}
        self._edges: list[MemoryEdge] = []
        self._edge_keys: set[tuple[str, str, str]] = set()
        self._tombstones: dict[tuple[str, str], Tombstone] = {}
        self._seq: int = 0
        self._logical_clock: int = 0
        self._load_from_backend()

    def _load_from_backend(self) -> None:
        for node in self.backend.load_nodes():
            self._nodes[node.node_id] = node
            # Keep sequence counter monotonically above existing node ids
            m = re.search(r"(\d+)$", node.node_id)
            if m:
                self._seq = max(self._seq, int(m.group(1)))
        for edge in self.backend.load_edges():
            key = (edge.src_id, edge.dst_id, edge.kind)
            if key not in self._edge_keys:
                self._edge_keys.add(key)
                self._edges.append(edge)
        for tomb in self.backend.load_tombstones():
            self._tombstones[(tomb.layer, tomb.key_fingerprint)] = tomb

    def _next_id(self, prefix: str) -> str:
        self._seq += 1
        return f"{prefix}-{self._seq:04d}"

    def _next_timestamp(self) -> str:
        self._logical_clock += 1
        return f"2026-01-01T00:00:{self._logical_clock:02d}Z"

    @staticmethod
    def compute_key_fingerprint(payload: Any, key_fields: list[str] | None = None) -> str:
        if isinstance(payload, dict) and key_fields:
            key_data = {k: payload.get(k) for k in key_fields}
            return "key:" + canonical_json(key_data)
        if isinstance(payload, dict):
            # Fallback to topic/pattern/id if present
            for candidate in ("topic", "pattern", "key", "id"):
                if candidate in payload:
                    return f"key:{candidate}={payload[candidate]}"
        return "hash:" + sha256_hex(canonical_json(payload))[:16]

    @staticmethod
    def compute_content_hash(layer: str, key_fp: str, payload: Any, status: str = "Active") -> str:
        return sha256_hex(
            canonical_json({"layer": layer, "key": key_fp, "payload": payload, "status": status})
        )

    # ------------------------------------------------------------------
    # Transactional Overlay & Persistence
    # ------------------------------------------------------------------

    def clone_overlay(self) -> MemoryGraph:
        """Create an isolated in-memory transactional copy of this graph."""
        overlay_backend = InMemoryBackend()
        overlay_backend.replace_all(self.all_nodes(), self.all_edges(), self.all_tombstones())
        g = MemoryGraph(overlay_backend)
        g._seq = self._seq
        g._logical_clock = self._logical_clock
        return g

    def flush_to(self, target_backend: BaseMemoryBackend) -> None:
        """Commit all nodes, edges, and tombstones to a target backend (e.g. SQLite or MarkdownVault)."""
        target_backend.replace_all(self.all_nodes(), self.all_edges(), self.all_tombstones())

    def snapshot_hash(self) -> str:
        nodes = sorted((n.to_dict() for n in self._nodes.values()), key=lambda d: d["node_id"])
        edges = sorted(
            (e.to_dict() for e in self._edges),
            key=lambda d: (d["src_id"], d["dst_id"], d["kind"]),
        )
        tombs = sorted(
            (t.to_dict() for t in self._tombstones.values()),
            key=lambda d: (d["layer"], d["key_fingerprint"], d["node_id"]),
        )
        return sha256_hex(canonical_json({"nodes": nodes, "edges": edges, "tombstones": tombs}))

    # ------------------------------------------------------------------
    # Core Memory Algebra Operations
    # ------------------------------------------------------------------

    def assert_node(
        self,
        *,
        layer: str,
        layer_kind: str,
        payload: Any,
        provenance: str = "Trusted",
        region: str = "shared",
        tenant_id: str | None = None,
        key_fields: list[str] | None = None,
        author: str = "system",
        half_life: float = 7.0,
        source_refs: list[str] | None = None,
    ) -> MemoryNode:
        key_fp = self.compute_key_fingerprint(payload, key_fields)
        node_id = self._next_id(layer_kind)
        chash = self.compute_content_hash(layer, key_fp, payload, "Active")

        # Detect same-key contradictions among Active nodes in same layer & tenant
        contradictions: list[MemoryNode] = []
        if layer_kind == "fact":
            for existing in self._nodes.values():
                if (
                    existing.layer == layer
                    and existing.tenant_id == tenant_id
                    and existing.status == "Active"
                    and existing.key_fingerprint == key_fp
                    and canonical_json(existing.payload) != canonical_json(payload)
                ):
                    contradictions.append(existing)

        node = MemoryNode(
            node_id=node_id,
            content_hash=chash,
            layer=layer,
            layer_kind=layer_kind,
            region=region,
            tenant_id=tenant_id,
            status="Active",
            key_fingerprint=key_fp,
            payload=payload,
            provenance=provenance,
            strength=1.0,
            half_life=half_life,
            version=1,
            author=author,
            source_refs=list(source_refs or []),
            created_at=self._next_timestamp(),
        )
        self._store_node(node)

        for other in contradictions:
            self._store_edge(
                MemoryEdge(
                    src_id=node.node_id,
                    dst_id=other.node_id,
                    kind="contradicts",
                    metadata={"key_fingerprint": key_fp, "layer": layer},
                )
            )
        return node

    def supersede_node(
        self,
        *,
        layer: str,
        old_node_id: str,
        new_payload: Any,
        provenance: str = "Verified",
        key_fields: list[str] | None = None,
        author: str = "system",
        source_refs: list[str] | None = None,
    ) -> MemoryNode:
        old = self._nodes.get(old_node_id)
        if old is None:
            raise MnemoRuntimeError(f"cannot supersede unknown memory node '{old_node_id}'")
        if old.layer_kind == "rule":
            raise MnemoRuntimeError(f"cannot supersede pinned rule node '{old_node_id}'")

        old.status = "Superseded"
        old.content_hash = self.compute_content_hash(old.layer, old.key_fingerprint, old.payload, "Superseded")
        self._store_node(old)

        key_fp = self.compute_key_fingerprint(new_payload, key_fields)
        new_id = self._next_id(old.layer_kind)
        refs: list[str] = [old.node_id]
        for ref in source_refs or []:
            if ref and ref not in refs:
                refs.append(ref)
        new_node = MemoryNode(
            node_id=new_id,
            content_hash=self.compute_content_hash(layer, key_fp, new_payload, "Active"),
            layer=layer,
            layer_kind=old.layer_kind,
            region=old.region,
            tenant_id=old.tenant_id,
            status="Active",
            key_fingerprint=key_fp,
            payload=new_payload,
            provenance=provenance,
            strength=1.0,
            half_life=old.half_life,
            version=old.version + 1,
            author=author,
            source_refs=refs,
            created_at=self._next_timestamp(),
        )
        self._store_node(new_node)
        self._store_edge(
            MemoryEdge(
                src_id=new_node.node_id,
                dst_id=old.node_id,
                kind="supersedes",
                metadata={"layer": layer},
            )
        )
        for ref in source_refs or []:
            if ref and ref != old.node_id:
                self._store_edge(
                    MemoryEdge(
                        src_id=new_node.node_id,
                        dst_id=ref,
                        kind="derived_from",
                        metadata={"layer": layer},
                    )
                )
        return new_node

    def retract_node(
        self,
        *,
        layer: str,
        node_id: str,
        reason: str = "retracted",
    ) -> Tombstone:
        target = self._nodes.get(node_id)
        if target is None:
            raise MnemoRuntimeError(f"cannot retract unknown memory node '{node_id}'")
        if target.layer_kind == "rule":
            raise MnemoRuntimeError(f"cannot retract pinned rule node '{node_id}'")

        target.status = "Retracted"
        target.content_hash = self.compute_content_hash(
            target.layer, target.key_fingerprint, target.payload, "Retracted"
        )
        self._store_node(target)

        tomb_id = f"tombstone:{target.node_id}"
        tomb = Tombstone(
            layer=layer,
            key_fingerprint=target.key_fingerprint,
            node_id=target.node_id,
            reason=reason,
            created_at=self._next_timestamp(),
        )
        self._tombstones[(layer, target.key_fingerprint)] = tomb
        self.backend.save_tombstone(tomb)

        self._store_edge(
            MemoryEdge(
                src_id=tomb_id,
                dst_id=target.node_id,
                kind="retracted_by",
                metadata={"reason": reason, "key_fingerprint": target.key_fingerprint},
            )
        )
        return tomb

    def is_tombstoned(self, key_fingerprint: str, *, layer: str | None = None) -> bool:
        """Check whether a logical key fingerprint has been retracted (anti-zombie check)."""
        for (t_layer, t_fp) in self._tombstones:
            if t_fp == key_fingerprint and (layer is None or t_layer == layer):
                return True
        # Also match raw key value inside key:{...} across layers (e.g. fact topic retracted -> lesson skips it)
        raw_val = self._extract_key_value(key_fingerprint)
        if raw_val is not None:
            for (_, t_fp) in self._tombstones:
                if self._extract_key_value(t_fp) == raw_val:
                    return True
        return False

    @staticmethod
    def _extract_key_value(fp: str) -> str | None:
        if fp.startswith("key:{"):
            try:
                import json

                d = json.loads(fp[len("key:") :])
                if isinstance(d, dict) and len(d) == 1:
                    return str(next(iter(d.values())))
            except Exception:
                return None
        if fp.startswith("key:") and "=" in fp:
            return fp.split("=", 1)[1]
        return None

    def distill_lessons(
        self,
        *,
        source_layer: str,
        target_layer: str,
        key_fields: list[str] | None = None,
        half_life: float = 7.0,
        allowed_provenances: set[str] | None = None,
    ) -> list[MemoryNode]:
        """Distill structured Lesson nodes from episode records, skipping any tombstoned keys."""
        allowed = allowed_provenances or {"Trusted", "Verified", "Empirical"}
        episodes = [
            n
            for n in self._nodes.values()
            if n.layer == source_layer and n.status == "Active" and n.provenance in allowed
        ]
        created: list[MemoryNode] = []
        seen_fps: set[str] = set()

        for ep in episodes:
            if isinstance(ep.payload, dict):
                lesson_payload = dict(ep.payload)
                if key_fields:
                    text_val = str(lesson_payload.get("text") or "")
                    text_prefix = text_val.split(":", 1)[0].strip() if ":" in text_val else ""
                    for kf in key_fields:
                        if kf not in lesson_payload:
                            lesson_payload[kf] = str(
                                lesson_payload.get("topic")
                                or lesson_payload.get("pattern")
                                or text_prefix
                                or ep.node_id
                            )
            else:
                text = str(ep.payload)
                pattern = text.split(":", 1)[0].strip() if ":" in text else text[:40]
                advice = text.split(":", 1)[1].strip() if ":" in text else text
                if key_fields:
                    lesson_payload = {key_fields[0]: pattern, "advice": advice}
                else:
                    lesson_payload = {"pattern": pattern, "advice": advice}

            fp = self.compute_key_fingerprint(lesson_payload, key_fields)
            # Anti-zombie guard: never re-create a lesson for a retracted key!
            if self.is_tombstoned(fp):
                continue
            if fp in seen_fps:
                continue
            seen_fps.add(fp)

            lesson = self.assert_node(
                layer=target_layer,
                layer_kind="lesson",
                payload=lesson_payload,
                provenance=ep.provenance,
                region=ep.region,
                tenant_id=ep.tenant_id,
                key_fields=key_fields,
                author="distiller",
                half_life=half_life,
                source_refs=[ep.node_id],
            )
            self._store_edge(
                MemoryEdge(
                    src_id=lesson.node_id,
                    dst_id=ep.node_id,
                    kind="derived_from",
                    metadata={"source_layer": source_layer},
                )
            )
            created.append(lesson)
        return created

    # ------------------------------------------------------------------
    # Query & Declarative View Projection
    # ------------------------------------------------------------------

    def get_node(self, node_id: str) -> MemoryNode | None:
        return self._nodes.get(node_id)

    def all_nodes(self) -> list[MemoryNode]:
        return sorted(self._nodes.values(), key=lambda n: n.node_id)

    def all_edges(self) -> list[MemoryEdge]:
        return list(self._edges)

    def all_tombstones(self) -> list[Tombstone]:
        return list(self._tombstones.values())

    def active_rules(self, layer: str) -> list[MemoryNode]:
        return [
            n
            for n in self.all_nodes()
            if n.layer == layer and n.layer_kind == "rule" and n.status == "Active"
        ]

    def rules_hash(self, layer: str) -> str:
        rules = self.active_rules(layer)
        return sha256_hex(canonical_json([r.content_hash for r in rules]))

    def query_facts(
        self,
        layer: str,
        *,
        predicate: Callable[[dict[str, Any]], bool] | None = None,
        tenant_id: str | None = None,
    ) -> list[MemoryNode]:
        result: list[MemoryNode] = []
        for n in self.all_nodes():
            if n.layer != layer or n.layer_kind != "fact" or n.status != "Active":
                continue
            if tenant_id is not None and n.tenant_id != tenant_id:
                continue
            if tenant_id is None and n.tenant_id is not None:
                continue
            if predicate is not None:
                if isinstance(n.payload, dict):
                    if not predicate(n.payload):
                        continue
                else:
                    continue
            result.append(n)
        return result

    @staticmethod
    def _bm25_rank(docs: list[list[str]], query_tokens: list[str]) -> list[float]:
        n_docs = len(docs)
        if n_docs == 0 or not query_tokens:
            return [0.0] * n_docs
        avgdl = sum(len(d) for d in docs) / n_docs if n_docs else 1.0
        avgdl = max(avgdl, 1.0)
        df: Counter[str] = Counter()
        for d in docs:
            for tok in set(d):
                df[tok] += 1
        k1, b = 1.5, 0.75
        scores: list[float] = []
        for d in docs:
            tf = Counter(d)
            dl = len(d) or 1
            score = 0.0
            for qt in query_tokens:
                if qt not in tf:
                    continue
                idf = math.log((n_docs - df[qt] + 0.5) / (df[qt] + 0.5) + 1.0)
                freq = tf[qt]
                score += idf * (freq * (k1 + 1.0)) / (freq + k1 * (1.0 - b + b * dl / avgdl))
            scores.append(score)
        return scores

    def query_facts_ranked(
        self,
        layer: str,
        query: str,
        *,
        top_k: int = 12,
        tenant_id: str | None = None,
        candidates: list[MemoryNode] | None = None,
    ) -> list[MemoryNode]:
        """Rank Active facts in `layer` (or `candidates`) by BM25 relevance, returning up to `top_k` chronologically."""
        if top_k <= 0:
            return []
        if candidates is not None:
            pool = [n for n in candidates if isinstance(n, MemoryNode) and n.status == "Active"]
        else:
            pool = self.query_facts(layer, tenant_id=tenant_id)
        if not pool:
            return []
        q_tokens = _tokenize_search(query)
        if not q_tokens or len(pool) <= top_k:
            return sorted(pool, key=lambda n: n.node_id)[:top_k]

        docs = [_tokenize_search(canonical_json(n.payload)) for n in pool]
        scores = self._bm25_rank(docs, q_tokens)
        ranked = sorted(
            zip(scores, pool),
            key=lambda item: (-item[0], item[1].node_id),
        )
        selected = [item[1] for item in ranked[:top_k]]
        # Preserve chronological order among the selected top-k facts for temporal clarity
        selected.sort(key=lambda n: n.node_id)
        return selected

    @classmethod
    def _extract_best_excerpt(cls, raw_text: str, query: str, max_chars: int = 900) -> str:
        text = raw_text.strip()
        if len(text) <= max_chars:
            return text
        # Split into dialogue turns or paragraphs if structured, otherwise overlapping chunks
        turn_splits = re.split(r"(?=\n\[\d+\]\s+(?:USER|ASSISTANT):)", text)
        if len(turn_splits) >= 2:
            segments: list[str] = []
            # Pair adjacent turns so user question + assistant reply stay together
            header = turn_splits[0].strip()
            body = [s.strip() for s in turn_splits[1:] if s.strip()]
            for i in range(0, len(body), 2):
                seg = "\n".join(body[i : i + 2])
                if header.startswith("==="):
                    seg = f"{header}\n{seg}"
                segments.append(seg)
        else:
            paras = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
            if len(paras) >= 2:
                segments = paras
            else:
                step = max(200, max_chars // 2)
                segments = [text[i : i + max_chars] for i in range(0, len(text), step)]

        q_tokens = _tokenize_search(query)
        if not q_tokens:
            return segments[0][:max_chars]

        docs = [_tokenize_search(seg) for seg in segments]
        scores = cls._bm25_rank(docs, q_tokens)
        best_idx = max(range(len(segments)), key=lambda i: (scores[i], -i))
        best = segments[best_idx]
        if len(best) > max_chars:
            best = best[:max_chars] + " ...[truncated]"
        return best

    def expand_sources(
        self,
        targets: str | MemoryNode | list[MemoryNode],
        *,
        query: str = "",
        top_k: int = 2,
        max_snippet_chars: int = 900,
    ) -> list[MemoryNode]:
        """Follow `source_refs` / `derived_from` edges from facts back to raw source episodes on demand."""
        if top_k <= 0:
            return []
        if isinstance(targets, str):
            # Layer path: pick the top relevant Active facts first, then drill down to their raw episodes
            fact_nodes = (
                self.query_facts_ranked(targets, query, top_k=max(top_k * 2, 4))
                if query.strip()
                else self.query_facts(targets)[-max(top_k * 2, 4) :]
            )
            # Re-rank candidate facts by relevance and only drill down into strongly matching facts
            if query.strip() and fact_nodes:
                q_tokens = _tokenize_search(query)
                docs = [_tokenize_search(canonical_json(n.payload)) for n in fact_nodes]
                scores = self._bm25_rank(docs, q_tokens)
                max_sc = max(scores) if scores else 0.0
                floor = max(1e-9, 0.25 * max_sc)
                matched = [
                    (sc, n) for sc, n in zip(scores, fact_nodes) if sc >= floor
                ]
                fact_nodes = [
                    n for _, n in sorted(matched, key=lambda x: (-x[0], x[1].node_id))
                ]
        elif isinstance(targets, MemoryNode):
            fact_nodes = [targets]
        else:
            fact_nodes = [n for n in targets if isinstance(n, MemoryNode) and n.status == "Active"]

        # Map derived_from edges for fast lookup
        derived_map: dict[str, list[str]] = {}
        for edge in self._edges:
            if edge.kind == "derived_from":
                derived_map.setdefault(edge.src_id, []).append(edge.dst_id)

        evidence_nodes: list[MemoryNode] = []
        seen_keys: set[tuple[str, str]] = set()

        for fact in fact_nodes:
            if len(evidence_nodes) >= top_k:
                break
            candidate_ids = list(fact.source_refs) + derived_map.get(fact.node_id, [])
            direct_episodes: list[MemoryNode] = []
            fallback_episodes: list[MemoryNode] = []
            for rid in candidate_ids:
                src = self._nodes.get(rid)
                if src is None:
                    continue
                if src.layer_kind == "episode":
                    direct_episodes.append(src)
                elif src.layer_kind == "fact":
                    # Only used as fallback if the active fact itself has no direct episode source
                    for prid in list(src.source_refs) + derived_map.get(src.node_id, []):
                        psrc = self._nodes.get(prid)
                        if psrc is not None and psrc.layer_kind == "episode":
                            fallback_episodes.append(psrc)
            resolved_sources = direct_episodes if direct_episodes else fallback_episodes

            fact_topic = ""
            fact_hint = ""
            if isinstance(fact.payload, dict):
                fact_topic = str(fact.payload.get("topic") or "")
                fact_hint = f"{fact_topic} {fact.payload.get('detail', '')}"
            effective_query = f"{query} {fact_hint}".strip()

            for src in resolved_sources:
                if len(evidence_nodes) >= top_k:
                    break
                if isinstance(src.payload, dict):
                    raw_text = str(src.payload.get("text") or src.payload.get("content") or canonical_json(src.payload))
                    sdate = str(src.payload.get("session_date") or "")
                else:
                    raw_text = str(src.payload)
                    sdate = ""

                excerpt = self._extract_best_excerpt(raw_text, effective_query, max_chars=max_snippet_chars)
                dedup_key = (src.node_id, sha256_hex(excerpt)[:16])
                if dedup_key in seen_keys:
                    continue
                seen_keys.add(dedup_key)

                ev_payload: dict[str, Any] = {
                    "source_id": src.node_id,
                    "excerpt": excerpt,
                }
                if fact_topic:
                    ev_payload["fact_topic"] = fact_topic
                if sdate:
                    ev_payload["session_date"] = sdate

                evidence_nodes.append(
                    MemoryNode(
                        node_id=f"ev:{src.node_id}:{len(evidence_nodes)+1}",
                        content_hash=sha256_hex(canonical_json(ev_payload)),
                        layer=src.layer,
                        layer_kind="episode",
                        region=src.region,
                        tenant_id=src.tenant_id,
                        status="Active",
                        key_fingerprint=src.key_fingerprint,
                        payload=ev_payload,
                        provenance=src.provenance,
                        strength=src.strength,
                        half_life=src.half_life,
                        version=src.version,
                        author=src.author,
                        source_refs=[src.node_id],
                        created_at=src.created_at,
                    )
                )

        return evidence_nodes

    def query_lessons(
        self,
        layer: str,
        query: str,
        *,
        top_k: int = 3,
        tenant_id: str | None = None,
    ) -> list[MemoryNode]:
        q_tokens = set(re.findall(r"[a-z0-9_]+", query.lower()))
        scored: list[tuple[float, str, MemoryNode]] = []
        for n in self.all_nodes():
            if n.layer != layer or n.layer_kind != "lesson" or n.status != "Active":
                continue
            if tenant_id is not None and n.tenant_id != tenant_id:
                continue
            if tenant_id is None and n.tenant_id is not None:
                continue
            text = canonical_json(n.payload).lower()
            n_tokens = set(re.findall(r"[a-z0-9_]+", text))
            overlap = len(q_tokens & n_tokens)
            score = (1.0 + overlap) * n.strength
            scored.append((score, n.node_id, n))
        scored.sort(key=lambda item: (-item[0], item[1]))
        return [item[2] for item in scored[: max(0, top_k)]]

    def query_tenant_nodes(self, principal: Principal | None, *, layer: str | None = None) -> list[MemoryNode]:
        """Return Active nodes strictly scoped to an authenticated tenant.

        Unauthenticated or missing principals deterministically degrade to an empty view [].
        """
        if principal is None or not principal.authenticated or not principal.tenant_id:
            return []
        result: list[MemoryNode] = []
        for n in self.all_nodes():
            if n.status != "Active":
                continue
            if n.tenant_id != principal.tenant_id:
                continue
            if layer is not None and n.layer != layer:
                continue
            result.append(n)
        return result

    def project_view(
        self,
        *,
        must_rules: list[MemoryNode] | None = None,
        facts: list[MemoryNode] | None = None,
        lessons: list[MemoryNode] | None = None,
        evidence: list[MemoryNode] | None = None,
        tenant_principal: Principal | None = None,
        tenant_nodes: list[MemoryNode] | None = None,
        strip_fields: list[str] | None = None,
        budget_tokens: int = 2048,
    ) -> RenderedView:
        """Render a model-safe context view.

        Invariants:
        1. Out-of-band provenance/meta (provenance, author, version, source_refs) are NEVER rendered.
        2. `strip_fields` are removed from all fact/lesson/tenant payloads (blind review).
        3. `must_rules` are ALWAYS included and NEVER truncated by `budget_tokens`.
        4. Each rendered item receives a short ephemeral handle ([#R1], [#F1], [#L1], [#T1]).
        5. Unauthenticated `tenant_principal` yields an empty tenant section.
        """
        strip_set = set(strip_fields or [])
        handle_map: dict[str, str] = {}
        sections: list[str] = []
        used_tokens = 0
        truncated = 0

        def _estimate_tokens(text: str) -> int:
            return max(1, len(text) // 4 + 1)

        def _clean_payload(payload: Any) -> Any:
            if isinstance(payload, dict):
                return {k: v for k, v in payload.items() if k not in strip_set}
            return payload

        # 1. MUST rules (mandatory, never truncated)
        rendered_rules: list[dict[str, Any]] = []
        rule_lines: list[str] = []
        for idx, r in enumerate(must_rules or [], start=1):
            handle = f"#R{idx}"
            handle_map[handle] = r.node_id
            cleaned = _clean_payload(r.payload)
            rendered_rules.append({"handle": handle, "payload": cleaned})
            line = f"[{handle}] {cleaned if isinstance(cleaned, str) else canonical_json(cleaned)}"
            rule_lines.append(line)
            used_tokens += _estimate_tokens(line)
        if rule_lines:
            sections.append("[MUST RULES]\n" + "\n".join(rule_lines))

        # 2. ACTIVE FACTS (deduplicated, budget-enforced)
        rendered_facts: list[dict[str, Any]] = []
        fact_lines: list[str] = []
        seen_fact_hashes: set[str] = set()
        for f in facts or []:
            if f.status != "Active" or f.content_hash in seen_fact_hashes:
                continue
            seen_fact_hashes.add(f.content_hash)
            cleaned = _clean_payload(f.payload)
            handle = f"#F{len(rendered_facts) + 1}"
            line = f"[{handle}] {canonical_json(cleaned)}"
            cost = _estimate_tokens(line)
            if used_tokens + cost > budget_tokens:
                truncated += 1
                continue
            handle_map[handle] = f.node_id
            rendered_facts.append({"handle": handle, "payload": cleaned})
            fact_lines.append(line)
            used_tokens += cost
        if fact_lines:
            sections.append("[ACTIVE FACTS]\n" + "\n".join(fact_lines))

        # 3. RECALLED LESSONS (budget-enforced)
        rendered_lessons: list[dict[str, Any]] = []
        lesson_lines: list[str] = []
        seen_lesson_hashes: set[str] = set()
        for ls in lessons or []:
            if ls.status != "Active" or ls.content_hash in seen_lesson_hashes:
                continue
            seen_lesson_hashes.add(ls.content_hash)
            cleaned = _clean_payload(ls.payload)
            handle = f"#L{len(rendered_lessons) + 1}"
            line = f"[{handle}] {canonical_json(cleaned)}"
            cost = _estimate_tokens(line)
            if used_tokens + cost > budget_tokens:
                truncated += 1
                continue
            handle_map[handle] = ls.node_id
            rendered_lessons.append({"handle": handle, "payload": cleaned})
            lesson_lines.append(line)
            used_tokens += cost
        if lesson_lines:
            sections.append("[RECALLED LESSONS]\n" + "\n".join(lesson_lines))

        # 4. TENANT MEMORY (strict authentication gate)
        rendered_tenant: list[dict[str, Any]] = []
        tenant_lines: list[str] = []
        if tenant_principal is not None and tenant_principal.authenticated and tenant_principal.tenant_id:
            nodes = tenant_nodes if tenant_nodes is not None else self.query_tenant_nodes(tenant_principal)
            for tn in nodes:
                if tn.status != "Active" or tn.tenant_id != tenant_principal.tenant_id:
                    continue
                cleaned = _clean_payload(tn.payload)
                handle = f"#T{len(rendered_tenant) + 1}"
                line = f"[{handle}] {canonical_json(cleaned)}"
                cost = _estimate_tokens(line)
                if used_tokens + cost > budget_tokens:
                    truncated += 1
                    continue
                handle_map[handle] = tn.node_id
                rendered_tenant.append({"handle": handle, "payload": cleaned})
                tenant_lines.append(line)
                used_tokens += cost
        if tenant_lines:
            sections.append("[TENANT CONTEXT]\n" + "\n".join(tenant_lines))

        # 5. EXPANDED SOURCE EVIDENCE (two-tier raw drill-down, strictly budget-enforced)
        rendered_evidence: list[dict[str, Any]] = []
        evidence_lines: list[str] = []
        seen_ev_hashes: set[str] = set()
        for ev in evidence or []:
            if ev.status != "Active" or ev.content_hash in seen_ev_hashes:
                continue
            seen_ev_hashes.add(ev.content_hash)
            cleaned = _clean_payload(ev.payload)
            handle = f"#E{len(rendered_evidence) + 1}"
            line = f"[{handle}] {canonical_json(cleaned)}"
            cost = _estimate_tokens(line)
            if used_tokens + cost > budget_tokens:
                rem_tokens = budget_tokens - used_tokens
                if rem_tokens >= 60:
                    max_chars = max(120, (rem_tokens - 1) * 4)
                    line = line[:max_chars] + "...}"
                    cost = _estimate_tokens(line)
                else:
                    truncated += 1
                    continue
            handle_map[handle] = ev.node_id
            rendered_evidence.append({"handle": handle, "payload": cleaned})
            evidence_lines.append(line)
            used_tokens += cost
        if evidence_lines:
            sections.append("[SOURCE EVIDENCE]\n" + "\n".join(evidence_lines))

        rule_hash = sha256_hex(canonical_json([r.content_hash for r in (must_rules or [])])) if must_rules else None
        prompt_text = "\n\n".join(sections)
        return RenderedView(
            prompt_text=prompt_text,
            handle_map=handle_map,
            rules=rendered_rules,
            facts=rendered_facts,
            lessons=rendered_lessons,
            tenant_items=rendered_tenant,
            evidence=rendered_evidence,
            stripped_fields=list(strip_fields or []),
            token_estimate=used_tokens,
            budget=budget_tokens,
            truncated_count=truncated,
            pinned_rule_hash=rule_hash,
        )

    def _store_node(self, node: MemoryNode) -> None:
        self._nodes[node.node_id] = node
        self.backend.save_node(node)

    def _store_edge(self, edge: MemoryEdge) -> None:
        key = (edge.src_id, edge.dst_id, edge.kind)
        if key not in self._edge_keys:
            self._edge_keys.add(key)
            self._edges.append(edge)
            self.backend.save_edge(edge)
