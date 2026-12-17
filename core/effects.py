"""Algebraic effect path addressing, ExecutionJournal, and durable checkpoint serialization."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import Any, Iterator


class SuspendExecution(Exception):
    """Internal VM control-flow signal raised when an effect suspends execution."""

    def __init__(self, *, effect_key: str, effect: str, payload: Any) -> None:
        super().__init__(f"suspended on {effect} at {effect_key}")
        self.effect_key = effect_key
        self.effect = effect
        self.payload = payload


class EffectPathStack:
    """Deterministic hierarchical lexical path generator for Durable Effect Replay.

    Instead of a single global counter (which would drift across parallel branches),
    each lexical scope (e.g. ``main``, ``main.par#1.branch_a``) owns an independent
    monotonic counter so replaying any parallel or nested structure reproduces the
    exact same effect keys.
    """

    def __init__(self, root: str = "main") -> None:
        self._scopes: list[str] = [root]
        self._counters: dict[str, int] = {}
        self._block_counters: dict[str, int] = {}

    @property
    def current_prefix(self) -> str:
        return ".".join(self._scopes)

    def next_key(self, kind: str | None = None) -> str:
        prefix = self.current_prefix
        seq = self._counters.get(prefix, 0)
        self._counters[prefix] = seq + 1
        suffix = f":{kind}" if kind else ""
        return f"{prefix}#{seq}{suffix}"

    def next_subscope_name(self, tag: str) -> str:
        prefix = self.current_prefix
        k = f"{prefix}.{tag}"
        seq = self._block_counters.get(k, 0) + 1
        self._block_counters[k] = seq
        return f"{tag}#{seq}"

    @contextmanager
    def scope(self, name: str) -> Iterator[None]:
        self._scopes.append(name)
        try:
            yield
        finally:
            self._scopes.pop()


@dataclass
class JournalEntry:
    effect_key: str
    effect: str
    payload: Any
    result: Any

    def to_dict(self) -> dict[str, Any]:
        return {
            "effect_key": self.effect_key,
            "effect": self.effect,
            "payload": self.payload,
            "result": self.result,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> JournalEntry:
        return cls(
            effect_key=data["effect_key"],
            effect=data["effect"],
            payload=data["payload"],
            result=data["result"],
        )


class ExecutionJournal:
    """Keyed replay journal storing completed non-deterministic effects."""

    def __init__(self, entries: dict[str, JournalEntry] | None = None) -> None:
        self._entries: dict[str, JournalEntry] = dict(entries or {})

    def has(self, effect_key: str) -> bool:
        return effect_key in self._entries

    def lookup(self, effect_key: str) -> tuple[bool, Any]:
        entry = self._entries.get(effect_key)
        if entry is None:
            return False, None
        return True, entry.result

    def record(self, effect_key: str, effect: str, payload: Any, result: Any) -> None:
        self._entries[effect_key] = JournalEntry(
            effect_key=effect_key,
            effect=effect,
            payload=payload,
            result=result,
        )

    def all_entries(self) -> list[JournalEntry]:
        return list(self._entries.values())

    def to_dict(self) -> dict[str, Any]:
        return {k: v.to_dict() for k, v in self._entries.items()}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ExecutionJournal:
        return cls({k: JournalEntry.from_dict(v) for k, v in data.items()})


@dataclass
class CheckpointData:
    """Serializable durable checkpoint written when VM exits with code 3."""

    source_path: str
    workflow_name: str
    entry_args: dict[str, Any]
    journal: ExecutionJournal
    base_snapshot_hash: str
    suspended_key: str
    suspended_effect: str
    suspended_payload: Any
    db_path: str | None = None
    vault_path: str | None = None
    prior_agent_calls: int = 0
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": 1,
            "source_path": self.source_path,
            "workflow_name": self.workflow_name,
            "entry_args": self.entry_args,
            "journal": self.journal.to_dict(),
            "base_snapshot_hash": self.base_snapshot_hash,
            "suspended_key": self.suspended_key,
            "suspended_effect": self.suspended_effect,
            "suspended_payload": self.suspended_payload,
            "db_path": self.db_path,
            "vault_path": self.vault_path,
            "prior_agent_calls": self.prior_agent_calls,
            "metadata": dict(self.metadata),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> CheckpointData:
        return cls(
            source_path=data["source_path"],
            workflow_name=data["workflow_name"],
            entry_args=dict(data.get("entry_args") or {}),
            journal=ExecutionJournal.from_dict(data.get("journal") or {}),
            base_snapshot_hash=data["base_snapshot_hash"],
            suspended_key=data["suspended_key"],
            suspended_effect=data["suspended_effect"],
            suspended_payload=data["suspended_payload"],
            db_path=data.get("db_path"),
            vault_path=data.get("vault_path"),
            prior_agent_calls=int(data.get("prior_agent_calls", 0)),
            metadata=dict(data.get("metadata") or {}),
        )

    def save(self, path: str | Path) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(
            json.dumps(self.to_dict(), ensure_ascii=False, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        return target

    @classmethod
    def load(cls, path: str | Path) -> CheckpointData:
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls.from_dict(raw)
