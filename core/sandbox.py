"""Copy-on-Write sandbox driver, affine/carved budget accounting, diff/merge, and RAII cleanup."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
import tempfile
from typing import Any, Iterator

from core.backends import canonical_json, sha256_hex
from core.errors import (
    BudgetExhaustedError,
    CapabilityError,
    MnemoRuntimeError,
    VersionMismatchError,
)


# ---------------------------------------------------------------------------
# Runtime Budget Accounting (Affine Split + Scoped Carve Refund)
# ---------------------------------------------------------------------------


@dataclass
class BudgetHandle:
    """Mutable runtime budget account supporting split, join, and RAII carve refunds."""

    tokens: int = 4096
    calls: int = 16
    consumed: bool = False
    frozen: bool = False
    label: str = "root"
    _children: list[BudgetHandle] = field(default_factory=list, repr=False)

    def _collect_unspent(self) -> tuple[int, int]:
        t = self.tokens
        c = self.calls
        self.tokens = 0
        self.calls = 0
        self.consumed = True
        for child in self._children:
            ct, cc = child._collect_unspent()
            t += ct
            c += cc
        self._children.clear()
        return t, c

    def charge(self, *, tokens: int = 0, calls: int = 0) -> None:
        if self.consumed:
            raise BudgetExhaustedError(f"budget '{self.label}' has already been moved/consumed")
        if self.frozen:
            raise BudgetExhaustedError(f"budget '{self.label}' is frozen while borrowed by carve()")
        if tokens > self.tokens or calls > self.calls:
            raise BudgetExhaustedError(
                f"budget '{self.label}' exhausted (need tokens={tokens}, calls={calls}; have tokens={self.tokens}, calls={self.calls})"
            )
        self.tokens -= tokens
        self.calls -= calls

    def split(self, ratio: float) -> tuple[BudgetHandle, BudgetHandle]:
        if self.consumed or self.frozen:
            raise BudgetExhaustedError(f"cannot split unavailable budget '{self.label}'")
        if not (0.0 < ratio < 1.0):
            raise MnemoRuntimeError(f"split ratio must be in (0, 1), got {ratio}")
        t1 = int(self.tokens * ratio)
        t2 = self.tokens - t1
        c1 = max(1, int(self.calls * ratio)) if self.calls > 1 else self.calls
        c2 = max(0, self.calls - c1)
        self.consumed = True
        self.tokens = 0
        self.calls = 0
        left = BudgetHandle(tokens=t1, calls=c1, label=f"{self.label}.left")
        right = BudgetHandle(tokens=t2, calls=c2, label=f"{self.label}.right")
        self._children.extend([left, right])
        return left, right

    @staticmethod
    def join(b1: BudgetHandle, b2: BudgetHandle) -> BudgetHandle:
        if b1.consumed or b2.consumed:
            raise BudgetExhaustedError("cannot join already consumed budget handle")
        total_t = b1.tokens + b2.tokens
        total_c = b1.calls + b2.calls
        b1.consumed = True
        b2.consumed = True
        b1.tokens = b1.calls = 0
        b2.tokens = b2.calls = 0
        return BudgetHandle(tokens=total_t, calls=total_c, label="joined")

    @contextmanager
    def carve(self, *, tokens: int, calls: int = 1, label: str = "carved") -> Iterator[BudgetHandle]:
        """Borrow a sub-budget for a lexical scope and refund all unused quota (including split children) upon exit."""
        if self.consumed or self.frozen:
            raise BudgetExhaustedError(f"cannot carve from unavailable budget '{self.label}'")
        alloc_t = min(tokens, self.tokens)
        alloc_c = min(calls, self.calls)
        self.tokens -= alloc_t
        self.calls -= alloc_c
        self.frozen = True
        sub = BudgetHandle(tokens=alloc_t, calls=alloc_c, label=label)
        try:
            yield sub
        finally:
            # Always refund any unspent quota (including unspent split children) back to parent!
            rem_t, rem_c = sub._collect_unspent()
            self.tokens += rem_t
            self.calls += rem_c
            self.frozen = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "label": self.label,
            "tokens": self.tokens,
            "calls": self.calls,
            "consumed": self.consumed,
            "frozen": self.frozen,
        }


# ---------------------------------------------------------------------------
# Copy-on-Write VirtualFS & Optional TempDir Driver
# ---------------------------------------------------------------------------


class VirtualFS:
    """Deterministic Copy-on-Write virtual filesystem."""

    def __init__(self, files: dict[str, str] | None = None) -> None:
        self._files: dict[str, str] = dict(files or {})

    def fork(self) -> VirtualFS:
        return VirtualFS(dict(self._files))

    def read(self, path: str) -> str:
        if path not in self._files:
            raise MnemoRuntimeError(f"file not found in sandbox VirtualFS: '{path}'")
        return self._files[path]

    def write(self, path: str, content: str) -> None:
        self._files[path] = content

    def delete(self, path: str) -> None:
        self._files.pop(path, None)

    def list_files(self) -> list[str]:
        return sorted(self._files.keys())

    def snapshot_files(self) -> dict[str, str]:
        return dict(sorted(self._files.items()))

    def content_hash(self) -> str:
        return sha256_hex(canonical_json(self.snapshot_files()))


class TempDirSandbox:
    """Optional real temporary-directory CoW driver with RAII cleanup."""

    def __init__(self, initial_files: dict[str, str] | None = None) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="mnemo_sb_")
        self.root = Path(self._tmp.name)
        for rel, content in (initial_files or {}).items():
            self.write(rel, content)

    def _resolve(self, rel: str) -> Path:
        target = (self.root / rel).resolve()
        if not str(target).startswith(str(self.root.resolve())):
            raise CapabilityError(f"sandbox path traversal blocked: '{rel}'")
        return target

    def read(self, path: str) -> str:
        target = self._resolve(path)
        if not target.exists():
            raise MnemoRuntimeError(f"file not found in TempDirSandbox: '{path}'")
        return target.read_text(encoding="utf-8")

    def write(self, path: str, content: str) -> None:
        target = self._resolve(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")

    def delete(self, path: str) -> None:
        target = self._resolve(path)
        if target.exists():
            target.unlink()

    def list_files(self) -> list[str]:
        files: list[str] = []
        for p in sorted(self.root.rglob("*")):
            if p.is_file():
                files.append(str(p.relative_to(self.root)))
        return files

    def snapshot_files(self) -> dict[str, str]:
        return {rel: self.read(rel) for rel in self.list_files()}

    def content_hash(self) -> str:
        return sha256_hex(canonical_json(self.snapshot_files()))

    def close(self) -> None:
        self._tmp.cleanup()


# ---------------------------------------------------------------------------
# Immutable Versioned Snapshot, Witness, Diff, and Sandbox Manager
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Snapshot:
    snapshot_id: str
    version_sym: str
    content_hash: str
    files: dict[str, str]
    origin_branch: str = "main"
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "snapshot_id": self.snapshot_id,
            "version_sym": self.version_sym,
            "content_hash": self.content_hash,
            "files": dict(self.files),
            "origin_branch": self.origin_branch,
            "metadata": dict(self.metadata),
        }


@dataclass(frozen=True)
class Witness:
    """Dual static-version + runtime SHA-256 proof binding a candidate to pinned rules."""

    state_version: str
    rule_version: str
    state_hash: str
    rule_hash: str
    reviewer: str
    verdict: str = "approved"
    blind_stripped: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "state_version": self.state_version,
            "rule_version": self.rule_version,
            "state_hash": self.state_hash,
            "rule_hash": self.rule_hash,
            "reviewer": self.reviewer,
            "verdict": self.verdict,
            "blind_stripped": list(self.blind_stripped),
        }


@dataclass(frozen=True)
class DiffResult:
    left_label: str
    right_label: str
    strip_identity: bool
    changes: dict[str, dict[str, Any]]
    summary: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "left_label": self.left_label,
            "right_label": self.right_label,
            "strip_identity": self.strip_identity,
            "changes": dict(self.changes),
            "summary": self.summary,
        }


def diff_snapshots(a: Snapshot, b: Snapshot, *, strip_identity: bool = False) -> DiffResult:
    """Compute a structured file-level diff between two snapshots.

    When ``strip_identity=True``, branch/author names are replaced by neutral labels
    (``candidate_1`` / ``candidate_2``) for blind review.
    """
    left_label = "candidate_1" if strip_identity else a.origin_branch
    right_label = "candidate_2" if strip_identity else b.origin_branch
    all_keys = sorted(set(a.files.keys()) | set(b.files.keys()))
    changes: dict[str, dict[str, Any]] = {}
    for k in all_keys:
        va = a.files.get(k)
        vb = b.files.get(k)
        if va != vb:
            changes[k] = {left_label: va, right_label: vb}
    summary = (
        f"diff({left_label} vs {right_label}): {len(changes)} changed file(s): "
        + (", ".join(changes.keys()) if changes else "none")
    )
    return DiffResult(
        left_label=left_label,
        right_label=right_label,
        strip_identity=strip_identity,
        changes=changes,
        summary=summary,
    )


class SandboxHandle:
    """Scoped CoW sandbox handle enforcing capabilities and logging every operation."""

    def __init__(
        self,
        *,
        sandbox_id: str,
        caps: frozenset[str],
        fs: VirtualFS | TempDirSandbox,
        budget: BudgetHandle | None,
        origin_branch: str = "main",
        manager: SandboxManager,
    ) -> None:
        self.sandbox_id = sandbox_id
        self.caps = caps
        self.fs = fs
        self.budget = budget
        self.origin_branch = origin_branch
        self._manager = manager
        self.closed: bool = False
        self.committed: bool = False
        self.ops: list[dict[str, Any]] = []

    def _ensure_open(self) -> None:
        if self.closed:
            raise MnemoRuntimeError(f"sandbox '{self.sandbox_id}' is already closed")

    def require_cap(self, cap: str) -> None:
        self._ensure_open()
        if cap in self.caps:
            return
        if cap == "fs.ro" and "fs.rw" in self.caps:
            return
        raise CapabilityError(
            f"sandbox '{self.sandbox_id}' denied capability '{cap}' (granted: {sorted(self.caps)})"
        )

    def read(self, path: str) -> str:
        self.require_cap("fs.ro")
        data = self.fs.read(path)
        self.ops.append({"op": "read", "path": path})
        return data

    def write(self, path: str, content: str) -> bool:
        self.require_cap("fs.rw")
        self.fs.write(path, content)
        self.ops.append({"op": "write", "path": path, "bytes": len(content)})
        return True

    def delete(self, path: str) -> bool:
        self.require_cap("fs.rw")
        self.fs.delete(path)
        self.ops.append({"op": "delete", "path": path})
        return True

    def list_files(self) -> list[str]:
        self.require_cap("fs.ro")
        return self.fs.list_files()

    def pending_summary(self) -> str:
        return f"sandbox:{self.sandbox_id}:ops={len(self.ops)}:files={self.fs.list_files()}"

    def commit(self, *, version_sym: str | None = None) -> Snapshot:
        self._ensure_open()
        self.committed = True
        snap = self._manager.record_snapshot(
            files=self.fs.snapshot_files(),
            version_sym=version_sym,
            origin_branch=self.origin_branch,
            metadata={"sandbox_id": self.sandbox_id, "ops_count": len(self.ops)},
        )
        return snap

    def close(self) -> None:
        if not self.closed:
            self.closed = True
            if isinstance(self.fs, TempDirSandbox):
                self.fs.close()


class SandboxManager:
    """Manages CoW workspace state, active RAII sandbox count, snapshots, and witness-verified merges."""

    def __init__(self, base_files: dict[str, str] | None = None, *, use_tempdir: bool = False) -> None:
        self.base_fs = VirtualFS(base_files)
        self.use_tempdir = use_tempdir
        self._open_sandboxes: dict[str, SandboxHandle] = {}
        self._sb_seq: int = 0
        self._snap_seq: int = 0
        self.committed_snapshots: dict[str, Snapshot] = {}
        self.orphan_snapshots: dict[str, dict[str, Any]] = {}
        self.merged_snapshots: set[str] = set()

    @property
    def open_sandboxes(self) -> int:
        return len(self._open_sandboxes)

    def fork_workspace(self, *, origin_branch: str = "main", version_sym: str | None = None) -> Snapshot:
        return self.record_snapshot(
            files=self.base_fs.snapshot_files(),
            version_sym=version_sym,
            origin_branch=origin_branch,
            metadata={"kind": "fork"},
        )

    def record_snapshot(
        self,
        *,
        files: dict[str, str],
        version_sym: str | None = None,
        origin_branch: str = "main",
        metadata: dict[str, Any] | None = None,
    ) -> Snapshot:
        self._snap_seq += 1
        snap_id = f"snap-{self._snap_seq:04d}"
        vsym = version_sym or f"v{self._snap_seq}"
        chash = sha256_hex(canonical_json(dict(sorted(files.items()))))
        snap = Snapshot(
            snapshot_id=snap_id,
            version_sym=vsym,
            content_hash=chash,
            files=dict(sorted(files.items())),
            origin_branch=origin_branch,
            metadata=dict(metadata or {}),
        )
        self.committed_snapshots[snap_id] = snap
        return snap

    @contextmanager
    def open_sandbox(
        self,
        *,
        caps: frozenset[str],
        budget: BudgetHandle | None = None,
        origin_branch: str = "main",
    ) -> Iterator[SandboxHandle]:
        self._sb_seq += 1
        sb_id = f"sb-{self._sb_seq:04d}"
        fs: VirtualFS | TempDirSandbox = (
            TempDirSandbox(self.base_fs.snapshot_files())
            if self.use_tempdir
            else self.base_fs.fork()
        )
        handle = SandboxHandle(
            sandbox_id=sb_id,
            caps=caps,
            fs=fs,
            budget=budget,
            origin_branch=origin_branch,
            manager=self,
        )
        self._open_sandboxes[sb_id] = handle
        try:
            yield handle
        finally:
            if not handle.committed and handle.ops:
                self.orphan_snapshots[sb_id] = {
                    "sandbox_id": sb_id,
                    "origin_branch": origin_branch,
                    "ops_count": len(handle.ops),
                }
            handle.close()
            self._open_sandboxes.pop(sb_id, None)

    def close_all(self) -> None:
        for sb_id, handle in list(self._open_sandboxes.items()):
            handle.close()
            self._open_sandboxes.pop(sb_id, None)

    def cleanup_orphans(self) -> int:
        count = len(self.orphan_snapshots)
        self.orphan_snapshots.clear()
        return count

    def merge_snapshot(
        self,
        candidate: Snapshot,
        witness: Witness,
        *,
        expected_rule_hash: str | None = None,
    ) -> bool:
        """Merge a verified candidate snapshot into base_fs after dual version + SHA-256 verification."""
        if candidate.version_sym != witness.state_version or candidate.content_hash != witness.state_hash:
            raise VersionMismatchError(
                f"runtime witness hash/version mismatch: candidate=({candidate.version_sym}, {candidate.content_hash[:12]}), "
                f"witness=({witness.state_version}, {witness.state_hash[:12]})",
                expected=f"Witness<{candidate.version_sym}, {witness.rule_version}>[{candidate.content_hash[:12]}]",
                actual=f"Witness<{witness.state_version}, {witness.rule_version}>[{witness.state_hash[:12]}]",
            )
        if expected_rule_hash is not None and witness.rule_hash != expected_rule_hash:
            raise VersionMismatchError(
                f"runtime rule hash mismatch: active rules={expected_rule_hash[:12]}, witness={witness.rule_hash[:12]}"
            )
        if witness.verdict != "approved":
            return False
        self.base_fs = VirtualFS(dict(candidate.files))
        self.merged_snapshots.add(candidate.snapshot_id)
        return True
