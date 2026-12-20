from __future__ import annotations

"""Bounded undo journal for dataset file operations.

Entries store exact before/after states for every touched path. Undo refuses
to run if the current files no longer match the recorded after-state, which
prevents silently overwriting edits made since the operation.
"""

import hashlib
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

from .models import DatasetInfo, LabelLine, SplitName
from .transfer import TransferItem, transfer_destination_paths


@dataclass(frozen=True)
class FileState:
    path: Path
    exists: bool
    content: bytes | None = None
    digest: str | None = None


@dataclass
class UndoEntry:
    kind: str
    label: str
    before: dict[Path, FileState]
    after: dict[Path, FileState]
    created: list[Path] = field(default_factory=list)
    metadata: dict[str, object] = field(default_factory=dict)
    created_at: float = field(default_factory=time.time)


class UndoConflictError(RuntimeError):
    """Raised when files changed on disk after an undoable operation."""


def _state(path: Path) -> FileState:
    path = path.resolve()
    if not path.exists() or not path.is_file():
        return FileState(path=path, exists=False)
    content = path.read_bytes()
    return FileState(
        path=path,
        exists=True,
        content=content,
        digest=hashlib.sha256(content).hexdigest(),
    )


def snapshot_paths(paths: Iterable[Path]) -> dict[Path, FileState]:
    """Snapshot the current state of every path (including missing files)."""
    unique: dict[Path, None] = {}
    for raw in paths:
        unique[raw.resolve()] = None
    return {path: _state(path) for path in unique}


def make_undo_entry(
    kind: str,
    label: str,
    before: dict[Path, FileState],
    after: dict[Path, FileState],
    *,
    metadata: dict[str, object] | None = None,
) -> UndoEntry:
    """Build an entry from before/after snapshots of the same path set."""
    paths = sorted(set(before) | set(after))
    normalized_before = {p: before.get(p, FileState(p, exists=False)) for p in paths}
    normalized_after = {p: after.get(p, FileState(p, exists=False)) for p in paths}
    created = [
        p for p in paths
        if normalized_after[p].exists and not normalized_before[p].exists
    ]
    return UndoEntry(
        kind=kind,
        label=label,
        before=normalized_before,
        after=normalized_after,
        created=created,
        metadata=dict(metadata or {}),
    )


def entry_conflicts(entry: UndoEntry) -> list[Path]:
    """Paths whose current state differs from the recorded after-state."""
    conflicts: list[Path] = []
    for path, expected in entry.after.items():
        current = _state(path)
        if current.exists != expected.exists or current.digest != expected.digest:
            conflicts.append(path)
    return conflicts


def undo_entry(entry: UndoEntry) -> UndoEntry:
    """Restore an entry's before-state after verifying no on-disk conflicts."""
    conflicts = entry_conflicts(entry)
    if conflicts:
        raise UndoConflictError(
            "Files changed since this operation: "
            + ", ".join(p.name for p in conflicts[:4])
            + ("…" if len(conflicts) > 4 else "")
        )

    # Remove files created by the operation first; overwritten files are not
    # in `created` and will be restored from their snapshot below.
    for path in entry.created:
        current = _state(path)
        if current.exists:
            path.unlink()

    for path, state in entry.before.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        if state.exists and state.content is not None:
            path.write_bytes(state.content)
        elif path.exists():
            path.unlink()
    return entry


class UndoJournal:
    """A bounded stack of recent file mutations."""

    def __init__(self, maxlen: int = 25) -> None:
        self.maxlen = max(1, int(maxlen))
        self._entries: list[UndoEntry] = []

    def push(self, entry: UndoEntry) -> None:
        self._entries.append(entry)
        while len(self._entries) > self.maxlen:
            self._entries.pop(0)

    def peek(self) -> UndoEntry | None:
        return self._entries[-1] if self._entries else None

    @property
    def can_undo(self) -> bool:
        return bool(self._entries)

    @property
    def depth(self) -> int:
        return len(self._entries)

    def conflicts(self, entry: UndoEntry | None = None) -> list[Path]:
        target = entry or self.peek()
        return entry_conflicts(target) if target else []

    def undo(self) -> UndoEntry:
        entry = self.peek()
        if entry is None:
            raise RuntimeError("Nothing to undo.")
        undone = undo_entry(entry)  # validates before mutation
        self._entries.pop()
        return undone

    def clear(self) -> None:
        self._entries.clear()


def transfer_touched_paths(
    source: DatasetInfo,
    target: DatasetInfo,
    items: Iterable[TransferItem],
) -> list[Path]:
    """All source, destination and YAML paths affected by a transfer."""
    paths: list[Path] = [target.yaml_path]
    for item in items:
        paths.append(item.image_path)
        paths.append(item.label_path)
        image_name, label_name = transfer_destination_paths(source, item)
        paths.append(target.split_images[item.target_split] / image_name)
        paths.append(target.split_labels[item.target_split] / label_name)
    return paths


def single_sample_touched_paths(
    source: DatasetInfo,
    target: DatasetInfo,
    sample_image: Path,
    sample_label: Path,
    source_split: SplitName,
    target_split: SplitName = "train",
) -> list[Path]:
    """Touched paths for a single-sample transfer (image, label, YAML)."""
    image_name = f"{source.name}_{source_split}_{sample_image.name}"
    return [
        target.yaml_path,
        sample_image,
        sample_label,
        target.split_images[target_split] / image_name,
        target.split_labels[target_split] / Path(image_name).with_suffix(".txt"),
    ]


def label_snapshot_from_lines(lines: Iterable[LabelLine]) -> bytes:
    """Serialize label lines using the project's canonical YOLO format."""
    return ("\n".join(line.to_yolo_str() for line in lines) + ("\n" if lines else "")).encode("utf-8")
