from __future__ import annotations

import math
import random
import shutil
from dataclasses import dataclass, field
from pathlib import Path

from .discovery import (
    SPLITS,
    iter_split_images,
    label_path_for_image,
    parse_label_file,
    save_data_yaml,
    write_label_file,
)
from .models import DatasetInfo, LabelLine, ProgressCallback, SampleRecord, SplitName


@dataclass
class TransferItem:
    """One source image selected for transfer (deduplicated across classes)."""

    split: SplitName
    image_path: Path
    label_path: Path
    labels: list[LabelLine]
    selected_ids: set[int] = field(default_factory=set)
    target_split: SplitName = "train"


@dataclass
class TransferConflict:
    """A selected image that also carries classes outside the active mapping."""

    item: TransferItem
    extra_ids: set[int]


def allocate_counts(total: int, ratios: dict[SplitName, float]) -> dict[SplitName, int]:
    """Largest-remainder allocation so per-split counts always sum to `total`."""
    if total <= 0:
        return {s: 0 for s in SPLITS}
    cleaned = {s: max(0.0, float(ratios.get(s, 0.0))) for s in SPLITS}
    weight = sum(cleaned.values())
    if weight <= 0:
        cleaned, weight = {"train": 1.0, "val": 0.0, "test": 0.0}, 1.0
    norm = {s: cleaned[s] / weight for s in SPLITS}
    raw = {s: total * norm[s] for s in SPLITS}
    counts = {s: int(raw[s]) for s in SPLITS}
    remainder = total - sum(counts.values())
    order = sorted(SPLITS, key=lambda s: (raw[s] - counts[s], norm[s]), reverse=True)
    for s in order[:remainder]:
        counts[s] += 1
    return counts


def build_transfer_items(
    source: DatasetInfo,
    mapping: dict[int, int],
    counts_per_class: dict[int, int],
    *,
    split_ratios: dict[SplitName, float] | None = None,
    seed: int | None = 42,
) -> list[TransferItem]:
    """Select images for all mapped classes, deduplicating multi-class images.

    An image containing several selected classes appears only once; all of its
    selected class IDs are recorded in ``selected_ids`` so every mapped ID is
    updated when the image is transferred.
    """
    by_path: dict[Path, TransferItem] = {}
    for src_id, dst_id in mapping.items():
        want = max(0, int(counts_per_class.get(src_id, 0)))
        if want == 0:
            continue
        candidates: list[tuple[SplitName, Path, Path]] = []
        for split in SPLITS:
            for img_path in iter_split_images(source.split_images[split]):
                lbl_path = label_path_for_image(source, split, img_path)
                if any(lbl.class_id == src_id for lbl in parse_label_file(lbl_path)):
                    candidates.append((split, img_path, lbl_path))

        rng = random.Random(seed)
        if seed is not None:
            rng.shuffle(candidates)
        for split, img_path, lbl_path in candidates[:want]:
            key = img_path.resolve()
            if key in by_path:
                by_path[key].selected_ids.add(src_id)
                continue
            by_path[key] = TransferItem(
                split=split,
                image_path=img_path,
                label_path=lbl_path,
                labels=parse_label_file(lbl_path),
                selected_ids={src_id},
            )

    items = list(by_path.values())
    alloc = allocate_counts(len(items), split_ratios or {"train": 0.7, "val": 0.2, "test": 0.1})
    cursor = 0
    for split in SPLITS:
        for item in items[cursor : cursor + alloc[split]]:
            item.target_split = split
        cursor += alloc[split]
    return items


def find_conflicts(items: list[TransferItem], mapping: dict[int, int]) -> list[TransferConflict]:
    """Return items whose labels contain classes outside the active mapping."""
    selected = set(mapping)
    conflicts: list[TransferConflict] = []
    for item in items:
        extra = {lbl.class_id for lbl in item.labels} - selected
        if extra:
            conflicts.append(TransferConflict(item=item, extra_ids=extra))
    return conflicts


def _prepare_target_names(target: DatasetInfo, mapping: dict[int, int], source: DatasetInfo) -> None:
    dirty = False
    for src_id, dst_id in mapping.items():
        if dst_id not in target.names:
            target.names[dst_id] = source.names.get(src_id, f"class_{src_id}")
            dirty = True
    if dirty:
        save_data_yaml(target)


def resolved_labels(
    item: TransferItem,
    mapping: dict[int, int],
    *,
    strip_unselected: bool,
    overrides: dict[Path, list[LabelLine]] | None = None,
) -> list[LabelLine]:
    """Apply mapping/stripping, or use a user-reviewed label override."""
    override = (overrides or {}).get(item.image_path.resolve())
    if override is not None:
        return [LabelLine(lbl.class_id, list(lbl.coords)) for lbl in override]

    out: list[LabelLine] = []
    for lbl in item.labels:
        if lbl.class_id in mapping:
            out.append(LabelLine(mapping[lbl.class_id], list(lbl.coords)))
        elif not strip_unselected:
            out.append(LabelLine(lbl.class_id, list(lbl.coords)))
    return out


def execute_transfer(
    source: DatasetInfo,
    target: DatasetInfo,
    items: list[TransferItem],
    mapping: dict[int, int],
    *,
    move: bool = False,
    strip_unselected: bool = True,
    overrides: dict[Path, list[LabelLine]] | None = None,
    progress: ProgressCallback | None = None,
) -> dict[SplitName, int]:
    """Move/copy each selected image once and rewrite all mapped labels."""
    _prepare_target_names(target, mapping, source)
    for split in SPLITS:
        target.split_images[split].mkdir(parents=True, exist_ok=True)
        target.split_labels[split].mkdir(parents=True, exist_ok=True)

    counts: dict[SplitName, int] = {s: 0 for s in SPLITS}
    total = max(1, len(items))
    for idx, item in enumerate(items, start=1):
        dst_img_dir = target.split_images[item.target_split]
        dst_lbl_dir = target.split_labels[item.target_split]
        dst_img = dst_img_dir / f"{source.name}_{item.split}_{item.image_path.name}"
        dst_lbl = dst_lbl_dir / f"{dst_img.stem}.txt"

        if move and item.image_path.exists():
            shutil.move(str(item.image_path), str(dst_img))
            if item.label_path.exists():
                shutil.move(str(item.label_path), str(dst_lbl))
        elif item.image_path.exists():
            shutil.copy2(item.image_path, dst_img)
            if item.label_path.exists():
                shutil.copy2(item.label_path, dst_lbl)

        write_label_file(dst_lbl, resolved_labels(item, mapping, strip_unselected=strip_unselected, overrides=overrides))
        counts[item.target_split] += 1
        if progress:
            progress(idx, total, f"Transferring {item.image_path.name}")
    return counts


def transfer_single_sample(
    source: DatasetInfo,
    target: DatasetInfo,
    sample: SampleRecord,
    src_class_id: int,
    target_class_id: int,
    *,
    move: bool = True,
    strip_unselected: bool = True,
    overrides: dict[Path, list[LabelLine]] | None = None,
    target_split: SplitName = "train",
    progress: ProgressCallback | None = None,
) -> dict[SplitName, int]:
    """Transfer the currently inspected sample to a chosen target class."""
    mapping = {src_class_id: target_class_id}
    item = TransferItem(
        split=sample.split,
        image_path=sample.image_path,
        label_path=sample.label_path,
        labels=list(sample.labels),
        selected_ids={src_class_id},
        target_split=target_split,
    )
    return execute_transfer(
        source,
        target,
        [item],
        mapping,
        move=move,
        strip_unselected=strip_unselected,
        overrides=overrides,
        progress=progress,
    )


def build_single_conflict(
    sample: SampleRecord, src_class_id: int
) -> TransferConflict:
    """Conflict view for the single-sample move action."""
    item = TransferItem(
        split=sample.split,
        image_path=sample.image_path,
        label_path=sample.label_path,
        labels=list(sample.labels),
        selected_ids={src_class_id},
    )
    extra = {lbl.class_id for lbl in item.labels if lbl.class_id != src_class_id}
    return TransferConflict(item=item, extra_ids=extra)


def normalize_ratios(ratios: dict[SplitName, float]) -> dict[SplitName, float]:
    cleaned = {s: max(0.0, float(ratios.get(s, 0.0))) for s in SPLITS}
    total = sum(cleaned.values())
    if total <= 0:
        return {"train": 1.0, "val": 0.0, "test": 0.0}
    return {s: cleaned[s] / total for s in SPLITS}


def ratios_are_valid(ratios: dict[SplitName, float]) -> bool:
    values = [max(0.0, float(ratios.get(s, 0.0))) for s in SPLITS]
    return sum(values) > 0 and all(math.isfinite(v) for v in values)
