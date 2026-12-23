from __future__ import annotations

import math
import random
import shutil
from dataclasses import dataclass, field
from pathlib import Path

from .discovery import (
    SPLITS,
    copy_credit_files,
    iter_split_images,
    label_path_for_image,
    parse_label_file,
    save_data_yaml,
    write_label_file,
)
from .models import (
    NO_LABEL_ID,
    DatasetInfo,
    LabelLine,
    ProgressCallback,
    SampleRecord,
    SplitName,
    is_no_label,
)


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


def transfer_destination_paths(source: DatasetInfo, item: TransferItem) -> tuple[Path, Path]:
    """Destination image/label filenames used by :func:`execute_transfer`."""
    image = Path(f"{source.name}_{item.split}_{item.image_path.name}")
    return image, image.with_suffix(".txt")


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
    per_class_split_ratios: dict[int, dict[SplitName, float]] | None = None,
    seed: int | None = 42,
) -> list[TransferItem]:
    """Select images for all mapped classes, deduplicating multi-class images.

    Every source class distributes its own selected images across
    train/val/test using its entry in ``per_class_split_ratios``, falling back to
    ``split_ratios`` (then 0.7/0.2/0.1). An image containing several selected
    classes appears only once with all of its selected class IDs recorded in
    ``selected_ids``; its destination split minimizes the overflow against every
    selecting class's target counts.
    """
    default_ratios = normalize_ratios(split_ratios or {"train": 0.7, "val": 0.2, "test": 0.1})
    overrides = per_class_split_ratios or {}
    by_path: dict[Path, TransferItem] = {}
    class_images: dict[int, list[Path]] = {}

    for src_id in mapping:
        want = max(0, int(counts_per_class.get(src_id, 0)))
        if want == 0:
            continue
        candidates: list[tuple[SplitName, Path, Path]] = []
        for split in SPLITS:
            for img_path in iter_split_images(source.split_images[split]):
                lbl_path = label_path_for_image(source, split, img_path)
                labels = parse_label_file(lbl_path)
                is_match = (
                    not labels if src_id == NO_LABEL_ID
                    else any(lbl.class_id == src_id for lbl in labels)
                )
                if is_match:
                    candidates.append((split, img_path, lbl_path))

        rng = random.Random(None if seed is None else f"{seed}:{src_id}")
        if seed is not None:
            rng.shuffle(candidates)
        class_images[src_id] = []
        for split, img_path, lbl_path in candidates[:want]:
            key = img_path.resolve()
            class_images[src_id].append(key)
            if key not in by_path:
                by_path[key] = TransferItem(
                    split=split,
                    image_path=img_path,
                    label_path=lbl_path,
                    labels=parse_label_file(lbl_path),
                    selected_ids=set(),
                )
            by_path[key].selected_ids.add(src_id)

    items = list(by_path.values())
    targets = {
        cid: allocate_counts(len(paths), normalize_ratios(overrides.get(cid) or default_ratios))
        for cid, paths in class_images.items()
    }
    used = {cid: {s: 0 for s in SPLITS} for cid in class_images}

    order_rng = random.Random(seed)
    ordered = list(items)
    if seed is not None:
        order_rng.shuffle(ordered)
    ordered.sort(key=lambda it: len(it.selected_ids))  # stable: single-class images first

    for item in ordered:
        best_split = min(
            SPLITS,
            key=lambda s: (
                sum(max(0, used[cid][s] + 1 - targets[cid][s]) for cid in item.selected_ids),
                -sum(max(0, targets[cid][s] - used[cid][s]) for cid in item.selected_ids),
                SPLITS.index(s),
            ),
        )
        item.target_split = best_split
        for cid in item.selected_ids:
            used[cid][best_split] += 1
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
    for src_id, dst_id in mapping.items():
        if is_no_label(dst_id) or dst_id in target.names:
            continue
        target.names[dst_id] = source.names.get(src_id, f"class_{src_id}")
    # Always keep data.yaml consistent with the target's on-disk layout.
    save_data_yaml(target)
    # Preserve dataset notes/credits when merging into another dataset.
    copy_credit_files(source.root, target.root, source_name=source.name)


def hidden_source_ids(mapping: dict[int, int] | None) -> set[int]:
    """Source IDs whose objects are dropped by a no-label mapping."""
    return {
        src_id for src_id, dst_id in (mapping or {}).items()
        if dst_id == NO_LABEL_ID
    }


def preview_labels(
    labels: list[LabelLine],
    mapping: dict[int, int] | None,
    *,
    classes: set[int] | None = None,
) -> list[LabelLine]:
    """Map labels for a preview while omitting anything sent to no-label."""
    active = classes
    if active is None and mapping:
        active = set(mapping)
    out: list[LabelLine] = []
    for lbl in labels:
        dst_id = (mapping or {}).get(lbl.class_id, lbl.class_id)
        if is_no_label(dst_id):
            continue
        if active is not None and lbl.class_id not in active and dst_id not in active:
            continue
        out.append(LabelLine(dst_id, list(lbl.coords)))
    return out


def resolved_labels(
    item: TransferItem,
    mapping: dict[int, int],
    *,
    strip_unselected: bool,
    overrides: dict[Path, list[LabelLine]] | None = None,
) -> list[LabelLine]:
    """Apply mapping/stripping, or use a user-reviewed label override.

    Labels mapped to :data:`NO_LABEL_ID` are dropped even when
    ``strip_unselected`` is False. Reviewed overrides are filtered too, so the
    no-label choice can never leak a negative class ID into a label file.
    """
    override = (overrides or {}).get(item.image_path.resolve())
    if override is not None:
        return [
            LabelLine(lbl.class_id, list(lbl.coords))
            for lbl in override
            if not is_no_label(lbl.class_id)
        ]

    out: list[LabelLine] = []
    for lbl in item.labels:
        if lbl.class_id in mapping:
            dst_id = mapping[lbl.class_id]
            if not is_no_label(dst_id):
                out.append(LabelLine(dst_id, list(lbl.coords)))
        elif not strip_unselected and not is_no_label(lbl.class_id):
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
        image_name, label_name = transfer_destination_paths(source, item)
        dst_img = dst_img_dir / image_name
        dst_lbl = dst_lbl_dir / label_name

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
    mapping: dict[int, int] | None = None,
    move: bool = True,
    strip_unselected: bool = True,
    overrides: dict[Path, list[LabelLine]] | None = None,
    target_split: SplitName = "train",
    progress: ProgressCallback | None = None,
) -> dict[SplitName, int]:
    """Transfer the inspected sample, reusing every configured class mapping.

    ``src_class_id``/``target_class_id`` are the dialog's chosen (or overridden)
    pair. Other classes already present in the sample are remapped with the
    active mapper state so a multi-class image keeps all of its mapped labels.
    """
    effective = {
        src_id: dst_id
        for src_id, dst_id in (mapping or {}).items()
        if src_id in sample.class_ids
    }
    effective[src_class_id] = target_class_id
    item = TransferItem(
        split=sample.split,
        image_path=sample.image_path,
        label_path=sample.label_path,
        labels=list(sample.labels),
        selected_ids=set(effective),
        target_split=target_split,
    )
    return execute_transfer(
        source,
        target,
        [item],
        effective,
        move=move,
        strip_unselected=strip_unselected,
        overrides=overrides,
        progress=progress,
    )


def build_single_conflict(
    sample: SampleRecord,
    src_class_id: int,
    *,
    mapping: dict[int, int] | None = None,
) -> TransferConflict:
    """Conflict view for a single move, honouring the active class mapping."""
    effective = {src_id: dst_id for src_id, dst_id in (mapping or {}).items()
                 if src_id in sample.class_ids}
    effective[src_class_id] = mapping.get(src_class_id, src_class_id) if mapping else src_class_id
    item = TransferItem(
        split=sample.split,
        image_path=sample.image_path,
        label_path=sample.label_path,
        labels=list(sample.labels),
        selected_ids=set(effective),
    )
    extra = {lbl.class_id for lbl in item.labels if lbl.class_id not in effective}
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
