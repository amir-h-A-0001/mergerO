from __future__ import annotations

import math
import random
import shutil
from pathlib import Path
from typing import TYPE_CHECKING

import yaml

if TYPE_CHECKING:
    from .sampling import DownsampleOptions, DownsamplePlan, DownsampleResult

from .discovery import (
    SPLITS,
    iter_split_images,
    label_path_for_image,
    load_dataset,
    parse_label_file,
    save_data_yaml,
    write_label_file,
)
from .models import DatasetInfo, ProgressCallback, SplitName


def _save_data_yaml(dataset: DatasetInfo) -> None:
    save_data_yaml(dataset)


def create_dataset(
    parent_dir: str | Path,
    name: str,
    class_names: dict[int, str] | list[str],
    *,
    layout: str = "split_first",
) -> DatasetInfo:
    """Create a new YOLO26 dataset directory structure and data.yaml."""
    from .discovery import _split_yaml_paths
    ds_root = Path(parent_dir).resolve() / name
    split_paths = _split_yaml_paths(layout)
    for split in SPLITS:
        img_dir = ds_root / split_paths[split]
        parts = list(img_dir.relative_to(ds_root).parts)
        parts[parts.index("images")] = "labels"
        (ds_root / Path(*parts)).mkdir(parents=True, exist_ok=True)
        img_dir.mkdir(parents=True, exist_ok=True)

    if isinstance(class_names, list):
        names_dict = {i: n for i, n in enumerate(class_names)}
    else:
        names_dict = {int(k): str(v) for k, v in class_names.items()}

    yaml_path = ds_root / "data.yaml"
    # Relative split paths only; no absolute "path" entry for portability.
    payload = {
        "train": split_paths["train"],
        "val": split_paths["val"],
        "test": split_paths["test"],
        "names": dict(sorted(names_dict.items())),
    }
    with yaml_path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(payload, f, sort_keys=False)

    return load_dataset(yaml_path)


def rename_class(dataset: DatasetInfo, class_id: int, new_name: str) -> DatasetInfo:
    if class_id not in dataset.names:
        raise KeyError(f"Class ID {class_id} not found in {dataset.name}")
    dataset.names[class_id] = new_name
    _save_data_yaml(dataset)
    return dataset


def remap_class_id(
    dataset: DatasetInfo,
    old_id: int,
    new_id: int,
    *,
    merge_if_exists: bool = False,
    progress: ProgressCallback | None = None,
) -> int:
    """Change class ID `old_id` -> `new_id` across labels and data.yaml. Returns updated file count."""
    if old_id == new_id:
        return 0
    if new_id in dataset.names and not merge_if_exists:
        raise ValueError(f"Target class ID {new_id} already exists. Set merge_if_exists=True to merge.")

    all_pairs = [
        (split, img)
        for split in SPLITS
        for img in iter_split_images(dataset.split_images[split])
    ]
    total = len(all_pairs)
    updated_files = 0

    for idx, (split, img_path) in enumerate(all_pairs, start=1):
        lbl_path = label_path_for_image(dataset, split, img_path)
        labels = parse_label_file(lbl_path)
        changed = False
        for lbl in labels:
            if lbl.class_id == old_id:
                lbl.class_id = new_id
                changed = True
        if changed:
            write_label_file(lbl_path, labels)
            updated_files += 1
        if progress:
            progress(idx, max(1, total), f"Remapping {img_path.name}")

    old_name = dataset.names.pop(old_id, f"class_{old_id}")
    if new_id not in dataset.names:
        dataset.names[new_id] = old_name
    _save_data_yaml(dataset)
    return updated_files


def transfer_class_samples(
    source: DatasetInfo,
    target: DatasetInfo,
    class_id: int,
    count: int,
    *,
    target_split: SplitName = "train",
    move: bool = True,
    seed: int | None = 42,
    progress: ProgressCallback | None = None,
) -> int:
    """Transfer `count` samples containing `class_id` from source to target dataset."""
    if class_id not in source.names:
        raise KeyError(f"Class ID {class_id} not in source dataset {source.name}")

    cls_name = source.names[class_id]
    # Ensure target has matching class mapping
    target_class_id = next((k for k, v in target.names.items() if v == cls_name), class_id)
    if target_class_id not in target.names:
        target.names[target_class_id] = cls_name
        _save_data_yaml(target)

    candidates: list[tuple[SplitName, Path, Path]] = []
    for split in SPLITS:
        for img_path in iter_split_images(source.split_images[split]):
            lbl_path = label_path_for_image(source, split, img_path)
            labels = parse_label_file(lbl_path)
            if any(lbl.class_id == class_id for lbl in labels):
                candidates.append((split, img_path, lbl_path))

    rng = random.Random(seed)
    if seed is not None:
        rng.shuffle(candidates)
    selected = candidates[: max(0, count)]

    dst_img_dir = target.split_images[target_split]
    dst_lbl_dir = target.split_labels[target_split]
    dst_img_dir.mkdir(parents=True, exist_ok=True)
    dst_lbl_dir.mkdir(parents=True, exist_ok=True)

    transferred = 0
    for idx, (split, src_img, src_lbl) in enumerate(selected, start=1):
        dst_img = dst_img_dir / f"{source.name}_{split}_{src_img.name}"
        dst_lbl = dst_lbl_dir / f"{dst_img.stem}.txt"

        if move:
            shutil.move(str(src_img), str(dst_img))
            if src_lbl.exists():
                shutil.move(str(src_lbl), str(dst_lbl))
        else:
            shutil.copy2(src_img, dst_img)
            if src_lbl.exists():
                shutil.copy2(src_lbl, dst_lbl)

        # Align label ID if target uses a different index for the same class name
        if target_class_id != class_id and dst_lbl.exists():
            labels = parse_label_file(dst_lbl)
            for lbl in labels:
                if lbl.class_id == class_id:
                    lbl.class_id = target_class_id
            write_label_file(dst_lbl, labels)

        transferred += 1
        if progress:
            progress(idx, max(1, len(selected)), f"Transferring {src_img.name}")

    return transferred


def remove_samples(
    dataset: DatasetInfo,
    sample_images: list[Path],
    *,
    progress: ProgressCallback | None = None,
) -> int:
    """Delete specified sample images and their corresponding label files."""
    image_lookup: dict[Path, tuple[SplitName, Path]] = {}
    for split in SPLITS:
        for img_path in iter_split_images(dataset.split_images[split]):
            image_lookup[img_path.resolve()] = (split, img_path)

    removed = 0
    total = len(sample_images)
    for idx, raw_path in enumerate(sample_images, start=1):
        resolved = raw_path.resolve()
        entry = image_lookup.get(resolved)
        if entry:
            split, img_path = entry
            lbl_path = label_path_for_image(dataset, split, img_path)
            if img_path.exists():
                img_path.unlink()
            if lbl_path.exists():
                lbl_path.unlink()
            removed += 1
        if progress:
            progress(idx, max(1, total), f"Removing {raw_path.name}")
    return removed


def change_split_distribution(
    dataset: DatasetInfo,
    ratios: dict[SplitName, float],
    *,
    seed: int = 42,
    progress: ProgressCallback | None = None,
) -> dict[SplitName, int]:
    """Redistribute all images & labels across train/val/test according to `ratios`."""
    total_ratio = sum(ratios.get(s, 0.0) for s in SPLITS)
    if not math.isclose(total_ratio, 1.0, rel_tol=1e-3):
        raise ValueError(f"Split ratios must sum to 1.0, got {total_ratio:.3f}")

    all_items: list[tuple[SplitName, Path, Path]] = []
    for split in SPLITS:
        for img_path in iter_split_images(dataset.split_images[split]):
            lbl_path = label_path_for_image(dataset, split, img_path)
            all_items.append((split, img_path, lbl_path))

    rng = random.Random(seed)
    rng.shuffle(all_items)

    n = len(all_items)
    n_train = int(n * ratios.get("train", 0.0))
    n_val = int(n * ratios.get("val", 0.0))

    assignments: list[tuple[SplitName, tuple[SplitName, Path, Path]]] = []
    for i, item in enumerate(all_items):
        if i < n_train:
            target_split: SplitName = "train"
        elif i < n_train + n_val:
            target_split = "val"
        else:
            target_split = "test"
        assignments.append((target_split, item))

    # Stage in temp folders first so renaming never overwrites an active file
    staging_root = dataset.root / ".resplit_staging"
    for split in SPLITS:
        (staging_root / split / "images").mkdir(parents=True, exist_ok=True)
        (staging_root / split / "labels").mkdir(parents=True, exist_ok=True)

    for idx, (target_split, (_, src_img, src_lbl)) in enumerate(assignments, start=1):
        st_img = staging_root / target_split / "images" / src_img.name
        shutil.move(str(src_img), str(st_img))
        if src_lbl.exists():
            st_lbl = staging_root / target_split / "labels" / src_lbl.name
            shutil.move(str(src_lbl), str(st_lbl))
        if progress:
            progress(idx, max(1, n), f"Staging {src_img.name}")

    for split in SPLITS:
        dst_img_dir = dataset.split_images[split]
        dst_lbl_dir = dataset.split_labels[split]
        shutil.rmtree(dst_img_dir, ignore_errors=True)
        shutil.rmtree(dst_lbl_dir, ignore_errors=True)
        dst_img_dir.mkdir(parents=True, exist_ok=True)
        dst_lbl_dir.mkdir(parents=True, exist_ok=True)

        for f in (staging_root / split / "images").iterdir():
            shutil.move(str(f), str(dst_img_dir / f.name))
        for f in (staging_root / split / "labels").iterdir():
            shutil.move(str(f), str(dst_lbl_dir / f.name))

    shutil.rmtree(staging_root, ignore_errors=True)
    return {
        "train": n_train,
        "val": n_val,
        "test": n - n_train - n_val,
    }


# ---------------------------------------------------------------------------
# Down-sampling wrappers (implemented in :mod:`yolo_manager.sampling`)
# ---------------------------------------------------------------------------

def plan_dataset_downsample(
    dataset: DatasetInfo, options: "DownsampleOptions",
) -> "DownsamplePlan":
    """Convenience wrapper around :func:`yolo_manager.sampling.plan_downsample`."""
    from .sampling import plan_downsample

    return plan_downsample(dataset, options)


def apply_dataset_downsample(
    dataset: DatasetInfo,
    plan: "DownsamplePlan",
    *,
    progress: ProgressCallback | None = None,
) -> "DownsampleResult":
    """Delete the planned image/label pairs from ``dataset`` in place."""
    from .sampling import apply_downsample_in_place

    return apply_downsample_in_place(dataset, plan, progress=progress)


def export_dataset_downsample(
    dataset: DatasetInfo,
    plan: "DownsamplePlan",
    parent_dir: str | Path,
    name: str,
    *,
    progress: ProgressCallback | None = None,
) -> tuple[DatasetInfo, "DownsampleResult"]:
    """Export the kept pairs into a new canonical dataset folder."""
    from .sampling import export_downsampled_dataset

    return export_downsampled_dataset(dataset, plan, parent_dir, name, progress=progress)