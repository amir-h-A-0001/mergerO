from __future__ import annotations

from collections import Counter

from .discovery import SPLITS, iter_split_images, label_path_for_image, parse_label_file
from .models import NO_LABEL_ID, DatasetInfo, DatasetStats, SplitClassCounts, SplitName, SplitSummary


def get_split_summary(dataset: DatasetInfo) -> SplitSummary:
    counts: dict[SplitName, int] = {}
    for split in SPLITS:
        counts[split] = len(iter_split_images(dataset.split_images[split]))

    total = sum(counts.values())
    ratios: dict[SplitName, float] = {
        split: (counts[split] / total if total > 0 else 0.0)
        for split in SPLITS
    }
    return SplitSummary(counts=counts, ratios=ratios, total=total)


def get_class_sample_counts(
    dataset: DatasetInfo,
    *,
    count_mode: str = "instances",  # "instances" | "images"
) -> dict[int, int]:
    """Return {class_id: count} across train/val/test."""
    stats = get_dataset_stats(dataset)
    if count_mode == "images":
        return dict(stats.class_image_counts)
    return dict(stats.class_instance_counts)


def get_class_split_counts(
    dataset: DatasetInfo,
    class_id: int,
) -> SplitClassCounts:
    """Return train/val/test image and instance counts for a single class."""
    stats = get_dataset_stats(dataset)
    return stats.class_split_counts.get(
        class_id,
        SplitClassCounts(
            images={s: 0 for s in SPLITS},
            instances={s: 0 for s in SPLITS},
        ),
    )


def get_dataset_stats(dataset: DatasetInfo) -> DatasetStats:
    split_summary = get_split_summary(dataset)
    img_counts: Counter[int] = Counter()
    inst_counts: Counter[int] = Counter()
    split_img: dict[int, dict[SplitName, int]] = {}
    split_inst: dict[int, dict[SplitName, int]] = {}

    total_images = 0
    total_annotations = 0
    unlabeled_images = 0
    split_unlabeled: dict[SplitName, int] = {s: 0 for s in SPLITS}

    for split in SPLITS:
        images = iter_split_images(dataset.split_images[split])
        total_images += len(images)
        for img_path in images:
            lbl_path = label_path_for_image(dataset, split, img_path)
            labels = parse_label_file(lbl_path)
            if not labels:
                unlabeled_images += 1
                split_unlabeled[split] += 1
                continue
            total_annotations += len(labels)
            seen_in_image = set()
            for lbl in labels:
                cid = lbl.class_id
                inst_counts[cid] += 1
                split_inst.setdefault(cid, {s: 0 for s in SPLITS})[split] += 1
                seen_in_image.add(cid)
            for cid in seen_in_image:
                img_counts[cid] += 1
                split_img.setdefault(cid, {s: 0 for s in SPLITS})[split] += 1

    # Treat unlabeled images as a separate pseudo-class for stats/filtering/mapping.
    img_counts[NO_LABEL_ID] = unlabeled_images
    split_img[NO_LABEL_ID] = split_unlabeled
    split_inst[NO_LABEL_ID] = {s: 0 for s in SPLITS}

    all_ids = (
        set(dataset.names.keys())
        | set(img_counts.keys())
        | set(inst_counts.keys())
    ) | {NO_LABEL_ID}
    class_split_counts = {
        cid: SplitClassCounts(
            images={s: split_img.get(cid, {}).get(s, 0) for s in SPLITS},
            instances={s: split_inst.get(cid, {}).get(s, 0) for s in SPLITS},
        )
        for cid in sorted(all_ids)
    }

    return DatasetStats(
        dataset_name=dataset.name,
        total_images=total_images,
        total_annotations=total_annotations,
        class_image_counts={cid: img_counts[cid] for cid in sorted(all_ids)},
        class_instance_counts={cid: inst_counts[cid] for cid in sorted(all_ids)},
        class_split_counts=class_split_counts,
        unlabeled_images=unlabeled_images,
        split_summary=split_summary,
    )