from __future__ import annotations

"""Dataset/YAML and transfer helpers shared by the GUI windows."""

from pathlib import Path

from yolo_manager.discovery import SPLITS, save_data_yaml
from yolo_manager.models import NO_LABEL_ID, DatasetInfo, LabelLine, ProgressCallback, SplitName
from yolo_manager.transfer import (
    build_transfer_items,
    execute_transfer,
    normalize_ratios,
)

def _write_yaml_names(dataset: DatasetInfo) -> None:
    # Preserve the target dataset's existing split layout.
    save_data_yaml(dataset)


def transfer_with_mapping_ratios(
    source: DatasetInfo,
    target: DatasetInfo,
    mapping: dict[int, int],
    counts_per_class: dict[int, int],
    *,
    split_ratios: dict[SplitName, float] | None = None,
    per_class_split_ratios: dict[int, dict[SplitName, float]] | None = None,
    move: bool = False,
    seed: int | None = 42,
    progress: ProgressCallback | None = None,
    strip_unselected: bool = True,
    overrides: dict[Path, list[LabelLine]] | None = None,
) -> dict[SplitName, int]:
    """Transfer mapped classes across splits (deduplicated multi-class images)."""
    ratios = normalize_ratios(split_ratios or {"train": 0.7, "val": 0.2, "test": 0.1})
    items = build_transfer_items(
        source,
        {k: v for k, v in mapping.items() if k == NO_LABEL_ID or k in source.names},
        counts_per_class,
        split_ratios=ratios,
        per_class_split_ratios=per_class_split_ratios,
        seed=seed,
    )
    return execute_transfer(
        source,
        target,
        items,
        mapping,
        move=move,
        strip_unselected=strip_unselected,
        overrides=overrides,
        progress=progress,
    )
