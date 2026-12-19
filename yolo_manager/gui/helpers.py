from __future__ import annotations

"""Dataset/YAML and transfer helpers shared by the GUI windows."""

from pathlib import Path

import yaml

from yolo_manager.discovery import SPLITS
from yolo_manager.models import DatasetInfo, LabelLine, ProgressCallback, SplitName
from yolo_manager.transfer import (
    build_transfer_items,
    execute_transfer,
    normalize_ratios,
)

def _write_yaml_names(dataset: DatasetInfo) -> None:
    payload = {
        "path": str(dataset.root),
        "train": "train/images",
        "val": "val/images",
        "test": "test/images",
        "names": {int(k): str(v) for k, v in sorted(dataset.names.items())},
    }
    with dataset.yaml_path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(payload, f, sort_keys=False)


def transfer_with_mapping_ratios(
    source: DatasetInfo,
    target: DatasetInfo,
    mapping: dict[int, int],
    counts_per_class: dict[int, int],
    *,
    split_ratios: dict[SplitName, float] | None = None,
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
        {k: v for k, v in mapping.items() if k in source.names},
        counts_per_class,
        split_ratios=ratios,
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
