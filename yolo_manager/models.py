from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Literal

SplitName = Literal["train", "val", "test"]
ProgressCallback = Callable[[int, int, str], None]

# YOLO class IDs are non-negative, so -1 is a safe sentinel for "no label".
NO_LABEL_ID = -1
NO_LABEL_NAME = "no-label"
NO_LABEL_OPTION = f"{NO_LABEL_ID}: {NO_LABEL_NAME}"


def is_no_label(class_id: int | None) -> bool:
    """Return True for the no-label sentinel, including a missing target."""
    return class_id is None or class_id == NO_LABEL_ID


def parse_class_choice(text: object) -> int | None:
    """Parse a combo choice such as ``"2: car"`` or the no-label option."""
    if text is None:
        return None
    value = str(text).strip()
    if not value:
        return None
    if value.casefold() in {NO_LABEL_NAME.casefold(), "no label", "remove"}:
        return NO_LABEL_ID
    try:
        return int(value.split(":", 1)[0].strip())
    except ValueError:
        return None


def format_class_choice(class_id: int, names: dict[int, str] | None = None) -> str:
    """Render a class ID for a combo box, including the no-label sentinel."""
    if is_no_label(class_id):
        return NO_LABEL_OPTION
    name = (names or {}).get(class_id, f"class_{class_id}")
    return f"{class_id}: {name}"


def class_choices(names: dict[int, str]) -> list[str]:
    """All valid target choices plus the no-label option."""
    return [
        format_class_choice(class_id, names)
        for class_id in sorted(names)
        if class_id != NO_LABEL_ID
    ] + [NO_LABEL_OPTION]


@dataclass
class LabelLine:
    class_id: int
    coords: list[float]  # 4 values for bbox, >=6 for polygon

    def to_yolo_str(self) -> str:
        formatted = " ".join(f"{v:.6f}".rstrip("0").rstrip(".") for v in self.coords)
        return f"{self.class_id} {formatted}"


@dataclass
class SampleRecord:
    dataset_name: str
    split: SplitName
    image_path: Path
    label_path: Path
    labels: list[LabelLine] = field(default_factory=list)

    @property
    def class_ids(self) -> set[int]:
        return {lbl.class_id for lbl in self.labels}


@dataclass
class DatasetInfo:
    name: str
    root: Path
    yaml_path: Path
    names: dict[int, str]
    split_images: dict[SplitName, Path]
    split_labels: dict[SplitName, Path]


@dataclass
class SplitSummary:
    counts: dict[SplitName, int]
    ratios: dict[SplitName, float]
    total: int


@dataclass
class SplitClassCounts:
    images: dict[SplitName, int]
    instances: dict[SplitName, int]


@dataclass
class DatasetStats:
    dataset_name: str
    total_images: int
    total_annotations: int
    class_image_counts: dict[int, int]                 # how many images contain class_id
    class_instance_counts: dict[int, int]              # how many boxes/polygons of class_id
    class_split_counts: dict[int, SplitClassCounts]    # per-class train/val/test breakdown
    unlabeled_images: int
    split_summary: SplitSummary