from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Literal

SplitName = Literal["train", "val", "test"]
ProgressCallback = Callable[[int, int, str], None]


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