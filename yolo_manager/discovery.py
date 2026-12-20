from __future__ import annotations

from pathlib import Path
import yaml

from .models import NO_LABEL_ID, DatasetInfo, LabelLine, SplitName

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
SPLITS: tuple[SplitName, ...] = ("train", "val", "test")


def _parse_names(raw_names: object) -> dict[int, str]:
    if isinstance(raw_names, dict):
        return {int(k): str(v) for k, v in raw_names.items()}
    if isinstance(raw_names, list):
        return {i: str(v) for i, v in enumerate(raw_names)}
    return {}


def _resolve_base_dir(ds_root: Path, yaml_data: dict) -> Path:
    raw_path = yaml_data.get("path")
    if not raw_path:
        return ds_root
    p = Path(str(raw_path))
    if p.is_absolute() and p.exists():
        return p
    candidate = (ds_root / p).resolve()
    if candidate.exists():
        return candidate
    if (ds_root / p.name).exists():
        return (ds_root / p.name).resolve()
    return ds_root


def _candidate_image_dirs(
    ds_root: Path,
    base_dir: Path,
    split: SplitName,
    raw_entry: object,
) -> list[Path]:
    candidates: list[Path] = []
    entries = raw_entry if isinstance(raw_entry, list) else ([raw_entry] if raw_entry else [])

    for entry in entries:
        p = Path(str(entry))
        if p.is_absolute():
            candidates.append(p)
        else:
            candidates.append((base_dir / p).resolve())
            candidates.append((ds_root / p).resolve())

    candidates.extend([
        (base_dir / "images" / split).resolve(),
        (base_dir / split / "images").resolve(),
        (ds_root / "images" / split).resolve(),
        (ds_root / split / "images").resolve(),
    ])

    unique: list[Path] = []
    seen: set[Path] = set()
    for c in candidates:
        if c not in seen:
            seen.add(c)
            unique.append(c)
    return unique


def _infer_labels_dir(
    ds_root: Path,
    base_dir: Path,
    split: SplitName,
    img_dir: Path,
) -> Path:
    parts = list(img_dir.parts)
    if "images" in parts:
        idx = len(parts) - 1 - parts[::-1].index("images")
        parts[idx] = "labels"
        lbl = Path(*parts)
        if lbl.exists():
            return lbl

    for fallback in (
        base_dir / "labels" / split,
        base_dir / split / "labels",
        ds_root / "labels" / split,
        ds_root / split / "labels",
    ):
        if fallback.exists():
            return fallback.resolve()

    if "images" in parts:
        idx = len(parts) - 1 - parts[::-1].index("images")
        parts[idx] = "labels"
        return Path(*parts)
    return (base_dir / "labels" / split).resolve()


def _resolve_split_dirs(
    ds_root: Path,
    yaml_data: dict,
) -> tuple[dict[SplitName, Path], dict[SplitName, Path]]:
    base_dir = _resolve_base_dir(ds_root, yaml_data)
    images_dirs: dict[SplitName, Path] = {}
    labels_dirs: dict[SplitName, Path] = {}

    for split in SPLITS:
        candidates = _candidate_image_dirs(ds_root, base_dir, split, yaml_data.get(split))
        chosen = next((c for c in candidates if c.exists()), candidates[0])
        images_dirs[split] = chosen
        labels_dirs[split] = _infer_labels_dir(ds_root, base_dir, split, chosen)

    return images_dirs, labels_dirs


def load_dataset(yaml_path: Path) -> DatasetInfo:
    yaml_path = yaml_path.resolve()
    ds_root = yaml_path.parent
    with yaml_path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}

    names = _parse_names(data.get("names", {}))
    split_images, split_labels = _resolve_split_dirs(ds_root, data)

    return DatasetInfo(
        name=ds_root.name,
        root=ds_root,
        yaml_path=yaml_path,
        names=names,
        split_images=split_images,
        split_labels=split_labels,
    )


def get_available_datasets(datasets_root: str | Path) -> list[DatasetInfo]:
    """Scan a directory for YOLO26 datasets containing data.yaml."""
    root = Path(datasets_root).resolve()
    if not root.exists():
        return []

    datasets: list[DatasetInfo] = []
    for child in sorted(root.iterdir()):
        if not child.is_dir():
            continue
        yaml_path = child / "data.yaml"
        if yaml_path.is_file():
            datasets.append(load_dataset(yaml_path))
    return datasets


def save_data_yaml(dataset: DatasetInfo) -> None:
    """Write data.yaml using the canonical <split>/images layout."""
    payload = {
        "path": str(dataset.root),
        "train": "train/images",
        "val": "val/images",
        "test": "test/images",
        "names": {int(k): str(v) for k, v in sorted(dataset.names.items())},
    }
    with dataset.yaml_path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(payload, f, sort_keys=False)


def get_classes(dataset: DatasetInfo) -> dict[int, str]:
    """Return {class_id: class_name} sorted by class ID."""
    return dict(sorted(dataset.names.items(), key=lambda kv: kv[0]))


def iter_split_images(images_dir: Path) -> list[Path]:
    if not images_dir.exists():
        return []
    if images_dir.is_file() and images_dir.suffix.lower() == ".txt":
        base = images_dir.parent
        out: list[Path] = []
        for line in images_dir.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            p = Path(line)
            if not p.is_absolute():
                p = (base / p).resolve()
            if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS:
                out.append(p)
        return sorted(out)

    return sorted(
        p for p in images_dir.rglob("*")
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )


def label_path_for_image(dataset: DatasetInfo, split: SplitName, image_path: Path) -> Path:
    images_root = dataset.split_images[split]
    labels_root = dataset.split_labels[split]
    try:
        rel = image_path.relative_to(images_root)
        return (labels_root / rel).with_suffix(".txt")
    except ValueError:
        return (labels_root / image_path.name).with_suffix(".txt")


def parse_label_file(label_path: Path) -> list[LabelLine]:
    if not label_path.exists():
        return []
    lines: list[LabelLine] = []
    for raw in label_path.read_text(encoding="utf-8").splitlines():
        parts = raw.strip().split()
        if len(parts) < 5:
            continue
        cls_id = int(float(parts[0]))
        if cls_id == NO_LABEL_ID:
            continue
        coords = [float(x) for x in parts[1:]]
        lines.append(LabelLine(class_id=cls_id, coords=coords))
    return lines


def write_label_file(label_path: Path, labels: list[LabelLine]) -> None:
    label_path.parent.mkdir(parents=True, exist_ok=True)
    content = "\n".join(
        lbl.to_yolo_str() for lbl in labels if lbl.class_id != NO_LABEL_ID
    )
    if content:
        content += "\n"
    label_path.write_text(content, encoding="utf-8")