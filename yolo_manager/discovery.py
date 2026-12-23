from __future__ import annotations

import shutil
from pathlib import Path
import yaml

from .models import NO_LABEL_ID, DatasetInfo, LabelLine, SplitName

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
SPLITS: tuple[SplitName, ...] = ("train", "val", "test")
CREDIT_NAME_HINTS = ("readme", "credit", "license", "licence", "citation", "notice")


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


def dataset_layout(dataset: DatasetInfo) -> str:
    """Return split layout: 'type_first' (images/<split>) or 'split_first' (<split>/images).

    Uses existing split directories when available so merges/updates preserve the
    dataset's actual on-disk format.
    """
    votes = {"type_first": 0, "split_first": 0}
    for split in SPLITS:
        img = dataset.split_images.get(split)
        if img is None:
            continue
        parts = [p.lower() for p in Path(img).parts]
        # Prefer real directories; unresolved fallback candidates are weaker evidence.
        weight = 2 if Path(img).exists() else 1
        if len(parts) >= 2 and parts[-1] == split.lower() and parts[-2] == "images":
            votes["type_first"] += weight
        elif len(parts) >= 2 and parts[-1] == "images" and parts[-2] == split.lower():
            votes["split_first"] += weight
    # Default to canonical split-first when unknown/mixed.
    return "type_first" if votes["type_first"] > votes["split_first"] else "split_first"


def _split_yaml_paths(layout: str) -> dict[SplitName, str]:
    if layout == "type_first":
        return {s: f"images/{s}" for s in SPLITS}
    return {s: f"{s}/images" for s in SPLITS}


def save_data_yaml(dataset: DatasetInfo) -> None:
    """Write data.yaml while preserving the dataset's current split layout."""
    split_paths = _split_yaml_paths(dataset_layout(dataset))
    # No absolute "path" entry: keep data.yaml portable across machines/folders.
    payload = {
        "train": split_paths["train"],
        "val": split_paths["val"],
        "test": split_paths["test"],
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


def is_credit_or_note_text(path: Path, dataset_root: Path) -> bool:
    """True for human-readable dataset notes/credits that are not YOLO labels."""
    if path.suffix.lower() != ".txt":
        return False
    name = path.name.lower()
    if name in {"classes.txt", "data.txt"}:
        return False
    try:
        rel = path.resolve().relative_to(dataset_root.resolve())
    except Exception:
        rel = Path(path.name)
    # Never copy label files from split label folders.
    if any(part.lower() == "labels" for part in rel.parts[:-1]):
        return False
    if "images" in {p.lower() for p in rel.parts[:-1]}:
        return False
    stem = path.stem.lower()
    if any(hint in stem for hint in CREDIT_NAME_HINTS):
        return True
    # Generic top-level/root-ish note files are still useful metadata.
    return len(rel.parts) <= 2


def collect_credit_files(dataset_root: Path) -> list[Path]:
    """Find credit/note text files that should follow a dataset export/merge."""
    root = Path(dataset_root)
    if not root.exists():
        return []
    found: list[Path] = []
    for path in root.rglob("*.txt"):
        if is_credit_or_note_text(path, root):
            found.append(path)
    return sorted(found, key=lambda p: str(p.relative_to(root)).lower())


def copy_credit_files(
    source_root: Path,
    target_root: Path,
    *,
    source_name: str | None = None,
) -> list[Path]:
    """Copy/merge source credit files into target root without touching data.yaml."""
    copied: list[Path] = []
    src_root = Path(source_root)
    dst_root = Path(target_root)
    dst_root.mkdir(parents=True, exist_ok=True)
    label = source_name or src_root.name
    for src in collect_credit_files(src_root):
        rel = src.relative_to(src_root)
        dst = dst_root / rel
        if dst.resolve() == src.resolve():
            continue
        if dst.exists():
            src_bytes = src.read_bytes()
            dst_bytes = dst.read_bytes()
            if src_bytes == dst_bytes:
                continue
            merged_name = f"{dst.stem}__from_{label}{dst.suffix}"
            dst = dst_root / rel.with_name(merged_name)
            if dst.exists() and dst.read_bytes() == src_bytes:
                continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        copied.append(dst)
    return copied