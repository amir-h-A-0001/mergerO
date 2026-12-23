from __future__ import annotations

import random
import shutil
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Literal

from PIL import Image, ImageDraw, ImageFont

from .discovery import (
    SPLITS,
    copy_credit_files,
    dataset_layout,
    iter_split_images,
    label_path_for_image,
    parse_label_file,
    save_data_yaml,
    write_label_file,
)
from .image_io import open_rgb_upright
from .models import NO_LABEL_ID, DatasetInfo, ProgressCallback, SampleRecord, SplitName
from .mutations import create_dataset
from .transfer import allocate_counts


def get_samples_by_class(
    dataset: DatasetInfo,
    class_id: int,
    *,
    limit: int = 16,
    splits: Iterable[SplitName] = SPLITS,
    seed: int | None = 42,
) -> list[SampleRecord]:
    """Retrieve up to `limit` samples containing `class_id`.

    ``NO_LABEL_ID`` selects images with no label boxes (unlabeled samples).
    """
    rng = random.Random(seed)
    matches: list[SampleRecord] = []

    for split in splits:
        for img_path in iter_split_images(dataset.split_images[split]):
            lbl_path = label_path_for_image(dataset, split, img_path)
            labels = parse_label_file(lbl_path)
            is_match = (
                not labels if class_id == NO_LABEL_ID
                else any(lbl.class_id == class_id for lbl in labels)
            )
            if is_match:
                matches.append(
                    SampleRecord(
                        dataset_name=dataset.name,
                        split=split,
                        image_path=img_path,
                        label_path=lbl_path,
                        labels=labels,
                    )
                )

    if seed is not None:
        rng.shuffle(matches)
    return matches[:limit]


def get_samples_for_all_classes(
    dataset: DatasetInfo,
    *,
    per_class: int = 4,
    seed: int | None = 42,
) -> dict[int, list[SampleRecord]]:
    """Get sample lists for every class in the dataset."""
    class_ids = sorted(set(dataset.names.keys()))
    return {
        cid: get_samples_by_class(dataset, cid, limit=per_class, seed=seed)
        for cid in class_ids
    }


def _color_for_class(class_id: int) -> tuple[int, int, int]:
    rng = random.Random(class_id * 9973 + 17)
    return (rng.randint(60, 255), rng.randint(60, 255), rng.randint(60, 255))


def render_sample_image(
    sample: SampleRecord,
    class_names: dict[int, str],
    *,
    line_width: int = 3,
    hidden_class_ids: set[int] | None = None,
) -> Image.Image:
    """Return an upright RGB PIL Image with YOLO26 boxes/polygons and labels drawn.

    EXIF orientation is applied before reading ``img.size`` so normalized label
    coordinates are drawn against the upright image. Labels are never rewritten:
    files authored against the raw (sideways) pixel grid will look misaligned in
    the preview and must be fixed in the dataset itself. The no-label sentinel
    and any ``hidden_class_ids`` never produce a rendered box.
    """
    img = open_rgb_upright(sample.image_path)
    w, h = img.size  # post-transpose dimensions
    draw = ImageDraw.Draw(img)
    font = ImageFont.load_default()

    hidden = set(hidden_class_ids or ())
    hidden.add(NO_LABEL_ID)
    for lbl in sample.labels:
        if lbl.class_id in hidden:
            continue
        color = _color_for_class(lbl.class_id)
        label_text = f"{lbl.class_id}:{class_names.get(lbl.class_id, 'unknown')}"

        if len(lbl.coords) == 4:
            cx, cy, bw, bh = lbl.coords
            x1 = (cx - bw / 2) * w
            y1 = (cy - bh / 2) * h
            x2 = (cx + bw / 2) * w
            y2 = (cy + bh / 2) * h
            draw.rectangle([x1, y1, x2, y2], outline=color, width=line_width)
            text_origin = (x1, max(0.0, y1 - 14))
        elif len(lbl.coords) >= 6:
            pts = [
                (lbl.coords[i] * w, lbl.coords[i + 1] * h)
                for i in range(0, len(lbl.coords) - 1, 2)
            ]
            draw.polygon(pts, outline=color)
            text_origin = pts[0]
        else:
            continue

        tx, ty = text_origin
        bbox = draw.textbbox((tx, ty), label_text, font=font)
        draw.rectangle(bbox, fill=color)
        draw.text((tx, ty), label_text, fill=(0, 0, 0), font=font)

    return img


def visualize_samples(
    samples: list[SampleRecord],
    class_names: dict[int, str],
    *,
    cols: int = 4,
    tile_size: tuple[int, int] = (320, 320),
) -> Image.Image:
    """Build a contact sheet (PIL RGB Image) for GUI display."""
    if not samples:
        return Image.new("RGB", tile_size, (30, 30, 30))

    cols = max(1, cols)
    rows = (len(samples) + cols - 1) // cols
    tw, th = tile_size
    grid = Image.new("RGB", (cols * tw, rows * th), (24, 24, 24))

    for idx, sample in enumerate(samples):
        rendered = render_sample_image(sample, class_names)
        rendered.thumbnail((tw, th), Image.Resampling.BILINEAR)
        r, c = divmod(idx, cols)
        offset_x = c * tw + (tw - rendered.width) // 2
        offset_y = r * th + (th - rendered.height) // 2
        grid.paste(rendered, (offset_x, offset_y))

    return grid


# ---------------------------------------------------------------------------
# Deterministic dataset down-sampling
# ---------------------------------------------------------------------------

DownsampleMode = Literal["per_class", "per_split", "global"]
CountMode = Literal["images", "instances"]


@dataclass
class DownsampleOptions:
    """Targets for a deterministic down-sample plan.

    ``target_per_class`` / ``target_per_split`` may be a single integer or a
    mapping of class/split ID to its own cap. ``target_total`` is used only by
    global mode; ``split_ratios`` optionally distributes that total across
    train/val/test.
    """

    mode: DownsampleMode = "per_class"
    count_mode: CountMode = "images"
    target_per_class: int | dict[int, int] = 20
    target_per_split: int | dict[SplitName, int] = 100
    target_total: int = 100
    split_ratios: dict[SplitName, float] | None = None
    seed: int | None = 42
    keep_unlabeled: bool = True


@dataclass
class DownsampleSummary:
    images_by_split: dict[SplitName, int]
    instances_by_split: dict[SplitName, int]
    images_by_class: dict[int, int]
    instances_by_class: dict[int, int]
    class_images_by_split: dict[int, dict[SplitName, int]]
    class_instances_by_split: dict[int, dict[SplitName, int]]
    total_images: int
    total_instances: int

    @property
    def image_counts(self) -> dict[SplitName, int]:
        return self.images_by_split

    @property
    def instance_counts(self) -> dict[SplitName, int]:
        return self.instances_by_split


@dataclass
class DownsamplePlan:
    """The exact keep/remove decision produced by :func:`plan_downsample`."""

    options: DownsampleOptions
    keep: list[Path]
    remove: list[Path]
    splits: dict[Path, SplitName]
    before: DownsampleSummary
    after: DownsampleSummary


@dataclass
class DownsampleResult:
    """Filesystem outcome of applying a plan."""

    removed_images: list[Path] = field(default_factory=list)
    removed_labels: list[Path] = field(default_factory=list)
    removed_contents: dict[Path, bytes | None] = field(default_factory=dict)
    created_paths: list[Path] = field(default_factory=list)
    output: DatasetInfo | None = None


@dataclass
class _ImageRecord:
    split: SplitName
    image_path: Path
    label_path: Path
    labels: list[LabelLine]
    class_ids: set[int]
    instances_by_class: Counter[int]

    @property
    def instances(self) -> int:
        return sum(self.instances_by_class.values())

    def count_for_class(self, class_id: int, count_mode: CountMode) -> int:
        if count_mode == "instances":
            return self.instances_by_class.get(class_id, 0)
        return 1 if class_id in self.class_ids else 0

    def count_total(self, count_mode: CountMode) -> int:
        return self.instances if count_mode == "instances" else 1


def _target_number(value: int | dict[int, int], key: int, default: int) -> int:
    raw = value.get(key, default) if isinstance(value, dict) else value
    return max(0, int(raw))


def _records_for(dataset: DatasetInfo) -> list[_ImageRecord]:
    records: list[_ImageRecord] = []
    for split in SPLITS:
        for img_path in iter_split_images(dataset.split_images[split]):
            lbl_path = label_path_for_image(dataset, split, img_path)
            labels = parse_label_file(lbl_path)
            counts = Counter(lbl.class_id for lbl in labels)
            records.append(
                _ImageRecord(
                    split=split,
                    image_path=img_path,
                    label_path=lbl_path,
                    labels=labels,
                    class_ids=set(counts),
                    instances_by_class=counts,
                )
            )
    return records


def collect_downsample_records(dataset: DatasetInfo) -> list[Any]:
    """Scan a dataset once; reuse the result across down-sample previews."""
    return _records_for(dataset)


def _summarize(records: list[_ImageRecord], class_ids: Iterable[int]) -> DownsampleSummary:
    images_by_split = {s: 0 for s in SPLITS}
    instances_by_split = {s: 0 for s in SPLITS}
    images_by_class: Counter[int] = Counter()
    instances_by_class: Counter[int] = Counter()
    class_images: dict[int, dict[SplitName, int]] = {
        cid: {s: 0 for s in SPLITS} for cid in class_ids
    }
    class_instances: dict[int, dict[SplitName, int]] = {
        cid: {s: 0 for s in SPLITS} for cid in class_ids
    }

    for rec in records:
        images_by_split[rec.split] += 1
        instances_by_split[rec.split] += rec.instances
        for cid in rec.class_ids:
            images_by_class[cid] += 1
            if cid in class_images:
                class_images[cid][rec.split] += 1
        for cid, n in rec.instances_by_class.items():
            instances_by_class[cid] += n
            if cid in class_instances:
                class_instances[cid][rec.split] += n

    return DownsampleSummary(
        images_by_split=images_by_split,
        instances_by_split=instances_by_split,
        images_by_class={cid: images_by_class.get(cid, 0) for cid in class_ids},
        instances_by_class={cid: instances_by_class.get(cid, 0) for cid in class_ids},
        class_images_by_split=class_images,
        class_instances_by_split=class_instances,
        total_images=len(records),
        total_instances=sum(instances_by_split.values()),
    )


def _ordered(records: list[_ImageRecord], seed: int | None) -> list[_ImageRecord]:
    out = sorted(records, key=lambda r: str(r.image_path).lower())
    rng = random.Random(seed)
    if seed is not None:
        rng.shuffle(out)
    order = {rec.image_path.resolve(): idx for idx, rec in enumerate(out)}
    # Prefer images that serve more classes so multi-class samples are not
    # needlessly dropped when several per-class caps are applied; the seeded
    # shuffle breaks ties so changing the seed actually changes the sample.
    return sorted(
        out,
        key=lambda r: (-len(r.class_ids), order.get(r.image_path.resolve(), 0)),
    )


def _class_targets(dataset: DatasetInfo, options: DownsampleOptions) -> dict[int, int]:
    ids = set(dataset.names)
    for rec in _records_for(dataset):
        ids.update(rec.class_ids)
    default = options.target_per_class if isinstance(options.target_per_class, int) else 20
    return {cid: _target_number(options.target_per_class, cid, default) for cid in sorted(ids)}


def _split_targets(options: DownsampleOptions) -> dict[SplitName, int]:
    default = options.target_per_split if isinstance(options.target_per_split, int) else 20
    return {s: _target_number(options.target_per_split, s, default) for s in SPLITS}


def _class_counts(
    keep: set[Path], records: dict[Path, _ImageRecord], count_mode: CountMode,
    class_ids: Iterable[int],
) -> dict[int, int]:
    return {
        cid: sum(
            rec.count_for_class(cid, count_mode)
            for path, rec in records.items()
            if path in keep
        )
        for cid in class_ids
    }


def _select_per_class(
    records: list[_ImageRecord], targets: dict[int, int], options: DownsampleOptions,
) -> set[Path]:
    by_path = {rec.image_path.resolve(): rec for rec in records}
    ordered = _ordered(records, options.seed)
    keep: set[Path] = set()

    for cid, target in sorted(targets.items()):
        selected = 0
        for rec in ordered:
            if selected >= target:
                break
            if cid not in rec.class_ids:
                continue
            keep.add(rec.image_path.resolve())
            selected += rec.count_for_class(cid, options.count_mode)

    # Images with no targeted class are untouched; removing them would not
    # improve any per-class cap.
    target_ids = set(targets)
    for path, rec in by_path.items():
        if not (rec.class_ids & target_ids):
            keep.add(path)

    # Union selection can overshoot another class's cap. Remove redundant
    # images in deterministic order until every cap is satisfied/minimal.
    needed = {
        cid: min(
            target,
            sum(rec.count_for_class(cid, options.count_mode) for rec in records),
        )
        for cid, target in targets.items()
    }
    order = {rec.image_path.resolve(): idx for idx, rec in enumerate(ordered)}
    removable = sorted(
        (p for p in keep if by_path[p].class_ids & target_ids),
        key=lambda p: (-len(by_path[p].class_ids), order.get(p, 0)),
    )
    for path in removable:
        trial = keep - {path}
        counts = _class_counts(trial, by_path, options.count_mode, target_ids)
        if all(counts[cid] >= needed[cid] for cid in target_ids):
            keep = trial
    return keep


def _select_per_split(
    records: list[_ImageRecord], targets: dict[SplitName, int], options: DownsampleOptions,
    *, subset: list[_ImageRecord] | None = None,
) -> set[Path]:
    pool = subset if subset is not None else records
    keep: set[Path] = set()
    for split in SPLITS:
        candidates = _ordered([r for r in pool if r.split == split], options.seed)
        target = targets.get(split, 0)
        selected = 0
        for rec in candidates:
            if selected >= target:
                break
            keep.add(rec.image_path.resolve())
            selected += rec.count_total(options.count_mode)
    return keep


def plan_downsample(
    dataset: DatasetInfo,
    options: DownsampleOptions,
    records: list[_ImageRecord] | None = None,
) -> DownsamplePlan:
    """Compute a deterministic keep/remove set without touching files."""
    records = list(records) if records is not None else _records_for(dataset)
    by_path = {rec.image_path.resolve(): rec for rec in records}
    class_ids = sorted(
        set(dataset.names) | set().union(*(r.class_ids for r in records))
        if records else set(dataset.names)
    )

    if options.mode == "per_class":
        keep = _select_per_class(records, _class_targets(dataset, options), options)
    elif options.mode == "per_split":
        keep = _select_per_split(records, _split_targets(options), options)
    elif options.mode == "global":
        total = max(0, int(options.target_total))
        if options.split_ratios:
            keep = _select_per_split(records, allocate_counts(total, options.split_ratios), options)
        else:
            keep, selected = set(), 0
            for rec in _ordered(records, options.seed):
                if selected >= total:
                    break
                keep.add(rec.image_path.resolve())
                selected += rec.count_total(options.count_mode)
    else:
        raise ValueError(f"Unknown downsample mode: {options.mode}")

    if options.keep_unlabeled:
        keep.update(
            rec.image_path.resolve() for rec in records if not rec.class_ids
        )

    keep_records = [by_path[p] for p in by_path if p in keep]
    remove_records = [by_path[p] for p in by_path if p not in keep]
    splits = {rec.image_path.resolve(): rec.split for rec in records}
    return DownsamplePlan(
        options=options,
        keep=[rec.image_path for rec in keep_records],
        remove=[rec.image_path for rec in remove_records],
        splits=splits,
        before=_summarize(records, class_ids),
        after=_summarize(keep_records, class_ids),
    )


def format_downsample_summary(
    plan: DownsamplePlan, class_names: dict[int, str] | None = None
) -> str:
    """Human-readable dry-run text for the GUI confirmation dialog."""
    before, after = plan.before, plan.after
    lines = [
        f"Mode: {plan.options.mode}  |  count: {plan.options.count_mode}  |  seed: {plan.options.seed}",
        "",
        f"Images:      {before.total_images:>5} -> {after.total_images:>5}  "
        f"(remove {before.total_images - after.total_images})",
        f"Instances:   {before.total_instances:>5} -> {after.total_instances:>5}",
        "",
        "Per split (images / instances):",
    ]
    for split in SPLITS:
        lines.append(
            f"  {split:<5} {before.images_by_split[split]:>4} -> {after.images_by_split[split]:<4}"
            f"   {before.instances_by_split[split]:>4} -> {after.instances_by_split[split]:<4}"
        )
    lines.extend(["", "Per class (images / instances):"])
    for cid in sorted(before.images_by_class):
        name = f"  {(class_names or {}).get(cid, '')}" if class_names else ""
        lines.append(
            f"  {cid:>3}  {before.images_by_class[cid]:>4} -> {after.images_by_class[cid]:<4}"
            f"   {before.instances_by_class[cid]:>4} -> {after.instances_by_class[cid]:<4}{name}"
        )
    return "\n".join(lines)


def apply_downsample_in_place(
    dataset: DatasetInfo,
    plan: DownsamplePlan,
    *,
    progress: ProgressCallback | None = None,
) -> DownsampleResult:
    """Delete the planned image/label pairs, remembering bytes for undo."""
    result = DownsampleResult()
    total = max(1, len(plan.remove))
    for idx, img_path in enumerate(plan.remove, start=1):
        split = plan.splits.get(img_path.resolve(), "train")
        lbl_path = label_path_for_image(dataset, split, img_path)
        for path in (img_path, lbl_path):
            if not path.exists():
                continue
            result.removed_contents[path] = path.read_bytes()
            if path == img_path:
                result.removed_images.append(path)
            else:
                result.removed_labels.append(path)
            path.unlink()
        if progress:
            progress(idx, total, f"Down-sampling {img_path.name}")
    return result


def export_downsampled_dataset(
    dataset: DatasetInfo,
    plan: DownsamplePlan,
    parent_dir: str | Path,
    name: str,
    *,
    progress: ProgressCallback | None = None,
) -> tuple[DatasetInfo, DownsampleResult]:
    """Copy the kept pairs into a fresh dataset using the source's split layout."""
    out = create_dataset(parent_dir, name, dataset.names, layout=dataset_layout(dataset))
    result = DownsampleResult(output=out)
    keep = {p.resolve() for p in plan.keep}
    pairs: list[tuple[SplitName, Path, Path]] = []
    for split in SPLITS:
        for img in iter_split_images(dataset.split_images[split]):
            if img.resolve() in keep:
                pairs.append((split, img, label_path_for_image(dataset, split, img)))
    total = max(1, len(pairs))
    for idx, (split, img, lbl) in enumerate(pairs, start=1):
        try:
            rel = img.relative_to(dataset.split_images[split])
        except ValueError:
            rel = Path(img.name)
        dst_img = out.split_images[split] / rel
        dst_img.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(img, dst_img)
        result.created_paths.append(dst_img)
        if lbl.exists():
            dst_lbl = (out.split_labels[split] / rel).with_suffix(".txt")
            dst_lbl.parent.mkdir(parents=True, exist_ok=True)
            # parse_label_file drops the no-label sentinel, so exported labels
            # never carry an annotation that should not be rendered.
            write_label_file(dst_lbl, parse_label_file(lbl))
            result.created_paths.append(dst_lbl)
        if progress:
            progress(idx, total, f"Exporting {img.name}")
    save_data_yaml(out)
    result.created_paths.append(out.yaml_path)
    for copied in copy_credit_files(dataset.root, out.root, source_name=dataset.name):
        result.created_paths.append(copied)
    return out, result