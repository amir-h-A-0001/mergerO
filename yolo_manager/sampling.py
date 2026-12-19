from __future__ import annotations

import random
from typing import Iterable

from PIL import Image, ImageDraw, ImageFont

from .discovery import SPLITS, iter_split_images, label_path_for_image, parse_label_file
from .image_io import open_rgb_upright
from .models import DatasetInfo, SampleRecord, SplitName


def get_samples_by_class(
    dataset: DatasetInfo,
    class_id: int,
    *,
    limit: int = 16,
    splits: Iterable[SplitName] = SPLITS,
    seed: int | None = 42,
) -> list[SampleRecord]:
    """Retrieve up to `limit` samples containing `class_id`."""
    rng = random.Random(seed)
    matches: list[SampleRecord] = []

    for split in splits:
        for img_path in iter_split_images(dataset.split_images[split]):
            lbl_path = label_path_for_image(dataset, split, img_path)
            labels = parse_label_file(lbl_path)
            if any(lbl.class_id == class_id for lbl in labels):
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
) -> Image.Image:
    """Return an upright RGB PIL Image with YOLO26 boxes/polygons and labels drawn.

    EXIF orientation is applied before reading ``img.size`` so normalized label
    coordinates are drawn against the upright image. Labels are never rewritten:
    files authored against the raw (sideways) pixel grid will look misaligned in
    the preview and must be fixed in the dataset itself.
    """
    img = open_rgb_upright(sample.image_path)
    w, h = img.size  # post-transpose dimensions
    draw = ImageDraw.Draw(img)
    font = ImageFont.load_default()

    for lbl in sample.labels:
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