from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageOps


def open_rgb_upright(path: Path) -> Image.Image:
    """Open an image as RGB with its EXIF orientation physically applied.

    ``ImageOps.exif_transpose`` rotates/flips the pixels *and* removes the
    EXIF Orientation tag, so re-saving the result never double-rotates in
    viewers that honour EXIF.

    YOLO label coordinates are interpreted against the upright image returned
    here. Callers must use the transposed ``(width, height)`` for box/polygon
    drawing, resizing and letterboxing. This helper never writes label files.
    """
    with Image.open(path) as img:
        return ImageOps.exif_transpose(img).convert("RGB")
