from __future__ import annotations

import json
import math
import random
import shutil
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal

import numpy as np
import yaml
from PIL import Image, ImageEnhance, ImageFilter, ImageOps

from .discovery import (
    SPLITS,
    _split_yaml_paths,
    copy_credit_files,
    dataset_layout,
    iter_split_images,
    label_path_for_image,
    load_dataset,
    parse_label_file,
    write_label_file,
)
from .image_io import open_rgb_upright
from .models import NO_LABEL_ID, DatasetInfo, LabelLine, ProgressCallback, SplitName

ParamKind = Literal["bool", "int", "float", "choice", "tuple2_float", "tuple2_int"]
AugCategory = Literal["geometric", "photometric", "blur_noise", "occlusion", "multi_image"]


@dataclass
class ParamSpec:
    name: str
    kind: ParamKind
    default: Any
    description: str
    min_val: float | None = None
    max_val: float | None = None
    step: float | None = None
    choices: list[str] | None = None


@dataclass
class TransformSpec:
    key: str
    label: str
    category: AugCategory
    description: str
    params: list[ParamSpec] = field(default_factory=list)
    supports_polygons: bool = False


@dataclass
class TransformConfig:
    key: str
    enabled: bool = False
    p: float = 0.5
    params: dict[str, Any] = field(default_factory=dict)


@dataclass
class BoxFilterConfig:
    min_visibility: float = 0.25       # fraction of original box area remaining
    min_area_norm: float = 0.0005      # normalized w * h floor
    min_width_px: float = 4.0
    min_height_px: float = 4.0
    max_aspect_ratio: float = 25.0
    drop_empty_images: bool = False
    skip_polygon_samples: bool = True  # avoid silently corrupting segmentation labels


@dataclass
class AugmentationPipelineConfig:
    name: str = "custom_yolo26"
    seed: int | None = 42
    output_suffix: str = "aug"
    copies_per_image: int = 1
    target_size: tuple[int, int] | None = None  # (width, height) optional resize/letterbox
    resize_mode: Literal["letterbox", "stretch"] = "letterbox"
    pad_color: tuple[int, int, int] = (114, 114, 114)
    keep_originals: bool = True
    shuffle_order: bool = True
    filters: BoxFilterConfig = field(default_factory=BoxFilterConfig)
    transforms: list[TransformConfig] = field(default_factory=list)

    def get_transform(self, key: str) -> TransformConfig | None:
        return next((t for t in self.transforms if t.key == key), None)

    def set_transform(self, key: str, *, enabled: bool | None = None, p: float | None = None, **params: Any) -> None:
        cfg = self.get_transform(key)
        spec = AUGMENTATION_REGISTRY.get(key)
        if cfg is None:
            defaults = {ps.name: ps.default for ps in spec.params} if spec else {}
            cfg = TransformConfig(key=key, enabled=False, p=0.5, params=defaults)
            self.transforms.append(cfg)
        if enabled is not None:
            cfg.enabled = enabled
        if p is not None:
            cfg.p = max(0.0, min(1.0, float(p)))
        if params:
            cfg.params.update(params)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def save_json(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> AugmentationPipelineConfig:
        filters_raw = data.get("filters") or {}
        filters = BoxFilterConfig(
            **{k: v for k, v in filters_raw.items() if k in BoxFilterConfig.__dataclass_fields__}
        )
        transforms: list[TransformConfig] = []
        for item in data.get("transforms") or []:
            transforms.append(
                TransformConfig(
                    key=item["key"],
                    enabled=bool(item.get("enabled", False)),
                    p=float(item.get("p", 0.5)),
                    params=dict(item.get("params") or {}),
                )
            )
        target_sz = data.get("target_size")
        pad_raw = data.get("pad_color") or (114, 114, 114)
        resize_mode = data.get("resize_mode", "letterbox")
        if resize_mode not in ("letterbox", "stretch"):
            resize_mode = "letterbox"
        return cls(
            name=str(data.get("name", "custom_yolo26")),
            seed=data.get("seed", 42),
            output_suffix=str(data.get("output_suffix", "aug")),
            copies_per_image=max(1, int(data.get("copies_per_image", 1))),
            target_size=(int(target_sz[0]), int(target_sz[1])) if target_sz else None,
            resize_mode=resize_mode,  # type: ignore[arg-type]
            pad_color=(int(pad_raw[0]), int(pad_raw[1]), int(pad_raw[2])),
            keep_originals=bool(data.get("keep_originals", True)),
            shuffle_order=bool(data.get("shuffle_order", True)),
            filters=filters,
            transforms=transforms,
        )

    @classmethod
    def load_json(cls, path: str | Path) -> AugmentationPipelineConfig:
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


AUGMENTATION_REGISTRY: dict[str, TransformSpec] = {
    "hflip": TransformSpec(
        key="hflip", label="Horizontal Flip", category="geometric",
        description="Mirror image and flip cx -> 1 - cx.",
        supports_polygons=True,
    ),
    "vflip": TransformSpec(
        key="vflip", label="Vertical Flip", category="geometric",
        description="Flip vertically and map cy -> 1 - cy.",
        supports_polygons=True,
    ),
    "rot90": TransformSpec(
        key="rot90", label="Rotate 90° Steps", category="geometric",
        description="Rotate image and boxes by k * 90 degrees.",
        params=[ParamSpec("k", "choice", 1, "90-degree steps", choices=["1", "2", "3"])],
    ),
    "affine": TransformSpec(
        key="affine", label="Affine (Scale / Shift / Rotate / Shear)", category="geometric",
        description="Combined scale, translation, rotation, and shear with box transform. Choose 'none' fill to keep the original background outside the warped area.",
        params=[
            ParamSpec("scale_min", "float", 0.8, "Min scale", 0.1, 2.0, 0.05),
            ParamSpec("scale_max", "float", 1.2, "Max scale", 0.2, 3.0, 0.05),
            ParamSpec("translate_x", "float", 0.1, "Max horizontal shift fraction", 0.0, 0.5, 0.02),
            ParamSpec("translate_y", "float", 0.1, "Max vertical shift fraction", 0.0, 0.5, 0.02),
            ParamSpec("degrees", "float", 15.0, "Max rotation degrees (+/-)", 0.0, 180.0, 1.0),
            ParamSpec("shear_deg", "float", 5.0, "Max shear degrees (+/-)", 0.0, 45.0, 1.0),
            ParamSpec(
                "fill_color", "choice", "gray", "Border fill (none = preserve background)",
                choices=["gray", "black", "white", "none"],
            ),
        ],
    ),
    "perspective": TransformSpec(
        key="perspective", label="Perspective Warp", category="geometric",
        description="Projective 4-corner warp with bounding-box envelope recalculation.",
        params=[ParamSpec("distortion", "float", 0.08, "Corner warp strength", 0.0, 0.35, 0.01)],
    ),
    "safe_crop": TransformSpec(
        key="safe_crop", label="Random Crop (Box-Aware)", category="geometric",
        description="Crop a sub-region and re-normalize boxes.",
        params=[
            ParamSpec("scale_min", "float", 0.65, "Min crop area fraction", 0.2, 1.0, 0.05),
            ParamSpec("scale_max", "float", 1.0, "Max crop area fraction", 0.3, 1.0, 0.05),
        ],
    ),
    "hsv": TransformSpec(
        key="hsv", label="HSV Jitter", category="photometric",
        description="YOLO-style Hue, Saturation, and Value adjustments.",
        supports_polygons=True,
        params=[
            ParamSpec("hue_shift", "float", 0.015, "Hue delta (+/-)", 0.0, 0.5, 0.005),
            ParamSpec("sat_gain", "float", 0.5, "Saturation gain (+/-)", 0.0, 1.0, 0.05),
            ParamSpec("val_gain", "float", 0.4, "Value/brightness gain (+/-)", 0.0, 1.0, 0.05),
        ],
    ),
    "brightness_contrast": TransformSpec(
        key="brightness_contrast", label="Brightness & Contrast", category="photometric",
        description="Adjust exposure and contrast factors.",
        supports_polygons=True,
        params=[
            ParamSpec("brightness_limit", "float", 0.25, "Brightness delta", 0.0, 0.9, 0.05),
            ParamSpec("contrast_limit", "float", 0.25, "Contrast delta", 0.0, 0.9, 0.05),
        ],
    ),
    "gamma": TransformSpec(
        key="gamma", label="Gamma Correction", category="photometric",
        description="Non-linear tonal curve adjustment.",
        supports_polygons=True,
        params=[
            ParamSpec("gamma_min", "float", 0.7, "Min gamma", 0.2, 2.5, 0.05),
            ParamSpec("gamma_max", "float", 1.4, "Max gamma", 0.3, 3.0, 0.05),
        ],
    ),
    "color_temp": TransformSpec(
        key="color_temp", label="Color Temperature", category="photometric",
        description="Shift warm/cool white balance via R/B channel scaling.",
        supports_polygons=True,
        params=[ParamSpec("kelvin_shift", "float", 0.15, "Warm/cool intensity", 0.0, 0.6, 0.02)],
    ),
    "grayscale": TransformSpec(
        key="grayscale", label="Grayscale (3-Ch)", category="photometric",
        description="Convert to luminance while preserving 3 channels.",
        supports_polygons=True,
    ),
    "posterize": TransformSpec(
        key="posterize", label="Posterize", category="photometric",
        description="Reduce bit depth per channel.",
        supports_polygons=True,
        params=[ParamSpec("bits", "int", 5, "Bits per channel (1-8)", 1, 8, 1)],
    ),
    "solarize": TransformSpec(
        key="solarize", label="Solarize", category="photometric",
        description="Invert pixels above threshold.",
        supports_polygons=True,
        params=[ParamSpec("threshold", "int", 192, "Threshold (0-255)", 0, 255, 4)],
    ),
    "gaussian_blur": TransformSpec(
        key="gaussian_blur", label="Gaussian Blur", category="blur_noise",
        description="Soft defocus blur.",
        supports_polygons=True,
        params=[
            ParamSpec("radius_min", "float", 0.5, "Min radius", 0.1, 5.0, 0.1),
            ParamSpec("radius_max", "float", 2.2, "Max radius", 0.2, 10.0, 0.1),
        ],
    ),
    "motion_blur": TransformSpec(
        key="motion_blur", label="Motion Blur", category="blur_noise",
        description="Directional camera/object motion streak.",
        supports_polygons=True,
        params=[
            ParamSpec("kernel_size", "int", 9, "Kernel length (odd)", 3, 31, 2),
            ParamSpec("angle_deg", "float", 0.0, "Streak angle (0=random if <0)", -1.0, 180.0, 5.0),
        ],
    ),
    "gaussian_noise": TransformSpec(
        key="gaussian_noise", label="Gaussian Noise", category="blur_noise",
        description="Additive sensor grain.",
        supports_polygons=True,
        params=[
            ParamSpec("std_min", "float", 5.0, "Min noise std (0-255)", 0.0, 40.0, 1.0),
            ParamSpec("std_max", "float", 22.0, "Max noise std (0-255)", 1.0, 80.0, 1.0),
        ],
    ),
    "jpeg_compression": TransformSpec(
        key="jpeg_compression", label="JPEG Compression", category="blur_noise",
        description="Simulate lossy codec artifacts.",
        supports_polygons=True,
        params=[
            ParamSpec("quality_min", "int", 40, "Min JPEG quality", 10, 95, 5),
            ParamSpec("quality_max", "int", 85, "Max JPEG quality", 20, 100, 5),
        ],
    ),
    "cutout": TransformSpec(
        key="cutout", label="Coarse Dropout / Cutout", category="occlusion",
        description="Mask rectangular patches to teach occlusion robustness.",
        supports_polygons=True,
        params=[
            ParamSpec("holes", "int", 4, "Number of patches", 1, 32, 1),
            ParamSpec("max_frac", "float", 0.14, "Max patch width/height fraction", 0.02, 0.5, 0.02),
            ParamSpec("fill_mode", "choice", "gray", "Patch fill", choices=["gray", "black", "random"]),
        ],
    ),
    "mosaic": TransformSpec(
        key="mosaic", label="Mosaic (2x2 / 3x3 Grid)", category="multi_image",
        description="Stitch 4 or 9 images into one frame with remapped YOLO boxes.",
        params=[
            ParamSpec("grid_size", "choice", "2x2", "Mosaic grid size", choices=["2x2", "3x3"]),
            ParamSpec("center_jitter", "float", 0.25, "Center shift fraction", 0.0, 0.45, 0.05),
        ],
    ),
    "mixup": TransformSpec(
        key="mixup", label="MixUp Blend", category="multi_image",
        description="Alpha-blend two images and merge their bounding boxes.",
        params=[ParamSpec("alpha", "float", 0.35, "Blend weight for donor image", 0.05, 0.7, 0.05)],
    ),
}


def get_preset_config(preset: str) -> AugmentationPipelineConfig:
    cfg = AugmentationPipelineConfig(name=preset)
    if preset == "outdoor_driving":
        cfg.set_transform("hflip", enabled=True, p=0.5)
        cfg.set_transform("hsv", enabled=True, p=0.7, hue_shift=0.02, sat_gain=0.4, val_gain=0.35)
        cfg.set_transform("brightness_contrast", enabled=True, p=0.5, brightness_limit=0.2, contrast_limit=0.2)
        cfg.set_transform("motion_blur", enabled=True, p=0.25, kernel_size=9, angle_deg=-1.0)
        cfg.set_transform("jpeg_compression", enabled=True, p=0.35, quality_min=50, quality_max=90)
    elif preset == "low_light_cctv":
        cfg.set_transform("hflip", enabled=True, p=0.5)
        cfg.set_transform("gamma", enabled=True, p=0.7, gamma_min=0.55, gamma_max=1.6)
        cfg.set_transform("gaussian_noise", enabled=True, p=0.6, std_min=10.0, std_max=32.0)
        cfg.set_transform("gaussian_blur", enabled=True, p=0.35, radius_min=0.5, radius_max=2.0)
        cfg.set_transform("cutout", enabled=True, p=0.3, holes=5, max_frac=0.12, fill_mode="black")
    elif preset == "aerial_drone":
        cfg.set_transform("hflip", enabled=True, p=0.5)
        cfg.set_transform("vflip", enabled=True, p=0.5)
        cfg.set_transform("rot90", enabled=True, p=0.5, k="1")
        cfg.set_transform("affine", enabled=True, p=0.6, scale_min=0.75, scale_max=1.35, degrees=35.0, shear_deg=8.0)
        cfg.set_transform("mosaic", enabled=True, p=0.4, center_jitter=0.25)
    elif preset == "heavy_occlusion":
        cfg.set_transform("hflip", enabled=True, p=0.5)
        cfg.set_transform("cutout", enabled=True, p=0.8, holes=8, max_frac=0.18, fill_mode="random")
        cfg.set_transform("safe_crop", enabled=True, p=0.5, scale_min=0.6, scale_max=0.95)
        cfg.set_transform("mixup", enabled=True, p=0.3, alpha=0.3)
    return cfg


def _bbox_to_xyxy(lbl: LabelLine) -> tuple[float, float, float, float]:
    cx, cy, w, h = lbl.coords[:4]
    return cx - w / 2.0, cy - h / 2.0, cx + w / 2.0, cy + h / 2.0


def _xyxy_to_label(cls_id: int, x1: float, y1: float, x2: float, y2: float) -> LabelLine:
    w = max(0.0, x2 - x1)
    h = max(0.0, y2 - y1)
    cx = (x1 + x2) / 2.0
    cy = (y1 + y2) / 2.0
    return LabelLine(class_id=cls_id, coords=[cx, cy, w, h])


def _filter_boxes(
    labels: list[LabelLine],
    img_w: int,
    img_h: int,
    filters: BoxFilterConfig,
    orig_areas: dict[int, float] | None = None,
) -> list[LabelLine]:
    kept: list[LabelLine] = []
    for idx, lbl in enumerate(labels):
        if len(lbl.coords) != 4:
            kept.append(lbl)
            continue
        x1, y1, x2, y2 = _bbox_to_xyxy(lbl)
        cx1 = max(0.0, min(1.0, x1))
        cy1 = max(0.0, min(1.0, y1))
        cx2 = max(0.0, min(1.0, x2))
        cy2 = max(0.0, min(1.0, y2))
        nw = cx2 - cx1
        nh = cy2 - cy1
        if nw <= 0.0 or nh <= 0.0:
            continue
        area = nw * nh
        if area < filters.min_area_norm:
            continue
        if nw * img_w < filters.min_width_px or nh * img_h < filters.min_height_px:
            continue
        ratio = max(nw / nh, nh / nw)
        if ratio > filters.max_aspect_ratio:
            continue
        if orig_areas and idx in orig_areas and orig_areas[idx] > 1e-9:
            vis = area / orig_areas[idx]
            if vis < filters.min_visibility:
                continue
        kept.append(_xyxy_to_label(lbl.class_id, cx1, cy1, cx2, cy2))
    return kept


def _mosaic_grid_size(params: dict[str, Any]) -> int:
    """Read the configurable mosaic grid (2x2 by default, 3x3 supported)."""
    return 3 if str(params.get("grid_size", "2x2")).strip().startswith("3") else 2


def _fill_rgb(mode: str, rng: random.Random) -> tuple[int, int, int]:
    if mode == "black" or mode == "none":
        return (0, 0, 0)
    if mode == "white":
        return (255, 255, 255)
    if mode == "random":
        return (rng.randint(0, 255), rng.randint(0, 255), rng.randint(0, 255))
    return (114, 114, 114)


def _apply_hsv(img: Image.Image, hue_shift: float, sat_gain: float, val_gain: float, rng: random.Random) -> Image.Image:
    arr = np.asarray(img.convert("HSV"), dtype=np.float32).copy()
    dh = rng.uniform(-hue_shift, hue_shift) * 255.0
    ds = 1.0 + rng.uniform(-sat_gain, sat_gain)
    dv = 1.0 + rng.uniform(-val_gain, val_gain)
    arr[:, :, 0] = (arr[:, :, 0] + dh) % 256.0
    arr[:, :, 1] = np.clip(arr[:, :, 1] * ds, 0.0, 255.0)
    arr[:, :, 2] = np.clip(arr[:, :, 2] * dv, 0.0, 255.0)
    return Image.fromarray(arr.astype(np.uint8), mode="HSV").convert("RGB")


def _apply_affine_boxes(
    labels: list[LabelLine],
    img_w: int,
    img_h: int,
    scale: float,
    dx_px: float,
    dy_px: float,
    angle_deg: float,
    shear_deg: float,
) -> list[LabelLine]:
    cx0, cy0 = img_w / 2.0, img_h / 2.0
    rad = math.radians(angle_deg)
    shear_rad = math.radians(shear_deg)
    cos_a, sin_a = math.cos(rad), math.sin(rad)

    out: list[LabelLine] = []
    for lbl in labels:
        if len(lbl.coords) != 4:
            out.append(lbl)
            continue
        x1, y1, x2, y2 = _bbox_to_xyxy(lbl)
        corners = [
            (x1 * img_w, y1 * img_h),
            (x2 * img_w, y1 * img_h),
            (x2 * img_w, y2 * img_h),
            (x1 * img_w, y2 * img_h),
        ]
        mapped: list[tuple[float, float]] = []
        for px, py in corners:
            sx = (px - cx0) * scale
            sy = (py - cy0) * scale
            sx = sx + math.tan(shear_rad) * sy
            rx = cos_a * sx - sin_a * sy + cx0 + dx_px
            ry = sin_a * sx + cos_a * sy + cy0 + dy_px
            mapped.append((rx / img_w, ry / img_h))
        xs = [p[0] for p in mapped]
        ys = [p[1] for p in mapped]
        out.append(_xyxy_to_label(lbl.class_id, min(xs), min(ys), max(xs), max(ys)))
    return out


def apply_single_sample_augmentation(
    image: Image.Image,
    labels: list[LabelLine],
    config: AugmentationPipelineConfig,
    *,
    rng: random.Random,
    donors: list[tuple[Image.Image, list[LabelLine]]] | None = None,
) -> tuple[Image.Image, list[LabelLine]]:
    """Apply configured single-image and optional multi-image YOLO26 augmentations.

    Callers pass images already loaded upright (see ``open_rgb_upright``); the
    ``w, h`` below are therefore the post-EXIF-transpose dimensions and every
    geometric transform stays aligned with the normalized label coordinates.
    Saved outputs are re-encoded without the stale EXIF Orientation tag.
    """
    img = image.convert("RGB")
    cur_labels = [
        LabelLine(lbl.class_id, list(lbl.coords))
        for lbl in labels
        if lbl.class_id != NO_LABEL_ID
    ]

    has_polygons = any(len(lbl.coords) >= 6 for lbl in cur_labels)
    if has_polygons and config.filters.skip_polygon_samples:
        return img, cur_labels

    for cfg in config.transforms:
        if not cfg.enabled or rng.random() > cfg.p:
            continue
        w, h = img.size
        p = cfg.params
        orig_areas = {
            i: max(0.0, lbl.coords[2]) * max(0.0, lbl.coords[3])
            for i, lbl in enumerate(cur_labels)
            if len(lbl.coords) == 4
        }

        if cfg.key == "hflip":
            img = ImageOps.mirror(img)
            cur_labels = [
                LabelLine(lbl.class_id, [1.0 - lbl.coords[0], lbl.coords[1], lbl.coords[2], lbl.coords[3]])
                if len(lbl.coords) == 4 else lbl
                for lbl in cur_labels
            ]
        elif cfg.key == "vflip":
            img = ImageOps.flip(img)
            cur_labels = [
                LabelLine(lbl.class_id, [lbl.coords[0], 1.0 - lbl.coords[1], lbl.coords[2], lbl.coords[3]])
                if len(lbl.coords) == 4 else lbl
                for lbl in cur_labels
            ]
        elif cfg.key == "rot90":
            k = int(p.get("k", 1)) % 4
            if k:
                img = img.rotate(-90 * k, expand=True)
                new_lbls: list[LabelLine] = []
                for lbl in cur_labels:
                    if len(lbl.coords) != 4:
                        new_lbls.append(lbl)
                        continue
                    cx, cy, bw, bh = lbl.coords
                    for _ in range(k):
                        cx, cy, bw, bh = 1.0 - cy, cx, bh, bw
                    new_lbls.append(LabelLine(lbl.class_id, [cx, cy, bw, bh]))
                cur_labels = new_lbls
        elif cfg.key == "affine":
            scale = rng.uniform(float(p.get("scale_min", 0.8)), float(p.get("scale_max", 1.2)))
            dx = rng.uniform(-1.0, 1.0) * float(p.get("translate_x", 0.1)) * w
            dy = rng.uniform(-1.0, 1.0) * float(p.get("translate_y", 0.1)) * h
            deg = rng.uniform(-1.0, 1.0) * float(p.get("degrees", 15.0))
            shear = rng.uniform(-1.0, 1.0) * float(p.get("shear_deg", 5.0))
            fill_mode = str(p.get("fill_color", "gray"))
            preserve_bg = fill_mode in {"none", "preserve"}
            fill = _fill_rgb(fill_mode, rng)
            coeffs = (1.0 / scale, 0.0, -dx, 0.0, 1.0 / scale, -dy)
            warped = img.transform(
                (w, h),
                Image.Transform.AFFINE,
                coeffs,
                resample=Image.Resampling.BILINEAR,
                fillcolor=fill,
            )
            # A valid-pixel mask lets "none" leave the untouched background in
            # place instead of painting undefined pixels with a flat colour.
            valid = None
            if preserve_bg:
                valid = Image.new("L", (w, h), 255).transform(
                    (w, h), Image.Transform.AFFINE, coeffs, fillcolor=0
                )
            if deg or shear:
                warped = warped.rotate(deg, resample=Image.Resampling.BILINEAR, fillcolor=fill)
                if valid is not None:
                    valid = valid.rotate(deg, resample=Image.Resampling.NEAREST, fillcolor=0)
            img = Image.composite(warped, img, valid) if valid is not None else warped
            cur_labels = _apply_affine_boxes(cur_labels, w, h, scale, dx, dy, deg, shear)
            cur_labels = _filter_boxes(cur_labels, w, h, config.filters, orig_areas)
        elif cfg.key == "perspective":
            dist = float(p.get("distortion", 0.08))
            dx = dist * w
            dy = dist * h
            coeffs = [
                (0, 0), (w, 0), (w, h), (0, h),
            ]
            src_quad = [
                (rng.uniform(0, dx), rng.uniform(0, dy)),
                (w - rng.uniform(0, dx), rng.uniform(0, dy)),
                (w - rng.uniform(0, dx), h - rng.uniform(0, dy)),
                (rng.uniform(0, dx), h - rng.uniform(0, dy)),
            ]
            img = img.transform((w, h), Image.Transform.PERSPECTIVE, _find_perspective_coeffs(coeffs, src_quad), Image.Resampling.BILINEAR)
            cur_labels = _filter_boxes(cur_labels, w, h, config.filters, orig_areas)
        elif cfg.key == "safe_crop":
            frac = rng.uniform(float(p.get("scale_min", 0.65)), float(p.get("scale_max", 1.0)))
            cw = max(16, int(w * math.sqrt(frac)))
            ch = max(16, int(h * math.sqrt(frac)))
            x0 = rng.randint(0, max(0, w - cw))
            y0 = rng.randint(0, max(0, h - ch))
            img = img.crop((x0, y0, x0 + cw, y0 + ch)).resize((w, h), Image.Resampling.BILINEAR)
            remapped: list[LabelLine] = []
            for lbl in cur_labels:
                if len(lbl.coords) != 4:
                    remapped.append(lbl)
                    continue
                bx1, by1, bx2, by2 = _bbox_to_xyxy(lbl)
                px1 = (bx1 * w - x0) / cw
                py1 = (by1 * h - y0) / ch
                px2 = (bx2 * w - x0) / cw
                py2 = (by2 * h - y0) / ch
                remapped.append(_xyxy_to_label(lbl.class_id, px1, py1, px2, py2))
            cur_labels = _filter_boxes(remapped, w, h, config.filters, orig_areas)
        elif cfg.key == "hsv":
            img = _apply_hsv(img, float(p.get("hue_shift", 0.015)), float(p.get("sat_gain", 0.5)), float(p.get("val_gain", 0.4)), rng)
        elif cfg.key == "brightness_contrast":
            b = 1.0 + rng.uniform(-1.0, 1.0) * float(p.get("brightness_limit", 0.25))
            c = 1.0 + rng.uniform(-1.0, 1.0) * float(p.get("contrast_limit", 0.25))
            img = ImageEnhance.Brightness(img).enhance(max(0.05, b))
            img = ImageEnhance.Contrast(img).enhance(max(0.05, c))
        elif cfg.key == "gamma":
            g = rng.uniform(float(p.get("gamma_min", 0.7)), float(p.get("gamma_max", 1.4)))
            lut = [min(255, int(((i / 255.0) ** (1.0 / max(0.05, g))) * 255.0 + 0.5)) for i in range(256)]
            img = Image.fromarray(np.asarray(img)[..., :3], "RGB").point(lut * 3)
        elif cfg.key == "color_temp":
            shift = rng.uniform(-1.0, 1.0) * float(p.get("kelvin_shift", 0.15))
            arr = np.asarray(img, dtype=np.float32).copy()
            arr[:, :, 0] = np.clip(arr[:, :, 0] * (1.0 + shift), 0, 255)
            arr[:, :, 2] = np.clip(arr[:, :, 2] * (1.0 - shift), 0, 255)
            img = Image.fromarray(arr.astype(np.uint8), "RGB")
        elif cfg.key == "grayscale":
            img = ImageOps.grayscale(img).convert("RGB")
        elif cfg.key == "posterize":
            bits = max(1, min(8, int(p.get("bits", 5))))
            img = ImageOps.posterize(img, bits)
        elif cfg.key == "solarize":
            thresh = max(0, min(255, int(p.get("threshold", 192))))
            img = ImageOps.solarize(img, thresh)
        elif cfg.key == "gaussian_blur":
            rad = rng.uniform(float(p.get("radius_min", 0.5)), float(p.get("radius_max", 2.2)))
            img = img.filter(ImageFilter.GaussianBlur(radius=rad))
        elif cfg.key == "motion_blur":
            ksize = max(3, int(p.get("kernel_size", 9)) | 1)
            angle = float(p.get("angle_deg", -1.0))
            if angle < 0:
                angle = rng.uniform(0.0, 180.0)
            kernel = np.zeros((ksize, ksize), dtype=np.float32)
            kernel[ksize // 2, :] = 1.0
            k_img = Image.fromarray((kernel * 255).astype(np.uint8)).rotate(angle, resample=Image.Resampling.BILINEAR)
            k_arr = np.asarray(k_img, dtype=np.float32)
            if k_arr.sum() > 0:
                k_arr /= k_arr.sum()
            arr = np.asarray(img, dtype=np.float32)
            pad = ksize // 2
            padded = np.pad(arr, ((pad, pad), (pad, pad), (0, 0)), mode="edge")
            out_arr = np.zeros_like(arr)
            for y in range(h):
                for x in range(w):
                    patch = padded[y : y + ksize, x : x + ksize, :]
                    out_arr[y, x] = (patch * k_arr[..., None]).sum(axis=(0, 1))
            img = Image.fromarray(np.clip(out_arr, 0, 255).astype(np.uint8), "RGB")
        elif cfg.key == "gaussian_noise":
            std = rng.uniform(float(p.get("std_min", 5.0)), float(p.get("std_max", 22.0)))
            arr = np.asarray(img, dtype=np.float32)
            noise = np.random.default_rng(rng.randint(0, 2**31 - 1)).normal(0.0, std, arr.shape)
            img = Image.fromarray(np.clip(arr + noise, 0, 255).astype(np.uint8), "RGB")
        elif cfg.key == "jpeg_compression":
            q = rng.randint(int(p.get("quality_min", 40)), int(p.get("quality_max", 85)))
            import io
            buf = io.BytesIO()
            img.save(buf, format="JPEG", quality=q)
            buf.seek(0)
            img = ImageOps.exif_transpose(Image.open(buf)).convert("RGB")
        elif cfg.key == "cutout":
            holes = max(1, int(p.get("holes", 4)))
            max_frac = float(p.get("max_frac", 0.14))
            fill_mode = str(p.get("fill_mode", "gray"))
            arr = np.asarray(img, dtype=np.uint8).copy()
            for _ in range(holes):
                pw = max(2, int(w * rng.uniform(0.02, max_frac)))
                ph = max(2, int(h * rng.uniform(0.02, max_frac)))
                x0 = rng.randint(0, max(0, w - pw))
                y0 = rng.randint(0, max(0, h - ph))
                if fill_mode == "random":
                    arr[y0 : y0 + ph, x0 : x0 + pw] = np.random.default_rng(rng.randint(0, 2**31 - 1)).integers(
                        0, 256, size=(ph, pw, 3), dtype=np.uint8
                    )
                else:
                    arr[y0 : y0 + ph, x0 : x0 + pw] = _fill_rgb(fill_mode, rng)
            img = Image.fromarray(arr, "RGB")
        elif cfg.key == "mosaic" and donors and len(donors) >= _mosaic_grid_size(p) ** 2 - 1:
            grid = _mosaic_grid_size(p)
            tiles = [(img, cur_labels)] + donors[: grid * grid - 1]
            jitter = float(p.get("center_jitter", 0.25))
            canvas = Image.new("RGB", (w, h), (114, 114, 114))
            merged: list[LabelLine] = []

            def _cuts(length: int) -> list[int]:
                cuts = [0]
                cell = length / max(1, grid)
                for i in range(1, grid):
                    cut = int(length * i / grid + rng.uniform(-jitter, jitter) * cell)
                    lower = cuts[-1] + 1
                    upper = max(lower, length - (grid - i))
                    cuts.append(min(upper, max(lower, cut)))
                cuts.append(length)
                return cuts

            xs, ys = _cuts(w), _cuts(h)
            tile_iter = iter(tiles)
            for row in range(grid):
                for col in range(grid):
                    t_img, t_lbls = next(tile_iter)
                    qx1, qx2 = xs[col], xs[col + 1]
                    qy1, qy2 = ys[row], ys[row + 1]
                    qw, qh = max(1, qx2 - qx1), max(1, qy2 - qy1)
                    resized_t = t_img.resize((qw, qh), Image.Resampling.BILINEAR)
                    canvas.paste(resized_t, (qx1, qy1))
                    for lbl in t_lbls:
                        if len(lbl.coords) != 4:
                            continue
                        bx1, by1, bx2, by2 = _bbox_to_xyxy(lbl)
                        mx1 = (qx1 + bx1 * qw) / w
                        my1 = (qy1 + by1 * qh) / h
                        mx2 = (qx1 + bx2 * qw) / w
                        my2 = (qy1 + by2 * qh) / h
                        merged.append(_xyxy_to_label(lbl.class_id, mx1, my1, mx2, my2))
            img = canvas
            cur_labels = _filter_boxes(merged, w, h, config.filters)
        elif cfg.key == "mixup" and donors:
            alpha = float(p.get("alpha", 0.35))
            d_img, d_lbls = donors[0]
            d_resized = d_img.resize((w, h), Image.Resampling.BILINEAR)
            img = Image.blend(img, d_resized, alpha=alpha)
            cur_labels = cur_labels + [lbl for lbl in d_lbls if len(lbl.coords) == 4]

    if config.target_size:
        tw, th = config.target_size
        mode = getattr(config, "resize_mode", "letterbox")
        pad_color = tuple(getattr(config, "pad_color", (114, 114, 114)))
        if mode == "letterbox":
            img, cur_labels = letterbox_image_and_labels(
                img,
                cur_labels,
                (tw, th),
                pad_color=pad_color,  # type: ignore[arg-type]
            )
        else:
            img = img.resize((tw, th), Image.Resampling.BILINEAR)
        cur_labels = _filter_boxes(cur_labels, tw, th, config.filters)

    return img, cur_labels


def _find_perspective_coeffs(
    dst_pts: list[tuple[float, float]],
    src_pts: list[tuple[float, float]],
) -> list[float]:
    matrix: list[list[float]] = []
    for p1, p2 in zip(dst_pts, src_pts):
        matrix.append([p1[0], p1[1], 1, 0, 0, 0, -p2[0] * p1[0], -p2[0] * p1[1]])
        matrix.append([0, 0, 0, p1[0], p1[1], 1, -p2[1] * p1[0], -p2[1] * p1[1]])
    a = np.matrix(matrix, dtype=float)
    b = np.array(src_pts).reshape(8)
    res = np.dot(np.linalg.inv(a.T * a) * a.T, b)
    return np.array(res).reshape(8).tolist()


def augment_dataset(
    source: DatasetInfo,
    output_parent_dir: str | Path,
    output_name: str,
    config: AugmentationPipelineConfig,
    *,
    splits: tuple[SplitName, ...] = ("train",),
    progress: ProgressCallback | None = None,
) -> DatasetInfo:
    """Create a new YOLO26 dataset with augmented copies (and optional originals)."""
    layout = dataset_layout(source)
    split_paths = _split_yaml_paths(layout)
    out_root = Path(output_parent_dir).resolve() / output_name
    for split in SPLITS:
        img_dir = out_root / split_paths[split]
        parts = list(img_dir.relative_to(out_root).parts)
        parts[parts.index("images")] = "labels"
        (out_root / Path(*parts)).mkdir(parents=True, exist_ok=True)
        img_dir.mkdir(parents=True, exist_ok=True)

    yaml_path = out_root / "data.yaml"
    yaml.safe_dump(
        {
            "train": split_paths["train"],
            "val": split_paths["val"],
            "test": split_paths["test"],
            "names": {int(k): str(v) for k, v in sorted(source.names.items())},
        },
        yaml_path.open("w", encoding="utf-8"),
        sort_keys=False,
    )

    rng = random.Random(config.seed)
    all_split_images = {s: iter_split_images(source.split_images[s]) for s in SPLITS}
    if config.shuffle_order:
        for images in all_split_images.values():
            rng.shuffle(images)

    total_work = sum(len(all_split_images[s]) for s in SPLITS)
    done = 0

    for split in SPLITS:
        imgs = all_split_images[split]
        should_aug = split in splits
        lbl_parts = list(Path(split_paths[split]).parts)
        lbl_parts[lbl_parts.index("images")] = "labels"
        out_lbl_dir = out_root / Path(*lbl_parts)
        out_img_dir = out_root / split_paths[split]

        for img_path in imgs:
            done += 1
            lbl_path = label_path_for_image(source, split, img_path)
            labels = parse_label_file(lbl_path)

            if config.keep_originals or not should_aug:
                dst_img = out_img_dir / img_path.name
                dst_lbl = out_lbl_dir / f"{img_path.stem}.txt"
                if config.target_size:
                    orig_img = open_rgb_upright(img_path)
                    tw, th = config.target_size
                    if config.resize_mode == "letterbox":
                        orig_img, orig_labels = letterbox_image_and_labels(
                            orig_img, labels, (tw, th), pad_color=config.pad_color
                        )
                    else:
                        orig_img = orig_img.resize((tw, th), Image.Resampling.BILINEAR)
                        orig_labels = labels
                    orig_img.save(dst_img)
                    write_label_file(dst_lbl, orig_labels)
                else:
                    # Untouched original: copy bytes as-is so its EXIF Orientation
                    # still matches the original pixels. Only re-encoded/resized
                    # images go through open_rgb_upright() (no stale orientation).
                    shutil.copy2(img_path, dst_img)
                    if lbl_path.exists():
                        shutil.copy2(lbl_path, dst_lbl)

            if should_aug:
                base_img = open_rgb_upright(img_path)
                for copy_idx in range(config.copies_per_image):
                    donors: list[tuple[Image.Image, list[LabelLine]]] = []
                    if imgs:
                        for _ in range(8):  # enough donors for a 3x3 mosaic
                            d_path = rng.choice(imgs)
                            d_lbl_path = label_path_for_image(source, split, d_path)
                            donors.append((open_rgb_upright(d_path), parse_label_file(d_lbl_path)))

                    aug_img, aug_labels = apply_single_sample_augmentation(
                        base_img, labels, config, rng=rng, donors=donors
                    )
                    if not aug_labels and config.filters.drop_empty_images:
                        continue
                    stem = f"{img_path.stem}_{config.output_suffix}{copy_idx}"
                    dst_aug_img = out_img_dir / f"{stem}{img_path.suffix}"
                    dst_aug_lbl = out_lbl_dir / f"{stem}.txt"
                    aug_img.save(dst_aug_img)
                    write_label_file(dst_aug_lbl, aug_labels)

            if progress:
                progress(done, max(1, total_work), f"Augmenting {split}/{img_path.name}")

    copy_credit_files(source.root, out_root, source_name=source.name)
    return load_dataset(yaml_path)


def to_albumentations(config: AugmentationPipelineConfig) -> list[Any]:
    """Export enabled photometric/spatial transforms as an Albumentations list for YOLO26."""
    import albumentations as A  # type: ignore[import-not-found]

    out: list[Any] = []
    for cfg in config.transforms:
        if not cfg.enabled:
            continue
        p = cfg.params
        if cfg.key == "hflip":
            out.append(A.HorizontalFlip(p=cfg.p))
        elif cfg.key == "vflip":
            out.append(A.VerticalFlip(p=cfg.p))
        elif cfg.key == "brightness_contrast":
            out.append(
                A.RandomBrightnessContrast(
                    brightness_limit=float(p.get("brightness_limit", 0.25)),
                    contrast_limit=float(p.get("contrast_limit", 0.25)),
                    p=cfg.p,
                )
            )
        elif cfg.key == "gaussian_blur":
            out.append(A.Blur(blur_limit=(3, 7), p=cfg.p))
        elif cfg.key == "gaussian_noise":
            std_min = float(p.get("std_min", 5.0)) / 255.0
            std_max = float(p.get("std_max", 22.0)) / 255.0
            out.append(A.GaussNoise(std_range=(std_min, std_max), p=cfg.p))
        elif cfg.key == "grayscale":
            out.append(A.ToGray(p=cfg.p))
    return out

def letterbox_image_and_labels(
    img: Image.Image,
    labels: list[LabelLine],
    target_size: tuple[int, int],
    *,
    pad_color: tuple[int, int, int] = (114, 114, 114),
) -> tuple[Image.Image, list[LabelLine]]:
    """Resize preserving aspect ratio and pad to target_size (width, height)."""
    tw, th = target_size
    sw, sh = img.size
    if sw <= 0 or sh <= 0:
        return img, labels

    scale = min(tw / sw, th / sh)
    nw, nh = max(1, int(round(sw * scale))), max(1, int(round(sh * scale)))
    resized = img.resize((nw, nh), Image.Resampling.BILINEAR)

    canvas = Image.new("RGB", (tw, th), pad_color)
    pad_x = (tw - nw) / 2.0
    pad_y = (th - nh) / 2.0
    canvas.paste(resized, (int(round(pad_x)), int(round(pad_y))))

    scale_x = nw / tw
    scale_y = nh / th
    off_x = pad_x / tw
    off_y = pad_y / th

    out_labels: list[LabelLine] = []
    for lbl in labels:
        if len(lbl.coords) != 4:
            out_labels.append(lbl)
            continue
        cx, cy, bw, bh = lbl.coords
        out_labels.append(
            LabelLine(
                class_id=lbl.class_id,
                coords=[
                    cx * scale_x + off_x,
                    cy * scale_y + off_y,
                    bw * scale_x,
                    bh * scale_y,
                ],
            )
        )
    return canvas, out_labels

