from __future__ import annotations

"""Export & augmentation window and its per-transform settings editor."""

import tkinter as tk
from dataclasses import dataclass
from pathlib import Path
from tkinter import filedialog, messagebox
from typing import Any, Callable

import customtkinter as ctk

from yolo_manager.augmentation import (
    AUGMENTATION_REGISTRY,
    AugmentationPipelineConfig,
    BoxFilterConfig,
    TransformSpec,
    augment_dataset,
    get_preset_config,
)
from yolo_manager.discovery import SPLITS
from yolo_manager.models import DatasetInfo, SplitName

from .theme import (
    BLUE_BORDER,
    BLUE_HOVER,
    BLUE_PRIMARY,
    BLUE_SOFT,
    BLUE_SOFT_HOVER,
    SURFACE,
    TEXT_MUTED,
    tip,
)

@dataclass
class AugmentationWindowOptions:
    output_name: str | None = None
    parent_dir: Path | None = None
    splits: tuple[SplitName, ...] = ("train",)
    keep_originals: bool = True
    copies_per_image: int = 1
    output_suffix: str = "aug"
    seed: int | None = 42
    target_size: tuple[int, int] | None = None
    resize_mode: str = "letterbox"
    pad_color: tuple[int, int, int] = (114, 114, 114)
    drop_empty_images: bool = False
    skip_polygon_samples: bool = True
    shuffle_order: bool = True
    min_visibility: float = 0.25
    min_area_norm: float = 0.0005
    min_width_px: float = 4.0
    min_height_px: float = 4.0
    max_aspect_ratio: float = 25.0
    preset: str = "outdoor_driving"


class TransformSettingsDialog(ctk.CTkToplevel):
    """Editor for every ParamSpec of one transform, with reset-to-default."""

    def __init__(
        self,
        parent: tk.Misc,
        key: str,
        spec: TransformSpec,
        values: dict[str, Any],
        on_apply: Callable[[dict[str, Any]], None],
    ) -> None:
        super().__init__(parent)
        self.title(f"Settings — {spec.label}")
        self.geometry("520x540")
        self.minsize(440, 380)
        self.transient(parent)
        self.grab_set()
        self._key = key
        self._spec = spec
        self._on_apply = on_apply
        self._vars: dict[str, tk.StringVar] = {}
        self.grid_columnconfigure(0, weight=1)
        self.grid_rowconfigure(1, weight=1)

        header = ctk.CTkFrame(self, fg_color=BLUE_SOFT, corner_radius=8)
        header.grid(row=0, column=0, sticky="ew", padx=12, pady=(12, 6))
        header.grid_columnconfigure(0, weight=1)
        tip(
            ctk.CTkLabel(header, text=spec.label, font=ctk.CTkFont(size=15, weight="bold")),
            spec.description,
        ).grid(row=0, column=0, sticky="w", padx=12, pady=(8, 0))
        tip(
            ctk.CTkLabel(
                header, text=spec.description, font=ctk.CTkFont(size=11),
                text_color=TEXT_MUTED, wraplength=440, justify="left",
            ),
            spec.description,
        ).grid(row=1, column=0, sticky="w", padx=12, pady=(2, 8))

        scroll = ctk.CTkScrollableFrame(self)
        scroll.grid(row=1, column=0, sticky="nsew", padx=12, pady=4)
        scroll.grid_columnconfigure(0, weight=1)

        for i, ps in enumerate(spec.params):
            row = ctk.CTkFrame(scroll, fg_color=SURFACE, corner_radius=5, border_width=1, border_color=BLUE_BORDER)
            row.grid(row=i, column=0, sticky="ew", pady=5)
            row.grid_columnconfigure(0, weight=1)

            hint = f"{ps.name} — {ps.description} (default: {ps.default}"
            if ps.min_val is not None or ps.max_val is not None:
                hint += f", range {ps.min_val} to {ps.max_val}"
            if ps.choices:
                hint += f", choices: {', '.join(str(c) for c in ps.choices)}"
            hint += ")"
            tip(
                ctk.CTkLabel(
                    row, text=hint, font=ctk.CTkFont(size=11), text_color=TEXT_MUTED,
                    wraplength=360, justify="left",
                ),
                hint,
            ).grid(row=0, column=0, sticky="w", padx=8, pady=(6, 0))

            var = tk.StringVar(value=self._as_text(values.get(ps.name, ps.default)))
            self._vars[ps.name] = var
            if ps.kind == "choice":
                widget = ctk.CTkComboBox(
                    row, variable=var, values=[str(c) for c in (ps.choices or [])], width=170
                )
            else:
                widget = ctk.CTkEntry(row, textvariable=var, width=170)
            tip(widget, hint).grid(row=1, column=0, sticky="w", padx=8, pady=(3, 6))
            tip(
                ctk.CTkButton(
                    row, text="Reset", width=58, height=26,
                    fg_color=BLUE_SOFT, hover_color=BLUE_SOFT_HOVER,
                    command=lambda ps=ps, var=var: var.set(self._as_text(ps.default)),
                ),
                f"Reset {ps.name} to its default value ({ps.default}).",
            ).grid(row=1, column=1, sticky="w", padx=(10, 8), pady=(3, 6))

        footer = ctk.CTkFrame(self, fg_color="transparent")
        footer.grid(row=2, column=0, sticky="ew", padx=12, pady=(4, 12))
        tip(
            ctk.CTkButton(
                footer, text="Reset All", width=96, fg_color=BLUE_SOFT,
                hover_color=BLUE_SOFT_HOVER, command=self._reset_all,
            ),
            "Restore every parameter of this transform to its default.",
        ).pack(side="left")
        tip(
            ctk.CTkButton(footer, text="Cancel", width=84, fg_color="#374151", command=self.destroy),
            "Close without applying changes.",
        ).pack(side="right", padx=4)
        tip(
            ctk.CTkButton(
                footer, text="Apply", width=96, fg_color=BLUE_PRIMARY,
                hover_color=BLUE_HOVER, command=self._apply,
            ),
            "Apply these parameters to the transform.",
        ).pack(side="right", padx=4)

    @staticmethod
    def _as_text(value: Any) -> str:
        if isinstance(value, (tuple, list)):
            return ",".join(str(v) for v in value)
        return str(value)

    def _reset_all(self) -> None:
        for ps in self._spec.params:
            self._vars[ps.name].set(self._as_text(ps.default))

    def _apply(self) -> None:
        values: dict[str, Any] = {}
        for ps in self._spec.params:
            raw = self._vars[ps.name].get().strip()
            try:
                if ps.kind == "choice":
                    value: Any = raw
                elif ps.kind == "bool":
                    value = raw.strip().lower() in ("1", "true", "yes", "on")
                elif ps.kind == "int":
                    value = int(float(raw))
                elif ps.kind == "float":
                    value = float(raw)
                elif ps.kind == "tuple2_int":
                    value = tuple(int(float(x)) for x in raw.split(","))
                else:  # tuple2_float
                    value = tuple(float(x) for x in raw.split(","))
            except ValueError:
                messagebox.showerror(
                    "Invalid Parameter",
                    f"{ps.name}: enter a valid {ps.kind} value.",
                    parent=self,
                )
                return

            if isinstance(value, (int, float)) and not isinstance(value, bool):
                if ps.min_val is not None and value < ps.min_val:
                    messagebox.showerror("Out of Range", f"{ps.name} must be >= {ps.min_val}.", parent=self)
                    return
                if ps.max_val is not None and value > ps.max_val:
                    messagebox.showerror("Out of Range", f"{ps.name} must be <= {ps.max_val}.", parent=self)
                    return
            values[ps.name] = value

        self._on_apply(values)
        self.destroy()


class ExportAugmentWindow(ctk.CTkToplevel):
    """Modal/popup page to export a new YOLO26 dataset with optional augmentation."""

    def __init__(
        self,
        app: "Yolo26ManagerApp",
        source_ds: DatasetInfo,
        *,
        options: AugmentationWindowOptions | None = None,
    ) -> None:
        super().__init__(app)
        self.app = app
        self.source_ds = source_ds
        self.options = options or AugmentationWindowOptions(
            output_name=f"{source_ds.name}_aug",
            parent_dir=app.datasets_root,
        )
        self.title(f"Export & Augment — {source_ds.name}")
        self.geometry("880x900")
        self.minsize(800, 700)
        self.transient(app)
        self.grab_set()
        self._filters_expanded = False

        opt = self.options
        self.config_obj: AugmentationPipelineConfig = get_preset_config(opt.preset) if opt.preset != "none" else AugmentationPipelineConfig(name="none")
        self.config_obj.output_suffix = opt.output_suffix
        self.config_obj.seed = opt.seed
        self.config_obj.pad_color = opt.pad_color
        self.config_obj.keep_originals = opt.keep_originals
        self.config_obj.shuffle_order = opt.shuffle_order
        if opt.target_size is not None:
            self.config_obj.target_size = opt.target_size
            self.config_obj.resize_mode = opt.resize_mode  # type: ignore[assignment]
        self.config_obj.filters = BoxFilterConfig(
            drop_empty_images=opt.drop_empty_images,
            skip_polygon_samples=opt.skip_polygon_samples,
            min_visibility=opt.min_visibility,
            min_area_norm=opt.min_area_norm,
            min_width_px=opt.min_width_px,
            min_height_px=opt.min_height_px,
            max_aspect_ratio=opt.max_aspect_ratio,
        )
        self._transform_vars: dict[str, tuple[tk.BooleanVar, ctk.CTkEntry]] = {}
        self._transform_params: dict[str, dict[str, Any]] = {
            key: dict((self.config_obj.get_transform(key).params if self.config_obj.get_transform(key) else {}))
            for key in AUGMENTATION_REGISTRY
        }

        self._build_ui()
        self._apply_config_to_ui()
        self._rebuild_transform_rows()

    def _build_ui(self) -> None:
        self.grid_columnconfigure(0, weight=1)
        self.grid_rowconfigure(4, weight=1)
        opt = self.options

        card_opts = dict(fg_color=SURFACE, border_width=1, border_color=BLUE_BORDER)

        # Output dataset identity & folder
        meta = ctk.CTkFrame(self, **card_opts)
        meta.grid(row=0, column=0, sticky="ew", padx=14, pady=(12, 6))
        meta.grid_columnconfigure(1, weight=1)
        tip(ctk.CTkLabel(meta, text="New Dataset Name:"), "Name of the exported dataset folder.").grid(
            row=0, column=0, sticky="w", padx=(12, 4), pady=7
        )
        self.name_entry = tip(ctk.CTkEntry(meta), "Name of the exported dataset folder.")
        self.name_entry.insert(0, opt.output_name or f"{self.source_ds.name}_aug")
        self.name_entry.grid(row=0, column=1, sticky="ew", padx=(4, 12), pady=7)
        tip(ctk.CTkLabel(meta, text="Parent Folder:"), "Folder that will contain the new dataset.").grid(
            row=1, column=0, sticky="w", padx=(12, 4), pady=7
        )
        parent_row = ctk.CTkFrame(meta, fg_color="transparent")
        parent_row.grid(row=1, column=1, sticky="ew", padx=(4, 12), pady=7)
        parent_row.grid_columnconfigure(0, weight=1)
        self.parent_entry = tip(ctk.CTkEntry(parent_row), "Parent folder for the exported dataset.")
        self.parent_entry.insert(0, str(opt.parent_dir or self.app.datasets_root))
        self.parent_entry.grid(row=0, column=0, sticky="ew", padx=(0, 8))
        tip(
            ctk.CTkButton(parent_row, text="Browse", width=78, command=self._pick_parent),
            "Choose a different parent folder.",
        ).grid(row=0, column=1)

        # Splits / copies / suffix / seed / preset
        opts_frame = ctk.CTkFrame(self, **card_opts)
        opts_frame.grid(row=1, column=0, sticky="ew", padx=14, pady=6)
        for c, weight in enumerate((1, 1, 1, 1, 1, 1, 1, 2)):
            opts_frame.grid_columnconfigure(c, weight=weight)
        tip(
            ctk.CTkLabel(opts_frame, text="Augment Splits:", font=ctk.CTkFont(weight="bold")),
            "Splits to populate in the exported dataset.",
        ).grid(row=0, column=0, sticky="w", padx=(12, 4), pady=(8, 2))
        self.split_vars = {s: tk.BooleanVar(value=(s in opt.splits)) for s in SPLITS}
        for i, s in enumerate(SPLITS, start=1):
            tip(
                ctk.CTkCheckBox(opts_frame, text=s, variable=self.split_vars[s]),
                f"Create the {s} split in the exported dataset.",
            ).grid(row=0, column=i, sticky="w", padx=(4, 2), pady=(8, 2))
        self.keep_orig_var = tk.BooleanVar(value=opt.keep_originals)
        tip(
            ctk.CTkCheckBox(opts_frame, text="Keep originals", variable=self.keep_orig_var),
            "Copy untouched source images into the exported dataset as well.",
        ).grid(row=0, column=4, sticky="w", padx=(8, 2), pady=(8, 2))
        self.shuffle_var = tk.BooleanVar(value=opt.shuffle_order)
        tip(
            ctk.CTkCheckBox(opts_frame, text="Shuffle order", variable=self.shuffle_var),
            "Randomize the order in which source images are processed.",
        ).grid(row=0, column=5, columnspan=3, sticky="w", padx=(8, 4), pady=(8, 2))

        tip(ctk.CTkLabel(opts_frame, text="Copies:"), "Augmented copies generated per source image.").grid(
            row=1, column=0, sticky="w", padx=(12, 4), pady=(2, 8)
        )
        self.copies_entry = tip(ctk.CTkEntry(opts_frame, width=64), "Augmented copies per source image (minimum 1).")
        self.copies_entry.insert(0, str(opt.copies_per_image))
        self.copies_entry.grid(row=1, column=1, sticky="w", padx=(4, 2), pady=(2, 8))
        tip(ctk.CTkLabel(opts_frame, text="Suffix:"), "Suffix appended to augmented image and label filenames.").grid(
            row=1, column=2, sticky="w", padx=(8, 4), pady=(2, 8)
        )
        self.suffix_entry = tip(ctk.CTkEntry(opts_frame, width=88), "Suffix for generated files, e.g. 'aug'.")
        self.suffix_entry.insert(0, opt.output_suffix)
        self.suffix_entry.grid(row=1, column=3, sticky="w", padx=(4, 2), pady=(2, 8))
        tip(ctk.CTkLabel(opts_frame, text="Seed:"), "Random seed; leave blank for non-reproducible output.").grid(
            row=1, column=4, sticky="w", padx=(8, 4), pady=(2, 8)
        )
        self.seed_entry = tip(ctk.CTkEntry(opts_frame, width=72), "Random seed for reproducible augmentation.")
        self.seed_entry.insert(0, "" if opt.seed is None else str(opt.seed))
        self.seed_entry.grid(row=1, column=5, sticky="w", padx=(4, 2), pady=(2, 8))
        tip(ctk.CTkLabel(opts_frame, text="Preset:"), "Starting transform preset; 'none' clears all transforms.").grid(
            row=1, column=6, sticky="w", padx=(8, 4), pady=(2, 8)
        )
        self.preset_combo = tip(
            ctk.CTkComboBox(
                opts_frame,
                values=["outdoor_driving", "low_light_cctv", "aerial_drone", "heavy_occlusion", "none"],
                width=160,
                command=self._on_preset_change,
            ),
            "Transform preset to load; changing it replaces the current transform settings.",
        )
        self.preset_combo.set(opt.preset)
        self.preset_combo.grid(row=1, column=7, sticky="ew", padx=(4, 12), pady=(2, 8))

        # Resize & letterbox padding
        resize_frame = ctk.CTkFrame(self, **card_opts)
        resize_frame.grid(row=2, column=0, sticky="ew", padx=14, pady=6)
        for c, weight in enumerate((1, 1, 0, 1, 1, 1, 2, 0)):
            resize_frame.grid_columnconfigure(c, weight=weight)
        self.resize_var = tk.BooleanVar(value=self.config_obj.target_size is not None)
        tip(
            ctk.CTkCheckBox(resize_frame, text="Resize", variable=self.resize_var),
            "Resize every exported image to the width/height below.",
        ).grid(row=0, column=0, sticky="w", padx=(12, 4), pady=7)
        self.resize_w = tip(ctk.CTkEntry(resize_frame, width=72), "Target width in pixels.")
        self.resize_w.grid(row=0, column=1, sticky="w", padx=(4, 2), pady=7)
        tip(ctk.CTkLabel(resize_frame, text="x"), "Width by height.").grid(row=0, column=2, padx=2, pady=7)
        self.resize_h = tip(ctk.CTkEntry(resize_frame, width=72), "Target height in pixels.")
        self.resize_h.grid(row=0, column=3, sticky="w", padx=(4, 2), pady=7)
        self.resize_mode = tip(
            ctk.CTkComboBox(resize_frame, values=["letterbox", "stretch"], width=124),
            "Letterbox preserves aspect ratio; stretch fills the target size.",
        )
        self.resize_mode.grid(row=0, column=4, sticky="w", padx=(8, 4), pady=7)
        tip(ctk.CTkLabel(resize_frame, text="Pad RGB:"), "Padding colour for letterboxed images (R,G,B).").grid(
            row=0, column=5, sticky="w", padx=(8, 4), pady=7
        )
        self.pad_entry = tip(ctk.CTkEntry(resize_frame, width=140), "Three comma-separated RGB values, e.g. 114,114,114.")
        self.pad_entry.grid(row=0, column=6, columnspan=2, sticky="ew", padx=(4, 12), pady=7)

        # Box filters & label policy — dense values hidden behind a toggle.
        filter_card = ctk.CTkFrame(self, **card_opts)
        filter_card.grid(row=3, column=0, sticky="ew", padx=14, pady=6)
        filter_card.grid_columnconfigure(0, weight=1)
        self.filter_toggle = tip(
            ctk.CTkButton(
                filter_card,
                text="▸ Box filters & label policy (advanced)",
                anchor="w",
                fg_color=BLUE_SOFT,
                hover_color=BLUE_SOFT_HOVER,
                command=self._toggle_filters,
            ),
            "Expand or collapse advanced box-size filters and label policies.",
        )
        self.filter_toggle.grid(row=0, column=0, sticky="ew", padx=12, pady=(8, 4))

        self.filter_details = ctk.CTkFrame(filter_card, fg_color="transparent")
        self.filter_details.grid(row=1, column=0, sticky="ew", padx=12, pady=(0, 8))
        self.filter_details.grid_remove()
        for c in range(10):
            self.filter_details.grid_columnconfigure(c, weight=1)
        self.filter_entries: dict[str, ctk.CTkEntry] = {}
        filter_specs = [
            ("Min Vis:", "min_visibility", "Minimum box visibility fraction."),
            ("Min Area:", "min_area_norm", "Minimum normalized box area."),
            ("Min W:", "min_width_px", "Minimum box width in pixels."),
            ("Min H:", "min_height_px", "Minimum box height in pixels."),
            ("Max AR:", "max_aspect_ratio", "Maximum allowed width/height ratio."),
        ]
        for i, (text, key, explanation) in enumerate(filter_specs):
            col = i * 2
            tip(ctk.CTkLabel(self.filter_details, text=text, font=ctk.CTkFont(size=11)), explanation).grid(
                row=0, column=col, sticky="w", padx=(2, 4), pady=4
            )
            ent = tip(ctk.CTkEntry(self.filter_details, width=76), explanation)
            ent.grid(row=0, column=col + 1, sticky="w", padx=(0, 6), pady=4)
            self.filter_entries[key] = ent
        self.drop_empty_var = tk.BooleanVar(value=opt.drop_empty_images)
        self.skip_poly_var = tk.BooleanVar(value=opt.skip_polygon_samples)
        tip(
            ctk.CTkCheckBox(self.filter_details, text="Drop empty", variable=self.drop_empty_var),
            "Discard augmented images that end up with no valid boxes.",
        ).grid(row=1, column=0, columnspan=3, sticky="w", padx=(2, 6), pady=(4, 0))
        tip(
            ctk.CTkCheckBox(self.filter_details, text="Skip polygons", variable=self.skip_poly_var),
            "Skip samples containing polygon annotations.",
        ).grid(row=1, column=3, columnspan=4, sticky="w", padx=(6, 2), pady=(4, 0))

        # Transform cards: fixed columns keep p: entries and Settings aligned.
        box = ctk.CTkFrame(self, **card_opts)
        box.grid(row=4, column=0, sticky="nsew", padx=14, pady=6)
        box.grid_rowconfigure(1, weight=1)
        box.grid_columnconfigure(0, weight=1)
        top_bar = ctk.CTkFrame(box, fg_color="transparent")
        top_bar.grid(row=0, column=0, sticky="ew", padx=12, pady=(8, 4))
        tip(
            ctk.CTkLabel(top_bar, text="Transforms — description, probability & settings", font=ctk.CTkFont(weight="bold")),
            "Each card is one transform: enable it, set its probability and (where available) edit parameters.",
        ).pack(side="left")
        tip(
            ctk.CTkButton(top_bar, text="Load JSON", width=92, fg_color=BLUE_SOFT, hover_color=BLUE_SOFT_HOVER, command=self._load_json),
            "Load a previously saved augmentation pipeline.",
        ).pack(side="right", padx=4)
        tip(
            ctk.CTkButton(top_bar, text="Save JSON", width=92, fg_color=BLUE_SOFT, hover_color=BLUE_SOFT_HOVER, command=self._save_json),
            "Save the current pipeline to a JSON file.",
        ).pack(side="right", padx=4)
        self.transforms_scroll = ctk.CTkScrollableFrame(box, height=300)
        self.transforms_scroll.grid(row=1, column=0, sticky="nsew", padx=12, pady=(0, 10))
        self.transforms_scroll.grid_columnconfigure(0, weight=1)

        footer = ctk.CTkFrame(self, fg_color="transparent")
        footer.grid(row=5, column=0, sticky="ew", padx=14, pady=(4, 12))
        tip(
            ctk.CTkButton(footer, text="Cancel", width=100, fg_color="#374151", command=self.destroy),
            "Close this window without exporting.",
        ).pack(side="right", padx=6)
        tip(
            ctk.CTkButton(
                footer, text="Create & Export Dataset", height=38,
                fg_color=BLUE_PRIMARY, hover_color=BLUE_HOVER, command=self._start_export,
            ),
            "Create the new dataset with the selected augmentations.",
        ).pack(side="right", padx=6)

    def _pick_parent(self) -> None:
        folder = filedialog.askdirectory(initialdir=self.parent_entry.get() or str(self.app.datasets_root))
        if folder:
            self.parent_entry.delete(0, "end")
            self.parent_entry.insert(0, folder)

    def _toggle_filters(self) -> None:
        self._filters_expanded = not self._filters_expanded
        if self._filters_expanded:
            self.filter_details.grid()
            self.filter_toggle.configure(text="▾ Box filters & label policy (advanced)")
        else:
            self.filter_details.grid_remove()
            self.filter_toggle.configure(text="▸ Box filters & label policy (advanced)")

    @staticmethod
    def _set_entry(entry: ctk.CTkEntry, value: Any) -> None:
        entry.delete(0, "end")
        entry.insert(0, str(value))

    def _apply_config_to_ui(self) -> None:
        cfg = self.config_obj
        self.resize_var.set(cfg.target_size is not None)
        tw, th = cfg.target_size or (640, 640)
        self._set_entry(self.resize_w, tw)
        self._set_entry(self.resize_h, th)
        self.resize_mode.set(getattr(cfg, "resize_mode", "letterbox"))
        self._set_entry(self.pad_entry, ",".join(str(v) for v in cfg.pad_color))
        self._set_entry(self.suffix_entry, cfg.output_suffix)
        self._set_entry(self.seed_entry, "" if cfg.seed is None else cfg.seed)
        self.keep_orig_var.set(cfg.keep_originals)
        self.shuffle_var.set(cfg.shuffle_order)
        f = cfg.filters
        for key, value in (
            ("min_visibility", f.min_visibility),
            ("min_area_norm", f.min_area_norm),
            ("min_width_px", f.min_width_px),
            ("min_height_px", f.min_height_px),
            ("max_aspect_ratio", f.max_aspect_ratio),
        ):
            self._set_entry(self.filter_entries[key], value)
        self.drop_empty_var.set(f.drop_empty_images)
        self.skip_poly_var.set(f.skip_polygon_samples)
        self._transform_params = {
            key: dict(cfg.get_transform(key).params) if cfg.get_transform(key) else {}
            for key in AUGMENTATION_REGISTRY
        }

    def _on_preset_change(self, preset: str) -> None:
        self.config_obj = AugmentationPipelineConfig(name="none") if preset == "none" else get_preset_config(preset)
        self._apply_config_to_ui()
        self._rebuild_transform_rows()

    def _rebuild_transform_rows(self) -> None:
        for child in self.transforms_scroll.winfo_children():
            child.destroy()
        self._transform_vars.clear()

        for row_idx, (key, spec) in enumerate(AUGMENTATION_REGISTRY.items()):
            cfg = self.config_obj.get_transform(key)
            enabled = cfg.enabled if cfg else False
            prob = cfg.p if cfg else spec_default_p(key)

            # One bordered card per transform. Fixed columns keep the
            # probability control and any visible Settings button aligned.
            card = ctk.CTkFrame(
                self.transforms_scroll, fg_color=SURFACE, corner_radius=6,
                border_width=1, border_color=BLUE_BORDER,
            )
            card.grid(row=row_idx, column=0, sticky="ew", padx=2, pady=(0, 6))
            card.grid_columnconfigure(0, weight=1, minsize=380)
            card.grid_columnconfigure(1, weight=0, minsize=30)
            card.grid_columnconfigure(2, weight=0, minsize=66)
            card.grid_columnconfigure(3, weight=0, minsize=98)

            var = tk.BooleanVar(value=enabled)
            tip(
                ctk.CTkCheckBox(
                    card, text=spec.label, variable=var, font=ctk.CTkFont(size=12),
                ),
                f"Enable or disable {spec.label}. {spec.description}",
            ).grid(row=0, column=0, sticky="w", padx=(10, 4), pady=(7, 0))

            desc = f"{spec.category} • {spec.description}"
            if spec.params:
                desc += f"  ({len(spec.params)} settings)"
            tip(
                ctk.CTkLabel(
                    card, text=desc, font=ctk.CTkFont(size=10), text_color=TEXT_MUTED,
                    wraplength=560, justify="left",
                ),
                spec.description,
            ).grid(row=1, column=0, sticky="w", padx=(28, 6), pady=(2, 7))

            tip(
                ctk.CTkLabel(card, text="p:", text_color=TEXT_MUTED),
                "Probability of applying this transform to each selected image (0 to 1).",
            ).grid(row=0, column=1, sticky="e", padx=(6, 2), pady=(7, 0))
            p_entry = tip(
                ctk.CTkEntry(card, width=60),
                f"Probability for {spec.label}; values outside 0-1 are clamped.",
            )
            p_entry.insert(0, f"{prob:.2f}")
            p_entry.grid(row=0, column=2, sticky="w", padx=(2, 4), pady=(7, 0))

            if spec.params:
                tip(
                    ctk.CTkButton(
                        card, text="Settings", width=82, height=28,
                        fg_color=BLUE_SOFT, hover_color=BLUE_SOFT_HOVER,
                        command=lambda k=key: self._open_settings(k),
                    ),
                    f"Edit the {len(spec.params)} parameters for {spec.label}.",
                ).grid(row=0, column=3, rowspan=2, sticky="e", padx=(6, 10), pady=7)

            self._transform_vars[key] = (var, p_entry)

    def _open_settings(self, key: str) -> None:
        spec = AUGMENTATION_REGISTRY[key]

        def _on_apply(values: dict[str, Any]) -> None:
            self._transform_params[key] = values

        TransformSettingsDialog(self, key, spec, self._transform_params.get(key, {}), _on_apply)

    def _load_json(self) -> None:
        path = filedialog.askopenfilename(filetypes=[("JSON files", "*.json")])
        if not path:
            return
        try:
            self.config_obj = AugmentationPipelineConfig.load_json(path)
        except Exception as exc:
            messagebox.showerror("Load Failed", str(exc))
            return
        self._apply_config_to_ui()
        self._rebuild_transform_rows()

    def _save_json(self) -> None:
        path = filedialog.asksaveasfilename(defaultextension=".json", filetypes=[("JSON files", "*.json")])
        if not path:
            return
        try:
            cfg = self._collect_config()
            cfg.save_json(path)
        except ValueError as exc:
            messagebox.showerror("Invalid Option", str(exc))
            return
        messagebox.showinfo("Saved", f"Pipeline saved to:\n{path}")

    def _collect_config(self) -> AugmentationPipelineConfig:
        cfg = self.config_obj
        cfg.name = self.name_entry.get().strip() or f"{self.source_ds.name}_aug"
        cfg.output_suffix = self.suffix_entry.get().strip() or "aug"
        seed_raw = self.seed_entry.get().strip()
        cfg.seed = None if not seed_raw else int(seed_raw)
        cfg.keep_originals = self.keep_orig_var.get()
        cfg.shuffle_order = self.shuffle_var.get()
        cfg.copies_per_image = max(1, int(self.copies_entry.get() or "1"))

        if self.resize_var.get():
            w = max(32, int(self.resize_w.get() or "640"))
            h = max(32, int(self.resize_h.get() or "640"))
            cfg.target_size = (w, h)
            cfg.resize_mode = self.resize_mode.get()  # type: ignore[assignment]
        else:
            cfg.target_size = None

        pad_parts = [x.strip() for x in self.pad_entry.get().split(",")]
        if len(pad_parts) != 3:
            raise ValueError("Pad color must be three comma-separated numbers (R,G,B).")
        cfg.pad_color = tuple(max(0, min(255, int(p))) for p in pad_parts)

        cfg.filters = BoxFilterConfig(
            min_visibility=float(self.filter_entries["min_visibility"].get()),
            min_area_norm=float(self.filter_entries["min_area_norm"].get()),
            min_width_px=float(self.filter_entries["min_width_px"].get()),
            min_height_px=float(self.filter_entries["min_height_px"].get()),
            max_aspect_ratio=float(self.filter_entries["max_aspect_ratio"].get()),
            drop_empty_images=self.drop_empty_var.get(),
            skip_polygon_samples=self.skip_poly_var.get(),
        )

        for key, (var, p_entry) in self._transform_vars.items():
            try:
                p_val = max(0.0, min(1.0, float(p_entry.get())))
            except ValueError:
                p_val = 0.5
            cfg.set_transform(key, enabled=var.get(), p=p_val, **self._transform_params.get(key, {}))
        return cfg

    def _start_export(self) -> None:
        out_name = self.name_entry.get().strip()
        parent_dir = Path(self.parent_entry.get().strip() or str(self.app.datasets_root))
        if not out_name:
            messagebox.showwarning("Missing Name", "Enter a name for the new dataset.")
            return

        selected_splits = tuple(s for s in SPLITS if self.split_vars[s].get())
        if not selected_splits:
            messagebox.showwarning("No Splits", "Select at least one split to augment.")
            return
        try:
            cfg = self._collect_config()
        except ValueError as exc:
            messagebox.showerror("Invalid Option", str(exc))
            return

        self.destroy()

        def _on_done(created_ds: DatasetInfo) -> None:
            def _ui() -> None:
                self.app.datasets_root = parent_dir.resolve()
                self.app.refresh_datasets()
                self.app.select_dataset(created_ds.name)
                messagebox.showinfo("Export Complete", f"Created dataset at:\n{created_ds.root}")
            self.app.after(0, _ui)

        self.app.runner.submit(
            augment_dataset,
            self.source_ds,
            parent_dir,
            out_name,
            cfg,
            splits=selected_splits,
            on_progress=self.app.set_status,
            on_done=_on_done,
            on_error=lambda e: self.app.after(0, lambda: messagebox.showerror("Export Error", str(e))),
        )


def spec_default_p(key: str) -> float:
    return 0.4 if key in {"mosaic", "mixup"} else 0.5
