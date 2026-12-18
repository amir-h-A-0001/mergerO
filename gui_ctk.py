from __future__ import annotations

import random
import shutil
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox
from typing import Callable

import customtkinter as ctk
import yaml
from PIL import ImageTk

from yolo_manager import (
    change_split_distribution,
    create_dataset,
    get_available_datasets,
    get_classes,
    get_dataset_stats,
    get_samples_by_class,
    load_dataset,
    remap_class_id,
    remove_samples,
    rename_class,
    render_sample_image,
)
from yolo_manager.discovery import (
    SPLITS,
    iter_split_images,
    label_path_for_image,
    parse_label_file,
    write_label_file,
)
from yolo_manager.gui_adapter import GuiTaskRunner
from yolo_manager.models import DatasetInfo, ProgressCallback, SampleRecord, SplitName

from yolo_manager.augmentation import (
    AUGMENTATION_REGISTRY,
    AugmentationPipelineConfig,
    augment_dataset,
    get_preset_config,
)

from dataclasses import dataclass, field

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
    preset: str = "outdoor_driving"

ctk.set_appearance_mode("dark")
ctk.set_default_color_theme("blue")


def class_color_hex(class_id: int) -> str:
    rng = random.Random(class_id * 9973 + 17)
    r = rng.randint(90, 255)
    g = rng.randint(90, 255)
    b = rng.randint(90, 255)
    return f"#{r:02x}{g:02x}{b:02x}"


def _write_yaml_names(dataset: DatasetInfo) -> None:
    payload = {
        "path": str(dataset.root),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "names": {int(k): str(v) for k, v in sorted(dataset.names.items())},
    }
    with dataset.yaml_path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(payload, f, sort_keys=False)


def _normalize_ratios(ratios: dict[SplitName, float]) -> dict[SplitName, float]:
    cleaned = {s: max(0.0, float(ratios.get(s, 0.0))) for s in SPLITS}
    total = sum(cleaned.values())
    if total <= 0:
        return {"train": 1.0, "val": 0.0, "test": 0.0}
    return {s: cleaned[s] / total for s in SPLITS}


def _allocate_counts(total: int, ratios: dict[SplitName, float]) -> dict[SplitName, int]:
    """Largest-remainder allocation so split counts always sum to `total`."""
    if total <= 0:
        return {s: 0 for s in SPLITS}
    norm = _normalize_ratios(ratios)
    raw = {s: total * norm[s] for s in SPLITS}
    counts = {s: int(raw[s]) for s in SPLITS}
    remainder = total - sum(counts.values())
    order = sorted(SPLITS, key=lambda s: (raw[s] - counts[s], norm[s]), reverse=True)
    for s in order[:remainder]:
        counts[s] += 1
    return counts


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
) -> dict[SplitName, int]:
    """Transfer all mapped classes into target across arbitrary train/val/test ratios."""
    ratios = _normalize_ratios(split_ratios or {"train": 0.7, "val": 0.2, "test": 0.1})
    transferred_by_split: dict[SplitName, int] = {s: 0 for s in SPLITS}

    items = [(src_id, dst_id) for src_id, dst_id in mapping.items() if src_id in source.names]
    total_steps = max(1, len(items))

    yaml_dirty = False
    for src_id, dst_id in items:
        if dst_id not in target.names:
            target.names[dst_id] = source.names[src_id]
            yaml_dirty = True
    if yaml_dirty:
        _write_yaml_names(target)

    for split in SPLITS:
        target.split_images[split].mkdir(parents=True, exist_ok=True)
        target.split_labels[split].mkdir(parents=True, exist_ok=True)

    seen_dest_images: set[Path] = set()

    for step, (src_id, dst_id) in enumerate(items, start=1):
        want = max(0, int(counts_per_class.get(src_id, 0)))
        if want == 0:
            continue

        candidates: list[tuple[SplitName, Path, Path]] = []
        for split in SPLITS:
            for img_path in iter_split_images(source.split_images[split]):
                lbl_path = label_path_for_image(source, split, img_path)
                labels = parse_label_file(lbl_path)
                if any(lbl.class_id == src_id for lbl in labels):
                    candidates.append((split, img_path, lbl_path))

        rng = random.Random(seed)
        if seed is not None:
            rng.shuffle(candidates)
        selected = candidates[:want]

        alloc = _allocate_counts(len(selected), ratios)
        cursor = 0

        for dst_split in SPLITS:
            n_split = alloc[dst_split]
            chunk = selected[cursor : cursor + n_split]
            cursor += n_split

            dst_img_dir = target.split_images[dst_split]
            dst_lbl_dir = target.split_labels[dst_split]

            for src_split, src_img, src_lbl in chunk:
                dst_img = dst_img_dir / f"{source.name}_{src_split}_{src_img.name}"
                dst_lbl = dst_lbl_dir / f"{dst_img.stem}.txt"

                if dst_img in seen_dest_images:
                    continue
                seen_dest_images.add(dst_img)

                if move and src_img.exists():
                    shutil.move(str(src_img), str(dst_img))
                    if src_lbl.exists():
                        shutil.move(str(src_lbl), str(dst_lbl))
                elif src_img.exists():
                    shutil.copy2(src_img, dst_img)
                    if src_lbl.exists():
                        shutil.copy2(src_lbl, dst_lbl)

                if dst_lbl.exists():
                    labels = parse_label_file(dst_lbl)
                    for lbl in labels:
                        if lbl.class_id == src_id:
                            lbl.class_id = dst_id
                    write_label_file(dst_lbl, labels)

                transferred_by_split[dst_split] += 1

        if progress:
            progress(step, total_steps, f"Transferred class {src_id} -> {dst_id} across splits")

    return transferred_by_split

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
        self.geometry("660x700")
        self.transient(app)
        self.grab_set()

        self.config_obj: AugmentationPipelineConfig = get_preset_config("outdoor_driving")
        self._transform_vars: dict[str, tuple[tk.BooleanVar, ctk.CTkEntry]] = {}

        self._build_ui()
        self._rebuild_transform_rows()

    def _build_ui(self) -> None:
        self.grid_columnconfigure(0, weight=1)
        self.grid_rowconfigure(3, weight=1)

        # Output dataset identity & folder
        meta = ctk.CTkFrame(self)
        meta.grid(row=0, column=0, sticky="ew", padx=12, pady=(12, 6))
        meta.grid_columnconfigure(1, weight=1)

        ctk.CTkLabel(meta, text="New Dataset Name:").grid(row=0, column=0, sticky="w", padx=8, pady=6)
        self.name_entry = ctk.CTkEntry(meta)
        self.name_entry.insert(0, f"{self.source_ds.name}_aug")
        self.name_entry.grid(row=0, column=1, sticky="ew", padx=8, pady=6)

        ctk.CTkLabel(meta, text="Parent Folder:").grid(row=1, column=0, sticky="w", padx=8, pady=6)
        parent_row = ctk.CTkFrame(meta, fg_color="transparent")
        parent_row.grid(row=1, column=1, sticky="ew", padx=8, pady=6)
        parent_row.grid_columnconfigure(0, weight=1)
        self.parent_entry = ctk.CTkEntry(parent_row)
        self.parent_entry.insert(0, str(self.app.datasets_root))
        self.parent_entry.grid(row=0, column=0, sticky="ew", padx=(0, 6))
        ctk.CTkButton(parent_row, text="Browse", width=72, command=self._pick_parent).grid(row=0, column=1)

        # Splits, copies, originals, resize
        opts = ctk.CTkFrame(self)
        opts.grid(row=1, column=0, sticky="ew", padx=12, pady=6)

        self.split_vars = {s: tk.BooleanVar(value=(s == "train")) for s in SPLITS}
        ctk.CTkLabel(opts, text="Augment Splits:", font=ctk.CTkFont(weight="bold")).pack(side="left", padx=(8, 6), pady=8)
        for s in SPLITS:
            ctk.CTkCheckBox(opts, text=s, variable=self.split_vars[s], width=68).pack(side="left", padx=2)

        self.keep_orig_var = tk.BooleanVar(value=True)
        ctk.CTkCheckBox(opts, text="Keep originals", variable=self.keep_orig_var).pack(side="left", padx=(10, 4))

        ctk.CTkLabel(opts, text="Copies:").pack(side="left", padx=(10, 2))
        self.copies_entry = ctk.CTkEntry(opts, width=48)
        self.copies_entry.insert(0, "1")
        self.copies_entry.pack(side="left", padx=(0, 8))

        resize_frame = ctk.CTkFrame(self)
        resize_frame.grid(row=2, column=0, sticky="ew", padx=12, pady=6)

        

        self.resize_var = tk.BooleanVar(value=False)
        ctk.CTkCheckBox(resize_frame, text="Resize", variable=self.resize_var).pack(side="left", padx=(8, 6), pady=6)
        self.resize_w = ctk.CTkEntry(resize_frame, width=64)
        self.resize_w.insert(0, "640")
        self.resize_w.pack(side="left", padx=2)
        ctk.CTkLabel(resize_frame, text="x").pack(side="left", padx=2)
        self.resize_h = ctk.CTkEntry(resize_frame, width=64)
        self.resize_h.insert(0, "640")
        self.resize_h.pack(side="left", padx=(2, 8))

        self.resize_mode = ctk.CTkComboBox(resize_frame, values=["letterbox", "stretch"], width=110)
        self.resize_mode.set("letterbox")
        self.resize_mode.pack(side="left", padx=4)

        ctk.CTkLabel(resize_frame, text="Preset:").pack(side="left", padx=(12, 4))
        self.preset_combo = ctk.CTkComboBox(
            resize_frame,
            values=["outdoor_driving", "low_light_cctv", "aerial_drone", "heavy_occlusion", "none"],
            width=145,
            command=self._on_preset_change,
        )
        self.preset_combo.set("outdoor_driving")
        self.preset_combo.pack(side="left", padx=2)

        # Transform toggles + probability
        box = ctk.CTkFrame(self)
        box.grid(row=3, column=0, sticky="nsew", padx=12, pady=6)
        box.grid_rowconfigure(1, weight=1)
        box.grid_columnconfigure(0, weight=1)

        top_bar = ctk.CTkFrame(box, fg_color="transparent")
        top_bar.grid(row=0, column=0, sticky="ew", padx=8, pady=(6, 2))
        ctk.CTkLabel(top_bar, text="Transforms (Enabled & Probability)", font=ctk.CTkFont(weight="bold")).pack(side="left")
        ctk.CTkButton(top_bar, text="Load JSON", width=84, command=self._load_json).pack(side="right", padx=3)
        ctk.CTkButton(top_bar, text="Save JSON", width=84, command=self._save_json).pack(side="right", padx=3)

        self.transforms_scroll = ctk.CTkScrollableFrame(box)
        self.transforms_scroll.grid(row=1, column=0, sticky="nsew", padx=8, pady=(0, 8))

        # Footer actions
        footer = ctk.CTkFrame(self, fg_color="transparent")
        footer.grid(row=4, column=0, sticky="ew", padx=12, pady=(4, 12))
        ctk.CTkButton(footer, text="Cancel", width=100, fg_color="#374151", command=self.destroy).pack(side="right", padx=4)
        ctk.CTkButton(footer, text="Create & Export Dataset", height=36, command=self._start_export).pack(side="right", padx=4)

    def _pick_parent(self) -> None:
        folder = filedialog.askdirectory(initialdir=self.parent_entry.get() or str(self.app.datasets_root))
        if folder:
            self.parent_entry.delete(0, "end")
            self.parent_entry.insert(0, folder)

    def _on_preset_change(self, preset: str) -> None:
        self.config_obj = AugmentationPipelineConfig(name="none") if preset == "none" else get_preset_config(preset)
        self._rebuild_transform_rows()

    def _rebuild_transform_rows(self) -> None:
        for child in self.transforms_scroll.winfo_children():
            child.destroy()
        self._transform_vars.clear()

        for key, spec in AUGMENTATION_REGISTRY.items():
            cfg = self.config_obj.get_transform(key)
            enabled = cfg.enabled if cfg else False
            prob = cfg.p if cfg else spec_default_p(key)

            row = ctk.CTkFrame(self.transforms_scroll, fg_color="transparent")
            row.pack(fill="x", pady=2)

            var = tk.BooleanVar(value=enabled)
            chk = ctk.CTkCheckBox(row, text=f"{spec.label}  [{spec.category}]", variable=var)
            chk.pack(side="left", padx=4)

            p_entry = ctk.CTkEntry(row, width=62)
            p_entry.insert(0, f"{prob:.2f}")
            p_entry.pack(side="right", padx=4)
            ctk.CTkLabel(row, text="p:", text_color="#94a3b8").pack(side="right")

            self._transform_vars[key] = (var, p_entry)

    def _load_json(self) -> None:
        path = filedialog.askopenfilename(filetypes=[("JSON files", "*.json")])
        if not path:
            return
        self.config_obj = AugmentationPipelineConfig.load_json(path)
        self._rebuild_transform_rows()

    def _save_json(self) -> None:
        path = filedialog.asksaveasfilename(defaultextension=".json", filetypes=[("JSON files", "*.json")])
        if not path:
            return
        self._collect_config().save_json(path)
        messagebox.showinfo("Saved", f"Pipeline saved to:\n{path}")

    def _collect_config(self) -> AugmentationPipelineConfig:
        cfg = self.config_obj
        cfg.name = self.name_entry.get().strip() or f"{self.source_ds.name}_aug"
        cfg.keep_originals = self.keep_orig_var.get()
        cfg.copies_per_image = max(1, int(self.copies_entry.get() or "1"))

        if self.resize_var.get():
            w = max(32, int(self.resize_w.get() or "640"))
            h = max(32, int(self.resize_h.get() or "640"))
            cfg.target_size = (w, h)
            setattr(cfg, "resize_mode", self.resize_mode.get())
        else:
            cfg.target_size = None

        for key, (var, p_entry) in self._transform_vars.items():
            try:
                p_val = float(p_entry.get())
            except ValueError:
                p_val = 0.5
            cfg.set_transform(key, enabled=var.get(), p=p_val)
        return cfg

    def _start_export(self) -> None:
        out_name = self.name_entry.get().strip()
        parent_dir = Path(self.parent_entry.get().strip() or str(self.app.datasets_root))
        if not out_name:
            messagebox.showwarning("Missing Name", "Enter a name for the new dataset.")
            return

        selected_splits = tuple(s for s in SPLITS if self.split_vars[s].get())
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


class StatCard(ctk.CTkFrame):
    def __init__(self, master: tk.Misc, title: str, accent: str = "#3b82f6") -> None:
        super().__init__(master, fg_color="#1c2028", border_width=1, border_color="#2d3442")
        self.accent = accent
        ctk.CTkLabel(self, text=title, font=ctk.CTkFont(size=11), text_color="#9aa5b1").pack(
            anchor="w", padx=10, pady=(7, 0)
        )
        self.value_lbl = ctk.CTkLabel(
            self, text="0", font=ctk.CTkFont(size=20, weight="bold"), text_color="#f3f6fa"
        )
        self.value_lbl.pack(anchor="w", padx=10, pady=(0, 7))

    def set_value(self, value: str | int) -> None:
        self.value_lbl.configure(text=str(value))


class SplitRatioBar(ctk.CTkFrame):
    """Visual horizontal bar + counts/percentages for train / val / test."""

    COLORS = {
        "train": "#22c55e",
        "val": "#3b82f6",
        "test": "#f59e0b",
    }

    def __init__(self, master: tk.Misc) -> None:
        super().__init__(master, fg_color="transparent")
        self.grid_columnconfigure(0, weight=1)

        self.bar = tk.Canvas(self, height=14, bg="#14171d", highlightthickness=0)
        self.bar.grid(row=0, column=0, sticky="ew", pady=(0, 4))

        self.legend = ctk.CTkLabel(
            self,
            text="train: 0 (0%)   •   val: 0 (0%)   •   test: 0 (0%)",
            font=ctk.CTkFont(size=12),
            text_color="#cbd5e1",
        )
        self.legend.grid(row=1, column=0, sticky="w")

        self._ratios: dict[SplitName, float] = {"train": 0.0, "val": 0.0, "test": 0.0}
        self.bar.bind("<Configure>", lambda _e: self._draw_bar())

    def set_summary(self, counts: dict[SplitName, int], ratios: dict[SplitName, float]) -> None:
        self._ratios = {k: max(0.0, ratios.get(k, 0.0)) for k in SPLITS}
        self.legend.configure(
            text=(
                f"train: {counts.get('train', 0)} ({self._ratios['train']:.1%})   •   "
                f"val: {counts.get('val', 0)} ({self._ratios['val']:.1%})   •   "
                f"test: {counts.get('test', 0)} ({self._ratios['test']:.1%})"
            )
        )
        self._draw_bar()

    def _draw_bar(self) -> None:
        self.bar.delete("all")
        w = max(1, self.bar.winfo_width())
        h = max(1, self.bar.winfo_height())
        x = 0.0
        for split in SPLITS:
            seg_w = w * self._ratios.get(split, 0.0)
            if seg_w > 0:
                self.bar.create_rectangle(x, 0, x + seg_w, h, fill=self.COLORS[split], outline="")
                x += seg_w


class ClassTransferMapperCanvas(ctk.CTkFrame):
    """Graph-edge-like mapping widget with a column guide row above controls."""

    def __init__(self, master: tk.Misc, on_change: Callable[[], None] | None = None) -> None:
        super().__init__(master)
        self.on_change = on_change

        self.src_classes: dict[int, str] = {}
        self.dst_classes: dict[int, str] = {}
        self.included_vars: dict[int, tk.BooleanVar] = {}
        self.mapping: dict[int, int] = {}
        self.counts_per_class: dict[int, int] = {}

        self._active_src_id: int | None = None
        self._src_y: dict[int, float] = {}
        self._dst_y: dict[int, float] = {}

        guide = ctk.CTkFrame(self, fg_color="#1b2029", corner_radius=6)
        guide.pack(fill="x", padx=8, pady=(8, 4))
        self.guide_label = ctk.CTkLabel(
            guide,
            text="Guide: Check classes to include • Click a left node then a right node (or pick below) to rewire edges.",
            font=ctk.CTkFont(size=11),
            text_color="#94a3b8",
            wraplength=360,
            justify="left",
        )
        self.guide_label.pack(anchor="w", padx=8, pady=5)

        self.canvas = tk.Canvas(
            self,
            height=210,
            bg="#14171d",
            highlightthickness=1,
            highlightbackground="#2b3240",
        )
        self.canvas.pack(fill="both", expand=True, padx=8, pady=(0, 6))
        self.canvas.bind("<Configure>", lambda _e: self.redraw())
        self.canvas.bind("<Button-1>", self._on_canvas_click)

        # Column header row directly above the mapping selection list
        header = ctk.CTkFrame(self, fg_color="#222834", corner_radius=6)
        header.pack(fill="x", padx=8, pady=(0, 3))
        header.grid_columnconfigure(0, weight=5)
        header.grid_columnconfigure(1, weight=1)
        header.grid_columnconfigure(2, weight=4)
        header.grid_columnconfigure(3, weight=2)

        ctk.CTkLabel(header, text="Include / Source", font=ctk.CTkFont(size=11, weight="bold")).grid(
            row=0, column=0, sticky="w", padx=(8, 4), pady=4
        )
        ctk.CTkLabel(header, text="Edge", font=ctk.CTkFont(size=11, weight="bold")).grid(
            row=0, column=1, sticky="w", padx=2, pady=4
        )
        ctk.CTkLabel(header, text="Target Class", font=ctk.CTkFont(size=11, weight="bold")).grid(
            row=0, column=2, sticky="w", padx=4, pady=4
        )
        ctk.CTkLabel(header, text="Samples", font=ctk.CTkFont(size=11, weight="bold")).grid(
            row=0, column=3, sticky="e", padx=(2, 10), pady=4
        )

        self.controls_frame = ctk.CTkScrollableFrame(self, height=150)
        self.controls_frame.pack(fill="x", padx=8, pady=(0, 8))

    def set_classes(
        self,
        src_classes: dict[int, str],
        dst_classes: dict[int, str],
        default_count: int = 20,
    ) -> None:
        self.src_classes = dict(sorted(src_classes.items()))
        self.dst_classes = dict(sorted(dst_classes.items()))
        self.included_vars.clear()
        self.mapping.clear()
        self.counts_per_class.clear()
        self._active_src_id = None

        dst_ids = list(self.dst_classes.keys())
        fallback_dst = dst_ids[0] if dst_ids else 0

        for src_id, src_name in self.src_classes.items():
            matched_dst = next((k for k, v in self.dst_classes.items() if v == src_name), None)
            self.mapping[src_id] = (
                matched_dst
                if matched_dst is not None
                else (src_id if src_id in self.dst_classes else fallback_dst)
            )
            self.included_vars[src_id] = tk.BooleanVar(value=matched_dst is not None)
            self.counts_per_class[src_id] = default_count

        self._rebuild_controls()
        self.redraw()

    def set_all_included(self, value: bool) -> None:
        for var in self.included_vars.values():
            var.set(value)
        self.redraw()

    def set_default_counts(self, count: int) -> None:
        for k in self.counts_per_class:
            self.counts_per_class[k] = count
        self._rebuild_controls()

    def get_active_transfer_plan(self) -> tuple[dict[int, int], dict[int, int]]:
        active_map = {
            src_id: self.mapping[src_id]
            for src_id, var in self.included_vars.items()
            if var.get()
        }
        active_counts = {src_id: self.counts_per_class.get(src_id, 0) for src_id in active_map}
        return active_map, active_counts

    def _rebuild_controls(self) -> None:
        for child in self.controls_frame.winfo_children():
            child.destroy()

        dst_options = [f"{k}: {v}" for k, v in self.dst_classes.items()]
        if not dst_options:
            dst_options = ["0: class_0"]

        for src_id, src_name in self.src_classes.items():
            row = ctk.CTkFrame(self.controls_frame, fg_color="transparent")
            row.pack(fill="x", pady=2)
            row.grid_columnconfigure(0, weight=5)
            row.grid_columnconfigure(1, weight=1)
            row.grid_columnconfigure(2, weight=4)
            row.grid_columnconfigure(3, weight=2)

            chk = ctk.CTkCheckBox(
                row,
                text=f"{src_id}: {src_name}",
                variable=self.included_vars[src_id],
                command=self._on_widget_change,
            )
            chk.grid(row=0, column=0, sticky="w", padx=(2, 4))

            color = class_color_hex(src_id)
            edge_box = tk.Canvas(row, width=36, height=18, bg="#14171d", highlightthickness=0)
            edge_box.create_line(2, 9, 26, 9, fill=color, width=3)
            edge_box.create_oval(24, 5, 34, 15, fill=color, outline="#14171d")
            edge_box.grid(row=0, column=1, sticky="w", padx=2)

            dst_id = self.mapping[src_id]
            dst_label = f"{dst_id}: {self.dst_classes.get(dst_id, f'class_{dst_id}')}"
            combo = ctk.CTkComboBox(
                row,
                values=dst_options,
                width=126,
                command=lambda choice, s_id=src_id: self._on_combo_change(s_id, choice),
            )
            combo.set(dst_label)
            combo.grid(row=0, column=2, sticky="ew", padx=3)

            count_entry = ctk.CTkEntry(row, width=54)
            count_entry.insert(0, str(self.counts_per_class.get(src_id, 20)))
            count_entry.bind(
                "<FocusOut>",
                lambda _e, s_id=src_id, ent=count_entry: self._on_count_change(s_id, ent.get()),
            )
            count_entry.grid(row=0, column=3, sticky="e", padx=(2, 2))

    def _on_combo_change(self, src_id: int, choice: str) -> None:
        try:
            dst_id = int(choice.split(":", 1)[0].strip())
        except ValueError:
            return
        self.mapping[src_id] = dst_id
        self.redraw()
        if self.on_change:
            self.on_change()

    def _on_count_change(self, src_id: int, raw: str) -> None:
        try:
            self.counts_per_class[src_id] = max(0, int(raw))
        except ValueError:
            pass

    def _on_widget_change(self) -> None:
        self.redraw()
        if self.on_change:
            self.on_change()

    def _on_canvas_click(self, event: tk.Event) -> None:
        width = max(1, self.canvas.winfo_width())
        if event.x <= width * 0.36:
            best_id = self._nearest_node(self._src_y, event.y)
            if best_id is not None:
                self._active_src_id = best_id
                self.included_vars[best_id].set(True)
                self.guide_label.configure(
                    text=f"Selected source {best_id}:{self.src_classes[best_id]} — now click a target class on the right."
                )
                self.redraw()
        elif event.x >= width * 0.64 and self._active_src_id is not None:
            best_dst = self._nearest_node(self._dst_y, event.y)
            if best_dst is not None:
                self.mapping[self._active_src_id] = best_dst
                self._active_src_id = None
                self.guide_label.configure(
                    text="Guide: Check classes to include • Click a left node then a right node (or pick below) to rewire edges."
                )
                self._rebuild_controls()
                self.redraw()
                if self.on_change:
                    self.on_change()

    @staticmethod
    def _nearest_node(positions: dict[int, float], y: float, threshold: float = 22.0) -> int | None:
        best_id: int | None = None
        best_dist = threshold
        for node_id, ny in positions.items():
            d = abs(ny - y)
            if d <= best_dist:
                best_dist = d
                best_id = node_id
        return best_id

    def redraw(self) -> None:
        self.canvas.delete("all")
        w = max(320, self.canvas.winfo_width())
        h = max(150, self.canvas.winfo_height())

        src_ids = list(self.src_classes.keys())
        dst_ids = sorted(set(self.dst_classes.keys()) | set(self.mapping.values()))
        if not src_ids:
            self.canvas.create_text(w / 2, h / 2, text="Select a source dataset", fill="#9aa5b1")
            return

        src_x = 12
        src_box_w = min(145, w * 0.28)
        dst_box_w = min(145, w * 0.28)
        dst_x = w - dst_box_w - 12

        self._src_y.clear()
        self._dst_y.clear()

        src_step = (h - 20) / max(1, len(src_ids))
        for i, src_id in enumerate(src_ids):
            y = 10 + (i + 0.5) * src_step
            self._src_y[src_id] = y
            color = class_color_hex(src_id)
            active = src_id == self._active_src_id
            included = self.included_vars.get(src_id, tk.BooleanVar(value=False)).get()

            outline = "#ffffff" if active else color
            fill = "#232b3a" if included else "#16191f"
            self.canvas.create_rectangle(
                src_x, y - 12, src_x + src_box_w, y + 12,
                fill=fill, outline=outline, width=2 if active else 1,
            )
            self.canvas.create_oval(
                src_x + src_box_w - 5, y - 5, src_x + src_box_w + 5, y + 5,
                fill=color, outline="#14171d",
            )
            self.canvas.create_text(
                src_x + 7, y, text=f"{src_id}:{self.src_classes[src_id]}",
                anchor="w", fill="#e6edf3" if included else "#7d8590", font=("TkDefaultFont", 9),
            )

        dst_step = (h - 20) / max(1, len(dst_ids))
        for i, dst_id in enumerate(dst_ids):
            y = 10 + (i + 0.5) * dst_step
            self._dst_y[dst_id] = y
            color = class_color_hex(dst_id)
            self.canvas.create_rectangle(
                dst_x, y - 12, dst_x + dst_box_w, y + 12,
                fill="#1f242e", outline=color, width=1,
            )
            self.canvas.create_oval(
                dst_x - 5, y - 5, dst_x + 5, y + 5,
                fill=color, outline="#14171d",
            )
            self.canvas.create_text(
                dst_x + 7, y, text=f"{dst_id}:{self.dst_classes.get(dst_id, f'class_{dst_id}')}",
                anchor="w", fill="#e6edf3", font=("TkDefaultFont", 9),
            )

        for src_id in src_ids:
            if not self.included_vars.get(src_id, tk.BooleanVar(value=False)).get():
                continue
            dst_id = self.mapping.get(src_id)
            if dst_id not in self._dst_y:
                continue
            x0 = src_x + src_box_w + 5
            y0 = self._src_y[src_id]
            x1 = dst_x - 5
            y1 = self._dst_y[dst_id]
            ctrl_dx = max(36.0, (x1 - x0) * 0.45)
            color = class_color_hex(src_id)
            self.canvas.create_line(
                x0, y0, x0 + ctrl_dx, y0, x1 - ctrl_dx, y1, x1, y1,
                smooth=True, splinesteps=24, fill=color, width=3,
            )


class Yolo26ManagerApp(ctk.CTk):
    def __init__(self, initial_root: str | Path = "./datasets") -> None:
        super().__init__()
        self.title("YOLO26 Dataset Manager")
        self.geometry("1520x920")

        self.runner = GuiTaskRunner(max_workers=1)
        self.datasets_root = Path(initial_root).resolve()
        self.datasets: list[DatasetInfo] = []
        self.current_ds: DatasetInfo | None = None

        self.samples_pool: list[SampleRecord] = []
        self.sample_labels_map: dict[str, int] = {}
        self.current_sample_idx: int = 0
        self._preview_photo: ImageTk.PhotoImage | None = None

        self._build_layout()
        self.refresh_datasets()

    def _build_layout(self) -> None:
        self.grid_columnconfigure(0, weight=0, minsize=235)
        self.grid_columnconfigure(1, weight=1, minsize=580)
        self.grid_columnconfigure(2, weight=0, minsize=425)
        self.grid_rowconfigure(0, weight=1)
        self.grid_rowconfigure(1, weight=0)

        # LEFT: Available datasets
        left = ctk.CTkFrame(self)
        left.grid(row=0, column=0, sticky="nsew", padx=(8, 4), pady=8)
        left.grid_rowconfigure(3, weight=1)

        ctk.CTkLabel(left, text="Datasets", font=ctk.CTkFont(size=16, weight="bold")).grid(
            row=0, column=0, padx=10, pady=(10, 2), sticky="w"
        )
        self.root_label = ctk.CTkLabel(
            left, text=str(self.datasets_root), font=ctk.CTkFont(size=10),
            text_color="#94a3b8", wraplength=215, justify="left",
        )
        self.root_label.grid(row=1, column=0, padx=10, pady=(0, 4), sticky="w")

        btn_row = ctk.CTkFrame(left, fg_color="transparent")
        btn_row.grid(row=2, column=0, sticky="ew", padx=8, pady=4)
        ctk.CTkButton(btn_row, text="Folder", width=66, command=self.pick_root_folder).pack(side="left", padx=2)
        ctk.CTkButton(btn_row, text="Refresh", width=66, command=self.refresh_datasets).pack(side="left", padx=2)
        ctk.CTkButton(btn_row, text="+ New", width=66, command=self.open_create_dataset_dialog).pack(side="right", padx=2)

        self.ds_listbox = ctk.CTkScrollableFrame(left)
        self.ds_listbox.grid(row=3, column=0, sticky="nsew", padx=8, pady=(4, 8))
        self.ds_buttons: dict[str, ctk.CTkButton] = {}

        # MIDDLE: Stats, split ratio bar, per-split class table, single-sample inspector
        mid = ctk.CTkFrame(self)
        mid.grid(row=0, column=1, sticky="nsew", padx=4, pady=8)
        mid.grid_rowconfigure(4, weight=1)
        mid.grid_columnconfigure(0, weight=1)

        self.ds_title = ctk.CTkLabel(mid, text="No dataset selected", font=ctk.CTkFont(size=18, weight="bold"))
        self.ds_title.grid(row=0, column=0, sticky="w", padx=12, pady=(10, 4))

        cards_row = ctk.CTkFrame(mid, fg_color="transparent")
        cards_row.grid(row=1, column=0, sticky="ew", padx=10, pady=(0, 4))
        for i in range(4):
            cards_row.grid_columnconfigure(i, weight=1)
        self.card_classes = StatCard(cards_row, "CLASSES", "#a855f7")
        self.card_images = StatCard(cards_row, "SAMPLES / IMAGES", "#22c55e")
        self.card_annotations = StatCard(cards_row, "ANNOTATIONS", "#3b82f6")
        self.card_unlabeled = StatCard(cards_row, "UNLABELED", "#f59e0b")
        self.card_classes.grid(row=0, column=0, sticky="ew", padx=3)
        self.card_images.grid(row=0, column=1, sticky="ew", padx=3)
        self.card_annotations.grid(row=0, column=2, sticky="ew", padx=3)
        self.card_unlabeled.grid(row=0, column=3, sticky="ew", padx=3)

        stats_box = ctk.CTkFrame(mid)
        stats_box.grid(row=2, column=0, sticky="ew", padx=10, pady=4)
        stats_box.grid_columnconfigure(0, weight=1)

        self.split_bar = SplitRatioBar(stats_box)
        self.split_bar.grid(row=0, column=0, sticky="ew", padx=10, pady=(8, 4))

        self.class_table = ctk.CTkTextbox(
            stats_box, height=125, state="disabled", font=ctk.CTkFont(family="Consolas", size=12)
        )
        self.class_table.grid(row=1, column=0, sticky="ew", padx=8, pady=(0, 6))

        actions = ctk.CTkFrame(stats_box, fg_color="transparent")
        actions.grid(row=2, column=0, sticky="ew", padx=8, pady=(0, 8))
        ctk.CTkButton(actions, text="Rename Class", width=110, command=self.open_rename_dialog).pack(side="left", padx=3)
        ctk.CTkButton(actions, text="Remap Class ID", width=115, command=self.open_remap_dialog).pack(side="left", padx=3)
        ctk.CTkButton(actions, text="Resplit Ratios", width=115, command=self.open_resplit_dialog).pack(side="left", padx=3)
        ctk.CTkButton(
            actions, text="Delete Current Sample", width=145,
            fg_color="#8b2635", hover_color="#6e1d29", command=self.remove_current_sample,
        ).pack(side="right", padx=3)

        inspector = ctk.CTkFrame(mid)
        inspector.grid(row=4, column=0, sticky="nsew", padx=10, pady=(4, 10))
        inspector.grid_rowconfigure(2, weight=1)
        inspector.grid_columnconfigure(0, weight=1)

        filter_bar = ctk.CTkFrame(inspector, fg_color="transparent")
        filter_bar.grid(row=0, column=0, sticky="ew", padx=8, pady=(8, 4))

        self.class_filter = ctk.CTkComboBox(filter_bar, values=["all"], width=155)
        self.class_filter.set("all")
        self.class_filter.pack(side="left", padx=3)

        self.split_filter = ctk.CTkComboBox(filter_bar, values=["all", "train", "val", "test"], width=95)
        self.split_filter.set("all")
        self.split_filter.pack(side="left", padx=3)

        self.sample_limit_entry = ctk.CTkEntry(filter_bar, width=60)
        self.sample_limit_entry.insert(0, "100")
        self.sample_limit_entry.pack(side="left", padx=3)

        ctk.CTkButton(filter_bar, text="Load Pool", width=90, command=self.load_sample_pool).pack(side="left", padx=4)

        nav_bar = ctk.CTkFrame(inspector, fg_color="transparent")
        nav_bar.grid(row=1, column=0, sticky="ew", padx=8, pady=(0, 4))
        nav_bar.grid_columnconfigure(1, weight=1)

        ctk.CTkButton(nav_bar, text="< Prev", width=72, command=self.prev_sample).grid(row=0, column=0, padx=(0, 6))
        self.sample_picker = ctk.CTkComboBox(nav_bar, values=["(none)"], command=self.on_sample_picked)
        self.sample_picker.grid(row=0, column=1, sticky="ew", padx=4)
        ctk.CTkButton(nav_bar, text="Next >", width=72, command=self.next_sample).grid(row=0, column=2, padx=(6, 0))

        self.sample_canvas = tk.Canvas(inspector, bg="#111318", highlightthickness=0)
        self.sample_canvas.grid(row=2, column=0, sticky="nsew", padx=8, pady=(0, 4))
        self.sample_canvas.bind("<Configure>", lambda _e: self.render_current_sample())

        self.sample_meta_label = ctk.CTkLabel(
            inspector, text="Sample: 0 / 0", font=ctk.CTkFont(size=12), text_color="#94a3b8"
        )
        self.sample_meta_label.grid(row=3, column=0, sticky="w", padx=10, pady=(0, 6))

        # RIGHT: Transfer studio + ratio inputs + graph mapper
        right = ctk.CTkFrame(self)
        right.grid(row=0, column=2, sticky="nsew", padx=(4, 8), pady=8)
        right.grid_rowconfigure(5, weight=1)
        right.grid_columnconfigure(0, weight=1)

        ctk.CTkLabel(right, text="Transfer Classes", font=ctk.CTkFont(size=16, weight="bold")).grid(
            row=0, column=0, sticky="w", padx=10, pady=(10, 4)
        )

        tgt_row = ctk.CTkFrame(right, fg_color="transparent")
        tgt_row.grid(row=1, column=0, sticky="ew", padx=8, pady=2)
        ctk.CTkLabel(tgt_row, text="Target:").pack(side="left", padx=(0, 4))
        self.target_ds_combo = ctk.CTkComboBox(tgt_row, values=[], width=215, command=lambda _v: self.sync_mapper_classes())
        self.target_ds_combo.pack(side="left", padx=2)
        ctk.CTkButton(tgt_row, text="+Cls", width=48, command=self.add_target_class_dialog).pack(side="right")

        opt_row = ctk.CTkFrame(right, fg_color="transparent")
        opt_row.grid(row=2, column=0, sticky="ew", padx=8, pady=2)
        self.move_var = tk.BooleanVar(value=False)
        ctk.CTkCheckBox(opt_row, text="Move files", variable=self.move_var, width=90).pack(side="left", padx=2)

        ctk.CTkButton(opt_row, text="All", width=46, height=24, command=lambda: self.mapper.set_all_included(True)).pack(side="left", padx=2)
        ctk.CTkButton(opt_row, text="None", width=52, height=24, command=lambda: self.mapper.set_all_included(False)).pack(side="left", padx=2)

        self.default_count_entry = ctk.CTkEntry(opt_row, width=50)
        self.default_count_entry.insert(0, "20")
        self.default_count_entry.pack(side="right", padx=2)
        ctk.CTkButton(opt_row, text="Set All", width=52, command=self.apply_default_count).pack(side="right", padx=2)

        ratio_row = ctk.CTkFrame(right, fg_color="#1b2029", corner_radius=6)
        ratio_row.grid(row=3, column=0, sticky="ew", padx=8, pady=(4, 0))
        ctk.CTkLabel(ratio_row, text="Split Ratio:", font=ctk.CTkFont(size=11, weight="bold")).pack(side="left", padx=(8, 4), pady=5)

        self.ratio_train = ctk.CTkEntry(ratio_row, width=48)
        self.ratio_train.insert(0, "0.7")
        self.ratio_train.pack(side="left", padx=2, pady=5)
        ctk.CTkLabel(ratio_row, text="tr", font=ctk.CTkFont(size=11)).pack(side="left")

        self.ratio_val = ctk.CTkEntry(ratio_row, width=48)
        self.ratio_val.insert(0, "0.2")
        self.ratio_val.pack(side="left", padx=(6, 2), pady=5)
        ctk.CTkLabel(ratio_row, text="va", font=ctk.CTkFont(size=11)).pack(side="left")

        self.ratio_test = ctk.CTkEntry(ratio_row, width=48)
        self.ratio_test.insert(0, "0.1")
        self.ratio_test.pack(side="left", padx=(6, 2), pady=5)
        ctk.CTkLabel(ratio_row, text="te", font=ctk.CTkFont(size=11)).pack(side="left")

        self.mapper = ClassTransferMapperCanvas(right)
        self.mapper.grid(row=5, column=0, sticky="nsew", padx=6, pady=6)

        ctk.CTkButton(right, text="Add All Chosen Classes (Ratio Split)", height=36, command=self.run_mapped_transfer).grid(
            row=6, column=0, sticky="ew", padx=10, pady=(2, 10)
        )

        export_row = ctk.CTkFrame(right, fg_color="transparent")
        export_row.grid(row=6, column=0, sticky="ew", padx=10, pady=(2, 10))
        export_row.grid_columnconfigure(0, weight=1)
        export_row.grid_columnconfigure(1, weight=1)

        ctk.CTkButton(
            export_row,
            text="Add All Chosen Classes (Ratio Split)",
            height=36,
            command=self.run_mapped_transfer,
        ).grid(row=0, column=0, sticky="ew", padx=(0, 4))

        ctk.CTkButton(
            export_row,
            text="Export...",
            height=36,
            fg_color="#1f6feb",
            hover_color="#1958c2",
            command=self.open_export_augment_window,
        ).grid(row=0, column=1, sticky="ew", padx=(4, 0))

        # BOTTOM: Progress & status
        status = ctk.CTkFrame(self)
        status.grid(row=1, column=0, columnspan=3, sticky="ew", padx=8, pady=(0, 8))
        status.grid_columnconfigure(1, weight=1)
        self.status_label = ctk.CTkLabel(status, text="Ready")
        self.status_label.grid(row=0, column=0, padx=10, pady=6)
        self.progress_bar = ctk.CTkProgressBar(status)
        self.progress_bar.set(0)
        self.progress_bar.grid(row=0, column=1, sticky="ew", padx=(0, 10), pady=6)

    def set_status(self, current: int, total: int, message: str) -> None:
        def _update() -> None:
            self.status_label.configure(text=message)
            self.progress_bar.set(min(1.0, max(0.0, current / max(1, total))))
        self.after(0, _update)

    def pick_root_folder(self) -> None:
        folder = filedialog.askdirectory(initialdir=str(self.datasets_root))
        if folder:
            self.datasets_root = Path(folder).resolve()
            self.root_label.configure(text=str(self.datasets_root))
            self.refresh_datasets()

    def refresh_datasets(self) -> None:
        self.datasets_root.mkdir(parents=True, exist_ok=True)
        self.root_label.configure(text=str(self.datasets_root))
        self.datasets = get_available_datasets(self.datasets_root)

        for btn in self.ds_buttons.values():
            btn.destroy()
        self.ds_buttons.clear()

        names = [ds.name for ds in self.datasets]
        self.target_ds_combo.configure(values=names)

        for ds in self.datasets:
            btn = ctk.CTkButton(
                self.ds_listbox,
                text=ds.name,
                anchor="w",
                command=lambda name=ds.name: self.select_dataset(name),
            )
            btn.pack(fill="x", pady=2)
            self.ds_buttons[ds.name] = btn

        if self.datasets:
            keep = (
                self.current_ds.name
                if self.current_ds and any(d.name == self.current_ds.name for d in self.datasets)
                else self.datasets[0].name
            )
            self.select_dataset(keep)
        else:
            self.current_ds = None
            self.ds_title.configure(text="No datasets found")

    def open_export_augment_window(
        self,
        *,
        options: AugmentationWindowOptions | None = None,
    ) -> None:
        if not self.current_ds:
            messagebox.showwarning("No Dataset", "Select a source dataset first.")
            return
        ExportAugmentWindow(self, self.current_ds, options=options)

    def select_dataset(self, name: str) -> None:
        ds = next((d for d in self.datasets if d.name == name), None)
        if not ds:
            return
        self.current_ds = load_dataset(ds.yaml_path)
        self.ds_title.configure(text=f"{self.current_ds.name}  —  {self.current_ds.root}")

        stats = get_dataset_stats(self.current_ds)
        classes = get_classes(self.current_ds)

        self.card_classes.set_value(len(classes))
        self.card_images.set_value(stats.total_images)
        self.card_annotations.set_value(stats.total_annotations)
        self.card_unlabeled.set_value(stats.unlabeled_images)
        self.split_bar.set_summary(stats.split_summary.counts, stats.split_summary.ratios)

        lines = [
            f"{'ID':>3}  {'Class Name':<18}  {'Tot Img':>7}  {'Tot Inst':>8}  "
            f"{'train':>6}  {'val':>6}  {'test':>6}"
        ]
        lines.append("-" * 66)
        for cid, cname in classes.items():
            sc = stats.class_split_counts.get(cid) if hasattr(stats, "class_split_counts") else None
            tr = sc.images["train"] if sc else 0
            va = sc.images["val"] if sc else 0
            te = sc.images["test"] if sc else 0
            lines.append(
                f"{cid:>3}  {cname:<18}  "
                f"{stats.class_image_counts.get(cid, 0):>7}  "
                f"{stats.class_instance_counts.get(cid, 0):>8}  "
                f"{tr:>6}  {va:>6}  {te:>6}"
            )
        self.class_table.configure(state="normal")
        self.class_table.delete("1.0", "end")
        self.class_table.insert("1.0", "\n".join(lines))
        self.class_table.configure(state="disabled")

        filter_vals = ["all"] + [f"{k}: {v}" for k, v in classes.items()]
        self.class_filter.configure(values=filter_vals)
        if self.class_filter.get() not in filter_vals:
            self.class_filter.set("all")

        other_names = [d.name for d in self.datasets if d.name != self.current_ds.name]
        if other_names:
            self.target_ds_combo.configure(values=other_names)
            if self.target_ds_combo.get() not in other_names:
                self.target_ds_combo.set(other_names[0])

        self.sync_mapper_classes()
        self.load_sample_pool()

    def sync_mapper_classes(self) -> None:
        if not self.current_ds:
            return
        src_classes = get_classes(self.current_ds)
        target_name = self.target_ds_combo.get()
        target_ds = next((d for d in self.datasets if d.name == target_name), None)
        dst_classes = get_classes(target_ds) if target_ds else src_classes
        default_count = max(0, int(self.default_count_entry.get() or "20"))
        self.mapper.set_classes(src_classes, dst_classes, default_count=default_count)

    def apply_default_count(self) -> None:
        try:
            val = max(0, int(self.default_count_entry.get()))
        except ValueError:
            return
        self.mapper.set_default_counts(val)

    def add_target_class_dialog(self) -> None:
        target_name = self.target_ds_combo.get()
        target_ds = next((d for d in self.datasets if d.name == target_name), None)
        if not target_ds:
            return
        dlg = ctk.CTkInputDialog(title="Add Target Class", text="Enter new class name:")
        cname = dlg.get_input()
        if not cname:
            return
        next_id = (max(target_ds.names.keys()) + 1) if target_ds.names else 0
        target_ds.names[next_id] = cname.strip()
        _write_yaml_names(target_ds)
        self.sync_mapper_classes()

    def open_create_dataset_dialog(self) -> None:
        dlg = ctk.CTkInputDialog(
            title="New YOLO26 Dataset",
            text="Format: name,class1,class2,...  (e.g. ds3,car,person)",
        )
        raw = dlg.get_input()
        if raw is None:
            return

        parts = [p.strip() for p in raw.split(",") if p.strip()]
        if len(parts) < 2:
            messagebox.showwarning(
                "Invalid Input",
                "Enter a dataset name and at least one class, separated by commas.\nExample: ds3,car,person",
            )
            return

        ds_name, class_names = parts[0], parts[1:]
        try:
            created = create_dataset(self.datasets_root, ds_name, class_names)
        except Exception as exc:
            messagebox.showerror("Create Dataset Failed", str(exc))
            return

        self.refresh_datasets()
        self.select_dataset(created.name)
        messagebox.showinfo("Dataset Created", f"Created at:\n{created.root}")

    def open_rename_dialog(self) -> None:
        if not self.current_ds:
            return
        dlg = ctk.CTkInputDialog(title="Rename Class", text="Enter class_id:new_name (e.g. 0:bike):")
        raw = dlg.get_input()
        if not raw or ":" not in raw:
            return
        cid_str, new_name = raw.split(":", 1)
        rename_class(self.current_ds, int(cid_str.strip()), new_name.strip())
        self.select_dataset(self.current_ds.name)

    def open_remap_dialog(self) -> None:
        if not self.current_ds:
            return
        dlg = ctk.CTkInputDialog(title="Remap Class ID", text="Enter old_id:new_id (e.g. 0:3):")
        raw = dlg.get_input()
        if not raw or ":" not in raw:
            return
        old_id, new_id = [int(x.strip()) for x in raw.split(":", 1)]
        self.runner.submit(
            remap_class_id,
            self.current_ds,
            old_id,
            new_id,
            merge_if_exists=True,
            on_progress=self.set_status,
            on_done=lambda _n: self.after(0, lambda: self.select_dataset(self.current_ds.name)),
            on_error=lambda e: self.after(0, lambda: messagebox.showerror("Remap Error", str(e))),
        )

    def open_resplit_dialog(self) -> None:
        if not self.current_ds:
            return
        dlg = ctk.CTkInputDialog(title="Change Split Ratios", text="Enter train,val,test (e.g. 0.7,0.2,0.1):")
        raw = dlg.get_input()
        if not raw:
            return
        t, v, te = [float(x.strip()) for x in raw.split(",")]
        ratios: dict[SplitName, float] = {"train": t, "val": v, "test": te}
        self.runner.submit(
            change_split_distribution,
            self.current_ds,
            ratios,
            on_progress=self.set_status,
            on_done=lambda _c: self.after(0, lambda: self.select_dataset(self.current_ds.name)),
            on_error=lambda e: self.after(0, lambda: messagebox.showerror("Resplit Error", str(e))),
        )

    def load_sample_pool(self) -> None:
        if not self.current_ds:
            return
        limit = max(1, int(self.sample_limit_entry.get() or "100"))
        split_val = self.split_filter.get()
        splits = SPLITS if split_val == "all" else (split_val,)  # type: ignore[arg-type]

        cls_choice = self.class_filter.get()
        samples: list[SampleRecord] = []
        seen_paths: set[Path] = set()

        if cls_choice == "all":
            for split in splits:
                for img_path in iter_split_images(self.current_ds.split_images[split]):
                    if img_path in seen_paths:
                        continue
                    seen_paths.add(img_path)
                    lbl_path = label_path_for_image(self.current_ds, split, img_path)
                    samples.append(
                        SampleRecord(
                            dataset_name=self.current_ds.name,
                            split=split,
                            image_path=img_path,
                            label_path=lbl_path,
                            labels=parse_label_file(lbl_path),
                        )
                    )
                    if len(samples) >= limit:
                        break
                if len(samples) >= limit:
                    break
        else:
            cid = int(cls_choice.split(":", 1)[0])
            samples = get_samples_by_class(self.current_ds, cid, limit=limit, splits=splits)

        self.samples_pool = samples
        self.current_sample_idx = 0

        labels_list: list[str] = []
        self.sample_labels_map.clear()
        for i, s in enumerate(samples):
            entry = f"{i + 1:03d} | {s.split} | {s.image_path.name} ({len(s.labels)} boxes)"
            labels_list.append(entry)
            self.sample_labels_map[entry] = i

        if labels_list:
            self.sample_picker.configure(values=labels_list)
            self.sample_picker.set(labels_list[0])
        else:
            self.sample_picker.configure(values=["(no matching samples)"])
            self.sample_picker.set("(no matching samples)")

        self.render_current_sample()

    def on_sample_picked(self, choice: str) -> None:
        if choice in self.sample_labels_map:
            self.current_sample_idx = self.sample_labels_map[choice]
            self.render_current_sample()

    def prev_sample(self) -> None:
        if not self.samples_pool:
            return
        self.current_sample_idx = (self.current_sample_idx - 1) % len(self.samples_pool)
        self._sync_picker_and_render()

    def next_sample(self) -> None:
        if not self.samples_pool:
            return
        self.current_sample_idx = (self.current_sample_idx + 1) % len(self.samples_pool)
        self._sync_picker_and_render()

    def _sync_picker_and_render(self) -> None:
        vals = self.sample_picker.cget("values")
        if vals and 0 <= self.current_sample_idx < len(vals):
            self.sample_picker.set(vals[self.current_sample_idx])
        self.render_current_sample()

    def render_current_sample(self) -> None:
        self.sample_canvas.delete("all")
        cw = max(240, self.sample_canvas.winfo_width())
        ch = max(180, self.sample_canvas.winfo_height())

        if not self.current_ds or not self.samples_pool:
            self.sample_canvas.create_text(cw // 2, ch // 2, text="No sample to display", fill="#94a3b8")
            self.sample_meta_label.configure(text="Sample: 0 / 0")
            return

        sample = self.samples_pool[self.current_sample_idx]
        rendered = render_sample_image(sample, self.current_ds.names, line_width=3)
        rendered.thumbnail((cw - 12, ch - 12))
        self._preview_photo = ImageTk.PhotoImage(rendered)
        self.sample_canvas.create_image(cw // 2, ch // 2, image=self._preview_photo)

        cls_summary = ", ".join(
            f"{cid}:{self.current_ds.names.get(cid, '?')}" for cid in sorted(sample.class_ids)
        ) or "none"
        self.sample_meta_label.configure(
            text=(
                f"Sample {self.current_sample_idx + 1} / {len(self.samples_pool)}  •  "
                f"split: {sample.split}  •  boxes: {len(sample.labels)}  •  classes: {cls_summary}"
            )
        )

    def remove_current_sample(self) -> None:
        if not self.current_ds or not self.samples_pool:
            return
        sample = self.samples_pool[self.current_sample_idx]
        if not messagebox.askyesno("Confirm Delete", f"Delete {sample.image_path.name} and its label?"):
            return
        self.runner.submit(
            remove_samples,
            self.current_ds,
            [sample.image_path],
            on_progress=self.set_status,
            on_done=lambda _n: self.after(0, lambda: self.select_dataset(self.current_ds.name)),
            on_error=lambda e: self.after(0, lambda: messagebox.showerror("Delete Error", str(e))),
        )

    def run_mapped_transfer(self) -> None:
        if not self.current_ds:
            return
        target_name = self.target_ds_combo.get()
        target_ds = next((d for d in self.datasets if d.name == target_name), None)
        if not target_ds:
            messagebox.showwarning("Target Missing", "Choose a target dataset first.")
            return

        active_map, active_counts = self.mapper.get_active_transfer_plan()
        if not active_map:
            messagebox.showinfo("Nothing Selected", "Check at least one source class to transfer.")
            return

        try:
            ratios: dict[SplitName, float] = {
                "train": float(self.ratio_train.get() or 0),
                "val": float(self.ratio_val.get() or 0),
                "test": float(self.ratio_test.get() or 0),
            }
        except ValueError:
            messagebox.showerror("Invalid Ratio", "Enter numeric train, val, and test split weights.")
            return

        if sum(max(0.0, v) for v in ratios.values()) <= 0:
            messagebox.showerror("Invalid Ratio", "At least one split ratio must be greater than 0.")
            return

        move = self.move_var.get()

        def _on_done(summary: dict[SplitName, int]) -> None:
            def _ui() -> None:
                self.select_dataset(self.current_ds.name)
                messagebox.showinfo(
                    "Transfer Complete",
                    f"Added to {target_ds.name}:\n"
                    f"train: {summary['train']} | val: {summary['val']} | test: {summary['test']}",
                )
            self.after(0, _ui)

        self.runner.submit(
            transfer_with_mapping_ratios,
            self.current_ds,
            target_ds,
            active_map,
            active_counts,
            split_ratios=ratios,
            move=move,
            on_progress=self.set_status,
            on_done=_on_done,
            on_error=lambda e: self.after(0, lambda: messagebox.showerror("Transfer Error", str(e))),
        )




if __name__ == "__main__":
    app = Yolo26ManagerApp("./datasets")
    app.mainloop()

