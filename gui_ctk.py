from __future__ import annotations

import random
import shutil
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox
from typing import Callable

import customtkinter as ctk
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
    transfer_class_samples,
    visualize_samples,
)
from yolo_manager.discovery import SPLITS, iter_split_images, label_path_for_image, parse_label_file, write_label_file
from yolo_manager.gui_adapter import GuiTaskRunner
from yolo_manager.models import DatasetInfo, SampleRecord, SplitName

ctk.set_appearance_mode("dark")
ctk.set_default_color_theme("blue")


def class_color_hex(class_id: int) -> str:
    rng = random.Random(class_id * 9973 + 17)
    r = rng.randint(90, 255)
    g = rng.randint(90, 255)
    b = rng.randint(90, 255)
    return f"#{r:02x}{g:02x}{b:02x}"


def transfer_with_mapping(
    source: DatasetInfo,
    target: DatasetInfo,
    mapping: dict[int, int],
    counts_per_class: dict[int, int],
    *,
    target_split: SplitName = "train",
    move: bool = False,
    seed: int | None = 42,
    progress: Callable[[int, int, str], None] | None = None,
) -> int:
    """Transfer selected source classes using an explicit {src_class_id: dst_class_id} map."""
    total_transferred = 0
    items = [(src_id, dst_id) for src_id, dst_id in mapping.items() if src_id in source.names]
    total_steps = max(1, len(items))

    for step, (src_id, dst_id) in enumerate(items, start=1):
        count = max(0, counts_per_class.get(src_id, 0))
        if count == 0:
            continue

        # Ensure target yaml knows dst_id
        if dst_id not in target.names:
            target.names[dst_id] = source.names[src_id]
            yaml_payload = {
                "path": str(target.root),
                "train": "images/train",
                "val": "images/val",
                "test": "images/test",
                "names": {int(k): str(v) for k, v in sorted(target.names.items())},
            }
            import yaml
            with target.yaml_path.open("w", encoding="utf-8") as f:
                yaml.safe_dump(yaml_payload, f, sort_keys=False)

        # Find candidate samples across splits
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
        selected = candidates[:count]

        dst_img_dir = target.split_images[target_split]
        dst_lbl_dir = target.split_labels[target_split]
        dst_img_dir.mkdir(parents=True, exist_ok=True)
        dst_lbl_dir.mkdir(parents=True, exist_ok=True)

        for split, src_img, src_lbl in selected:
            dst_img = dst_img_dir / f"{source.name}_{split}_{src_img.name}"
            dst_lbl = dst_lbl_dir / f"{dst_img.stem}.txt"

            if move:
                shutil.move(str(src_img), str(dst_img))
                if src_lbl.exists():
                    shutil.move(str(src_lbl), str(dst_lbl))
            else:
                shutil.copy2(src_img, dst_img)
                if src_lbl.exists():
                    shutil.copy2(src_lbl, dst_lbl)

            if dst_lbl.exists():
                labels = parse_label_file(dst_lbl)
                for lbl in labels:
                    if lbl.class_id == src_id:
                        lbl.class_id = dst_id
                write_label_file(dst_lbl, labels)

            total_transferred += 1

        if progress:
            progress(step, total_steps, f"Mapped class {src_id} -> {dst_id}")

    return total_transferred


class ClassTransferMapperCanvas(ctk.CTkFrame):
    """Graph-edge-like mapping widget: checkboxes on left, bezier edges, target classes on right."""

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

        top = ctk.CTkFrame(self, fg_color="transparent")
        top.pack(fill="x", padx=8, pady=(8, 4))
        ctk.CTkLabel(top, text="Class Mapping Graph", font=ctk.CTkFont(weight="bold")).pack(side="left")
        ctk.CTkLabel(
            top,
            text="Click a left node, then a right node (or use dropdowns)",
            text_color="gray70",
            font=ctk.CTkFont(size=11),
        ).pack(side="right")

        self.canvas = tk.Canvas(
            self,
            height=240,
            bg="#181a1f",
            highlightthickness=1,
            highlightbackground="#2f3542",
        )
        self.canvas.pack(fill="both", expand=True, padx=8, pady=4)
        self.canvas.bind("<Configure>", lambda _e: self.redraw())
        self.canvas.bind("<Button-1>", self._on_canvas_click)

        self.controls_frame = ctk.CTkScrollableFrame(self, height=130)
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
            self.mapping[src_id] = matched_dst if matched_dst is not None else (src_id if src_id in self.dst_classes else fallback_dst)
            self.included_vars[src_id] = tk.BooleanVar(value=matched_dst is not None)
            self.counts_per_class[src_id] = default_count

        self._rebuild_controls()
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
        active_counts = {
            src_id: self.counts_per_class.get(src_id, 0)
            for src_id in active_map
        }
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

            color = class_color_hex(src_id)
            swatch = tk.Canvas(row, width=14, height=14, bg=color, highlightthickness=0)
            swatch.pack(side="left", padx=(0, 6))

            chk = ctk.CTkCheckBox(
                row,
                text=f"{src_id}: {src_name}",
                variable=self.included_vars[src_id],
                width=150,
                command=self._on_widget_change,
            )
            chk.pack(side="left")

            dst_id = self.mapping[src_id]
            dst_label = f"{dst_id}: {self.dst_classes.get(dst_id, f'class_{dst_id}')}"
            combo = ctk.CTkComboBox(
                row,
                values=dst_options,
                width=145,
                command=lambda choice, s_id=src_id: self._on_combo_change(s_id, choice),
            )
            combo.set(dst_label)
            combo.pack(side="left", padx=4)

            count_entry = ctk.CTkEntry(row, width=62)
            count_entry.insert(0, str(self.counts_per_class.get(src_id, 20)))
            count_entry.bind(
                "<FocusOut>",
                lambda _e, s_id=src_id, ent=count_entry: self._on_count_change(s_id, ent.get()),
            )
            count_entry.pack(side="right")
            ctk.CTkLabel(row, text="n=", font=ctk.CTkFont(size=11)).pack(side="right")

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
        left_zone_max = width * 0.34
        right_zone_min = width * 0.66

        if event.x <= left_zone_max:
            best_id = self._nearest_node(self._src_y, event.y)
            if best_id is not None:
                self._active_src_id = best_id
                self.included_vars[best_id].set(True)
                self.redraw()
        elif event.x >= right_zone_min and self._active_src_id is not None:
            best_dst = self._nearest_node(self._dst_y, event.y)
            if best_dst is not None:
                self.mapping[self._active_src_id] = best_dst
                self._active_src_id = None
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
        h = max(160, self.canvas.winfo_height())

        src_ids = list(self.src_classes.keys())
        dst_ids = sorted(set(self.dst_classes.keys()) | set(self.mapping.values()))
        if not src_ids:
            self.canvas.create_text(w / 2, h / 2, text="Select a source dataset", fill="#9aa5b1")
            return

        src_x = 18
        src_box_w = min(160, w * 0.28)
        dst_box_w = min(160, w * 0.28)
        dst_x = w - dst_box_w - 18

        self._src_y.clear()
        self._dst_y.clear()

        src_step = (h - 24) / max(1, len(src_ids))
        for i, src_id in enumerate(src_ids):
            y = 12 + (i + 0.5) * src_step
            self._src_y[src_id] = y
            color = class_color_hex(src_id)
            active = src_id == self._active_src_id
            included = self.included_vars.get(src_id, tk.BooleanVar(value=False)).get()

            outline = "#ffffff" if active else color
            fill = "#242b38" if included else "#17191e"
            self.canvas.create_rectangle(src_x, y - 13, src_x + src_box_w, y + 13, fill=fill, outline=outline, width=2 if active else 1)
            self.canvas.create_oval(src_x + src_box_w - 5, y - 5, src_x + src_box_w + 5, y + 5, fill=color, outline="#181a1f")
            label = f"{src_id}:{self.src_classes[src_id]}"
            self.canvas.create_text(src_x + 8, y, text=label, anchor="w", fill="#e6edf3" if included else "#7d8590", font=("TkDefaultFont", 9))

        dst_step = (h - 24) / max(1, len(dst_ids))
        for i, dst_id in enumerate(dst_ids):
            y = 12 + (i + 0.5) * dst_step
            self._dst_y[dst_id] = y
            color = class_color_hex(dst_id)
            self.canvas.create_rectangle(dst_x, y - 13, dst_x + dst_box_w, y + 13, fill="#20242c", outline=color, width=1)
            self.canvas.create_oval(dst_x - 5, y - 5, dst_x + 5, y + 5, fill=color, outline="#181a1f")
            label = f"{dst_id}:{self.dst_classes.get(dst_id, f'class_{dst_id}')}"
            self.canvas.create_text(dst_x + 8, y, text=label, anchor="w", fill="#e6edf3", font=("TkDefaultFont", 9))

        # Draw graph-edge Bezier curves for included classes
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
            ctrl_dx = max(40.0, (x1 - x0) * 0.45)
            color = class_color_hex(src_id)
            self.canvas.create_line(
                x0, y0,
                x0 + ctrl_dx, y0,
                x1 - ctrl_dx, y1,
                x1, y1,
                smooth=True,
                splinesteps=24,
                fill=color,
                width=3,
            )


class Yolo26ManagerApp(ctk.CTk):
    def __init__(self, initial_root: str | Path = "./datasets") -> None:
        super().__init__()
        self.title("YOLO26 Dataset Manager")
        self.geometry("1420x860")

        self.runner = GuiTaskRunner(max_workers=1)
        self.datasets_root = Path(initial_root)
        self.datasets: list[DatasetInfo] = []
        self.current_ds: DatasetInfo | None = None
        self.current_samples: list[SampleRecord] = []
        self._preview_photo: ImageTk.PhotoImage | None = None

        self._build_layout()
        self.refresh_datasets()

    def _build_layout(self) -> None:
        self.grid_columnconfigure(0, weight=0, minsize=240)
        self.grid_columnconfigure(1, weight=1, minsize=520)
        self.grid_columnconfigure(2, weight=0, minsize=390)
        self.grid_rowconfigure(0, weight=1)
        self.grid_rowconfigure(1, weight=0)

        # LEFT: Available datasets
        left = ctk.CTkFrame(self)
        left.grid(row=0, column=0, sticky="nsew", padx=(8, 4), pady=8)
        left.grid_rowconfigure(2, weight=1)

        ctk.CTkLabel(left, text="Datasets", font=ctk.CTkFont(size=16, weight="bold")).grid(row=0, column=0, padx=10, pady=(10, 4), sticky="w")

        btn_row = ctk.CTkFrame(left, fg_color="transparent")
        btn_row.grid(row=1, column=0, sticky="ew", padx=8, pady=4)
        ctk.CTkButton(btn_row, text="Folder", width=70, command=self.pick_root_folder).pack(side="left", padx=2)
        ctk.CTkButton(btn_row, text="Refresh", width=70, command=self.refresh_datasets).pack(side="left", padx=2)
        ctk.CTkButton(btn_row, text="+ New", width=70, command=self.open_create_dataset_dialog).pack(side="right", padx=2)

        self.ds_listbox = ctk.CTkScrollableFrame(left)
        self.ds_listbox.grid(row=2, column=0, sticky="nsew", padx=8, pady=(4, 8))
        self.ds_buttons: dict[str, ctk.CTkButton] = {}

        # MIDDLE: Stats, class actions, and sample visualizer
        mid = ctk.CTkFrame(self)
        mid.grid(row=0, column=1, sticky="nsew", padx=4, pady=8)
        mid.grid_rowconfigure(3, weight=1)
        mid.grid_columnconfigure(0, weight=1)

        self.ds_title = ctk.CTkLabel(mid, text="No dataset selected", font=ctk.CTkFont(size=18, weight="bold"))
        self.ds_title.grid(row=0, column=0, sticky="w", padx=12, pady=(10, 4))

        self.summary_label = ctk.CTkLabel(mid, text="Splits: -", text_color="gray75")
        self.summary_label.grid(row=1, column=0, sticky="w", padx=12, pady=(0, 6))

        # Class table + mutations bar
        class_section = ctk.CTkFrame(mid)
        class_section.grid(row=2, column=0, sticky="ew", padx=10, pady=4)
        class_section.grid_columnconfigure(0, weight=1)

        self.class_table = ctk.CTkTextbox(class_section, height=140, state="disabled")
        self.class_table.grid(row=0, column=0, columnspan=5, sticky="ew", padx=6, pady=6)

        ctk.CTkButton(class_section, text="Rename Class", width=110, command=self.open_rename_dialog).grid(row=1, column=0, padx=4, pady=4)
        ctk.CTkButton(class_section, text="Remap Class ID", width=115, command=self.open_remap_dialog).grid(row=1, column=1, padx=4, pady=4)
        ctk.CTkButton(class_section, text="Resplit Ratios", width=115, command=self.open_resplit_dialog).grid(row=1, column=2, padx=4, pady=4)
        ctk.CTkButton(class_section, text="Remove Shown", width=115, fg_color="#8b2635", hover_color="#6e1d29", command=self.remove_shown_samples).grid(row=1, column=3, padx=4, pady=4)

        # Sample preview controls & canvas
        preview_box = ctk.CTkFrame(mid)
        preview_box.grid(row=3, column=0, sticky="nsew", padx=10, pady=(4, 10))
        preview_box.grid_rowconfigure(1, weight=1)
        preview_box.grid_columnconfigure(0, weight=1)

        ctrl = ctk.CTkFrame(preview_box, fg_color="transparent")
        ctrl.grid(row=0, column=0, sticky="ew", padx=6, pady=6)

        self.class_filter = ctk.CTkComboBox(ctrl, values=["all"], width=160)
        self.class_filter.set("all")
        self.class_filter.pack(side="left", padx=3)

        self.split_filter = ctk.CTkComboBox(ctrl, values=["all", "train", "val", "test"], width=100)
        self.split_filter.set("all")
        self.split_filter.pack(side="left", padx=3)

        self.sample_limit_entry = ctk.CTkEntry(ctrl, width=55)
        self.sample_limit_entry.insert(0, "8")
        self.sample_limit_entry.pack(side="left", padx=3)

        ctk.CTkButton(ctrl, text="Load Samples", width=105, command=self.load_preview_samples).pack(side="left", padx=4)

        self.preview_canvas = tk.Canvas(preview_box, bg="#14161a", highlightthickness=0)
        self.preview_canvas.grid(row=1, column=0, sticky="nsew", padx=6, pady=(0, 6))

        # RIGHT: Graph-edge transfer mapper
        right = ctk.CTkFrame(self)
        right.grid(row=0, column=2, sticky="nsew", padx=(4, 8), pady=8)
        right.grid_rowconfigure(4, weight=1)
        right.grid_columnconfigure(0, weight=1)

        ctk.CTkLabel(right, text="Transfer Classes", font=ctk.CTkFont(size=16, weight="bold")).grid(row=0, column=0, sticky="w", padx=10, pady=(10, 4))

        tgt_row = ctk.CTkFrame(right, fg_color="transparent")
        tgt_row.grid(row=1, column=0, sticky="ew", padx=8, pady=2)
        ctk.CTkLabel(tgt_row, text="Target:").pack(side="left", padx=(0, 4))
        self.target_ds_combo = ctk.CTkComboBox(tgt_row, values=[], width=190, command=lambda _v: self.sync_mapper_classes())
        self.target_ds_combo.pack(side="left", padx=2)
        ctk.CTkButton(tgt_row, text="+Cls", width=48, command=self.add_target_class_dialog).pack(side="right")

        opt_row = ctk.CTkFrame(right, fg_color="transparent")
        opt_row.grid(row=2, column=0, sticky="ew", padx=8, pady=2)
        self.target_split_combo = ctk.CTkComboBox(opt_row, values=["train", "val", "test"], width=95)
        self.target_split_combo.set("train")
        self.target_split_combo.pack(side="left", padx=2)

        self.move_var = tk.BooleanVar(value=False)
        ctk.CTkCheckBox(opt_row, text="Move files", variable=self.move_var).pack(side="left", padx=8)

        self.default_count_entry = ctk.CTkEntry(opt_row, width=58)
        self.default_count_entry.insert(0, "20")
        self.default_count_entry.pack(side="right", padx=2)
        ctk.CTkButton(opt_row, text="Set All", width=55, command=self.apply_default_count).pack(side="right", padx=2)

        self.mapper = ClassTransferMapperCanvas(right)
        self.mapper.grid(row=4, column=0, sticky="nsew", padx=6, pady=6)

        ctk.CTkButton(right, text="Execute Mapped Transfer", height=36, command=self.run_mapped_transfer).grid(row=5, column=0, sticky="ew", padx=10, pady=(2, 10))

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
            self.datasets_root = Path(folder)
            self.refresh_datasets()

    def refresh_datasets(self) -> None:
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
            keep = self.current_ds.name if self.current_ds and any(d.name == self.current_ds.name for d in self.datasets) else self.datasets[0].name
            self.select_dataset(keep)
        else:
            self.current_ds = None
            self.ds_title.configure(text="No datasets found")

    def select_dataset(self, name: str) -> None:
        ds = next((d for d in self.datasets if d.name == name), None)
        if not ds:
            return
        self.current_ds = load_dataset(ds.yaml_path)
        self.ds_title.configure(text=f"{self.current_ds.name}  ({self.current_ds.root})")

        stats = get_dataset_stats(self.current_ds)
        s = stats.split_summary
        self.summary_label.configure(
            text=(
                f"Images: {stats.total_images} | Annotations: {stats.total_annotations} | "
                f"Unlabeled: {stats.unlabeled_images} | "
                f"train: {s.counts['train']} ({s.ratios['train']:.0%}) | "
                f"val: {s.counts['val']} ({s.ratios['val']:.0%}) | "
                f"test: {s.counts['test']} ({s.ratios['test']:.0%})"
            )
        )

        classes = get_classes(self.current_ds)
        lines = [f"{'ID':>3}  {'Class Name':<22}  {'Instances':>9}  {'Images':>7}"]
        lines.append("-" * 48)
        for cid, cname in classes.items():
            lines.append(
                f"{cid:>3}  {cname:<22}  "
                f"{stats.class_instance_counts.get(cid, 0):>9}  "
                f"{stats.class_image_counts.get(cid, 0):>7}"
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
        self.load_preview_samples()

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
        import yaml
        with target_ds.yaml_path.open("w", encoding="utf-8") as f:
            yaml.safe_dump(
                {
                    "path": str(target_ds.root),
                    "train": "images/train",
                    "val": "images/val",
                    "test": "images/test",
                    "names": dict(sorted(target_ds.names.items())),
                },
                f,
                sort_keys=False,
            )
        self.sync_mapper_classes()

    def open_create_dataset_dialog(self) -> None:
        dlg = ctk.CTkInputDialog(title="New YOLO26 Dataset", text="Name,comma-separated classes (e.g. ds3,car,person):")
        raw = dlg.get_input()
        if not raw or "," not in raw:
            return
        parts = [p.strip() for p in raw.split(",") if p.strip()]
        ds_name, class_names = parts[0], parts[1:]
        create_dataset(self.datasets_root, ds_name, class_names)
        self.refresh_datasets()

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

    def load_preview_samples(self) -> None:
        if not self.current_ds:
            return
        limit = max(1, int(self.sample_limit_entry.get() or "8"))
        split_val = self.split_filter.get()
        splits = SPLITS if split_val == "all" else (split_val,)  # type: ignore[arg-type]

        cls_choice = self.class_filter.get()
        if cls_choice == "all":
            samples: list[SampleRecord] = []
            for cid in sorted(self.current_ds.names.keys()):
                samples.extend(get_samples_by_class(self.current_ds, cid, limit=max(1, limit // max(1, len(self.current_ds.names))), splits=splits))
            samples = samples[:limit]
        else:
            cid = int(cls_choice.split(":", 1)[0])
            samples = get_samples_by_class(self.current_ds, cid, limit=limit, splits=splits)

        self.current_samples = samples
        grid = visualize_samples(samples, self.current_ds.names, cols=4, tile_size=(220, 170))
        cw = max(320, self.preview_canvas.winfo_width())
        ch = max(180, self.preview_canvas.winfo_height())
        grid.thumbnail((cw, ch))
        self._preview_photo = ImageTk.PhotoImage(grid)
        self.preview_canvas.delete("all")
        self.preview_canvas.create_image(cw // 2, ch // 2, image=self._preview_photo)

    def remove_shown_samples(self) -> None:
        if not self.current_ds or not self.current_samples:
            return
        paths = [s.image_path for s in self.current_samples]
        if not messagebox.askyesno("Confirm Removal", f"Delete {len(paths)} shown samples and their labels?"):
            return
        self.runner.submit(
            remove_samples,
            self.current_ds,
            paths,
            on_progress=self.set_status,
            on_done=lambda _n: self.after(0, lambda: self.select_dataset(self.current_ds.name)),
            on_error=lambda e: self.after(0, lambda: messagebox.showerror("Remove Error", str(e))),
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

        target_split: SplitName = self.target_split_combo.get()  # type: ignore[assignment]
        move = self.move_var.get()

        def _refresh_both(_total: int) -> None:
            def _ui() -> None:
                self.select_dataset(self.current_ds.name)
            self.after(0, _ui)

        self.runner.submit(
            transfer_with_mapping,
            self.current_ds,
            target_ds,
            active_map,
            active_counts,
            target_split=target_split,
            move=move,
            on_progress=self.set_status,
            on_done=_refresh_both,
            on_error=lambda e: self.after(0, lambda: messagebox.showerror("Transfer Error", str(e))),
        )


if __name__ == "__main__":
    app = Yolo26ManagerApp("./datasets")
    app.mainloop()