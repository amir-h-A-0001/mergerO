from __future__ import annotations

"""Main YOLO26 Dataset Manager application window."""

import argparse
import json
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox

import customtkinter as ctk
from PIL import Image, ImageTk

from yolo_manager import (
    apply_dataset_downsample,
    change_split_distribution,
    create_dataset,
    export_dataset_downsample,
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
from yolo_manager.discovery import SPLITS, iter_split_images, label_path_for_image, parse_label_file
from yolo_manager.gui_adapter import GuiTaskRunner
from yolo_manager.models import (
    NO_LABEL_ID,
    NO_LABEL_NAME,
    NO_LABEL_OPTION,
    DatasetInfo,
    LabelLine,
    SampleRecord,
    SplitName,
)
from yolo_manager.stats import get_class_sample_counts
from yolo_manager.transfer import (
    build_single_conflict,
    build_transfer_items,
    find_conflicts,
    hidden_source_ids,
    normalize_ratios,
    transfer_single_sample,
)
from yolo_manager.undo import (
    UndoJournal,
    make_undo_entry,
    single_sample_touched_paths,
    snapshot_paths,
    transfer_touched_paths,
)

from .dialogs import (
    ClassSplitRatiosDialog,
    ConflictChoiceDialog,
    ConflictReviewDialog,
    DownsampleDialog,
    MoveSampleDialog,
)
from .export_window import AugmentationWindowOptions, ExportAugmentWindow
from .helpers import _write_yaml_names, transfer_with_mapping_ratios
from .mapper import ClassTransferMapperCanvas
from .theme import (
    BLUE_BORDER,
    BLUE_HOVER,
    BLUE_PRIMARY,
    BLUE_SOFT,
    BLUE_SOFT_HOVER,
    CANVAS_BG,
    SURFACE,
    TEXT_MUTED,
    ToolTip,
    tip,
)
from .widgets import SplitRatioBar, StatCard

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
        self._preferred_sample_after_reload: Path | None = None

        # Inspector zoom/pan state
        self._render_base: Image.Image | None = None
        self._fit_scale: float = 1.0
        self._zoom: float = 1.0
        self._pan_x: float = 0.0
        self._pan_y: float = 0.0
        self._drag_origin: tuple[float, float] | None = None

        # Pop-out mapping studio
        self._mapper_window: ctk.CTkToplevel | None = None
        self._pop_mapper: ClassTransferMapperCanvas | None = None
        self._mapper_toggle: ctk.CTkButton | None = None
        self._right_panel: ctk.CTkFrame | None = None

        # Bounded undo stack for recent single-sample and batch mutations.
        self.undo_journal = UndoJournal(maxlen=25)
        ui_state = self._load_ui_state()
        self._mapper_split_ratio = float(ui_state.get("mapper_split_ratio", 0.56))
        self._skip_sample_review = bool(ui_state.get("skip_sample_review", False))
        self._per_class_split_ratios: dict[int, dict[SplitName, float]] = self._load_class_split_ratios(ui_state)
        self._toast_after: str | None = None

        self._build_layout()
        self._refresh_undo_state()
        self.bind("<Control-z>", self._on_ctrl_z)
        self.bind("<Control-Z>", self._on_ctrl_z)
        self.refresh_datasets()

    # --- persisted UI state / status / undo --------------------------------
    @staticmethod
    def _ui_state_path() -> Path:
        return Path.home() / ".yolo26-manager" / "ui_state.json"

    def _load_ui_state(self) -> dict[str, object]:
        try:
            data = json.loads(self._ui_state_path().read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else {}
        except (OSError, ValueError, TypeError):
            return {}

    @staticmethod
    def _load_class_split_ratios(ui_state: dict[str, object]) -> dict[int, dict[SplitName, float]]:
        raw = ui_state.get("per_class_split_ratios")
        if not isinstance(raw, dict):
            return {}
        out: dict[int, dict[SplitName, float]] = {}
        for cid_key, ratios in raw.items():
            try:
                cid = int(cid_key)
                if not isinstance(ratios, dict):
                    continue
                cleaned = {
                    s: max(0.0, float(ratios.get(s, 0.0)))
                    for s in SPLITS
                }
                if all(v == 0.0 for v in cleaned.values()):
                    continue
                out[cid] = normalize_ratios(cleaned)
            except (TypeError, ValueError):
                continue
        return out

    def _save_ui_state(self) -> None:
        try:
            path = self._ui_state_path()
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(
                json.dumps(
                    {
                        "mapper_split_ratio": self._mapper_split_ratio,
                        "skip_sample_review": self._skip_sample_review,
                        "per_class_split_ratios": {
                            str(cid): ratios
                            for cid, ratios in self._per_class_split_ratios.items()
                        },
                    }
                ),
                encoding="utf-8",
            )
        except OSError:
            pass

    def _on_mapper_split_change(self, ratio: float) -> None:
        self._mapper_split_ratio = ratio
        self._save_ui_state()

    def _set_skip_sample_review(self, value: bool) -> None:
        self._skip_sample_review = bool(value)
        self._save_ui_state()

    def set_status(self, current: int, total: int, message: str) -> None:
        def _update() -> None:
            self.status_label.configure(text=message)
            self.progress_bar.set(min(1.0, max(0.0, current / max(1, total))))
        self.after(0, _update)

    def show_toast(self, message: str, *, kind: str = "info", duration_ms: int = 3600) -> None:
        """Transient status toast; any previous toast is cleared first."""
        def _show() -> None:
            if self._toast_after is not None:
                self.after_cancel(self._toast_after)
            self._toast_after = None
            color = {
                "success": "#22c55e",
                "error": "#ef4444",
                "info": BLUE_PRIMARY,
            }.get(kind, BLUE_PRIMARY)
            self.toast_label.configure(text=message, text_color=color)
            self.toast_label.grid(row=0, column=3, padx=(6, 10), pady=6)
            self._toast_after = self.after(duration_ms, self._clear_toast)
            self.set_status(1, 1, message)
        self.after(0, _show)

    def _clear_toast(self) -> None:
        self._toast_after = None
        self.toast_label.configure(text="")
        self.toast_label.grid_forget()

    def _record_undo(
        self,
        kind: str,
        label: str,
        paths: list[Path],
        before: dict,
        metadata: dict | None = None,
    ) -> None:
        """Snapshot post-operation state and push a reversible journal entry."""
        after = snapshot_paths(paths)
        changed = any(
            before.get(p) != after.get(p) for p in paths
        )
        if not changed:
            return
        self.undo_journal.push(
            make_undo_entry(kind, label, before, after, metadata=metadata)
        )
        self._refresh_undo_state()

    def _refresh_undo_state(self) -> None:
        if not hasattr(self, "undo_button"):
            return
        entry = self.undo_journal.peek()
        conflicts = self.undo_journal.conflicts() if entry else []
        if entry is None:
            text, state = "Undo", "disabled"
            detail = "No recent reversible operation."
        elif conflicts:
            text, state = f"Undo: {entry.label}", "disabled"
            detail = "Files changed on disk since this operation — undo disabled."
        else:
            text, state = f"Undo: {entry.label}", "normal"
            detail = f"Undo {entry.label} (Ctrl+Z). {self.undo_journal.depth} operations queued."
        self.undo_button.configure(text=text[:38], state=state)
        self._undo_tooltip.text = detail

    def _on_ctrl_z(self, _event: tk.Event) -> str:
        focused = self.focus_get()
        if isinstance(
            focused,
            (tk.Entry, tk.Text, ctk.CTkEntry, ctk.CTkTextbox, ctk.CTkComboBox),
        ):
            return ""
        self.undo_last()
        return "break"

    def undo_last(self) -> None:
        self._refresh_undo_state()
        entry = self.undo_journal.peek()
        if entry is None:
            self.show_toast("Nothing to undo.", kind="info")
            return
        if self.undo_journal.conflicts():
            self._refresh_undo_state()
            messagebox.showwarning(
                "Undo Unavailable",
                "Files changed on disk since this operation, so undo would overwrite newer edits.",
                parent=self,
            )
            return
        try:
            undone = self.undo_journal.undo()
        except Exception as exc:
            messagebox.showerror("Undo Failed", str(exc), parent=self)
            return
        self.refresh_datasets()
        self._refresh_undo_state()
        self.show_toast(f"Undone: {undone.label}", kind="success")

    def refresh_after_mutation(
        self,
        message: str,
        *,
        kind: str = "success",
        preserve_selection: bool = True,
        preserve_mapping: bool = True,
        preferred_sample_path: Path | None = None,
    ) -> None:
        self._refresh_undo_state()
        self.show_toast(message, kind=kind)
        if self.current_ds:
            # Preserve mapping and keep inspector position stable after mutations.
            self._preferred_sample_after_reload = preferred_sample_path
            self.select_dataset(
                self.current_ds.name,
                preserve_selection=preserve_selection,
                preserve_mapping=preserve_mapping,
            )
        else:
            self.refresh_datasets()

    def _build_layout(self) -> None:
        self.grid_columnconfigure(0, weight=0, minsize=235)
        self.grid_columnconfigure(1, weight=1, minsize=580)
        self.grid_columnconfigure(2, weight=0, minsize=425)
        self.grid_rowconfigure(0, weight=1)
        self.grid_rowconfigure(1, weight=0)

        # LEFT: Available datasets + scrollable sample picker
        left = ctk.CTkFrame(self)
        left.grid(row=0, column=0, sticky="nsew", padx=(8, 4), pady=8)
        left.grid_rowconfigure(3, weight=1)
        left.grid_rowconfigure(4, weight=1)

        tip(
            ctk.CTkLabel(left, text="Datasets", font=ctk.CTkFont(size=16, weight="bold")),
            "Datasets discovered under the current root folder.",
        ).grid(row=0, column=0, padx=12, pady=(10, 2), sticky="w")
        self.root_label = tip(
            ctk.CTkLabel(
                left, text=str(self.datasets_root), font=ctk.CTkFont(size=10),
                text_color=TEXT_MUTED, wraplength=215, justify="left",
            ),
            "Current datasets root folder.",
        )
        self.root_label.grid(row=1, column=0, padx=12, pady=(0, 4), sticky="w")

        btn_row = ctk.CTkFrame(left, fg_color="transparent")
        btn_row.grid(row=2, column=0, sticky="ew", padx=10, pady=4)
        tip(
            ctk.CTkButton(btn_row, text="Folder", width=68, command=self.pick_root_folder),
            "Choose a different datasets root folder.",
        ).pack(side="left", padx=3)
        tip(
            ctk.CTkButton(btn_row, text="Refresh", width=68, command=self.refresh_datasets),
            "Rescan the root folder for datasets.",
        ).pack(side="left", padx=3)
        tip(
            ctk.CTkButton(btn_row, text="+ New", width=68, command=self.open_create_dataset_dialog),
            "Create a new empty YOLO dataset.",
        ).pack(side="right", padx=3)

        self.ds_listbox = tip(
            ctk.CTkScrollableFrame(left, height=180),
            "Scrollable list of available datasets. Click one to inspect it.",
        )
        self.ds_listbox.grid(row=3, column=0, sticky="nsew", padx=10, pady=(4, 4))
        self.ds_buttons: dict[str, ctk.CTkButton] = {}

        # Scrollable sample list replaces the cramped dropdown/footer.
        sample_section = ctk.CTkFrame(left, fg_color=BLUE_SOFT, corner_radius=6)
        sample_section.grid(row=4, column=0, sticky="nsew", padx=10, pady=(0, 10))
        sample_section.grid_rowconfigure(3, weight=1)
        sample_section.grid_columnconfigure(0, weight=1)
        tip(
            ctk.CTkLabel(sample_section, text="Samples", font=ctk.CTkFont(size=12, weight="bold")),
            "Samples in the active dataset, filtered by the inspector filters.",
        ).grid(row=0, column=0, columnspan=2, sticky="w", padx=10, pady=(8, 0))
        self.left_sample_search = tip(
            ctk.CTkEntry(sample_section, height=26, placeholder_text="Search samples…", font=ctk.CTkFont(size=10)),
            "Quickly filter the sample list by number, split or filename.",
        )
        self.left_sample_search.grid(row=1, column=0, columnspan=2, sticky="ew", padx=10, pady=(4, 2))
        self.left_sample_search.bind("<KeyRelease>", lambda _e: self._rebuild_left_sample_list())
        self.left_sample_count = tip(
            ctk.CTkLabel(sample_section, text="0 of 0 samples", font=ctk.CTkFont(size=9), text_color=TEXT_MUTED),
            "Number of visible samples out of the active dataset pool.",
        )
        self.left_sample_count.grid(row=2, column=0, columnspan=2, sticky="w", padx=10, pady=(0, 2))
        self.left_sample_list = tip(
            ctk.CTkScrollableFrame(sample_section, height=170),
            "Scrollable sample list. Click a sample to inspect it.",
        )
        self.left_sample_list.grid(row=3, column=0, columnspan=2, sticky="nsew", padx=10, pady=(0, 10))
        self.left_sample_buttons: dict[str, ctk.CTkButton] = {}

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
        self.card_annotations = StatCard(cards_row, "ANNOTATIONS", BLUE_PRIMARY)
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
        tip(
            ctk.CTkButton(actions, text="Rename Class", width=110, command=self.open_rename_dialog),
            "Rename a class in data.yaml while keeping its ID.",
        ).pack(side="left", padx=4)
        tip(
            ctk.CTkButton(actions, text="Remap Class ID", width=115, command=self.open_remap_dialog),
            "Move all labels of one class ID to another ID.",
        ).pack(side="left", padx=4)
        tip(
            ctk.CTkButton(actions, text="Resplit Ratios", width=115, command=self.open_resplit_dialog),
            "Redistribute images across train / val / test.",
        ).pack(side="left", padx=4)
        tip(
            ctk.CTkButton(
                actions, text="Delete Current Sample", width=145,
                fg_color="#8b2635", hover_color="#6e1d29", command=self.remove_current_sample,
            ),
            "Delete the currently inspected image and its label file.",
        ).pack(side="right", padx=4)

        inspector = ctk.CTkFrame(mid, fg_color=SURFACE, border_width=1, border_color=BLUE_BORDER)
        inspector.grid(row=4, column=0, sticky="nsew", padx=10, pady=(4, 10))
        inspector.grid_rowconfigure(3, weight=1)
        inspector.grid_columnconfigure(0, weight=1)

        # Group 1: filtering / pool loading
        filter_bar = ctk.CTkFrame(inspector, fg_color="transparent")
        filter_bar.grid(row=0, column=0, sticky="ew", padx=10, pady=(10, 4))
        tip(
            ctk.CTkLabel(filter_bar, text="Filter:", font=ctk.CTkFont(size=11, weight="bold")),
            "Limit which samples are loaded into the inspector pool.",
        ).pack(side="left", padx=(0, 6))
        self.class_filter = tip(
            ctk.CTkComboBox(filter_bar, values=["all"], width=170),
            "Show samples from all classes or one specific class.",
        )
        self.class_filter.set("all")
        self.class_filter.pack(side="left", padx=4)

        self.split_filter = tip(
            ctk.CTkComboBox(filter_bar, values=["all", "train", "val", "test"], width=110),
            "Limit samples to one split.",
        )
        self.split_filter.set("all")
        self.split_filter.pack(side="left", padx=4)

        self.sample_limit_entry = tip(
            ctk.CTkEntry(filter_bar, width=68), "Maximum number of samples to load."
        )
        self.sample_limit_entry.insert(0, "100")
        self.sample_limit_entry.pack(side="left", padx=4)

        tip(
            ctk.CTkButton(filter_bar, text="Load Pool", width=100, command=self.load_sample_pool),
            "Apply the filters and reload the sample pool.",
        ).pack(side="left", padx=6)

        # Group 2: pagination and the single-sample transfer action
        nav_bar = ctk.CTkFrame(inspector, fg_color=BLUE_SOFT, corner_radius=6)
        nav_bar.grid(row=1, column=0, sticky="ew", padx=10, pady=(0, 5))
        nav_bar.grid_columnconfigure(2, weight=1)
        tip(
            ctk.CTkLabel(nav_bar, text="Navigate", font=ctk.CTkFont(size=11, weight="bold")),
            "Move through the loaded samples or jump directly to one.",
        ).grid(row=0, column=0, sticky="w", padx=(10, 4), pady=6)
        tip(
            ctk.CTkButton(nav_bar, text="< Prev", width=68, command=self.prev_sample),
            "Show the previous sample in the pool.",
        ).grid(row=0, column=1, padx=(0, 4), pady=6)
        self.sample_picker = tip(
            ctk.CTkComboBox(nav_bar, values=["(none)"], command=self.on_sample_picked),
            "Jump directly to a sample in the loaded pool.",
        )
        self.sample_picker.grid(row=0, column=2, sticky="ew", padx=4, pady=6)
        tip(
            ctk.CTkButton(nav_bar, text="Next >", width=68, command=self.next_sample),
            "Show the next sample in the pool.",
        ).grid(row=0, column=3, padx=4, pady=6)
        tip(
            ctk.CTkButton(
                nav_bar, text="Move Sample to Target Class", width=200,
                fg_color=BLUE_PRIMARY, hover_color=BLUE_HOVER,
                command=self.move_current_sample,
            ),
            "Transfer the current sample into a chosen target class, with conflict review.",
        ).grid(row=0, column=4, padx=(6, 10), pady=6)

        # Group 3: zoom / pan controls
        zoom_bar = ctk.CTkFrame(inspector, fg_color=BLUE_SOFT, corner_radius=6)
        zoom_bar.grid(row=2, column=0, sticky="ew", padx=10, pady=(0, 5))
        tip(
            ctk.CTkLabel(zoom_bar, text="Zoom / Pan", font=ctk.CTkFont(size=11, weight="bold")),
            "Zoom controls and pointer shortcuts for the sample canvas.",
        ).pack(side="left", padx=(10, 6), pady=6)
        tip(
            ctk.CTkButton(zoom_bar, text="-", width=32, height=26, fg_color=BLUE_SOFT, hover_color=BLUE_SOFT_HOVER, command=self.zoom_out),
            "Zoom out.",
        ).pack(side="left", padx=2, pady=6)
        tip(
            ctk.CTkButton(zoom_bar, text="+", width=32, height=26, fg_color=BLUE_SOFT, hover_color=BLUE_SOFT_HOVER, command=self.zoom_in),
            "Zoom in.",
        ).pack(side="left", padx=2, pady=6)
        tip(
            ctk.CTkButton(zoom_bar, text="Fit / Reset", width=96, height=26, fg_color=BLUE_SOFT, hover_color=BLUE_SOFT_HOVER, command=self.fit_view),
            "Reset zoom to fit and clear panning.",
        ).pack(side="left", padx=5, pady=6)
        self.zoom_label = tip(
            ctk.CTkLabel(zoom_bar, text="100%", font=ctk.CTkFont(size=11), text_color=TEXT_MUTED),
            "Current zoom level relative to the fitted image.",
        )
        self.zoom_label.pack(side="left", padx=8, pady=6)
        tip(
            ctk.CTkLabel(zoom_bar, text="wheel = zoom • drag = pan", font=ctk.CTkFont(size=10), text_color=TEXT_MUTED),
            "Use the mouse wheel to zoom and drag the canvas to pan.",
        ).pack(side="right", padx=10, pady=6)

        self.sample_canvas = tip(
            tk.Canvas(inspector, bg=CANVAS_BG, highlightthickness=0, cursor="crosshair"),
            "Sample preview with boxes. Mouse wheel zooms; drag pans when zoomed.",
        )
        self.sample_canvas.grid(row=3, column=0, sticky="nsew", padx=10, pady=(0, 4))
        self.sample_canvas.bind("<Configure>", lambda _e: self.render_current_sample())
        self.sample_canvas.bind("<MouseWheel>", self._on_mouse_wheel)
        self.sample_canvas.bind("<Button-4>", lambda e: self._zoom_by(1.15))
        self.sample_canvas.bind("<Button-5>", lambda e: self._zoom_by(1 / 1.15))
        self.sample_canvas.bind("<ButtonPress-1>", self._on_pan_start)
        self.sample_canvas.bind("<B1-Motion>", self._on_pan_move)
        self.sample_canvas.bind("<ButtonRelease-1>", self._on_pan_end)

        self.sample_meta_label = ctk.CTkLabel(
            inspector, text="Sample: 0 / 0", font=ctk.CTkFont(size=12), text_color=TEXT_MUTED
        )
        self.sample_meta_label.grid(row=4, column=0, sticky="w", padx=10, pady=(0, 6))

        # RIGHT: Transfer studio + ratio inputs + graph mapper
        right = ctk.CTkFrame(self)
        right.grid(row=0, column=2, sticky="nsew", padx=(4, 8), pady=8)
        right.grid_rowconfigure(5, weight=1)
        right.grid_columnconfigure(0, weight=1)

        tip(
            ctk.CTkLabel(right, text="Transfer Classes", font=ctk.CTkFont(size=16, weight="bold")),
            "Map source classes to another dataset and transfer their samples.",
        ).grid(row=0, column=0, sticky="w", padx=12, pady=(10, 4))

        tgt_row = ctk.CTkFrame(right, fg_color="transparent")
        tgt_row.grid(row=1, column=0, sticky="ew", padx=10, pady=(2, 4))
        tip(ctk.CTkLabel(tgt_row, text="Target:"), "Dataset that will receive the transferred samples.").pack(
            side="left", padx=(0, 6)
        )
        self.target_ds_combo = tip(
            ctk.CTkComboBox(tgt_row, values=[], width=215, command=lambda _v: self.sync_mapper_classes()),
            "Choose the destination dataset.",
        )
        self.target_ds_combo.pack(side="left", padx=2)
        tip(
            ctk.CTkButton(tgt_row, text="+Cls", width=52, command=self.add_target_class_dialog),
            "Add a new class to the target dataset.",
        ).pack(side="right")

        opt_row = ctk.CTkFrame(right, fg_color=BLUE_SOFT, corner_radius=6)
        opt_row.grid(row=2, column=0, sticky="ew", padx=10, pady=(0, 4))
        self.move_var = tk.BooleanVar(value=False)
        tip(
            ctk.CTkCheckBox(opt_row, text="Move files", variable=self.move_var),
            "Move instead of copy; check to remove source files after transfer.",
        ).pack(side="left", padx=(10, 4), pady=6)

        tip(
            ctk.CTkButton(opt_row, text="All", width=48, height=26, fg_color=BLUE_SOFT, hover_color=BLUE_SOFT_HOVER, command=lambda: self.active_mapper().set_all_included(True)),
            "Include every source class in the transfer.",
        ).pack(side="left", padx=2, pady=6)
        tip(
            ctk.CTkButton(opt_row, text="None", width=54, height=26, fg_color=BLUE_SOFT, hover_color=BLUE_SOFT_HOVER, command=lambda: self.active_mapper().set_all_included(False)),
            "Clear all class selections.",
        ).pack(side="left", padx=2, pady=6)
        tip(
            ctk.CTkButton(opt_row, text="All of Class", width=94, height=26, fg_color=BLUE_SOFT, hover_color=BLUE_SOFT_HOVER, command=self.select_all_of_class_dialog),
            "Select every available sample of one chosen class.",
        ).pack(side="left", padx=2, pady=6)

        self.default_count_entry = tip(
            ctk.CTkEntry(opt_row, width=56), "Default samples per class applied by Set All."
        )
        self.default_count_entry.insert(0, "20")
        self.default_count_entry.pack(side="right", padx=(2, 6), pady=6)
        tip(
            ctk.CTkButton(opt_row, text="Set All", width=58, command=self.apply_default_count),
            "Apply the default sample count to every class.",
        ).pack(side="right", padx=2, pady=6)

        ratio_row = ctk.CTkFrame(right, fg_color=BLUE_SOFT, corner_radius=6)
        ratio_row.grid(row=3, column=0, sticky="ew", padx=10, pady=(4, 0))
        tip(
            ctk.CTkLabel(ratio_row, text="Split Ratio:", font=ctk.CTkFont(size=11, weight="bold")),
            "Relative weights for train / val / test distribution of transferred images.",
        ).pack(side="left", padx=(10, 6), pady=6)

        self.ratio_train = tip(ctk.CTkEntry(ratio_row, width=52), "Train split weight.")
        self.ratio_train.insert(0, "0.7")
        self.ratio_train.pack(side="left", padx=2, pady=6)
        tip(ctk.CTkLabel(ratio_row, text="tr", font=ctk.CTkFont(size=11)), "Train.").pack(side="left")

        self.ratio_val = tip(ctk.CTkEntry(ratio_row, width=52), "Validation split weight.")
        self.ratio_val.insert(0, "0.2")
        self.ratio_val.pack(side="left", padx=(6, 2), pady=6)
        tip(ctk.CTkLabel(ratio_row, text="va", font=ctk.CTkFont(size=11)), "Validation.").pack(side="left")

        self.ratio_test = tip(ctk.CTkEntry(ratio_row, width=52), "Test split weight.")
        self.ratio_test.insert(0, "0.1")
        self.ratio_test.pack(side="left", padx=(6, 2), pady=6)
        tip(ctk.CTkLabel(ratio_row, text="te", font=ctk.CTkFont(size=11)), "Test.").pack(side="left")
        tip(
            ctk.CTkButton(
                ratio_row, text="Class Ratios...", width=112, height=26,
                fg_color=BLUE_SOFT, hover_color=BLUE_SOFT_HOVER,
                command=self.open_class_split_ratios_dialog,
            ),
            "Set an independent train / val / test ratio for every source class.",
        ).pack(side="right", padx=(0, 6), pady=6)

        self._right_panel = right
        self.mapper = ClassTransferMapperCanvas(
            right,
            on_change=self._on_mapper_state_change,
            split_ratio=self._mapper_split_ratio,
            on_split_change=self._on_mapper_split_change,
        )
        self.mapper.grid(row=5, column=0, sticky="nsew", padx=8, pady=6)

        # Aligned lower-right action area: transfer / mapping / down-sample / export
        export_row = ctk.CTkFrame(right, fg_color="transparent")
        export_row.grid(row=6, column=0, sticky="ew", padx=12, pady=(2, 12))
        for col in range(3):
            export_row.grid_columnconfigure(col, weight=1)
        export_row.grid_rowconfigure(0, weight=1)
        export_row.grid_rowconfigure(1, weight=1)

        tip(
            ctk.CTkButton(
                export_row, text="Add All Chosen Classes (Ratio Split)", height=38,
                fg_color=BLUE_PRIMARY, hover_color=BLUE_HOVER, command=self.run_mapped_transfer,
            ),
            "Transfer all checked classes using the split ratios above.",
        ).grid(row=0, column=0, columnspan=3, sticky="ew", pady=(0, 4))

        self._mapper_toggle = tip(
            ctk.CTkButton(
                export_row, text="Open Mapper Window", height=32,
                fg_color=BLUE_SOFT, hover_color=BLUE_SOFT_HOVER,
                command=self.toggle_mapper_window,
            ),
            "Open a resizable mapping studio that stays in sync with this mapper.",
        )
        self._mapper_toggle.grid(row=1, column=0, sticky="ew", padx=(0, 4))
        tip(
            ctk.CTkButton(
                export_row, text="Down-sample...", height=32,
                fg_color=BLUE_SOFT, hover_color=BLUE_SOFT_HOVER,
                command=self.open_downsample_dialog,
            ),
            "Cap images per class, per split or globally with a deterministic seed.",
        ).grid(row=1, column=1, sticky="ew", padx=4)
        tip(
            ctk.CTkButton(
                export_row, text="Export...", height=32,
                fg_color=BLUE_PRIMARY, hover_color=BLUE_HOVER,
                command=self.open_export_augment_window,
            ),
            "Export the active dataset with optional augmentation.",
        ).grid(row=1, column=2, sticky="ew", padx=(4, 0))

        # BOTTOM: Undo, progress, status and transient toast
        status = ctk.CTkFrame(self)
        status.grid(row=1, column=0, columnspan=3, sticky="ew", padx=8, pady=(0, 8))
        status.grid_columnconfigure(2, weight=1)
        self.undo_button = ctk.CTkButton(
            status, text="Undo", width=170, state="disabled",
            fg_color=BLUE_SOFT, hover_color=BLUE_SOFT_HOVER,
            command=self.undo_last,
        )
        self.undo_button.grid(row=0, column=0, padx=(8, 6), pady=6)
        self._undo_tooltip = ToolTip(self.undo_button, "No recent reversible operation.")
        self.status_label = ctk.CTkLabel(status, text="Ready")
        self.status_label.grid(row=0, column=1, padx=(4, 8), pady=6, sticky="w")
        self.progress_bar = ctk.CTkProgressBar(status)
        self.progress_bar.set(0)
        self.progress_bar.grid(row=0, column=2, sticky="ew", padx=(0, 10), pady=6)
        self.toast_label = ctk.CTkLabel(status, text="", font=ctk.CTkFont(size=11, weight="bold"))

    def active_mapper(self) -> ClassTransferMapperCanvas:
        """Return whichever mapper (main or pop-out) owns the active state."""
        return self._pop_mapper if self._pop_mapper is not None else self.mapper

    def _on_mapper_state_change(self) -> None:
        """Keep the inspector preview in sync with live mapping edits."""
        if self.current_ds and self.samples_pool:
            self.render_current_sample()

    def toggle_mapper_window(self) -> None:
        if self._mapper_window is not None and self._mapper_window.winfo_exists():
            self._close_mapper_window()
            return
        win = ctk.CTkToplevel(self)
        self._mapper_window = win
        win.title("Class Mapping Studio")
        win.geometry("820x760")
        win.minsize(700, 560)
        win.grid_columnconfigure(0, weight=1)
        win.grid_rowconfigure(0, weight=1)
        win.protocol("WM_DELETE_WINDOW", self._close_mapper_window)

        pop = ClassTransferMapperCanvas(
            win,
            on_change=self._on_mapper_state_change,
            split_ratio=self.mapper.get_split_ratio(),
            on_split_change=self._on_mapper_split_change,
        )
        pop.grid(row=0, column=0, sticky="nsew", padx=8, pady=8)
        self._pop_mapper = pop
        self.mapper.link(pop)
        self._mapper_toggle.configure(text="Dock Mapper")
        win.lift()

    def _close_mapper_window(self) -> None:
        pop, win = self._pop_mapper, self._mapper_window
        self._pop_mapper, self._mapper_window = None, None
        if pop is not None:
            self.mapper.unlink(pop)
            pop.apply_snapshot(self.mapper.snapshot())
            pop.destroy()
        if win is not None:
            win.destroy()
        if self._mapper_toggle is not None:
            self._mapper_toggle.configure(text="Open Mapper Window")

    def select_all_of_class_dialog(self) -> None:
        if not self.current_ds:
            return
        choices = [f"{cid}: {name}" for cid, name in sorted(self.current_ds.names.items())]
        if get_dataset_stats(self.current_ds).unlabeled_images:
            choices.append(NO_LABEL_OPTION)
        if not choices:
            return
        dlg = ctk.CTkToplevel(self)
        dlg.title("Select All of Class")
        dlg.geometry("380x170")
        dlg.resizable(False, False)
        dlg.transient(self)
        dlg.grab_set()
        combo = ctk.CTkComboBox(dlg, values=choices, width=260)
        combo.set(choices[0])
        combo.pack(pady=(20, 8))

        def _apply() -> None:
            try:
                cid = int(combo.get().split(":", 1)[0])
            except ValueError:
                return
            self.active_mapper().set_all_samples_for_class(cid)
            dlg.destroy()

        ctk.CTkButton(dlg, text="Select All Samples", fg_color=BLUE_PRIMARY, hover_color=BLUE_HOVER, command=_apply).pack(pady=8)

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
            btn = tip(
                ctk.CTkButton(
                    self.ds_listbox,
                    text=ds.name,
                    anchor="w",
                    command=lambda name=ds.name: self.select_dataset(name),
                ),
                f"Inspect dataset {ds.name}.",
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

    def select_dataset(
        self,
        name: str,
        *,
        preserve_selection: bool = False,
        preserve_mapping: bool = False,
    ) -> None:
        ds = next((d for d in self.datasets if d.name == name), None)
        if not ds:
            return
        selected_path = None
        if preserve_selection and self.samples_pool and 0 <= self.current_sample_idx < len(self.samples_pool):
            selected_path = self.samples_pool[self.current_sample_idx].image_path.resolve()
        sample_opts = self._sample_filter_options()
        self.set_status(0, 4, f"Loading dataset '{ds.name}'... (data.yaml)")
        self.runner.submit(
            self._load_dataset_payload,
            ds,
            sample_opts,
            on_progress=self.set_status,
            on_done=lambda payload: self.after(
                0,
                lambda: self._apply_dataset_payload(
                    payload,
                    preserve_selection_path=selected_path,
                    preserve_mapping=preserve_mapping,
                ),
            ),
            on_error=lambda e: self.after(0, lambda: (
                self.set_status(0, 1, f"Failed to load {ds.name}"),
                messagebox.showerror("Load Dataset Error", str(e)),
            )),
        )

    def _sample_filter_options(self) -> dict[str, object]:
        split_val = self.split_filter.get() if hasattr(self, "split_filter") else "all"
        cls_choice = self.class_filter.get() if hasattr(self, "class_filter") else "all"
        try:
            limit = max(1, int(self.sample_limit_entry.get() or "100"))
        except Exception:
            limit = 100
        return {"split": split_val, "class": cls_choice, "limit": limit}

    def _load_dataset_payload(self, ds: DatasetInfo, sample_opts: dict[str, object] | None = None, *, progress=None):
        def p(step: int, total: int, msg: str) -> None:
            if progress:
                progress(step, total, msg)
        p(1, 4, f"Loading dataset '{ds.name}'... (data.yaml)")
        loaded = load_dataset(ds.yaml_path)
        p(2, 4, f"Loading dataset '{ds.name}'... (stats)")
        stats = get_dataset_stats(loaded)
        p(3, 4, f"Loading dataset '{ds.name}'... (classes)")
        classes = get_classes(loaded)
        available = get_class_sample_counts(loaded, count_mode="images")
        p(4, 4, f"Loading dataset '{ds.name}'... (samples)")
        samples = self._collect_samples(loaded, options=sample_opts)
        return {"dataset": loaded, "stats": stats, "classes": classes, "available": available, "samples": samples}

    def _apply_dataset_payload(
        self,
        payload: dict,
        *,
        preserve_selection_path: Path | None = None,
        preserve_mapping: bool = False,
    ) -> None:
        self.current_ds = payload["dataset"]
        stats = payload["stats"]
        classes = payload["classes"]
        self.ds_title.configure(text=self.current_ds.name)

        active_ids = set(self.current_ds.names) | {NO_LABEL_ID}
        pruned = {
            cid: ratios for cid, ratios in self._per_class_split_ratios.items()
            if cid in active_ids
        }
        if len(pruned) != len(self._per_class_split_ratios):
            self._per_class_split_ratios = pruned
            self._save_ui_state()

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
        table_rows = list(classes.items()) + [(NO_LABEL_ID, NO_LABEL_NAME)]
        for cid, cname in table_rows:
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

        filter_vals = ["all"] + [f"{k}: {v}" for k, v in classes.items()] + [NO_LABEL_OPTION]
        self.class_filter.configure(values=filter_vals)
        if self.class_filter.get() not in filter_vals:
            self.class_filter.set("all")

        other_names = [d.name for d in self.datasets if d.name != self.current_ds.name]
        if other_names:
            self.target_ds_combo.configure(values=other_names)
            if self.target_ds_combo.get() not in other_names:
                self.target_ds_combo.set(other_names[0])

        self.sync_mapper_classes(preserve_state=preserve_mapping, available_counts=payload.get("available"))
        self._apply_sample_pool(payload["samples"], preserve_selection_path=preserve_selection_path)
        self.set_status(4, 4, f"Loaded dataset '{self.current_ds.name}'")

    def sync_mapper_classes(
        self, *, preserve_state: bool = True, available_counts: dict[int, int] | None = None
    ) -> None:
        if not self.current_ds:
            return
        src_classes = {**get_classes(self.current_ds), NO_LABEL_ID: NO_LABEL_NAME}
        target_name = self.target_ds_combo.get()
        target_ds = next((d for d in self.datasets if d.name == target_name), None)
        dst_classes = get_classes(target_ds) if target_ds else get_classes(self.current_ds)
        default_count = max(0, int(self.default_count_entry.get() or "20"))
        available = available_counts or get_class_sample_counts(self.current_ds, count_mode="images")
        self.mapper.set_classes(
            src_classes, dst_classes, default_count=default_count,
            available_counts=available, preserve_state=preserve_state,
        )
        if self.samples_pool:
            self.render_current_sample()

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

    def _collect_samples(self, dataset: DatasetInfo, *, options: dict[str, object] | None = None) -> list[SampleRecord]:
        opts = options or self._sample_filter_options()
        limit = max(1, int(opts.get("limit", 100)))
        split_val = str(opts.get("split", "all"))
        splits = SPLITS if split_val == "all" else (split_val,)  # type: ignore[arg-type]
        cls_choice = str(opts.get("class", "all"))
        samples: list[SampleRecord] = []
        seen_paths: set[Path] = set()
        if cls_choice == "all":
            for split in splits:
                for img_path in iter_split_images(dataset.split_images[split]):
                    if img_path in seen_paths:
                        continue
                    seen_paths.add(img_path)
                    lbl_path = label_path_for_image(dataset, split, img_path)
                    samples.append(
                        SampleRecord(
                            dataset_name=dataset.name,
                            split=split,
                            image_path=img_path,
                            label_path=lbl_path,
                            labels=parse_label_file(lbl_path),
                        )
                    )
                    if len(samples) >= limit:
                        return samples
        else:
            try:
                cid = int(cls_choice.split(":", 1)[0])
            except ValueError:
                return []
            samples = get_samples_by_class(dataset, cid, limit=limit, splits=splits)
        return samples

    def load_sample_pool(self) -> None:
        if not self.current_ds:
            return
        selected_path = None
        if self.samples_pool and 0 <= self.current_sample_idx < len(self.samples_pool):
            selected_path = self.samples_pool[self.current_sample_idx].image_path.resolve()
        samples = self._collect_samples(self.current_ds)
        self._apply_sample_pool(samples, preserve_selection_path=selected_path)

    def _apply_sample_pool(self, samples: list[SampleRecord], *, preserve_selection_path: Path | None = None) -> None:
        if preserve_selection_path is None:
            preserve_selection_path = getattr(self, "_preferred_sample_after_reload", None)
        self._preferred_sample_after_reload = None
        self.samples_pool = samples
        idx = 0
        if preserve_selection_path is not None:
            for i, sample in enumerate(samples):
                if sample.image_path.resolve() == preserve_selection_path:
                    idx = i
                    break
            else:
                # keep nearest valid index if the exact sample disappeared
                idx = min(self.current_sample_idx, max(0, len(samples) - 1))
        self.current_sample_idx = idx

        labels_list: list[str] = []
        self.sample_labels_map.clear()
        for i, s in enumerate(samples):
            entry = f"{i + 1:03d} | {s.split} | {s.image_path.name} ({len(s.labels)} boxes)"
            labels_list.append(entry)
            self.sample_labels_map[entry] = i

        choices = labels_list or ["(no matching samples)"]
        self.sample_picker.configure(values=choices)
        self.sample_picker.set(choices[min(idx, len(choices) - 1)])
        self._rebuild_left_sample_list()
        self.render_current_sample()

    def _rebuild_left_sample_list(self) -> None:
        for btn in self.left_sample_buttons.values():
            btn.destroy()
        self.left_sample_buttons.clear()

        query = self.left_sample_search.get().strip().lower()
        entries = [
            entry for entry in self.sample_labels_map
            if not query or query in entry.lower()
        ]
        if not entries:
            tip(
                ctk.CTkLabel(
                    self.left_sample_list, text="No samples match the search.",
                    text_color=TEXT_MUTED, font=ctk.CTkFont(size=10),
                ),
                "Clear the sample search to see all loaded samples.",
            ).pack(anchor="w", padx=8, pady=6)
        for entry in entries:
            btn = tip(
                ctk.CTkButton(
                    self.left_sample_list, text=entry, anchor="w",
                    font=ctk.CTkFont(size=10), height=24,
                    fg_color=BLUE_SOFT, hover_color=BLUE_SOFT_HOVER,
                    command=lambda choice=entry: self.on_left_sample_picked(choice),
                ),
                f"Inspect {entry}.",
            )
            btn.pack(fill="x", pady=1)
            self.left_sample_buttons[entry] = btn

        self.left_sample_count.configure(
            text=f"{len(entries)} of {len(self.sample_labels_map)} samples"
        )
        self._highlight_left_sample()

    def _highlight_left_sample(self) -> None:
        active = self.sample_picker.get()
        for entry, btn in self.left_sample_buttons.items():
            btn.configure(fg_color=BLUE_PRIMARY if entry == active else BLUE_SOFT)

    def on_sample_picked(self, choice: str) -> None:
        if choice in self.sample_labels_map:
            self.current_sample_idx = self.sample_labels_map[choice]
            self._highlight_left_sample()
            self.render_current_sample()

    def on_left_sample_picked(self, choice: str) -> None:
        if choice in self.sample_labels_map:
            self.current_sample_idx = self.sample_labels_map[choice]
            if self.sample_picker.get() != choice:
                self.sample_picker.set(choice)
            self._highlight_left_sample()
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
        self._highlight_left_sample()
        self.render_current_sample()

    def render_current_sample(self) -> None:
        cw = max(240, self.sample_canvas.winfo_width())
        ch = max(180, self.sample_canvas.winfo_height())

        if not self.current_ds or not self.samples_pool:
            self._render_base = None
            self.sample_canvas.delete("all")
            self.sample_canvas.create_text(cw // 2, ch // 2, text="No sample to display", fill=TEXT_MUTED)
            self.sample_meta_label.configure(text="Sample: 0 / 0")
            return

        sample = self.samples_pool[self.current_sample_idx]
        hidden = hidden_source_ids(self.active_mapper().get_mapping())
        try:
            rendered = render_sample_image(
                sample, self.current_ds.names, line_width=3,
                hidden_class_ids=hidden,
            )
        except Exception as exc:
            self._render_base = None
            self.sample_canvas.delete("all")
            self.sample_canvas.create_text(cw // 2, ch // 2, text=f"Preview failed: {exc}", fill="#fca5a5")
            return

        # Cache the upright rendered image; zoom/pan only rescales this image,
        # so bounding boxes stay aligned with the pixels at every zoom level.
        self._render_base = rendered
        self._fit_scale = min(
            (cw - 12) / max(1, rendered.width),
            (ch - 12) / max(1, rendered.height),
        )
        self._apply_zoom_view()

        visible_ids = sorted(sample.class_ids - hidden)
        cls_summary = ", ".join(
            f"{cid}:{self.current_ds.names.get(cid, '?')}" for cid in visible_ids
        ) or NO_LABEL_OPTION
        visible_boxes = sum(lbl.class_id not in hidden for lbl in sample.labels)
        self.sample_meta_label.configure(
            text=(
                f"Sample {self.current_sample_idx + 1} / {len(self.samples_pool)}  •  "
                f"split: {sample.split}  •  boxes: {visible_boxes}  •  classes: {cls_summary}"
            )
        )

    # --- inspector zoom / pan ---------------------------------------------
    def _apply_zoom_view(self) -> None:
        """Rescale the cached (boxed) preview and centre it with the pan offset."""
        self.sample_canvas.delete("all")
        base = self._render_base
        if base is None:
            return
        cw = max(240, self.sample_canvas.winfo_width())
        ch = max(180, self.sample_canvas.winfo_height())
        scale = max(0.01, self._fit_scale * self._zoom)
        tw = max(1, int(base.width * scale))
        th = max(1, int(base.height * scale))
        try:
            resized = base.resize((tw, th), Image.Resampling.LANCZOS)
        except Exception:
            resized = base.resize((tw, th))
        self._preview_photo = ImageTk.PhotoImage(resized)
        self.sample_canvas.create_image(
            cw / 2 + self._pan_x, ch / 2 + self._pan_y,
            image=self._preview_photo, anchor="center",
        )
        self.zoom_label.configure(text=f"{int(round(self._zoom * 100))}%")

    def _zoom_by(self, factor: float) -> None:
        if self._render_base is None:
            return
        new_zoom = max(0.2, min(8.0, self._zoom * factor))
        if new_zoom == self._zoom:
            return
        ratio = new_zoom / self._zoom
        self._pan_x *= ratio
        self._pan_y *= ratio
        self._zoom = new_zoom
        self._apply_zoom_view()

    def zoom_in(self) -> None:
        self._zoom_by(1.2)

    def zoom_out(self) -> None:
        self._zoom_by(1 / 1.2)

    def fit_view(self) -> None:
        self._zoom = 1.0
        self._pan_x = 0.0
        self._pan_y = 0.0
        self._apply_zoom_view()

    def _on_mouse_wheel(self, event: tk.Event) -> str:
        self._zoom_by(1.15 if event.delta > 0 else 1 / 1.15)
        return "break"

    def _on_pan_start(self, event: tk.Event) -> None:
        self._drag_origin = (float(event.x), float(event.y))
        self.sample_canvas.configure(cursor="hand2")

    def _on_pan_move(self, event: tk.Event) -> None:
        if self._drag_origin is None:
            return
        ox, oy = self._drag_origin
        self._pan_x += float(event.x) - ox
        self._pan_y += float(event.y) - oy
        self._drag_origin = (float(event.x), float(event.y))
        self._apply_zoom_view()

    def _on_pan_end(self, event: tk.Event) -> None:
        self._drag_origin = None
        self.sample_canvas.configure(cursor="crosshair")

    def remove_current_sample(self) -> None:
        if not self.current_ds or not self.samples_pool:
            return
        sample = self.samples_pool[self.current_sample_idx]
        if not messagebox.askyesno("Confirm Delete", f"Delete {sample.image_path.name} and its label?"):
            return
        paths = [sample.image_path, sample.label_path]
        before = snapshot_paths(paths)

        def _on_done(_n: int) -> None:
            def _ui() -> None:
                self._record_undo(
                    "delete", f"Delete {sample.image_path.name}", paths, before
                )
                self.refresh_after_mutation(f"Deleted {sample.image_path.name}")
            self.after(0, _ui)

        self.runner.submit(
            remove_samples,
            self.current_ds,
            [sample.image_path],
            on_progress=self.set_status,
            on_done=_on_done,
            on_error=lambda e: self.after(0, lambda: (
                messagebox.showerror("Delete Error", str(e)),
                self.show_toast("Delete failed.", kind="error"),
            )),
        )

    def _resolve_target_ds(self) -> DatasetInfo | None:
        target_name = self.target_ds_combo.get()
        target_ds = next((d for d in self.datasets if d.name == target_name), None)
        if not target_ds or (self.current_ds and target_ds.name == self.current_ds.name):
            messagebox.showwarning("Target Missing", "Choose a different target dataset first.")
            return None
        return target_ds

    def _run_transfer_job(
        self,
        target_ds: DatasetInfo,
        active_map: dict[int, int],
        active_counts: dict[int, int],
        ratios: dict[SplitName, float],
        move: bool,
        overrides: dict[Path, list[LabelLine]] | None,
        strip_unselected: bool,
        success_title: str = "Transfer Complete",
    ) -> None:
        try:
            planned = build_transfer_items(
                self.current_ds, active_map, active_counts,
                split_ratios=normalize_ratios(ratios),
                per_class_split_ratios=self._per_class_split_ratios,
                seed=42,
            )
            paths = transfer_touched_paths(self.current_ds, target_ds, planned)
            before = snapshot_paths(paths)
        except Exception:
            paths, before = [], {}

        def _on_done(summary: dict[SplitName, int]) -> None:
            def _ui() -> None:
                if paths:
                    self._record_undo(
                        "transfer", f"Transfer {len(planned)} samples → {target_ds.name}",
                        paths, before,
                    )
                self.refresh_datasets()
                detail = " (per-class split ratios)" if self._per_class_split_ratios else ""
                self.show_toast(
                    f"Added {sum(summary.values())} samples to {target_ds.name}{detail}",
                    kind="success",
                )
            self.after(0, _ui)

        self.runner.submit(
            transfer_with_mapping_ratios,
            self.current_ds,
            target_ds,
            active_map,
            active_counts,
            split_ratios=ratios,
            per_class_split_ratios=self._per_class_split_ratios,
            move=move,
            strip_unselected=strip_unselected,
            overrides=overrides,
            on_progress=self.set_status,
            on_done=_on_done,
            on_error=lambda e: self.after(0, lambda: (
                messagebox.showerror("Transfer Error", str(e)),
                self.show_toast("Transfer failed.", kind="error"),
            )),
        )

    def move_current_sample(self) -> None:
        """Move the inspected sample using the active class mapping by default."""
        if not self.current_ds or not self.samples_pool:
            return
        target_ds = self._resolve_target_ds()
        if target_ds is None:
            return
        sample = self.samples_pool[self.current_sample_idx]
        active_mapping = self.active_mapper().get_mapping()

        def _apply(
            src_id: int,
            dst_id: int,
            move: bool,
            mapping: dict[int, int],
            overrides: dict[Path, list[LabelLine]] | None,
        ) -> None:
            paths = single_sample_touched_paths(
                self.current_ds, target_ds, sample.image_path, sample.label_path,
                sample.split, "train",
            )
            before = snapshot_paths(paths)

            def _on_done(_summary: dict[SplitName, int]) -> None:
                def _ui() -> None:
                    self._record_undo(
                        "move", f"Move {sample.image_path.name} → {target_ds.name}",
                        paths, before,
                    )
                    verb = "Moved" if move else "Copied"
                    self.refresh_after_mutation(f"{verb} {sample.image_path.name}")
                self.after(0, _ui)

            self.runner.submit(
                transfer_single_sample,
                self.current_ds, target_ds, sample, src_id, dst_id,
                mapping=mapping,
                move=move, strip_unselected=True, overrides=overrides,
                on_progress=self.set_status,
                on_done=_on_done,
                on_error=lambda e: self.after(0, lambda: (
                    messagebox.showerror("Move Error", str(e)),
                    self.show_toast("Move failed.", kind="error"),
                )),
            )

        def _after_dialog(
            src_id: int, dst_id: int, move: bool, mapping: dict[int, int]
        ) -> None:
            conflict = build_single_conflict(sample, src_id, mapping=mapping)
            if conflict.extra_ids:
                ConflictChoiceDialog(
                    self, [conflict], self.current_ds.names,
                    on_strip=lambda: _apply(src_id, dst_id, move, mapping, None),
                    on_review=lambda: ConflictReviewDialog(
                        self, [conflict], self.current_ds.names, target_ds.names,
                        mapping=mapping,
                        on_apply=lambda overrides: _apply(
                            src_id, dst_id, move, mapping, overrides
                        ),
                    ),
                )
            else:
                _apply(src_id, dst_id, move, mapping, None)

        MoveSampleDialog(
            self, sample, self.current_ds.names, target_ds.names, target_ds.name,
            self.move_var.get(), active_mapping, _after_dialog,
        )

    def open_downsample_dialog(self) -> None:
        """Preview a deterministic down-sample, then apply it in place or export it."""
        if not self.current_ds:
            messagebox.showinfo("No Dataset", "Select a dataset first.", parent=self)
            return

        def _apply(plan, in_place: bool, name: str | None) -> None:
            dataset = self.current_ds
            if not in_place:
                def _on_export(result) -> None:
                    out, _ = result
                    self.after(0, lambda: (
                        self.refresh_datasets(),
                        self.show_toast(f"Exported {out.name}", kind="success"),
                    ))
                self.runner.submit(
                    export_dataset_downsample,
                    dataset, plan, self.datasets_root, name or f"{dataset.name}_downsampled",
                    on_progress=self.set_status,
                    on_done=_on_export,
                    on_error=lambda e: self.after(0, lambda: (
                        messagebox.showerror("Down-sample Error", str(e)),
                        self.show_toast("Down-sample export failed.", kind="error"),
                    )),
                )
                return

            paths: list[Path] = []
            for image in plan.remove:
                split = plan.splits.get(image.resolve(), "train")
                label = label_path_for_image(dataset, split, image)
                paths.extend([image, label])
            before = snapshot_paths(paths)

            def _on_done(_result) -> None:
                def _ui() -> None:
                    self._record_undo(
                        "downsample",
                        f"Down-sample {dataset.name} ({len(plan.remove)} images)",
                        paths, before,
                    )
                    self.refresh_after_mutation(
                        f"Removed {len(plan.remove)} images from {dataset.name}"
                    )
                self.after(0, _ui)

            self.runner.submit(
                apply_dataset_downsample,
                dataset, plan,
                on_progress=self.set_status,
                on_done=_on_done,
                on_error=lambda e: self.after(0, lambda: (
                    messagebox.showerror("Down-sample Error", str(e)),
                    self.show_toast("Down-sample failed.", kind="error"),
                )),
            )

        DownsampleDialog(self, self.current_ds, _apply)

    def open_class_split_ratios_dialog(self) -> None:
        """Edit each source class's own train/val/test distribution."""
        if not self.current_ds:
            messagebox.showinfo("No Dataset", "Select a dataset first.", parent=self)
            return
        try:
            global_ratios = normalize_ratios({
                "train": float(self.ratio_train.get() or 0),
                "val": float(self.ratio_val.get() or 0),
                "test": float(self.ratio_test.get() or 0),
            })
        except ValueError:
            messagebox.showerror("Invalid Ratio", "Enter numeric train, val, and test split weights.", parent=self)
            return
        mapping_plan, counts_plan = self.active_mapper().get_active_transfer_plan()
        overrides = dict(self._per_class_split_ratios)

        def _apply(updated: dict[int, dict[SplitName, float]]) -> None:
            self._per_class_split_ratios = updated
            self._save_ui_state()
            self.show_toast("Per-class split ratios updated.", kind="success")

        ClassSplitRatiosDialog(
            self, self.current_ds, global_ratios, overrides,
            mapping_plan, counts_plan, _apply,
        )

    def run_mapped_transfer(self) -> None:
        if not self.current_ds:
            return
        target_ds = self._resolve_target_ds()
        if target_ds is None:
            return

        # Prefer the pop-out mapper when it owns the active state.
        mapping_plan, counts_plan = self.active_mapper().get_active_transfer_plan()
        if not mapping_plan:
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

        # Detect unselected classes in the selected images before copying anything.
        try:
            preview_items = build_transfer_items(
                self.current_ds, mapping_plan, counts_plan,
                split_ratios=normalize_ratios(ratios),
                per_class_split_ratios=self._per_class_split_ratios,
                seed=42,
            )
            conflicts = find_conflicts(preview_items, mapping_plan)
        except Exception as exc:
            messagebox.showerror("Transfer Error", str(exc))
            return

        if conflicts:
            ConflictChoiceDialog(
                self, conflicts, self.current_ds.names,
                on_strip=lambda: self._run_transfer_job(
                    target_ds, mapping_plan, counts_plan, ratios, move, None, True
                ),
                on_review=lambda: ConflictReviewDialog(
                    self, conflicts, self.current_ds.names, target_ds.names,
                    mapping=mapping_plan,
                    on_apply=lambda overrides: self._run_transfer_job(
                        target_ds, mapping_plan, counts_plan, ratios, move, overrides, True
                    ),
                ),
            )
        else:
            self._run_transfer_job(target_ds, mapping_plan, counts_plan, ratios, move, None, True)




def main(argv: list[str] | None = None) -> int:
    """Launch the manager. Supports `--datasets-root` for a custom library root."""
    parser = argparse.ArgumentParser(description="YOLO26 Dataset Manager")
    parser.add_argument(
        "--datasets-root", default="./datasets",
        help="Folder containing the YOLO datasets (default: ./datasets)",
    )
    args = parser.parse_args(argv)
    app = Yolo26ManagerApp(args.datasets_root)
    app.mainloop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
