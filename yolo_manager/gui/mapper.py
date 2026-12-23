from __future__ import annotations

"""Scrollable, filterable class-mapping widget (main window and pop-out)."""

import tkinter as tk
from typing import Any, Callable

import customtkinter as ctk

from yolo_manager.models import (
    NO_LABEL_ID,
    NO_LABEL_OPTION,
    class_choices,
    format_class_choice,
    is_no_label,
    parse_class_choice,
)

from .theme import (
    BLUE_BORDER,
    BLUE_SOFT,
    BLUE_SOFT_HOVER,
    CANVAS_BG,
    TEXT_MUTED,
    class_color_hex,
    tip,
)

class ClassTransferMapperCanvas(ctk.CTkFrame):
    """Scrollable graph + row list for mapping source classes to target classes."""

    # (weight, minimum width) shared by the header and every row so the
    # Include / Source, Edge, Target Class and Samples columns stay aligned.
    COL_SPECS = ((5, 130), (0, 38), (4, 120), (0, 56), (0, 36))
    MIN_NODE_HEIGHT = 32

    @classmethod
    def _configure_columns(cls, container: tk.Misc) -> None:
        for col, (weight, minsize) in enumerate(cls.COL_SPECS):
            container.grid_columnconfigure(col, weight=weight, minsize=minsize)

    MIN_GRAPH_WEIGHT = 28
    MIN_CONTROLS_WEIGHT = 30

    @classmethod
    def _clamp_ratio(cls, ratio: float) -> float:
        low = cls.MIN_GRAPH_WEIGHT / 100.0
        high = 1.0 - cls.MIN_CONTROLS_WEIGHT / 100.0
        try:
            return min(high, max(low, float(ratio)))
        except (TypeError, ValueError):
            return 0.56

    def _apply_split_weights(self) -> None:
        graph_w = max(1, int(round(self._split_ratio * 100)))
        self.grid_rowconfigure(1, weight=graph_w)
        self.grid_rowconfigure(3, weight=max(1, 100 - graph_w))

    def set_split_ratio(self, ratio: float, *, notify: bool = True) -> None:
        """Persist a clamped pane ratio without touching mapping state."""
        value = self._clamp_ratio(ratio)
        if abs(value - self._split_ratio) < 0.001:
            return
        self._split_ratio = value
        self._apply_split_weights()
        if notify:
            for sibling in self.siblings:
                if sibling is not self:
                    sibling.set_split_ratio(value, notify=False)
            if self.on_split_change is not None:
                self.on_split_change(value)

    def get_split_ratio(self) -> float:
        return self._split_ratio

    def _on_sash_press(self, event: tk.Event) -> None:
        self._sash_drag = {
            "y": float(event.y),
            "top": float(self.graph_holder.winfo_height()),
            "bottom": float(self.controls_holder.winfo_height()),
        }

    def _on_sash_motion(self, event: tk.Event) -> None:
        if not self._sash_drag:
            return
        total = self._sash_drag["top"] + self._sash_drag["bottom"]
        if total <= 0:
            return
        delta = float(event.y) - self._sash_drag["y"]
        wanted = self._sash_drag["top"] + delta
        min_top = total * (self.MIN_GRAPH_WEIGHT / 100.0)
        max_top = total * (1.0 - self.MIN_CONTROLS_WEIGHT / 100.0)
        self.set_split_ratio(min(max(wanted, min_top), max_top) / total)

    def _on_sash_release(self, _event: tk.Event) -> None:
        self._sash_drag = None

    def _set_hint(self, text: str) -> None:
        """Update helper text without changing any widget geometry."""
        self._hint.set(text)

    def get_mapping(self) -> dict[int, int]:
        """Return all configured source -> target mappings, including unchecked rows."""
        return dict(self.mapping)

    def __init__(
        self,
        master: tk.Misc,
        on_change: Callable[[], None] | None = None,
        *,
        split_ratio: float = 0.56,
        on_split_change: Callable[[float], None] | None = None,
    ) -> None:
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
        self._filter_text = ""
        self.available_counts: dict[int, int] = {}
        self.siblings: list[ClassTransferMapperCanvas] = []
        self._syncing = False

        self.grid_columnconfigure(0, weight=1)
        self._split_ratio = self._clamp_ratio(split_ratio)
        self.on_split_change = on_split_change
        self._sash_drag: dict[str, float] | None = None

        # Fixed grid rows plus non-propagating holders keep the two panes at
        # their chosen size when edges/badges/labels change.
        self._apply_split_weights()
        self.grid_rowconfigure(1, minsize=150)
        self.grid_rowconfigure(3, minsize=185)

        guide = ctk.CTkFrame(self, fg_color=BLUE_SOFT, corner_radius=6, height=48)
        guide.grid(row=0, column=0, sticky="ew", padx=8, pady=(8, 4))
        guide.grid_propagate(False)
        guide.grid_columnconfigure(0, weight=1)
        self._hint = tk.StringVar(
            value="Check classes • Click a left node then a target/no-label node to rewire edges."
        )
        self.guide_label = tip(
            ctk.CTkLabel(
                guide,
                textvariable=self._hint,
                font=ctk.CTkFont(size=11),
                text_color=TEXT_MUTED,
                wraplength=460,
                justify="left",
            ),
            "Include a class to transfer it. Click a source node, then a target or no-label node to rewire its edge.",
        )
        self.guide_label.grid(row=0, column=0, sticky="w", padx=8, pady=13)
        self.filter_entry = tip(
            ctk.CTkEntry(
                guide, width=150, height=26, placeholder_text="Filter classes…",
                font=ctk.CTkFont(size=11),
            ),
            "Filter classes by ID or name. Works in the main window and the pop-out studio.",
        )
        self.filter_entry.grid(row=0, column=1, sticky="e", padx=(4, 8), pady=11)
        self.filter_entry.bind("<KeyRelease>", lambda _e: self.set_filter(self.filter_entry.get()))

        self.graph_holder = ctk.CTkFrame(self, fg_color="transparent")
        self.graph_holder.grid(row=1, column=0, sticky="nsew", padx=8)
        self.graph_holder.grid_propagate(False)
        self.graph_holder.grid_columnconfigure(0, weight=1)
        self.graph_holder.grid_rowconfigure(0, weight=1)

        # Graph canvas gets its own scroll region so large class sets never
        # squash/overlap the source and target nodes.
        canvas_box = ctk.CTkFrame(self.graph_holder, fg_color="transparent")
        canvas_box.grid(row=0, column=0, sticky="nsew")
        canvas_box.grid_rowconfigure(0, weight=1)
        canvas_box.grid_columnconfigure(0, weight=1)
        self.canvas_scrollbar = ctk.CTkScrollbar(canvas_box, orientation="vertical")
        self.canvas_scrollbar.grid(row=0, column=1, sticky="ns")
        self.canvas = tk.Canvas(
            canvas_box,
            height=180,
            bg=CANVAS_BG,
            highlightthickness=1,
            highlightbackground=BLUE_BORDER,
            yscrollcommand=self.canvas_scrollbar.set,
        )
        self.canvas_scrollbar.configure(command=self.canvas.yview)
        self.canvas.grid(row=0, column=0, sticky="nsew")
        tip(self.canvas, "Scroll to browse all classes. Click a source node, then a target or no-label node to remap it.")
        self.canvas.bind("<Configure>", lambda _e: self.redraw())
        self.canvas.bind("<Button-1>", self._on_canvas_click)
        self.canvas.bind("<MouseWheel>", self._on_canvas_wheel)
        self.canvas.bind("<Button-4>", lambda e: self.canvas.yview_scroll(-3, "units"))
        self.canvas.bind("<Button-5>", lambda e: self.canvas.yview_scroll(3, "units"))

        self.sash = tip(
            ctk.CTkFrame(
                self, height=9, corner_radius=4, fg_color=BLUE_BORDER,
                cursor="sb_v_double_arrow",
            ),
            "Drag this divider to resize the graph and class rows. Panes never shrink below a usable minimum.",
        )
        self.sash.grid(row=2, column=0, sticky="ew", padx=12, pady=4)
        self.sash.bind("<ButtonPress-1>", self._on_sash_press)
        self.sash.bind("<B1-Motion>", self._on_sash_motion)
        self.sash.bind("<ButtonRelease-1>", self._on_sash_release)

        self.controls_holder = ctk.CTkFrame(self, fg_color="transparent")
        self.controls_holder.grid(row=3, column=0, sticky="nsew", padx=8, pady=(0, 8))
        self.controls_holder.grid_propagate(False)
        self.controls_holder.grid_columnconfigure(0, weight=1)
        self.controls_holder.grid_rowconfigure(0, weight=0)
        self.controls_holder.grid_rowconfigure(1, weight=1)

        # Column header row directly above the mapping selection list.
        header = ctk.CTkFrame(self.controls_holder, fg_color=BLUE_SOFT, corner_radius=6)
        header.grid(row=0, column=0, sticky="ew", pady=(0, 3))
        self._configure_columns(header)
        for col, (text, explanation) in enumerate((
            ("Include / Source", "Check a source class to include it in the transfer."),
            ("Edge", "Colour-coded link from the selected source to its target class."),
            ("Target Class", "Destination class ID and name for this source class."),
            ("Samples", "How many source images to transfer for this class."),
            ("All", "Select every available sample of this class."),
        )):
            tip(
                ctk.CTkLabel(header, text=text, font=ctk.CTkFont(size=11, weight="bold")),
                explanation,
            ).grid(row=0, column=col, sticky=("e" if col >= 3 else "w"), padx=(8 if col == 0 else 2, 8), pady=4)

        self.controls_frame = ctk.CTkScrollableFrame(self.controls_holder, height=190)
        self.controls_frame.grid(row=1, column=0, sticky="nsew")
        tip(self.controls_frame, "Scrollable class rows: include, target class, sample count and All.")

    def set_classes(
        self,
        src_classes: dict[int, str],
        dst_classes: dict[int, str],
        default_count: int = 20,
        available_counts: dict[int, int] | None = None,
        *,
        preserve_state: bool = False,
    ) -> None:
        prev_mapping = dict(self.mapping)
        prev_counts = dict(self.counts_per_class)
        prev_included = {k: v.get() for k, v in self.included_vars.items()}

        self.src_classes = dict(sorted(src_classes.items()))
        self.dst_classes = dict(sorted(dst_classes.items()))
        self.included_vars.clear()
        self.mapping.clear()
        self.counts_per_class.clear()
        self.available_counts = dict(available_counts or {})
        self._active_src_id = None

        dst_ids = list(self.dst_classes.keys())
        fallback_dst = dst_ids[0] if dst_ids else 0
        valid_dst = set(dst_ids) | {NO_LABEL_ID}

        for src_id, src_name in self.src_classes.items():
            is_nl_src = src_id == NO_LABEL_ID
            matched_dst = next((k for k, v in self.dst_classes.items() if v == src_name), None)
            default_dst = (
                NO_LABEL_ID if is_nl_src else
                matched_dst
                if matched_dst is not None
                else (src_id if src_id in self.dst_classes else fallback_dst)
            )
            allowed_dst = {NO_LABEL_ID} if is_nl_src else valid_dst
            if preserve_state and src_id in prev_mapping and prev_mapping[src_id] in allowed_dst:
                self.mapping[src_id] = prev_mapping[src_id]
                self.included_vars[src_id] = tk.BooleanVar(value=prev_included.get(src_id, False))
                self.counts_per_class[src_id] = max(0, int(prev_counts.get(src_id, default_count)))
            else:
                self.mapping[src_id] = default_dst
                self.included_vars[src_id] = tk.BooleanVar(value=(not is_nl_src) and matched_dst is not None)
                self.counts_per_class[src_id] = default_count

        self._rebuild_controls()
        self.redraw()
        self._broadcast()

    # --- state sync for the pop-out mapping studio -------------------------
    def snapshot(self) -> dict[str, Any]:
        return {
            "src": dict(self.src_classes),
            "dst": dict(self.dst_classes),
            "included": {k: v.get() for k, v in self.included_vars.items()},
            "mapping": dict(self.mapping),
            "counts": dict(self.counts_per_class),
            "available": dict(self.available_counts),
            "filter": self._filter_text,
            "split": self._split_ratio,
        }

    def apply_snapshot(self, snap: dict[str, Any]) -> None:
        if self._syncing:
            return
        self._syncing = True
        try:
            self.src_classes = dict(snap.get("src", {}))
            self.dst_classes = dict(snap.get("dst", {}))
            self.available_counts = dict(snap.get("available", {}))
            self.mapping = dict(snap.get("mapping", {}))
            self.counts_per_class = dict(snap.get("counts", {}))
            self._filter_text = str(snap.get("filter", ""))
            self.set_split_ratio(snap.get("split", self._split_ratio), notify=False)
            for src_id in self.src_classes:
                if src_id not in self.included_vars:
                    self.included_vars[src_id] = tk.BooleanVar(value=False)
            for src_id, value in snap.get("included", {}).items():
                if src_id in self.included_vars:
                    self.included_vars[src_id].set(bool(value))
            self.filter_entry.delete(0, "end")
            self.filter_entry.insert(0, self._filter_text)
            self._rebuild_controls()
            self.redraw()
        finally:
            self._syncing = False

    def link(self, other: "ClassTransferMapperCanvas") -> None:
        """Link two mapper widgets (main + pop-out) to one shared selection state."""
        if other not in self.siblings:
            self.siblings.append(other)
        if self not in other.siblings:
            other.siblings.append(self)
        other.apply_snapshot(self.snapshot())

    def unlink(self, other: "ClassTransferMapperCanvas") -> None:
        if other in self.siblings:
            self.siblings.remove(other)
        if self in other.siblings:
            other.siblings.remove(self)

    def _broadcast(self) -> None:
        if self._syncing:
            return
        snap = self.snapshot()
        for sibling in self.siblings:
            if sibling is not self:
                sibling.apply_snapshot(snap)

    def set_all_included(self, value: bool) -> None:
        for var in self.included_vars.values():
            var.set(value)
        self.redraw()
        self._broadcast()

    def set_default_counts(self, count: int) -> None:
        for k in self.counts_per_class:
            self.counts_per_class[k] = count
        self._rebuild_controls()
        self._broadcast()

    def set_filter(self, text: str) -> None:
        """Compact list filter over class id/name so 50+ classes stay browsable."""
        self._filter_text = text.strip().lower()
        self._rebuild_controls()
        self._broadcast()

    def set_all_samples_for_class(self, src_id: int) -> None:
        """Select a class and set its sample count to every available source image."""
        if src_id not in self.included_vars:
            return
        self.included_vars[src_id].set(True)
        self.counts_per_class[src_id] = max(0, int(self.available_counts.get(src_id, 0)))
        label = NO_LABEL_OPTION if src_id == NO_LABEL_ID else f"{src_id}:{self.src_classes[src_id]}"
        self._set_hint(
            f"{label} — all {self.counts_per_class[src_id]} available samples selected."
        )
        self._rebuild_controls()
        self.redraw()
        self._broadcast()
        if self.on_change:
            self.on_change()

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

        dst_options = class_choices(self.dst_classes)

        visible = [
            (src_id, src_name)
            for src_id, src_name in self.src_classes.items()
            if not self._filter_text
            or self._filter_text in str(src_id).lower()
            or self._filter_text in src_name.lower()
        ]
        if not visible:
            ctk.CTkLabel(
                self.controls_frame, text="No classes match the filter.",
                text_color=TEXT_MUTED, font=ctk.CTkFont(size=11),
            ).pack(anchor="w", padx=8, pady=6)
            return

        def _short(text: str, limit: int = 15) -> str:
            return text if len(text) <= limit else text[: limit - 1] + "…"

        for _row_idx, (src_id, src_name) in enumerate(visible):
            is_nl_src = src_id == NO_LABEL_ID
            row = ctk.CTkFrame(self.controls_frame, fg_color="transparent", height=30)
            row.pack(fill="x", pady=1)
            self._configure_columns(row)

            chk = tip(
                ctk.CTkCheckBox(
                    row,
                    text=NO_LABEL_OPTION if is_nl_src else f"{src_id}: {_short(src_name)}",
                    variable=self.included_vars[src_id],
                    command=self._on_widget_change,
                    font=ctk.CTkFont(size=11),
                    height=22,
                ),
                "Include source images with no labels in the transfer (kept unlabeled)."
                if is_nl_src else
                f"Include source class {src_id}: {src_name} in the transfer.",
            )
            chk.grid(row=0, column=0, sticky="w", padx=(2, 4))

            color = class_color_hex(src_id)
            edge_box = tip(
                tk.Canvas(row, width=36, height=18, bg=CANVAS_BG, highlightthickness=0),
                f"Edge colour for class {src_id}; it links this source to its target class.",
            )
            edge_box.create_line(2, 9, 26, 9, fill=color, width=3)
            edge_box.create_oval(24, 5, 34, 15, fill=color, outline=CANVAS_BG)
            edge_box.grid(row=0, column=1, sticky="w", padx=2)

            dst_id = self.mapping[src_id]
            dst_label = _short(format_class_choice(dst_id, self.dst_classes), 18)
            combo = tip(
                ctk.CTkComboBox(
                    row,
                    values=[NO_LABEL_OPTION] if is_nl_src else dst_options,
                    width=126,
                    height=24,
                    font=ctk.CTkFont(size=11),
                    command=lambda choice, s_id=src_id: self._on_combo_change(s_id, choice),
                ),
                "Unlabeled source images stay unlabeled in the target dataset."
                if is_nl_src else
                f"Target for source {src_id}. Choose a destination ID/name or no-label to drop its objects.",
            )
            combo.set(dst_label)
            combo.grid(row=0, column=2, sticky="ew", padx=3)

            count_entry = tip(
                ctk.CTkEntry(row, width=50, height=24, font=ctk.CTkFont(size=11)),
                f"Number of source images to transfer for class {src_id}.",
            )
            count_entry.insert(0, str(self.counts_per_class.get(src_id, 20)))
            count_entry.bind(
                "<FocusOut>",
                lambda _e, s_id=src_id, ent=count_entry: self._on_count_change(s_id, ent.get()),
            )
            count_entry.grid(row=0, column=3, sticky="e", padx=(2, 2))

            tip(
                ctk.CTkButton(
                    row, text="All", width=34, height=24, font=ctk.CTkFont(size=10),
                    fg_color=BLUE_SOFT, hover_color=BLUE_SOFT_HOVER,
                    command=lambda s_id=src_id: self.set_all_samples_for_class(s_id),
                ),
                f"Include and select every available sample of class {src_id}.",
            ).grid(row=0, column=4, sticky="e", padx=(2, 6))

    def _on_combo_change(self, src_id: int, choice: str) -> None:
        dst_id = parse_class_choice(choice)
        if dst_id is None:
            return
        if src_id == NO_LABEL_ID and dst_id != NO_LABEL_ID:
            self._set_hint("Unlabeled source images can only stay no-label (they have no boxes).")
            self._rebuild_controls()
            return
        self.mapping[src_id] = dst_id
        self.redraw()
        self._broadcast()
        if self.on_change:
            self.on_change()

    def _on_count_change(self, src_id: int, raw: str) -> None:
        try:
            self.counts_per_class[src_id] = max(0, int(raw))
            self._broadcast()
        except ValueError:
            pass

    def _on_widget_change(self) -> None:
        self.redraw()
        self._broadcast()
        if self.on_change:
            self.on_change()

    def _on_canvas_wheel(self, event: tk.Event) -> str:
        self.canvas.yview_scroll(-1 if event.delta > 0 else 1, "units")
        return "break"

    def _on_canvas_click(self, event: tk.Event) -> None:
        width = max(1, self.canvas.winfo_width())
        x, y = self.canvas.canvasx(event.x), self.canvas.canvasy(event.y)
        if x <= width * 0.36:
            best_id = self._nearest_node(self._src_y, y)
            if best_id is not None:
                self._active_src_id = best_id
                self.included_vars[best_id].set(True)
                self._set_hint(
                    f"Selected source {best_id}:{self.src_classes[best_id]} — click a target or no-label node."
                )
                self.redraw()
                self._broadcast()
                if self.on_change:
                    self.on_change()
        elif x >= width * 0.64 and self._active_src_id is not None:
            best_dst = self._nearest_node(self._dst_y, y)
            if best_dst is not None:
                if self._active_src_id == NO_LABEL_ID and best_dst != NO_LABEL_ID:
                    self._set_hint("Unlabeled source images can only stay no-label (they have no boxes).")
                    return
                self.mapping[self._active_src_id] = best_dst
                self._active_src_id = None
                self._set_hint(
                    "Check classes • Click a left node then a target/no-label node to rewire edges."
                )
                self._rebuild_controls()
                self.redraw()
                self._broadcast()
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
        dst_ids = sorted(
            (set(self.dst_classes) | set(self.mapping.values())) - {NO_LABEL_ID}
        ) + [NO_LABEL_ID]
        if not src_ids:
            self.canvas.create_text(w / 2, h / 2, text="Select a source dataset", fill="#9aa5b1")
            return

        src_x = 12
        src_box_w = min(145, w * 0.28)
        dst_box_w = min(145, w * 0.28)
        dst_x = w - dst_box_w - 12

        self._src_y.clear()
        self._dst_y.clear()

        # Keep a minimum vertical slot per node and expose the extra height
        # through the scrollbar instead of compressing 50+ classes into view.
        src_step = max(float(self.MIN_NODE_HEIGHT), (h - 20) / max(1, len(src_ids)))
        dst_step = max(float(self.MIN_NODE_HEIGHT), (h - 20) / max(1, len(dst_ids)))
        content_h = max(
            h,
            int(max(len(src_ids) * src_step, len(dst_ids) * dst_step) + 20),
        )
        self.canvas.configure(scrollregion=(0, 0, w, content_h))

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
            src_label = NO_LABEL_OPTION if src_id == NO_LABEL_ID else f"{src_id}:{self.src_classes[src_id]}"
            self.canvas.create_text(
                src_x + 7, y, text=src_label,
                anchor="w", fill="#e6edf3" if included else "#7d8590", font=("TkDefaultFont", 9),
            )

        for i, dst_id in enumerate(dst_ids):
            y = 10 + (i + 0.5) * dst_step
            self._dst_y[dst_id] = y
            dropped = is_no_label(dst_id)
            color = "#6b7280" if dropped else class_color_hex(dst_id)
            self.canvas.create_rectangle(
                dst_x, y - 12, dst_x + dst_box_w, y + 12,
                fill="#1f242e", outline=color, width=1,
            )
            self.canvas.create_oval(
                dst_x - 5, y - 5, dst_x + 5, y + 5,
                fill=color, outline="#14171d",
            )
            label = NO_LABEL_OPTION if dropped else f"{dst_id}:{self.dst_classes.get(dst_id, f'class_{dst_id}')}"
            self.canvas.create_text(
                dst_x + 7, y, text=label,
                anchor="w", fill="#cbd5e1" if dropped else "#e6edf3", font=("TkDefaultFont", 9),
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
                dash=(5, 3) if is_no_label(dst_id) else (),
            )

