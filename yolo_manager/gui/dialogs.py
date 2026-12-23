from __future__ import annotations

"""Transfer conflict review and single-sample move dialogs."""

import math
import tkinter as tk
from pathlib import Path
from tkinter import messagebox
from typing import Callable

import customtkinter as ctk
from PIL import ImageTk

from yolo_manager.discovery import SPLITS
from yolo_manager.models import (
    NO_LABEL_ID,
    NO_LABEL_NAME,
    NO_LABEL_OPTION,
    DatasetInfo,
    LabelLine,
    SampleRecord,
    class_choices,
    format_class_choice,
    is_no_label,
    parse_class_choice,
)
from yolo_manager.sampling import (
    DownsampleOptions,
    DownsamplePlan,
    collect_downsample_records,
    format_downsample_summary,
    plan_downsample,
    render_sample_image,
)
from yolo_manager.stats import get_dataset_stats
from yolo_manager.transfer import TransferConflict, build_transfer_items, normalize_ratios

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

class ConflictChoiceDialog(ctk.CTkToplevel):
    """Warn about images carrying unselected extra classes before transferring."""

    def __init__(
        self,
        parent: tk.Misc,
        conflicts: list[TransferConflict],
        source_names: dict[int, str],
        on_strip: Callable[[], None],
        on_review: Callable[[], None],
    ) -> None:
        super().__init__(parent)
        self.title("Multi-Class Overlap")
        self.geometry("560x360")
        self.minsize(480, 280)
        self.transient(parent)
        self.grab_set()
        self.grid_columnconfigure(0, weight=1)
        self.grid_rowconfigure(1, weight=1)

        header = ctk.CTkFrame(self, fg_color="#5b3a16", corner_radius=8)
        header.grid(row=0, column=0, sticky="ew", padx=12, pady=(12, 6))
        tip(
            ctk.CTkLabel(
                header, text="Unselected classes in the chosen images",
                font=ctk.CTkFont(size=15, weight="bold"),
            ),
            "These images contain objects whose classes are not in your active selection.",
        ).pack(anchor="w", padx=12, pady=(8, 0))
        tip(
            ctk.CTkLabel(
                header,
                text=f"{len(conflicts)} image(s) contain classes outside the active mapping.",
                font=ctk.CTkFont(size=12), text_color="#fcd9a8",
            ),
            "Number of affected source images.",
        ).pack(anchor="w", padx=12, pady=(2, 8))

        box = tip(
            ctk.CTkTextbox(self, font=ctk.CTkFont(family="Consolas", size=11)),
            "Affected images and their unselected class IDs/names.",
        )
        box.grid(row=1, column=0, sticky="nsew", padx=12, pady=4)
        lines: list[str] = []
        for conflict in conflicts[:12]:
            extras = ", ".join(
                f"{cid}:{source_names.get(cid, '?')}" for cid in sorted(conflict.extra_ids)
            )
            lines.append(f"• {conflict.item.image_path.name}  —  extra: {extras}")
        if len(conflicts) > 12:
            lines.append(f"… and {len(conflicts) - 12} more")
        box.insert("1.0", "\n".join(lines))
        box.configure(state="disabled")

        footer = ctk.CTkFrame(self, fg_color="transparent")
        footer.grid(row=2, column=0, sticky="ew", padx=12, pady=(4, 12))
        tip(
            ctk.CTkButton(footer, text="Cancel", width=80, fg_color="#374151", command=self.destroy),
            "Cancel the transfer without changing labels.",
        ).pack(side="right", padx=4)
        tip(
            ctk.CTkButton(
                footer, text="Inspect & Resolve", width=140,
                fg_color=BLUE_SOFT, hover_color=BLUE_SOFT_HOVER,
                command=lambda: (self.destroy(), on_review()),
            ),
            "Review each extra object and reassign, remove, or choose no-label before transferring.",
        ).pack(side="right", padx=4)
        tip(
            ctk.CTkButton(
                footer, text="Remove extra-class labels & Transfer", height=34,
                fg_color=BLUE_PRIMARY, hover_color=BLUE_HOVER,
                command=lambda: (self.destroy(), on_strip()),
            ),
            "Drop unselected labels automatically and continue with the transfer.",
        ).pack(side="left", padx=4)


class ConflictReviewDialog(ctk.CTkToplevel):
    """Per-object review: reassign each extra box to a target class or remove it."""

    def __init__(
        self,
        parent: tk.Misc,
        conflicts: list[TransferConflict],
        source_names: dict[int, str],
        target_names: dict[int, str],
        on_apply: Callable[[dict[Path, list[LabelLine]]], None],
        *,
        mapping: dict[int, int] | None = None,
    ) -> None:
        super().__init__(parent)
        self.title("Inspect & Resolve Conflicts")
        self.geometry("860x620")
        self.minsize(720, 480)
        self.transient(parent)
        self.grab_set()
        self._conflicts = conflicts
        self._source_names = source_names
        self._mapping = dict(mapping or {})
        # Include mapped target classes that do not exist in the target yet.
        self._target_names = dict(target_names)
        for src_id, dst_id in self._mapping.items():
            if is_no_label(dst_id):
                continue
            self._target_names.setdefault(dst_id, source_names.get(src_id, f"class_{src_id}"))
        self._on_apply = on_apply
        self._vars: dict[tuple[Path, int], tk.StringVar] = {}
        self._preview_photo: ImageTk.PhotoImage | None = None
        self.grid_columnconfigure(0, weight=1)
        self.grid_rowconfigure(1, weight=1)

        ctk.CTkLabel(
            self,
            text="Review each object. Choose a target, Remove, or no-label to drop it from labels and the preview.",
            font=ctk.CTkFont(size=13, weight="bold"),
        ).grid(row=0, column=0, sticky="w", padx=12, pady=(10, 4))

        body = ctk.CTkFrame(self, fg_color="transparent")
        body.grid(row=1, column=0, sticky="nsew", padx=12, pady=4)
        body.grid_columnconfigure(0, weight=3)
        body.grid_columnconfigure(1, weight=2)
        body.grid_rowconfigure(0, weight=1)

        rows = ctk.CTkScrollableFrame(body)
        rows.grid(row=0, column=0, sticky="nsew", padx=(0, 6))
        rows.grid_columnconfigure(0, weight=1)
        choices = ["Remove"] + class_choices(self._target_names)

        row_idx = 0
        for conflict in conflicts:
            for lbl_idx, lbl in enumerate(conflict.item.labels):
                row = ctk.CTkFrame(rows, fg_color=SURFACE, corner_radius=5)
                row.grid(row=row_idx, column=0, sticky="ew", pady=2)
                row.grid_columnconfigure(0, weight=1)
                name = source_names.get(lbl.class_id, "?")
                coords = " ".join(f"{v:.3f}" for v in lbl.coords)
                ctk.CTkButton(
                    row,
                    text=f"{conflict.item.image_path.name}  |  {lbl.class_id}:{name}  |  {coords}",
                    anchor="w", font=ctk.CTkFont(family="Consolas", size=10),
                    height=26, fg_color=BLUE_SOFT, hover_color=BLUE_SOFT_HOVER,
                    command=lambda c=conflict: self._show_preview(c),
                ).grid(row=0, column=0, sticky="ew", padx=4, pady=3)
                default = self._default_choice(lbl.class_id)
                var = tk.StringVar(value=default)
                self._vars[(conflict.item.image_path.resolve(), lbl_idx)] = var
                ctk.CTkComboBox(
                    row, values=choices, variable=var, width=150, height=24,
                    font=ctk.CTkFont(size=10),
                    command=lambda _choice, c=conflict: self._show_preview(c),
                ).grid(row=0, column=1, sticky="e", padx=4)
                row_idx += 1

        preview_box = ctk.CTkFrame(body)
        preview_box.grid(row=0, column=1, sticky="nsew", padx=(6, 0))
        preview_box.grid_columnconfigure(0, weight=1)
        preview_box.grid_rowconfigure(1, weight=1)
        ctk.CTkLabel(preview_box, text="Preview", font=ctk.CTkFont(size=12, weight="bold")).grid(
            row=0, column=0, sticky="w", padx=8, pady=(6, 0)
        )
        self.preview_canvas = tk.Canvas(preview_box, bg="#111318", highlightthickness=0)
        self.preview_canvas.grid(row=1, column=0, sticky="nsew", padx=8, pady=8)

        footer = ctk.CTkFrame(self, fg_color="transparent")
        footer.grid(row=2, column=0, sticky="ew", padx=12, pady=(4, 12))
        ctk.CTkButton(footer, text="Cancel", width=80, fg_color="#374151", command=self.destroy).pack(side="right", padx=4)
        ctk.CTkButton(
            footer, text="Apply & Transfer", width=140,
            fg_color=BLUE_PRIMARY, hover_color=BLUE_HOVER, command=self._apply,
        ).pack(side="right", padx=4)

        if conflicts:
            self._show_preview(conflicts[0])

    def _default_choice(self, class_id: int) -> str:
        dst_id = self._mapping.get(class_id, class_id)
        if is_no_label(dst_id):
            return NO_LABEL_OPTION
        if dst_id in self._target_names:
            return format_class_choice(dst_id, self._target_names)
        match = next(
            (format_class_choice(cid, self._target_names)
             for cid, name in self._target_names.items()
             if name == self._source_names.get(class_id)),
            None,
        )
        return match or "Remove"

    @staticmethod
    def _is_drop_choice(choice: str) -> bool:
        return str(choice).strip().casefold() in {"remove", NO_LABEL_OPTION.casefold()}

    def _choice_target(self, choice: str) -> int | None:
        if self._is_drop_choice(choice):
            return None
        target = parse_class_choice(choice)
        if is_no_label(target):
            return None
        return target

    def _preview_labels(self, conflict: TransferConflict) -> list[LabelLine]:
        key = conflict.item.image_path.resolve()
        labels: list[LabelLine] = []
        for lbl_idx, lbl in enumerate(conflict.item.labels):
            target = self._choice_target(self._vars[(key, lbl_idx)].get())
            if target is not None:
                labels.append(LabelLine(target, list(lbl.coords)))
        return labels

    def _show_preview(self, conflict: TransferConflict) -> None:
        self.preview_canvas.delete("all")
        sample = SampleRecord(
            dataset_name="review", split=conflict.item.split,
            image_path=conflict.item.image_path, label_path=conflict.item.label_path,
            labels=self._preview_labels(conflict),
        )
        names = {**self._source_names, **self._target_names}
        names.pop(NO_LABEL_ID, None)
        try:
            rendered = render_sample_image(sample, names, line_width=2)
        except Exception:
            self.preview_canvas.create_text(120, 80, text="Preview unavailable", fill=TEXT_MUTED)
            return
        cw = max(200, self.preview_canvas.winfo_width())
        ch = max(180, self.preview_canvas.winfo_height())
        rendered.thumbnail((cw - 16, ch - 16))
        self._preview_photo = ImageTk.PhotoImage(rendered)
        self.preview_canvas.create_image(cw // 2, ch // 2, image=self._preview_photo)

    def _apply(self) -> None:
        overrides: dict[Path, list[LabelLine]] = {}
        for conflict in self._conflicts:
            key = conflict.item.image_path.resolve()
            overrides[key] = [
                LabelLine(lbl.class_id, list(lbl.coords))
                for lbl in self._preview_labels(conflict)
            ]
        self._on_apply(overrides)
        self.destroy()


class MoveSampleDialog(ctk.CTkToplevel):
    """Move one sample using the active source→target class mapping by default."""

    def __init__(
        self,
        parent: tk.Misc,
        sample: SampleRecord,
        source_names: dict[int, str],
        target_names: dict[int, str],
        target_ds_name: str,
        default_move: bool,
        mapping: dict[int, int] | None,
        on_apply: Callable[[int, int, bool, dict[int, int]], None],
    ) -> None:
        super().__init__(parent)
        self.sample = sample
        self.source_names = source_names
        self.target_names = target_names
        self.mapping = dict(mapping or {})
        self._on_apply = on_apply
        self.title(f"Move Sample — {target_ds_name}")
        self.geometry("520x350")
        self.resizable(False, False)
        self.transient(parent)
        self.grab_set()
        self.grid_columnconfigure(1, weight=1)

        ctk.CTkLabel(
            self, text=f"Sample: {sample.image_path.name}", font=ctk.CTkFont(weight="bold")
        ).grid(row=0, column=0, columnspan=2, sticky="w", padx=12, pady=(12, 2))
        ctk.CTkLabel(
            self,
            text="Source classes in this image: "
                 + (", ".join(
                     f"{cid}: {source_names.get(cid, '?')}" for cid in sorted(sample.class_ids)
                 ) if sample.class_ids else f"{NO_LABEL_OPTION} (no labels)"),
            font=ctk.CTkFont(size=11), text_color=TEXT_MUTED,
        ).grid(row=1, column=0, columnspan=2, sticky="w", padx=12, pady=(0, 6))

        src_choices = [f"{cid}: {source_names.get(cid, '?')}" for cid in sorted(sample.class_ids)]
        if not src_choices:
            src_choices = [NO_LABEL_OPTION]
        dst_choices = [NO_LABEL_OPTION] if not sample.class_ids else class_choices(target_names)
        self.src_combo = ctk.CTkComboBox(
            self, values=src_choices, width=260,
            command=self._on_source_change,
        )
        self.src_combo.set(src_choices[0])
        self.dst_combo = ctk.CTkComboBox(
            self, values=dst_choices, width=260,
            command=lambda _choice: self._refresh_resolved(),
        )
        if dst_choices:
            self.dst_combo.set(dst_choices[0])

        ctk.CTkLabel(self, text="Source class:").grid(row=2, column=0, sticky="w", padx=12, pady=6)
        self.src_combo.grid(row=2, column=1, sticky="ew", padx=(0, 12), pady=6)
        ctk.CTkLabel(self, text="Target / no-label (override):").grid(row=3, column=0, sticky="w", padx=12, pady=6)
        self.dst_combo.grid(row=3, column=1, sticky="ew", padx=(0, 12), pady=6)

        self.resolved_label = ctk.CTkLabel(
            self, text="", font=ctk.CTkFont(size=11), text_color=TEXT_MUTED, wraplength=470, justify="left"
        )
        self.resolved_label.grid(row=4, column=0, columnspan=2, sticky="w", padx=12, pady=(2, 6))

        self.move_var = tk.BooleanVar(value=default_move)
        ctk.CTkCheckBox(self, text="Move files (uncheck to copy)", variable=self.move_var).grid(
            row=5, column=1, sticky="w", padx=(0, 12), pady=2
        )

        footer = ctk.CTkFrame(self, fg_color="transparent")
        footer.grid(row=6, column=0, columnspan=2, sticky="ew", padx=12, pady=(10, 12))
        ctk.CTkButton(
            footer, text="Cancel", width=80, fg_color="#374151", command=self.destroy
        ).pack(side="right", padx=4)
        ctk.CTkButton(
            footer, text="Move Sample", width=120,
            fg_color=BLUE_PRIMARY, hover_color=BLUE_HOVER, command=self._apply,
        ).pack(side="right", padx=4)

        self._on_source_change(self.src_combo.get())

    @staticmethod
    def _parse_id(text: str) -> int | None:
        return parse_class_choice(text)

    def _on_source_change(self, choice: str) -> None:
        src_id = self._parse_id(choice)
        self._selected_src = src_id
        values = [NO_LABEL_OPTION] if is_no_label(src_id) else class_choices(self.target_names)
        self.dst_combo.configure(values=values)
        mapped = self.mapping.get(src_id) if src_id is not None else None
        if mapped is not None and any(self._parse_id(c) == mapped for c in values):
            self.dst_combo.set(format_class_choice(mapped, self.target_names))
        elif values:
            self.dst_combo.set(values[0])
        self._refresh_resolved()

    def _refresh_resolved(self) -> None:
        src_id = getattr(self, "_selected_src", None)
        dst_id = self._parse_id(self.dst_combo.get())
        mapped = self.mapping.get(src_id) if src_id is not None else None
        parts: list[str] = []
        if is_no_label(src_id):
            parts.append("Unlabeled source image → no-label (stays unlabeled in the target).")
        elif mapped is None:
            parts.append(f"Class {src_id} is not mapped — choose the target above.")
        else:
            src_name = self.source_names.get(src_id, "?")
            if is_no_label(mapped):
                parts.append(f"Mapping: {src_id}: {src_name} → no-label (drop its boxes).")
            else:
                dst_name = self.target_names.get(mapped, f"class_{mapped}")
                flag = " (overridden)" if mapped != dst_id else ""
                parts.append(f"Mapping: {src_id}: {src_name} → {mapped}: {dst_name}{flag}.")
        if is_no_label(dst_id) and not is_no_label(mapped):
            parts.append("Override: no-label — this class's boxes will be removed.")
        others = [
            cid for cid in sorted(self.sample.class_ids)
            if cid != src_id and cid in self.mapping
        ]
        if others:
            parts.append(
                "Other mapped labels: "
                + ", ".join(
                    f"{cid}→no-label" if is_no_label(self.mapping[cid])
                    else f"{cid}→{self.mapping[cid]} ({self.target_names.get(self.mapping[cid], '?')})"
                    for cid in others
                )
            )
        self.resolved_label.configure(text="  ".join(parts))

    def _apply(self) -> None:
        src_id = self._parse_id(self.src_combo.get())
        dst_id = self._parse_id(self.dst_combo.get())
        if src_id is None or dst_id is None:
            messagebox.showwarning(
                "Invalid Class", "Choose valid source and target classes.", parent=self
            )
            return
        if is_no_label(src_id):
            dst_id = NO_LABEL_ID
        mapping = dict(self.mapping)
        mapping[src_id] = dst_id
        self._on_apply(src_id, dst_id, self.move_var.get(), mapping)
        self.destroy()


class DownsampleDialog(ctk.CTkToplevel):
    """Configure a deterministic down-sample and preview it before applying."""

    MODES = ("per_class", "per_split", "global")
    COUNT_MODES = ("images", "instances")

    def __init__(
        self,
        parent: tk.Misc,
        dataset: DatasetInfo,
        on_apply: Callable[[DownsamplePlan, bool, str | None], None],
    ) -> None:
        super().__init__(parent)
        self.dataset = dataset
        self._on_apply = on_apply
        self._plan: DownsamplePlan | None = None
        self._records = None
        self._preview_after: str | None = None
        self.title(f"Down-sample — {dataset.name}")
        self.geometry("680x660")
        self.minsize(600, 560)
        self.transient(parent)
        self.grab_set()
        self.grid_columnconfigure(0, weight=1)
        self.grid_rowconfigure(7, weight=1)

        ctk.CTkLabel(
            self, text="Deterministic down-sampling", font=ctk.CTkFont(weight="bold")
        ).grid(row=0, column=0, sticky="w", padx=12, pady=(12, 2))
        ctk.CTkLabel(
            self,
            text="Cap samples per class, per split or globally. Image/label pairs stay together.",
            font=ctk.CTkFont(size=11), text_color=TEXT_MUTED,
        ).grid(row=1, column=0, sticky="w", padx=12, pady=(0, 8))

        cfg = ctk.CTkFrame(self)
        cfg.grid(row=2, column=0, sticky="ew", padx=12)
        cfg.grid_columnconfigure(1, weight=1)

        self.mode_var = ctk.StringVar(value="per_class")
        self.count_var = ctk.StringVar(value="images")
        ctk.CTkLabel(cfg, text="Mode:").grid(row=0, column=0, sticky="w", padx=8, pady=6)
        ctk.CTkOptionMenu(
            cfg, variable=self.mode_var, values=list(self.MODES), width=150,
            command=lambda _v: self._schedule_preview(),
        ).grid(row=0, column=1, sticky="w", pady=6)
        ctk.CTkLabel(cfg, text="Count:").grid(row=0, column=2, sticky="e", padx=(12, 4), pady=6)
        ctk.CTkOptionMenu(
            cfg, variable=self.count_var, values=list(self.COUNT_MODES), width=120,
            command=lambda _v: self._schedule_preview(),
        ).grid(row=0, column=3, sticky="w", pady=6)

        def _entry(row: int, label: str, default: str, tip_text: str) -> ctk.CTkEntry:
            ctk.CTkLabel(cfg, text=label).grid(row=row, column=0, sticky="w", padx=8, pady=3)
            widget = tip(ctk.CTkEntry(cfg, width=110), tip_text)
            widget.insert(0, default)
            widget.grid(row=row, column=1, sticky="w", pady=3)
            widget.bind("<KeyRelease>", lambda _e: self._schedule_preview())
            return widget

        self.class_cap = _entry(
            1, "Per-class cap:", "20", "Maximum images (or instances) kept for each class."
        )
        split_row = ctk.CTkFrame(cfg, fg_color="transparent")
        split_row.grid(row=2, column=1, columnspan=3, sticky="w")
        self.split_entries: dict[str, ctk.CTkEntry] = {}
        for i, split in enumerate(SPLITS):
            ctk.CTkLabel(split_row, text=split).grid(row=0, column=i * 2, padx=(4, 2))
            entry = ctk.CTkEntry(split_row, width=64)
            entry.insert(0, "100")
            entry.grid(row=0, column=i * 2 + 1, padx=(0, 8))
            entry.bind("<KeyRelease>", lambda _e: self._schedule_preview())
            self.split_entries[split] = entry
        ctk.CTkLabel(cfg, text="Per-split caps:").grid(row=2, column=0, sticky="w", padx=8, pady=3)
        self.total_entry = _entry(
            3, "Global total:", "100", "Total images to keep when mode is 'global'."
        )
        self.seed_entry = _entry(
            4, "Seed:", "42", "Same seed + same options always selects the same images."
        )
        self.keep_unlabeled = tk.BooleanVar(value=True)
        ctk.CTkCheckBox(
            cfg, text="Always keep unlabeled images", variable=self.keep_unlabeled,
            command=self._schedule_preview, font=ctk.CTkFont(size=11),
        ).grid(row=5, column=1, columnspan=2, sticky="w", pady=(4, 2))

        ctk.CTkButton(
            self, text="Refresh Preview", width=130, fg_color=BLUE_SOFT,
            hover_color=BLUE_SOFT_HOVER, command=self.refresh_preview,
        ).grid(row=3, column=0, sticky="w", padx=12, pady=(8, 4))

        self.summary = ctk.CTkTextbox(
            self, font=ctk.CTkFont(family="Consolas", size=11), wrap="none"
        )
        self.summary.grid(row=7, column=0, sticky="nsew", padx=12, pady=4)

        footer = ctk.CTkFrame(self, fg_color="transparent")
        footer.grid(row=8, column=0, sticky="ew", padx=12, pady=(4, 12))
        ctk.CTkButton(
            footer, text="Cancel", width=80, fg_color="#374151", command=self.destroy
        ).pack(side="right", padx=4)
        ctk.CTkButton(
            footer, text="Export New…", width=120, fg_color=BLUE_SOFT,
            hover_color=BLUE_SOFT_HOVER, command=self._export,
        ).pack(side="right", padx=4)
        ctk.CTkButton(
            footer, text="Apply In Place", width=130, fg_color=BLUE_PRIMARY,
            hover_color=BLUE_HOVER, command=self._in_place,
        ).pack(side="right", padx=4)

        # One synchronous scan on open so the first preview is ready immediately;
        # later option edits reuse the cached records with debounced refreshes.
        self._run_preview()

    def _collect_options(self) -> DownsampleOptions:
        def _int(widget: ctk.CTkEntry, default: int) -> int:
            try:
                return max(0, int(widget.get()))
            except ValueError:
                return default

        return DownsampleOptions(
            mode=self.mode_var.get(),  # type: ignore[arg-type]
            count_mode=self.count_var.get(),  # type: ignore[arg-type]
            target_per_class=_int(self.class_cap, 20),
            target_per_split={
                split: _int(entry, 100) for split, entry in self.split_entries.items()
            },  # type: ignore[arg-type]
            target_total=_int(self.total_entry, 100),
            seed=_int(self.seed_entry, 42),
            keep_unlabeled=self.keep_unlabeled.get(),
        )

    def _get_records(self):
        if self._records is None:
            self._records = collect_downsample_records(self.dataset)
        return self._records

    def _schedule_preview(self, delay_ms: int = 180) -> None:
        """Debounce preview rebuilds so mid-typing edits don't block/freeze the UI."""
        if not self.winfo_exists():
            return
        if self._preview_after is not None:
            try:
                self.after_cancel(self._preview_after)
            except Exception:
                pass
            self._preview_after = None
        try:
            self._preview_after = self.after(delay_ms, self._run_preview)
        except Exception:
            self._preview_after = None

    def _run_preview(self) -> None:
        self._preview_after = None
        if not self.winfo_exists():
            return
        try:
            plan = plan_downsample(self.dataset, self._collect_options(), records=self._get_records())
        except Exception as exc:  # options edited mid-typing
            if not self.winfo_exists():
                return
            self.summary.delete("1.0", "end")
            self.summary.insert("1.0", f"Could not build preview: {exc}")
            self._plan = None
            return
        if not self.winfo_exists():
            return
        self._plan = plan
        self.summary.delete("1.0", "end")
        self.summary.insert(
            "1.0", format_downsample_summary(plan, self.dataset.names)
        )

    def refresh_preview(self) -> None:
        self._schedule_preview(delay_ms=0)

    def _require_plan(self) -> DownsamplePlan | None:
        plan = self._plan or plan_downsample(self.dataset, self._collect_options(), records=self._get_records())
        if not plan.remove:
            messagebox.showinfo(
                "Nothing to Down-sample",
                "These targets keep every image already; no changes are needed.",
                parent=self,
            )
            return None
        return plan

    def _in_place(self) -> None:
        plan = self._require_plan()
        if plan is None:
            return
        if not messagebox.askyesno(
            "Confirm In-place Down-sample",
            f"Permanently remove {len(plan.remove)} image/label pairs from "
            f"'{self.dataset.name}'?\n\nYou can undo this immediately afterwards.",
            parent=self,
        ):
            return
        self._on_apply(plan, True, None)
        self.destroy()

    def _export(self) -> None:
        plan = self._require_plan()
        if plan is None:
            return
        from tkinter import simpledialog

        name = simpledialog.askstring(
            "Export Down-sampled Dataset",
            "New dataset folder name:",
            initialvalue=f"{self.dataset.name}_downsampled",
            parent=self,
        )
        if not name:
            return
        self._on_apply(plan, False, name.strip())
        self.destroy()


class ClassSplitRatiosDialog(ctk.CTkToplevel):
    """Edit the full train/val/test split ratio for every source class."""

    def __init__(
        self,
        parent: tk.Misc,
        source: DatasetInfo,
        global_ratios: dict[SplitName, float],
        per_class_ratios: dict[int, dict[SplitName, float]],
        mapping: dict[int, int],
        counts_per_class: dict[int, int],
        on_apply: Callable[[dict[int, dict[SplitName, float]]], None],
    ) -> None:
        super().__init__(parent)
        self.source = source
        self._global_ratios = normalize_ratios(global_ratios)
        self._mapping = dict(mapping)
        self._counts = dict(counts_per_class)
        self._on_apply = on_apply
        self.title(f"Per-Class Split Ratios — {source.name}")
        self.geometry("640x680")
        self.minsize(580, 520)
        self.transient(parent)
        self.grab_set()
        self.grid_columnconfigure(0, weight=1)
        self.grid_rowconfigure(4, weight=1)

        ctk.CTkLabel(
            self, text="Train / Val / Test ratio for every class",
            font=ctk.CTkFont(weight="bold"),
        ).grid(row=0, column=0, sticky="w", padx=12, pady=(12, 2))
        tip(
            ctk.CTkLabel(
                self,
                text="Each class distributes its selected images by its own ratio. "
                     "Set val/test to 0 to keep a class out of those splits.",
                font=ctk.CTkFont(size=11), text_color=TEXT_MUTED,
                wraplength=600, justify="left",
            ),
            "Ratios are normalized per class. images shared by several classes are deduplicated.",
        ).grid(row=1, column=0, sticky="w", padx=12, pady=(0, 8))

        quick = ctk.CTkFrame(self, fg_color=BLUE_SOFT, corner_radius=6)
        quick.grid(row=2, column=0, sticky="ew", padx=12, pady=(0, 6))
        tip(
            ctk.CTkLabel(quick, text="Set all classes:", font=ctk.CTkFont(size=11, weight="bold")),
            "Fill every class row with the same ratios.",
        ).pack(side="left", padx=(10, 6), pady=6)
        self._quick_entries: dict[SplitName, ctk.CTkEntry] = {}
        for split, short in (("train", "tr"), ("val", "va"), ("test", "te")):
            entry = tip(ctk.CTkEntry(quick, width=56), f"Default {split} ratio applied to all classes.")
            entry.insert(0, f"{self._global_ratios[split]:g}")
            entry.pack(side="left", padx=2, pady=6)
            self._quick_entries[split] = entry
            tip(ctk.CTkLabel(quick, text=short, font=ctk.CTkFont(size=11)), split).pack(
                side="left", padx=(0, 6)
            )
        ctk.CTkButton(
            quick, text="Apply to All", width=100, height=26,
            fg_color=BLUE_PRIMARY, hover_color=BLUE_HOVER, command=self._apply_to_all,
        ).pack(side="left", padx=4, pady=6)
        ctk.CTkButton(
            quick, text="Reset to Global", width=120, height=26,
            fg_color=BLUE_SOFT, hover_color=BLUE_SOFT_HOVER, command=self._reset_to_global,
        ).pack(side="left", padx=4, pady=6)

        col_specs = ((0, 44), (1, 120), (0, 62), (0, 62), (0, 62))
        header = ctk.CTkFrame(self, fg_color="transparent")
        header.grid(row=3, column=0, sticky="ew", padx=12, pady=(0, 2))
        for col, (weight, minsize) in enumerate(col_specs):
            header.grid_columnconfigure(col, weight=weight, minsize=minsize)
        ctk.CTkLabel(header, text="ID", font=ctk.CTkFont(size=11, weight="bold")).grid(
            row=0, column=0, sticky="w", padx=6
        )
        ctk.CTkLabel(header, text="Class", font=ctk.CTkFont(size=11, weight="bold")).grid(
            row=0, column=1, sticky="w", padx=6
        )
        for i, split in enumerate(SPLITS):
            ctk.CTkLabel(header, text=split, font=ctk.CTkFont(size=11, weight="bold")).grid(
                row=0, column=2 + i, padx=4
            )

        self.rows = ctk.CTkScrollableFrame(self, height=220)
        self.rows.grid(row=4, column=0, sticky="nsew", padx=12, pady=(0, 6))
        for col, (weight, minsize) in enumerate(col_specs):
            self.rows.grid_columnconfigure(col, weight=weight, minsize=minsize)

        unlabeled = get_dataset_stats(self.source).unlabeled_images
        class_ids = sorted(self.source.names) + ([NO_LABEL_ID] if unlabeled else [])
        self.class_entries: dict[int, dict[SplitName, ctk.CTkEntry]] = {}
        for row, cid in enumerate(class_ids):
            ratio = normalize_ratios(per_class_ratios.get(cid) or self._global_ratios)
            ctk.CTkLabel(self.rows, text=str(cid), font=ctk.CTkFont(size=11)).grid(
                row=row, column=0, sticky="w", padx=6, pady=2
            )
            ctk.CTkLabel(
                self.rows,
                text=NO_LABEL_NAME if cid == NO_LABEL_ID else self.source.names[cid],
                font=ctk.CTkFont(size=11), anchor="w",
            ).grid(row=row, column=1, sticky="ew", padx=6, pady=2)
            entries: dict[SplitName, ctk.CTkEntry] = {}
            for i, split in enumerate(SPLITS):
                entry = ctk.CTkEntry(self.rows, width=58)
                entry.insert(0, f"{ratio[split]:g}")
                entry.grid(row=row, column=2 + i, padx=4, pady=2)
                entry.bind("<KeyRelease>", lambda _e: self._schedule_preview())
                entries[split] = entry
            self.class_entries[cid] = entries

        tip(
            ctk.CTkLabel(
                self, text="Planned placement (images per class / split):",
                font=ctk.CTkFont(size=11, weight="bold"),
            ),
            "Resulting split counts using the current ratios and per-class sample counts.",
        ).grid(row=5, column=0, sticky="w", padx=12, pady=(2, 2))
        self.summary = ctk.CTkTextbox(self, height=120, font=ctk.CTkFont(family="Consolas", size=11))
        self.summary.grid(row=6, column=0, sticky="nsew", padx=12, pady=(0, 4))

        footer = ctk.CTkFrame(self, fg_color="transparent")
        footer.grid(row=7, column=0, sticky="ew", padx=12, pady=(4, 12))
        ctk.CTkButton(
            footer, text="Cancel", width=80, fg_color="#374151", command=self.destroy
        ).pack(side="right", padx=4)
        ctk.CTkButton(
            footer, text="Save Ratios", width=120, fg_color=BLUE_PRIMARY,
            hover_color=BLUE_HOVER, command=self._save,
        ).pack(side="right", padx=4)
        ctk.CTkButton(
            footer, text="Refresh Preview", width=130, fg_color=BLUE_SOFT,
            hover_color=BLUE_SOFT_HOVER, command=self.refresh_preview,
        ).pack(side="right", padx=4)

        self.refresh_preview()

    def _read_ratios(self, *, strict: bool) -> dict[int, dict[SplitName, float]] | None:
        result: dict[int, dict[SplitName, float]] = {}
        for cid, entries in self.class_entries.items():
            values: dict[SplitName, float] = {}
            for split in SPLITS:
                raw = entries[split].get().strip()
                try:
                    val = float(raw) if raw else self._global_ratios[split]
                except ValueError:
                    if strict:
                        messagebox.showerror(
                            "Invalid Ratio", f"Enter a number for {split} of class {cid}.", parent=self
                        )
                        return None
                    val = self._global_ratios[split]
                if not math.isfinite(val) or val < 0:
                    if strict:
                        messagebox.showerror(
                            "Invalid Ratio",
                            f"Ratios must be non-negative numbers (class {cid}).", parent=self,
                        )
                        return None
                    val = self._global_ratios[split]
                values[split] = val
            result[cid] = normalize_ratios(values)
        return result

    def _apply_to_all(self) -> None:
        values: dict[SplitName, float] = {}
        for split in SPLITS:
            try:
                val = float(self._quick_entries[split].get().strip() or 0)
            except ValueError:
                messagebox.showerror("Invalid Ratio", "Enter numeric values for all three splits.", parent=self)
                return
            if not math.isfinite(val) or val < 0:
                messagebox.showerror("Invalid Ratio", "Ratios must be non-negative numbers.", parent=self)
                return
            values[split] = val
        norm = normalize_ratios(values)
        for entries in self.class_entries.values():
            for split in SPLITS:
                entries[split].delete(0, "end")
                entries[split].insert(0, f"{norm[split]:g}")
        self.refresh_preview()

    def _reset_to_global(self) -> None:
        for split in SPLITS:
            entry = self._quick_entries[split]
            entry.delete(0, "end")
            entry.insert(0, f"{self._global_ratios[split]:g}")
        for entries in self.class_entries.values():
            for split in SPLITS:
                entries[split].delete(0, "end")
                entries[split].insert(0, f"{self._global_ratios[split]:g}")
        self.refresh_preview()

    def refresh_preview(self) -> None:
        ratios = self._read_ratios(strict=False) or {}
        lines = ["  ID  Class              tr   va   te   (selected)"]
        try:
            items = build_transfer_items(
                self.source, self._mapping, self._counts,
                split_ratios=self._global_ratios,
                per_class_split_ratios=ratios,
                seed=42,
            )
            split_totals = {s: 0 for s in SPLITS}
            for cid in sorted(self.class_entries):
                counts = {s: 0 for s in SPLITS}
                for item in items:
                    if cid in item.selected_ids:
                        counts[item.target_split] += 1
                label = NO_LABEL_NAME if cid == NO_LABEL_ID else self.source.names.get(cid, "?")
                name = label[:16]
                lines.append(
                    f"{cid:>4}  {name:<16}  {counts['train']:>3}  {counts['val']:>3}  "
                    f"{counts['test']:>3}  ({self._counts.get(cid, 0)})"
                )
                for split in SPLITS:
                    split_totals[split] += counts[split]
            lines.append("-" * 52)
            lines.append(
                f"    Unique images: tr={sum(1 for i in items if i.target_split == 'train')}  "
                f"va={sum(1 for i in items if i.target_split == 'val')}  "
                f"te={sum(1 for i in items if i.target_split == 'test')}"
            )
            lines.append("Shared multi-class images count toward each of their classes.")
        except Exception as exc:
            lines.append(f"Preview unavailable: {exc}")
        self.summary.delete("1.0", "end")
        self.summary.insert("1.0", "\n".join(lines))

    def _save(self) -> None:
        ratios = self._read_ratios(strict=True)
        if ratios is None:
            return
        self._on_apply(ratios)
        self.destroy()
