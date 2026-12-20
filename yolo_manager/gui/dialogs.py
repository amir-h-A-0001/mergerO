from __future__ import annotations

"""Transfer conflict review and single-sample move dialogs."""

import tkinter as tk
from pathlib import Path
from tkinter import messagebox
from typing import Callable

import customtkinter as ctk
from PIL import ImageTk

from yolo_manager.discovery import SPLITS
from yolo_manager.models import (
    NO_LABEL_ID,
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
    format_downsample_summary,
    plan_downsample,
    render_sample_image,
)
from yolo_manager.transfer import TransferConflict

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
                 + ", ".join(
                     f"{cid}: {source_names.get(cid, '?')}" for cid in sorted(sample.class_ids)
                 ) or "—",
            font=ctk.CTkFont(size=11), text_color=TEXT_MUTED,
        ).grid(row=1, column=0, columnspan=2, sticky="w", padx=12, pady=(0, 6))

        src_choices = [f"{cid}: {source_names.get(cid, '?')}" for cid in sorted(sample.class_ids)]
        if not src_choices:
            src_choices = [f"{cid}: {source_names.get(cid, '?')}" for cid in sorted(source_names)]
        dst_choices = class_choices(target_names)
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
        mapped = self.mapping.get(src_id) if src_id is not None else None
        values = self.dst_combo.cget("values")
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
        if mapped is None:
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
            command=lambda _v: self.refresh_preview(),
        ).grid(row=0, column=1, sticky="w", pady=6)
        ctk.CTkLabel(cfg, text="Count:").grid(row=0, column=2, sticky="e", padx=(12, 4), pady=6)
        ctk.CTkOptionMenu(
            cfg, variable=self.count_var, values=list(self.COUNT_MODES), width=120,
            command=lambda _v: self.refresh_preview(),
        ).grid(row=0, column=3, sticky="w", pady=6)

        def _entry(row: int, label: str, default: str, tip_text: str) -> ctk.CTkEntry:
            ctk.CTkLabel(cfg, text=label).grid(row=row, column=0, sticky="w", padx=8, pady=3)
            widget = tip(ctk.CTkEntry(cfg, width=110), tip_text)
            widget.insert(0, default)
            widget.grid(row=row, column=1, sticky="w", pady=3)
            widget.bind("<KeyRelease>", lambda _e: self.refresh_preview())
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
            entry.bind("<KeyRelease>", lambda _e: self.refresh_preview())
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
            command=self.refresh_preview, font=ctk.CTkFont(size=11),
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

        self.refresh_preview()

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

    def refresh_preview(self) -> None:
        try:
            plan = plan_downsample(self.dataset, self._collect_options())
        except Exception as exc:  # options edited mid-typing
            self.summary.delete("1.0", "end")
            self.summary.insert("1.0", f"Could not build preview: {exc}")
            self._plan = None
            return
        self._plan = plan
        self.summary.delete("1.0", "end")
        self.summary.insert(
            "1.0", format_downsample_summary(plan, self.dataset.names)
        )

    def _require_plan(self) -> DownsamplePlan | None:
        plan = self._plan or plan_downsample(self.dataset, self._collect_options())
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
