from __future__ import annotations

"""Transfer conflict review and single-sample move dialogs."""

import tkinter as tk
from pathlib import Path
from tkinter import messagebox
from typing import Callable

import customtkinter as ctk
from PIL import ImageTk

from yolo_manager.models import LabelLine, SampleRecord
from yolo_manager.sampling import render_sample_image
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
            "Review each extra object and reassign or remove it before transferring.",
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
            self._target_names.setdefault(dst_id, source_names.get(src_id, f"class_{src_id}"))
        self._on_apply = on_apply
        self._vars: dict[tuple[Path, int], tk.StringVar] = {}
        self._preview_photo: ImageTk.PhotoImage | None = None
        self.grid_columnconfigure(0, weight=1)
        self.grid_rowconfigure(1, weight=1)

        ctk.CTkLabel(
            self,
            text="Review every object in the affected images. Choose a target class or Remove.",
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
        choices = ["Remove"] + [f"{cid}: {name}" for cid, name in sorted(target_names.items())]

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
        if dst_id in self._target_names:
            return f"{dst_id}: {self._target_names[dst_id]}"
        match = next(
            (f"{cid}: {name}" for cid, name in self._target_names.items()
             if name == self._source_names.get(class_id)),
            None,
        )
        return match or "Remove"

    def _show_preview(self, conflict: TransferConflict) -> None:
        self.preview_canvas.delete("all")
        sample = SampleRecord(
            dataset_name="review", split=conflict.item.split,
            image_path=conflict.item.image_path, label_path=conflict.item.label_path,
            labels=conflict.item.labels,
        )
        try:
            rendered = render_sample_image(sample, self._source_names, line_width=2)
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
            labels: list[LabelLine] = []
            for lbl_idx, lbl in enumerate(conflict.item.labels):
                choice = self._vars[(key, lbl_idx)].get()
                if choice == "Remove":
                    continue
                try:
                    target_id = int(choice.split(":", 1)[0])
                except ValueError:
                    continue
                labels.append(LabelLine(target_id, list(lbl.coords)))
            overrides[key] = labels
        self._on_apply(overrides)
        self.destroy()


class MoveSampleDialog(ctk.CTkToplevel):
    """Choose source class / target class for the single-sample move action."""

    def __init__(
        self,
        parent: tk.Misc,
        sample: SampleRecord,
        source_names: dict[int, str],
        target_names: dict[int, str],
        target_ds_name: str,
        default_move: bool,
        on_apply: Callable[[int, int, bool], None],
    ) -> None:
        super().__init__(parent)
        self.title(f"Move Sample — {target_ds_name}")
        self.geometry("460x260")
        self.resizable(False, False)
        self.transient(parent)
        self.grab_set()
        self.grid_columnconfigure(1, weight=1)
        ctk.CTkLabel(self, text=f"Sample: {sample.image_path.name}", font=ctk.CTkFont(weight="bold")).grid(
            row=0, column=0, columnspan=2, sticky="w", padx=12, pady=(12, 4)
        )
        src_choices = [f"{cid}: {source_names.get(cid, '?')}" for cid in sorted(sample.class_ids)]
        if not src_choices:
            src_choices = [f"{cid}: {source_names.get(cid, '?')}" for cid in sorted(source_names)]
        self.src_combo = ctk.CTkComboBox(self, values=src_choices, width=240)
        self.src_combo.set(src_choices[0])
        self.dst_combo = ctk.CTkComboBox(
            self,
            values=[f"{cid}: {name}" for cid, name in sorted(target_names.items())],
            width=240,
        )
        if target_names:
            first = min(target_names)
            self.dst_combo.set(f"{first}: {target_names[first]}")
        ctk.CTkLabel(self, text="Source class:").grid(row=1, column=0, sticky="w", padx=12, pady=6)
        self.src_combo.grid(row=1, column=1, sticky="ew", padx=(0, 12), pady=6)
        ctk.CTkLabel(self, text="Target class:").grid(row=2, column=0, sticky="w", padx=12, pady=6)
        self.dst_combo.grid(row=2, column=1, sticky="ew", padx=(0, 12), pady=6)
        self.move_var = tk.BooleanVar(value=default_move)
        ctk.CTkCheckBox(self, text="Move files (uncheck to copy)", variable=self.move_var).grid(
            row=3, column=1, sticky="w", padx=(0, 12), pady=6
        )
        footer = ctk.CTkFrame(self, fg_color="transparent")
        footer.grid(row=4, column=0, columnspan=2, sticky="ew", padx=12, pady=(4, 12))
        ctk.CTkButton(footer, text="Cancel", width=80, fg_color="#374151", command=self.destroy).pack(side="right", padx=4)
        ctk.CTkButton(
            footer, text="Move Sample", width=120,
            fg_color=BLUE_PRIMARY, hover_color=BLUE_HOVER, command=self._apply,
        ).pack(side="right", padx=4)

    def _apply(self) -> None:
        try:
            src_id = int(self.src_combo.get().split(":", 1)[0])
            dst_id = int(self.dst_combo.get().split(":", 1)[0])
        except ValueError:
            messagebox.showwarning("Invalid Class", "Choose valid source and target classes.", parent=self)
            return
        self._on_apply(src_id, dst_id, self.move_var.get())
        self.destroy()
