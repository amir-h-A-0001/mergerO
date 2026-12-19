from __future__ import annotations

"""Small reusable dashboard widgets."""

import tkinter as tk

import customtkinter as ctk

from yolo_manager.discovery import SPLITS
from yolo_manager.models import SplitName

from .theme import BLUE_BORDER, BLUE_PRIMARY, SURFACE, TEXT_MUTED, tip

class StatCard(ctk.CTkFrame):
    def __init__(self, master: tk.Misc, title: str, accent: str = BLUE_PRIMARY) -> None:
        super().__init__(master, fg_color=SURFACE, border_width=1, border_color=BLUE_BORDER)
        self.accent = accent
        ctk.CTkLabel(self, text=title, font=ctk.CTkFont(size=11), text_color=TEXT_MUTED).pack(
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
        "val": BLUE_PRIMARY,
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

