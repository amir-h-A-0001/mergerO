from __future__ import annotations

"""Shared palette and hover-tooltip helpers for the GUI package."""

import random
import tkinter as tk

import customtkinter as ctk

ctk.set_appearance_mode("dark")
ctk.set_default_color_theme("blue")

# Shared blue palette: primary actions, hover, muted secondary and subtle borders.
BLUE_PRIMARY = "#2563eb"
BLUE_HOVER = "#1d4ed8"
BLUE_SOFT = "#1e3a5f"
BLUE_SOFT_HOVER = "#284b78"
BLUE_BORDER = "#334c6b"
TEXT_MUTED = "#94a3b8"
SURFACE = "#161b22"
CANVAS_BG = "#111318"


def class_color_hex(class_id: int) -> str:
    if class_id == -1:
        return "#6b7280"
    rng = random.Random(class_id * 9973 + 17)
    r = rng.randint(90, 255)
    g = rng.randint(90, 255)
    b = rng.randint(90, 255)
    return f"#{r:02x}{g:02x}{b:02x}"


class ToolTip:
    """Small delayed tooltip with safe cleanup when the host widget is destroyed."""

    DELAY_MS = 350

    def __init__(self, widget: tk.Misc, text: str) -> None:
        self.widget = widget
        self.text = text
        self._after: str | None = None
        self._tip: tk.Toplevel | None = None
        try:
            widget.bind("<Enter>", self._schedule, add="+")
            widget.bind("<Leave>", self._hide, add="+")
            widget.bind("<Destroy>", self._destroy, add="+")
        except tk.TclError:
            pass

    def _schedule(self, _event: tk.Event | None = None) -> None:
        self._hide()
        try:
            self._after = self.widget.after(self.DELAY_MS, self._show)
        except (tk.TclError, AttributeError):
            self._after = None

    def _show(self) -> None:
        self._after = None
        if not self.text:
            return
        try:
            if not self.widget.winfo_exists():
                return
            x = self.widget.winfo_pointerx() + 14
            y = self.widget.winfo_pointery() + 18
            tip = tk.Toplevel(self.widget)
            tip.wm_overrideredirect(True)
            tip.wm_geometry(f"+{x}+{y}")
            label = tk.Label(
                tip, text=self.text, justify="left", wraplength=320,
                background="#0b1220", foreground="#e6edf3",
                relief="flat", borderwidth=1, padx=7, pady=5,
                font=("TkDefaultFont", 9),
            )
            label.pack()
            tip.attributes("-topmost", True)
            self._tip = tip
        except (tk.TclError, AttributeError):
            self._tip = None

    def _hide(self, _event: tk.Event | None = None) -> None:
        if self._after is not None:
            try:
                self.widget.after_cancel(self._after)
            except (tk.TclError, AttributeError):
                pass
            self._after = None
        if self._tip is not None:
            try:
                self._tip.destroy()
            except tk.TclError:
                pass
            self._tip = None

    def _destroy(self, event: tk.Event | None = None) -> None:
        if event is not None and event.widget is not self.widget:
            return
        self._hide()


def tip(widget: tk.Misc, text: str) -> tk.Misc:
    """Attach a hover explanation to a widget and return it for chaining."""
    if text:
        ToolTip(widget, text)
    return widget
