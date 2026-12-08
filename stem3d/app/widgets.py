"""Small native controls shared by the scientific desktop views."""

import tkinter as tk

import customtkinter as ctk

from stem3d.app.theme import COLORS, RADIUS


class Tooltip:
    def __init__(self, widget, text):
        self.widget, self.text = widget, text
        self.popup = None
        self.timer = None
        widget.bind("<Enter>", self.schedule, add="+")
        widget.bind("<Leave>", self.hide, add="+")
        widget.bind("<ButtonPress>", self.hide, add="+")
        widget.bind("<Destroy>", self.hide, add="+")
        widget.bind("<FocusIn>", self.schedule, add="+")
        widget.bind("<FocusOut>", self.hide, add="+")

    def schedule(self, _event=None):
        self.hide()
        self.timer = self.widget.after(400, self.show)

    def show(self):
        self.timer = None
        if not self.widget.winfo_exists():
            return
        self.popup = tk.Toplevel(self.widget)
        self.popup.overrideredirect(True)
        label = tk.Label(
            self.popup,
            text=self.text,
            bg=COLORS["surface_alt"],
            fg=COLORS["text"],
            padx=8,
            pady=5,
        )
        label.pack()
        self.popup.update_idletasks()
        x = min(
            self.widget.winfo_rootx(),
            self.widget.winfo_screenwidth() - self.popup.winfo_reqwidth() - 8,
        )
        y = self.widget.winfo_rooty() + self.widget.winfo_height() + 6
        self.popup.geometry(f"+{max(0, x)}+{y}")

    def hide(self, _event=None):
        if self.timer:
            try:
                self.widget.after_cancel(self.timer)
            except tk.TclError:
                pass
            self.timer = None
        if self.popup:
            try:
                self.popup.destroy()
            except tk.TclError:
                pass
            self.popup = None


def secondary_button(parent, **kwargs):
    widget = ctk.CTkButton(
        parent,
        fg_color=COLORS["surface_alt"],
        hover_color=COLORS["border"],
        text_color=COLORS["text"],
        corner_radius=RADIUS,
        **kwargs,
    )
    keyboard_control(widget, widget.invoke)
    return widget


def keyboard_control(widget, action):
    widget._canvas.configure(takefocus=lambda *_: int(widget.cget("state") == "normal"))
    widget.bind(
        "<Return>",
        lambda _: action() if widget.cget("state") == "normal" else None,
        add="+",
    )
    widget.bind(
        "<space>",
        lambda _: action() if widget.cget("state") == "normal" else None,
        add="+",
    )
