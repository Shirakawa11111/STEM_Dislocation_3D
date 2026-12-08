"""Desktop entry point for the Mo reconstruction window."""

from __future__ import annotations

import os
from pathlib import Path

import customtkinter as ctk


def output_root() -> Path:
    """Return ``STEM3D_OUTPUT_DIR`` if set, otherwise the current directory."""
    root = os.environ.get("STEM3D_OUTPUT_DIR")
    if root:
        os.makedirs(root, exist_ok=True)
        return Path(root)
    return Path.cwd()


def launch(output_dir: Path | None = None) -> None:
    from stem3d.app.mo_workflow_view import MoWorkflowWindow

    ctk.set_appearance_mode("dark")
    ctk.set_default_color_theme("dark-blue")
    root = ctk.CTk()
    root.withdraw()
    window = MoWorkflowWindow(root, Path(output_dir) if output_dir else output_root())

    def on_destroy(event):
        if event.widget is window:
            root.quit()

    window.bind("<Destroy>", on_destroy, add="+")
    root.mainloop()
    root.destroy()
