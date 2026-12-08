"""Settings and Import/Align modal dialogs for the STEM3D desktop workstation."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from stem3d.app.workspace_config import MATERIAL_PRESETS
from stem3d.workflows.general_workflow import GeneralWorkflowConfig


@dataclass
class WorkflowSettings:
    """User-configurable solver, calibration, and export settings for the GUI."""

    workflow_mode: str = "auto"  # "auto" | "general" | "mo_paper"
    route_method: str = "orientation_lifted"
    damped: bool = True
    max_outer_iterations: int = 12
    run_lovo: bool = True
    pixel_size_nm: float | None = None
    foil_thickness_nm: float | None = None
    thickness_sigma_nm: float = 0.0
    lattice: str | None = None  # None | "bcc" | "fcc" | "hcp"
    c_over_a: float = 1.587
    lattice_constant: float = 1.0
    crystal_context_path: Path | None = None
    void_mask_path: Path | None = None
    export_formats: tuple[str, ...] = ("vtp", "ca", "opendis", "graphml", "swc")

    def build_general_config(
        self, session: Path, output_dir: Path
    ) -> GeneralWorkflowConfig:
        return GeneralWorkflowConfig(
            session=Path(session),
            output_dir=Path(output_dir),
            route_method=self.route_method,
            damped=self.damped,
            max_outer_iterations=self.max_outer_iterations,
            run_lovo=self.run_lovo,
            pixel_size_nm=self.pixel_size_nm,
            foil_thickness_nm=self.foil_thickness_nm,
            thickness_sigma_nm=self.thickness_sigma_nm,
            lattice=self.lattice,
            c_over_a=self.c_over_a,
            lattice_constant=self.lattice_constant,
            crystal_context_path=self.crystal_context_path,
            export_formats=self.export_formats,
            void_mask_path=self.void_mask_path,
        )

    @classmethod
    def from_material_preset(
        cls, preset_id: str, *, base: WorkflowSettings | None = None
    ) -> WorkflowSettings:
        """Create a ``WorkflowSettings`` initialized from a curated material preset."""
        if preset_id not in MATERIAL_PRESETS:
            raise KeyError(f"unknown material preset: {preset_id!r}")
        p = MATERIAL_PRESETS[preset_id]
        src = base or cls()
        return cls(
            workflow_mode=src.workflow_mode,
            route_method=p.route_method,
            damped=p.damped,
            max_outer_iterations=p.max_outer_iterations,
            run_lovo=p.run_lovo,
            pixel_size_nm=src.pixel_size_nm,
            foil_thickness_nm=src.foil_thickness_nm,
            thickness_sigma_nm=src.thickness_sigma_nm,
            lattice=p.lattice,
            c_over_a=p.c_over_a,
            lattice_constant=p.lattice_constant_nm,
            crystal_context_path=src.crystal_context_path,
            void_mask_path=src.void_mask_path,
            export_formats=p.export_formats,
        )


def _parse_optional_float(raw: str, label: str) -> float | None:
    text = raw.strip()
    if not text:
        return None
    try:
        val = float(text)
    except ValueError as exc:
        raise ValueError(f"{label} must be a number (got {raw!r})") from exc
    if val <= 0:
        raise ValueError(f"{label} must be positive")
    return val


def open_settings_dialog(
    parent: Any,
    current: WorkflowSettings,
    on_apply: Callable[[WorkflowSettings], None],
) -> Any:
    """Open a modal dialog to configure reconstruction, calibration, and crystal settings."""
    import tkinter as tk
    from tkinter import filedialog, messagebox

    import customtkinter as ctk

    win = ctk.CTkToplevel(parent)
    win.title("STEM3D Workflow & Calibration Settings")
    win.geometry("600x620")
    win.transient(parent)
    win.grab_set()

    preset_labels = {"Custom (keep fields)": None}
    for pid, p in MATERIAL_PRESETS.items():
        preset_labels[p.label] = pid
    preset_var = tk.StringVar(value="Custom (keep fields)")
    mode_var = tk.StringVar(value=current.workflow_mode)
    route_var = tk.StringVar(value=current.route_method)
    damped_var = tk.BooleanVar(value=current.damped)
    lovo_var = tk.BooleanVar(value=current.run_lovo)
    outer_var = tk.StringVar(value=str(current.max_outer_iterations))
    px_var = tk.StringVar(
        value="" if current.pixel_size_nm is None else str(current.pixel_size_nm)
    )
    thick_var = tk.StringVar(
        value=""
        if current.foil_thickness_nm is None
        else str(current.foil_thickness_nm)
    )
    tsig_var = tk.StringVar(value=str(current.thickness_sigma_nm))
    lat_var = tk.StringVar(value="none" if current.lattice is None else current.lattice)
    a_var = tk.StringVar(value=str(current.lattice_constant))
    ca_var = tk.StringVar(value=str(current.c_over_a))
    ctx_var = tk.StringVar(
        value=""
        if current.crystal_context_path is None
        else str(current.crystal_context_path)
    )
    void_var = tk.StringVar(
        value="" if current.void_mask_path is None else str(current.void_mask_path)
    )

    def _apply_preset(choice: str) -> None:
        pid = preset_labels.get(choice)
        if pid is None:
            return
        p = MATERIAL_PRESETS[pid]
        route_var.set(p.route_method)
        damped_var.set(p.damped)
        outer_var.set(str(p.max_outer_iterations))
        lovo_var.set(p.run_lovo)
        lat_var.set("none" if p.lattice is None else p.lattice)
        a_var.set(str(p.lattice_constant_nm))
        ca_var.set(str(p.c_over_a))

    frame = ctk.CTkFrame(win, fg_color="transparent")
    frame.pack(fill="both", expand=True, padx=18, pady=14)
    frame.grid_columnconfigure(1, weight=1)

    def _row(r: int, label: str, widget: Any, browse_cmd: Any = None) -> None:
        ctk.CTkLabel(frame, text=label, anchor="w").grid(
            row=r, column=0, padx=(0, 10), pady=4, sticky="w"
        )
        widget.grid(row=r, column=1, pady=4, sticky="ew")
        if browse_cmd is not None:
            ctk.CTkButton(frame, text="Browse", width=70, command=browse_cmd).grid(
                row=r, column=2, padx=(6, 0), pady=4
            )

    _row(
        0,
        "Material preset",
        ctk.CTkOptionMenu(
            frame,
            variable=preset_var,
            values=list(preset_labels),
            command=_apply_preset,
        ),
    )
    _row(
        1,
        "Workflow mode",
        ctk.CTkOptionMenu(
            frame, variable=mode_var, values=["auto", "general", "mo_paper"]
        ),
    )
    _row(
        2,
        "Route method",
        ctk.CTkOptionMenu(
            frame, variable=route_var, values=["orientation_lifted", "isotropic"]
        ),
    )
    _row(
        3,
        "Proximal damping",
        ctk.CTkCheckBox(
            frame,
            text="Stabilize feedback oscillations (with unbiased MILP audit)",
            variable=damped_var,
        ),
    )
    _row(
        4,
        "Cross-validation",
        ctk.CTkCheckBox(
            frame, text="Run leave-one-view-out (LOVO) RMSE", variable=lovo_var
        ),
    )
    _row(5, "Max outer rounds", ctk.CTkEntry(frame, textvariable=outer_var))
    _row(
        6,
        "Pixel size (nm/px)",
        ctk.CTkEntry(
            frame, textvariable=px_var, placeholder_text="blank = uncalibrated px"
        ),
    )
    _row(
        7,
        "Foil thickness (nm)",
        ctk.CTkEntry(
            frame, textvariable=thick_var, placeholder_text="optional for density"
        ),
    )
    _row(8, "Thickness σ (nm)", ctk.CTkEntry(frame, textvariable=tsig_var))
    _row(
        9,
        "Crystal lattice",
        ctk.CTkOptionMenu(
            frame, variable=lat_var, values=["none", "bcc", "fcc", "hcp"]
        ),
    )
    _row(10, "Lattice a (nm)", ctk.CTkEntry(frame, textvariable=a_var))
    _row(11, "HCP c/a ratio", ctk.CTkEntry(frame, textvariable=ca_var))

    def _pick_ctx() -> None:
        fn = filedialog.askopenfilename(
            parent=win,
            title="Select crystal context JSON",
            filetypes=[("JSON", "*.json")],
        )
        if fn:
            ctx_var.set(fn)

    def _pick_void() -> None:
        fn = filedialog.askopenfilename(
            parent=win,
            title="Select 3-D void mask (.npy)",
            filetypes=[("NumPy", "*.npy")],
        )
        if fn:
            void_var.set(fn)

    _row(
        12,
        "Crystal context",
        ctk.CTkEntry(frame, textvariable=ctx_var),
        browse_cmd=_pick_ctx,
    )
    _row(
        13,
        "Void mask (.npy)",
        ctk.CTkEntry(frame, textvariable=void_var),
        browse_cmd=_pick_void,
    )

    btns = ctk.CTkFrame(win, fg_color="transparent")
    btns.pack(fill="x", padx=18, pady=(4, 14))

    def _apply() -> None:
        try:
            max_outer = int(outer_var.get().strip())
            if max_outer < 1:
                raise ValueError("Max outer rounds must be >= 1")
            px = _parse_optional_float(px_var.get(), "Pixel size")
            thick = _parse_optional_float(thick_var.get(), "Foil thickness")
            tsig_txt = tsig_var.get().strip()
            tsig = float(tsig_txt) if tsig_txt else 0.0
            if tsig < 0:
                raise ValueError("Thickness sigma must be >= 0")
            lat_a = _parse_optional_float(a_var.get(), "Lattice constant a") or 1.0
            c_over_a = _parse_optional_float(ca_var.get(), "HCP c/a") or 1.587
            lat = None if lat_var.get() == "none" else lat_var.get()
            ctx = Path(ctx_var.get().strip()) if ctx_var.get().strip() else None
            if ctx is not None and not ctx.is_file():
                raise ValueError(f"Crystal context file not found: {ctx}")
            vm = Path(void_var.get().strip()) if void_var.get().strip() else None
            if vm is not None and not vm.is_file():
                raise ValueError(f"Void mask file not found: {vm}")
            updated = WorkflowSettings(
                workflow_mode=mode_var.get(),
                route_method=route_var.get(),
                damped=bool(damped_var.get()),
                max_outer_iterations=max_outer,
                run_lovo=bool(lovo_var.get()),
                pixel_size_nm=px,
                foil_thickness_nm=thick,
                thickness_sigma_nm=tsig,
                lattice=lat,
                c_over_a=c_over_a,
                lattice_constant=lat_a,
                crystal_context_path=ctx,
                void_mask_path=vm,
                export_formats=current.export_formats,
            )
        except Exception as exc:
            messagebox.showerror("Invalid settings", str(exc), parent=win)
            return
        on_apply(updated)
        win.destroy()

    ctk.CTkButton(btns, text="Cancel", width=90, command=win.destroy).pack(
        side="right", padx=4
    )
    ctk.CTkButton(btns, text="Apply", width=100, command=_apply).pack(
        side="right", padx=4
    )
    return win


def open_import_align_dialog(
    parent: Any,
    output_dir: Path,
    on_aligned_session: Callable[[Path, str], None],
) -> Any:
    """Open a modal dialog to import a multi-vendor EM stack and run markerless alignment."""
    import tkinter as tk
    from datetime import datetime
    from tkinter import filedialog, messagebox

    import customtkinter as ctk

    win = ctk.CTkToplevel(parent)
    win.title("Import & Align Tilt Series (COM-CL / Phase Correlation)")
    win.geometry("600x410")
    win.transient(parent)
    win.grab_set()

    src_var = tk.StringVar(value="")
    tilts_var = tk.StringVar(value="")
    method_var = tk.StringVar(value="com-cl")
    axis_var = tk.StringVar(value="0.0")
    est_axis_var = tk.BooleanVar(value=False)
    feat_var = tk.StringVar(value="auto")
    status_var = tk.StringVar(
        value="Select an image folder or stack (.tif, .mrc, .dm4, .emd, .ser)"
    )

    frame = ctk.CTkFrame(win, fg_color="transparent")
    frame.pack(fill="both", expand=True, padx=18, pady=14)
    frame.grid_columnconfigure(1, weight=1)

    def _pick_dir() -> None:
        d = filedialog.askdirectory(
            parent=win, title="Select tilt-series image directory"
        )
        if d:
            src_var.set(d)

    def _pick_file() -> None:
        f = filedialog.askopenfilename(
            parent=win,
            title="Select EM tilt stack",
            filetypes=[
                ("EM Stacks", "*.tif *.tiff *.mrc *.st *.dm3 *.dm4 *.emd *.ser"),
                ("All", "*.*"),
            ],
        )
        if f:
            src_var.set(f)

    def _pick_tilts() -> None:
        f = filedialog.askopenfilename(
            parent=win,
            title="Select tilt angle list (.tlt or tilts.txt)",
            filetypes=[("Tilt lists", "*.tlt *.txt *.csv"), ("All", "*.*")],
        )
        if f:
            tilts_var.set(f)

    ctk.CTkLabel(frame, text="Stack source", anchor="w").grid(
        row=0, column=0, padx=(0, 8), pady=6, sticky="w"
    )
    ctk.CTkEntry(frame, textvariable=src_var).grid(row=0, column=1, pady=6, sticky="ew")
    btn_src = ctk.CTkFrame(frame, fg_color="transparent")
    btn_src.grid(row=0, column=2, padx=(6, 0), pady=6)
    ctk.CTkButton(btn_src, text="Folder", width=62, command=_pick_dir).pack(
        side="left", padx=2
    )
    ctk.CTkButton(btn_src, text="File", width=52, command=_pick_file).pack(
        side="left", padx=2
    )

    ctk.CTkLabel(frame, text="Tilts (.tlt/.txt)", anchor="w").grid(
        row=1, column=0, padx=(0, 8), pady=6, sticky="w"
    )
    ctk.CTkEntry(
        frame,
        textvariable=tilts_var,
        placeholder_text="optional if embedded in metadata",
    ).grid(row=1, column=1, pady=6, sticky="ew")
    ctk.CTkButton(frame, text="Browse", width=70, command=_pick_tilts).grid(
        row=1, column=2, padx=(6, 0), pady=6
    )

    ctk.CTkLabel(frame, text="Alignment method", anchor="w").grid(
        row=2, column=0, padx=(0, 8), pady=6, sticky="w"
    )
    ctk.CTkOptionMenu(frame, variable=method_var, values=["com-cl", "pc"]).grid(
        row=2, column=1, pady=6, sticky="ew"
    )

    ctk.CTkLabel(frame, text="Tilt axis (deg)", anchor="w").grid(
        row=3, column=0, padx=(0, 8), pady=6, sticky="w"
    )
    ctk.CTkEntry(frame, textvariable=axis_var).grid(
        row=3, column=1, pady=6, sticky="ew"
    )

    ctk.CTkCheckBox(
        frame, text="Estimate tilt axis via Common-Line", variable=est_axis_var
    ).grid(row=4, column=1, pady=6, sticky="w")
    ctk.CTkLabel(frame, text="Axis feature mode", anchor="w").grid(
        row=5, column=0, padx=(0, 8), pady=6, sticky="w"
    )
    ctk.CTkOptionMenu(
        frame, variable=feat_var, values=["auto", "highpass", "ridge", "intensity"]
    ).grid(row=5, column=1, pady=6, sticky="ew")

    ctk.CTkLabel(frame, textvariable=status_var, anchor="w", wraplength=540).grid(
        row=6, column=0, columnspan=3, pady=(12, 4), sticky="ew"
    )

    def _run_align() -> None:
        src = src_var.get().strip()
        if not src:
            messagebox.showwarning(
                "Missing source", "Select a stack folder or file first.", parent=win
            )
            return
        try:
            from stem3d.core.tilt_alignment import (
                align_stack_com_cl,
                align_stack_phase_correlation,
                estimate_tilt_axis,
                save_aligned_stack_and_session,
            )
            from stem3d.io.stack_import import load_tilt_stack

            status_var.set("Loading stack and running alignment...")
            win.update_idletasks()
            tilts_p = Path(tilts_var.get().strip()) if tilts_var.get().strip() else None
            stack = load_tilt_stack(src, tilts_path=tilts_p)
            axis_deg = float(axis_var.get().strip() or "0.0")
            note_parts = [f"{stack.n_frames} frames ({stack.source_format})"]
            axis_report = None
            if est_axis_var.get():
                axis_report = estimate_tilt_axis(
                    stack.frames, stack.tilt_angles_deg, feature_mode=feat_var.get()
                )
                if axis_report["confidence_status"] == "HIGH_CONFIDENCE":
                    axis_deg = float(axis_report["estimated_tilt_axis_deg"])
                    note_parts.append(f"est axis={axis_deg:.2f}° (HIGH_CONFIDENCE)")
                else:
                    warn_msg = "; ".join(axis_report.get("warnings", []))
                    note_parts.append(
                        f"kept axis={axis_deg:.1f}° ({axis_report['confidence_status']}: {warn_msg})"
                    )
            if method_var.get() == "com-cl":
                alignment = align_stack_com_cl(
                    stack.frames, stack.tilt_angles_deg, tilt_axis_deg=axis_deg
                )
            else:
                alignment = align_stack_phase_correlation(
                    stack.frames, stack.tilt_angles_deg, tilt_axis_deg=axis_deg
                )
            if axis_report is not None:
                alignment.diagnostics["tilt_axis_estimation"] = axis_report
            out_dir = (
                Path(output_dir) / f"aligned_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
            )
            outputs = save_aligned_stack_and_session(
                alignment,
                out_dir,
                frame_names=stack.frame_names,
                nominal_pixel_size_nm=stack.nominal_pixel_size_nm,
            )
            summary = " | ".join(note_parts)
            on_aligned_session(outputs["session_skeleton"], summary)
            win.destroy()
        except Exception as exc:
            messagebox.showerror("Alignment failed", str(exc), parent=win)
            status_var.set(f"Error: {exc}")

    btns = ctk.CTkFrame(win, fg_color="transparent")
    btns.pack(fill="x", padx=18, pady=(0, 14))
    ctk.CTkButton(btns, text="Cancel", width=90, command=win.destroy).pack(
        side="right", padx=4
    )
    ctk.CTkButton(
        btns, text="Run alignment & open Seed Editor", width=230, command=_run_align
    ).pack(side="right", padx=4)
    return win


__all__ = [
    "WorkflowSettings",
    "open_import_align_dialog",
    "open_settings_dialog",
]
