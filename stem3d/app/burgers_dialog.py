"""Interactive multi-beam g·b = 0 Burgers vector & screw/edge workbench.

Separates the pure-Python headless model (:class:`BurgersWorkbenchModel`) from
the CustomTkinter modal window (:func:`open_burgers_dialog`) so visibility-table
editing, live Burgers solving, next-g experimental recommendations, and certified
OVITO/ParaView exports are 100% unit-testable headless.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from stem3d.core.curves.burgers_analysis import (
    apply_burgers_visibility_table,
    format_burgers_report_markdown,
)
from stem3d.io.export_3d import ReconstructedNetwork3D, export_network

VISIBILITY_CYCLE: tuple[str, ...] = ("unmeasured", "invisible", "weak", "visible")

STANDARD_G_PRESETS: dict[str, tuple[tuple[int, ...], ...]] = {
    "bcc": ((1, -1, 0), (1, 0, -1), (1, 1, 0), (0, 0, 2), (2, -1, -1)),
    "fcc": ((1, -1, 1), (0, 0, 2), (1, 1, -1), (2, -2, 0), (2, 0, 0)),
    "hcp": ((0, 0, 0, 2), (1, -1, 0, 0), (1, 0, -1, 0), (1, 0, -1, -1)),
}


def parse_g_vector_text(text: str, lattice: str) -> tuple[int, ...]:
    """Parse a user-entered diffraction vector such as ``'1,-1,0'`` or ``'(1 0 -1 0)'``."""
    tokens = [t for t in re.split(r"[\s,;()\[\]]+", text.strip()) if t]
    expected = 4 if str(lattice).lower() == "hcp" else 3
    if len(tokens) != expected:
        raise ValueError(
            f"{str(lattice).upper()} g-vector requires {expected} integer indices "
            f"(got {text!r})"
        )
    try:
        vals = tuple(int(t) for t in tokens)
    except ValueError as exc:
        raise ValueError(f"g-vector indices must be integers: {text!r}") from exc
    if all(v == 0 for v in vals):
        raise ValueError("g-vector cannot be the zero vector")
    if expected == 4 and (vals[0] + vals[1] + vals[2]) != 0:
        raise ValueError(
            f"HCP 4-index (h k i l) must satisfy h + k + i = 0; got {vals}"
        )
    return vals


def format_g_label(g: Sequence[int]) -> str:
    return "(" + " ".join(str(int(v)) for v in g) + ")"


class BurgersWorkbenchModel:
    """Headless state & solver backing the GUI multi-beam Burgers workbench."""

    def __init__(
        self,
        network: ReconstructedNetwork3D,
        *,
        lattice: str = "bcc",
        c_over_a: float = 1.587,
        lattice_constant: float = 1.0,
        include_partials: bool = False,
        g_vectors: Sequence[Sequence[int]] | None = None,
    ) -> None:
        self.network = network
        self.lattice = str(lattice).lower()
        if self.lattice not in STANDARD_G_PRESETS:
            raise ValueError(
                f"lattice must be one of bcc, fcc, hcp; got {self.lattice!r}"
            )
        self.c_over_a = float(c_over_a)
        self.lattice_constant = float(lattice_constant)
        self.include_partials = bool(include_partials)
        self.g_vectors: list[tuple[int, ...]] = (
            [tuple(int(v) for v in g) for g in g_vectors]
            if g_vectors is not None
            else list(STANDARD_G_PRESETS[self.lattice])
        )
        self.edge_ids: list[str] = [c.edge_id for c in network.curves]
        # edge_id -> {g_tuple: "unmeasured"|"invisible"|"weak"|"visible"}
        self.visibility: dict[str, dict[tuple[int, ...], str]] = {
            eid: {} for eid in self.edge_ids
        }

    def set_lattice(self, lattice: str, *, reset_g_presets: bool = True) -> None:
        lat = str(lattice).lower()
        if lat not in STANDARD_G_PRESETS:
            raise ValueError(f"unsupported lattice: {lat!r}")
        if lat == self.lattice:
            return
        self.lattice = lat
        if reset_g_presets:
            self.g_vectors = list(STANDARD_G_PRESETS[lat])
            self.visibility = {eid: {} for eid in self.edge_ids}

    def add_g_vector(self, g_input: str | Sequence[int]) -> tuple[int, ...]:
        g = (
            parse_g_vector_text(g_input, self.lattice)
            if isinstance(g_input, str)
            else tuple(int(v) for v in g_input)
        )
        expected = 4 if self.lattice == "hcp" else 3
        if len(g) != expected:
            raise ValueError(
                f"{self.lattice.upper()} requires {expected} indices, got {g}"
            )
        if g not in self.g_vectors:
            self.g_vectors.append(g)
        return g

    def remove_g_vector(self, g: Sequence[int]) -> bool:
        gt = tuple(int(v) for v in g)
        if gt not in self.g_vectors:
            return False
        self.g_vectors.remove(gt)
        for by_g in self.visibility.values():
            by_g.pop(gt, None)
        return True

    def get_visibility(self, edge_id: str, g: Sequence[int]) -> str:
        return self.visibility.get(str(edge_id), {}).get(
            tuple(int(v) for v in g), "unmeasured"
        )

    def set_visibility(self, edge_id: str, g: Sequence[int], state: str) -> None:
        st = str(state).lower()
        if st not in VISIBILITY_CYCLE:
            raise ValueError(
                f"visibility must be one of {VISIBILITY_CYCLE}, got {st!r}"
            )
        eid = str(edge_id)
        gt = tuple(int(v) for v in g)
        if gt not in self.g_vectors:
            self.g_vectors.append(gt)
        row = self.visibility.setdefault(eid, {})
        if st == "unmeasured":
            row.pop(gt, None)
        else:
            row[gt] = st

    def cycle_visibility(self, edge_id: str, g: Sequence[int]) -> str:
        cur = self.get_visibility(edge_id, g)
        nxt = VISIBILITY_CYCLE[
            (VISIBILITY_CYCLE.index(cur) + 1) % len(VISIBILITY_CYCLE)
        ]
        self.set_visibility(edge_id, g, nxt)
        return nxt

    def to_visibility_table(self) -> dict[str, list[dict[str, Any]]]:
        """Export the GUI matrix into the CLI-compatible ``visibility_table.json`` schema."""
        table: dict[str, list[dict[str, Any]]] = {}
        for eid in self.edge_ids:
            entries: list[dict[str, Any]] = []
            for g in self.g_vectors:
                st = self.get_visibility(eid, g)
                if st != "unmeasured":
                    entries.append({"g": list(g), "visibility": st})
            if entries:
                table[eid] = entries
        return table

    def load_visibility_table(self, table: dict[str, list[dict[str, Any]]]) -> None:
        """Populate the matrix from a CLI-compatible ``visibility_table.json`` dictionary."""
        self.visibility = {eid: {} for eid in self.edge_ids}
        for eid, rows in table.items():
            if not isinstance(rows, list):
                continue
            for item in rows:
                g = tuple(int(v) for v in item["g"])
                vis = str(item["visibility"]).lower()
                if g not in self.g_vectors:
                    self.g_vectors.append(g)
                if eid in self.visibility and vis in VISIBILITY_CYCLE:
                    self.visibility[eid][g] = vis

    def solve(self) -> tuple[ReconstructedNetwork3D, dict[str, Any], str]:
        """Solve multi-beam ``g·b = 0`` invisibility and 3-D screw/edge character."""
        updated, report = apply_burgers_visibility_table(
            self.network,
            self.to_visibility_table(),
            self.lattice,
            c_over_a=self.c_over_a,
            include_partials=self.include_partials,
        )
        return updated, report, format_burgers_report_markdown(report)

    def auto_score_from_images(
        self,
        g_images: Sequence[tuple[Sequence[int], Any]],
        *,
        ref_image: Any = None,
        polarity: str = "dark",
        register: bool = True,
        invisible_snr: float = 1.6,
        visible_snr: float = 3.5,
    ) -> dict[str, Any]:
        """Auto-register multi-beam ``g`` micrographs and populate the visibility matrix."""
        from stem3d.core.curves.multibeam_visibility import (
            auto_score_multibeam_visibility,
        )

        vis_table, diag = auto_score_multibeam_visibility(
            self.network,
            g_images,
            ref_image=ref_image,
            polarity=polarity,
            register=register,
            invisible_snr=invisible_snr,
            visible_snr=visible_snr,
        )
        self.load_visibility_table(vis_table)
        return diag

    def export_certified(
        self,
        output_dir: str | Path,
        *,
        formats: Sequence[str] = ("vtp", "ca", "opendis"),
    ) -> dict[str, Any]:
        """Solve and write visibility table, reports, and certified OVITO/ParaView files."""
        out = Path(output_dir).resolve()
        out.mkdir(parents=True, exist_ok=True)
        updated, report, md = self.solve()
        vis_path = out / "visibility_table.json"
        vis_path.write_text(
            json.dumps(self.to_visibility_table(), indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        rep_json = out / "burgers_report.json"
        rep_json.write_text(
            json.dumps(report, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        rep_md = out / "burgers_report.md"
        rep_md.write_text(md, encoding="utf-8")
        exp_paths = (
            export_network(
                updated,
                out / "exports_certified",
                formats=formats,
                lattice=self.lattice.upper(),
                lattice_constant=self.lattice_constant,
            )
            if formats
            else {}
        )
        return {
            "network": updated,
            "report": report,
            "markdown": md,
            "visibility_table_path": vis_path,
            "report_json_path": rep_json,
            "report_md_path": rep_md,
            "exported_files": exp_paths,
        }


def open_burgers_dialog(
    parent: Any,
    network: ReconstructedNetwork3D,
    *,
    lattice: str | None = None,
    c_over_a: float = 1.587,
    lattice_constant: float = 1.0,
    default_output_dir: Path | None = None,
    on_certified: Callable[[ReconstructedNetwork3D, dict[str, Any]], None]
    | None = None,
) -> Any:
    """Open the interactive multi-beam ``g·b = 0`` Burgers analysis workbench dialog."""
    import tkinter as tk
    from tkinter import filedialog, messagebox

    import customtkinter as ctk

    from stem3d.app.theme import COLORS, RADIUS

    model = BurgersWorkbenchModel(
        network,
        lattice=(lattice or "bcc").lower(),
        c_over_a=c_over_a,
        lattice_constant=lattice_constant,
    )

    win = ctk.CTkToplevel(parent)
    win.configure(fg_color=COLORS["canvas"])
    win.title("STEM3D Multi-Beam g·b = 0 Burgers Vector & Character Workbench")
    win.geometry("980x700")
    win.minsize(820, 560)
    win.transient(parent)

    lat_var = tk.StringVar(value=model.lattice)
    ca_var = tk.StringVar(value=str(model.c_over_a))
    a_var = tk.StringVar(value=str(model.lattice_constant))
    partials_var = tk.BooleanVar(value=model.include_partials)
    new_g_var = tk.StringVar(value="")
    status_var = tk.StringVar(
        value="Click cells to cycle visibility: — (unmeasured) → INV (g·b=0) → WEAK → VIS"
    )

    win.grid_columnconfigure(0, weight=1)
    win.grid_rowconfigure(2, weight=1)
    win.grid_rowconfigure(3, weight=1)

    # Top controls
    bar = ctk.CTkFrame(
        win,
        fg_color=COLORS["surface"],
        corner_radius=RADIUS,
        border_width=1,
        border_color=COLORS["border"],
    )
    bar.grid(row=0, column=0, padx=14, pady=(12, 6), sticky="ew")
    ctk.CTkLabel(bar, text="Lattice:").pack(side="left", padx=(0, 4))
    ctk.CTkOptionMenu(
        bar,
        variable=lat_var,
        values=["bcc", "fcc", "hcp"],
        width=82,
        command=lambda v: _on_lattice_change(v),
    ).pack(side="left", padx=4)
    ctk.CTkLabel(bar, text="a (nm):").pack(side="left", padx=(8, 3))
    ctk.CTkEntry(bar, textvariable=a_var, width=64).pack(side="left", padx=2)
    ctk.CTkLabel(bar, text="c/a:").pack(side="left", padx=(8, 3))
    ctk.CTkEntry(bar, textvariable=ca_var, width=60).pack(side="left", padx=2)
    ctk.CTkCheckBox(
        bar,
        text="Include partials",
        variable=partials_var,
        command=lambda: _solve_and_render(),
    ).pack(side="left", padx=(10, 6))

    ctk.CTkLabel(bar, text="Add g:").pack(side="left", padx=(10, 3))
    ctk.CTkEntry(bar, textvariable=new_g_var, width=92, placeholder_text="1,-1,0").pack(
        side="left", padx=2
    )
    ctk.CTkButton(bar, text="+ g", width=44, command=lambda: _add_g()).pack(
        side="left", padx=3
    )

    # Action row
    bar2 = ctk.CTkFrame(win, fg_color="transparent")
    bar2.grid(row=1, column=0, padx=14, pady=4, sticky="ew")
    ctk.CTkButton(
        bar2, text="Import visibility JSON", width=155, command=lambda: _import_json()
    ).pack(side="left", padx=3)
    ctk.CTkButton(
        bar2, text="Export visibility JSON", width=155, command=lambda: _export_json()
    ).pack(side="left", padx=3)
    ctk.CTkButton(
        bar2,
        text="Auto-score g images",
        width=155,
        command=lambda: _auto_score_images(),
    ).pack(side="left", padx=3)
    ctk.CTkButton(
        bar2, text="Solve g·b = 0", width=120, command=lambda: _solve_and_render()
    ).pack(side="left", padx=8)
    ctk.CTkButton(
        bar2,
        text="Apply & Export Certified VTP / OVITO CA",
        width=260,
        command=lambda: _apply_and_export(),
    ).pack(side="right", padx=3)

    # Scrollable visibility matrix
    grid_frame = ctk.CTkScrollableFrame(win, label_text="Two-beam visibility matrix")
    grid_frame.grid(row=2, column=0, padx=14, pady=6, sticky="nsew")

    # Live report box
    report_box = ctk.CTkTextbox(win, font=("Courier", 12))
    report_box.grid(row=3, column=0, padx=14, pady=(4, 6), sticky="nsew")

    ctk.CTkLabel(win, textvariable=status_var, anchor="w").grid(
        row=4, column=0, padx=14, pady=(0, 10), sticky="ew"
    )

    _STATE_STYLES: dict[str, tuple[str, str]] = {
        "unmeasured": ("—", "#4b5563"),
        "invisible": ("INV (g·b=0)", "#2563eb"),
        "weak": ("WEAK", "#d97706"),
        "visible": ("VIS", "#16a34a"),
    }

    def _sync_numeric_params() -> None:
        try:
            model.c_over_a = float(ca_var.get().strip() or "1.587")
            model.lattice_constant = float(a_var.get().strip() or "1.0")
        except ValueError:
            pass
        model.include_partials = bool(partials_var.get())

    def _rebuild_grid() -> None:
        for child in grid_frame.winfo_children():
            child.destroy()
        ctk.CTkLabel(grid_frame, text="Curve", font=("", 12, "bold")).grid(
            row=0, column=0, padx=8, pady=4, sticky="w"
        )
        for col_idx, g in enumerate(model.g_vectors, start=1):
            hdr = ctk.CTkFrame(grid_frame, fg_color="transparent")
            hdr.grid(row=0, column=col_idx, padx=4, pady=4)
            ctk.CTkLabel(hdr, text=format_g_label(g), font=("", 12, "bold")).pack(
                side="left", padx=2
            )
            ctk.CTkButton(
                hdr,
                text="×",
                width=22,
                height=22,
                fg_color="#6b7280",
                command=lambda gv=g: _remove_g(gv),
            ).pack(side="left", padx=2)

        for row_idx, eid in enumerate(model.edge_ids, start=1):
            ctk.CTkLabel(grid_frame, text=eid, anchor="w").grid(
                row=row_idx, column=0, padx=8, pady=3, sticky="w"
            )
            for col_idx, g in enumerate(model.g_vectors, start=1):
                st = model.get_visibility(eid, g)
                label, color = _STATE_STYLES[st]
                btn = ctk.CTkButton(
                    grid_frame,
                    text=label,
                    width=102,
                    height=28,
                    fg_color=color,
                )
                btn.configure(command=lambda e=eid, gv=g, b=btn: _toggle_cell(e, gv, b))
                btn.grid(row=row_idx, column=col_idx, padx=4, pady=3)

    def _toggle_cell(eid: str, g: tuple[int, ...], btn: Any) -> None:
        nxt = model.cycle_visibility(eid, g)
        label, color = _STATE_STYLES[nxt]
        btn.configure(text=label, fg_color=color)
        _solve_and_render()

    def _on_lattice_change(val: str) -> None:
        model.set_lattice(val, reset_g_presets=True)
        _rebuild_grid()
        _solve_and_render()

    def _add_g() -> None:
        try:
            g = model.add_g_vector(new_g_var.get())
        except ValueError as exc:
            messagebox.showerror("Invalid g-vector", str(exc), parent=win)
            return
        new_g_var.set("")
        _rebuild_grid()
        status_var.set(f"Added diffraction vector g = {format_g_label(g)}")

    def _remove_g(g: tuple[int, ...]) -> None:
        if len(model.g_vectors) <= 1:
            return
        model.remove_g_vector(g)
        _rebuild_grid()
        _solve_and_render()

    def _solve_and_render() -> None:
        _sync_numeric_params()
        _, rep, md = model.solve()
        report_box.configure(state="normal")
        report_box.delete("1.0", "end")
        report_box.insert("1.0", md)
        report_box.configure(state="disabled")
        status_var.set(
            f"Solved ({model.lattice.upper()}): "
            f"{rep['n_certified_unique']} certified unique, "
            f"{rep['n_ambiguous']} ambiguous, "
            f"{rep['n_inconsistent']} inconsistent"
        )

    def _import_json() -> None:
        fn = filedialog.askopenfilename(
            parent=win,
            title="Import visibility_table.json",
            filetypes=[("JSON", "*.json")],
        )
        if not fn:
            return
        try:
            raw = json.loads(Path(fn).read_text(encoding="utf-8"))
            model.load_visibility_table(raw)
        except Exception as exc:
            messagebox.showerror("Import error", str(exc), parent=win)
            return
        _rebuild_grid()
        _solve_and_render()
        status_var.set(f"Loaded visibility table from {Path(fn).name}")

    def _export_json() -> None:
        fn = filedialog.asksaveasfilename(
            parent=win,
            title="Save visibility_table.json",
            defaultextension=".json",
            initialfile="visibility_table.json",
            filetypes=[("JSON", "*.json")],
        )
        if not fn:
            return
        Path(fn).write_text(
            json.dumps(model.to_visibility_table(), indent=2, ensure_ascii=False)
            + "\n",
            encoding="utf-8",
        )
        status_var.set(f"Saved visibility table to {fn}")

    def _auto_score_images() -> None:
        from tkinter import simpledialog

        ref_fn = filedialog.askopenfilename(
            parent=win,
            title="Select reference STEM image (or Cancel to skip registration)",
            filetypes=[("Images", "*.tif *.tiff *.png *.jpg"), ("All", "*.*")],
        )
        g_imgs: list[tuple[tuple[int, ...], Path]] = []
        for g in model.g_vectors:
            img_fn = filedialog.askopenfilename(
                parent=win,
                title=f"Select two-beam micrograph for g = {format_g_label(g)} (Cancel to skip)",
                filetypes=[("Images", "*.tif *.tiff *.png *.jpg"), ("All", "*.*")],
            )
            if img_fn:
                g_imgs.append((g, Path(img_fn)))
        if not g_imgs:
            return
        pol = (
            simpledialog.askstring(
                "Dislocation contrast polarity",
                "Line contrast polarity ('dark' for BF-STEM, 'bright' for DF/WBDF):",
                initialvalue="dark",
                parent=win,
            )
            or "dark"
        )
        try:
            diag = model.auto_score_from_images(
                g_imgs,
                ref_image=Path(ref_fn) if ref_fn else None,
                polarity=pol.strip().lower(),
                register=bool(ref_fn),
            )
        except Exception as exc:
            messagebox.showerror("Auto-scoring failed", str(exc), parent=win)
            return
        _rebuild_grid()
        _solve_and_render()
        status_var.set(
            f"Auto-scored {len(g_imgs)} g-micrograph(s) ({diag['guardrail']}); please review matrix cells."
        )

    def _apply_and_export() -> None:
        _sync_numeric_params()
        folder = filedialog.askdirectory(
            parent=win,
            title="Select directory for certified Burgers report & 3-D exports",
            initialdir=str(default_output_dir) if default_output_dir else None,
        )
        if not folder:
            return
        try:
            res = model.export_certified(folder)
        except Exception as exc:
            messagebox.showerror("Export failed", str(exc), parent=win)
            return
        if on_certified is not None:
            on_certified(res["network"], res["report"])
        status_var.set(f"Exported certified Burgers report & VTP/OVITO CA -> {folder}")
        messagebox.showinfo(
            "Certified Burgers Export Complete",
            f"Saved report and certified 3-D files to:\n{folder}\n\n"
            f"Certified unique: {res['report']['n_certified_unique']} / {len(model.edge_ids)}\n"
            "You can now select Color='character' in the main workstation for screw/edge 3-D visualization.",
            parent=win,
        )

    _rebuild_grid()
    _solve_and_render()
    return win


__all__ = [
    "BurgersWorkbenchModel",
    "STANDARD_G_PRESETS",
    "VISIBILITY_CYCLE",
    "format_g_label",
    "open_burgers_dialog",
    "parse_g_vector_text",
]
