"""Mo workflow window with native images, conditional curves and layered states."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tkinter as tk
import webbrowser
from pathlib import Path
from tkinter import filedialog, messagebox, ttk
from typing import Any

import customtkinter as ctk
import numpy as np
from matplotlib import cm, colormaps
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.colors import Normalize
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from mpl_toolkits.mplot3d.art3d import Line3DCollection

from stem3d.app.controller import WorkstationController
from stem3d.app.i18n import (
    format_user_error,
    format_user_error_text,
    normalize_language,
    tr,
)
from stem3d.app.mo_workflow import MoWorkflowConfig, prepare_mo_demo
from stem3d.app.project_dialogs import (
    WorkflowSettings,
    open_import_align_dialog,
    open_settings_dialog,
)
from stem3d.app.tasks import BackgroundTaskRunner, TaskCancelled
from stem3d.app.theme import (
    COLORS,
    RADIUS,
    STATUS_BADGE_COLORS,
    style_dark_2d_axes,
    style_dark_3d_axes,
    style_dark_figure,
)
from stem3d.app.viewer_3d import VALID_COLOR_BY
from stem3d.app.widgets import Tooltip, keyboard_control, secondary_button
from stem3d.app.workspace_config import (
    load_workspace_config,
    save_workspace_config,
    settings_from_dict,
    settings_to_dict,
)
from stem3d.core.curves.continuous_curve_graph import evaluate_edge, project_points
from stem3d.io.export_3d import _pointwise_frenet
from stem3d.io.images import read_display_image
from stem3d.io.session import load_graph_session
from stem3d.workflows.general_workflow import (
    GENERAL_WORKFLOW_SCHEMA,
    GeneralWorkflowConfig,
    load_any_workflow,
)

PALETTE = ["#287fc0", "#cc7933", "#349b70", "#c85b8f", "#8b68bf", "#239c9c", "#cbb343"]
OBJECT_COLORS = dict(
    zip(("C01", "C02", "C03_lower", "C03_upper", "C04", "C05_right", "C06"), PALETTE)
)
LAYER_NAMES = (
    "image_support",
    "association",
    "visibility",
    "identifiability",
    "topology",
    "geometry",
)
STATE_NAMES = {
    "PASS": "Pass",
    "PARTIAL": "Partial",
    "NOT_ASSESSED": "Not assessed",
    "UNKNOWN": "Unknown",
    "UNSTABLE": "Unstable",
    "AMBIGUOUS": "Ambiguous",
    "INSUFFICIENT_EVIDENCE": "Insufficient evidence",
    "NUMERICAL_FAILURE": "Numerical failure",
}


def _runs(points, mask):
    points, mask = np.asarray(points), np.asarray(mask, bool)
    changes = np.flatnonzero(np.diff(np.r_[False, mask, False]))
    return [points[a:b] for a, b in zip(changes[::2], changes[1::2]) if b - a >= 2]


def open_folder(path):
    """Show a folder in Finder, File Explorer or the desktop's file manager."""
    if sys.platform == "win32":
        os.startfile(path)
    elif sys.platform == "darwin":
        subprocess.Popen(["open", str(path)])
    else:
        subprocess.Popen(["xdg-open", str(path)])


class MoWorkflowWindow(ctk.CTkToplevel):
    def __init__(self, master, output_dir):
        super().__init__(master)
        self.configure(fg_color=COLORS["canvas"])
        self.workspace_config = load_workspace_config()
        self.lang = normalize_language(self.workspace_config.language)
        self.title(tr("app_title", self.lang))
        self.geometry(
            f"{min(1320, self.winfo_screenwidth() - 60)}x{min(880, self.winfo_screenheight() - 90)}"
        )
        self.minsize(1040, 700)
        self.output_dir = Path(output_dir)
        self.session_path = None
        self._is_mo_protocol = False
        self.settings = settings_from_dict(
            self.workspace_config.last_settings, WorkflowSettings
        )
        self._certified_network = None
        self._last_burgers_report = None
        self.result = None
        self.result_payloads = {}
        self.input_session = None
        self.view_records = {}
        self._image_directory = None
        self._image_cache = {}
        self._support_cache = {}
        self._framed_object = None
        self._reset_camera = False
        self._last_output_dir = None
        self._inline_cbar = None
        self.controller = WorkstationController()
        self.runner = BackgroundTaskRunner(lambda callback: self.after(0, callback))
        self.object_var = tk.StringVar(value="All objects")
        self.view_var = tk.StringVar(value="0")
        initial_color = (
            self.workspace_config.last_color_by
            if self.workspace_config.last_color_by in VALID_COLOR_BY
            else "edge_id"
        )
        self.color_by_var = tk.StringVar(value=initial_color)
        self.open_menu_var = tk.StringVar(value=tr("menu_open", self.lang))
        self.export_menu_var = tk.StringVar(value=tr("menu_export", self.lang))
        self._open_action_map: dict[str, tuple[str, Any]] = {}
        self._export_action_map: dict[str, str] = {}
        self.show_unknown = tk.BooleanVar(value=True)
        self.show_sources = tk.BooleanVar(value=True)
        self.show_projection = tk.BooleanVar(value=True)
        self.status_var = tk.StringVar(value=tr("status_welcome", self.lang))
        self.grid_columnconfigure(0, weight=1)
        self.grid_rowconfigure(3, weight=1)
        self.protocol("WM_DELETE_WINDOW", self.close)

        # Row 0: Grouped, non-overflowing top workstation bar (3 semantic clusters)
        toolbar = ctk.CTkFrame(
            self,
            fg_color=COLORS["surface"],
            corner_radius=RADIUS,
            border_width=1,
            border_color=COLORS["border"],
        )
        toolbar.grid(row=0, column=0, padx=14, pady=(12, 4), sticky="ew")
        toolbar.grid_columnconfigure(5, weight=1)

        # Brand badge
        ctk.CTkLabel(
            toolbar,
            text="STEM3D",
            font=ctk.CTkFont(size=14, weight="bold"),
            text_color=COLORS["accent"],
        ).grid(row=0, column=0, padx=(12, 10), pady=8)

        # Cluster 1: Data & Settings
        self.import_align_button = secondary_button(
            toolbar,
            text=tr("btn_import_align", self.lang),
            command=self.open_import_align,
            width=110,
        )
        self.import_align_button.grid(row=0, column=1, padx=4, pady=7)
        self.open_menu = ctk.CTkOptionMenu(
            toolbar,
            variable=self.open_menu_var,
            values=[tr("menu_open", self.lang)],
            width=102,
            fg_color=COLORS["surface_alt"],
            button_color=COLORS["surface_elevated"],
            button_hover_color=COLORS["border"],
            text_color=COLORS["text"],
            command=self._handle_open_menu,
        )
        self.open_menu.grid(row=0, column=2, padx=4, pady=7)
        self.settings_button = secondary_button(
            toolbar,
            text=tr("btn_settings", self.lang),
            command=self.open_settings,
            width=84,
        )
        self.settings_button.grid(row=0, column=3, padx=(4, 10), pady=7)

        # Subtle vertical divider
        ctk.CTkFrame(toolbar, width=1, height=22, fg_color=COLORS["border"]).grid(
            row=0, column=4, padx=4, pady=7
        )

        # Cluster 2: Authoring & Physics Analysis
        mid_group = ctk.CTkFrame(toolbar, fg_color="transparent")
        mid_group.grid(row=0, column=5, padx=6, pady=7, sticky="w")
        self.seed_editor_button = secondary_button(
            mid_group,
            text=tr("btn_seed_editor", self.lang),
            command=self.open_seed_editor,
            width=100,
        )
        self.seed_editor_button.pack(side="left", padx=3)
        self.burgers_button = secondary_button(
            mid_group,
            text=tr("btn_burgers", self.lang),
            state="disabled",
            command=self.open_burgers_workbench,
            width=116,
        )
        self.burgers_button.pack(side="left", padx=3)
        self.topo_lovo_button = secondary_button(
            mid_group,
            text=tr("btn_topo_lovo", self.lang),
            state="disabled",
            command=self.run_topology_lovo_dialog,
            width=116,
        )
        self.topo_lovo_button.pack(side="left", padx=3)

        # Cluster 3: Export
        self.export_menu = ctk.CTkOptionMenu(
            toolbar,
            variable=self.export_menu_var,
            values=[tr("menu_export", self.lang)],
            width=106,
            fg_color=COLORS["primary"],
            button_color=COLORS["primary_hover"],
            button_hover_color=COLORS["accent"],
            text_color=COLORS["text"],
            command=self._handle_export_menu,
        )
        self.export_menu.grid(row=0, column=6, padx=(4, 10), pady=7)

        self._refresh_open_menu()
        self._refresh_export_menu()

        self.session_label = ctk.CTkLabel(
            self,
            text="",
            anchor="w",
            text_color=COLORS["muted"],
            font=ctk.CTkFont(size=12),
            wraplength=1100,
        )
        self.session_label.grid(row=1, column=0, padx=18, pady=(2, 2), sticky="ew")

        # Row 2: Elevated view & 3-D visualization strip
        controls = ctk.CTkFrame(
            self,
            fg_color=COLORS["surface"],
            corner_radius=RADIUS,
            border_width=1,
            border_color=COLORS["border"],
        )
        controls.grid(row=2, column=0, padx=14, pady=(2, 6), sticky="ew")
        self.lbl_object = ctk.CTkLabel(
            controls, text=tr("lbl_object", self.lang), text_color=COLORS["muted"]
        )
        self.lbl_object.pack(side="left", padx=(10, 4), pady=6)
        opt_style = {
            "fg_color": COLORS["surface_alt"],
            "button_color": COLORS["surface_elevated"],
            "button_hover_color": COLORS["border"],
            "text_color": COLORS["text"],
        }
        self.object_menu = ctk.CTkOptionMenu(
            controls,
            variable=self.object_var,
            values=["All objects"],
            width=128,
            command=lambda _: self.draw(),
            **opt_style,
        )
        self.object_menu.pack(side="left", padx=4, pady=6)
        self.lbl_view = ctk.CTkLabel(
            controls, text=tr("lbl_view", self.lang), text_color=COLORS["muted"]
        )
        self.lbl_view.pack(side="left", padx=(10, 4), pady=6)
        self.prev_button = secondary_button(
            controls, text="←", width=32, command=lambda: self.change_view(-1)
        )
        self.prev_button.pack(side="left", padx=2, pady=6)
        Tooltip(self.prev_button, "Previous view")
        self.view_menu = ctk.CTkOptionMenu(
            controls,
            variable=self.view_var,
            values=["0"],
            command=lambda _: self.draw(),
            width=158,
            **opt_style,
        )
        self.view_menu.pack(side="left", padx=3, pady=6)
        self.next_button = secondary_button(
            controls, text="→", width=32, command=lambda: self.change_view(1)
        )
        self.next_button.pack(side="left", padx=2, pady=6)
        Tooltip(self.next_button, "Next view")
        self.reset_button = secondary_button(
            controls, text="↺", width=32, command=self.reset_camera
        )
        self.reset_button.pack(side="right", padx=(3, 10), pady=6)
        Tooltip(self.reset_button, "Reset 3D camera")
        self.view3d_button = secondary_button(
            controls,
            text=tr("btn_pyvista", self.lang),
            state="disabled",
            command=self.open_pyvista_3d,
            width=92,
        )
        self.view3d_button.pack(side="right", padx=3, pady=6)
        self.color_by_menu = ctk.CTkOptionMenu(
            controls,
            variable=self.color_by_var,
            values=list(VALID_COLOR_BY),
            width=102,
            command=self._on_color_by_change,
            **opt_style,
        )
        self.color_by_menu.pack(side="right", padx=3, pady=6)
        self.lbl_color = ctk.CTkLabel(
            controls, text=tr("lbl_color", self.lang), text_color=COLORS["muted"]
        )
        self.lbl_color.pack(side="right", padx=(6, 2), pady=6)
        self.layer_controls = []
        for key, variable in (
            ("chk_sources", self.show_sources),
            ("chk_reproj", self.show_projection),
            ("chk_unresolved", self.show_unknown),
        ):
            widget = ctk.CTkCheckBox(
                controls,
                text=tr(key, self.lang),
                variable=variable,
                command=self.draw,
                width=78,
            )
            widget.pack(side="left", padx=7, pady=6)
            self.layer_controls.append((key, widget))
            keyboard_control(widget, widget.toggle)

        self.tabs = ctk.CTkTabview(
            self,
            fg_color=COLORS["surface"],
            segmented_button_fg_color=COLORS["surface_alt"],
            segmented_button_selected_color=COLORS["primary"],
            segmented_button_selected_hover_color=COLORS["primary_hover"],
        )
        self.tabs.grid(row=3, column=0, padx=14, sticky="nsew")
        geometry = self.tabs.add("Images and 3D")
        states = self.tabs.add("Layered status")
        metrics_tab = self.tabs.add("Network metrics")
        log = self.tabs.add("Run log")
        self.figure = Figure(figsize=(11.2, 5.2), dpi=100, layout="constrained")
        self.figure.set_constrained_layout_pads(
            w_pad=0.14, h_pad=0.06, wspace=0.06, hspace=0.04
        )
        style_dark_figure(self.figure)
        self.ax_image = self.figure.add_subplot(121)
        self.ax_3d = self.figure.add_subplot(122, projection="3d")
        self.canvas = FigureCanvasTkAgg(self.figure, master=geometry)
        self.canvas.get_tk_widget().configure(
            bg=COLORS["surface"], highlightthickness=0
        )
        self.canvas.get_tk_widget().pack(fill="both", expand=True, padx=4, pady=4)
        self._draw_welcome_canvas()

        # Cohesive dark scientific table styling for Layered status
        style = ttk.Style(self)
        try:
            style.theme_use("clam")
        except tk.TclError:
            pass
        style.layout("Mo.Treeview", [("Mo.Treeview.treearea", {"sticky": "nswe"})])
        style.configure(
            "Mo.Treeview",
            rowheight=32,
            font=("Helvetica", 12),
            background=COLORS["surface"],
            foreground=COLORS["text"],
            fieldbackground=COLORS["surface"],
            borderwidth=0,
            bordercolor=COLORS["border"],
            lightcolor=COLORS["surface"],
            darkcolor=COLORS["surface"],
            relief="flat",
        )
        style.configure(
            "Mo.Treeview.Heading",
            font=("Helvetica", 12, "bold"),
            background=COLORS["surface_alt"],
            foreground=COLORS["text"],
            borderwidth=0,
            relief="flat",
            padding=(6, 6),
        )
        style.map(
            "Mo.Treeview",
            background=[("selected", COLORS["primary"])],
            foreground=[("selected", "#FFFFFF")],
        )
        table_card = ctk.CTkFrame(
            states,
            fg_color=COLORS["surface"],
            corner_radius=RADIUS,
            border_width=1,
            border_color=COLORS["border"],
        )
        table_card.pack(fill="x", padx=10, pady=(10, 6))
        self.table = ttk.Treeview(
            table_card,
            style="Mo.Treeview",
            columns=("object", *LAYER_NAMES),
            show="headings",
            height=8,
            selectmode="browse",
        )
        for state_key, bg_hex in STATUS_BADGE_COLORS.items():
            self.table.tag_configure(
                f"state_{state_key}", background=bg_hex, foreground=COLORS["text"]
            )
        self.table.tag_configure(
            "stripe_odd", background=COLORS["surface_alt"], foreground=COLORS["text"]
        )
        for column, label in zip(
            ("object", *LAYER_NAMES),
            (
                "Object",
                "Image support",
                "Association",
                "Visibility",
                "Identifiability",
                "Topology",
                "Geometry",
            ),
        ):
            self.table.heading(column, text=label)
            self.table.column(
                column, width=130 if column != "object" else 150, stretch=True
            )
        self.table.pack(fill="x", padx=2, pady=2)
        self.table.bind("<<TreeviewSelect>>", self.select_state_object)
        text_style = {
            "fg_color": COLORS["canvas"],
            "border_width": 1,
            "border_color": COLORS["border"],
            "text_color": COLORS["text"],
        }
        self.qualification = ctk.CTkTextbox(
            states, height=250, wrap="word", **text_style
        )
        self.qualification.pack(fill="both", expand=True, padx=10, pady=(4, 10))
        self.metrics_text = ctk.CTkTextbox(metrics_tab, wrap="word", **text_style)
        self.metrics_text.pack(fill="both", expand=True, padx=10, pady=10)
        self.log = ctk.CTkTextbox(log, wrap="word", **text_style)
        self.log.pack(fill="both", expand=True, padx=6, pady=6)
        self.progress = ctk.CTkProgressBar(self, progress_color=COLORS["primary"])
        self.progress.grid(row=4, column=0, padx=18, pady=(12, 4), sticky="ew")
        self.progress.set(0)
        footer = ctk.CTkFrame(self, fg_color="transparent")
        footer.grid(row=5, column=0, padx=18, pady=(4, 14), sticky="ew")
        footer.grid_columnconfigure(0, weight=1)
        self.status_label = ctk.CTkLabel(
            footer,
            textvariable=self.status_var,
            anchor="w",
            justify="left",
            wraplength=650,
        )
        self.status_label.grid(row=0, column=0, sticky="ew", padx=(0, 12))
        self.output_button = secondary_button(
            footer,
            text=tr("btn_output_dir", self.lang),
            command=self.open_output,
            width=120,
            state="disabled",
        )
        self.output_button.grid(row=0, column=1, padx=4)
        self.cancel_button = secondary_button(
            footer,
            text=tr("btn_cancel", self.lang),
            state="disabled",
            command=self.cancel,
            width=80,
        )
        self.cancel_button.grid(row=0, column=2, padx=4)
        self.run_button = ctk.CTkButton(
            footer,
            text=tr("btn_run", self.lang),
            command=self.run_workflow,
            width=150,
            fg_color=COLORS["primary"],
            hover_color=COLORS["primary_hover"],
        )
        self.run_button.grid(row=0, column=3, padx=4)
        keyboard_control(self.run_button, self.run_button.invoke)
        self.bind("<Configure>", self.resize_labels, add="+")
        self.bind("<Left>", lambda _: self.change_view(-1))
        self.bind("<Right>", lambda _: self.change_view(1))
        self._write_text(self.log, "")
        self._write_text(self.qualification, "")
        self._write_text(
            self.metrics_text,
            "Run or open a workflow result to compute 3-D network metrics.",
        )
        self.sync_controls()

    def resize_labels(self, event):
        if event.widget is self:
            self.session_label.configure(wraplength=max(300, event.width - 48))
            self.status_label.configure(wraplength=max(250, event.width - 420))

    @staticmethod
    def _write_text(widget, text, append=False):
        widget.configure(state="normal")
        if not append:
            widget.delete("1.0", "end")
        widget.insert("end", text)
        widget.configure(state="disabled")

    def sync_controls(self, busy=False):
        for widget in (
            self.import_align_button,
            self.open_menu,
            self.settings_button,
            self.export_menu,
            self.seed_editor_button,
        ):
            widget.configure(state="disabled" if busy else "normal")
        self.run_button.configure(
            state="normal" if self.session_path and not busy else "disabled",
            text="Running..." if busy else tr("btn_run", self.lang),
        )
        self.cancel_button.configure(state="normal" if busy else "disabled")
        has_3d = bool(self.result and self.result.available_components and not busy)
        self.view3d_button.configure(state="normal" if has_3d else "disabled")
        self.burgers_button.configure(state="normal" if has_3d else "disabled")
        self.color_by_menu.configure(state="normal" if has_3d else "disabled")
        self.topo_lovo_button.configure(
            state="normal" if self.session_path and not busy else "disabled"
        )
        self.output_button.configure(
            state="normal" if self._last_output_dir and not busy else "disabled"
        )
        for widget in (self.object_menu, self.view_menu):
            widget.configure(
                state="normal" if self.input_session and not busy else "disabled"
            )
        for widget in (*(w for _, w in self.layer_controls), self.reset_button):
            widget.configure(state="normal" if self.result and not busy else "disabled")
        labels = list(self.view_records)
        index = (
            labels.index(self.view_var.get()) if self.view_var.get() in labels else 0
        )
        self.prev_button.configure(
            state="normal" if labels and index > 0 and not busy else "disabled"
        )
        self.next_button.configure(
            state="normal"
            if labels and index < len(labels) - 1 and not busy
            else "disabled"
        )

    def change_view(self, direction):
        if not self.view_records or self.runner.busy:
            return
        labels = list(self.view_records)
        index = labels.index(self.view_var.get())
        self.view_var.set(labels[max(0, min(len(labels) - 1, index + direction))])
        self.draw()

    def reset_camera(self):
        self._reset_camera = True
        self.draw()

    def select_state_object(self, _event=None):
        selected = self.table.selection()
        if selected:
            eid = self.table.item(selected[0], "values")[0]
            if eid in self.result_payloads:
                self.object_var.set(eid)
                self.tabs.set("Images and 3D")
                self.draw()

    def configure_context(self, loaded, directory, object_ids):
        self.input_session = loaded
        self._image_directory = Path(directory)
        self._image_cache.clear()
        self._framed_object = None
        self.view_records = {
            f"{Path(v['img']).name} / {v['tilt_deg']:g}°": v
            for v in loaded["raw"]["views"]
        }
        self.view_menu.configure(values=list(self.view_records))
        self.view_var.set(list(self.view_records)[min(3, len(self.view_records) - 1)])
        self.object_menu.configure(values=["All objects", *object_ids])
        self.object_var.set("All objects")

    def choose_session(self):
        if self.runner.busy:
            return
        filename = filedialog.askopenfilename(
            parent=self,
            title="Open version-2 image-route session",
            filetypes=[("JSON", "*.json")],
        )
        if filename:
            self.set_session(filename)

    def set_session(self, filename):
        if self.runner.busy:
            return False
        sess_path = Path(filename)
        is_mo = not MoWorkflowConfig(sess_path, self.output_dir).validate()
        if not is_mo:
            gen_errors = GeneralWorkflowConfig(sess_path, self.output_dir).validate()
            if gen_errors:
                msg = "; ".join(gen_errors)
                self.status_var.set(msg)
                messagebox.showerror("Invalid session", msg, parent=self)
                return False
        try:
            loaded = load_graph_session(str(sess_path))
        except Exception as error:
            self._show_friendly_error(error)
            return False
        self.session_path = sess_path.resolve()
        self._is_mo_protocol = is_mo
        self._certified_network = None
        self._last_burgers_report = None
        self.result = None
        self.workspace_config.record_session(self.session_path)
        self._persist_workspace_config()
        self._refresh_open_menu()
        self._refresh_export_menu()
        self.result_payloads = {}
        self._support_cache.clear()
        self._last_output_dir = None
        self.table.delete(*self.table.get_children())
        self._write_text(self.qualification, "")
        self.progress.set(0)
        n_views = len(loaded["raw"]["views"])
        edge_ids = [e["edge_id"] for e in loaded["raw"]["edges"]]
        self.configure_context(loaded, self.session_path.parent, edge_ids)
        self.session_label.configure(text=str(self.session_path))
        proto_tag = (
            "registered Mo protocol (paper exact or general mode)"
            if is_mo
            else f"general N-view session ({self.settings.route_method}, damped={self.settings.damped})"
        )
        self.status_var.set(
            f"{n_views} views, {len(edge_ids)} declared edges | {proto_tag}"
        )
        self.sync_controls()
        self.draw()
        return True

    def load_demo(self):
        if self.runner.busy:
            return
        try:
            return self.set_session(prepare_mo_demo(self.output_dir / "sessions"))
        except Exception as error:
            self.status_var.set(str(error))
            return False

    def _use_mo_paper_mode(self) -> bool:
        if self.settings.workflow_mode == "mo_paper":
            return True
        if self.settings.workflow_mode == "general":
            return False
        return self._is_mo_protocol

    def run_workflow(self):
        if self.runner.busy:
            return
        if self.session_path is None:
            self.status_var.set("Select a session first")
            return
        use_mo = self._use_mo_paper_mode()
        if use_mo:
            config = MoWorkflowConfig(self.session_path, self.output_dir)
            problems = config.validate()
        else:
            config = self.settings.build_general_config(
                self.session_path, self.output_dir
            )
            problems = config.validate()
        if problems:
            msg = "; ".join(problems)
            self.status_var.set(msg)
            messagebox.showerror("Cannot start workflow", msg, parent=self)
            return
        self.result = None
        self.result_payloads.clear()
        self._support_cache.clear()
        self._last_output_dir = self.output_dir
        self._write_text(self.qualification, "")
        self.table.delete(*self.table.get_children())
        self.progress.set(0)
        self._write_text(self.log, "")
        self.draw()
        self.sync_controls(busy=True)
        try:
            task_fn = (
                (
                    lambda token, progress: self.controller.run_mo(
                        config, token, progress
                    )
                )
                if use_mo
                else (
                    lambda token, progress: self.controller.run_general(
                        config, token, progress
                    )
                )
            )
            self.runner.submit(
                task_fn,
                on_success=self.completed,
                on_error=self.failed,
                on_progress=self.on_progress,
            )
        except Exception as error:
            self.failed(error)

    def on_progress(self, value, message):
        self.progress.set(value)
        self.status_var.set(message)
        self._write_text(self.log, f"{value:.0%}  {message}\n", append=True)
        self.log.see("end")

    def completed(self, result):
        try:
            self.show_result(result)
        except Exception as error:
            self.failed(error)

    def failed(self, error):
        self.sync_controls()
        self.status_var.set(
            "Cancelled; results produced so far are kept"
            if isinstance(error, TaskCancelled)
            else f"Run failed: {error}"
        )
        self._write_text(self.log, str(error) + "\n", append=True)

    def cancel(self):
        if self.runner.cancel():
            self.status_var.set("Stopping the computation; results are kept")

    def close(self):
        if self.runner.busy:
            self.cancel()
            self.after(150, self.close)
        else:
            self.destroy()

    def choose_result(self):
        if self.runner.busy:
            return
        filename = filedialog.askopenfilename(
            parent=self, title="Open workflow_run.json", filetypes=[("JSON", "*.json")]
        )
        if filename:
            try:
                self.show_result(load_any_workflow(Path(filename).parent))
            except Exception as error:
                self.failed(error)

    def show_result(self, result):
        loaded = load_graph_session(
            str(result.output_dir / "01_integration/input_session.json")
        )
        payloads = {
            c["edge_id"]: json.loads(
                Path(c["geometry_source_session"]).read_text(encoding="utf-8")
            )
            for c in result.available_components
        }
        support = {
            c["edge_id"]: json.loads(
                Path(c["supported_geometry_source"]).read_text(encoding="utf-8")
            )["edges"][0]
            for c in result.available_components
            if c.get("supported_geometry_source")
        }
        candidate = Path(
            result.manifest.get(
                "input_session", result.output_dir / "01_integration/input_session.json"
            )
        )
        if not candidate.is_file():
            candidate = result.output_dir / "01_integration/input_session.json"
        is_mo_sess = not MoWorkflowConfig(candidate, self.output_dir).validate()
        is_gen_sess = (
            is_mo_sess
            or not GeneralWorkflowConfig(candidate, self.output_dir).validate()
        )
        self.session_path = candidate if is_gen_sess else None
        self._is_mo_protocol = is_mo_sess
        self._certified_network = None
        self._last_burgers_report = None
        self.result = result
        self.workspace_config.record_run(result.output_dir)
        self._persist_workspace_config()
        self._refresh_open_menu()
        self._refresh_export_menu()
        self.result_payloads = payloads
        self._support_cache = support
        self._last_output_dir = result.output_dir
        self.configure_context(
            loaded, result.output_dir / "01_integration", self.result_payloads
        )
        is_general_run = result.manifest.get("schema") == GENERAL_WORKFLOW_SCHEMA
        stages = result.manifest.get("engineering_result", {})
        self.progress.set(
            1.0
            if is_general_run and result.engineering_passed
            else stages.get("completed_stages", 0)
            / max(1, stages.get("required_stages", 4))
        )
        self.session_label.configure(text=str(result.output_dir))
        self.table.delete(*self.table.get_children())
        if is_general_run:
            lovo_path = result.output_dir / "02_support_and_lovo/lovo_validation.json"
            lovo_edges = (
                json.loads(lovo_path.read_text(encoding="utf-8")).get("per_edge", {})
                if lovo_path.is_file()
                else {}
            )
            for comp in result.manifest.get("geometry_components", []):
                eid = str(comp["edge_id"])
                sup_sum = comp.get("support_summary") or {}
                res_pct = (
                    f"{100.0 * sup_sum['resolved_samples'] / max(1, sup_sum['total_samples']):.0f}%"
                    if sup_sum
                    else "—"
                )
                lovo_rec = lovo_edges.get(eid, {})
                lovo_rmse = lovo_rec.get("mean_heldout_rmse_px")
                fitted = comp.get("status") == "AVAILABLE_CONDITIONAL_GEOMETRY"
                row_tag = "state_PASS" if fitted else "state_NUMERICAL_FAILURE"
                self.table.insert(
                    "",
                    "end",
                    tags=(row_tag,),
                    values=[
                        eid,
                        res_pct,
                        str(
                            result.manifest.get("feedback_diagnostics", {}).get(
                                "status", "—"
                            )
                        ),
                        f"{lovo_rec.get('n_observed_views', '—')} views",
                        f"LOVO {lovo_rmse:.2f} px" if lovo_rmse is not None else "—",
                        "Loop" if comp.get("periodic") else "Open",
                        "Fitted" if fitted else "Failed",
                    ],
                )
            fb = result.manifest.get("feedback_diagnostics", {})
            da = result.manifest.get("damping_audit") or {}
            lovo_sum = result.manifest.get("lovo_summary") or {}
            wf_cfg = result.manifest.get("workflow_config") or {}
            self._write_text(
                self.qualification,
                (
                    f"General N-view reconstruction: {'pass' if result.engineering_passed else 'no curves'}\n"
                    f"Fitted curves: {len(result.available_components)} / {len(result.manifest.get('declared_edge_ids', []))}\n"
                    f"Router: {wf_cfg.get('route_method')} | Proximal damping: {wf_cfg.get('damped')}\n"
                    f"Feedback status: {fb.get('status')} (rounds={fb.get('n_rounds')}, final_shift={fb.get('final_geometry_shift_px')})\n"
                    f"Unbiased MILP margin: {da.get('undamped_final_margin', fb.get('final_normalized_margin'))}\n"
                    f"Mean LOVO held-out RMSE: {lovo_sum.get('mean_heldout_rmse_px')} px\n"
                    f"Units / Lattice: {'nm' if wf_cfg.get('pixel_size_nm') else 'px'} / {wf_cfg.get('lattice') or 'unspecified'}\n"
                ),
            )
            self.status_var.set(
                f"{len(result.available_components)} reconstructed curves | feedback={fb.get('status')} | LOVO={lovo_sum.get('mean_heldout_rmse_px')} px"
            )
        else:
            state_path = result.output_dir / "02_decision/layered_decisions.json"
            states = (
                json.loads(state_path.read_text(encoding="utf-8"))["objects"]
                if state_path.exists()
                else []
            )
            for row_idx, obj in enumerate(states):
                layer_codes = [obj["layers"][key]["state"] for key in LAYER_NAMES]
                if "NUMERICAL_FAILURE" in layer_codes:
                    row_tag = "state_NUMERICAL_FAILURE"
                elif "UNSTABLE" in layer_codes:
                    row_tag = "state_UNSTABLE"
                elif "AMBIGUOUS" in layer_codes:
                    row_tag = "state_AMBIGUOUS"
                elif all(c == "PASS" for c in layer_codes):
                    row_tag = "state_PASS"
                elif "PARTIAL" in layer_codes:
                    row_tag = "state_PARTIAL"
                else:
                    row_tag = "stripe_odd" if row_idx % 2 == 1 else "state_NOT_ASSESSED"
                self.table.insert(
                    "",
                    "end",
                    tags=(row_tag,),
                    values=[
                        obj["edge_id"],
                        *[STATE_NAMES.get(code, code) for code in layer_codes],
                    ],
                )
            scientific = result.manifest.get("scientific_quantitative_result", {})
            qualification = (
                "Pending measured calibration and independent reference"
                if str(scientific.get("status", "")).startswith("BLOCKED")
                else scientific.get("status", "Not assessed")
            )
            self._write_text(
                self.qualification,
                f"Engineering acceptance: {'pass' if result.engineering_passed else 'fail'}\nCompleted stages: {stages.get('completed_stages', 0)} / {stages.get('required_stages', 4)}\nConditional geometry components: {len(result.available_components)} / 7\n3D coordinates: reference pixels\nPhysical topology: not confirmed\nExperimental quantitative status: {qualification}\n\nJoint network certification: not established\nMeasured calibration, localization covariance, thickness/orientation/g/b and independent 3D reference: see the individual records",
            )
            self.status_var.set(
                f"{len(result.available_components)} conditional curves; engineering checks {'passed' if result.engineering_passed else 'failed'}; physical topology and experimental quantitative accuracy not confirmed"
            )
        worker_log = result.output_dir / "worker.log"
        if (result.output_dir / "worker-runtime.log").is_file():
            worker_log = result.output_dir / "worker-runtime.log"
        if worker_log.exists():
            self._write_text(
                self.log,
                worker_log.read_text(encoding="utf-8", errors="replace")[-30000:],
            )
        self._refresh_network_metrics(result.output_dir)
        self.draw()
        self.sync_controls()

    def _clear_inline_cbar(self):
        if self._inline_cbar is not None:
            try:
                self._inline_cbar.remove()
            except Exception:
                pass
            self._inline_cbar = None

    def _draw_welcome_canvas(self):
        self._clear_inline_cbar()
        self.ax_image.clear()
        self.ax_3d.clear()
        style_dark_figure(self.figure)
        style_dark_2d_axes(self.ax_image)
        style_dark_3d_axes(self.ax_3d)
        self.ax_image.set_axis_off()
        self.ax_image.text(
            0.06,
            0.84,
            tr("welcome_title", "en"),
            transform=self.ax_image.transAxes,
            fontsize=13,
            fontweight="bold",
            color=COLORS["accent"],
            va="top",
        )
        self.ax_image.text(
            0.06,
            0.70,
            tr("welcome_steps", "en"),
            transform=self.ax_image.transAxes,
            fontsize=9.5,
            color=COLORS["text"],
            va="top",
            linespacing=1.65,
            bbox={
                "boxstyle": "round,pad=0.8",
                "facecolor": COLORS["surface_alt"],
                "edgecolor": COLORS["border"],
                "linewidth": 1.0,
            },
        )
        # Subtle decorative 3-D helical preview so the right canvas feels alive
        t = np.linspace(0.0, 2.2 * np.pi, 140)
        hx = 0.35 * np.cos(t)
        hy = 0.35 * np.sin(t)
        hz = np.linspace(-0.5, 0.5, len(t))
        self.ax_3d.plot(hx, hy, hz, color=COLORS["accent"], alpha=0.45, lw=1.8)
        self.ax_3d.plot(
            -0.3 * np.sin(t * 0.8),
            0.25 * np.cos(t * 0.9),
            hz * 0.85,
            color=COLORS["primary"],
            alpha=0.35,
            lw=1.4,
            ls="--",
        )
        self.ax_3d.set(
            xlabel="X",
            ylabel="Y",
            zlabel="Z",
            title="3-D Dislocation Workspace (Ready)",
        )
        self.ax_3d.view_init(elev=22, azim=-58)
        self.canvas.draw_idle()

    def _curve_character_deg(self, eid: str, n_pts: int) -> np.ndarray | None:
        if self._certified_network is None:
            return None
        for curve in self._certified_network.curves:
            if curve.edge_id != eid:
                continue
            raw = getattr(curve, "character_angle_deg", None)
            if raw is not None and len(raw) >= 2:
                arr = np.asarray(raw, dtype=np.float64)
                if len(arr) == n_pts:
                    return arr
                if len(arr) >= 2:
                    s_old = np.linspace(0.0, 1.0, len(arr))
                    s_new = np.linspace(0.0, 1.0, n_pts)
                    return np.interp(s_new, s_old, arr)
        return None

    def draw(self):
        if self.input_session is None or not self.view_records:
            self._draw_welcome_canvas()
            return
        camera = (
            self.ax_3d.elev,
            self.ax_3d.azim,
            self.ax_3d.get_xlim(),
            self.ax_3d.get_ylim(),
            self.ax_3d.get_zlim(),
        )
        preserve_camera = (
            self.result is not None
            and self._framed_object == self.object_var.get()
            and not self._reset_camera
        )
        self._clear_inline_cbar()
        self.ax_image.clear()
        self.ax_3d.clear()
        self.ax_image.set_axis_on()
        style_dark_figure(self.figure)
        style_dark_2d_axes(self.ax_image)
        style_dark_3d_axes(self.ax_3d)
        view = self.view_records[self.view_var.get()]
        vid = view["id"]
        path = self._image_directory / view["img"]
        if path not in self._image_cache:
            self._image_cache[path] = read_display_image(path)
        raster = self._image_cache[path]
        if raster is not None:
            self.ax_image.imshow(raster, cmap="gray", vmin=0, vmax=255)
        else:
            self.ax_image.text(
                0.5,
                0.5,
                "Source image unavailable",
                transform=self.ax_image.transAxes,
                ha="center",
                color=COLORS["error"],
            )
            self.status_var.set(f"Image unreadable: {path}")
        graph = self.input_session["graph_spec"]
        ref_view = graph.views[graph.reference_view_id]
        reference = ref_view.tilt_deg
        color_mode = self.color_by_var.get()
        combined = []
        legend_handles = []
        curves_3d = []
        scalar_pool = []
        has_any_char = False

        for index, component in enumerate(
            self.result.available_components if self.result else ()
        ):
            eid = component["edge_id"]
            if self.object_var.get() not in ("All objects", eid):
                continue
            color = OBJECT_COLORS.get(eid, PALETTE[index % len(PALETTE)])
            payload = self.result_payloads[eid]
            edge = next(e for e in payload["edges"] if e["edge_id"] == eid)
            xyz = evaluate_edge(
                payload["result"]["edge_control_points"][eid],
                np.linspace(0, 1, 201),
                edge["periodic"],
            )
            resolved = np.ones(len(xyz), bool)
            if component.get("supported_geometry_source"):
                support = self._support_cache[eid]
                xyz = np.asarray(support["curve3d"])
                resolved = np.asarray(support["resolved_mask"], bool)
            combined.extend(xyz)
            projection = project_points(
                xyz, graph.views[vid], reference, reference_view=ref_view
            )
            for mask, style in ((resolved, "-"), (~resolved, "--")):
                if style == "--" and not self.show_unknown.get():
                    continue
                if self.show_projection.get():
                    for q in _runs(projection, mask):
                        self.ax_image.plot(*q.T, color=color, ls=style, lw=1.15)
            observation = edge["observations"].get(str(vid))
            if observation and self.show_sources.get():
                polyline = observation["polyline"]
                mask = observation.get("fit_mask", np.ones(len(polyline), bool))
                for q in _runs(polyline, mask):
                    self.ax_image.plot(*q.T, color=color, alpha=0.45, lw=2.6)

            scalar = None
            if color_mode in ("curvature", "torsion"):
                _, curv, tors = _pointwise_frenet(
                    xyz, periodic=bool(edge.get("periodic", False))
                )
                scalar = curv if color_mode == "curvature" else np.abs(tors)
                if np.any(resolved):
                    scalar_pool.append(scalar[resolved])
            elif color_mode == "character":
                scalar = self._curve_character_deg(eid, len(xyz))
                if scalar is not None:
                    has_any_char = True
            curves_3d.append((eid, color, xyz, resolved, scalar))

        # Render embedded 3-D curves according to live color_by mode
        scalar_cmap_info = {
            "curvature": ("plasma", "Curvature (1/px)"),
            "torsion": ("coolwarm", "|Torsion| (1/px)"),
            "character": ("viridis", "Character deg (0=Screw, 90=Edge)"),
        }
        if color_mode in scalar_cmap_info and curves_3d:
            cmap_name, cbar_label = scalar_cmap_info[color_mode]
            if color_mode == "character":
                norm = Normalize(vmin=0.0, vmax=90.0)
            else:
                all_vals = (
                    np.concatenate(scalar_pool) if scalar_pool else np.array([0.0, 1.0])
                )
                vmax = float(np.percentile(all_vals, 95)) if len(all_vals) else 1.0
                norm = Normalize(vmin=0.0, vmax=max(vmax, 1e-4))
            cmap_obj = colormaps[cmap_name]
            drew_scalar = False
            for _eid, _color, xyz, resolved, scalar in curves_3d:
                if scalar is None:
                    for q in _runs(xyz, resolved):
                        self.ax_3d.plot(
                            *q.T, color=COLORS["muted"], ls="--", lw=1.4, alpha=0.75
                        )
                else:
                    for q_idx_start, q_idx_end in zip(
                        *np.flatnonzero(np.diff(np.r_[False, resolved, False]))
                        .reshape(-1, 2)
                        .T
                    ):
                        if q_idx_end - q_idx_start < 2:
                            continue
                        seg_pts = xyz[q_idx_start:q_idx_end]
                        seg_vals = 0.5 * (
                            scalar[q_idx_start : q_idx_end - 1]
                            + scalar[q_idx_start + 1 : q_idx_end]
                        )
                        segments = np.stack([seg_pts[:-1], seg_pts[1:]], axis=1)
                        lc = Line3DCollection(
                            segments,
                            cmap=cmap_obj,
                            norm=norm,
                            linewidths=2.0,
                        )
                        lc.set_array(seg_vals)
                        self.ax_3d.add_collection3d(lc)
                        drew_scalar = True
                if self.show_unknown.get():
                    for q in _runs(xyz, ~resolved):
                        self.ax_3d.plot(
                            *q.T, color=COLORS["muted"], ls=":", lw=1.1, alpha=0.55
                        )
            if drew_scalar:
                sm = cm.ScalarMappable(cmap=cmap_obj, norm=norm)
                sm.set_array([])
                cbar = self.figure.colorbar(
                    sm, ax=self.ax_3d, shrink=0.60, pad=0.06, fraction=0.036
                )
                cbar.set_label(cbar_label, color=COLORS["text"], fontsize=8.5)
                cbar.ax.yaxis.set_tick_params(color=COLORS["muted"], labelsize=8)
                for lbl in cbar.ax.get_yticklabels():
                    lbl.set_color(COLORS["muted"])
                cbar.outline.set_edgecolor(COLORS["border"])
                self._inline_cbar = cbar
        elif color_mode == "resolved" and curves_3d:
            legend_handles = [
                Line2D([], [], color="#34D399", lw=2.0, label="Resolved"),
                Line2D([], [], color="#F59E0B", lw=1.6, ls="--", label="Unresolved"),
            ]
            for _eid, _color, xyz, resolved, _scalar in curves_3d:
                for q in _runs(xyz, resolved):
                    self.ax_3d.plot(*q.T, color="#34D399", ls="-", lw=1.8)
                if self.show_unknown.get():
                    for q in _runs(xyz, ~resolved):
                        self.ax_3d.plot(*q.T, color="#F59E0B", ls="--", lw=1.4)
        else:
            for eid, color, xyz, resolved, _scalar in curves_3d:
                legend_handles.append(Line2D([], [], color=color, lw=2.0, label=eid))
                for mask, style in ((resolved, "-"), (~resolved, "--")):
                    if style == "--" and not self.show_unknown.get():
                        continue
                    for q in _runs(xyz, mask):
                        self.ax_3d.plot(*q.T, color=color, ls=style, lw=1.7)

        seed = (
            self.input_session["raw"]
            .get("image_routes", {})
            .get("seeds", {})
            .get(self.object_var.get(), {})
            .get(str(vid), {})
        )
        if self.object_var.get() != "All objects" and "roi" in seed:
            roi = seed["roi"]
            self.ax_image.set_xlim(roi[0] - 8, roi[2] + 8)
            self.ax_image.set_ylim(roi[3] + 8, roi[1] - 8)
        if combined:
            pts_arr = np.asarray(combined)
            mins = pts_arr.min(axis=0)
            maxs = pts_arr.max(axis=0)
            pad = np.maximum((maxs - mins) * 0.05, 1.0)
            self.ax_3d.set_xlim(mins[0] - pad[0], maxs[0] + pad[0])
            self.ax_3d.set_ylim(mins[1] - pad[1], maxs[1] + pad[1])
            self.ax_3d.set_zlim(mins[2] - pad[2], maxs[2] + pad[2])
            self.ax_3d.set_box_aspect(np.maximum(maxs - mins, 1.0))

        tilt_label = f"{view['tilt_deg']:g} deg"
        if view.get("beta_deg"):
            tilt_label += f", beta={view['beta_deg']:g} deg"
        self.ax_image.set(
            xlabel="Detector X (px)",
            ylabel="Detector Y (px)",
            title=f"{Path(view['img']).name} / {tilt_label}",
        )
        title_3d = "Not reconstructed"
        if self.result:
            if color_mode == "character" and not has_any_char:
                title_3d = "3-D Network (run Burgers g.b=0 to certify character)"
            else:
                title_3d = f"3-D Dislocation Network ({color_mode})"
        self.ax_3d.set(
            xlabel="X (px)",
            ylabel="Y (px)",
            zlabel="Z (px)",
            title=title_3d,
        )
        self.ax_3d.view_init(elev=24, azim=-64)
        if legend_handles:
            self.ax_3d.legend(
                handles=legend_handles,
                loc="upper center",
                bbox_to_anchor=(0.5, -0.02),
                ncol=min(4, max(1, len(legend_handles))),
                fontsize=8.5,
                facecolor=COLORS["surface_alt"],
                edgecolor=COLORS["border"],
                labelcolor=COLORS["text"],
                framealpha=0.92,
            )
        if preserve_camera:
            self.ax_3d.view_init(elev=camera[0], azim=camera[1])
            self.ax_3d.set(xlim=camera[2], ylim=camera[3], zlim=camera[4])
        self._framed_object = self.object_var.get() if self.result else None
        self._reset_camera = False
        self.sync_controls(busy=self.runner.busy)
        self.canvas.draw_idle()

    def open_report(self):
        if self.result and self.result.report_path:
            webbrowser.open(self.result.report_path.as_uri())

    def open_output(self):
        if self._last_output_dir and self._last_output_dir.is_dir():
            open_folder(self._last_output_dir)

    def _refresh_network_metrics(self, run_dir: Path):
        try:
            from stem3d.core.curves.network_metrics import (
                analyze_dislocation_network,
                format_network_metrics_markdown,
            )
            from stem3d.io.export_3d import load_reconstructed_network

            net = load_reconstructed_network(
                run_dir,
                pixel_size_nm=self.settings.pixel_size_nm,
                crystal_context_path=self.settings.crystal_context_path,
            )
            void_mask = (
                np.load(str(self.settings.void_mask_path)).astype(bool)
                if self.settings.void_mask_path
                and self.settings.void_mask_path.is_file()
                else None
            )
            report = analyze_dislocation_network(
                net,
                lattice=self.settings.lattice,
                c_over_a=self.settings.c_over_a,
                foil_thickness_nm=self.settings.foil_thickness_nm,
                thickness_sigma_nm=self.settings.thickness_sigma_nm,
                void_mask_3d=void_mask,
            )
            self._write_text(self.metrics_text, format_network_metrics_markdown(report))
        except Exception as error:
            self._write_text(self.metrics_text, f"Network metrics unavailable: {error}")

    def open_import_align(self):
        if self.runner.busy:
            return

        def _on_aligned(skeleton_path: Path, summary: str) -> None:
            self.status_var.set(f"Aligned stack -> {skeleton_path.name} ({summary})")
            from stem3d.app.seed_editor import launch_seed_editor

            launch_seed_editor(skeleton_path, master=self, on_saved=self.set_session)

        open_import_align_dialog(self, self.output_dir, _on_aligned)

    def open_settings(self):
        if self.runner.busy:
            return

        def _on_apply(updated: WorkflowSettings) -> None:
            self.settings = updated
            self.workspace_config.last_settings = settings_to_dict(updated)
            self._persist_workspace_config()
            self.status_var.set(
                f"Settings applied: mode={updated.workflow_mode}, route={updated.route_method}, "
                f"damped={updated.damped}, px={updated.pixel_size_nm or 'px'}, lattice={updated.lattice or 'none'}"
            )
            if self.result is not None:
                self._refresh_network_metrics(self.result.output_dir)

        open_settings_dialog(self, self.settings, _on_apply)

    def _persist_workspace_config(self) -> None:
        try:
            save_workspace_config(self.workspace_config)
        except OSError:
            pass

    def _show_friendly_error(self, error: BaseException) -> None:
        info = format_user_error(error, self.lang)
        self.status_var.set(f"{info['title']}: {info['summary']}")
        messagebox.showerror(
            info["title"],
            format_user_error_text(error, self.lang),
            parent=self,
        )

    def _refresh_open_menu(self) -> None:
        self._open_action_map.clear()
        labels: list[str] = [tr("menu_open", self.lang)]
        for key, action in (
            ("opt_mo_demo", ("demo", None)),
            ("opt_open_session", ("session_dialog", None)),
            ("opt_open_result", ("result_dialog", None)),
            ("opt_open_proj", ("archive_dialog", None)),
        ):
            lbl = tr(key, self.lang)
            self._open_action_map[lbl] = action
            labels.append(lbl)
        for p in self.workspace_config.existing_recent_sessions()[:4]:
            lbl = f"↺ {p.name}"
            if lbl not in self._open_action_map:
                self._open_action_map[lbl] = ("recent_session", p)
                labels.append(lbl)
        for p in self.workspace_config.existing_recent_runs()[:4]:
            lbl = f"↺ Run: {p.name}"
            if lbl not in self._open_action_map:
                self._open_action_map[lbl] = ("recent_run", p)
                labels.append(lbl)
        self.open_menu.configure(values=labels)
        self.open_menu_var.set(tr("menu_open", self.lang))

    def _handle_open_menu(self, choice: str) -> None:
        action = self._open_action_map.get(choice)
        self.open_menu_var.set(tr("menu_open", self.lang))
        if action is None or self.runner.busy:
            return
        kind, payload = action
        if kind == "demo":
            self.load_demo()
        elif kind == "session_dialog":
            self.choose_session()
        elif kind == "result_dialog":
            self.choose_result()
        elif kind == "archive_dialog":
            self.open_project_archive_dialog()
        elif kind == "recent_session":
            self.set_session(payload)
        elif kind == "recent_run":
            try:
                self.show_result(load_any_workflow(payload))
            except Exception as error:
                self._show_friendly_error(error)

    def _refresh_export_menu(self) -> None:
        self._export_action_map.clear()
        labels: list[str] = [tr("menu_export", self.lang)]
        for key, action in (
            ("opt_export_3d", "export_3d"),
            ("opt_save_media", "save_media"),
            ("opt_html_report", "html_report"),
            ("opt_save_proj", "save_proj"),
            ("opt_support_bundle", "support_bundle"),
        ):
            lbl = tr(key, self.lang)
            self._export_action_map[lbl] = action
            labels.append(lbl)
        self.export_menu.configure(values=labels)
        self.export_menu_var.set(tr("menu_export", self.lang))

    def _handle_export_menu(self, choice: str) -> None:
        action = self._export_action_map.get(choice)
        self.export_menu_var.set(tr("menu_export", self.lang))
        if action is None or self.runner.busy:
            return
        if action == "export_3d":
            if not self.result or not self.result.available_components:
                messagebox.showinfo(
                    tr("menu_export", self.lang),
                    "Run or open a reconstruction result first.",
                    parent=self,
                )
                return
            self.export_3d_formats()
        elif action == "save_media":
            if not self.result or not self.result.available_components:
                messagebox.showinfo(
                    tr("menu_export", self.lang),
                    "Run or open a reconstruction result first.",
                    parent=self,
                )
                return
            self.save_3d_publication_media()
        elif action == "html_report":
            if not (self.result and self.result.report_path):
                messagebox.showinfo(
                    tr("menu_export", self.lang),
                    "No HTML report is available for the current session.",
                    parent=self,
                )
                return
            self.open_report()
        elif action == "save_proj":
            self.save_project_archive_dialog()
        elif action == "support_bundle":
            self.export_support_bundle_dialog()

    def save_project_archive_dialog(self) -> None:
        if self.session_path is None and self.result is None:
            messagebox.showinfo(
                tr("opt_save_proj", self.lang),
                "Load a session or run a reconstruction first.",
                parent=self,
            )
            return
        fname = filedialog.asksaveasfilename(
            parent=self,
            title="Save self-contained STEM3D project archive",
            defaultextension=".stem3dproj",
            initialdir=str(self._last_output_dir or self.output_dir),
            initialfile="stem3d_project.stem3dproj",
            filetypes=[("STEM3D Project Archive", "*.stem3dproj"), ("ZIP", "*.zip")],
        )
        if not fname:
            return
        try:
            from stem3d.io.project_archive import export_project_archive

            out = export_project_archive(
                fname,
                session_path=self.session_path,
                run_dir=self.result.output_dir if self.result is not None else None,
                settings=settings_to_dict(self.settings),
                burgers_report=self._last_burgers_report,
            )
            self.status_var.set(f"Saved SHA-256 verified project archive -> {out}")
        except Exception as error:
            self._show_friendly_error(error)

    def open_project_archive_dialog(self) -> None:
        fname = filedialog.askopenfilename(
            parent=self,
            title="Open STEM3D project archive (.stem3dproj)",
            filetypes=[("STEM3D Project Archive", "*.stem3dproj"), ("ZIP", "*.zip")],
        )
        if not fname:
            return
        try:
            from stem3d.io.project_archive import import_project_archive

            arch_path = Path(fname)
            dest = self.output_dir / "projects" / arch_path.stem
            imported = import_project_archive(arch_path, dest, verify=True)
            if imported.get("settings"):
                self.settings = settings_from_dict(
                    imported["settings"], WorkflowSettings
                )
                self.workspace_config.last_settings = settings_to_dict(self.settings)
                self._persist_workspace_config()
            if imported.get("session_path") is not None:
                self.set_session(imported["session_path"])
                self.status_var.set(
                    f"Opened verified archive {arch_path.name} -> {dest}"
                )
            else:
                self.status_var.set(
                    f"Extracted verified archive {arch_path.name} (no session file inside)"
                )
        except Exception as error:
            self._show_friendly_error(error)

    def export_support_bundle_dialog(self) -> None:
        fname = filedialog.asksaveasfilename(
            parent=self,
            title="Export anonymized STEM3D diagnostic support bundle",
            defaultextension=".zip",
            initialdir=str(self._last_output_dir or self.output_dir),
            initialfile="stem3d_support_bundle.zip",
            filetypes=[("ZIP Archive", "*.zip")],
        )
        if not fname:
            return
        try:
            from stem3d.logging_utils import create_support_bundle

            out = create_support_bundle(
                fname,
                session_path=self.session_path,
                log_dir=self._last_output_dir or self.output_dir,
            )
            self.status_var.set(f"Exported diagnostic support bundle -> {out}")
        except Exception as error:
            self._show_friendly_error(error)

    def _on_color_by_change(self, value: str) -> None:
        self.workspace_config.last_color_by = value
        self._persist_workspace_config()
        if self.result is not None:
            self.draw()

    def _active_network_3d(self):
        if self._certified_network is not None:
            return self._certified_network
        from stem3d.io.export_3d import load_reconstructed_network

        return load_reconstructed_network(
            self.result.output_dir,
            pixel_size_nm=self.settings.pixel_size_nm,
            crystal_context_path=self.settings.crystal_context_path,
        )

    def open_seed_editor(self):
        if self.runner.busy:
            return
        from stem3d.app.seed_editor import launch_seed_editor

        launch_seed_editor(self.session_path, master=self, on_saved=self.set_session)

    def open_burgers_workbench(self):
        if not self.result or self.runner.busy:
            return
        try:
            from stem3d.app.burgers_dialog import open_burgers_dialog

            net = self._active_network_3d()

            def _on_certified(certified_net, report) -> None:
                self._certified_network = certified_net
                self._last_burgers_report = report
                self.color_by_var.set("character")
                self.workspace_config.last_color_by = "character"
                self._persist_workspace_config()
                self.status_var.set(
                    f"Burgers analysis applied: {report['n_certified_unique']} certified unique "
                    "(3D color set to 'character')"
                )
                self.draw()

            open_burgers_dialog(
                self,
                net,
                lattice=self.settings.lattice or "bcc",
                c_over_a=self.settings.c_over_a,
                lattice_constant=self.settings.lattice_constant,
                default_output_dir=self.result.output_dir,
                on_certified=_on_certified,
            )
        except Exception as error:
            self._show_friendly_error(error)

    def run_topology_lovo_dialog(self):
        if not self.session_path or self.runner.busy:
            return
        try:
            from stem3d.workflows.topology_lovo import (
                compare_junction_vs_independent_lovo,
            )

            out_dir = (
                self.result.output_dir / "topology_lovo"
                if self.result is not None
                else self.output_dir / "topology_lovo"
            )
            combined = compare_junction_vs_independent_lovo(
                self.session_path, output_dir=out_dir
            )
            popup = ctk.CTkToplevel(self)
            popup.title("STEM3D Generalized Topology LOVO Verdicts")
            popup.geometry("760x480")
            popup.transient(self)
            box = ctk.CTkTextbox(popup, font=("Courier", 12))
            box.pack(fill="both", expand=True, padx=14, pady=14)
            box.insert("1.0", combined["markdown"])
            box.configure(state="disabled")
            self.status_var.set(
                f"Topology LOVO completed for {len(combined['junctions_tested'])} junction(s) -> {out_dir}"
            )
        except Exception as error:
            self.status_var.set(f"Topology LOVO note: {error}")
            messagebox.showinfo("Topology LOVO", str(error), parent=self)

    def open_pyvista_3d(self):
        if not self.result:
            return
        try:
            from stem3d.app.viewer_3d import show_network_3d
            from stem3d.io.crystal_context import load_display_context

            net = self._active_network_3d()
            ctx = (
                load_display_context(self.settings.crystal_context_path)
                if self.settings.crystal_context_path
                else None
            )
            show_network_3d(net, color_by=self.color_by_var.get(), crystal_context=ctx)
        except Exception as error:
            self._show_friendly_error(error)

    def save_3d_publication_media(self):
        if not self.result:
            return
        fname = filedialog.asksaveasfilename(
            parent=self,
            title="Save publication 3-D figure (PNG / SVG / PDF) or 360° turntable GIF",
            defaultextension=".png",
            initialdir=str(self.result.output_dir),
            initialfile=f"dislocations_3d_{self.color_by_var.get()}.png",
            filetypes=[
                ("High-res PNG figure", "*.png"),
                ("360° Turntable GIF animation", "*.gif"),
                ("Vector SVG figure", "*.svg"),
                ("Vector PDF figure", "*.pdf"),
            ],
        )
        if not fname:
            return
        try:
            from stem3d.app.viewer_3d import (
                export_turntable_gif,
                render_network_3d_screenshot,
            )
            from stem3d.io.crystal_context import load_display_context

            net = self._active_network_3d()
            ctx = (
                load_display_context(self.settings.crystal_context_path)
                if self.settings.crystal_context_path
                else None
            )
            target = Path(fname)
            if target.suffix.lower() == ".gif":
                out = export_turntable_gif(
                    net,
                    target,
                    color_by=self.color_by_var.get(),
                    crystal_context=ctx,
                )
            else:
                out = render_network_3d_screenshot(
                    net,
                    target,
                    backend="matplotlib",
                    color_by=self.color_by_var.get(),
                    crystal_context=ctx,
                )
            self.status_var.set(f"Saved 3D media ({self.color_by_var.get()}) -> {out}")
        except Exception as error:
            self._show_friendly_error(error)

    def export_3d_formats(self):
        if not self.result:
            return
        folder = filedialog.askdirectory(
            parent=self,
            title="Select export directory for VTP / OVITO CA / OpenDiS / GraphML / SWC",
            initialdir=str(self.result.output_dir),
        )
        if not folder:
            return
        try:
            from stem3d.io.export_3d import export_network

            net = self._active_network_3d()
            exported = export_network(
                net,
                folder,
                formats=self.settings.export_formats,
                lattice=(self.settings.lattice or "BCC").upper(),
                lattice_constant=self.settings.lattice_constant,
            )
            names = ", ".join(p.name for p in exported.values())
            self.status_var.set(f"Exported 3D formats to {folder}: {names}")
        except Exception as error:
            self._show_friendly_error(error)
