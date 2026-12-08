"""Command-line entry point for the desktop window and batch reconstruction."""

from __future__ import annotations

import argparse
import os
from collections.abc import Sequence
from pathlib import Path

from stem3d import __version__
from stem3d.parallel import WORKERS_ENV


def _workers(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--workers",
        type=int,
        help=f"worker processes (default: {WORKERS_ENV} or the number of CPU cores)",
    )


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="stem3d", description="STEM dislocation 3D reconstruction"
    )
    parser.add_argument("--version", action="version", version=f"stem3d {__version__}")
    commands = parser.add_subparsers(dest="command")

    gui = commands.add_parser("gui", help="open the desktop Mo reconstruction window")
    gui.add_argument("--output-dir", type=Path)

    demo = commands.add_parser(
        "demo", help="run the complete workflow on the bundled Mo tilt series"
    )
    demo.add_argument("--output-dir", type=Path, default=Path("runs"))
    _workers(demo)

    verify = commands.add_parser(
        "verify",
        help="check a run against the reference results (runs the demo if no run is given)",
    )
    verify.add_argument("run", type=Path, nargs="?", help="workflow output directory")
    verify.add_argument("--output-dir", type=Path, default=Path("runs"))
    verify.add_argument("--tolerance-px", type=float, default=5.0)
    _workers(verify)

    workflow = commands.add_parser(
        "mo-workflow",
        help="run the eight-view Mo image-to-3D workflow with held-out-view validation",
    )
    workflow.add_argument("session", type=Path)
    workflow.add_argument("--output-dir", type=Path, required=True)
    workflow.add_argument("--draws", type=int, default=64)
    workflow.add_argument("--repeats", type=int, default=16)
    _workers(workflow)

    reconstruct = commands.add_parser(
        "reconstruct",
        help="run the general arbitrary-N-view 3-D reconstruction workflow (R^2 x S^1, damping, LOVO, metrics, exports, HTML report)",
    )
    reconstruct.add_argument(
        "session",
        type=Path,
        help="version-2 session with image_routes seeds (any N >= 2 views)",
    )
    reconstruct.add_argument("--output-dir", type=Path, required=True)
    reconstruct.add_argument(
        "--route-method",
        choices=("orientation_lifted", "isotropic"),
        default="orientation_lifted",
    )
    reconstruct.add_argument("--no-damped", action="store_false", dest="damped")
    reconstruct.add_argument("--max-outer", type=int, default=12)
    reconstruct.add_argument("--no-lovo", action="store_false", dest="run_lovo")
    reconstruct.add_argument("--pixel-size-nm", type=float)
    reconstruct.add_argument("--pixel-size-sigma-nm", type=float, default=0.0)
    reconstruct.add_argument("--foil-thickness-nm", type=float)
    reconstruct.add_argument("--thickness-sigma-nm", type=float, default=0.0)
    reconstruct.add_argument("--fov-area-nm2", type=float)
    reconstruct.add_argument("--lattice", choices=("bcc", "fcc", "hcp"))
    reconstruct.add_argument("--c-over-a", type=float, default=1.587)
    reconstruct.add_argument("--crystal-context", type=Path)
    reconstruct.add_argument(
        "--export-formats",
        default="vtp,ca,opendis,graphml,swc",
        help="comma-separated 3-D export formats (empty string disables)",
    )
    reconstruct.add_argument("--lattice-constant", type=float, default=1.0)
    reconstruct.add_argument("--void-mask", type=Path)
    reconstruct.add_argument("--void-voxel-size", type=float, default=1.0)
    reconstruct.add_argument("--pinning-radius", type=float, default=5.0)
    _workers(reconstruct)

    routes = commands.add_parser(
        "image-routes",
        help="integrate complete image routes with K-best and global evidence capacity",
    )
    routes.add_argument(
        "session", type=Path, help="version-2 session with image_routes seeds"
    )
    routes.add_argument("--output-dir", type=Path, required=True)
    routes.add_argument("--no-plots", action="store_true")
    routes.add_argument("--route-method", choices=("isotropic", "orientation_lifted"))
    routes.add_argument("--damped", action="store_true")
    routes.add_argument("--max-outer", type=int)
    _workers(routes)

    pair = commands.add_parser("pair", help="reconstruct one stereo pair")
    pair.add_argument("image1", type=Path)
    pair.add_argument("image2", type=Path)
    pair.add_argument("--tilt", required=True, type=float, dest="tilt_deg")
    pair.add_argument("--tilt-axis", type=float, default=0.0, dest="tilt_axis_deg")
    pair.add_argument("--pixel-size", type=float, default=1.0)
    pair.add_argument("--step", type=int, default=30, dest="step_px")
    pair.add_argument("--output-dir", type=Path, default=Path.cwd())
    pair.add_argument("--name", default="run", dest="output_name")
    pair.add_argument("--no-align", action="store_false", dest="align")
    pair.add_argument("--prefer-loop", action="store_true")

    exp = commands.add_parser(
        "export",
        help="export reconstructed 3-D curves to VTP, OVITO CA, OpenDiS, GraphML, or SWC",
    )
    exp.add_argument(
        "run", type=Path, help="workflow output directory or solved session JSON"
    )
    exp.add_argument("--formats", default="vtp,ca,opendis,graphml,swc")
    exp.add_argument("--output-dir", type=Path)
    exp.add_argument("--stem", default="dislocations")
    exp.add_argument("--pixel-size-nm", type=float)
    exp.add_argument("--crystal-context", type=Path)
    exp.add_argument("--lattice", default="BCC")
    exp.add_argument("--lattice-constant", type=float, default=1.0)
    exp.add_argument("--only-resolved", action="store_true")

    align = commands.add_parser(
        "align-stack",
        help="markerless tilt-series alignment (COM-CL or phase correlation) and tilt-axis estimation",
    )
    align.add_argument(
        "source", type=Path, help="image folder, multi-page TIFF, MRC, or vendor stack"
    )
    align.add_argument("--output-dir", type=Path, required=True)
    align.add_argument("--method", choices=("com-cl", "pc"), default="com-cl")
    align.add_argument("--tilts", type=Path, help="tilts.txt or IMOD .tlt file")
    align.add_argument("--tilt-axis", type=float, default=0.0, dest="tilt_axis_deg")
    align.add_argument("--estimate-axis", action="store_true")
    align.add_argument(
        "--axis-feature",
        choices=("auto", "intensity", "highpass", "ridge"),
        default="auto",
        help="feature representation for common-line tilt-axis estimation",
    )
    align.add_argument(
        "--force-estimated-axis",
        action="store_true",
        help="apply estimated tilt axis even if confidence_status is LOW_CONFIDENCE",
    )
    align.add_argument("--perp-mode", choices=("xcorr", "com"), default="xcorr")
    align.add_argument("--highpass-sigma", type=float, default=24.0)

    analyze = commands.add_parser(
        "analyze",
        help="compute 3-D dislocation network metrics (curvature, torsion, planarity, junctions, density, void coupling)",
    )
    analyze.add_argument(
        "run", type=Path, help="workflow output directory or solved session JSON"
    )
    analyze.add_argument("--output-dir", type=Path)
    analyze.add_argument("--pixel-size-nm", type=float)
    analyze.add_argument("--pixel-size-sigma-nm", type=float, default=0.0)
    analyze.add_argument("--foil-thickness-nm", type=float)
    analyze.add_argument("--thickness-sigma-nm", type=float, default=0.0)
    analyze.add_argument("--fov-area-nm2", type=float)
    analyze.add_argument("--crystal-context", type=Path)
    analyze.add_argument("--lattice", choices=("bcc", "fcc", "hcp"))
    analyze.add_argument("--c-over-a", type=float, default=1.587)
    analyze.add_argument(
        "--void-mask",
        type=Path,
        help="3-D boolean .npy void/precipitate mask (PoreSpy bridge)",
    )
    analyze.add_argument("--void-voxel-size", type=float, default=1.0)
    analyze.add_argument("--pinning-radius", type=float, default=5.0)

    burgers = commands.add_parser(
        "burgers",
        help="multi-beam g·b = 0 invisibility Burgers vector certification, screw/edge character, and certified 3-D export",
    )
    burgers.add_argument(
        "run", type=Path, help="workflow output directory or solved session JSON"
    )
    burgers.add_argument(
        "--visibility-table",
        type=Path,
        required=True,
        help="JSON mapping edge_id -> list of {g: [h,k,l] or [h,k,i,l], visibility: visible|invisible|weak}",
    )
    burgers.add_argument("--lattice", choices=("bcc", "fcc", "hcp"), required=True)
    burgers.add_argument("--c-over-a", type=float, default=1.587)
    burgers.add_argument("--include-partials", action="store_true")
    burgers.add_argument("--pixel-size-nm", type=float)
    burgers.add_argument("--crystal-context", type=Path)
    burgers.add_argument("--output-dir", type=Path)
    burgers.add_argument(
        "--export-formats",
        default="vtp,ca,opendis",
        help="certified 3-D export formats to write when --output-dir is set (empty disables)",
    )
    burgers.add_argument("--lattice-constant", type=float, default=1.0)

    burgers_auto = commands.add_parser(
        "burgers-auto",
        help="auto-register multi-beam g micrographs, score curve SNR, and solve g.b = 0",
    )
    burgers_auto.add_argument(
        "run", type=Path, help="workflow output directory or solved session JSON"
    )
    burgers_auto.add_argument(
        "--g-images",
        required=True,
        help="semicolon-separated g=path entries, e.g. '1,-1,0=g1.tif;1,0,-1=g2.tif'",
    )
    burgers_auto.add_argument("--ref-image", type=Path)
    burgers_auto.add_argument("--lattice", required=True, choices=("bcc", "fcc", "hcp"))
    burgers_auto.add_argument("--c-over-a", type=float, default=1.587)
    burgers_auto.add_argument("--include-partials", action="store_true")
    burgers_auto.add_argument("--polarity", choices=("dark", "bright"), default="dark")
    burgers_auto.add_argument("--no-register", action="store_false", dest="register")
    burgers_auto.add_argument("--invisible-snr", type=float, default=1.6)
    burgers_auto.add_argument("--visible-snr", type=float, default=3.5)
    burgers_auto.add_argument("--pixel-size-nm", type=float)
    burgers_auto.add_argument("--crystal-context", type=Path)
    burgers_auto.add_argument("--output-dir", type=Path)
    burgers_auto.add_argument("--export-formats", default="vtp,ca,opendis")
    burgers_auto.add_argument("--lattice-constant", type=float, default=1.0)

    topo_lovo = commands.add_parser(
        "topology-lovo",
        help="compare competing topology hypotheses (connected junction vs independent) via LOVO",
    )
    topo_lovo.add_argument("session", type=Path, help="version-2 session JSON")
    topo_lovo.add_argument(
        "--junction",
        help="specific junction node ID to split & test (default: all kind='junction' nodes)",
    )
    topo_lovo.add_argument(
        "--alt-session",
        action="append",
        default=[],
        help="explicit competing session as NAME=PATH (repeatable)",
    )
    topo_lovo.add_argument("--margin-px", type=float, default=0.5)
    topo_lovo.add_argument("--min-win-fraction", type=float, default=0.65)
    topo_lovo.add_argument("--output-dir", type=Path)

    bench = commands.add_parser(
        "route-benchmark",
        help="compare isotropic vs orientation-lifted (R^2 x S^1) routing and proximal damped feedback",
    )
    bench.add_argument(
        "session",
        type=Path,
        nargs="?",
        help="version-2 session (defaults to bundled Mo demo)",
    )
    bench.add_argument("--max-outer", type=int, default=8)
    bench.add_argument(
        "--damped",
        action="store_true",
        help="also evaluate proximal-damped outer feedback",
    )
    bench.add_argument("--output-json", type=Path)
    _workers(bench)

    seed = commands.add_parser(
        "seed",
        help="launch interactive SNT-style seed & ROI editor for version-2 sessions",
    )
    seed.add_argument(
        "source",
        type=Path,
        nargs="?",
        help="image directory, stack file, or session.json",
    )

    view3d = commands.add_parser(
        "view3d",
        help="open reconstructed 3-D dislocation network in PyVista (or napari) / render screenshot",
    )
    view3d.add_argument(
        "run", type=Path, help="workflow output directory or solved session JSON"
    )
    view3d.add_argument(
        "--color-by",
        choices=("edge_id", "curvature", "torsion", "character", "resolved", "status"),
        default="edge_id",
    )
    view3d.add_argument("--pixel-size-nm", type=float)
    view3d.add_argument("--crystal-context", type=Path)
    view3d.add_argument(
        "--screenshot",
        type=Path,
        help="render offscreen PNG/SVG/PDF instead of interactive window",
    )
    view3d.add_argument(
        "--turntable-gif",
        type=Path,
        help="render a headless 360-degree rotating turntable GIF animation",
    )
    view3d.add_argument("--gif-frames", type=int, default=36)
    view3d.add_argument("--gif-fps", type=int, default=12)
    view3d.add_argument(
        "--backend",
        choices=("pyvista", "matplotlib"),
        default="pyvista",
        help="rendering backend for --screenshot",
    )
    view3d.add_argument(
        "--napari", action="store_true", help="open tilt stack + 3-D curves in napari"
    )

    doctor = commands.add_parser(
        "doctor",
        help="check environment health, optional capabilities, bundled data, and optional session schema",
    )
    doctor.add_argument(
        "--session", type=Path, help="optional version-2 session.json to validate"
    )
    doctor.add_argument(
        "--json", action="store_true", dest="as_json", help="emit JSON report"
    )
    doctor.add_argument(
        "--output",
        type=Path,
        help="optional file path to write the doctor report (useful for headless/GUI binaries)",
    )

    support = commands.add_parser(
        "support-bundle",
        help="collect an anonymized diagnostic .zip bundle (environment, redacted logs, workspace config)",
    )
    support.add_argument(
        "--output",
        type=Path,
        default=Path("stem3d_support_bundle.zip"),
        help="output .zip path",
    )
    support.add_argument("--session", type=Path, help="optional session.json to audit")
    support.add_argument(
        "--log-dir", type=Path, help="optional directory containing stem3d.log files"
    )

    project = commands.add_parser(
        "project",
        help="create, verify, or extract self-contained .stem3dproj archives with SHA-256 provenance",
    )
    proj_sub = project.add_subparsers(dest="project_action", required=True)
    proj_save = proj_sub.add_parser(
        "save", help="package session, images, and run summaries into a .stem3dproj"
    )
    proj_save.add_argument(
        "--output", type=Path, required=True, help="output .stem3dproj path"
    )
    proj_save.add_argument("--session", type=Path, help="version-2 session.json")
    proj_save.add_argument("--run-dir", type=Path, help="workflow output directory")
    proj_save.add_argument(
        "--no-images",
        action="store_false",
        dest="include_images",
        help="omit raw image frames from the archive",
    )
    proj_save.add_argument("--notes", default="", help="optional provenance notes")

    proj_verify = proj_sub.add_parser(
        "verify", help="verify SHA-256 integrity of a .stem3dproj archive"
    )
    proj_verify.add_argument("archive", type=Path, help="path to .stem3dproj archive")
    proj_verify.add_argument(
        "--json", action="store_true", dest="as_json", help="emit JSON audit report"
    )

    proj_open = proj_sub.add_parser(
        "open", help="verify and extract a .stem3dproj archive into a workspace folder"
    )
    proj_open.add_argument("archive", type=Path, help="path to .stem3dproj archive")
    proj_open.add_argument(
        "--output-dir", type=Path, required=True, help="extraction directory"
    )
    proj_open.add_argument(
        "--no-verify",
        action="store_false",
        dest="verify",
        help="skip SHA-256 verification before extracting",
    )
    return parser


def _run_mo(session, output_dir, *, draws=64, repeats=16, workers=None):
    from stem3d.app.controller import WorkstationController
    from stem3d.app.mo_workflow import MoWorkflowConfig
    from stem3d.app.tasks import CancellationToken

    return WorkstationController().run_mo(
        MoWorkflowConfig(session, output_dir, draws, repeats, workers),
        CancellationToken(),
        lambda value, message: print(f"[{value:.0%}] {message}", flush=True),
    )


def _run_demo(output_dir, workers):
    from stem3d.app.mo_workflow import prepare_mo_demo

    output_dir = Path(output_dir)
    session = prepare_mo_demo(output_dir / "sessions")
    return _run_mo(session, output_dir, workers=workers)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    if getattr(args, "workers", None) is not None:
        if args.workers < 1:
            raise SystemExit("--workers must be a positive integer")
        os.environ[WORKERS_ENV] = str(args.workers)
    if args.command == "demo":
        result = _run_demo(args.output_dir, args.workers)
        print(result.output_dir)
        return 0 if result.engineering_passed else 2
    if args.command == "verify":
        from stem3d.verify import compare, format_report

        run = args.run
        if run is None:
            run = _run_demo(args.output_dir, args.workers).output_dir
            print(run)
        report = compare(run, tolerance_px=args.tolerance_px)
        print(format_report(report))
        return 1 if report["verdict"] == "DIFFERENT" else 0
    if args.command == "mo-workflow":
        result = _run_mo(
            args.session,
            args.output_dir,
            draws=args.draws,
            repeats=args.repeats,
            workers=args.workers,
        )
        print(result.output_dir)
        return 0 if result.engineering_passed else 2
    if args.command == "reconstruct":
        from stem3d.app.tasks import CancellationToken
        from stem3d.workflows.general_workflow import (
            GeneralWorkflowConfig,
            run_general_workflow,
        )

        formats = tuple(f.strip() for f in args.export_formats.split(",") if f.strip())
        cfg = GeneralWorkflowConfig(
            session=args.session,
            output_dir=args.output_dir,
            route_method=args.route_method,
            damped=args.damped,
            max_outer_iterations=args.max_outer,
            run_lovo=args.run_lovo,
            pixel_size_nm=args.pixel_size_nm,
            pixel_size_sigma_nm=args.pixel_size_sigma_nm,
            foil_thickness_nm=args.foil_thickness_nm,
            thickness_sigma_nm=args.thickness_sigma_nm,
            fov_area_nm2=args.fov_area_nm2,
            lattice=args.lattice,
            c_over_a=args.c_over_a,
            crystal_context_path=args.crystal_context,
            export_formats=formats,
            lattice_constant=args.lattice_constant,
            void_mask_path=args.void_mask,
            void_voxel_size=args.void_voxel_size,
            pinning_radius=args.pinning_radius,
            workers=args.workers,
        )
        run = run_general_workflow(
            cfg,
            CancellationToken(),
            lambda value, message: print(f"[{value:4.0%}] {message}", flush=True),
        )
        print(run.output_dir)
        return 0 if run.engineering_passed else 2
    if args.command == "image-routes":
        from stem3d.io.image_route_session import run_image_route_session

        result = run_image_route_session(
            args.session,
            args.output_dir,
            progress=print,
            make_plots=not args.no_plots,
            route_method=args.route_method,
            damped=args.damped,
            max_outer_iterations=args.max_outer,
        )
        print(result.report["status"])
        # A partial reconstruction is retained as a successful batch execution,
        # with its scientific and per-edge status in the output session/report.
        return (
            0
            if result.geometry is not None
            and not result.report["capacity_audit"]["n_illegal_duplicate_pixels"]
            else 2
        )
    if args.command == "pair":
        from stem3d.app.controller import WorkstationController
        from stem3d.app.models import RunConfig
        from stem3d.app.tasks import CancellationToken

        config = RunConfig(
            image1=args.image1,
            image2=args.image2,
            output_dir=args.output_dir,
            output_name=args.output_name,
            tilt_deg=args.tilt_deg,
            tilt_axis_deg=args.tilt_axis_deg,
            pixel_size=args.pixel_size,
            step_px=args.step_px,
            align=args.align,
            prefer_loop=args.prefer_loop,
        )
        result = WorkstationController().run_pair(
            config,
            CancellationToken(),
            lambda value, message: print(f"[{value:5.1%}] {message}"),
        )
        print(result.output_dir)
        return 0
    if args.command == "export":
        from stem3d.io.export_3d import export_network, load_reconstructed_network

        network = load_reconstructed_network(
            args.run,
            pixel_size_nm=args.pixel_size_nm,
            crystal_context_path=args.crystal_context,
        )
        out_dir = (
            args.output_dir
            if args.output_dir is not None
            else (args.run if args.run.is_dir() else args.run.parent) / "exports_3d"
        )
        formats = [f.strip() for f in args.formats.split(",") if f.strip()]
        exported = export_network(
            network,
            out_dir,
            formats=formats,
            stem=args.stem,
            lattice=args.lattice,
            lattice_constant=args.lattice_constant,
            only_resolved=args.only_resolved,
        )
        for key, path in exported.items():
            print(f"{key}: {path}")
        return 0
    if args.command == "align-stack":
        from stem3d.core.tilt_alignment import (
            align_stack_com_cl,
            align_stack_phase_correlation,
            estimate_tilt_axis,
            save_aligned_stack_and_session,
        )
        from stem3d.io.stack_import import load_tilt_stack

        stack = load_tilt_stack(args.source, tilts_path=args.tilts)
        axis_deg = float(args.tilt_axis_deg)
        axis_report = None
        if args.estimate_axis:
            axis_report = estimate_tilt_axis(
                stack.frames, stack.tilt_angles_deg, feature_mode=args.axis_feature
            )
            est_phi = float(axis_report["estimated_tilt_axis_deg"])
            conf = axis_report["confidence_status"]
            print(
                f"Estimated tilt axis: {est_phi:.2f} deg "
                f"(CL NCC={axis_report['peak_common_line_ncc']:.4f}, "
                f"mode={axis_report['feature_mode_used']}, confidence={conf})"
            )
            if conf == "HIGH_CONFIDENCE" or args.force_estimated_axis:
                axis_deg = est_phi
            else:
                for w_msg in axis_report.get("warnings", []):
                    print(f"WARNING: {w_msg}")
                print(
                    f"Keeping --tilt-axis {axis_deg:.2f} deg (pass --force-estimated-axis to override)."
                )
        if args.method == "com-cl":
            alignment = align_stack_com_cl(
                stack.frames,
                stack.tilt_angles_deg,
                tilt_axis_deg=axis_deg,
                perp_mode=args.perp_mode,
                highpass_sigma=args.highpass_sigma,
            )
        else:
            alignment = align_stack_phase_correlation(
                stack.frames,
                stack.tilt_angles_deg,
                tilt_axis_deg=axis_deg,
            )
        if axis_report is not None:
            alignment.diagnostics["tilt_axis_estimation"] = axis_report
        outputs = save_aligned_stack_and_session(
            alignment,
            args.output_dir,
            frame_names=stack.frame_names,
            nominal_pixel_size_nm=stack.nominal_pixel_size_nm,
        )
        print(f"Aligned {stack.n_frames} frames -> {outputs['session_skeleton']}")
        return 0
    if args.command == "analyze":
        import json

        import numpy as np

        from stem3d.core.curves.network_metrics import (
            analyze_dislocation_network,
            format_network_metrics_markdown,
        )
        from stem3d.io.crystal_context import load_display_context
        from stem3d.io.export_3d import load_reconstructed_network

        network = load_reconstructed_network(
            args.run,
            pixel_size_nm=args.pixel_size_nm,
            crystal_context_path=args.crystal_context,
        )
        orient = None
        if args.crystal_context is not None:
            ctx = load_display_context(args.crystal_context)
            rot = np.asarray(ctx["rotation_reference_to_crystal"], dtype=np.float64)
            # In crystal_display frame crystal axes are identity; in reference frame R^T maps crystal -> sample.
            orient = (
                np.eye(3, dtype=np.float64)
                if network.coordinate_frame == "crystal_display"
                else rot.T
            )
        void_mask = np.load(args.void_mask) if args.void_mask is not None else None
        report = analyze_dislocation_network(
            network,
            lattice=args.lattice,
            c_over_a=args.c_over_a,
            orientation_crystal_to_sample=orient,
            foil_thickness_nm=args.foil_thickness_nm,
            fov_area_nm2=args.fov_area_nm2,
            pixel_size_sigma_nm=args.pixel_size_sigma_nm,
            thickness_sigma_nm=args.thickness_sigma_nm,
            void_mask_3d=void_mask,
            void_voxel_size=args.void_voxel_size,
            pinning_radius=args.pinning_radius,
        )
        md = format_network_metrics_markdown(report)
        if args.output_dir is not None:
            args.output_dir.mkdir(parents=True, exist_ok=True)
            (args.output_dir / "network_metrics.json").write_text(
                json.dumps(report, indent=2, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
            (args.output_dir / "network_metrics_report.md").write_text(
                md, encoding="utf-8"
            )
            print(args.output_dir / "network_metrics_report.md")
        else:
            print(md)
        return 0
    if args.command == "burgers":
        import json

        from stem3d.core.curves.burgers_analysis import (
            apply_burgers_visibility_table,
            format_burgers_report_markdown,
        )
        from stem3d.io.export_3d import export_network, load_reconstructed_network

        network = load_reconstructed_network(
            args.run,
            pixel_size_nm=args.pixel_size_nm,
            crystal_context_path=args.crystal_context,
        )
        vis_table = json.loads(args.visibility_table.read_text(encoding="utf-8"))
        updated_net, report = apply_burgers_visibility_table(
            network,
            vis_table,
            args.lattice,
            c_over_a=args.c_over_a,
            include_partials=args.include_partials,
        )
        md = format_burgers_report_markdown(report)
        if args.output_dir is not None:
            args.output_dir.mkdir(parents=True, exist_ok=True)
            (args.output_dir / "burgers_report.json").write_text(
                json.dumps(report, indent=2, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
            (args.output_dir / "burgers_report.md").write_text(md, encoding="utf-8")
            fmts = [f.strip() for f in args.export_formats.split(",") if f.strip()]
            if fmts:
                export_network(
                    updated_net,
                    args.output_dir / "exports_certified",
                    formats=fmts,
                    lattice=args.lattice.upper(),
                    lattice_constant=args.lattice_constant,
                )
            print(args.output_dir / "burgers_report.md")
        else:
            print(md)
        return 0
    if args.command == "burgers-auto":
        import json

        from stem3d.app.burgers_dialog import parse_g_vector_text
        from stem3d.core.curves.multibeam_visibility import run_multibeam_auto_burgers
        from stem3d.io.export_3d import export_network, load_reconstructed_network

        g_pairs: list[tuple[tuple[int, ...], Path]] = []
        for chunk in args.g_images.split(";"):
            entry = chunk.strip()
            if not entry:
                continue
            if "=" not in entry:
                raise SystemExit(
                    f"invalid --g-images entry {entry!r}; expected 'h,k,l=path'"
                )
            g_str, img_str = entry.split("=", 1)
            g_pairs.append(
                (parse_g_vector_text(g_str, args.lattice), Path(img_str.strip()))
            )
        if not g_pairs:
            raise SystemExit("--g-images must provide at least one g=path entry")

        network = load_reconstructed_network(
            args.run,
            pixel_size_nm=args.pixel_size_nm,
            crystal_context_path=args.crystal_context,
        )
        updated_net, report, vis_table, md = run_multibeam_auto_burgers(
            network,
            g_pairs,
            args.lattice,
            ref_image=args.ref_image,
            c_over_a=args.c_over_a,
            include_partials=args.include_partials,
            polarity=args.polarity,
            register=args.register,
            invisible_snr=args.invisible_snr,
            visible_snr=args.visible_snr,
        )
        if args.output_dir is not None:
            args.output_dir.mkdir(parents=True, exist_ok=True)
            (args.output_dir / "auto_visibility_table.json").write_text(
                json.dumps(vis_table, indent=2, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
            (args.output_dir / "burgers_auto_report.json").write_text(
                json.dumps(report, indent=2, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
            (args.output_dir / "burgers_auto_report.md").write_text(
                md, encoding="utf-8"
            )
            fmts = [f.strip() for f in args.export_formats.split(",") if f.strip()]
            if fmts:
                export_network(
                    updated_net,
                    args.output_dir / "exports_certified",
                    formats=fmts,
                    lattice=args.lattice.upper(),
                    lattice_constant=args.lattice_constant,
                )
            print(args.output_dir / "burgers_auto_report.md")
        else:
            print(md)
        return 0
    if args.command == "topology-lovo":
        import json

        from stem3d.workflows.topology_lovo import (
            compare_junction_vs_independent_lovo,
            compare_topology_hypotheses_lovo,
            format_topology_lovo_markdown,
        )

        if args.alt_session:
            hyps: dict[str, Path] = {"primary": args.session}
            for item in args.alt_session:
                if "=" not in item:
                    raise SystemExit(
                        f"invalid --alt-session {item!r}; expected NAME=PATH"
                    )
                name, path_s = item.split("=", 1)
                hyps[name.strip()] = Path(path_s.strip())
            rep = compare_topology_hypotheses_lovo(
                hyps,
                margin_px=args.margin_px,
                min_win_fraction=args.min_win_fraction,
            )
            md = format_topology_lovo_markdown(rep)
            if args.output_dir is not None:
                args.output_dir.mkdir(parents=True, exist_ok=True)
                (args.output_dir / "topology_lovo_report.json").write_text(
                    json.dumps(rep, indent=2, ensure_ascii=False) + "\n",
                    encoding="utf-8",
                )
                (args.output_dir / "topology_lovo_report.md").write_text(
                    md, encoding="utf-8"
                )
                print(args.output_dir / "topology_lovo_report.md")
            else:
                print(md)
        else:
            combined = compare_junction_vs_independent_lovo(
                args.session,
                junction_id=args.junction,
                output_dir=args.output_dir,
                margin_px=args.margin_px,
                min_win_fraction=args.min_win_fraction,
            )
            if args.output_dir is not None:
                print(combined["report_md_path"])
            else:
                print(combined["markdown"])
        return 0
    if args.command == "route-benchmark":
        import json
        from time import perf_counter

        import cv2

        from stem3d.core.curves.image_route_integration import (
            RouteIntegrationConfig,
            integrate_image_routes,
        )
        from stem3d.core.curves.image_routes import extract_complete_image_routes
        from stem3d.core.curves.orientation_routes import (
            DampedFeedbackConfig,
            diagnose_feedback_history,
            integrate_image_routes_damped,
        )
        from stem3d.io.image_route_session import _initialize_graph, _seed_mapping
        from stem3d.io.session import load_graph_session
        from stem3d.resources import DEMO_SESSION

        session_path = args.session if args.session is not None else DEMO_SESSION
        loaded = load_graph_session(str(session_path))
        raw, design = loaded["raw"], loaded["graph_spec"]
        seeds, spec = _seed_mapping(raw, design)
        images = {
            v["id"]: cv2.imread(
                str(session_path.parent / v["img"]), cv2.IMREAD_UNCHANGED
            )
            for v in raw["views"]
        }
        summary = {}
        for mode in ("isotropic", "orientation_lifted"):
            cfg = dict(spec["image_evidence_config"])
            if mode != "isotropic":
                cfg["route_method"] = mode
            t0 = perf_counter()
            ev = extract_complete_image_routes(images, seeds, cfg)
            t_ext = perf_counter() - t0
            init_g = _initialize_graph(design, ev, spec)
            t1 = perf_counter()
            res = integrate_image_routes(
                init_g,
                ev,
                RouteIntegrationConfig(max_outer_iterations=int(args.max_outer)),
            )
            t_int = perf_counter() - t1
            diag = diagnose_feedback_history(res.report["history"])
            summary[mode] = {
                "extract_seconds": round(t_ext, 3),
                "integrate_seconds": round(t_int, 3),
                "status": res.report["status"],
                "converged": res.report["converged"],
                "reconstructed_edges": res.report["reconstructed_edge_ids"],
                "shifts": [
                    round(float(h.get("geometry_shift_px") or 0.0), 4)
                    for h in res.report["history"]
                ],
                "diagnostics": diag.to_dict(),
            }
            print(
                f"[{mode}] status={res.report['status']} converged={res.report['converged']} "
                f"diag={diag.status} cycle={diag.cycle_detected}(T={diag.cycle_period}) "
                f"final_margin={diag.final_normalized_margin} final_shift={diag.final_geometry_shift_px}"
            )
            if args.damped:
                t2 = perf_counter()
                res_d = integrate_image_routes_damped(
                    init_g,
                    ev,
                    RouteIntegrationConfig(),
                    damping=DampedFeedbackConfig(
                        max_outer_iterations=max(8, int(args.max_outer))
                    ),
                )
                t_dmp = perf_counter() - t2
                diag_d = diagnose_feedback_history(res_d.report["history"])
                da = res_d.report["damping_audit"]
                summary[f"{mode}_damped"] = {
                    "extract_seconds": round(t_ext, 3),
                    "integrate_seconds": round(t_dmp, 3),
                    "status": res_d.report["status"],
                    "converged": res_d.report["converged"],
                    "reconstructed_edges": res_d.report["reconstructed_edge_ids"],
                    "shifts": [
                        round(float(h.get("geometry_shift_px") or 0.0), 4)
                        for h in res_d.report["history"]
                    ],
                    "damping_audit": da,
                    "diagnostics": diag_d.to_dict(),
                }
                print(
                    f"[{mode}+damped] status={res_d.report['status']} converged={res_d.report['converged']} "
                    f"rounds={len(res_d.report['history'])} mu={da['final_proximal_mu']} "
                    f"raw_margin={da['undamped_final_margin']} final_shift={diag_d.final_geometry_shift_px}"
                )
        if args.output_json is not None:
            args.output_json.parent.mkdir(parents=True, exist_ok=True)
            args.output_json.write_text(
                json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
        return 0
    if args.command == "seed":
        os.environ.setdefault("MPLBACKEND", "TkAgg")
        from stem3d.app.seed_editor import launch_seed_editor

        launch_seed_editor(args.source)
        return 0
    if args.command == "view3d":
        if args.napari:
            from stem3d.app.napari_bridge import open_in_napari

            open_in_napari(
                args.run,
                pixel_size_nm=args.pixel_size_nm,
                crystal_context_path=args.crystal_context,
            )
            return 0
        from stem3d.app.viewer_3d import (
            export_turntable_gif,
            render_network_3d_screenshot,
            show_network_3d,
        )
        from stem3d.io.crystal_context import load_display_context
        from stem3d.io.export_3d import load_reconstructed_network

        network = load_reconstructed_network(
            args.run,
            pixel_size_nm=args.pixel_size_nm,
            crystal_context_path=args.crystal_context,
        )
        ctx = (
            load_display_context(args.crystal_context) if args.crystal_context else None
        )
        if args.turntable_gif is not None:
            out = export_turntable_gif(
                network,
                args.turntable_gif,
                color_by=args.color_by,
                n_frames=args.gif_frames,
                fps=args.gif_fps,
                crystal_context=ctx,
            )
            print(out)
        elif args.screenshot is not None:
            out = render_network_3d_screenshot(
                network,
                args.screenshot,
                backend=args.backend,
                color_by=args.color_by,
                crystal_context=ctx,
            )
            print(out)
        else:
            show_network_3d(network, color_by=args.color_by, crystal_context=ctx)
        return 0
    if args.command == "doctor":
        import json
        import sys

        from stem3d.logging_utils import environment_report, format_doctor_report

        rep = environment_report(args.session)
        rendered = (
            json.dumps(rep, indent=2, ensure_ascii=False)
            if args.as_json
            else format_doctor_report(rep)
        )
        if args.output is not None:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(rendered + "\n", encoding="utf-8")
        if sys.stdout is not None:
            print(rendered)
        if "session_audit" in rep and not rep["session_audit"]["valid"]:
            return 2
        return 0
    if args.command == "support-bundle":
        from stem3d.logging_utils import create_support_bundle

        out = create_support_bundle(
            args.output,
            session_path=args.session,
            log_dir=args.log_dir,
        )
        print(out)
        return 0
    if args.command == "project":
        import json

        from stem3d.io.project_archive import (
            export_project_archive,
            import_project_archive,
            verify_project_archive,
        )

        if args.project_action == "save":
            out = export_project_archive(
                args.output,
                session_path=args.session,
                run_dir=args.run_dir,
                include_images=args.include_images,
                notes=args.notes,
            )
            print(out)
            return 0
        if args.project_action == "verify":
            audit = verify_project_archive(args.archive)
            if args.as_json:
                print(json.dumps(audit, indent=2, ensure_ascii=False))
            else:
                status = "VALID" if audit["valid"] else "INVALID"
                print(
                    f"Archive {args.archive}: {status} "
                    f"({audit['checked_files']} file(s) checked)"
                )
                for err in audit["errors"]:
                    print(f"  ERROR: {err}")
            return 0 if audit["valid"] else 2
        if args.project_action == "open":
            res = import_project_archive(
                args.archive, args.output_dir, verify=args.verify
            )
            print(res["session_path"] or res["extract_dir"])
            return 0
        return 2
    if args.command in {None, "gui"}:
        os.environ.setdefault("MPLBACKEND", "TkAgg")
        from stem3d.app.launcher import launch

        launch(getattr(args, "output_dir", None))
        return 0
    return 2
