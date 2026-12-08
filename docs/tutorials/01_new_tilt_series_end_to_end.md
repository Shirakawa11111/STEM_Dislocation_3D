# Tutorial 1: Reconstructing a New Multi-View STEM Tilt Series End-to-End

This walkthrough takes a brand-new tilt series (from raw TIFF frames, multi-page TIFF, MRC, or
vendor `.dm4`/`.emd`/`.ser` files) to a reconstructed 3-D dislocation network, leave-one-view-out
(LOVO) accuracy report, 3-D metrics, and scientific exports.

## 1. Check your installation

```bash
stem3d doctor
```

Verify that core packages are `OK` and check which optional readers (`tifffile`, `mrcfile`,
`rosettasciio`, `pyvista`) are available.

## 2. Import and align the tilt series (markerless COM-CL)

Prepare a plain-text angle list (`tilts.tlt`, one tilt angle in degrees per line, matching the
sorted frame order) or rely on embedded vendor metadata:

```bash
stem3d align-stack path/to/my_tilt_stack \
  --tilts path/to/tilts.tlt \
  --method com-cl \
  --tilt-axis 0.0 \
  --estimate-axis \
  --axis-feature auto \
  --output-dir projects/sample_A/aligned
```

- If your tilt span is wide (`>= 20°`) and the common-line peak is sharp (`HIGH_CONFIDENCE`),
  `stem3d` adopts the estimated tilt axis automatically.
- On narrow tilt spans (`< 20°`), `stem3d` prints a `LOW_CONFIDENCE_NARROW_TILT_RANGE` warning and
  safely preserves `--tilt-axis` unless you pass `--force-estimated-axis`.
- Output: aligned TIFF frames + `alignment_report.json` + `session_skeleton.json`.

## 3. Trace initial dislocation seeds interactively

```bash
stem3d seed projects/sample_A/aligned/session_skeleton.json
```

In the interactive **Seed Editor**:
1. Step through views with `←` / `→` and toggle ridge response with `R`.
2. Add curves with `+ Edge` (`open` for line segments, `closed` for periodic loops).
3. Left-click waypoints along a dark dislocation (it snaps live along ridges); right-click or press
   `Ctrl/Cmd+Z` to undo.
4. Click **Propagate all** to transfer the traced curve across all remaining tilt views with
   orthographic foreshortening, then inspect and tweak individual views as needed.
5. Click **Save session.json** (crash-safe `.autosave.json` is also updated automatically).

Validate your saved session before running:

```bash
stem3d doctor --session projects/sample_A/sample_A.session.json
```

## 4. Run the general arbitrary-N-view 3-D reconstruction

```bash
stem3d reconstruct projects/sample_A/sample_A.session.json \
  --output-dir projects/sample_A/runs \
  --route-method orientation_lifted \
  --max-outer 12 \
  --pixel-size-nm 0.45 \
  --foil-thickness-nm 140 \
  --thickness-sigma-nm 15 \
  --lattice bcc \
  --export-formats vtp,ca,opendis,graphml,swc
```

Output inside `projects/sample_A/runs/stem3d_run_<timestamp>/`:
- `workflow.html` — standalone offline interactive report (reprojections, 3-D curves, LOVO RMSE);
- `02_support_and_lovo/lovo_validation.json` — per-curve held-out reprojection RMSE;
- `03_metrics_and_exports/network_metrics_report.md` — calibrated curvature, torsion, planarity,
  density with 95% CI, and slip-system ranking;
- `03_metrics_and_exports/exports_3d/` — `.vtp`, `.ca`, `.opendis.json`, `.graphml`, `.swc`.

You can also run this entire workflow without the CLI from `stem3d gui` via **Import / Align →
Seed editor → Settings → Run workflow**.
