# STEM Dislocation 3D Reconstruction (`stem3d`)

[![CI](https://github.com/Shirakawa11111/STEM_Dislocation_3D/actions/workflows/ci.yml/badge.svg)](https://github.com/Shirakawa11111/STEM_Dislocation_3D/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

`stem3d` is an English desktop application and Python package for **three-dimensional curve reconstruction, correspondence and connectivity diagnostics, and 3-D visualization/export** of partially visible dislocations from sparse-tilt scanning transmission electron microscopy (STEM) images.

Companion software repository for the manuscript:
> **Three-dimensional reconstruction of partially visible dislocations in molybdenum from sparse-tilt bright-field STEM images**  
> Jingkai Bo, Yifang Zhao, Hongye Gao, Tatsuya Morikawa, Satoshi Hata, and Xiao-Wen Lei

---

## Bundled Dataset & Scope

This repository distributes the **English software (`stem3d`)** together with the **eight-view single-crystal molybdenum (Mo) bright-field STEM tilt series** (`stem3d/data/mo_demo/33.tif`–`40.tif`, relative tilt angles −6° to +8° in 2° increments, `g = 200` condition) and its workflow session (`stem3d/data/protocols/mo_complete_image_routes.session.json`).

- **What bright-field STEM curve reconstruction determines**: 3-D curve trajectories in image-pixel coordinates (or calibrated coordinates when specimen scale is supplied), shared-domain handling of partially visible segments, joint path-to-curve assignment with overlap-capacity constraints, periodic phase-shift diagnostics, and fixed-split leave-one-view-out (LOVO) projection comparisons.
- **Methodological boundaries**: Reconstructing 3-D spatial trajectories from a single bright-field diffraction condition does not by itself determine Burgers vectors, volumetric dislocation density without foil-thickness measurements, or physical junction reactions versus closely passing lines. Auxiliary utilities included in `stem3d` (such as multi-beam `g·b = 0` visibility bookkeeping, tilt-stack pre-alignment, and calibrated 3-D exports) require corresponding user-supplied multi-beam observations and independent microscope/specimen calibration.
- **Full manuscript reproduction archives**: The complete study scripts, synthetic benchmarks, aluminum tilt series, Mo acquisition records, and checksum manifests are provided directly as **Supplementary Code 1** and **Supplementary Data 1–3** with the manuscript.

---

## Overview

### 1. Eight-View Mo BF-STEM Workflow

![Workflow on the Mo example](docs/figures/workflow_overview.png)

**Figure 1.** Eight-view Mo BF-STEM workflow (−6° to +8°): (a) input tilt series (`33.tif`–`40.tif`), (b) ridge line response, (c) joint route-to-curve source assignment, (d) reconstructed continuous 3-D splines (dashed segments indicate unsupported parameter intervals), (e) +8° view reprojection, and (f) leave-one-view-out (LOVO) hypothesis comparisons.

### 2. English Desktop Workstation & Offline HTML Report

![Desktop window](docs/figures/desktop_window.png)

**Figure 2.** English desktop interface (`stem3d gui`): tilt-view and 3-D curve inspection, layered evidence status table, network geometry summary, interactive **Seed Editor**, **Topology LOVO** runner, optional **3D PyVista** viewer, and 3-D export menu.

![Offline report](docs/figures/report_reprojection.png)

**Figure 3.** Self-contained offline HTML report (`workflow.html`) generated after a run: interactive multi-view reprojections, 3-D Three.js curve viewer, LOVO diagnostics, and status summaries requiring no network connection.

### 3. Interactive Seed Authoring & 3-D Curve Inspection

![Interactive seed editor and 3-D visualization](docs/figures/seed_editor_and_3d_viewer.png)

**Figure 4.** (a)–(b) Interactive **Seed Editor** for tracing waypoints, ROI clipping, ridge-assisted snapping, and multi-view seed propagation. (c)–(e) 3-D curve rendering colored by object ID, Frenet curvature $\kappa$, and absolute Frenet torsion $|\tau|$.

---

## Installation

Requires **Python 3.10+** (tested on Python 3.10 and 3.12 across macOS, Windows, and Linux).

### macOS / Linux

```bash
# On Ubuntu/Debian Linux, ensure Tk is available for the desktop GUI:
# sudo apt-get update && sudo apt-get install -y python3-tk libgl1 libxrender1

git clone https://github.com/Shirakawa11111/STEM_Dislocation_3D.git
cd STEM_Dislocation_3D
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r requirements.txt .

# Optional extras (PyVista 3-D viewer, .mrc/.dm4/.emd/.ser EM readers, NetworkX, BM3D):
python3 -m pip install -e ".[all]"
stem3d doctor
```

<details>
<summary>Exact Conda environment used for the Mo reference digest (macOS arm64)</summary>

```bash
conda create -n stem3d --file environment/conda-osx-arm64.txt
conda activate stem3d
python -m pip install --no-deps -r environment/pip-osx-arm64.txt
python -m pip install --no-deps .
stem3d demo --output-dir runs
stem3d verify runs/mo_workflow_*
```
</details>

### Windows (PowerShell)

```powershell
git clone https://github.com/Shirakawa11111/STEM_Dislocation_3D.git
cd STEM_Dislocation_3D
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt .
python -m pip install -e ".[all]"
stem3d doctor
```

---

## Quick Start

### Desktop GUI

```bash
stem3d gui
```

1. **Reproduce the bundled Mo example**: choose **Open → Load bundled Mo demo**, then click **Run workflow** to run the 8-view Mo reconstruction and inspect the 3-D curves, layered status table, and offline HTML report.
2. **Process a custom tilt series**: click **Import / Align** to load a tilt stack and angle list → trace or refine initial 2-D seeds in **Seed Editor** → configure reconstruction options in **Settings** → click **Run workflow**.
3. **Export 3-D curves**: use **Export** to save 3-D polylines and attributes to ParaView/VTK (`.vtp`), OVITO (`.ca`), OpenDiS (`.opendis.json`), GraphML (`.graphml`), or SWC (`.swc`), or package a self-contained `.stem3dproj` archive.

### Command-Line Interface

```bash
# Run the bundled 8-view Mo BF-STEM workflow and compare against the stored reference
stem3d demo --output-dir runs
stem3d verify runs/mo_workflow_<timestamp>

# Check environment health and validate a session JSON file
stem3d doctor --session stem3d/data/protocols/mo_complete_image_routes.session.json

# Pre-align an unaligned tilt stack and generate a starter session skeleton
stem3d align-stack stack_dir/ --tilts tilts.tlt --output-dir aligned

# Reconstruct a custom session JSON and export 3-D formats
stem3d reconstruct my_session.json --output-dir runs --export-formats vtp,ca,opendis,graphml,swc

# Run leave-one-view-out connectivity comparisons on a session
stem3d topology-lovo my_session.json --output-dir lovo_out

# Export an existing run to external 3-D visualization formats
stem3d export runs/<run> --formats vtp,ca,opendis,graphml,swc --output-dir exports_3d
```

---

## Repository Layout

- `stem3d/` — Core Python solver, IO schemas, workflows, CLI (`stem3d.cli`), and CustomTkinter desktop GUI (`stem3d.app`).
- `stem3d/data/mo_demo/` — Bundled 8-view Mo BF-STEM tilt series (`33.tif`–`40.tif`).
- `stem3d/data/protocols/` — Bundled Mo workflow session (`mo_complete_image_routes.session.json`), crystal display context, and endpoint observability policy.
- `stem3d/data/reference/` — Stored reference summary (`mo_demo_reference.json`) used by `stem3d verify`.
- `stem3d/data/templates/` — Offline HTML report template and bundled open-source JS/CSS libraries (Three.js, D3, Lucide).
- `docs/tutorials/` — Step-by-step guides for [processing a new tilt series](docs/tutorials/01_new_tilt_series_end_to_end.md) and [multi-beam Burgers bookkeeping & OVITO/ParaView export](docs/tutorials/02_burgers_and_ovito_paraview.md).
- `environment/` & `packaging/` — Locked macOS arm64 Conda/pip environment files and PyInstaller desktop bundle specs.
- `tests/` — Automated unit and integration test suite (`pytest`).

---

## Citation & License

- **Citation**: Please cite the accompanying manuscript and software using [`CITATION.cff`](CITATION.cff) (or GitHub's **Cite this repository** button).
- **License**: Released under the [MIT License](LICENSE). Bundled viewer libraries under `stem3d/data/templates/vendor/` retain their respective MIT/ISC/BSD licenses.
