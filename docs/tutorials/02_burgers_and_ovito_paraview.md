# Tutorial 2: Multi-Beam g·b = 0 Burgers Certification & OVITO / ParaView Interop

Reconstructing 3-D dislocation geometry from bright-field STEM establishes spatial trajectories,
not Burgers vectors. When you record complementary two-beam / multi-beam diffraction-contrast
images under known diffraction vectors `g`, `stem3d burgers` certifies `±b`, computes pointwise
screw/mixed/edge character along every 3-D curve, and writes certified Burgers vectors directly
into OVITO `.ca` and ParaView `.vtp`.

## 1. Create a visibility table JSON

For each reconstructed curve ID, list the observed diffraction vectors `g` (3-index `[h, k, l]`
for BCC/FCC or 4-index Miller-Bravais `[h, k, i, l]` for HCP) and their contrast state
(`"visible"`, `"invisible"`, or `"weak"`):

```json
{
  "C01": [
    {"g": [1, -1, 0], "visibility": "invisible", "label": "g1"},
    {"g": [1, 0, -1], "visibility": "invisible", "label": "g2"},
    {"g": [1, 1, 0],  "visibility": "visible",   "label": "g3"}
  ],
  "C02": [
    {"g": [1, -1, 0], "visibility": "invisible"}
  ]
}
```

For HCP alloys (e.g. Ti, Zr, Mg), use 4-index vectors (`h + k + i = 0`):

```json
{
  "D_basal": [
    {"g": [0, 0, 0, 2],  "visibility": "invisible"},
    {"g": [1, -1, 0, 0], "visibility": "invisible"},
    {"g": [1, 0, -1, 0], "visibility": "visible"}
  ]
}
```

## 2. Run Burgers vector certification and character analysis

```bash
stem3d burgers runs/stem3d_run_<timestamp> \
  --visibility-table visibility.json \
  --lattice bcc \
  --crystal-context stem3d/data/protocols/mo_crystal_display.json \
  --lattice-constant 0.3147 \
  --export-formats vtp,ca,opendis \
  --output-dir runs/burgers_certified
```

Inspect `runs/burgers_certified/burgers_report.md`:
- **`C01`** (`CERTIFIED_UNIQUE`, `1/2[1 1 1]`): reports length-weighted screw (`≤ 20°`), mixed
  (`20°–70°`), and edge (`≥ 70°`) fractions plus mean glide-plane normal `b × u`.
- **`C02`** (`AMBIGUOUS_MULTIPLE_CANDIDATES`): remains uncertified (`(0, 0, 0)` in exports) and
  lists the exact **next distinguishing `g` vectors** to acquire on the microscope.

## 3. Visualize certified networks in OVITO and ParaView

- **OVITO**: Open `exports_certified/dislocations.ca`. OVITO automatically recognizes certified
  Burgers families (`1/2<111>`, `<100>`, `1/2<110>`, `<a>`, `<c+a>`) while keeping uncertified
  curves honestly labeled as `Other (0, 0, 0)`.
- **ParaView / PyVista**: Open `exports_certified/dislocations.vtp`, apply a **Tube** filter, and
  color by `character_angle_deg` (`0°` = pure screw, `90°` = pure edge, `-1` = uncertified) or
  `curvature` / `torsion`.
