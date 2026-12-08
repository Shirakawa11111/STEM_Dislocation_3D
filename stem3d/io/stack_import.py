"""Multi-vendor electron microscopy tilt-series stack loader and IMOD parameter I/O.

Supports:
* Directories of 8-bit, 16-bit, or float32 TIFF / PNG / JPEG frames (with optional
  ``tilts.txt`` or IMOD ``.tlt`` angle lists);
* Multi-page TIFF stacks (via ``tifffile`` or OpenCV);
* MRC / ST electron tomography stacks (lazy-importing ``mrcfile``);
* Vendor EM formats (``.dm3``, ``.dm4``, ``.emd``, ``.ser``, ``.emi``) via
  optional lazy-imported ``rosettasciio``;
* IMOD ``.tlt`` (tilt angles) and ``.xf`` (per-frame 2-D affine alignment) files.

Every nominal pixel size or stage tilt read from file headers is explicitly tagged
``calibration_status = "NOMINAL_UNVERIFIED"`` to preserve ``stem3d``'s separation
between vendor metadata and certified experimental calibration.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from stem3d.io.tilts import load_tilts

_IMAGE_EXTS = frozenset({".tif", ".tiff", ".png", ".jpg", ".jpeg", ".bmp"})
_MRC_EXTS = frozenset({".mrc", ".st", ".ali", ".rec"})
_VENDOR_EXTS = frozenset({".dm3", ".dm4", ".emd", ".ser", ".emi"})


@dataclass
class TiltStack:
    """Loaded tilt-series stack with explicitly scoped nominal metadata."""

    frames: list[np.ndarray]
    tilt_angles_deg: np.ndarray
    frame_names: tuple[str, ...]
    frame_paths: tuple[str | None, ...]
    source_format: str
    nominal_pixel_size_nm: float | None = None
    nominal_tilt_axis_deg: float | None = None
    calibration_status: str = "NOMINAL_UNVERIFIED"
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def n_frames(self) -> int:
        return len(self.frames)

    @property
    def shape(self) -> tuple[int, int, int]:
        if not self.frames:
            return (0, 0, 0)
        h, w = self.frames[0].shape[:2]
        return (len(self.frames), h, w)


def _natural_key(path: Path) -> list[Any]:
    return [
        int(tok) if tok.isdigit() else tok.lower()
        for tok in re.split(r"(\d+)", path.name)
    ]


def _to_2d_float(image: np.ndarray) -> np.ndarray:
    arr = np.asarray(image)
    if arr.ndim == 3:
        if arr.shape[2] == 4:
            arr = cv2.cvtColor(arr, cv2.COLOR_BGRA2GRAY)
        elif arr.shape[2] == 3:
            arr = cv2.cvtColor(arr, cv2.COLOR_BGR2GRAY)
        else:
            arr = arr[..., 0]
    if arr.ndim != 2:
        raise ValueError(f"expected 2-D frame, got shape {arr.shape}")
    return arr.astype(np.float64, copy=False)


def load_imod_tlt(path: str | Path) -> np.ndarray:
    """Parse an IMOD ``.tlt`` file (one tilt angle in degrees per non-empty line)."""
    angles: list[float] = []
    for raw in Path(path).read_text(encoding="utf-8").splitlines():
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        angles.append(float(line.split()[0]))
    if not angles:
        raise ValueError(f"no tilt angles found in {path}")
    return np.asarray(angles, dtype=np.float64)


def load_imod_xf(path: str | Path) -> list[dict[str, Any]]:
    """Parse an IMOD ``.xf`` 2-D affine alignment file (``a11 a12 a21 a22 dx dy``)."""
    transforms: list[dict[str, Any]] = []
    for idx, raw in enumerate(Path(path).read_text(encoding="utf-8").splitlines()):
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        parts = [float(tok) for tok in line.split()]
        if len(parts) < 6:
            raise ValueError(f"invalid IMOD .xf row {idx + 1}: expected 6 floats")
        a11, a12, a21, a22, dx, dy = parts[:6]
        transforms.append(
            {
                "frame_index": len(transforms),
                "affine_2x2": [[a11, a12], [a21, a22]],
                "offset_xy": [dx, dy],
            }
        )
    if not transforms:
        raise ValueError(f"no transforms found in {path}")
    return transforms


def _load_angles_file(tilts_path: Path, frame_names: Sequence[str]) -> np.ndarray:
    suffix = tilts_path.suffix.lower()
    if suffix == ".tlt":
        return load_imod_tlt(tilts_path)
    entries = load_tilts(tilts_path)
    by_name = {Path(e.filename).name: float(e.tilt_deg) for e in entries}
    if all(name in by_name for name in frame_names):
        return np.asarray([by_name[name] for name in frame_names], dtype=np.float64)
    if len(entries) == len(frame_names):
        return np.asarray([float(e.tilt_deg) for e in entries], dtype=np.float64)
    raise ValueError(
        f"tilt file {tilts_path} has {len(entries)} entries, cannot match {len(frame_names)} frames"
    )


def _load_directory(
    directory: Path,
    tilts_path: Path | None,
    fallback_tilts: Sequence[float] | None,
) -> TiltStack:
    files = sorted(
        (
            p
            for p in directory.iterdir()
            if p.is_file() and p.suffix.lower() in _IMAGE_EXTS
        ),
        key=_natural_key,
    )
    if not files:
        raise FileNotFoundError(f"no supported image frames found in {directory}")
    frames: list[np.ndarray] = []
    for p in files:
        img = cv2.imread(str(p), cv2.IMREAD_UNCHANGED)
        if img is None:
            raise OSError(f"failed to read image frame {p}")
        frames.append(_to_2d_float(img))

    names = tuple(p.name for p in files)
    paths = tuple(str(p.resolve()) for p in files)

    resolved_tilts = tilts_path
    if resolved_tilts is None:
        for candidate in (directory / "tilts.txt", *sorted(directory.glob("*.tlt"))):
            if candidate.is_file():
                resolved_tilts = candidate
                break

    if resolved_tilts is not None:
        angles = _load_angles_file(resolved_tilts, names)
    elif fallback_tilts is not None:
        angles = np.asarray(fallback_tilts, dtype=np.float64)
    else:
        angles = np.full(len(frames), np.nan, dtype=np.float64)

    if len(angles) != len(frames):
        raise ValueError(
            f"tilt angle count ({len(angles)}) does not match frame count ({len(frames)})"
        )

    nominal_px = None
    nominal_axis = None
    meta: dict[str, Any] = {"directory": str(directory.resolve())}
    # Optional nominal metadata check for GMS/FEI embedded TIFFs
    if files[0].suffix.lower() in {".tif", ".tiff"}:
        try:
            from stem3d.io.microscope_metadata import read_embedded_metadata

            emb = read_embedded_metadata(files[0])
            nominal_px = emb.get("nominal_pixel_size_x_nm")
            meta["embedded_fei_metadata_available"] = True
            meta["embedded_fei_status"] = emb.get("status")
        except Exception:
            meta["embedded_fei_metadata_available"] = False

    return TiltStack(
        frames=frames,
        tilt_angles_deg=angles,
        frame_names=names,
        frame_paths=paths,
        source_format="image_directory",
        nominal_pixel_size_nm=nominal_px,
        nominal_tilt_axis_deg=nominal_axis,
        metadata=meta,
    )


def _load_multipage_tiff(
    path: Path,
    tilts_path: Path | None,
    fallback_tilts: Sequence[float] | None,
) -> TiltStack:
    try:
        import tifffile

        data = tifffile.imread(str(path))
    except ImportError:
        ok, pages = cv2.imreadmulti(str(path), flags=cv2.IMREAD_UNCHANGED)
        if not ok or not pages:
            raise OSError(f"cannot read multi-page TIFF {path}") from None
        data = np.stack([_to_2d_float(p) for p in pages], axis=0)

    arr = np.asarray(data)
    if arr.ndim == 2:
        frames = [_to_2d_float(arr)]
    elif arr.ndim == 3:
        frames = [_to_2d_float(arr[i]) for i in range(arr.shape[0])]
    elif arr.ndim == 4:
        frames = [_to_2d_float(arr[i]) for i in range(arr.shape[0])]
    else:
        raise ValueError(f"unsupported TIFF array dimensionality: {arr.shape}")

    names = tuple(f"{path.stem}_{i:04d}.tif" for i in range(len(frames)))
    if tilts_path is not None:
        angles = _load_angles_file(tilts_path, names)
    elif fallback_tilts is not None:
        angles = np.asarray(fallback_tilts, dtype=np.float64)
    else:
        angles = np.full(len(frames), np.nan, dtype=np.float64)
    if len(angles) != len(frames):
        raise ValueError("tilt angle count does not match TIFF stack frame count")

    return TiltStack(
        frames=frames,
        tilt_angles_deg=angles,
        frame_names=names,
        frame_paths=tuple(str(path.resolve()) for _ in frames),
        source_format="multipage_tiff",
        metadata={"source_file": str(path.resolve())},
    )


def _load_mrc(
    path: Path,
    tilts_path: Path | None,
    fallback_tilts: Sequence[float] | None,
) -> TiltStack:
    try:
        import mrcfile
    except ImportError as exc:
        raise ImportError(
            "Reading .mrc/.st files requires the optional 'mrcfile' package: "
            "pip install mrcfile"
        ) from exc

    with mrcfile.open(str(path), permissive=True) as mrc:
        data = np.asarray(mrc.data)
        if data.ndim == 2:
            frames = [_to_2d_float(data)]
        elif data.ndim == 3:
            frames = [_to_2d_float(data[i]) for i in range(data.shape[0])]
        else:
            raise ValueError(f"unsupported MRC stack shape: {data.shape}")

        voxel_x_angstrom = (
            float(mrc.voxel_size.x) if mrc.voxel_size is not None else 0.0
        )
        nominal_px_nm = voxel_x_angstrom / 10.0 if voxel_x_angstrom > 0 else None
        nominal_axis = None
        ext_angles = None
        try:
            if mrc.extended_header is not None and len(mrc.extended_header) >= len(
                frames
            ):
                names_ext = mrc.extended_header.dtype.names or ()
                if "Alpha tilt" in names_ext:
                    ext_angles = np.asarray(
                        mrc.extended_header["Alpha tilt"][: len(frames)],
                        dtype=np.float64,
                    )
                if "Tilt axis angle" in names_ext:
                    nominal_axis = float(mrc.extended_header["Tilt axis angle"][0])
        except Exception:
            ext_angles = None

    names = tuple(f"{path.stem}_{i:04d}.mrc" for i in range(len(frames)))
    if tilts_path is not None:
        angles = _load_angles_file(tilts_path, names)
    elif fallback_tilts is not None:
        angles = np.asarray(fallback_tilts, dtype=np.float64)
    elif ext_angles is not None:
        angles = ext_angles
    else:
        angles = np.full(len(frames), np.nan, dtype=np.float64)

    return TiltStack(
        frames=frames,
        tilt_angles_deg=angles,
        frame_names=names,
        frame_paths=tuple(str(path.resolve()) for _ in frames),
        source_format="mrc",
        nominal_pixel_size_nm=nominal_px_nm,
        nominal_tilt_axis_deg=nominal_axis,
        metadata={"source_file": str(path.resolve())},
    )


def _load_vendor_rosettasciio(
    path: Path,
    tilts_path: Path | None,
    fallback_tilts: Sequence[float] | None,
) -> TiltStack:
    try:
        import importlib

        from rsciio import IO_PLUGINS
    except ImportError as exc:
        raise ImportError(
            f"Reading {path.suffix} vendor EM files requires 'rosettasciio': "
            "pip install 'stem3d[metadata]'"
        ) from exc

    ext = path.suffix.lower().lstrip(".")
    reader_mod = None
    reader_name = None
    for plugin in IO_PLUGINS:
        exts = {e.lower().lstrip(".") for e in plugin.get("file_extensions", ())}
        if ext in exts:
            reader_mod = importlib.import_module(plugin["api"])
            reader_name = plugin.get("name", ext)
            break
    if reader_mod is None:
        raise ValueError(f"no RosettaSciIO plugin supports extension '.{ext}'")

    signals = reader_mod.file_reader(str(path))
    if not signals:
        raise ValueError(f"no image data returned by RosettaSciIO for {path}")
    sig = signals[0]
    data = np.asarray(sig["data"])
    if data.ndim == 2:
        frames = [_to_2d_float(data)]
    elif data.ndim == 3:
        frames = [_to_2d_float(data[i]) for i in range(data.shape[0])]
    else:
        raise ValueError(f"unsupported vendor signal dimensionality: {data.shape}")

    nominal_px_nm = None
    for ax in sig.get("axes", ()):
        units = str(ax.get("units", "")).lower()
        scale = ax.get("scale")
        if scale is not None and units in {"nm", "nanometer", "nanometers"}:
            nominal_px_nm = float(scale)
            break
        if scale is not None and units in {"um", "µm", "micrometer"}:
            nominal_px_nm = float(scale) * 1000.0
            break
        if scale is not None and units in {"m", "meter"}:
            nominal_px_nm = float(scale) * 1e9
            break

    names = tuple(f"{path.stem}_{i:04d}.tif" for i in range(len(frames)))
    if tilts_path is not None:
        angles = _load_angles_file(tilts_path, names)
    elif fallback_tilts is not None:
        angles = np.asarray(fallback_tilts, dtype=np.float64)
    else:
        angles = np.full(len(frames), np.nan, dtype=np.float64)

    return TiltStack(
        frames=frames,
        tilt_angles_deg=angles,
        frame_names=names,
        frame_paths=tuple(str(path.resolve()) for _ in frames),
        source_format=f"rosettasciio:{reader_name}",
        nominal_pixel_size_nm=nominal_px_nm,
        metadata={"source_file": str(path.resolve()), "reader": reader_name},
    )


def load_tilt_stack(
    source: str | Path,
    *,
    tilts_path: str | Path | None = None,
    fallback_tilts: Sequence[float] | None = None,
) -> TiltStack:
    """Load an electron-microscopy tilt series from a directory or stack file."""
    path = Path(source)
    tpath = Path(tilts_path) if tilts_path is not None else None
    if path.is_dir():
        return _load_directory(path, tpath, fallback_tilts)
    if not path.is_file():
        raise FileNotFoundError(f"tilt stack source not found: {path}")
    suffix = path.suffix.lower()
    if suffix in {".tif", ".tiff"}:
        return _load_multipage_tiff(path, tpath, fallback_tilts)
    if suffix in _MRC_EXTS:
        return _load_mrc(path, tpath, fallback_tilts)
    if suffix in _VENDOR_EXTS:
        return _load_vendor_rosettasciio(path, tpath, fallback_tilts)
    raise ValueError(f"unsupported tilt stack format: {path.suffix!r}")


class LazyTiltStack:
    """Memory-bounded on-demand tilt-series reader with LRU frame caching.

    Designed for large 2K×2K and 4K×4K float32 STEM tilt series (30–60+ views)
    where eagerly loading every frame into RAM as float64 can exceed several
    gigabytes. Holds at most ``max_cached_frames`` decoded frames in memory at
    any time while exposing a sequence-like interface (``len(stack)``,
    ``stack[i]``).
    """

    def __init__(
        self,
        n_frames: int,
        frame_loader: Any,
        tilt_angles_deg: np.ndarray,
        frame_names: tuple[str, ...],
        frame_paths: tuple[str | None, ...],
        source_format: str,
        *,
        nominal_pixel_size_nm: float | None = None,
        nominal_tilt_axis_deg: float | None = None,
        max_cached_frames: int = 8,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        from collections import OrderedDict

        self.n_frames = int(n_frames)
        self._loader = frame_loader
        self.tilt_angles_deg = np.asarray(tilt_angles_deg, dtype=np.float64)
        self.frame_names = tuple(frame_names)
        self.frame_paths = tuple(frame_paths)
        self.source_format = str(source_format)
        self.nominal_pixel_size_nm = nominal_pixel_size_nm
        self.nominal_tilt_axis_deg = nominal_tilt_axis_deg
        self.calibration_status = "NOMINAL_UNVERIFIED"
        self.max_cached_frames = max(1, int(max_cached_frames))
        self.metadata = dict(metadata or {})
        self._cache: OrderedDict[int, np.ndarray] = OrderedDict()

    def __len__(self) -> int:
        return self.n_frames

    def __getitem__(self, idx: int) -> np.ndarray:
        i = int(idx)
        if i < 0:
            i += self.n_frames
        if not 0 <= i < self.n_frames:
            raise IndexError(
                f"frame index {idx} out of range for {self.n_frames} frames"
            )
        if i in self._cache:
            self._cache.move_to_end(i)
            return self._cache[i]
        frame = np.asarray(self._loader(i))
        self._cache[i] = frame
        while len(self._cache) > self.max_cached_frames:
            self._cache.popitem(last=False)
        return frame

    @property
    def cached_frame_count(self) -> int:
        return len(self._cache)

    def estimate_cached_mb(self) -> float:
        return float(sum(arr.nbytes for arr in self._cache.values())) / (
            1024.0 * 1024.0
        )

    def clear_cache(self) -> None:
        self._cache.clear()

    def materialize(self) -> TiltStack:
        """Load all frames into an eager :class:`TiltStack`."""
        return TiltStack(
            frames=[self[i] for i in range(self.n_frames)],
            tilt_angles_deg=self.tilt_angles_deg.copy(),
            frame_names=self.frame_names,
            frame_paths=self.frame_paths,
            source_format=self.source_format,
            nominal_pixel_size_nm=self.nominal_pixel_size_nm,
            nominal_tilt_axis_deg=self.nominal_tilt_axis_deg,
            metadata=dict(self.metadata),
        )


def open_lazy_tilt_stack(
    source: str | Path,
    *,
    tilts_path: str | Path | None = None,
    fallback_tilts: Sequence[float] | None = None,
    max_cached_frames: int = 8,
) -> LazyTiltStack:
    """Open a tilt-series directory or multi-page TIFF/MRC stack lazily."""
    path = Path(source)
    tpath = Path(tilts_path) if tilts_path is not None else None

    if path.is_dir():
        files = sorted(
            (
                p
                for p in path.iterdir()
                if p.is_file() and p.suffix.lower() in _IMAGE_EXTS
            ),
            key=_natural_key,
        )
        if not files:
            raise FileNotFoundError(f"no image frames found in {path}")
        names = tuple(p.name for p in files)
        if tpath is None:
            for cand in ("tilts.txt", f"{path.name}.tlt"):
                if (path / cand).is_file():
                    tpath = path / cand
                    break
        if tpath is not None:
            angles = _load_angles_file(tpath, names)
        elif fallback_tilts is not None:
            angles = np.asarray(fallback_tilts, dtype=np.float64)
        else:
            angles = np.full(len(files), np.nan, dtype=np.float64)

        def _load_dir_frame(i: int) -> np.ndarray:
            arr = cv2.imread(str(files[i]), cv2.IMREAD_UNCHANGED)
            if arr is None:
                raise OSError(f"cannot read image frame {files[i]}")
            return arr

        return LazyTiltStack(
            n_frames=len(files),
            frame_loader=_load_dir_frame,
            tilt_angles_deg=angles,
            frame_names=names,
            frame_paths=tuple(str(p.resolve()) for p in files),
            source_format="image_directory_lazy",
            max_cached_frames=max_cached_frames,
            metadata={"source_dir": str(path.resolve())},
        )

    if path.is_file() and path.suffix.lower() in {".tif", ".tiff"}:
        try:
            import tifffile

            with tifffile.TiffFile(str(path)) as tf:
                n_pages = len(tf.pages)
            if n_pages >= 2:
                names = tuple(f"{path.stem}_{i:04d}.tif" for i in range(n_pages))
                if tpath is not None:
                    angles = _load_angles_file(tpath, names)
                elif fallback_tilts is not None:
                    angles = np.asarray(fallback_tilts, dtype=np.float64)
                else:
                    angles = np.full(n_pages, np.nan, dtype=np.float64)

                def _load_tiff_page(i: int) -> np.ndarray:
                    with tifffile.TiffFile(str(path)) as tf_inner:
                        return np.asarray(tf_inner.pages[i].asarray())

                return LazyTiltStack(
                    n_frames=n_pages,
                    frame_loader=_load_tiff_page,
                    tilt_angles_deg=angles,
                    frame_names=names,
                    frame_paths=tuple(str(path.resolve()) for _ in range(n_pages)),
                    source_format="multipage_tiff_lazy",
                    max_cached_frames=max_cached_frames,
                    metadata={"source_file": str(path.resolve())},
                )
        except ImportError:
            pass

    # Fallback: wrap eager load_tilt_stack cleanly
    eager = load_tilt_stack(
        source, tilts_path=tilts_path, fallback_tilts=fallback_tilts
    )
    return LazyTiltStack(
        n_frames=eager.n_frames,
        frame_loader=lambda i: eager.frames[i],
        tilt_angles_deg=eager.tilt_angles_deg,
        frame_names=eager.frame_names,
        frame_paths=eager.frame_paths,
        source_format=eager.source_format,
        nominal_pixel_size_nm=eager.nominal_pixel_size_nm,
        nominal_tilt_axis_deg=eager.nominal_tilt_axis_deg,
        max_cached_frames=max_cached_frames,
        metadata=dict(eager.metadata),
    )


__all__ = [
    "LazyTiltStack",
    "TiltStack",
    "load_imod_tlt",
    "load_imod_xf",
    "load_tilt_stack",
    "open_lazy_tilt_stack",
]
