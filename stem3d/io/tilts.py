"""tilts.txt parsing and validation.

Format: ``<filename> <tilt_deg> [phi_deg]`` per line; ``#`` starts a comment.
``validate_tilts`` checks mechanical tilt limits and duplicate filenames.
"""

from __future__ import annotations

import dataclasses


@dataclasses.dataclass(frozen=True)
class TiltEntry:
    filename: str
    tilt_deg: float
    phi_deg: float = 0.0


def load_tilts(path: str) -> list[TiltEntry]:
    entries: list[TiltEntry] = []
    with open(path, encoding="utf-8", errors="replace") as fh:
        for line in fh:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            if len(parts) < 2:
                continue
            try:
                tilt = float(parts[1])
                phi = float(parts[2]) if len(parts) > 2 else 0.0
            except ValueError:
                continue
            entries.append(TiltEntry(parts[0], tilt, phi))
    return entries


def validate_tilts(entries: list[TiltEntry], mech_limit_deg: float = 70.0) -> list[str]:
    """Return human-readable issues (empty list = clean)."""
    issues: list[str] = []
    beyond = [e for e in entries if abs(e.tilt_deg) > mech_limit_deg]
    if beyond:
        issues.append(
            f"{len(beyond)} rows exceed the ±{mech_limit_deg:.0f}° mechanical limit "
            f"(first: {beyond[0].filename} @ {beyond[0].tilt_deg:.1f}°)"
        )
    seen = set()
    dupes = 0
    for e in entries:
        if e.filename in seen:
            dupes += 1
        seen.add(e.filename)
    if dupes:
        issues.append(f"{dupes} duplicate filenames")
    return issues


def header_verified(path: str) -> bool:
    """True when the file header carries a human-verification marker."""
    head = open(path, encoding="utf-8", errors="replace").read(2000)
    low = head.lower()
    return "verified" in low and "verify and edit" not in low
