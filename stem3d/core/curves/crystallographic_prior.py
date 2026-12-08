"""Crystallographic geometry and incomplete Nye-tensor priors.

The routines in this module reduce a reconstruction search space; they do not
replace image evidence.  ``orientation_crystal_to_sample`` maps crystal-frame
column vectors into the sample frame.  A reconstructed line can be ranked
against crystallographic slip planes without using extinction, but the Burgers
vector and slip-system identity generally remain ambiguous.

The Nye decomposition follows ``alpha = sum rho * b outer l``.  It reports the
rank and nullity of the selected component system; a non-zero nullity means the
decomposition is not unique.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from itertools import permutations, product

import numpy as np
from scipy.optimize import linprog


def _unit(value: Sequence[float], label: str) -> np.ndarray:
    array = np.asarray(value, dtype=np.float64)
    if array.shape != (3,) or not np.all(np.isfinite(array)):
        raise ValueError(f"{label} must be a finite 3-vector")
    norm = float(np.linalg.norm(array))
    if norm <= 1.0e-12:
        raise ValueError(f"{label} must be non-zero")
    return array / norm


def _orientation(value: Sequence[Sequence[float]]) -> np.ndarray:
    matrix = np.asarray(value, dtype=np.float64)
    if matrix.shape != (3, 3) or not np.all(np.isfinite(matrix)):
        raise ValueError("orientation_crystal_to_sample must be finite 3x3")
    if not np.allclose(matrix.T @ matrix, np.eye(3), atol=1.0e-6):
        raise ValueError("orientation_crystal_to_sample must be orthonormal")
    if not np.isclose(np.linalg.det(matrix), 1.0, atol=1.0e-6):
        raise ValueError("orientation_crystal_to_sample must be a proper rotation")
    return matrix


def _canonical_integer_direction(value: Iterable[int]) -> tuple[int, int, int]:
    vector = np.asarray(tuple(value), dtype=int)
    nonzero = np.abs(vector[vector != 0])
    if not len(nonzero):
        raise ValueError("Miller direction cannot be zero")
    divisor = int(np.gcd.reduce(nonzero))
    vector = vector // max(divisor, 1)
    first = int(np.flatnonzero(vector)[0])
    if vector[first] < 0:
        vector = -vector
    return tuple(int(item) for item in vector)


def _family(seed: tuple[int, int, int]) -> tuple[tuple[int, int, int], ...]:
    output = set()
    for permutation in set(permutations(seed)):
        for signs in product((-1, 1), repeat=3):
            output.add(
                _canonical_integer_direction(
                    item * sign for item, sign in zip(permutation, signs)
                )
            )
    return tuple(sorted(output))


@dataclass(frozen=True)
class SlipSystem:
    system_id: str
    lattice: str
    plane_family: str
    burgers_family: str
    plane_normal_crystal: tuple[float, float, float]
    burgers_crystal: tuple[float, float, float]

    @property
    def plane_normal_unit(self) -> np.ndarray:
        return _unit(self.plane_normal_crystal, "slip-plane normal")

    @property
    def burgers_unit(self) -> np.ndarray:
        return _unit(self.burgers_crystal, "Burgers vector")

    def to_dict(self) -> dict:
        return {
            "system_id": self.system_id,
            "lattice": self.lattice,
            "plane_family": self.plane_family,
            "burgers_family": self.burgers_family,
            "plane_normal_crystal": list(self.plane_normal_crystal),
            "burgers_crystal": list(self.burgers_crystal),
        }


def _systems(
    lattice: str,
    plane_family: str,
    plane_seed: tuple[int, int, int],
    burgers_family: str,
    burgers_seed: tuple[int, int, int],
    burgers_scale: float,
) -> tuple[SlipSystem, ...]:
    planes = _family(plane_seed)
    burgers = _family(burgers_seed)
    output = []
    for plane in planes:
        for direction in burgers:
            if int(np.dot(plane, direction)) != 0:
                continue
            scaled = tuple(float(burgers_scale * item) for item in direction)
            output.append(
                SlipSystem(
                    system_id=(
                        f"{lattice}:{plane_family}{plane}:{burgers_family}{direction}"
                    ),
                    lattice=lattice,
                    plane_family=plane_family,
                    burgers_family=burgers_family,
                    plane_normal_crystal=plane,
                    burgers_crystal=scaled,
                )
            )
    return tuple(output)


def fcc_slip_systems() -> tuple[SlipSystem, ...]:
    """Return the 12 sign-canonical FCC {111}<110> systems."""

    return _systems("fcc", "{111}", (1, 1, 1), "1/2<110>", (1, 1, 0), 0.5)


def bcc_slip_systems(
    plane_families: Sequence[str] = ("{110}", "{112}", "{123}"),
) -> tuple[SlipSystem, ...]:
    """Return sign-canonical BCC 1/2<111> systems for selected families."""

    definitions = {
        "{110}": (1, 1, 0),
        "{112}": (1, 1, 2),
        "{123}": (1, 2, 3),
    }
    unknown = set(plane_families) - set(definitions)
    if unknown:
        raise ValueError(f"unsupported BCC plane families: {sorted(unknown)}")
    output = []
    for family in plane_families:
        output.extend(
            _systems("bcc", family, definitions[family], "1/2<111>", (1, 1, 1), 0.5)
        )
    return tuple(output)


def hcp_plane_to_cartesian(
    hkil: tuple[int, int, int, int], c_over_a: float = 1.587
) -> tuple[float, float, float]:
    """Convert 4-index HCP Miller-Bravais plane ``(h, k, i, l)`` to Cartesian normal."""
    h, k, i, l_idx = (int(v) for v in hkil)
    if h + k + i != 0:
        raise ValueError(
            f"HCP Miller-Bravais indices must satisfy h + k + i = 0, got {hkil}"
        )
    if c_over_a <= 0.0:
        raise ValueError("c_over_a must be positive")
    return (float(h), float(h + 2 * k) / math.sqrt(3.0), float(l_idx) / float(c_over_a))


def hcp_direction_to_cartesian(
    uvtw: tuple[int, int, int, int],
    c_over_a: float = 1.587,
    *,
    scale: float = 1.0,
) -> tuple[float, float, float]:
    """Convert 4-index HCP direction ``scale * [u, v, t, w]`` to Cartesian vector (units of a)."""
    u, v, t, w = (int(x) for x in uvtw)
    if u + v + t != 0:
        raise ValueError(
            f"HCP direction indices must satisfy u + v + t = 0, got {uvtw}"
        )
    if c_over_a <= 0.0:
        raise ValueError("c_over_a must be positive")
    s = float(scale)
    return (
        s * 1.5 * float(u),
        s * (math.sqrt(3.0) / 2.0) * float(u + 2 * v),
        s * float(c_over_a) * float(w),
    )


def _hcp_unique_hkil(
    seed: tuple[int, int, int, int],
) -> tuple[tuple[int, int, int, int], ...]:
    """Generate sign-canonical hexagonal-symmetry equivalents of ``(h, k, i, l)``."""
    h, k, i, l_idx = seed
    if h + k + i != 0:
        raise ValueError("seed must satisfy h + k + i = 0")
    canonical: set[tuple[int, int, int, int]] = set()
    for a, b, c in set(permutations((h, k, i))):
        for s_basal in (-1, 1):
            for s_l in (-1, 1):
                vec = [s_basal * a, s_basal * b, s_basal * c, s_l * l_idx]
                for item in vec:
                    if item != 0:
                        if item < 0:
                            vec = [-x for x in vec]
                        break
                canonical.add((vec[0], vec[1], vec[2], vec[3]))
    return tuple(sorted(canonical))


def hcp_slip_systems(
    plane_families: Sequence[str] = (
        "basal",
        "prismatic",
        "pyramidal_a",
        "pyramidal_ca",
    ),
    *,
    c_over_a: float = 1.587,
) -> tuple[SlipSystem, ...]:
    """Return sign-canonical HCP slip systems in orthogonal Cartesian crystal axes.

    Supported ``plane_families``:
    * ``"basal"``: ``{0001} 1/3<11-20>`` (3 systems)
    * ``"prismatic"``: ``{10-10} 1/3<11-20>`` (3 systems)
    * ``"pyramidal_a"``: ``{10-11} 1/3<11-20>`` (6 systems)
    * ``"pyramidal_ca"``: ``{10-11} 1/3<11-23>`` (12 systems)
    * ``"pyramidal2_ca"``: ``{11-22} 1/3<11-23>`` (6 systems)
    """
    specs: dict[
        str,
        tuple[str, tuple[int, int, int, int], str, tuple[int, int, int, int], float],
    ] = {
        "basal": ("{0001}", (0, 0, 0, 1), "1/3<11-20>", (1, 1, -2, 0), 1.0 / 3.0),
        "prismatic": ("{10-10}", (1, 0, -1, 0), "1/3<11-20>", (1, 1, -2, 0), 1.0 / 3.0),
        "pyramidal_a": (
            "{10-11}",
            (1, 0, -1, 1),
            "1/3<11-20>",
            (1, 1, -2, 0),
            1.0 / 3.0,
        ),
        "pyramidal_ca": (
            "{10-11}",
            (1, 0, -1, 1),
            "1/3<11-23>",
            (1, 1, -2, 3),
            1.0 / 3.0,
        ),
        "pyramidal2_ca": (
            "{11-22}",
            (1, 1, -2, 2),
            "1/3<11-23>",
            (1, 1, -2, 3),
            1.0 / 3.0,
        ),
    }
    unknown = set(plane_families) - set(specs)
    if unknown:
        raise ValueError(f"unsupported HCP plane families: {sorted(unknown)}")
    output: list[SlipSystem] = []
    for fam in plane_families:
        p_label, p_seed, b_label, b_seed, b_scale = specs[fam]
        planes = _hcp_unique_hkil(p_seed)
        dirs = _hcp_unique_hkil(b_seed)
        for p in planes:
            for d in dirs:
                # Weiss zone law in 4-index Bravais-Miller notation: h*u + k*v + i*t + l*w == 0
                if p[0] * d[0] + p[1] * d[1] + p[2] * d[2] + p[3] * d[3] != 0:
                    continue
                n_cart = hcp_plane_to_cartesian(p, c_over_a=c_over_a)
                b_cart = hcp_direction_to_cartesian(d, c_over_a=c_over_a, scale=b_scale)
                output.append(
                    SlipSystem(
                        system_id=f"hcp:{p_label}{p}:{b_label}{d}",
                        lattice="hcp",
                        plane_family=p_label,
                        burgers_family=b_label,
                        plane_normal_crystal=n_cart,
                        burgers_crystal=b_cart,
                    )
                )
    return tuple(output)


@dataclass(frozen=True)
class SlipSystemCandidate:
    system: SlipSystem
    plane_misorientation_deg: float
    character_angle_deg: float
    line_direction_crystal: tuple[float, float, float]

    def to_dict(self) -> dict:
        return {
            **self.system.to_dict(),
            "plane_misorientation_deg": float(self.plane_misorientation_deg),
            "character_angle_deg": float(self.character_angle_deg),
            "line_direction_crystal": list(self.line_direction_crystal),
        }


def rank_slip_systems(
    line_direction_sample: Sequence[float],
    orientation_crystal_to_sample: Sequence[Sequence[float]],
    systems: Sequence[SlipSystem],
    *,
    maximum_plane_misorientation_deg: float = 5.0,
) -> tuple[SlipSystemCandidate, ...]:
    """Rank systems whose plane contains the sample-frame line direction.

    ``character_angle_deg`` is zero for screw character and 90 degrees for
    pure edge character.  Without Burgers-sensitive evidence, several systems
    on the same plane may be equally admissible.
    """

    if maximum_plane_misorientation_deg < 0.0:
        raise ValueError("maximum plane misorientation must be nonnegative")
    orientation = _orientation(orientation_crystal_to_sample)
    line_sample = _unit(line_direction_sample, "sample-frame line direction")
    line_crystal = orientation.T @ line_sample
    output = []
    for system in systems:
        normal = system.plane_normal_unit
        residual = float(np.clip(abs(np.dot(normal, line_crystal)), 0.0, 1.0))
        plane_angle = math.degrees(math.asin(residual))
        if plane_angle > maximum_plane_misorientation_deg:
            continue
        burgers = system.burgers_unit
        character = math.degrees(
            math.acos(float(np.clip(abs(np.dot(burgers, line_crystal)), 0.0, 1.0)))
        )
        output.append(
            SlipSystemCandidate(
                system=system,
                plane_misorientation_deg=plane_angle,
                character_angle_deg=character,
                line_direction_crystal=tuple(float(item) for item in line_crystal),
            )
        )
    return tuple(
        sorted(
            output,
            key=lambda item: (
                item.plane_misorientation_deg,
                item.system.plane_normal_crystal,
                item.system.burgers_crystal,
            ),
        )
    )


def lift_projected_direction_to_plane(
    projected_direction_xy: Sequence[float],
    slip_plane_normal_sample: Sequence[float],
) -> np.ndarray:
    """Lift a 2-D trace direction to a 3-D direction in a known sample plane.

    The sample z axis is the beam direction and x/y are detector coordinates.
    A near-beam-parallel plane cannot uniquely lift the projected direction.
    """

    direction = np.asarray(projected_direction_xy, dtype=np.float64)
    if direction.shape != (2,) or not np.all(np.isfinite(direction)):
        raise ValueError("projected direction must be a finite 2-vector")
    norm = float(np.linalg.norm(direction))
    if norm <= 1.0e-12:
        raise ValueError("projected direction must be non-zero")
    direction /= norm
    normal = _unit(slip_plane_normal_sample, "sample-frame plane normal")
    if abs(float(normal[2])) <= 1.0e-8:
        in_plane_projection = abs(float(np.dot(normal[:2], direction)))
        if in_plane_projection > 1.0e-6:
            raise ValueError("projected direction is incompatible with plane")
        raise ValueError("beam-parallel plane leaves depth direction unidentifiable")
    depth = -float(np.dot(normal[:2], direction)) / float(normal[2])
    lifted = _unit((direction[0], direction[1], depth), "lifted line direction")
    if float(np.dot(lifted[:2], direction)) < 0.0:
        lifted = -lifted
    return lifted


@dataclass(frozen=True)
class DislocationBasisColumn:
    column_id: str
    system: SlipSystem
    character: str
    line_direction_crystal: tuple[float, float, float]

    def tensor(self) -> np.ndarray:
        return np.outer(
            np.asarray(self.system.burgers_crystal, dtype=np.float64),
            np.asarray(self.line_direction_crystal, dtype=np.float64),
        )

    def to_dict(self) -> dict:
        return {
            "column_id": self.column_id,
            "character": self.character,
            "line_direction_crystal": list(self.line_direction_crystal),
            "system": self.system.to_dict(),
        }


def build_edge_screw_basis(
    systems: Sequence[SlipSystem],
) -> tuple[DislocationBasisColumn, ...]:
    """Build one signed screw and one signed edge density per slip system."""

    output = []
    for system in systems:
        burgers = system.burgers_unit
        normal = system.plane_normal_unit
        edge = _unit(np.cross(normal, burgers), "edge line direction")
        for character, line in (("screw", burgers), ("edge", edge)):
            output.append(
                DislocationBasisColumn(
                    column_id=f"{system.system_id}:{character}",
                    system=system,
                    character=character,
                    line_direction_crystal=tuple(float(item) for item in line),
                )
            )
    return tuple(output)


def nye_tensor_from_densities(
    basis: Sequence[DislocationBasisColumn],
    densities: Sequence[float],
) -> np.ndarray:
    values = np.asarray(densities, dtype=np.float64)
    if values.shape != (len(basis),) or not np.all(np.isfinite(values)):
        raise ValueError("densities must match the finite Nye basis")
    tensor = np.zeros((3, 3), dtype=np.float64)
    for density, column in zip(values, basis):
        tensor += float(density) * column.tensor()
    return tensor


@dataclass(frozen=True)
class NyeDecompositionResult:
    method: str
    observed_components: tuple[tuple[int, int], ...]
    densities: np.ndarray
    residual_norm: float
    matrix_rank: int
    nullity: int
    unique: bool
    basis: tuple[DislocationBasisColumn, ...]

    def to_dict(self) -> dict:
        return {
            "method": self.method,
            "observed_components": [list(item) for item in self.observed_components],
            "densities": self.densities.tolist(),
            "residual_norm": float(self.residual_norm),
            "matrix_rank": int(self.matrix_rank),
            "nullity": int(self.nullity),
            "unique": bool(self.unique),
            "basis": [item.to_dict() for item in self.basis],
        }


def decompose_nye_tensor(
    alpha: Sequence[Sequence[float]],
    basis: Sequence[DislocationBasisColumn],
    *,
    observed_components: Sequence[tuple[int, int]] = tuple(
        (row, column) for row in range(3) for column in range(3)
    ),
    method: str = "l2_minimum_norm",
) -> NyeDecompositionResult:
    """Resolve observed Nye components onto a crystallographic basis.

    The returned ``unique`` flag concerns the linear inverse only.  A minimum
    norm or minimum L1 solution is one admissible decomposition when nullity is
    non-zero.
    """

    tensor = np.asarray(alpha, dtype=np.float64)
    if tensor.shape != (3, 3) or not np.all(np.isfinite(tensor)):
        raise ValueError("alpha must be a finite 3x3 Nye tensor")
    components = tuple((int(row), int(column)) for row, column in observed_components)
    if not components or any(
        not (0 <= row < 3 and 0 <= column < 3) for row, column in components
    ):
        raise ValueError("observed Nye components must index a 3x3 tensor")
    matrix = np.asarray(
        [
            [column.tensor()[row, component] for column in basis]
            for row, component in components
        ],
        dtype=np.float64,
    )
    target = np.asarray([tensor[row, column] for row, column in components])
    rank = int(np.linalg.matrix_rank(matrix))
    nullity = int(matrix.shape[1] - rank)
    if method == "l2_minimum_norm":
        densities = np.linalg.lstsq(matrix, target, rcond=None)[0]
    elif method == "l1_exact":
        count = matrix.shape[1]
        result = linprog(
            np.ones(2 * count),
            A_eq=np.hstack([matrix, -matrix]),
            b_eq=target,
            bounds=(0.0, None),
            method="highs",
        )
        if not result.success:
            raise ValueError(f"exact L1 Nye decomposition failed: {result.message}")
        densities = result.x[:count] - result.x[count:]
    else:
        raise ValueError("method must be l2_minimum_norm or l1_exact")
    residual = float(np.linalg.norm(matrix @ densities - target))
    return NyeDecompositionResult(
        method=method,
        observed_components=components,
        densities=np.asarray(densities, dtype=np.float64),
        residual_norm=residual,
        matrix_rank=rank,
        nullity=nullity,
        unique=nullity == 0,
        basis=tuple(basis),
    )


__all__ = [
    "DislocationBasisColumn",
    "NyeDecompositionResult",
    "SlipSystem",
    "SlipSystemCandidate",
    "bcc_slip_systems",
    "build_edge_screw_basis",
    "decompose_nye_tensor",
    "fcc_slip_systems",
    "hcp_direction_to_cartesian",
    "hcp_plane_to_cartesian",
    "hcp_slip_systems",
    "lift_projected_direction_to_plane",
    "nye_tensor_from_densities",
    "rank_slip_systems",
]
