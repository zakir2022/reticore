"""Coincidence-lattice search and strain split for 2D heterostructures.

It works on 2D lattices given as 2x2 matrices whose
*rows* are the in-plane lattice vectors (Cartesian x, y, in Angstrom).

The search is tuned for a soft, large-cell layer (a COF or 2D-MOF, a = 15-40 A)
on a stiff, small-cell layer (an MXene, a ~ 3 A), but it works for any pair:

1. The top layer is rotated by each trial angle.
2. Every sublattice of the rotated top lattice with index <= ``max_top_det``
   is enumerated through its Hermite normal form.
3. For each top supercell the nearest bottom supercell is found by rounding
   its vectors to bottom-lattice coordinates.
4. The two supercells are brought to one common cell. The mismatch is split
   between the layers in proportion to their 2D stiffness (force balance),
   so a soft COF takes most of the strain and the MXene stays close to its
   own lattice.

Strain is reported as the Green-Lagrange tensor of each layer, which does not
depend on rigid rotation. The supercells are Gauss-reduced and kept
right-handed.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field

import numpy as np

__all__ = [
    "STIFFNESS_2D",
    "Match",
    "cell2d",
    "find_matches",
    "green_lagrange",
    "hnf_matrices",
    "lattice_symmetry_order",
    "reduce_cell",
    "rotation_matrix",
    "split_strain",
]

#: Approximate in-plane 2D Young's moduli (N/m) used for the strain split.
#: MXene: Lipatov et al., Sci. Adv. 4, eaat0491 (2018), E ~ 0.33 TPa for a
#: ~1 nm Ti3C2Tx monolayer. Graphene: Lee et al., Science 321, 385 (2008).
#: COFs and 2D MOFs are porous and much softer; 40 N/m is an order-of-magnitude
#: default. Replace these with your own values (e.g. from an ML-potential
#: strain scan) when they matter.
STIFFNESS_2D = {
    "mxene": 330.0,
    "graphene": 340.0,
    "c2n": 150.0,
    "cof": 40.0,
    "mof2d": 40.0,
}


def cell2d(cell) -> np.ndarray:
    """In-plane 2x2 part of a 3x3 cell (rows are a, b)."""
    c = np.asarray(cell, dtype=float)
    if c.shape == (2, 2):
        return c.copy()
    return c[:2, :2].copy()


def rotation_matrix(angle_deg: float) -> np.ndarray:
    """2x2 counter-clockwise rotation; rotate row vectors with ``v @ R.T``."""
    t = math.radians(angle_deg)
    return np.array([[math.cos(t), -math.sin(t)], [math.sin(t), math.cos(t)]])


def hnf_matrices(max_det: int, min_det: int = 1) -> np.ndarray:
    """All 2x2 Hermite normal forms ``[[a, 0], [b, c]]`` with ``a*c`` in range.

    Each one generates a distinct sublattice of index ``a*c``
    (``0 <= b < a``). Returns an array of shape (K, 2, 2).
    """
    out = []
    for n in range(min_det, max_det + 1):
        for a in range(1, n + 1):
            if n % a:
                continue
            c = n // a
            for b in range(a):
                out.append(((a, 0), (b, c)))
    return np.array(out, dtype=int).reshape(-1, 2, 2)


def reduce_cell(cell: np.ndarray) -> np.ndarray:
    """Unimodular integer U such that ``U @ cell`` is Gauss-reduced and right-handed.

    The reduced basis has ``|a| <= |b|`` and ``|a.b| <= |a|^2 / 2``; the angle
    between a and b then lies between 60 and 120 degrees.
    """
    U = np.eye(2, dtype=int)
    c = np.asarray(cell, dtype=float)
    for _ in range(100):
        v = U @ c
        if v[0] @ v[0] > v[1] @ v[1] + 1e-9:
            U = U[::-1].copy()
            continue
        m = round(float(v[0] @ v[1]) / float(v[0] @ v[0]))
        if m == 0:
            break
        U[1] = U[1] - m * U[0]
    v = U @ c
    if np.linalg.det(v) < 0:
        U[1] = -U[1]
    return U


def lattice_symmetry_order(cell: np.ndarray, tol: float = 1e-3) -> int:
    """Rotational order (2, 4 or 6) of a 2D Bravais lattice."""
    c = cell2d(cell)
    c = reduce_cell(c) @ c
    la, lb = np.linalg.norm(c, axis=1)
    cosg = abs(c[0] @ c[1]) / (la * lb)
    if abs(la - lb) / la < tol:
        if cosg < tol:
            return 4
        if abs(cosg - 0.5) < tol:
            return 6
    return 2


def green_lagrange(reference: np.ndarray, deformed: np.ndarray) -> np.ndarray:
    """Green-Lagrange strain of a 2D cell, E = (F^T F - I) / 2.

    Both cells are 2x2 with rows as lattice vectors (row convention
    ``deformed = reference @ D``, so F = D^T).
    """
    D = np.linalg.solve(reference, deformed)
    F = D.T
    return 0.5 * (F.T @ F - np.eye(2))


def _max_principal(E: np.ndarray) -> float:
    return float(np.max(np.abs(np.linalg.eigvalsh(E))))


def split_strain(
    bottom_cell: np.ndarray,
    top_cell: np.ndarray,
    stiffness_bottom: float = STIFFNESS_2D["mxene"],
    stiffness_top: float = STIFFNESS_2D["cof"],
) -> np.ndarray:
    """Common cell of two nearly coincident supercells.

    Force balance between two linear-elastic sheets bonded to one cell gives
    the stiffness-weighted average ``(Y_b S_b + Y_t S_t) / (Y_b + Y_t)``.
    ``stiffness_top=0`` keeps the bottom cell fixed (all strain on the top
    layer); ``stiffness_bottom=0`` does the reverse.
    """
    yb, yt = float(stiffness_bottom), float(stiffness_top)
    if yb < 0 or yt < 0 or yb + yt == 0:
        raise ValueError("stiffnesses must be non-negative and not both zero")
    return (yb * np.asarray(bottom_cell) + yt * np.asarray(top_cell)) / (yb + yt)


@dataclass
class Match:
    """One commensurate supercell pair and its strain report."""

    angle: float
    """Rotation of the top layer (degrees, counter-clockwise) before matching."""
    bottom_matrix: np.ndarray
    """2x2 integer supercell matrix in the bottom primitive basis (rows)."""
    top_matrix: np.ndarray
    """2x2 integer supercell matrix in the *rotated* top primitive basis."""
    bottom_cell: np.ndarray
    top_cell: np.ndarray
    cell: np.ndarray
    """Common in-plane cell after the strain split."""
    strain_bottom: np.ndarray
    strain_top: np.ndarray
    n_atoms: int
    extra: dict = field(default_factory=dict)

    @property
    def area(self) -> float:
        return float(abs(np.linalg.det(self.cell)))

    @property
    def max_strain_bottom(self) -> float:
        return _max_principal(self.strain_bottom)

    @property
    def max_strain_top(self) -> float:
        return _max_principal(self.strain_top)

    @property
    def areal_strain_top(self) -> float:
        return float(abs(np.linalg.det(self.cell)) / abs(np.linalg.det(self.top_cell)) - 1)

    @property
    def areal_strain_bottom(self) -> float:
        return float(abs(np.linalg.det(self.cell)) / abs(np.linalg.det(self.bottom_cell)) - 1)

    @property
    def n_bottom(self) -> int:
        return int(round(abs(np.linalg.det(self.bottom_matrix))))

    @property
    def n_top(self) -> int:
        return int(round(abs(np.linalg.det(self.top_matrix))))

    @property
    def lengths(self) -> tuple[float, float, float]:
        a, b = self.cell
        la, lb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
        return la, lb, math.degrees(math.acos(float(a @ b) / (la * lb)))

    def as_dict(self) -> dict:
        la, lb, g = self.lengths
        return {
            "angle_deg": round(self.angle, 4),
            "bottom_matrix": self.bottom_matrix.tolist(),
            "top_matrix": self.top_matrix.tolist(),
            "n_bottom_cells": self.n_bottom,
            "n_top_cells": self.n_top,
            "a": round(la, 4),
            "b": round(lb, 4),
            "gamma_deg": round(g, 3),
            "area_A2": round(self.area, 3),
            "n_atoms": self.n_atoms,
            "max_strain_top_pct": round(100 * self.max_strain_top, 3),
            "max_strain_bottom_pct": round(100 * self.max_strain_bottom, 3),
            "areal_strain_top_pct": round(100 * self.areal_strain_top, 3),
            "areal_strain_bottom_pct": round(100 * self.areal_strain_bottom, 3),
            **self.extra,
        }

    def summary(self) -> str:
        d = self.as_dict()
        return (
            f"theta={d['angle_deg']:7.2f}  top x{d['n_top_cells']:<3d} bottom x{d['n_bottom_cells']:<4d}"
            f" a={d['a']:7.3f} b={d['b']:7.3f} g={d['gamma_deg']:6.2f}"
            f"  strain top {d['max_strain_top_pct']:6.3f}%  bottom {d['max_strain_bottom_pct']:6.3f}%"
            f"  atoms {d['n_atoms']}"
        )


def _angles(top: np.ndarray, angles: Iterable[float] | None, step: float) -> np.ndarray:
    if angles is not None:
        return np.asarray(list(angles), dtype=float)
    order = lattice_symmetry_order(top)
    return np.arange(0.0, 360.0 / order, step)


def find_matches(
    bottom: np.ndarray,
    top: np.ndarray,
    n_atoms_bottom: int = 1,
    n_atoms_top: int = 1,
    max_strain: float = 0.03,
    max_strain_bottom: float | None = None,
    max_top_det: int = 4,
    max_bottom_det: int = 400,
    max_atoms: int | None = 1000,
    angles: Sequence[float] | None = None,
    angle_step: float = 0.5,
    stiffness_bottom: float = STIFFNESS_2D["mxene"],
    stiffness_top: float = STIFFNESS_2D["cof"],
    sort: str = "atoms",
    strain_weight: float = 10.0,
) -> list[Match]:
    """Commensurate supercells of ``top`` on ``bottom``.

    Parameters
    ----------
    bottom, top
        2x2 (or 3x3) primitive cells; rows are lattice vectors.
    n_atoms_bottom, n_atoms_top
        Atoms per primitive cell, used for the atom count of each match.
    max_strain
        Upper bound on the largest principal Green-Lagrange strain of the top
        layer. ``max_strain_bottom`` (default: same value) bounds the bottom.
    max_top_det, max_bottom_det
        Largest supercell index for each layer.
    angles, angle_step
        Trial rotations of the top layer in degrees. Default: ``0 <= theta <
        360/n`` in ``angle_step`` steps, where n is the rotational order of the
        top lattice.
    stiffness_bottom, stiffness_top
        2D stiffnesses for :func:`split_strain`.
    sort
        ``"atoms"`` (fewest atoms first, then strain), ``"strain"`` (least
        total strain first) or ``"balanced"`` (smallest
        ``n_atoms * (1 + strain_weight * total_strain)``, so a slightly larger
        cell with much less strain wins).
    strain_weight
        Weight for ``sort="balanced"``; 10 means 1 % total strain costs as
        much as 10 % more atoms.
    """
    A = cell2d(bottom)
    B = cell2d(top)
    Ainv = np.linalg.inv(A)
    msb = max_strain if max_strain_bottom is None else max_strain_bottom
    H = hnf_matrices(max_top_det)
    found: dict[tuple, Match] = {}
    for theta in _angles(B, angles, angle_step):
        R = rotation_matrix(theta)
        Bt = B @ R.T
        SB = H @ Bt  # (K, 2, 2)
        N = np.rint(SB @ Ainv).astype(int)
        detN = np.rint(np.linalg.det(N)).astype(int)
        ok = (detN > 0) & (detN <= max_bottom_det)
        for k in np.nonzero(ok)[0]:
            n_atoms = int(detN[k]) * n_atoms_bottom + int(round(np.linalg.det(H[k]))) * n_atoms_top
            if max_atoms is not None and n_atoms > max_atoms:
                continue
            SA = N[k] @ A
            C = split_strain(SA, SB[k], stiffness_bottom, stiffness_top)
            Et = green_lagrange(SB[k], C)
            Eb = green_lagrange(SA, C)
            if _max_principal(Et) > max_strain or _max_principal(Eb) > msb:
                continue
            U = reduce_cell(C)
            Hk = U @ H[k]
            Nk = U @ N[k]
            m = Match(
                angle=float(theta),
                bottom_matrix=Nk,
                top_matrix=Hk,
                bottom_cell=Nk @ A,
                top_cell=Hk @ Bt,
                cell=U @ C,
                strain_bottom=Eb,
                strain_top=Et,
                n_atoms=n_atoms,
            )
            la, lb, g = m.lengths
            key = (
                n_atoms,
                round(m.area, 1),
                round(la, 2),
                round(lb, 2),
                round(g, 1),
                round(m.max_strain_top, 4),
            )
            if key not in found:
                found[key] = m
    out = list(found.values())
    if sort == "strain":
        out.sort(key=lambda m: (m.max_strain_top + m.max_strain_bottom, m.n_atoms))
    elif sort == "balanced":
        out.sort(
            key=lambda m: m.n_atoms * (1 + strain_weight * (m.max_strain_top + m.max_strain_bottom))
        )
    elif sort != "atoms":
        raise ValueError("sort must be 'atoms', 'strain' or 'balanced'")
    else:
        out.sort(key=lambda m: (m.n_atoms, m.max_strain_top + m.max_strain_bottom))
    return out


def pareto_front(matches: Sequence[Match]) -> list[Match]:
    """Matches not beaten on both atom count and total strain."""
    out: list[Match] = []
    best = math.inf
    for m in sorted(matches, key=lambda m: (m.n_atoms, m.max_strain_top + m.max_strain_bottom)):
        s = m.max_strain_top + m.max_strain_bottom
        if s < best - 1e-12:
            out.append(m)
            best = s
    return out


__all__.append("pareto_front")
