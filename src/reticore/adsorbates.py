"""Adsorbate templates and placement on a metal site.

Each template is defined in a local frame with the binding atom at the
origin and the molecule extending along +z. Geometries are reasonable
starting points, not relaxed structures.
"""

from __future__ import annotations

import warnings

import numpy as np
from ase import Atoms

from .geometry import min_distance, rotation_z_to

_T: dict[str, tuple[str, list[tuple[float, float, float]]]] = {
    "H": ("H", [(0, 0, 0)]),
    "O": ("O", [(0, 0, 0)]),
    "OH": ("OH", [(0, 0, 0), (0, 0.32, 0.92)]),
    "OOH": ("OOH", [(0, 0, 0), (0, 0.90, 1.14), (0, 1.85, 1.35)]),
    "H2O": ("OHH", [(0, 0, 0), (0.76, 0, 0.59), (-0.76, 0, 0.59)]),
    "CO": ("CO", [(0, 0, 0), (0, 0, 1.15)]),
    "COOH": ("COOH", [(0, 0, 0), (0, 1.00, 0.70), (0, -1.15, 0.70), (0, -1.00, 1.65)]),
    "CHO": ("CHO", [(0, 0, 0), (0, 0.95, 0.65), (0, -0.95, 0.60)]),
    "CO2": ("OCO", [(0, 0, 0), (0, 0, 1.16), (0, 0, 2.32)]),
    "NO3": ("ONOO", [(0, 0, 0), (0, 0, 1.30), (1.083, 0, 1.925), (-1.083, 0, 1.925)]),
    "NO2": ("NOO", [(0, 0, 0), (1.10, 0, 0.60), (-1.10, 0, 0.60)]),
    "NO": ("NO", [(0, 0, 0), (0, 0, 1.16)]),
    "NOH": ("NOH", [(0, 0, 0), (0, 0.55, 1.15), (0, 1.45, 0.95)]),
    "N": ("N", [(0, 0, 0)]),
    "NH": ("NH", [(0, 0, 0), (0, 0, 1.02)]),
    "NH2": ("NHH", [(0, 0, 0), (0.82, 0, 0.60), (-0.82, 0, 0.60)]),
    "NH3": ("NHHH", [(0, 0, 0), (0.95, 0, 0.34), (-0.475, 0.823, 0.34), (-0.475, -0.823, 0.34)]),
    # ethylene oxide, O-bound: the Lewis-acid activation step of CO2 cycloaddition
    "epoxide": (
        "OCCHHHH",
        [
            (0, 0, 0),
            (0.73, 0, 1.23),
            (-0.73, 0, 1.23),
            (1.18, 0.92, 1.68),
            (1.18, -0.92, 1.68),
            (-1.18, 0.92, 1.68),
            (-1.18, -0.92, 1.68),
        ],
    ),
}

#: Default metal-to-binding-atom distance (angstrom) by binding element.
BOND_LENGTH = {"H": 1.55, "C": 1.85, "N": 1.80, "O": 1.95}


def available() -> list[str]:
    """Names of all built-in adsorbate templates."""
    return sorted(_T)


def template(name: str) -> Atoms:
    """Return the adsorbate template ``name`` in its local frame."""
    if name not in _T:
        raise KeyError(f"Unknown adsorbate {name!r}; choose from {available()}")
    symbols, pos = _T[name]
    return Atoms(_symbols(symbols), positions=pos)


def _symbols(s: str | list[str]) -> list[str]:
    return list(s)


def _clearance(host: Atoms, positions: np.ndarray, skip: int) -> float:
    return min_distance(host, positions, exclude=(skip,))


def register(name: str, symbols: str | list[str], positions, overwrite: bool = False) -> None:
    """Add a custom adsorbate template (binding atom first, at the origin, molecule along +z)."""
    if name in _T and not overwrite:
        raise KeyError(f"Adsorbate {name!r} already exists; pass overwrite=True")
    syms = list(symbols) if isinstance(symbols, str) else list(symbols)
    pos = [tuple(map(float, p)) for p in positions]
    if len(syms) != len(pos):
        raise ValueError("symbols and positions differ in length")
    _T[name] = (syms, pos)


def add_adsorbate(
    host: Atoms,
    metal_index: int,
    name: str,
    normal: np.ndarray,
    height: float | None = None,
    both_sides: bool = True,
    min_clearance: float = 1.3,
) -> Atoms:
    """Return a copy of ``host`` with adsorbate ``name`` bound to ``host[metal_index]``.

    If ``both_sides`` is true, the side (``+normal`` or ``-normal``) with more
    room is used, which matters for stacked 2D COF layers. A warning is issued
    if the adsorbate ends up closer than ``min_clearance`` to the framework.
    """
    ads = template(name)
    if height is None:
        height = BOND_LENGTH.get(ads[0].symbol, 1.9)
    candidates = [np.asarray(normal, float)]
    if both_sides:
        candidates.append(-candidates[0])
    best, best_clear = None, -1.0
    for n in candidates:
        n = n / np.linalg.norm(n)
        pos = ads.positions @ rotation_z_to(n).T + host.positions[metal_index] + height * n
        clear = _clearance(host, pos, metal_index)
        if clear > best_clear:
            best, best_clear = pos, clear
    if best_clear < min_clearance:
        warnings.warn(
            f"*{name} is only {best_clear:.2f} A from the framework; check interlayer space",
            stacklevel=2,
        )
    out = host.copy()
    new = ads.copy()
    new.positions = best
    out += new
    tags = out.get_tags()
    tags[len(host) :] = 1
    out.set_tags(tags)
    return out
