"""Placing single metals into framework sites."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from ase import Atom, Atoms
from ase.geometry import get_distances

from .sites import Site


@dataclass
class MetalatedModel:
    atoms: Atoms
    metal_index: int
    site: Site
    element: str
    removed_hydrogens: list[int]
    formal_charge: int
    """Suggested total charge of the cell if no counter-ions are added."""


def _pocket_hydrogens(atoms: Atoms, donors: tuple[int, ...], cutoff: float = 1.25) -> list[int]:
    h = [a.index for a in atoms if a.symbol == "H"]
    if not h:
        return []
    kw = {"cell": atoms.cell, "pbc": atoms.pbc} if atoms.pbc.any() else {}
    _, d = get_distances(atoms.positions[list(donors)], atoms.positions[h], **kw)
    return sorted({h[j] for j in np.where(d < cutoff)[1]})


def place_metal(
    atoms: Atoms,
    site: Site,
    element: str,
    oxidation_state: int = 2,
    remove_pocket_h: bool = True,
) -> MetalatedModel:
    """Insert ``element`` at ``site`` and return the new model.

    * Macrocycle pockets: N-H hydrogens on the donors are removed (free-base
      porphyrin -> metalloporphyrin), so a dianionic N4 + M(II) cell is neutral.
    * Chelating pairs: the ligand stays neutral, so the suggested cell charge
      equals the oxidation state unless you add counter-ions or axial ligands.
    * Open metal sites: the existing metal is substituted (transmetalation).
    """
    out = atoms.copy()
    removed: list[int] = []
    if site.kind == "OMS":
        idx = site.donors[0]
        out[idx].symbol = element
        return MetalatedModel(out, idx, site, element, removed, 0)

    if remove_pocket_h:
        removed = _pocket_hydrogens(out, site.donors)
    out.append(Atom(element, site.center))
    metal = len(out) - 1
    if removed:
        del out[removed]
        metal -= len(removed)
    formal = oxidation_state - len(removed)
    return MetalatedModel(out, metal, site, element, removed, formal)
