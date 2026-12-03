"""Relaxations with universal ML interatomic potentials (or any ASE calculator).

Any ASE calculator works. :func:`get_calculator` wraps the common universal
potentials if they are installed. ML potentials are a ranking filter, not a
substitute for DFT: they are known to be unreliable for open-shell metal
centres and spin states, so keep a DFT check on the top candidates.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from ase import Atoms
from ase.constraints import FixAtoms
from ase.optimize import BFGS

from ..geometry import mic_vectors


def get_calculator(name: str, **kwargs):
    """Return an ASE calculator by short name.

    ``"mace-mp"`` (needs ``mace-torch``), ``"emt"`` (tests only), or pass any
    ASE calculator directly to :func:`relax` instead.
    """
    name = name.lower()
    if name in {"mace", "mace-mp", "mace_mp"}:
        from mace.calculators import mace_mp

        return mace_mp(**({"model": "medium", "dispersion": True} | kwargs))
    if name == "emt":
        from ase.calculators.emt import EMT

        return EMT()
    raise ValueError(f"Unknown calculator {name!r}; pass an ASE calculator object instead")


@dataclass
class RelaxResult:
    atoms: Atoms
    energy: float
    converged: bool
    steps: int


def local_mask(atoms: Atoms, center_index: int, radius: float) -> np.ndarray:
    """True for atoms farther than ``radius`` from ``atoms[center_index]`` (to be fixed)."""
    _, d = mic_vectors(atoms, atoms.positions[center_index])
    return d > radius


def relax(
    atoms: Atoms,
    calc,
    fmax: float = 0.05,
    steps: int = 300,
    center_index: int | None = None,
    radius: float | None = 6.0,
    cell: bool = False,
    rattle: float = 0.0,
    seed: int = 0,
    optimizer=None,
) -> RelaxResult:
    """Relax ``atoms`` with ``calc``; optionally freeze everything beyond ``radius``.

    Freezing the far framework keeps large COF cells cheap and stops the ML
    potential from distorting the lattice while only the site matters.

    ``cell=True`` also relaxes the cell (ASE ``FrechetCellFilter``); combine it
    with ``center_index=None`` for a full relaxation. ``rattle`` displaces the
    free atoms randomly by this standard deviation (angstrom, reproducible with
    ``seed``) first, which moves idealised, symmetric models off saddle points.
    ``optimizer`` is any ASE optimizer class (default BFGS).
    """
    a = atoms.copy()
    if center_index is not None and radius is not None:
        a.set_constraint(FixAtoms(mask=local_mask(a, center_index, radius)))
    if rattle > 0:
        a.rattle(stdev=rattle, seed=seed)  # ASE leaves FixAtoms atoms in place
    a.calc = calc
    target = a
    if cell:
        from ase.filters import FrechetCellFilter

        target = FrechetCellFilter(a)
    opt = (optimizer or BFGS)(target, logfile=None)
    converged = bool(opt.run(fmax=fmax, steps=steps))
    return RelaxResult(a, float(a.get_potential_energy()), converged, opt.nsteps)
