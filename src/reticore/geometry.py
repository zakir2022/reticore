"""Minimum-image geometry helpers used by every reticore module."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from ase import Atoms
from ase.geometry import get_distances, wrap_positions
from ase.neighborlist import NeighborList, natural_cutoffs


def cell_kwargs(atoms: Atoms) -> dict:
    """``cell``/``pbc`` keyword arguments for :func:`ase.geometry.get_distances`."""
    if atoms.pbc.any():
        return {"cell": atoms.cell, "pbc": atoms.pbc}
    return {"cell": None, "pbc": None}


def mic_vectors(
    atoms: Atoms, origin: np.ndarray, indices: Sequence[int] | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """Minimum-image vectors and distances from ``origin`` to ``atoms[indices]``."""
    if indices is None:
        indices = range(len(atoms))
    indices = list(indices)
    if not indices:
        return np.zeros((0, 3)), np.zeros(0)
    D, d = get_distances(
        np.asarray(origin, float).reshape(1, 3), atoms.positions[indices], **cell_kwargs(atoms)
    )
    return D[0], d[0]


def plane_normal(vectors: np.ndarray) -> np.ndarray:
    """Unit normal of the best-fit plane through a set of points (rows)."""
    centred = np.asarray(vectors, float) - np.mean(vectors, axis=0)
    _, _, vt = np.linalg.svd(centred)
    n = vt[-1]
    return n / np.linalg.norm(n)


def neighbor_list(atoms: Atoms, mult: float = 1.15) -> NeighborList:
    """Covalent-radius neighbour list (both directions, no self interaction)."""
    nl = NeighborList(natural_cutoffs(atoms, mult=mult), self_interaction=False, bothways=True)
    nl.update(atoms)
    return nl


def wrap_point(atoms: Atoms, p: np.ndarray) -> np.ndarray:
    """Wrap a Cartesian point back into the cell along periodic axes."""
    p = np.asarray(p, float)
    if atoms.pbc.any():
        return wrap_positions(p.reshape(1, 3), atoms.cell, pbc=atoms.pbc)[0]
    return p


def rotation_z_to(n: np.ndarray) -> np.ndarray:
    """Rotation matrix taking the +z axis onto the direction ``n``."""
    z = np.array([0.0, 0.0, 1.0])
    n = np.asarray(n, float) / np.linalg.norm(n)
    v = np.cross(z, n)
    c = float(z @ n)
    if np.linalg.norm(v) < 1e-8:
        return np.eye(3) if c > 0 else np.diag([1.0, -1.0, -1.0])
    vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + vx + vx @ vx * (1 / (1 + c))


def min_distance(atoms: Atoms, positions: np.ndarray, exclude: Sequence[int] = ()) -> float:
    """Smallest distance from any of ``positions`` to the atoms not in ``exclude``."""
    skip = set(exclude)
    others = [i for i in range(len(atoms)) if i not in skip]
    if not others:
        return float("inf")
    _, d = get_distances(np.atleast_2d(positions), atoms.positions[others], **cell_kwargs(atoms))
    return float(d.min())
