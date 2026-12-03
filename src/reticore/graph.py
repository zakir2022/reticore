"""Periodic bond graphs.

The graph stores each bond once per direction together with the lattice
image offset of the second atom, so connectivity can be walked across cell
boundaries (needed for carving clusters and for classifying conduction or
stacking pathways).
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np
from ase import Atoms
from ase.neighborlist import natural_cutoffs
from ase.neighborlist import neighbor_list as _ase_nl


@dataclass
class BondGraph:
    """Directed edge list ``i -> j`` with image offsets ``S`` (integer lattice vectors)."""

    natoms: int
    i: np.ndarray
    j: np.ndarray
    S: np.ndarray
    d: np.ndarray | None = None
    """Bond lengths (angstrom), when known."""

    def subset(self, atoms_mask=None, bond_mask=None) -> BondGraph:
        """Graph keeping only bonds allowed by ``bond_mask`` and between atoms in ``atoms_mask``.

        Atom numbering is unchanged, so excluded atoms simply become isolated.
        """
        keep = np.ones(len(self.i), bool)
        if bond_mask is not None:
            keep &= np.asarray(bond_mask, bool)
        if atoms_mask is not None:
            m = np.asarray(atoms_mask, bool)
            keep &= m[self.i] & m[self.j]
        return BondGraph(
            self.natoms,
            self.i[keep],
            self.j[keep],
            self.S[keep],
            None if self.d is None else self.d[keep],
        )

    def neighbors(self, index: int) -> list[tuple[int, tuple[int, int, int]]]:
        """``(j, image_offset)`` for each bond starting at ``index``."""
        sel = np.where(self.i == index)[0]
        return [(int(self.j[k]), tuple(int(x) for x in self.S[k])) for k in sel]

    def degree(self) -> np.ndarray:
        return np.bincount(self.i, minlength=self.natoms)

    def adjacency(self) -> list[list[int]]:
        adj: list[list[int]] = [[] for _ in range(self.natoms)]
        for a, b in zip(self.i, self.j, strict=False):
            adj[int(a)].append(int(b))
        return adj


def bond_graph(
    atoms: Atoms, mult: float = 1.15, extra: dict[str, float] | None = None
) -> BondGraph:
    """Bond graph from covalent radii scaled by ``mult``.

    ``extra`` overrides the cutoff radius (angstrom) for given elements, which
    helps for long metal-ligand bonds.
    """
    cutoffs = natural_cutoffs(atoms, mult=mult, **(extra or {}))
    i, j, S, d = _ase_nl("ijSd", atoms, cutoffs, self_interaction=False)
    return BondGraph(len(atoms), i, j, S, d)


def connected_components(graph: BondGraph) -> list[list[int]]:
    """Connected sets of atoms, ignoring periodicity (molecules / framework pieces)."""
    adj = graph.adjacency()
    seen = np.zeros(graph.natoms, bool)
    comps = []
    for start in range(graph.natoms):
        if seen[start]:
            continue
        comp, q = [], deque([start])
        seen[start] = True
        while q:
            a = q.popleft()
            comp.append(a)
            for b in adj[a]:
                if not seen[b]:
                    seen[b] = True
                    q.append(b)
        comps.append(sorted(comp))
    return comps


@dataclass
class PeriodicComponent:
    indices: list[int]
    rank: int
    """Number of independent lattice directions the component extends along (0-3)."""
    translations: np.ndarray
    """Basis of the component's translation lattice (rows, integer cell units)."""


def periodic_components(graph: BondGraph, atoms_mask=None) -> list[PeriodicComponent]:
    """Connected components with their periodic dimensionality.

    A breadth-first walk assigns each atom an image vector; reaching an atom
    again with a different image reveals a lattice translation that the
    component repeats along. The rank of those translations is the
    component's dimensionality (Larsen et al., Phys. Rev. Mater. 3, 034003
    (2019), at fixed bond cutoffs). Use :meth:`BondGraph.subset` to analyse a
    sub-network, e.g. conjugated atoms only or metal chains only. Atoms
    outside ``atoms_mask`` are skipped.
    """
    mask = np.ones(graph.natoms, bool) if atoms_mask is None else np.asarray(atoms_mask, bool)
    nbrs: list[list[tuple[int, np.ndarray]]] = [[] for _ in range(graph.natoms)]
    for a, b, off in zip(graph.i, graph.j, graph.S, strict=True):
        nbrs[int(a)].append((int(b), np.asarray(off, int)))
    image: dict[int, np.ndarray] = {}
    out = []
    for start in range(graph.natoms):
        if not mask[start] or start in image:
            continue
        image[start] = np.zeros(3, int)
        comp, trans, q = [start], [], deque([start])
        while q:
            a = q.popleft()
            for b, off in nbrs[a]:
                if not mask[b]:
                    continue
                img = image[a] + off
                if b not in image:
                    image[b] = img
                    comp.append(b)
                    q.append(b)
                elif not np.array_equal(image[b], img):
                    trans.append(img - image[b])
        T = np.array(trans, float).reshape(-1, 3)
        rank = int(np.linalg.matrix_rank(T)) if len(T) else 0
        basis = np.zeros((0, 3))
        if rank:
            _, _, vt = np.linalg.svd(T)
            basis = vt[:rank]
        out.append(PeriodicComponent(sorted(comp), rank, basis))
    return out


def unwrapped_shells(
    atoms: Atoms,
    center: int,
    max_hops: int,
    graph: BondGraph | None = None,
) -> dict[tuple[int, tuple[int, int, int]], int]:
    """Breadth-first walk from ``center`` across periodic images.

    Returns ``{(index, image): hops}`` for every atom image within
    ``max_hops`` bonds of ``center``. The image is the integer lattice offset
    that puts that atom next to its bonded neighbour, so the positions
    ``atoms.positions[index] + image @ cell`` form one connected fragment.
    """
    graph = graph or bond_graph(atoms)
    start = (int(center), (0, 0, 0))
    hops = {start: 0}
    q = deque([start])
    while q:
        node = q.popleft()
        h = hops[node]
        if h >= max_hops:
            continue
        a, img = node
        for b, off in graph.neighbors(a):
            nimg = (img[0] + off[0], img[1] + off[1], img[2] + off[2])
            key = (b, nimg)
            if key not in hops:
                hops[key] = h + 1
                q.append(key)
    return hops


def dimensionality(atoms: Atoms, method: str = "RDA") -> str:
    """Bonded dimensionality label such as ``"3D"``, ``"2D"``, ``"1D"``, ``"0D"`` or a mix.

    Wraps :func:`ase.geometry.dimensionality.analyze_dimensionality` and
    returns the most robust classification (largest k interval).
    """
    from ase.geometry.dimensionality import analyze_dimensionality

    intervals = analyze_dimensionality(atoms, method=method)
    return intervals[0].dimtype if intervals else "unknown"
