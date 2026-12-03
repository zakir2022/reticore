"""Carving finite clusters (fragments) out of periodic frameworks.

A fragment is grown along the bond graph from a site, so it is always one
connected piece even when the site straddles the cell boundary. Every bond
cut at the fragment edge is capped with H (or a methyl group), placed along
the original bond direction at a standard X-H (X-C) length. Terminal atoms
(H, carbonyl O, ...) always come with the atom they are bonded to, so they
are never capped by mistake.

Charge and spin bookkeeping: you give the total charge; the electron count
and a parity-consistent default multiplicity follow from it.

Typical use, testing convergence with fragment size::

    frags = grow(atoms, center=metal_index, max_shells=6)
    for f in frags:
        f.write(f"frag_{f.shells}.xyz")
"""

from __future__ import annotations

import warnings
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from ase import Atoms
from ase.io import write

from .elements import METALS, XC_BOND, XH_BOND
from .geometry import mic_vectors
from .graph import BondGraph, bond_graph

Image = tuple[int, int, int]


@dataclass
class Fragment:
    """A capped, non-periodic fragment carved from a periodic structure."""

    atoms: Atoms
    parent_indices: list[int]
    """Index in the parent structure for each fragment atom (-1 for cap atoms)."""
    cap_indices: list[int]
    """Fragment indices of cap atoms."""
    center_index: int | None
    """Fragment index of the central atom (``None`` if the centre was a point)."""
    charge: int
    multiplicity: int
    shells: int | None = None
    radius: float | None = None
    cut_bonds: list[tuple[int, int]] = field(default_factory=list)
    """``(inside, outside)`` parent indices of every bond cut at the edge."""
    uncapped: list[tuple[int, int]] = field(default_factory=list)
    """Cut bonds left uncapped because a metal was involved."""

    @property
    def n_electrons(self) -> int:
        return int(self.atoms.numbers.sum()) - self.charge

    def write(self, path: str | Path, **kwargs) -> Path:
        """Write the fragment (default format from the extension; xyz recommended)."""
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        a = self.atoms.copy()
        a.info.update({"charge": self.charge, "multiplicity": self.multiplicity})
        write(p, a, **kwargs)
        return p

    def to_dict(self) -> dict:
        return {
            "formula": self.atoms.get_chemical_formula(),
            "natoms": len(self.atoms),
            "ncaps": len(self.cap_indices),
            "charge": self.charge,
            "multiplicity": self.multiplicity,
            "n_electrons": self.n_electrons,
            "shells": self.shells,
            "radius": self.radius,
            "center_index": self.center_index,
            "cut_bonds": [list(b) for b in self.cut_bonds],
            "uncapped": [list(b) for b in self.uncapped],
        }


# --------------------------------------------------------------------------- helpers


def _pos(atoms: Atoms, index: int, image: Image) -> np.ndarray:
    return atoms.positions[index] + np.asarray(image, float) @ atoms.cell.array


def _seeds(
    atoms: Atoms, center, seed_radius: float
) -> tuple[list[tuple[int, Image]], np.ndarray, int | None]:
    """Seed atom images and the reference point for ``center`` (index or xyz)."""
    if isinstance(center, int | np.integer):
        c = int(center)
        return [(c, (0, 0, 0))], atoms.positions[c].copy(), c
    point = np.asarray(center, float).reshape(3)
    vec, dist = mic_vectors(atoms, point)
    near = np.where(dist <= seed_radius)[0]
    if len(near) == 0:
        near = np.array([int(np.argmin(dist))])
    seeds = []
    inv = np.linalg.pinv(atoms.cell.array) if atoms.pbc.any() else None
    for k in near:
        target = point + vec[k]
        if inv is None:
            img = (0, 0, 0)
        else:
            frac = (target - atoms.positions[k]) @ inv
            img = tuple(int(x) for x in np.round(frac))
        seeds.append((int(k), img))
    return seeds, point, None


def _select(
    atoms: Atoms,
    graph: BondGraph,
    seeds: list[tuple[int, Image]],
    point: np.ndarray,
    shells: int | None,
    radius: float | None,
    close_shared: bool = True,
) -> dict[tuple[int, Image], int]:
    hops = {s: 0 for s in seeds}
    q = deque(seeds)
    while q:
        node = q.popleft()
        h = hops[node]
        if shells is not None and h >= shells:
            continue
        a, img = node
        for b, off in graph.neighbors(a):
            key = (b, (img[0] + off[0], img[1] + off[1], img[2] + off[2]))
            if key in hops:
                continue
            if radius is not None and np.linalg.norm(_pos(atoms, *key) - point) > radius:
                continue
            hops[key] = h + 1
            q.append(key)
    # an outside atom bonded to two or more inside atoms would get clashing
    # caps, so take it in (this also closes rings cut on both sides)
    while close_shared:
        counts: dict[tuple[int, Image], int] = {}
        for a, img in hops:
            for b, off in graph.neighbors(a):
                key = (b, (img[0] + off[0], img[1] + off[1], img[2] + off[2]))
                if key not in hops:
                    counts[key] = counts.get(key, 0) + 1
        shared = [k for k, c in counts.items() if c >= 2]
        if not shared:
            break
        for k in shared:
            hops[k] = (shells or 0) + 1
    # terminal atoms (degree 1) always follow their single neighbour
    deg = graph.degree()
    for a, img in list(hops):
        for b, off in graph.neighbors(a):
            key = (b, (img[0] + off[0], img[1] + off[1], img[2] + off[2]))
            if key not in hops and deg[b] == 1:
                hops[key] = hops[(a, img)] + 1
    return hops


def _methyl(
    anchor: np.ndarray, direction: np.ndarray, length: float
) -> tuple[list[str], np.ndarray]:
    u = direction / np.linalg.norm(direction)
    c = anchor + length * u
    perp = np.cross(u, [1.0, 0.0, 0.0])
    if np.linalg.norm(perp) < 1e-3:
        perp = np.cross(u, [0.0, 1.0, 0.0])
    perp /= np.linalg.norm(perp)
    perp2 = np.cross(u, perp)
    hs = []
    for k in range(3):
        t = 2 * np.pi * k / 3
        radial = np.cos(t) * perp + np.sin(t) * perp2
        # tetrahedral: H-C-axis angle 109.47 deg, C-H 1.09
        hs.append(c + 1.09 * (np.cos(np.radians(70.53)) * u + np.sin(np.radians(70.53)) * radial))
    return ["C", "H", "H", "H"], np.vstack([c, *hs])


# --------------------------------------------------------------------------- API


def carve(
    atoms: Atoms,
    center,
    shells: int | None = None,
    radius: float | None = None,
    cap: str | None = "H",
    charge: int = 0,
    multiplicity: int | None = None,
    graph: BondGraph | None = None,
    seed_radius: float = 2.4,
    cap_metal_bonds: bool = False,
    close_shared: bool = True,
) -> Fragment:
    """Carve a capped fragment around ``center``.

    Parameters
    ----------
    center
        An atom index (e.g. the metal) or a Cartesian point (e.g. an empty
        pocket centre; all atoms within ``seed_radius`` become seeds).
    shells
        Number of bonds to walk out from the seeds. The usual way to control
        size, because it never cuts in the middle of a bond shell.
    radius
        Extra (or alternative) cutoff in angstrom from the centre. With both
        given, an atom must satisfy both.
    cap
        ``"H"``, ``"CH3"`` or ``None`` (leave dangling bonds).
    charge, multiplicity
        Total charge, and 2S+1. If ``multiplicity`` is ``None`` the lowest
        value consistent with the electron count (1 or 2) is used; otherwise
        it is checked against the electron-count parity.
    cap_metal_bonds
        By default bonds to metals at the edge are cut without a cap and
        listed in :attr:`Fragment.uncapped`, since an H on a metal is rarely
        what you want. Set true to cap them anyway.
    close_shared
        Take in any outside atom bonded to two or more fragment atoms (for
        example the meso carbon between two cut pyrroles), so no two caps
        land on the same spot.
    """
    if shells is None and radius is None:
        raise ValueError("Give shells, radius or both")
    if cap not in ("H", "CH3", None):
        raise ValueError("cap must be 'H', 'CH3' or None")
    graph = graph or bond_graph(atoms)
    seeds, point, center_idx = _seeds(atoms, center, seed_radius)
    hops = _select(atoms, graph, seeds, point, shells, radius, close_shared)

    nodes = sorted(hops, key=lambda k: (hops[k], k[0], k[1]))
    index_of = {node: n for n, node in enumerate(nodes)}
    symbols = [atoms[a].symbol for a, _ in nodes]
    positions = [_pos(atoms, a, img) for a, img in nodes]
    parent = [a for a, _ in nodes]

    cut, uncapped, caps = [], [], []
    for a, img in nodes:
        for b, off in graph.neighbors(a):
            key = (b, (img[0] + off[0], img[1] + off[1], img[2] + off[2]))
            if key in index_of:
                continue
            cut.append((a, b))
            if cap is None:
                continue
            if not cap_metal_bonds and (atoms[a].symbol in METALS or atoms[b].symbol in METALS):
                uncapped.append((a, b))
                continue
            anchor = _pos(atoms, a, img)
            direction = _pos(atoms, *key) - anchor
            el = atoms[a].symbol
            if cap == "H":
                u = direction / np.linalg.norm(direction)
                caps.append(len(symbols))
                symbols.append("H")
                positions.append(anchor + XH_BOND.get(el, 1.0) * u)
                parent.append(-1)
            else:
                syms, pos = _methyl(anchor, direction, XC_BOND.get(el, 1.5))
                for s, p in zip(syms, pos, strict=False):
                    caps.append(len(symbols))
                    symbols.append(s)
                    positions.append(p)
                    parent.append(-1)

    pos = np.array(positions) - point
    frag = Atoms(symbols, positions=pos, pbc=False)
    if caps:
        d = frag.get_all_distances()
        np.fill_diagonal(d, np.inf)
        close = d[np.ix_(caps, range(len(frag)))].min()
        if close < 0.9:
            warnings.warn(
                f"Cap atoms are {close:.2f} A from other atoms; grow the fragment by one shell",
                stacklevel=2,
            )
    if uncapped:
        warnings.warn(f"{len(uncapped)} metal bond(s) cut without caps", stacklevel=2)

    nelec = int(frag.numbers.sum()) - charge
    if multiplicity is None:
        multiplicity = 1 + nelec % 2
    elif (multiplicity - 1) % 2 != nelec % 2:
        raise ValueError(
            f"Multiplicity {multiplicity} is inconsistent with {nelec} electrons "
            f"(charge {charge}); check the charge or the capping"
        )
    tags = np.zeros(len(frag), int)
    tags[caps] = 1
    frag.set_tags(tags)
    centre_frag = index_of.get((center_idx, (0, 0, 0))) if center_idx is not None else None
    return Fragment(
        atoms=frag,
        parent_indices=parent,
        cap_indices=caps,
        center_index=centre_frag,
        charge=charge,
        multiplicity=multiplicity,
        shells=shells,
        radius=radius,
        cut_bonds=cut,
        uncapped=uncapped,
    )


def grow(
    atoms: Atoms, center, max_shells: int = 6, cap: str | None = "H", **kwargs
) -> list[Fragment]:
    """Fragments of 1..``max_shells`` bond shells, for size-convergence tests.

    Shells that add no atoms (the whole connected piece is already included)
    are skipped.
    """
    graph = kwargs.pop("graph", None) or bond_graph(atoms)
    out: list[Fragment] = []
    last = -1
    for n in range(1, max_shells + 1):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            f = carve(atoms, center, shells=n, cap=cap, graph=graph, **kwargs)
        heavy = sum(1 for p in f.parent_indices if p >= 0)
        if heavy == last:
            continue
        last = heavy
        out.append(f)
    return out
