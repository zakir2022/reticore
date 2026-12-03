"""Detection of metal anchoring sites in periodic frameworks.

Three site families are recognised:

* ``N4`` (and other 4-donor pockets): porphyrin, phthalocyanine and similar
  macrocyclic cavities where four donor atoms surround an empty centre.
* ``N2``: bidentate chelating pockets such as 2,2'-bipyridine, phenanthroline
  or imine/pyridine pairs.
* ``OMS``: open (coordinatively unsaturated) metal sites on an existing metal,
  e.g. on a MOF secondary building unit or an already metalated porphyrin.

All distances use the minimum-image convention, so pockets that straddle the
cell boundary are found correctly.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field

import numpy as np
from ase import Atoms
from ase.geometry import get_distances

from .elements import METALS
from .geometry import cell_kwargs, mic_vectors, neighbor_list, plane_normal, wrap_point


@dataclass
class Site:
    """A candidate metal anchoring site."""

    kind: str
    """Site family and donor set, e.g. ``"N4"``, ``"N2O2"``, ``"N2"``, ``"OMS"``."""
    center: np.ndarray
    """Cartesian position where the metal (or adsorbate, for OMS) goes."""
    donors: tuple[int, ...]
    """Indices of donor atoms (for OMS: the index of the existing metal)."""
    normal: np.ndarray
    """Unit vector pointing to the open coordination direction."""
    multiplicity: int = 1
    """Number of equivalent sites merged into this one by :func:`unique_sites`."""
    equivalents: list[int] = field(default_factory=list)
    """Indices (into the original site list) of the merged equivalent sites."""

    def to_dict(self) -> dict:
        return {
            "kind": self.kind,
            "center": [float(x) for x in self.center],
            "donors": [int(i) for i in self.donors],
            "normal": [float(x) for x in self.normal],
            "multiplicity": self.multiplicity,
        }

    @classmethod
    def from_dict(cls, d: dict) -> Site:
        return cls(
            kind=d["kind"],
            center=np.asarray(d["center"], float),
            donors=tuple(int(i) for i in d["donors"]),
            normal=np.asarray(d["normal"], float),
            multiplicity=int(d.get("multiplicity", 1)),
        )


# --------------------------------------------------------------------------- helpers

_cell_args = cell_kwargs
_vectors = mic_vectors
_plane_normal = plane_normal
_neighbor_list = neighbor_list
_wrap = wrap_point


def _dedupe(sites: list[Site], atoms: Atoms, tol: float = 0.5) -> list[Site]:
    kept: list[Site] = []
    for s in sites:
        s.center = _wrap(atoms, s.center)
        if kept:
            _, d = get_distances(
                s.center.reshape(1, 3), np.array([k.center for k in kept]), **_cell_args(atoms)
            )
            if (d[0] < tol).any():
                continue
        kept.append(s)
    return kept


def _occupied(atoms: Atoms, center: np.ndarray, radius: float = 1.0) -> bool:
    metal_idx = [a.index for a in atoms if a.symbol in METALS]
    if not metal_idx:
        return False
    _, d = _vectors(atoms, center, metal_idx)
    return bool((d < radius).any())


# --------------------------------------------------------------------------- finders


def find_macrocycle_pockets(
    atoms: Atoms,
    donors: Iterable[str] = ("N",),
    diagonal: tuple[float, float] = (3.4, 4.6),
    radius: tuple[float, float] = (1.7, 2.4),
    max_out_of_plane: float = 0.5,
) -> list[Site]:
    """Find empty four-donor pockets (porphyrin, phthalocyanine, corrole-like).

    A pocket is accepted when two donors lie ``diagonal`` apart, exactly four
    donors sit ``radius`` from their midpoint, those four donors are roughly
    coplanar, and no metal already occupies the centre.
    """
    donor_set = set(donors)
    idx = [a.index for a in atoms if a.symbol in donor_set]
    if len(idx) < 4:
        return []
    D, d = get_distances(atoms.positions[idx], **_cell_args(atoms))
    sites: list[Site] = []
    for a in range(len(idx)):
        for b in range(a + 1, len(idx)):
            if not diagonal[0] <= d[a, b] <= diagonal[1]:
                continue
            center = atoms.positions[idx[a]] + 0.5 * D[a, b]
            vec, dist = _vectors(atoms, center, idx)
            ring = np.where((dist >= radius[0]) & (dist <= radius[1]))[0]
            if len(ring) != 4:
                continue
            v = vec[ring]
            normal = _plane_normal(v)
            if np.abs(v @ normal).max() > max_out_of_plane:
                continue
            if _occupied(atoms, center):
                continue
            members = tuple(sorted(idx[i] for i in ring))
            symbols = sorted(atoms[i].symbol for i in members)
            kind = "".join(f"{s}{symbols.count(s)}" for s in sorted(set(symbols)))
            sites.append(Site(kind, center, members, normal))
    return _dedupe(sites, atoms)


def find_chelating_pairs(
    atoms: Atoms,
    donors: Iterable[str] = ("N",),
    separation: tuple[float, float] = (2.4, 3.0),
    metal_donor: float = 2.0,
    exclude: Iterable[int] = (),
    clearance: float = 1.4,
) -> list[Site]:
    """Find bidentate pockets (bipyridine, phenanthroline, imine-pyridine).

    Two sp2 donors (each bonded to at most two heavy atoms and no hydrogen)
    within ``separation`` of each other define a pocket. The metal position is
    placed ``metal_donor`` from both donors, on the side away from the
    donors' own bonded neighbours. Sites crowded by framework atoms are dropped.
    """
    donor_set = set(donors)
    excluded = set(exclude)
    nl = _neighbor_list(atoms)
    idx = []
    for a in atoms:
        if a.symbol not in donor_set or a.index in excluded:
            continue
        nbrs, _ = nl.get_neighbors(a.index)
        if any(atoms[j].symbol == "H" for j in nbrs) or any(
            atoms[j].symbol in METALS for j in nbrs
        ):
            continue
        if len(nbrs) > 2:
            continue
        idx.append(a.index)
    if len(idx) < 2:
        return []
    D, d = get_distances(atoms.positions[idx], **_cell_args(atoms))
    sites: list[Site] = []
    for a in range(len(idx)):
        for b in range(a + 1, len(idx)):
            if not separation[0] <= d[a, b] <= separation[1]:
                continue
            i, j = idx[a], idx[b]
            mid = atoms.positions[i] + 0.5 * D[a, b]
            nbr = [k for k in np.concatenate([nl.get_neighbors(i)[0], nl.get_neighbors(j)[0]])]
            nvec, _ = _vectors(atoms, mid, nbr)
            direction = -nvec.mean(axis=0)
            # remove the component along the N...N axis
            axis = D[a, b] / d[a, b]
            direction -= direction.dot(axis) * axis
            norm = np.linalg.norm(direction)
            if norm < 1e-3:
                continue
            direction /= norm
            h = np.sqrt(max(metal_donor**2 - (d[a, b] / 2) ** 2, 0.25))
            center = mid + h * direction
            others = [k for k in range(len(atoms)) if k not in (i, j)]
            _, dist = _vectors(atoms, center, others)
            if len(dist) and dist.min() < clearance:
                continue
            normal = np.cross(axis, direction)
            normal /= np.linalg.norm(normal)
            symbols = sorted((atoms[i].symbol, atoms[j].symbol))
            kind = "".join(f"{s}{symbols.count(s)}" for s in sorted(set(symbols)))
            sites.append(Site(kind, center, (i, j), normal))
    return _dedupe(sites, atoms)


def find_open_metal_sites(
    atoms: Atoms,
    max_coordination: int = 5,
    distance: float = 2.0,
) -> list[Site]:
    """Find coordinatively unsaturated metals (coordination <= ``max_coordination``).

    The open direction is opposite the sum of bond vectors, or the normal of
    the donor plane when the bonds cancel (square-planar centres).
    """
    nl = _neighbor_list(atoms)
    sites: list[Site] = []
    for a in atoms:
        if a.symbol not in METALS:
            continue
        nbrs, _ = nl.get_neighbors(a.index)
        nbrs = [j for j in nbrs if atoms[j].symbol not in METALS]
        if len(nbrs) == 0 or len(nbrs) > max_coordination:
            continue
        vec, dist = _vectors(atoms, a.position, nbrs)
        units = vec / dist[:, None]
        s = units.sum(axis=0)
        if np.linalg.norm(s) > 0.5:
            direction = -s / np.linalg.norm(s)
        elif len(nbrs) >= 3:
            direction = _plane_normal(np.vstack([vec, np.zeros(3)]))
        else:
            continue
        sites.append(
            Site("OMS", _wrap(atoms, a.position + distance * direction), (a.index,), direction)
        )
    return sites


def find_sites(
    atoms: Atoms,
    kinds: Iterable[str] = ("macrocycle", "chelate", "oms"),
    pocket_donors: Iterable[str] = ("N",),
    chelate_donors: Iterable[str] = ("N",),
) -> list[Site]:
    """Run all requested site finders and return the combined list.

    Donors already used by a macrocycle pocket are not reused for chelating pairs.
    """
    kinds = set(kinds)
    sites: list[Site] = []
    if "macrocycle" in kinds:
        sites += find_macrocycle_pockets(atoms, donors=pocket_donors)
    if "chelate" in kinds:
        used = {i for s in sites for i in s.donors}
        sites += find_chelating_pairs(atoms, donors=chelate_donors, exclude=used)
    if "oms" in kinds:
        sites += find_open_metal_sites(atoms)
    return sites


# --------------------------------------------------------------------------- symmetry


def site_fingerprint(atoms: Atoms, site: Site, n: int = 24, decimals: int = 1) -> tuple:
    """Local-environment fingerprint: kind plus the sorted (element, distance) shell."""
    _, d = _vectors(atoms, site.center, range(len(atoms)))
    order = np.argsort(d)[:n]
    shell = tuple(sorted((atoms[i].symbol, round(float(d[i]), decimals)) for i in order))
    return (site.kind, shell)


def unique_sites(atoms: Atoms, sites: list[Site], decimals: int = 1) -> list[Site]:
    """Merge sites whose local environments match, keeping a multiplicity count.

    This is a geometric fingerprint, not a space-group analysis; it is robust
    for the P1 cells that framework builders usually emit.
    """
    groups: dict[tuple, Site] = {}
    for k, s in enumerate(sites):
        key = site_fingerprint(atoms, s, decimals=decimals)
        if key in groups:
            groups[key].multiplicity += 1
            groups[key].equivalents.append(k)
        else:
            s.multiplicity = 1
            s.equivalents = [k]
            groups[key] = s
    return list(groups.values())
