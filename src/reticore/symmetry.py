"""Symmetry reduction of sites, defects or any atom-set candidates (needs ``spglib``).

The space-group operations of a cell (from spglib, pure lattice translations
of a supercell included) are turned into atom permutations. Two candidates
are equivalent when some permutation maps the atom set of one onto the
other, so only one representative per orbit needs a calculation; its
multiplicity is the orbit size. This is exact where
:func:`reticore.sites.unique_sites` uses a geometric fingerprint; without
spglib every function falls back to the identity (no reduction).
"""

from __future__ import annotations

from collections.abc import Hashable, Iterable, Sequence

import numpy as np
from ase import Atoms

try:  # opt in to exceptions instead of the deprecated silent error handling
    import spglib.error

    spglib.error.OLD_ERROR_HANDLING = False
except (ImportError, AttributeError):  # pragma: no cover
    pass


def atom_permutations(atoms: Atoms, symprec: float = 0.1, tol: float = 0.35) -> list[np.ndarray]:
    """One permutation array per symmetry operation that maps the structure onto itself.

    ``perm[i]`` is the index of the atom that atom ``i`` is moved onto.
    Operations that do not map every atom within ``tol`` (A) are dropped, so
    the identity is always present even for distorted cells.
    """
    n = len(atoms)
    ident = np.arange(n)
    try:
        import spglib

        cell = (np.array(atoms.cell), atoms.get_scaled_positions(), atoms.numbers)
        sym = spglib.get_symmetry(cell, symprec=symprec)
    except Exception:  # noqa: BLE001 - spglib missing or failed: identity only
        return [ident]
    if sym is None:
        return [ident]
    frac = atoms.get_scaled_positions()
    lat = np.array(atoms.cell)
    numbers = atoms.numbers
    perms: list[np.ndarray] = []
    seen: set[bytes] = set()
    for rot, trans in zip(sym["rotations"], sym["translations"], strict=True):
        new = frac @ rot.T + trans
        perm = np.empty(n, dtype=int)
        ok = True
        for z in np.unique(numbers):
            src = np.where(numbers == z)[0]
            d = new[src][:, None, :] - frac[src][None, :, :]
            d -= np.round(d)
            dist = np.linalg.norm(d @ lat, axis=2)
            j = dist.argmin(axis=1)
            if (dist[np.arange(len(src)), j] > tol).any() or len(set(j)) != len(src):
                ok = False
                break
            perm[src] = src[j]
        if ok:
            key = perm.tobytes()
            if key not in seen:
                seen.add(key)
                perms.append(perm)
    if not any(np.array_equal(p, ident) for p in perms):
        perms.insert(0, ident)
    return perms


def canonical(atom_set: Iterable[int], perms: Sequence[np.ndarray]) -> tuple[int, ...]:
    """Smallest sorted image of ``atom_set`` under ``perms`` (same for every orbit member)."""
    s = list(atom_set)
    return min(tuple(sorted(int(p[i]) for i in s)) for p in perms)


def orbit_size(atom_set: Iterable[int], perms: Sequence[np.ndarray]) -> int:
    """Number of distinct images of ``atom_set`` in the cell."""
    s = list(atom_set)
    return len({tuple(sorted(int(p[i]) for i in s)) for p in perms})


def reduce(
    items: Sequence, key_atoms, perms: Sequence[np.ndarray], extra_key=lambda item: None
) -> list[tuple[object, int, list[int]]]:
    """Group ``items`` into symmetry orbits.

    ``key_atoms(item)`` returns the atom indices that define the item;
    ``extra_key(item)`` adds a non-geometric label (e.g. defect kind) that must
    also match. Returns ``(representative, multiplicity, member_positions)``,
    where multiplicity counts all images of the representative in the cell,
    including images that were not in ``items``.
    """
    groups: dict[Hashable, list[int]] = {}
    for k, item in enumerate(items):
        key = (extra_key(item), canonical(key_atoms(item), perms))
        groups.setdefault(key, []).append(k)
    out = []
    for members in groups.values():
        rep = items[members[0]]
        out.append((rep, orbit_size(key_atoms(rep), perms), members))
    return out


def spacegroup(atoms: Atoms, symprec: float = 0.1) -> str:
    """International symbol and number, e.g. ``"P6/mmm (191)"`` (``"unknown"`` without spglib)."""
    try:
        import spglib

        sg = spglib.get_spacegroup(
            (np.array(atoms.cell), atoms.get_scaled_positions(), atoms.numbers), symprec=symprec
        )
        return sg or "P1"
    except Exception:  # noqa: BLE001
        return "unknown"
