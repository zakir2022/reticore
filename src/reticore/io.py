"""Structure input/output, validation and provenance.

:func:`read_structure` reads anything ASE can read (CIF, POSCAR, XYZ,
extxyz, ...) and runs light sanity checks. :func:`validate` returns a
structured report that downstream tools can log or filter on. Heavier
checks (MOFChecker, bond-valence oxidation states) are optional hooks that
only run when the extra packages are installed.
"""

from __future__ import annotations

import hashlib
import json
import platform
import sys
import warnings
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
from ase import Atoms
from ase.io import read, write

from .elements import METALS
from .geometry import neighbor_list


@dataclass
class ValidationReport:
    """Result of :func:`validate`. ``ok`` is false if any ``errors`` were found."""

    formula: str
    natoms: int
    periodic: bool
    min_distance: float
    metals: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.errors

    def to_dict(self) -> dict:
        d = asdict(self)
        d["ok"] = self.ok
        return d


def validate(
    atoms: Atoms,
    overlap: float = 0.6,
    h_max_neighbors: int = 1,
) -> ValidationReport:
    """Check a structure for common CIF problems.

    Errors: overlapping atoms (closer than ``overlap``), a zero-volume cell
    on a periodic structure. Warnings: isolated atoms (no bonded neighbour,
    often a solvent or a disorder leftover), hydrogens bonded to more than
    ``h_max_neighbors`` atoms (disorder or partial occupancy).
    """
    periodic = bool(atoms.pbc.any())
    rep = ValidationReport(
        formula=atoms.get_chemical_formula(),
        natoms=len(atoms),
        periodic=periodic,
        min_distance=float("inf"),
        metals=sorted({s for s in atoms.get_chemical_symbols() if s in METALS}),
    )
    if periodic and abs(atoms.cell.volume) < 1e-6:
        rep.errors.append("Periodic structure has a zero-volume cell")
        return rep
    if len(atoms) > 1:
        # neighbour list instead of an N x N matrix: fine for 10^4-atom cells
        from ase.neighborlist import neighbor_list as _nl

        i, j, dist = _nl("ijd", atoms, max(overlap, 3.0), self_interaction=False)
        rep.min_distance = float(dist.min()) if len(dist) else float("inf")
        n = int(((dist < overlap) & (i < j)).sum())
        if n:
            rep.errors.append(
                f"{n} overlapping atom pair(s), min distance {rep.min_distance:.2f} A"
            )
        nl = neighbor_list(atoms)
        isolated, bad_h = [], []
        for a in atoms:
            nb, _ = nl.get_neighbors(a.index)
            if len(nb) == 0:
                isolated.append(a.index)
            elif a.symbol == "H" and len(nb) > h_max_neighbors:
                bad_h.append(a.index)
        if isolated:
            rep.warnings.append(f"{len(isolated)} isolated atom(s): {isolated[:10]}")
        if bad_h:
            rep.warnings.append(f"{len(bad_h)} over-bonded hydrogen(s): {bad_h[:10]}")
    if not periodic:
        rep.warnings.append("Structure is not periodic; treating it as a cluster model")
    return rep


def read_structure(path: str | Path, index=-1, check: bool = True, **kwargs) -> Atoms:
    """Read a structure with ASE and (optionally) warn about validation problems.

    The source path and its SHA-256 are stored in ``atoms.info["source"]`` and
    ``atoms.info["sha256"]`` so they can be carried into provenance records.
    """
    path = Path(path)
    atoms = read(path, index=index, **kwargs)
    atoms.info["source"] = str(path)
    atoms.info["sha256"] = file_sha256(path)
    if check:
        rep = validate(atoms)
        for msg in rep.errors + rep.warnings:
            warnings.warn(f"{path.name}: {msg}", stacklevel=2)
    return atoms


def write_structure(atoms: Atoms, path: str | Path, **kwargs) -> Path:
    """Write a structure with ASE, creating parent directories."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    write(p, atoms, **kwargs)
    return p


# --------------------------------------------------------------------------- optional hooks


def guess_oxidation_states(atoms: Atoms) -> dict[int, float]:
    """Bond-valence oxidation states per atom index (needs ``pymatgen``)."""
    try:
        from pymatgen.analysis.bond_valence import BVAnalyzer
        from pymatgen.io.ase import AseAtomsAdaptor
    except ImportError as e:  # pragma: no cover - optional
        raise ImportError("guess_oxidation_states needs pymatgen: pip install pymatgen") from e
    struct = AseAtomsAdaptor.get_structure(atoms)
    valences = BVAnalyzer().get_valences(struct)
    return {i: float(v) for i, v in enumerate(valences)}


def mofchecker_report(atoms: Atoms) -> dict:  # pragma: no cover - optional
    """Run MOFChecker descriptors (needs ``mofchecker`` and ``pymatgen``)."""
    try:
        from mofchecker import MOFChecker
        from pymatgen.io.ase import AseAtomsAdaptor
    except ImportError as e:
        raise ImportError("mofchecker_report needs mofchecker: pip install mofchecker") from e
    return dict(MOFChecker(AseAtomsAdaptor.get_structure(atoms)).get_mof_descriptors())


# --------------------------------------------------------------------------- provenance


def file_sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def provenance(atoms: Atoms | None = None, tool: str | None = None, **parameters) -> dict:
    """A JSON-serialisable provenance record for a generated input or result.

    Records software versions, the time (UTC), the host platform, the source
    structure and its hash (when read with :func:`read_structure`) and any
    keyword ``parameters`` the caller wants to keep.
    """
    import ase

    from . import __version__

    rec = {
        "created": datetime.now(UTC).isoformat(timespec="seconds"),
        "tool": tool,
        "software": {
            "reticore": __version__,
            "ase": ase.__version__,
            "numpy": np.__version__,
            "python": sys.version.split()[0],
        },
        "platform": platform.platform(),
        "parameters": _jsonable(parameters),
    }
    if atoms is not None:
        rec["structure"] = {
            "formula": atoms.get_chemical_formula(),
            "natoms": len(atoms),
            "source": atoms.info.get("source"),
            "sha256": atoms.info.get("sha256"),
        }
    return rec


def write_provenance(directory: str | Path, record: dict, name: str = "provenance.json") -> Path:
    p = Path(directory) / name
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(record, indent=2))
    return p


def _jsonable(obj):
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, list | tuple):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, str | int | float | bool) or obj is None:
        return obj
    if isinstance(obj, Path):
        return str(obj)
    return repr(obj)
