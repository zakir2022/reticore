"""Frozen, hashable DFT protocols.

A dataset is only useful if every number in it was computed the same way. A
:class:`Protocol` is a frozen description of the settings (functional, U
values, dispersion, cutoff, k-point density, force threshold, extra INCAR
tags, PAW sets) with a short content hash, so every input and every result
record can be stamped with exactly the protocol it was run with::

    from reticore.protocol import Protocol, variant

    pbeu = Protocol(name="PBEU-D3-v1")
    d = pbeu.write_vasp(atoms, "run", metal_index=i, unpaired=3)
    print(pbeu.hash)                 # e.g. '3f9c0a1b2d4e'
    test = variant(pbeu, "PBEU-D3-ENCUT600", encut=600.0)

Defaults: PBE + Dudarev U with Materials Project U values on V, Cr, Mn, Fe,
Co, Ni, Mo and W; D3(BJ); 520 eV; Gaussian smearing 0.05 eV; forces to
0.03 eV/A; Gamma-centred k-points at a length density of 25 A. With
``functional="R2SCAN"`` the r2SCAN-D3(BJ) damping parameters of Ehlert et al.
(J. Chem. Phys. 154, 061101 (2021)) are set.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field

# Materials Project U values (eV) for oxides/fluorides, also used here for N/O
# coordinated single sites. Metals not listed get no U.
MP_U_VALUES: dict[str, float] = {
    "V": 3.25,
    "Cr": 3.7,
    "Mn": 3.9,
    "Fe": 5.3,
    "Co": 3.32,
    "Ni": 6.2,
    "Mo": 4.38,
    "W": 6.2,
}

# r2SCAN-D3(BJ) damping parameters (Ehlert et al., J. Chem. Phys. 2021).
R2SCAN_D3BJ = {"VDW_S6": 1.0, "VDW_S8": 0.78981345, "VDW_A1": 0.49484001, "VDW_A2": 5.73083694}

# PAW datasets recommended for each element (VASP names). The bundle's
# POTCAR script concatenates them in POSCAR order.
POTCARS: dict[str, str] = {
    "H": "H",
    "C": "C",
    "N": "N",
    "O": "O",
    "F": "F",
    "S": "S",
    "Cl": "Cl",
    "B": "B",
    "Si": "Si",
    "P": "P",
    "Sc": "Sc_sv",
    "Ti": "Ti_pv",
    "V": "V_pv",
    "Cr": "Cr_pv",
    "Mn": "Mn_pv",
    "Fe": "Fe",
    "Co": "Co",
    "Ni": "Ni",
    "Cu": "Cu",
    "Zn": "Zn",
    "Zr": "Zr_sv",
    "Mo": "Mo_pv",
    "Ru": "Ru_pv",
    "Rh": "Rh_pv",
    "Pd": "Pd",
    "Ag": "Ag",
    "W": "W_sv",
    "Ir": "Ir",
    "Pt": "Pt",
    "Au": "Au",
}


@dataclass(frozen=True)
class Protocol:
    """A DFT protocol. Frozen: change it by making a new one with a new name."""

    name: str
    code: str = "vasp"
    functional: str = "PBE"
    hubbard_u: dict[str, float] = field(default_factory=lambda: dict(MP_U_VALUES))
    dispersion: str = "D3(BJ)"
    encut: float = 520.0
    kpoint_density: float = 25.0
    fmax: float = 0.03
    incar: dict = field(default_factory=dict)
    potcars: dict[str, str] = field(default_factory=lambda: dict(POTCARS))
    description: str = ""

    # ------------------------------------------------------------------ identity
    def to_dict(self) -> dict:
        return asdict(self)

    @property
    def hash(self) -> str:
        """Short SHA-256 of the canonical JSON form; stored in every record."""
        blob = json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(blob.encode()).hexdigest()[:12]

    @classmethod
    def from_dict(cls, d: dict) -> Protocol:
        return cls(**d)

    # ------------------------------------------------------------------ VASP tags
    def u_for(self, symbol: str) -> float:
        return float(self.hubbard_u.get(symbol, 0.0))

    def vasp_incar(self, symbols_in_poscar_order: list[str]) -> dict:
        """INCAR overrides for a structure whose species appear in this order.

        ``symbols_in_poscar_order`` is the list of unique species as they are
        written in POSCAR (reticore's writers sort by first appearance).
        """
        tags: dict = {
            "GGA": "PE",
            "ENCUT": self.encut,
            "EDIFF": 1e-5,
            "EDIFFG": -abs(self.fmax),
            "ISMEAR": 0,
            "SIGMA": 0.05,
            "ISPIN": 2,
            "LASPH": ".TRUE.",
            "NELM": 200,
            "LREAL": "Auto",
            "IVDW": 12 if self.dispersion == "D3(BJ)" else 0,
        }
        us = [self.u_for(s) for s in symbols_in_poscar_order]
        if any(u > 0 for u in us):
            tags.update(
                {
                    "LDAU": ".TRUE.",
                    "LDAUTYPE": 2,
                    "LDAUL": " ".join("2" if u > 0 else "-1" for u in us),
                    "LDAUU": " ".join(f"{u:g}" for u in us),
                    "LDAUJ": " ".join("0" for _ in us),
                    "LMAXMIX": 4,
                }
            )
        if self.functional.upper() == "R2SCAN":
            tags.pop("GGA")
            tags["METAGGA"] = "R2SCAN"
            tags.update({k: v for k, v in R2SCAN_D3BJ.items()})
        tags.update(self.incar)
        return tags

    def potcar_symbols(self, symbols_in_poscar_order: list[str]) -> list[str]:
        """PAW dataset names in POSCAR order (raises if an element has none)."""
        missing = [s for s in symbols_in_poscar_order if s not in self.potcars]
        if missing:
            raise KeyError(f"No PAW set for {missing} in protocol {self.name!r}")
        return [self.potcars[s] for s in symbols_in_poscar_order]

    def write_vasp(self, atoms, directory, incar: dict | None = None, **kwargs):
        """Write VASP inputs with this protocol's tags and k-point density.

        Extra keyword arguments go to :func:`reticore.calc.write_vasp`
        (``metal_index``, ``unpaired``, ``charge``, ``magmoms``, ``zval`` ...).
        ``incar`` overrides are applied last. The protocol name and hash are
        written to ``protocol.json`` in the directory.
        """
        from pathlib import Path

        from .calc.writers import kpoint_grid, write_vasp

        species: list[str] = []
        for s in atoms.get_chemical_symbols():
            if s not in species:
                species.append(s)
        tags = self.vasp_incar(species)
        tags.update(incar or {})
        kwargs.setdefault("kpts", kpoint_grid(atoms, self.kpoint_density))
        d = write_vasp(atoms, directory, incar=tags, **kwargs)
        rec = {
            "name": self.name,
            "hash": self.hash,
            "protocol": self.to_dict(),
            "potcars": [self.potcars.get(s) for s in species],
        }
        (Path(d) / "protocol.json").write_text(json.dumps(rec, indent=2))
        return d


def variant(base: Protocol, name: str, description: str = "", **changes) -> Protocol:
    """A copy of ``base`` with some settings changed (for convergence and sensitivity tests)."""
    d = base.to_dict()
    d.update(changes)
    d["name"] = name
    d["description"] = description or f"Variant of {base.name}: {changes}"
    return Protocol.from_dict(d)
