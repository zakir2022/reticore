"""Molecular (cluster) inputs and outputs for ORCA and Gaussian.

Writers take a non-periodic :class:`ase.Atoms` (for example a
:class:`reticore.cluster.Fragment`'s ``atoms``) and produce a plain input
file. Parsers return a :class:`MolResult` with the final energy (eV), a
convergence flag and, for TD-DFT/TDA runs, the excited states.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from ase import Atoms
from ase.units import Hartree

HC_EV_NM = 1239.841984  # eV nm

_FLOAT = r"[-+]?\d+\.\d*(?:[EeDd][-+]?\d+)?"


@dataclass
class Excitation:
    index: int
    energy_ev: float
    f_osc: float | None = None
    multiplicity: int | None = None
    transitions: list[tuple[str, str, float]] = field(default_factory=list)
    """``(from_orbital, to_orbital, weight)``; weights sum to about 1 per state."""

    @property
    def wavelength_nm(self) -> float:
        return HC_EV_NM / self.energy_ev


@dataclass
class MolResult:
    program: str
    path: str
    energy: float | None
    converged: bool
    excitations: list[Excitation] = field(default_factory=list)
    messages: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "program": self.program,
            "path": self.path,
            "energy": self.energy,
            "converged": self.converged,
            "excitations": [
                {
                    "index": e.index,
                    "energy_ev": e.energy_ev,
                    "wavelength_nm": e.wavelength_nm,
                    "f_osc": e.f_osc,
                    "multiplicity": e.multiplicity,
                    "transitions": [list(t) for t in e.transitions],
                }
                for e in self.excitations
            ],
            "messages": self.messages,
        }


def _coords(atoms: Atoms) -> str:
    return "\n".join(f"{a.symbol:<3s} {a.x:14.8f} {a.y:14.8f} {a.z:14.8f}" for a in atoms)


def _check_mult(atoms: Atoms, charge: int, multiplicity: int) -> None:
    nel = int(atoms.numbers.sum()) - charge
    if (multiplicity - 1) % 2 != nel % 2:
        raise ValueError(
            f"Multiplicity {multiplicity} is inconsistent with {nel} electrons (charge {charge})"
        )


# --------------------------------------------------------------------------- ORCA


def write_orca(
    atoms: Atoms,
    path: str | Path,
    charge: int = 0,
    multiplicity: int = 1,
    method: str = "PBE0",
    basis: str = "def2-SVP",
    keywords: Iterable[str] = ("D3BJ", "RIJCOSX", "def2/J", "TightSCF"),
    tddft: int | Mapping[str, object] | None = None,
    nprocs: int = 1,
    maxcore: int = 2000,
    blocks: Mapping[str, Mapping[str, object] | str] | None = None,
    opt: bool = False,
) -> Path:
    """Write an ORCA input.

    ``tddft`` is the number of roots, or a dict of ``%tddft`` options
    (e.g. ``{"nroots": 30, "tda": False}``). ``blocks`` adds other ``%``
    blocks, given as a dict of options or as raw text.
    """
    _check_mult(atoms, charge, multiplicity)
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    kw = [method, basis, *keywords]
    if opt:
        kw.append("Opt")
    if multiplicity > 1 and not any(k.upper() in ("UKS", "ROKS", "UHF", "ROHF") for k in kw):
        kw.append("UKS")
    lines = ["! " + " ".join(kw)]
    if nprocs > 1:
        lines.append(f"%pal nprocs {nprocs} end")
    lines.append(f"%maxcore {maxcore}")
    allblocks: dict[str, Mapping[str, object] | str] = {}
    if tddft is not None:
        allblocks["tddft"] = {"nroots": tddft} if isinstance(tddft, int) else dict(tddft)
    allblocks.update(blocks or {})
    for name, opts in allblocks.items():
        if isinstance(opts, str):
            lines += [f"%{name}", opts.rstrip(), "end"]
        else:
            lines.append(f"%{name}")
            for k, v in opts.items():
                if isinstance(v, bool):
                    v = "true" if v else "false"
                lines.append(f"  {k} {v}")
            lines.append("end")
    lines += [f"* xyz {charge} {multiplicity}", _coords(atoms), "*", ""]
    p.write_text("\n".join(lines))
    return p


def _orca_excitations(text: str) -> list[Excitation]:
    states: dict[int, Excitation] = {}
    mult = 1
    current: Excitation | None = None
    for line in text.splitlines():
        if "EXCITED STATES" in line and ("TD-DFT" in line or "CIS" in line):
            mult = 3 if "TRIPLETS" in line else 1
            current = None
            continue
        m = re.match(rf"\s*STATE\s+(\d+):\s+E=\s*{_FLOAT}\s+au\s+({_FLOAT})\s+eV", line)
        if m:
            idx = int(m.group(1))
            key = idx if mult == 1 else 1000 + idx
            mm = re.search(r"Mult\s+(\d)", line)
            current = Excitation(
                idx, float(m.group(2)), multiplicity=int(mm.group(1)) if mm else mult
            )
            states[key] = current
            continue
        t = re.match(rf"\s*(\d+[ab]?)\s*->\s*(\d+[ab]?)\s*:\s*({_FLOAT})", line)
        if t and current is not None:
            current.transitions.append((t.group(1), t.group(2), float(t.group(3))))
    # oscillator strengths: first "ABSORPTION SPECTRUM VIA TRANSITION ELECTRIC DIPOLE MOMENTS" table
    blk = re.search(
        r"ABSORPTION SPECTRUM VIA TRANSITION ELECTRIC DIPOLE MOMENTS\s*\n(.*?)(?:\n\s*\n)",
        text,
        flags=re.S,
    )
    if blk:
        for line in blk.group(1).splitlines():
            m6 = re.match(
                rf"\s*\S+\s*->\s*(\d+)-(\d)\S*\s+({_FLOAT})\s+{_FLOAT}\s+{_FLOAT}\s+({_FLOAT})",
                line,
            )
            m5 = re.match(rf"\s*(\d+)\s+{_FLOAT}\s+{_FLOAT}\s+({_FLOAT})\s", line)
            if m6:
                idx, f = int(m6.group(1)), float(m6.group(4))
            elif m5:
                idx, f = int(m5.group(1)), float(m5.group(2))
            else:
                continue
            if idx in states and states[idx].f_osc is None:
                states[idx].f_osc = f
    return sorted(states.values(), key=lambda e: (e.multiplicity or 1, e.index))


def read_orca(path: str | Path) -> MolResult:
    """Parse an ORCA output: final energy, termination/optimisation status, TD-DFT states."""
    p = Path(path)
    text = p.read_text(errors="replace")
    e = None
    for m in re.finditer(rf"FINAL SINGLE POINT ENERGY\s+({_FLOAT})", text):
        e = float(m.group(1)) * Hartree
    normal = "ORCA TERMINATED NORMALLY" in text
    is_opt = "GEOMETRY OPTIMIZATION" in text
    converged = normal and (not is_opt or "THE OPTIMIZATION HAS CONVERGED" in text)
    res = MolResult("orca", str(p), e, converged, _orca_excitations(text))
    if not normal:
        res.messages.append("ORCA did not terminate normally")
    if "SCF NOT CONVERGED" in text:
        res.messages.append("SCF not converged")
    return res


# --------------------------------------------------------------------------- Gaussian


def write_gaussian(
    atoms: Atoms,
    path: str | Path,
    charge: int = 0,
    multiplicity: int = 1,
    method: str = "PBE1PBE",
    basis: str = "def2SVP",
    route: Sequence[str] = ("EmpiricalDispersion=GD3BJ", "SCF=Tight"),
    tddft: int | str | None = None,
    nprocs: int = 1,
    mem: str = "4GB",
    title: str = "reticore",
    chk: str | None = None,
    opt: bool = False,
) -> Path:
    """Write a Gaussian input.

    ``tddft`` is the number of states (``TD=(NStates=n)``) or a raw TD option
    string such as ``"NStates=30,TDA"``. Unrestricted is chosen automatically
    for open shells unless ``method`` already starts with U or RO.
    """
    _check_mult(atoms, charge, multiplicity)
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    m = method
    if multiplicity > 1 and not m.upper().startswith(("U", "RO")):
        m = "U" + m
    r = [f"#p {m}/{basis}", *route]
    if opt:
        r.append("Opt")
    if tddft is not None:
        r.append(f"TD=(NStates={tddft})" if isinstance(tddft, int) else f"TD=({tddft})")
    head = []
    if chk:
        head.append(f"%chk={chk}")
    head += [f"%nprocshared={nprocs}", f"%mem={mem}"]
    text = "\n".join(
        head + [" ".join(r), "", title, "", f"{charge} {multiplicity}", _coords(atoms), "", ""]
    )
    p.write_text(text)
    return p


def read_gaussian(path: str | Path) -> MolResult:
    """Parse a Gaussian log: last SCF energy, termination/optimisation status, TD states."""
    p = Path(path)
    text = p.read_text(errors="replace")
    e = None
    for m in re.finditer(rf"SCF Done:\s+E\(\S+\)\s*=\s*({_FLOAT})", text):
        e = float(m.group(1)) * Hartree
    normal = "Normal termination of Gaussian" in text
    is_opt = bool(re.search(r"^\s*#.*\bopt\b", text, flags=re.I | re.M))
    converged = normal and (not is_opt or "Stationary point found" in text)
    excs: list[Excitation] = []
    cur = None
    restricted = not re.search(r"E\(U", text)
    for line in text.splitlines():
        m = re.match(
            rf"\s*Excited State\s+(\d+):\s+(\S+?)-\S+\s+({_FLOAT})\s+eV\s+{_FLOAT}\s+nm\s+f=({_FLOAT})",
            line,
        )
        if m:
            label = m.group(2)
            mult = {"Singlet": 1, "Doublet": 2, "Triplet": 3, "Quartet": 4}.get(label)
            cur = Excitation(int(m.group(1)), float(m.group(3)), float(m.group(4)), mult)
            excs.append(cur)
            continue
        t = re.match(rf"\s*(\d+[AB]?)\s*->\s*(\d+[AB]?)\s+({_FLOAT})", line)
        if t and cur is not None:
            c = float(t.group(3))
            cur.transitions.append((t.group(1), t.group(2), (2 if restricted else 1) * c * c))
        elif cur is not None and line.strip() == "":
            cur = None
    res = MolResult("gaussian", str(p), e, converged, excs)
    if not normal:
        res.messages.append("Gaussian did not terminate normally")
    return res


# --------------------------------------------------------------------------- spectra


def spectrum(
    excitations: Sequence[Excitation],
    wavelengths_nm: np.ndarray | None = None,
    fwhm_ev: float = 0.25,
) -> tuple[np.ndarray, np.ndarray]:
    """Gaussian-broadened absorption spectrum (relative units) on a wavelength grid.

    Broadening is applied in energy, which is the physically meaningful
    axis; the result is sampled at ``wavelengths_nm`` (default 250-900 nm).
    """
    if wavelengths_nm is None:
        wavelengths_nm = np.linspace(250, 900, 651)
    x = HC_EV_NM / np.asarray(wavelengths_nm, float)
    sigma = fwhm_ev / (2 * np.sqrt(2 * np.log(2)))
    y = np.zeros_like(x)
    for e in excitations:
        if e.f_osc:
            y += e.f_osc * np.exp(-0.5 * ((x - e.energy_ev) / sigma) ** 2)
    return np.asarray(wavelengths_nm, float), y
