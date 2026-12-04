"""Light output parsers for VASP, Quantum ESPRESSO, CP2K and QuantumATK.

They read the final energy, a convergence flag and (where printed) the
total magnetisation with plain regular expressions, so they also work on
truncated or still-running outputs. The final structure and forces are
read through ASE when it can parse the files; otherwise they are ``None``.
All energies are in eV.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from ase import Atoms
from ase.units import Hartree, Ry

_FLOAT = r"[-+]?\d+\.\d*(?:[EeDd][-+]?\d+)?"


@dataclass
class CalcResult:
    code: str
    path: str
    energy: float | None
    converged: bool
    magnetization: float | None = None
    atoms: Atoms | None = None
    max_force: float | None = None
    messages: list[str] = field(default_factory=list)
    magmoms: list[float] | None = None
    """Per-atom moments from the last projected table (VASP), in POSCAR order."""
    version: str | None = None
    n_ionic_steps: int | None = None

    def to_dict(self) -> dict:
        return {
            "code": self.code,
            "path": self.path,
            "energy": self.energy,
            "converged": self.converged,
            "magnetization": self.magnetization,
            "max_force": self.max_force,
            "formula": self.atoms.get_chemical_formula() if self.atoms is not None else None,
            "magmoms": self.magmoms,
            "version": self.version,
            "n_ionic_steps": self.n_ionic_steps,
            "messages": self.messages,
        }


def _last(pattern: str, text: str, group: int = 1) -> str | None:
    matches = list(re.finditer(pattern, text, flags=re.MULTILINE))
    return matches[-1].group(group) if matches else None


def _f(s: str | None) -> float | None:
    return None if s is None else float(s.replace("D", "E").replace("d", "e"))


def _try_ase(path: Path, fmt: str | None = None) -> tuple[Atoms | None, float | None]:
    try:
        from ase.io import read

        atoms = read(path, format=fmt) if fmt else read(path)
    except Exception:
        return None, None
    fmax = None
    try:
        forces = atoms.get_forces()
        fmax = float(np.linalg.norm(forces, axis=1).max())
    except Exception:
        pass
    return atoms, fmax


# --------------------------------------------------------------------------- VASP


def read_vasp(directory: str | Path) -> CalcResult:
    """Parse a VASP run directory (OUTCAR, with OSZICAR and CONTCAR if present)."""
    d = Path(directory)
    outcar = d / "OUTCAR"
    res = CalcResult("vasp", str(d), None, False)
    if not outcar.exists():
        res.messages.append("OUTCAR not found")
        return res
    text = outcar.read_text(errors="replace")
    res.energy = _f(_last(rf"energy\(sigma->0\)\s*=\s*({_FLOAT})", text))
    if res.energy is None:
        res.energy = _f(_last(rf"free\s+energy\s+TOTEN\s*=\s*({_FLOAT})", text))
    relaxed = "reached required accuracy" in text
    finished = "General timing and accounting" in text
    nsw = _last(r"NSW\s*=\s*(\d+)", text)
    ibrion = _last(r"IBRION\s*=\s*(-?\d+)", text)
    static = (nsw is not None and int(nsw) == 0) or (ibrion is not None and int(ibrion) == -1)
    res.converged = relaxed or (static and finished)
    if not finished:
        res.messages.append("run did not finish")
    osz = d / "OSZICAR"
    if osz.exists():
        res.magnetization = _f(_last(rf"mag=\s*({_FLOAT})", osz.read_text(errors="replace")))
    if res.magnetization is None:
        res.magnetization = _f(
            _last(rf"number of electron\s+{_FLOAT}\s+magnetization\s+({_FLOAT})", text)
        )
    res.version = _last(r"^\s*(vasp\.\S+)", text)
    res.n_ionic_steps = len(re.findall(r"FREE ENERGIE OF ION-ELECTRON SYSTEM", text))
    res.magmoms = _vasp_magmoms(text)
    res.atoms, res.max_force = _try_ase(outcar, "vasp-out")
    if res.atoms is None and (d / "CONTCAR").exists():
        res.atoms, _ = _try_ase(d / "CONTCAR", "vasp")
    return res


def _vasp_magmoms(text: str) -> list[float] | None:
    """Total column of the last ``magnetization (x)`` table (POSCAR order)."""
    k = text.rfind("magnetization (x)")
    if k < 0:
        return None
    moms = []
    started = False
    for line in text[k:].splitlines()[1:]:
        if line.startswith("---"):
            if started:
                break
            started = True
            continue
        parts = line.split()
        if started and parts and parts[0].isdigit():
            moms.append(float(parts[-1]))
    return moms or None


# --------------------------------------------------------------------------- QE


def read_qe(path: str | Path) -> CalcResult:
    """Parse a pw.x output file."""
    p = Path(path)
    res = CalcResult("qe", str(p), None, False)
    if not p.exists():
        res.messages.append("output not found")
        return res
    text = p.read_text(errors="replace")
    e = _last(rf"^!\s+total energy\s*=\s*({_FLOAT})\s*Ry", text)
    res.energy = None if e is None else _f(e) * Ry
    scf_ok = "convergence has been achieved" in text and "convergence NOT achieved" not in text
    is_relax = (
        bool(re.search(r"calculation\s*=\s*'?(relax|vc-relax)", text))
        or "BFGS Geometry Optimization" in text
    )
    if is_relax:
        res.converged = "bfgs converged" in text and "End of BFGS" in text
    else:
        res.converged = scf_ok
    if "JOB DONE" not in text:
        res.messages.append("run did not finish")
    res.magnetization = _f(_last(rf"total magnetization\s*=\s*({_FLOAT})", text))
    res.version = _last(r"Program PWSCF (v\.\S+)", text)
    res.n_ionic_steps = len(re.findall(r"^!\s+total energy", text, flags=re.M))
    res.atoms, res.max_force = _try_ase(p, "espresso-out")
    return res


# --------------------------------------------------------------------------- CP2K


def read_cp2k(path: str | Path) -> CalcResult:
    """Parse a CP2K output file (and the last frame of ``*-pos-1.xyz`` if present)."""
    p = Path(path)
    res = CalcResult("cp2k", str(p), None, False)
    if not p.exists():
        res.messages.append("output not found")
        return res
    text = p.read_text(errors="replace")
    e = _last(rf"ENERGY\| Total FORCE_EVAL \( QS \) energy[^:]*:\s*({_FLOAT})", text)
    res.energy = None if e is None else _f(e) * Hartree
    res.version = _last(r"CP2K version (\S+)", text)
    res.n_ionic_steps = len(re.findall(r"ENERGY\| Total FORCE_EVAL", text))
    scf_bad = "SCF run NOT converged" in text
    run_type = _last(r"Run type\s+(\S+)", text) or ""
    if "GEO_OPT" in run_type or "CELL_OPT" in run_type or "OPTIMIZATION" in text:
        res.converged = "GEOMETRY OPTIMIZATION COMPLETED" in text
    else:
        res.converged = ("SCF run converged" in text) and not scf_bad
    if scf_bad:
        res.messages.append("an SCF cycle did not converge")
    if "PROGRAM ENDED AT" not in text:
        res.messages.append("run did not finish")
    trajs = sorted(p.parent.glob("*-pos-1.xyz"))
    if trajs:
        res.atoms, _ = _try_ase(trajs[-1], "xyz")
    return res


# --------------------------------------------------------------------------- QuantumATK


def read_atk(path: str | Path) -> CalcResult:
    """Parse a QuantumATK run written by :func:`reticore.calc.write_atk`.

    ``path`` is the job directory or its ``atk_result.json`` (written by the
    job script itself). Without the JSON, the last ``Total energy`` printed in
    ``atk.log`` is used and the run counts as unfinished.
    """
    import json

    p = Path(path)
    d = p if p.is_dir() else p.parent
    js = d / "atk_result.json" if p.is_dir() else p
    res = CalcResult("atk", str(d), None, False)
    if js.exists():
        data = json.loads(js.read_text())
        res.energy = data.get("energy_ev")
        res.converged = bool(data.get("converged")) and res.energy is not None
        res.magnetization = data.get("magnetization")
        res.magmoms = data.get("magmoms")
        res.max_force = data.get("max_force")
        res.version = data.get("version")
        res.messages += list(data.get("messages", []))
        if data.get("positions") and data.get("symbols"):
            cell = data.get("cell")
            res.atoms = Atoms(
                data["symbols"], positions=data["positions"], cell=cell, pbc=cell is not None
            )
        return res
    log = d / "atk.log"
    if not log.exists():
        res.messages.append("atk_result.json and atk.log not found")
        return res
    text = log.read_text(errors="replace")
    m = re.findall(rf"Total energy\s*=?\s*({_FLOAT})\s*eV", text, flags=re.I)
    res.energy = _f(m[-1]) if m else None
    res.messages.append("no atk_result.json: run did not finish")
    return res


PARSERS = {"vasp": read_vasp, "qe": read_qe, "cp2k": read_cp2k, "atk": read_atk}


def detect_code(path: str | Path) -> str:
    """Guess the code from a run directory or output file."""
    p = Path(path)
    if p.is_dir():
        if (p / "OUTCAR").exists() or (p / "INCAR").exists():
            return "vasp"
        if (p / "atk.py").exists() or (p / "atk_result.json").exists():
            return "atk"
        for name, code in (("pw.out", "qe"), ("cp2k.out", "cp2k")):
            if (p / name).exists():
                return code
        raise ValueError(f"Cannot tell which code ran in {p}")
    if p.name == "atk_result.json":
        return "atk"
    head = p.read_text(errors="replace")[:20000]
    if "Program PWSCF" in head:
        return "qe"
    if "CP2K|" in head:
        return "cp2k"
    if "vasp." in head:
        return "vasp"
    raise ValueError(f"Cannot tell which code wrote {p}")


def read_result(path: str | Path, code: str | None = None) -> CalcResult:
    """Parse ``path`` with the parser for ``code`` (auto-detected if not given).

    For QE and CP2K a directory is accepted and ``pw.out`` / ``cp2k.out`` inside
    it is read.
    """
    p = Path(path)
    code = code or detect_code(p)
    if code in ("qe", "cp2k") and p.is_dir():
        p = p / ("pw.out" if code == "qe" else "cp2k.out")
    return PARSERS[code](p)
