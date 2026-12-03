"""Periodic DFT input writers for VASP, Quantum ESPRESSO and CP2K.

The defaults are starting points for spin-polarised, dispersion-corrected
single-site calculations. Review them for your system; in particular choose
pseudopotentials / POTCARs and Hubbard U values yourself.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
from ase import Atoms
from ase.io import write

VASP_DEFAULTS = {
    "PREC": "Accurate",
    "ENCUT": 500,
    "EDIFF": 1e-5,
    "EDIFFG": -0.03,
    "IBRION": 2,
    "ISIF": 2,
    "NSW": 300,
    "ISMEAR": 0,
    "SIGMA": 0.05,
    "ISPIN": 2,
    "IVDW": 12,
    "LASPH": ".TRUE.",
    "LREAL": "Auto",
    "LORBIT": 11,
    "LCHARG": ".TRUE.",
    "LWAVE": ".FALSE.",
}


def kpoint_grid(atoms: Atoms, density: float = 25.0) -> tuple[int, int, int]:
    """Gamma-centred grid with ``n_i = ceil(density / |a_i|)``; 1 along non-periodic axes."""
    lengths = atoms.cell.lengths()
    return tuple(
        max(1, math.ceil(density / L)) if (p and L > 0) else 1
        for L, p in zip(lengths, atoms.pbc, strict=False)
    )


def _species_sorted(atoms: Atoms) -> tuple[Atoms, np.ndarray]:
    order = []
    seen = []
    for s in atoms.get_chemical_symbols():
        if s not in seen:
            seen.append(s)
    for s in seen:
        order += [i for i, a in enumerate(atoms) if a.symbol == s]
    order = np.array(order)
    return atoms[order], order


def _species_order(atoms: Atoms) -> list[str]:
    seen: list[str] = []
    for s in atoms.get_chemical_symbols():
        if s not in seen:
            seen.append(s)
    return seen


def _ldau_tags(species: list[str], ldau: dict[str, tuple[int, float]]) -> dict:
    L = [ldau[s][0] if s in ldau else -1 for s in species]
    U = [ldau[s][1] if s in ldau else 0.0 for s in species]
    return {
        "LDAU": ".TRUE.",
        "LDAUTYPE": 2,
        "LDAUL": " ".join(str(x) for x in L),
        "LDAUU": " ".join(f"{x:g}" for x in U),
        "LDAUJ": " ".join("0" for _ in species),
        "LMAXMIX": 4 if max(L) <= 2 else 6,
    }


def _fmt(v) -> str:
    if isinstance(v, bool):
        return ".TRUE." if v else ".FALSE."
    return str(v)


def _compress(values: np.ndarray) -> str:
    """VASP run-length notation, e.g. ``3*0 1 2*0``."""
    out, k = [], 0
    vals = [float(f"{x:g}") for x in values]
    while k < len(vals):
        n = 1
        while k + n < len(vals) and vals[k + n] == vals[k]:
            n += 1
        out.append(f"{n}*{vals[k]:g}" if n > 1 else f"{vals[k]:g}")
        k += n
    return " ".join(out)


def _magmoms(atoms: Atoms, metal_index: int | None, unpaired: int | None) -> np.ndarray:
    m = np.zeros(len(atoms))
    if metal_index is not None:
        m[metal_index] = float(unpaired if unpaired is not None else 3) + 0.5
    return m


def write_vasp(
    atoms: Atoms,
    directory: str | Path,
    metal_index: int | None = None,
    unpaired: int | None = None,
    charge: int = 0,
    incar: dict | None = None,
    kpts: tuple[int, int, int] | None = None,
    magmoms: np.ndarray | list[float] | None = None,
    ldau: dict[str, tuple[int, float]] | None = None,
    zval: dict[str, float] | None = None,
) -> Path:
    """Write POSCAR, INCAR and KPOINTS (no POTCAR: supply your own).

    ``unpaired`` fixes the spin state through ``NUPDOWN``. ``magmoms`` gives
    explicit initial moments (in the original atom order) and overrides the
    default of ``unpaired + 0.5`` on ``metal_index``. ``ldau`` maps elements to
    ``(L, U_eff)`` and switches on Dudarev DFT+U (``LDAUTYPE = 2``) for them.

    Charge: give ``zval`` (valence electrons per element of your POTCARs) and
    ``NELECT`` is set to sum(ZVAL) - charge. Without it a non-zero ``charge``
    is only recorded in the INCAR header, so set ``NELECT`` yourself.
    """
    d = Path(directory)
    d.mkdir(parents=True, exist_ok=True)
    srt, order = _species_sorted(atoms)
    if magmoms is not None:
        mag = np.asarray(magmoms, float)[order]
    else:
        mag = _magmoms(atoms, metal_index, unpaired)[order]
    write(d / "POSCAR", srt, format="vasp", direct=True, sort=False)
    params = dict(VASP_DEFAULTS)
    if unpaired is not None:
        params["NUPDOWN"] = unpaired
    species = _species_order(srt)
    if ldau:
        params.update(_ldau_tags(species, ldau))
    need_nelect = bool(charge)
    if zval is not None:
        missing = [s for s in species if s not in zval]
        if missing:
            raise KeyError(f"zval is missing {missing}")
        nel = sum(zval[s] for s in srt.get_chemical_symbols()) - charge
        params["NELECT"] = nel
        need_nelect = False
    params.update(incar or {})
    if "NELECT" in params:
        need_nelect = False
    header = f"# reticore input. Total charge = {charge}" + (
        " -> set NELECT" if need_nelect else ""
    )
    lines = [header]
    lines += [f"{k} = {_fmt(v)}" for k, v in params.items()]
    lines.append("MAGMOM = " + _compress(mag))
    (d / "INCAR").write_text("\n".join(lines) + "\n")
    k = kpts or kpoint_grid(atoms)
    (d / "KPOINTS").write_text(f"reticore\n0\nGamma\n{k[0]} {k[1]} {k[2]}\n0 0 0\n")
    return d


def write_qe(
    atoms: Atoms,
    path: str | Path,
    pseudopotentials: dict[str, str] | None = None,
    metal_index: int | None = None,
    unpaired: int | None = None,
    charge: int = 0,
    input_data: dict | None = None,
    kpts: tuple[int, int, int] | None = None,
) -> Path:
    """Write a Quantum ESPRESSO pw.x input (spin-polarised, Grimme-D3)."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    a = atoms.copy()
    a.set_initial_magnetic_moments(_magmoms(a, metal_index, unpaired))
    data = {
        "control": {"calculation": "relax", "prefix": "reticore", "tprnfor": True},
        "system": {
            "ecutwfc": 50,
            "ecutrho": 400,
            "occupations": "smearing",
            "smearing": "gaussian",
            "degauss": 0.005,
            "nspin": 2,
            "vdw_corr": "dft-d3",
            "tot_charge": charge,
        },
        "electrons": {"conv_thr": 1e-7, "mixing_beta": 0.3},
        "ions": {},
    }
    if unpaired is not None:
        data["system"]["tot_magnetization"] = unpaired
    for sec, vals in (input_data or {}).items():
        data.setdefault(sec, {}).update(vals)
    pps = pseudopotentials or {s: f"{s}.UPF" for s in set(a.get_chemical_symbols())}
    write(
        p,
        a,
        format="espresso-in",
        input_data=data,
        pseudopotentials=pps,
        kpts=kpts or kpoint_grid(atoms),
    )
    return p


def write_cp2k(
    atoms: Atoms,
    path: str | Path,
    unpaired: int | None = None,
    charge: int = 0,
    basis: str = "DZVP-MOLOPT-SR-GTH",
    cutoff: int = 500,
    run_type: str = "GEO_OPT",
    project: str = "reticore",
    extra: str | None = None,
) -> Path:
    """Write a CP2K GPW input (PBE-D3(BJ), UKS, Gamma point).

    ``run_type`` is any CP2K RUN_TYPE (``GEO_OPT``, ``ENERGY``, ``CELL_OPT``
    ...). ``extra`` is raw text appended inside ``&FORCE_EVAL`` (for example
    a ``&PRINT`` block).
    """
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    mult = (unpaired if unpaired is not None else 0) + 1
    kinds = "\n".join(
        f"    &KIND {s}\n      BASIS_SET {basis}\n      POTENTIAL GTH-PBE\n    &END KIND"
        for s in sorted(set(atoms.get_chemical_symbols()))
    )
    coords = "\n".join(f"      {a.symbol} {a.x:.6f} {a.y:.6f} {a.z:.6f}" for a in atoms)
    c = atoms.cell
    periodic = "".join(ax for ax, pb in zip("XYZ", atoms.pbc, strict=False) if pb) or "NONE"
    text = f"""&GLOBAL
  PROJECT {project}
  RUN_TYPE {run_type}
&END GLOBAL
&FORCE_EVAL
  METHOD Quickstep
  &DFT
    BASIS_SET_FILE_NAME BASIS_MOLOPT
    POTENTIAL_FILE_NAME GTH_POTENTIALS
    UKS .TRUE.
    MULTIPLICITY {mult}
    CHARGE {charge}
    &MGRID
      CUTOFF {cutoff}
      REL_CUTOFF 60
    &END MGRID
    &SCF
      SCF_GUESS ATOMIC
      EPS_SCF 1.0E-6
      MAX_SCF 50
      &OT
        MINIMIZER DIIS
        PRECONDITIONER FULL_SINGLE_INVERSE
      &END OT
      &OUTER_SCF
        MAX_SCF 20
      &END OUTER_SCF
    &END SCF
    &XC
      &XC_FUNCTIONAL PBE
      &END XC_FUNCTIONAL
      &VDW_POTENTIAL
        POTENTIAL_TYPE PAIR_POTENTIAL
        &PAIR_POTENTIAL
          TYPE DFTD3(BJ)
          PARAMETER_FILE_NAME dftd3.dat
          REFERENCE_FUNCTIONAL PBE
        &END PAIR_POTENTIAL
      &END VDW_POTENTIAL
    &END XC
  &END DFT
  &SUBSYS
    &CELL
      A {c[0][0]:.6f} {c[0][1]:.6f} {c[0][2]:.6f}
      B {c[1][0]:.6f} {c[1][1]:.6f} {c[1][2]:.6f}
      C {c[2][0]:.6f} {c[2][1]:.6f} {c[2][2]:.6f}
      PERIODIC {periodic}
    &END CELL
    &COORD
{coords}
    &END COORD
{kinds}
  &END SUBSYS
{extra or ""}&END FORCE_EVAL
"""
    p.write_text(text)
    return p


WRITERS = {"vasp": write_vasp, "qe": write_qe, "cp2k": write_cp2k}

#: File name each code's writer is given inside a job directory (VASP takes the directory).
INPUT_NAMES = {"vasp": None, "qe": "pw.in", "cp2k": "cp2k.inp"}


def write_inputs(atoms: Atoms, directory: str | Path, code: str, **kwargs) -> Path:
    """Write inputs for ``code`` into ``directory`` and return the directory.

    Keyword arguments go to the code's writer; ones it does not accept
    (for example ``metal_index`` for CP2K) are dropped, so one call site can
    serve all three codes.
    """
    import inspect

    code = code.lower()
    if code not in WRITERS:
        raise ValueError(f"Unknown code {code!r}; choose from {sorted(WRITERS)}")
    fn = WRITERS[code]
    accepted = inspect.signature(fn).parameters
    kw = {k: v for k, v in kwargs.items() if k in accepted}
    d = Path(directory)
    d.mkdir(parents=True, exist_ok=True)
    name = INPUT_NAMES[code]
    fn(atoms, d if name is None else d / name, **kw)
    return d
