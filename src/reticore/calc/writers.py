"""Periodic DFT input writers for VASP, Quantum ESPRESSO, CP2K and QuantumATK.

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


# --------------------------------------------------------------------------- QuantumATK

#: Defaults of the QuantumATK (atkpython) jobs.
ATK_DEFAULTS = {
    "basis": "Medium",  # BasisGGAPseudoDojo.Medium (LCAO)
    "density_mesh_cutoff_ha": 105.0,  # LCAO real-space mesh
    "pw_cutoff_ha": 40.0,  # plane-wave cutoff (PseudoDojo normal hint ~ 35-45 Ha)
    "smearing_ev": 0.05,
    "scf_tolerance": 1e-5,
    "scf_max_steps": 200,
    "scf_damping": 0.1,
    "fmax": 0.03,
    "max_steps": 300,
}


def _max_spin(symbol: str) -> float:
    from ase.data import atomic_numbers

    z = atomic_numbers[symbol]
    if 21 <= z <= 30 or 39 <= z <= 48 or 72 <= z <= 80:
        return 5.0
    if 57 <= z <= 71 or 89 <= z <= 103:
        return 7.0
    return 1.0 if z <= 2 else 3.0


def _gap_kpoints(atoms: Atoms, kpts, extra) -> list[list[float]]:
    """Gamma-centred mesh points (fractional) plus ``extra`` k-points."""
    k = kpts or (kpoint_grid(atoms) if atoms.pbc.any() else (1, 1, 1))
    axes = [np.arange(n) / n for n in k]
    pts = [
        [round(float(a), 6), round(float(b), 6), round(float(c), 6)]
        for a in axes[0]
        for b in axes[1]
        for c in axes[2]
    ]
    if extra is not None:
        pts += [[round(float(x), 6) for x in q] for q in np.asarray(extra, float)]
    return pts


def write_atk(
    atoms: Atoms,
    path: str | Path,
    metal_index: int | None = None,
    unpaired: int | None = None,
    charge: int = 0,
    kpts: tuple[int, int, int] | None = None,
    magmoms: np.ndarray | list[float] | None = None,
    ldau: dict[str, tuple[int, float]] | None = None,
    mode: str = "lcao",
    functional: str = "PBE",
    task: str = "relax",
    spin: bool = True,
    dispersion: bool = True,
    fixed: list[int] | None = None,
    settings: dict | None = None,
    band_gap: bool = False,
    gap_kpoints: np.ndarray | list | None = None,
    structure_from: str | None = None,
    slab: bool = False,
) -> Path:
    """Write a QuantumATK job script (``atk.py``, run with ``atkpython``).

    ``mode`` is ``"lcao"`` (default; PseudoDojo Medium basis, fast) or ``"pw"``
    (plane waves). ``functional`` is ``"PBE"`` or ``"HSE06"``. ``task`` is
    ``"relax"``, ``"cellrelax"`` or ``"scf"``. ``ldau`` maps elements to
    ``(L, U_eff)`` and adds Dudarev-like DFT+U (``hubbard_term=Dual``) on their
    d shell (LCAO). Initial moments: ``magmoms`` per atom, or ``unpaired`` on
    ``metal_index`` (as for VASP); they become ``InitialSpin`` scaled spins.
    QuantumATK has no ``NUPDOWN``: each spin state is started from its own
    initial moments and ``atk_result.json`` reports the moment reached, so check
    it. ``settings`` overrides :data:`ATK_DEFAULTS`. ``band_gap`` also
    evaluates the bands on the SCF k-mesh plus ``gap_kpoints`` (fractional,
    e.g. a band path) and stores the gap, VBM and CBM (eV, relative to the
    Fermi level) in ``atk_result.json``. ``structure_from`` names an earlier
    job's ``atk_result.json`` (relative to the job folder) whose converged
    structure replaces ``atoms`` at run time, so steps can be chained.
    ``slab=True`` (vacuum along z) uses Neumann boundary conditions at both
    vacuum ends in LCAO (QuantumATK's counterpart of a dipole correction) and,
    with ``task="cellrelax"``, keeps the c axis fixed so only the in-plane cell
    relaxes.

    The script writes ``atk_result.json``, which :func:`reticore.calc.read_atk`
    reads.
    """
    import pprint

    from ase.data import atomic_names

    if mode not in ("lcao", "pw"):
        raise ValueError("mode must be 'lcao' or 'pw'")
    if task not in ("relax", "cellrelax", "scf"):
        raise ValueError("task must be 'relax', 'cellrelax' or 'scf'")
    if functional.upper() not in ("PBE", "HSE06"):
        raise ValueError("functional must be 'PBE' or 'HSE06'")
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    syms = atoms.get_chemical_symbols()
    if magmoms is not None:
        mag = np.asarray(magmoms, float)
    else:
        mag = _magmoms(atoms, metal_index, unpaired)
    scaled = [float(np.clip(m / _max_spin(s), -1.0, 1.0)) for s, m in zip(syms, mag, strict=True)]
    periodic = bool(atoms.pbc.any())
    cfg = dict(ATK_DEFAULTS)
    cfg.update(settings or {})
    hub = {el: float(u) for el, (_l, u) in (ldau or {}).items() if el in syms and u}
    cfg.update(
        symbols=syms,
        element_names=[atomic_names[atoms.numbers[i]] for i in range(len(atoms))],
        positions=[[round(float(x), 8) for x in r] for r in atoms.positions],
        cell=[[round(float(x), 8) for x in v] for v in atoms.cell] if periodic else None,
        periodic=periodic,
        kpts=list(kpts or (kpoint_grid(atoms) if periodic else (1, 1, 1))),
        mode=mode,
        functional=functional.upper(),
        task=task,
        spin=bool(spin),
        scaled_spins=scaled,
        unpaired=unpaired,
        hubbard=hub,
        hubbard_shell_index={el: 3 for el in hub},
        dispersion=bool(dispersion),
        charge=int(charge),
        fixed=sorted(int(i) for i in (fixed or [])),
        band_gap=bool(band_gap),
        structure_from=structure_from,
        slab=bool(slab),
        band_gap_kpoints=_gap_kpoints(atoms, kpts, gap_kpoints) if band_gap else None,
    )
    from importlib import resources

    runner = resources.files("reticore.calc").joinpath("atk_runner.txt").read_text()
    head = (
        "# QuantumATK job written by reticore. Run: atkpython atk.py > atk.log\n"
        "# (or mpiexec -n N atkpython atk.py). Results: atk_result.json\n"
        f"SETTINGS = {pprint.pformat(cfg, width=99, sort_dicts=False)}\n"
        "SETTINGS['positions'] = __import__('numpy').array(SETTINGS['positions'])\n"
        "SETTINGS['cell'] = SETTINGS['cell'] and __import__('numpy').array(SETTINGS['cell'])\n"
        "SETTINGS['fixed'] = SETTINGS['fixed'] or []\n\n"
    )
    p.write_text(head + runner)
    return p


WRITERS = {"vasp": write_vasp, "qe": write_qe, "cp2k": write_cp2k, "atk": write_atk}

#: File name each code's writer is given inside a job directory (VASP takes the directory).
INPUT_NAMES = {"vasp": None, "qe": "pw.in", "cp2k": "cp2k.inp", "atk": "atk.py"}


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
