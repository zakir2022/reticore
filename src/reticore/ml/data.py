"""Training sets for ML potentials from your own DFT and quantum-chemistry runs.

Every ionic step of a relaxation is a labelled structure (energy and forces),
so one 15-hour GAMESS optimisation of a metal-N4 cluster gives tens of
training frames, not one. :func:`collect` reads a set of outputs,
:func:`split` divides them without letting steps of one run leak between the
sets, and :func:`write_dataset` writes ``train/valid/test.extxyz`` plus a
manifest, ready for MACE fine-tuning (``energy_key=REF_energy``,
``forces_key=REF_forces``).

Supported outputs: GAMESS-US optimisation and gradient logs (parsed here),
VASP ``OUTCAR`` / ``vasprun.xml`` and Quantum ESPRESSO ``pw.out`` (through
ASE), and extended XYZ files that already carry energies and forces.

Labels are stored under ``REF_`` keys so that attaching a calculator later
never overwrites them: ``atoms.info["REF_energy"]`` (eV) and
``atoms.arrays["REF_forces"]`` (eV/Å). ``info`` also carries ``source``,
``step``, ``code``, ``charge``, ``spin_multiplicity`` (molecular codes) and
``metal`` (the transition metals present, for metal-wise splits).
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Callable, Iterable, Sequence
from pathlib import Path

import numpy as np
from ase import Atoms
from ase.data import chemical_symbols
from ase.units import Bohr, Hartree

_FLOAT = r"[-+]?\d+\.\d*(?:[EeDd][-+]?\d+)?"
ENERGY_KEY = "REF_energy"
FORCES_KEY = "REF_forces"

_TM = set(chemical_symbols[21:31] + chemical_symbols[39:49] + chemical_symbols[57:81])


def metals_in(atoms: Atoms) -> str:
    """Transition and rare-earth metals present, sorted and joined (``"Co"``, ``"CoFe"``, ``""``)."""
    return "".join(sorted(set(atoms.get_chemical_symbols()) & _TM))


def label(atoms: Atoms, energy: float, forces: np.ndarray, **info) -> Atoms:
    """Copy of ``atoms`` with reference energy (eV) and forces (eV/Å) stored under ``REF_`` keys."""
    a = atoms.copy()
    a.calc = None
    a.info[ENERGY_KEY] = float(energy)
    a.arrays[FORCES_KEY] = np.asarray(forces, float).reshape(len(a), 3)
    a.info.setdefault("metal", metals_in(a))
    a.info.update({k: v for k, v in info.items() if v is not None})
    return a


# --------------------------------------------------------------------------- GAMESS


def read_gamess_frames(path: str | Path) -> list[Atoms]:
    """Every geometry of a GAMESS-US log that has a Cartesian gradient, labelled.

    Works for ``RUNTYP=OPTIMIZE`` (one frame per ``NSERCH`` point) and
    ``RUNTYP=GRADIENT``. The energy of a frame is the last ``FINAL ... ENERGY
    IS`` before its gradient table; the geometry is the last ``COORDINATES OF
    ALL ATOMS ARE (ANGS)`` block (or the input ``ATOMIC COORDINATES (BOHR)``).
    A frame whose gradient table does not match the geometry is skipped.
    """
    p = Path(path)
    lines = p.read_text(errors="replace").splitlines()
    charge = mult = None
    for ln in lines[:5000]:
        m = re.search(r"\bMULT\s*=\s*(\d+)\s+ICHARG=\s*(-?\d+)", ln)
        if m:
            mult, charge = int(m.group(1)), int(m.group(2))
            break

    coord_row = re.compile(rf"^\s*\S+\s+(\d+\.\d*)\s+({_FLOAT})\s+({_FLOAT})\s+({_FLOAT})\s*$")
    grad_row = re.compile(
        rf"^\s*(\d+)\s+(\S+)\s+(\d+\.\d*)\s+({_FLOAT})\s+({_FLOAT})\s+({_FLOAT})\s*$"
    )

    frames: list[Atoms] = []
    geom: Atoms | None = None
    energy = None
    nserch = None
    i = 0
    while i < len(lines):
        ln = lines[i]
        if "COORDINATES OF ALL ATOMS ARE (ANGS)" in ln or re.search(
            r"ATOMIC\s+COORDINATES \(BOHR\)", ln
        ):
            scale = 1.0 if "ANGS" in ln else Bohr
            j = i + 1
            rows = []
            while j < len(lines) and j < i + 4 and not coord_row.match(lines[j]):
                j += 1
            while j < len(lines):
                m = coord_row.match(lines[j])
                if not m:
                    break
                rows.append(m)
                j += 1
            if rows:
                geom = Atoms(
                    [chemical_symbols[int(round(float(m.group(1))))] for m in rows],
                    positions=[[float(m.group(k)) * scale for k in (2, 3, 4)] for m in rows],
                )
            i = j
            continue
        m = re.search(rf"FINAL \S+ ENERGY IS\s+({_FLOAT})", ln)
        if m:
            energy = float(m.group(1)) * Hartree
        m = re.search(r"NSERCH\s*=\s*(\d+)", ln)
        if m:
            nserch = int(m.group(1))
        if "GRADIENT (HARTREE/BOHR)" in ln:
            j = i + 1
            while j < len(lines) and j < i + 6 and not grad_row.match(lines[j]):
                j += 1
            rows = []
            while j < len(lines):
                g = grad_row.match(lines[j])
                if not g:
                    break
                rows.append(g)
                j += 1
            if geom is not None and energy is not None and len(rows) == len(geom):
                grad = np.array([[float(g.group(k)) for k in (4, 5, 6)] for g in rows])
                frames.append(
                    label(
                        geom,
                        energy,
                        -grad * Hartree / Bohr,
                        source=str(p),
                        step=nserch if nserch is not None else len(frames),
                        code="gamess",
                        charge=charge,
                        spin_multiplicity=mult,
                    )
                )
            i = j
            continue
        i += 1
    return frames


# --------------------------------------------------------------------------- ASE-read codes


def _ase_frames(path: Path, fmt: str, code: str) -> list[Atoms]:
    from ase.io import read

    out = []
    for k, a in enumerate(read(path, index=":", format=fmt)):
        try:
            e = a.get_potential_energy()
            f = a.get_forces()
        except Exception:  # noqa: BLE001 - a step without results is skipped
            continue
        out.append(label(a, e, f, source=str(path), step=k, code=code))
    return out


def _extxyz_frames(path: Path) -> list[Atoms]:
    from ase.io import read

    out = []
    for k, a in enumerate(read(path, index=":", format="extxyz")):
        if ENERGY_KEY in a.info and FORCES_KEY in a.arrays:
            a.info.setdefault("source", str(path))
            a.info.setdefault("step", k)
            a.info.setdefault("metal", metals_in(a))
            out.append(a)
            continue
        try:
            e, f = a.get_potential_energy(), a.get_forces()
        except Exception:  # noqa: BLE001
            continue
        out.append(label(a, e, f, source=str(path), step=k, code="extxyz"))
    return out


def detect_format(path: str | Path) -> str:
    """``gamess``, ``vasp``, ``vasp-xml``, ``qe`` or ``extxyz`` for an output file or run directory."""
    p = Path(path)
    if p.is_dir():
        if (p / "vasprun.xml").exists():
            return "vasp-xml"
        if (p / "OUTCAR").exists():
            return "vasp"
        if (p / "pw.out").exists():
            return "qe"
        raise ValueError(f"no supported output in {p}")
    if p.name.startswith("OUTCAR"):
        return "vasp"
    if p.name.endswith("vasprun.xml"):
        return "vasp-xml"
    if p.suffix in (".xyz", ".extxyz"):
        return "extxyz"
    head = p.read_text(errors="replace")[:30000]
    if "GAMESS" in head:
        return "gamess"
    if "Program PWSCF" in head:
        return "qe"
    raise ValueError(f"Cannot tell which code wrote {p}")


def read_frames(path: str | Path, fmt: str | None = None) -> list[Atoms]:
    """Labelled frames from one output file or run directory (format auto-detected)."""
    p = Path(path)
    fmt = fmt or detect_format(p)
    if p.is_dir():
        p = p / {"vasp": "OUTCAR", "vasp-xml": "vasprun.xml", "qe": "pw.out"}[fmt]
    if fmt == "gamess":
        return read_gamess_frames(p)
    if fmt == "vasp":
        return _ase_frames(p, "vasp-out", "vasp")
    if fmt == "vasp-xml":
        return _ase_frames(p, "vasp-xml", "vasp")
    if fmt == "qe":
        return _ase_frames(p, "espresso-out", "qe")
    if fmt == "extxyz":
        return _extxyz_frames(p)
    raise ValueError(f"unsupported format {fmt!r}")


def collect(
    paths: Iterable[str | Path],
    every: int = 1,
    max_force: float | None = 50.0,
    keep_last: bool = True,
    info: dict | None = None,
    on_error: str = "warn",
) -> list[Atoms]:
    """Labelled frames from many outputs.

    ``every`` keeps every n-th step of each run (consecutive steps of a
    relaxation are nearly identical), always keeping the last one when
    ``keep_last``. Frames with any force above ``max_force`` (eV/Å) are
    dropped as broken SCF steps. ``info`` is added to every frame (for
    example ``{"config_type": "cluster", "protocol": "<hash>"}``).
    ``on_error``: ``"warn"`` skips unreadable files with a warning, ``"raise"`` stops.
    """
    import warnings

    frames: list[Atoms] = []
    for path in paths:
        try:
            run = read_frames(path)
        except Exception as exc:
            if on_error == "raise":
                raise
            warnings.warn(f"skipped {path}: {exc}", stacklevel=2)
            continue
        if not run:
            continue
        keep = set(range(0, len(run), max(1, every)))
        if keep_last:
            keep.add(len(run) - 1)
        for k in sorted(keep):
            a = run[k]
            if max_force is not None and np.abs(a.arrays[FORCES_KEY]).max() > max_force:
                continue
            if info:
                a.info.update(info)
            frames.append(a)
    return frames


# --------------------------------------------------------------------------- splits


def split(
    frames: Sequence[Atoms],
    valid: float = 0.1,
    test: float = 0.1,
    group: str | Callable[[Atoms], str] = "source",
    hold_out: dict[str, Iterable[str]] | None = None,
    seed: int = 0,
) -> dict[str, list[Atoms]]:
    """Divide frames into ``train``, ``valid`` and ``test`` by group, never inside one.

    ``group`` is an ``info`` key or a function of a frame (default: the output
    file, so all steps of one relaxation stay together). ``hold_out`` puts
    whole classes into the test set to measure transfer, e.g.
    ``{"metal": ["Mn"]}`` or ``{"config_type": ["periodic"]}``; ``test`` is
    then only applied to the rest if it is > 0.
    """
    key = group if callable(group) else (lambda a: str(a.info.get(group, "")))
    held = {k: {str(v) for v in vals} for k, vals in (hold_out or {}).items()}
    out: dict[str, list[Atoms]] = {"train": [], "valid": [], "test": []}
    rest: dict[str, list[Atoms]] = {}
    for a in frames:
        if any(str(a.info.get(k, "")) in vals for k, vals in held.items()):
            out["test"].append(a)
        else:
            rest.setdefault(key(a), []).append(a)
    names = sorted(rest)
    rng = np.random.default_rng(seed)
    rng.shuffle(names)
    n = len(names)
    n_test = int(round(test * n))
    n_valid = int(round(valid * n))
    if n >= 3:  # small sets: still at least one run in each requested part
        n_test = max(n_test, int(test > 0 and not held))
        n_valid = max(n_valid, int(valid > 0))
    for k, name in enumerate(names):
        part = "test" if k < n_test else "valid" if k < n_test + n_valid else "train"
        out[part].extend(rest[name])
    return out


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_dataset(
    frames: Sequence[Atoms] | dict[str, Sequence[Atoms]],
    outdir: str | Path,
    **split_kwargs,
) -> dict:
    """Write ``train/valid/test.extxyz`` and ``manifest.json``; return the manifest.

    ``frames`` is either a list (split here with :func:`split` and
    ``split_kwargs``) or an already split ``{"train": [...], ...}`` dict.
    The manifest lists counts, elements, metals, sources and file hashes so
    a fine-tuned model can be traced back to its data.
    """
    from ase.io import write

    parts = frames if isinstance(frames, dict) else split(frames, **split_kwargs)
    out = Path(outdir)
    out.mkdir(parents=True, exist_ok=True)
    manifest: dict = {"energy_key": ENERGY_KEY, "forces_key": FORCES_KEY, "sets": {}}
    for name, fr in parts.items():
        if not fr:
            continue
        path = out / f"{name}.extxyz"
        write(path, list(fr), format="extxyz")
        manifest["sets"][name] = {
            "file": path.name,
            "n_frames": len(fr),
            "n_runs": len({a.info.get("source") for a in fr}),
            "elements": sorted({s for a in fr for s in a.get_chemical_symbols()}),
            "metals": sorted({a.info.get("metal", "") for a in fr} - {""}),
            "sources": sorted({str(a.info.get("source")) for a in fr}),
            "sha256": _sha(path),
        }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest
