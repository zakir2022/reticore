"""Bundling many calculations for a cluster, and collecting their results.

A *bundle* is a directory with one sub-directory per job, a
``manifest.json`` index, a ``run_one.sh`` that runs a single job, and a
submit script (SLURM or PBS array, or a plain local loop). Copy or untar it on
the cluster, submit, copy it back, then :func:`collect` parses every job.

Site-specific details (partition, account, modules, how each code is
launched) live in a :class:`SchedulerConfig`, which can be loaded from a
TOML file so the same bundle code works on any server::

    # ~/.config/reticore/server.toml
    kind = "slurm"
    header = ["#SBATCH -p normal", "#SBATCH -N 1", "#SBATCH --ntasks-per-node=64", "#SBATCH -t 48:00:00"]
    setup = ["module load vasp/6.4.2"]
    [commands]
    vasp = "mpirun vasp_std > vasp.out"
"""

from __future__ import annotations

import csv
import json
import shlex
import tarfile
from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass, field
from pathlib import Path

from ase import Atoms

from .calc.parsers import read_result
from .calc.writers import write_inputs
from .io import _jsonable, provenance
from .molcalc import (
    read_gamess,
    read_gaussian,
    read_orca,
    write_gamess,
    write_gaussian,
    write_orca,
)

#: Default launch command per code, run inside the job directory.
DEFAULT_COMMANDS = {
    "vasp": "mpirun vasp_std > vasp.out 2>&1",
    "qe": "mpirun pw.x -in pw.in > pw.out 2>&1",
    "cp2k": "mpirun cp2k.psmp -i cp2k.inp -o cp2k.out",
    "atk": 'mpiexec -n "${SLURM_NTASKS:-${NCPUS:-1}}" atkpython atk.py > atk.log 2>&1',
    "orca": '"$(command -v orca)" orca.inp > orca.out 2>&1',
    "gaussian": "g16 < gaussian.com > gaussian.log 2>&1",
    "gamess": 'rungms gamess.inp 00 "${NCPUS:-1}" > gamess.log 2>&1',
}

MOLECULAR_INPUTS = {"orca": "orca.inp", "gaussian": "gaussian.com", "gamess": "gamess.inp"}
MOLECULAR_OUTPUTS = {"orca": "orca.out", "gaussian": "gaussian.log", "gamess": "gamess.log"}
MOLECULAR_WRITERS = {"orca": write_orca, "gaussian": write_gaussian, "gamess": write_gamess}
MOLECULAR_READERS = {"orca": read_orca, "gaussian": read_gaussian, "gamess": read_gamess}
CODES = set(DEFAULT_COMMANDS)


@dataclass
class SchedulerConfig:
    kind: str = "slurm"
    """``"slurm"``, ``"pbs"`` or ``"local"``."""
    header: list[str] = field(default_factory=list)
    """Scheduler directive lines (``#SBATCH ...`` / ``#PBS ...``)."""
    setup: list[str] = field(default_factory=list)
    """Shell lines run before each job (``module load ...``, ``export ...``)."""
    commands: dict[str, str] = field(default_factory=dict)
    """Per-code launch commands overriding :data:`DEFAULT_COMMANDS`."""
    max_parallel: int | None = None
    """Array throttle (SLURM ``%n``)."""

    def command(self, code: str) -> str:
        return self.commands.get(code, DEFAULT_COMMANDS[code])

    @classmethod
    def from_toml(cls, path: str | Path) -> SchedulerConfig:
        import tomllib

        data = tomllib.loads(Path(path).read_text())
        return cls(**data)


@dataclass
class Job:
    name: str
    code: str
    directory: str
    """Path relative to the bundle root."""
    metadata: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.code not in CODES:
            raise ValueError(f"Unknown code {self.code!r}; choose from {sorted(CODES)}")


def make_job(
    root: str | Path,
    name: str,
    atoms: Atoms,
    code: str,
    metadata: Mapping | None = None,
    **writer_kwargs,
) -> Job:
    """Write inputs for one job under ``root/name`` and return its :class:`Job`.

    Periodic codes (``vasp``, ``qe``, ``cp2k``, ``atk``) go through
    :func:`reticore.calc.write_inputs`; molecular codes (``orca``,
    ``gaussian``, ``gamess``) through :mod:`reticore.molcalc`. A ``structure.xyz`` and a
    ``provenance.json`` are written next to the inputs.
    """
    from ase.io import write

    code = code.lower()
    d = Path(root) / name
    d.mkdir(parents=True, exist_ok=True)
    if code in MOLECULAR_INPUTS:
        MOLECULAR_WRITERS[code](atoms, d / MOLECULAR_INPUTS[code], **writer_kwargs)
    else:
        write_inputs(atoms, d, code, **writer_kwargs)
    write(d / "structure.xyz", atoms, format="extxyz")
    meta = dict(metadata or {})
    rec = provenance(atoms, code=code, name=name, writer_kwargs=writer_kwargs, metadata=meta)
    (d / "provenance.json").write_text(json.dumps(rec, indent=2))
    return Job(name=name, code=code, directory=name, metadata=_jsonable(meta))


def atk_smoke_jobs(root: str | Path) -> list[Job]:
    """Three small QuantumATK jobs that exercise every feature the bundles use.

    Run them once on a new QuantumATK installation (a few minutes each on a
    few cores) and check ``atk_api.log`` and ``atk_result.json`` in each:

    * ``smoke_lcao_pbeu``: rock-salt FeO, LCAO PBE+U-D3, spin, two relax steps.
    * ``smoke_pw_pbe``: the same cell, plane-wave PBE, spin, SCF only.
    * ``smoke_lcao_hse``: silicon, LCAO HSE06, SCF only.
    """
    from ase.build import bulk

    feo = bulk("FeO", "rocksalt", a=4.33)
    feo.positions[1] += [0.02, 0.0, 0.0]  # off equilibrium so the relax moves
    si = bulk("Si", "diamond", a=5.43)
    small = {"max_steps": 2, "density_mesh_cutoff_ha": 75.0, "pw_cutoff_ha": 30.0}
    return [
        make_job(
            root,
            "smoke_lcao_pbeu",
            feo,
            "atk",
            metal_index=0,
            unpaired=4,
            ldau={"Fe": (2, 5.3)},
            kpts=(3, 3, 3),
            settings=small,
            metadata={"smoke": True},
        ),
        make_job(
            root,
            "smoke_pw_pbe",
            feo,
            "atk",
            metal_index=0,
            unpaired=4,
            mode="pw",
            task="scf",
            kpts=(3, 3, 3),
            settings=small,
            metadata={"smoke": True},
        ),
        make_job(
            root,
            "smoke_lcao_hse",
            si,
            "atk",
            spin=False,
            functional="HSE06",
            task="scf",
            dispersion=False,
            kpts=(3, 3, 3),
            settings=small,
            metadata={"smoke": True},
        ),
    ]


# --------------------------------------------------------------------------- bundling


_RUN_ONE = """#!/usr/bin/env bash
# Run one job of this bundle: ./run_one.sh <line number in jobs.txt, 1-based>
set -uo pipefail
ROOT="$(cd "$(dirname "${{BASH_SOURCE[0]}}")" && pwd)"
LINE=$(sed -n "${{1}}p" "$ROOT/jobs.txt")
DIR=$(echo "$LINE" | cut -f1)
CODE=$(echo "$LINE" | cut -f2)
cd "$ROOT/$DIR" || exit 1
if [ -f DONE ]; then echo "skip $DIR (DONE)"; exit 0; fi
{setup}
case "$CODE" in
{cases}
  *) echo "unknown code $CODE"; exit 2 ;;
esac
status=$?
if [ $status -eq 0 ]; then touch DONE; else echo $status > FAILED; fi
exit $status
"""


def _submit_script(cfg: SchedulerConfig, n: int, name: str) -> str:
    if cfg.kind == "slurm":
        throttle = f"%{cfg.max_parallel}" if cfg.max_parallel else ""
        head = [
            "#!/usr/bin/env bash",
            f"#SBATCH -J {name}",
            f"#SBATCH --array=1-{n}{throttle}",
            "#SBATCH -o logs/%x_%A_%a.out",
            *cfg.header,
        ]
        body = ['cd "$SLURM_SUBMIT_DIR"', './run_one.sh "$SLURM_ARRAY_TASK_ID"']
    elif cfg.kind == "pbs":
        head = [
            "#!/usr/bin/env bash",
            f"#PBS -N {name}",
            f"#PBS -J 1-{n}",
            "#PBS -o logs/",
            "#PBS -j oe",
            *cfg.header,
        ]
        body = ['cd "$PBS_O_WORKDIR"', './run_one.sh "$PBS_ARRAY_INDEX"']
    elif cfg.kind == "local":
        head = ["#!/usr/bin/env bash", *cfg.header]
        body = ['cd "$(dirname "$0")"', f'for i in $(seq 1 {n}); do ./run_one.sh "$i"; done']
    else:
        raise ValueError(f"Unknown scheduler kind {cfg.kind!r}")
    return "\n".join(head + ["", *body, ""])


def bundle(
    jobs: Iterable[Job],
    root: str | Path,
    scheduler: SchedulerConfig | str | Path | None = None,
    name: str = "reticore",
    archive: bool = False,
) -> Path:
    """Write ``manifest.json``, ``jobs.txt``, ``run_one.sh`` and ``submit.sh`` in ``root``.

    ``scheduler`` is a :class:`SchedulerConfig`, a path to a TOML file, or one
    of ``"slurm"``, ``"pbs"``, ``"local"``. With ``archive`` a
    ``<root>.tar.gz`` is written next to ``root`` and its path returned.
    """
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    jobs = list(jobs)
    if not jobs:
        raise ValueError("No jobs to bundle")
    names = [j.directory for j in jobs]
    if len(set(names)) != len(names):
        raise ValueError("Job directories must be unique")
    if scheduler is None or isinstance(scheduler, str) and scheduler in ("slurm", "pbs", "local"):
        cfg = SchedulerConfig(kind=scheduler or "slurm")
    elif isinstance(scheduler, SchedulerConfig):
        cfg = scheduler
    else:
        cfg = SchedulerConfig.from_toml(scheduler)

    (root / "logs").mkdir(exist_ok=True)
    (root / "jobs.txt").write_text("".join(f"{j.directory}\t{j.code}\n" for j in jobs))
    used = sorted({j.code for j in jobs})
    cases = "\n".join(f"  {c}) {cfg.command(c)} ;;" for c in used)
    run_one = root / "run_one.sh"
    run_one.write_text(_RUN_ONE.format(setup="\n".join(cfg.setup), cases=cases))
    submit = root / "submit.sh"
    submit.write_text(_submit_script(cfg, len(jobs), shlex.quote(name)))
    for f in (run_one, submit):
        f.chmod(0o755)
    manifest = {
        "name": name,
        "scheduler": asdict(cfg),
        "jobs": [asdict(j) for j in jobs],
        "provenance": provenance(tool="reticore.jobs", njobs=len(jobs)),
    }
    (root / "manifest.json").write_text(json.dumps(manifest, indent=2))
    if archive:
        tgz = root.with_name(root.name + ".tar.gz")
        with tarfile.open(tgz, "w:gz") as tar:
            tar.add(root, arcname=root.name)
        return tgz
    return root


# --------------------------------------------------------------------------- collecting


def job_status(root: str | Path, job: Job) -> str:
    """``"done"``, ``"failed"`` or ``"pending"`` from the markers ``run_one.sh`` leaves."""
    d = Path(root) / job.directory
    if (d / "DONE").exists():
        return "done"
    if (d / "FAILED").exists():
        return "failed"
    return "pending"


def collect(root: str | Path, write: bool = True) -> list[dict]:
    """Parse every job in a bundle; write ``results.json`` and ``results.csv``.

    Each row holds the job name, code, status, energy (eV), convergence flag,
    magnetisation (periodic codes), number of excited states (molecular
    codes), any parser messages, and the job's metadata.
    """
    root = Path(root)
    manifest = json.loads((root / "manifest.json").read_text())
    rows = []
    for jd in manifest["jobs"]:
        job = Job(**jd)
        d = root / job.directory
        row = {"name": job.name, "code": job.code, "status": job_status(root, job)}
        try:
            if job.code in MOLECULAR_OUTPUTS:
                out = d / MOLECULAR_OUTPUTS[job.code]
                r = MOLECULAR_READERS[job.code](out)
                row.update(
                    energy=r.energy,
                    converged=r.converged,
                    n_excitations=len(r.excitations),
                    messages="; ".join(r.messages),
                )
            else:
                r = read_result(d, job.code)
                row.update(
                    energy=r.energy,
                    converged=r.converged,
                    magnetization=r.magnetization,
                    max_force=r.max_force,
                    messages="; ".join(r.messages),
                )
        except (FileNotFoundError, ValueError) as e:
            row.update(energy=None, converged=False, messages=str(e))
        row.update({f"meta.{k}": v for k, v in job.metadata.items()})
        rows.append(row)
    if write:
        (root / "results.json").write_text(json.dumps(rows, indent=2, default=str))
        keys: list[str] = []
        for r in rows:
            keys += [k for k in r if k not in keys]
        with open(root / "results.csv", "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=keys)
            w.writeheader()
            w.writerows(rows)
    return rows
