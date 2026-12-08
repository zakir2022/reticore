"""Fine-tuning ML potentials on your own data, as job bundles for the server.

:func:`write_finetune_bundle` takes a data set written by
:func:`reticore.ml.data.write_dataset` and writes one MACE training job per
seed (a committee, so the models can report their own uncertainty), plus
``run_one.sh`` and ``submit.sh`` in the same layout as :mod:`reticore.jobs`.
By default it uses multihead replay fine-tuning of MACE-MP-0: the foundation
model keeps training on a replay sample of its original data, so it does not
forget general chemistry while it learns yours.

:func:`evaluate` measures any calculator (a fine-tuned model, a committee, a
universal potential) on a labelled test set: energy error per atom, force
error, and how well a committee's spread predicts its errors.

Fine-tuning runs best on a GPU (minutes to hours); on CPUs it works but is
much slower. See the MACE documentation on fine-tuning for all options.
"""

from __future__ import annotations

import json
import shlex
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from .data import ENERGY_KEY, FORCES_KEY

# run_train flags that are bare switches (argparse store_true), not key=value
_SWITCHES = {"ema", "swa", "stage_two", "amsgrad", "restart_latest", "save_cpu", "distributed"}


@dataclass
class FinetuneConfig:
    """Settings for ``python -m mace.cli.run_train``.

    ``foundation_model`` is ``"small"``, ``"medium"`` or ``"large"``
    (MACE-MP-0) or a path to a MACE model file. ``E0s`` is ``"foundation"``
    (the foundation model's isolated-atom energies; fine for PBE-like
    periodic data), a path, or a dict ``{Z: energy_eV}`` from your own
    isolated-atom calculations (needed for a different functional or for
    molecular data). ``extra`` adds or overrides any ``run_train`` flag.
    """

    foundation_model: str = "medium"
    multihead: bool = True
    E0s: str | Mapping[int, float] = "foundation"
    num_samples_pt: int = 10000
    max_num_epochs: int = 100
    batch_size: int = 4
    lr: float = 0.005
    energy_weight: float = 1.0
    forces_weight: float = 10.0
    device: str = "cuda"
    default_dtype: str = "float64"
    extra: dict = field(default_factory=dict)

    def flags(self, name: str, data_dir: str, seed: int, has_test: bool) -> list[str]:
        e0s = (
            self.E0s
            if isinstance(self.E0s, str)
            else json.dumps({int(k): float(v) for k, v in self.E0s.items()})
        )
        f = {
            "name": name,
            "seed": seed,
            "foundation_model": self.foundation_model,
            "train_file": f"{data_dir}/train.extxyz",
            "valid_file": f"{data_dir}/valid.extxyz",
            "energy_key": ENERGY_KEY,
            "forces_key": FORCES_KEY,
            "E0s": e0s,
            "max_num_epochs": self.max_num_epochs,
            "batch_size": self.batch_size,
            "lr": self.lr,
            "energy_weight": self.energy_weight,
            "forces_weight": self.forces_weight,
            "device": self.device,
            "default_dtype": self.default_dtype,
            "ema": True,
            "ema_decay": 0.99,
            "swa": True,
            "model_dir": "model",
            "checkpoints_dir": "checkpoints",
            "results_dir": "results",
            "log_dir": "logs",
        }
        if has_test:
            f["test_file"] = f"{data_dir}/test.extxyz"
        if self.multihead:
            f |= {"multiheads_finetuning": True, "num_samples_pt": self.num_samples_pt}
        else:
            f["multiheads_finetuning"] = False
        f |= self.extra
        out = []
        for k, v in f.items():
            if v is None or v is False and k in _SWITCHES:
                continue
            out.append(f"--{k}" if v is True and k in _SWITCHES else f"--{k}={v}")
        return out


def write_finetune_bundle(
    dataset: str | Path,
    root: str | Path,
    config: FinetuneConfig | None = None,
    seeds: Sequence[int] = (0, 1, 2),
    name: str = "finetune",
    scheduler=None,
) -> Path:
    """Write a bundle of MACE fine-tuning jobs, one per seed; return ``root``.

    ``dataset`` is a directory from :func:`~reticore.ml.data.write_dataset`;
    it is copied into the bundle so the bundle is self-contained. After the
    run, ``<root>/<name>_s<seed>/model/<name>_s<seed>.model`` (or the
    ``_stagetwo`` / SWA variant MACE writes) is the model; pass the files to
    :func:`reticore.ml.uncertainty.committee_from_files`.
    ``scheduler`` is as in :func:`reticore.jobs.bundle`.
    """
    import shutil

    from ..io import provenance
    from ..jobs import _RUN_ONE, SchedulerConfig, _submit_script

    cfg = config or FinetuneConfig()
    ds = Path(dataset)
    if not (ds / "train.extxyz").exists() or not (ds / "valid.extxyz").exists():
        raise FileNotFoundError(f"{ds} needs train.extxyz and valid.extxyz (write_dataset)")
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    data = root / "data"
    if data.exists():
        shutil.rmtree(data)
    shutil.copytree(ds, data)
    has_test = (data / "test.extxyz").exists()

    if scheduler is None or isinstance(scheduler, str) and scheduler in ("slurm", "pbs", "local"):
        sched = SchedulerConfig(kind=scheduler or "slurm")
    elif isinstance(scheduler, SchedulerConfig):
        sched = scheduler
    else:
        sched = SchedulerConfig.from_toml(scheduler)

    jobs = []
    for seed in seeds:
        job = f"{name}_s{seed}"
        d = root / job
        d.mkdir(exist_ok=True)
        args = cfg.flags(job, "../data", seed, has_test)
        script = ["#!/usr/bin/env bash", "set -euo pipefail", "python -m mace.cli.run_train \\"]
        script += [f"    {shlex.quote(a)} \\" for a in args[:-1]] + [f"    {shlex.quote(args[-1])}"]
        (d / "train.sh").write_text("\n".join(script) + "\n")
        (d / "train.sh").chmod(0o755)
        jobs.append(job)

    (root / "logs").mkdir(exist_ok=True)
    (root / "jobs.txt").write_text("".join(f"{j}\tmace\n" for j in jobs))
    cmd = sched.commands.get("mace", "./train.sh > train.log 2>&1")
    run_one = root / "run_one.sh"
    run_one.write_text(_RUN_ONE.format(setup="\n".join(sched.setup), cases=f"  mace) {cmd} ;;"))
    submit = root / "submit.sh"
    submit.write_text(_submit_script(sched, len(jobs), shlex.quote(name)))
    for f in (run_one, submit):
        f.chmod(0o755)
    manifest = {
        "name": name,
        "kind": "mace-finetune",
        "config": asdict(cfg) | {"E0s": cfg.E0s if isinstance(cfg.E0s, str) else dict(cfg.E0s)},
        "seeds": list(seeds),
        "jobs": jobs,
        "dataset": json.loads((data / "manifest.json").read_text())
        if (data / "manifest.json").exists()
        else None,
        "scheduler": asdict(sched),
        "provenance": provenance(tool="reticore.ml.finetune", njobs=len(jobs)),
    }
    (root / "manifest.json").write_text(json.dumps(manifest, indent=2, default=str))
    return root


def find_models(root: str | Path) -> list[Path]:
    """Trained model files of a finished bundle, one per seed (SWA / stage-two model preferred)."""
    out = []
    for job in json.loads((Path(root) / "manifest.json").read_text())["jobs"]:
        d = Path(root) / job
        cands = sorted(d.glob("**/*.model"))
        if not cands:
            continue
        pref = [c for c in cands if "stagetwo" in c.name or "swa" in c.name]
        out.append((pref or cands)[-1])
    return out


def evaluate(calc, frames, per_atom: bool = True) -> dict:
    """Errors of ``calc`` on labelled frames (``REF_energy``, ``REF_forces``).

    Returns energy MAE and RMSE (eV/atom if ``per_atom``), force MAE and RMSE
    (eV/Å per component), the number of frames, and for a
    :class:`~reticore.ml.uncertainty.Committee` the calibration of its force
    spread against the actual per-atom force errors.
    """
    from .uncertainty import Committee, calibrate

    de, df, f_err, f_std = [], [], [], []
    for a in frames:
        b = a.copy()
        b.calc = calc
        e = b.get_potential_energy()
        f = b.get_forces()
        n = len(b) if per_atom else 1
        de.append((e - a.info[ENERGY_KEY]) / n)
        diff = f - a.arrays[FORCES_KEY]
        df.append(diff.ravel())
        if isinstance(calc, Committee):
            f_err.append(np.linalg.norm(diff, axis=1))
            f_std.append(calc.results["forces_std"])
    de = np.array(de)
    df = np.concatenate(df) if df else np.array([])
    res = {
        "n_frames": len(de),
        "energy_mae": float(np.abs(de).mean()),
        "energy_rmse": float(np.sqrt((de**2).mean())),
        "forces_mae": float(np.abs(df).mean()),
        "forces_rmse": float(np.sqrt((df**2).mean())),
        "energy_unit": "eV/atom" if per_atom else "eV",
    }
    if f_err:
        e_all, s_all = np.concatenate(f_err), np.concatenate(f_std)
        if (s_all > 0).any():
            res["forces_calibration"] = calibrate(e_all, np.zeros_like(e_all), s_all).to_dict()
    return res
