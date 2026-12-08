"""Uncertainty for ML potentials and property models.

:class:`Committee` runs several ASE calculators (for example 3 to 5 MACE
models fine-tuned from different seeds) on the same structure. Its energy and
forces are the committee mean, and the spread tells you when a structure lies
outside the training data, so it goes to DFT instead of being trusted.
:func:`calibrate` checks that spread against real errors on a test set and
returns the factor that turns it into a calibrated standard deviation.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from ase.calculators.calculator import Calculator, all_changes


class Committee(Calculator):
    """Mean of several calculators, with their spread in ``results``.

    Extra results: ``energy_std`` (eV), ``forces_std`` (eV/Å, per atom, the
    norm of the per-component standard deviations), ``max_force_std`` and the
    members' energies ``energies``. ``scale`` multiplies the spreads (use the
    factor from :func:`calibrate`).

    >>> from ase.build import bulk
    >>> from ase.calculators.emt import EMT
    >>> a = bulk("Cu").repeat(2); a.rattle(0.05, seed=1)
    >>> a.calc = Committee([EMT(), EMT()])
    >>> round(a.calc.get_property("energy_std", a), 6)
    0.0
    """

    implemented_properties = [
        "energy",
        "free_energy",
        "forces",
        "energies",
        "energy_std",
        "forces_std",
        "max_force_std",
    ]

    def __init__(self, calculators: Sequence[Calculator], scale: float = 1.0, **kwargs):
        if len(calculators) < 2:
            raise ValueError("a committee needs at least two calculators")
        super().__init__(**kwargs)
        self.calculators = list(calculators)
        self.scale = float(scale)

    def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        es, fs = [], []
        for calc in self.calculators:
            a = self.atoms.copy()
            a.calc = calc
            es.append(a.get_potential_energy())
            fs.append(a.get_forces())
        es, fs = np.array(es), np.array(fs)
        f_std = np.linalg.norm(fs.std(axis=0), axis=1) * self.scale
        self.results = {
            "energy": float(es.mean()),
            "free_energy": float(es.mean()),
            "forces": fs.mean(axis=0),
            "energies": es,
            "energy_std": float(es.std()) * self.scale,
            "forces_std": f_std,
            "max_force_std": float(f_std.max()),
        }


def committee_from_files(paths: Sequence[str], device: str | None = None, **kwargs) -> Committee:
    """Committee of MACE model files (``mace:<path>`` for each)."""
    from .potentials import get_calculator

    return Committee([get_calculator(f"mace:{p}", device=device, **kwargs) for p in paths])


def flag_uncertain(atoms_list, calc: Committee, max_force_std: float = 0.1) -> list[bool]:
    """True for structures whose largest per-atom force spread exceeds ``max_force_std`` (eV/Å)."""
    out = []
    for a in atoms_list:
        b = a.copy()
        b.calc = calc
        out.append(b.calc.get_property("max_force_std", b) > max_force_std)
    return out


@dataclass
class Calibration:
    """How well a predicted spread matches real errors."""

    scale: float
    """Multiply the raw spread by this to get a calibrated standard deviation."""
    spearman: float
    """Rank correlation between spread and absolute error (does the spread find the bad cases?)."""
    coverage_1sigma: float
    """Fraction of errors inside ±1 calibrated sigma (0.68 if Gaussian and calibrated)."""
    coverage_2sigma: float
    nll: float
    """Mean Gaussian negative log-likelihood after calibration (lower is better)."""

    def to_dict(self) -> dict:
        return self.__dict__.copy()


def calibrate(y_true, y_pred, y_std) -> Calibration:
    """Fit one scale factor so that ``scale * y_std`` is a calibrated standard deviation.

    The factor minimises the Gaussian negative log-likelihood, which has the
    closed form ``sqrt(mean((err / std)^2))``.

    >>> import numpy as np
    >>> rng = np.random.default_rng(0); s = rng.uniform(0.1, 1, 4000)
    >>> err = rng.normal(0, 2 * s)
    >>> round(calibrate(err, np.zeros_like(err), s).scale, 1)
    2.0
    """
    from scipy.stats import spearmanr

    y, p, s = (np.asarray(v, float) for v in (y_true, y_pred, y_std))
    ok = ~(np.isnan(y) | np.isnan(p) | np.isnan(s)) & (s > 0)
    err, s = (y - p)[ok], s[ok]
    if len(err) == 0:
        raise ValueError("no valid points to calibrate on")
    scale = float(np.sqrt(np.mean((err / s) ** 2)))
    sig = scale * s
    z = np.abs(err) / sig
    nll = float(np.mean(0.5 * np.log(2 * np.pi * sig**2) + 0.5 * z**2))
    rho = float(spearmanr(s, np.abs(err)).statistic) if len(err) > 2 else float("nan")
    return Calibration(scale, rho, float((z <= 1).mean()), float((z <= 2).mean()), nll)
