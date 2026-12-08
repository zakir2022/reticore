"""Machine learning shared by the reticore tools.

potentials  one registry of ML interatomic potentials (MACE, Orb, MatterSim, SevenNet, UMA)
data        labelled training sets (energies, forces) from GAMESS, VASP and QE runs
uncertainty committees of potentials, calibration of predicted spreads
tabular     property models with uncertainty (tree ensemble, Gaussian process, conformal)
active      choosing the next DFT runs (uncertainty, UCB, expected improvement, diversity, budget)

``tabular`` needs scikit-learn (``pip install "reticore[ml]"``); it is imported
on use, not here.
"""

from .active import Selection, acquisition, select
from .data import collect, read_frames, read_gamess_frames, split, write_dataset
from .potentials import REGISTRY, available, get_calculator, register
from .uncertainty import Calibration, Committee, calibrate, flag_uncertain

__all__ = [
    "REGISTRY",
    "Calibration",
    "Committee",
    "Selection",
    "acquisition",
    "calibrate",
    "flag_uncertain",
    "select",
    "available",
    "collect",
    "get_calculator",
    "read_frames",
    "read_gamess_frames",
    "register",
    "split",
    "write_dataset",
]
