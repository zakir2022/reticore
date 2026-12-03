"""Element classifications shared across reticore."""

from __future__ import annotations

#: Elements treated as metals (for open-metal-site detection, cluster charge
#: bookkeeping and so on).
METALS = frozenset(
    """Li Na K Rb Cs Be Mg Ca Sr Ba Al Ga In Sn Pb Bi Sc Ti V Cr Mn Fe Co Ni Cu Zn
    Y Zr Nb Mo Tc Ru Rh Pd Ag Cd La Ce Pr Nd Sm Eu Gd Tb Dy Ho Er Tm Yb Lu Hf Ta W
    Re Os Ir Pt Au Hg""".split()
)

#: Periodic-table group of the d-block metals (used for d-electron counts).
D_BLOCK_GROUP = {
    # 3d
    "Sc": 3,
    "Ti": 4,
    "V": 5,
    "Cr": 6,
    "Mn": 7,
    "Fe": 8,
    "Co": 9,
    "Ni": 10,
    "Cu": 11,
    "Zn": 12,
    # 4d
    "Y": 3,
    "Zr": 4,
    "Nb": 5,
    "Mo": 6,
    "Tc": 7,
    "Ru": 8,
    "Rh": 9,
    "Pd": 10,
    "Ag": 11,
    "Cd": 12,
    # 5d
    "Hf": 4,
    "Ta": 5,
    "W": 6,
    "Re": 7,
    "Os": 8,
    "Ir": 9,
    "Pt": 10,
    "Au": 11,
    "Hg": 12,
}

#: Typical X-H bond lengths (angstrom) used when capping cut bonds.
XH_BOND = {"C": 1.09, "N": 1.01, "O": 0.96, "S": 1.34, "B": 1.19, "Si": 1.48, "P": 1.42}

#: Typical X-C single-bond lengths (angstrom) used for methyl capping.
XC_BOND = {"C": 1.50, "N": 1.47, "O": 1.43, "S": 1.82, "B": 1.56, "Si": 1.87, "P": 1.84}


def is_metal(symbol: str) -> bool:
    return symbol in METALS
