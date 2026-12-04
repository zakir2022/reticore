"""A tiny stand-in for the atkpython namespace, enough to execute reticore's
QuantumATK job scripts in tests (QuantumATK itself is commercial)."""

from __future__ import annotations

import numpy as np


class Q:
    """Physical quantity: a value in reticore's units (A, eV)."""

    __array_ufunc__ = None

    def __init__(self, v):
        self.v = np.asarray(v, float) if not isinstance(v, (int, float)) else float(v)

    def __mul__(self, o):
        return Q(self.v * (o.v if isinstance(o, Q) else o))

    __rmul__ = __mul__

    def __truediv__(self, o):
        return Q(self.v / (o.v if isinstance(o, Q) else o))

    def inUnitsOf(self, unit):
        return self.v


class Any_:
    """Accepts any construction; records keyword arguments."""

    calls: list = []

    def __init__(self, *a, **k):
        self.a, self.k = a, k
        Any_.calls.append((type(self).__name__, k))

    def __call__(self, *a, **k):
        return type(self)(*a, **k)

    def __getattr__(self, name):
        return Any_()


class _Element:
    def __init__(self, sym):
        self._s = sym

    def symbol(self):
        return self._s


class _PT:
    def __getattr__(self, name):
        from ase.data import atomic_names, chemical_symbols

        if name in atomic_names:
            return _Element(chemical_symbols[atomic_names.index(name)])
        raise AttributeError(name)


class _Config:
    def __init__(self, elements=None, cartesian_coordinates=None, bravais_lattice=None, **k):
        self.elements = elements
        self.pos = cartesian_coordinates
        self.lattice = bravais_lattice
        self.calc = None
        self.spin = None

    def setCalculator(self, calc, initial_spin=None):
        self.calc, self.spin = calc, initial_spin

    def update(self):
        pass

    def cartesianCoordinates(self):
        return self.pos

    def bravaisLattice(self):
        lat = self.lattice

        class _L:
            def primitiveVectors(self):
                return Q(np.array([v.v for v in lat.a]))

        return _L()


class _UnitCell:
    def __init__(self, *a):
        self.a = a


class _Eval:
    def __init__(self, cfg, kind):
        self.cfg, self.kind = cfg, kind

    def evaluate(self):
        n = len(self.cfg.elements)
        return Q(-123.4) if self.kind == "E" else Q(np.full((n, 3), 0.01))


class _Bands:
    def __init__(self, configuration=None, kpoints=None, **k):
        self.n = len(kpoints)

    def evaluate(self, spin=None):
        import numpy as np

        return Q(np.tile([-1.0, -0.2, 1.3, 2.0], (self.n, 1)))

    def fermiLevel(self, spin=None):
        return Q(0.0)


class _Mulliken:
    def __init__(self, cfg):
        self.n = len(cfg.elements)

    def atoms(self, spin):
        return [1.0] * self.n if spin == "up" else [0.5] * self.n


def namespace() -> dict:
    Any_.calls = []
    ns = {
        "Angstrom": Q(1.0),
        "Ang": Q(1.0),
        "eV": Q(1.0),
        "Hartree": Q(27.211386),
        "GPa": Q(1.0),
        "Kelvin": Q(1.0),
        "PeriodicTable": _PT(),
        "UnitCell": _UnitCell,
        "BulkConfiguration": _Config,
        "MoleculeConfiguration": _Config,
        "TotalEnergy": lambda c: _Eval(c, "E"),
        "Forces": lambda c: _Eval(c, "F"),
        "MullikenPopulation": _Mulliken,
        "Bandstructure": _Bands,
        "Spin": type("Spin", (), {"Up": "up", "Down": "down", "All": "all"}),
        "OptimizeGeometry": lambda c, **k: c,
        "createLocalDFTUBasisSet": lambda configuration, basis_set, shell_indices, atom_u_values: (
            configuration,
            basis_set,
        ),
        "nlsave": lambda *a: None,
        "processIsMaster": lambda: True,
        "version": "mock",
    }
    for name in (
        "SGGA",
        "GGA",
        "HybridGGA",
        "SHybridGGA",
        "ExchangeCorrelation",
        "PerdewBurkeErnzerhofExchange",
        "PerdewBurkeErnzerhofCorrelation",
        "HSE06Exchange",
        "Dual",
        "MonkhorstPackGrid",
        "GaussianSmearing",
        "FermiDirac",
        "NumericalAccuracyParameters",
        "IterationControlParameters",
        "BasisGGAPseudoDojo",
        "GrimmeDFTD3",
        "LCAOCalculator",
        "PlaneWaveCalculator",
        "InitialSpin",
        "FixAtomConstraints",
        "LBFGS",
        "FixStrain",
        "MultigridSolver",
        "PeriodicBoundaryCondition",
        "NeumannBoundaryCondition",
    ):
        ns[name] = type(name, (Any_,), {})()
    return ns
