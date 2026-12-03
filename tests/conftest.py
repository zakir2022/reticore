from pathlib import Path

import pytest
from ase.io import read

DATA = Path(__file__).parent / "data"


@pytest.fixture
def porphine():
    return read(DATA / "porphine.cif")


@pytest.fixture
def bipyridine():
    return read(DATA / "bipyridine.cif")


@pytest.fixture
def cu_square_planar():
    """Cu with four O in a square plane, in a periodic box: one open metal site."""
    from ase import Atoms

    a = Atoms(
        "CuO4",
        positions=[(0, 0, 0), (1.95, 0, 0), (-1.95, 0, 0), (0, 1.95, 0), (0, -1.95, 0)],
        cell=[15, 15, 15],
        pbc=True,
    )
    a.center()
    return a
