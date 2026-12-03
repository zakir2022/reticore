import numpy as np
import pytest
from ase.build import bulk

from reticore.symmetry import atom_permutations, canonical, orbit_size, reduce, spacegroup

pytest.importorskip("spglib")


def test_permutations_of_supercell(porphine):
    big = porphine.repeat((2, 1, 1))
    perms = atom_permutations(big)
    assert any(np.array_equal(p, np.arange(len(big))) for p in perms)
    for p in perms:
        assert sorted(p) == list(range(len(big)))
        assert (big.numbers[p] == big.numbers).all()


def test_reduce_nitrogens(porphine):
    big = porphine.repeat((2, 1, 1))
    perms = atom_permutations(big)
    n = [a.index for a in big if a.symbol == "N"]
    groups = reduce(n, lambda i: [i], perms)
    # free-base porphine: N-H and bare N are inequivalent, each orbit spans both cells
    assert sum(len(m) for _, _, m in groups) == len(n)
    assert all(mult >= 2 for _, mult, _ in groups)
    assert sum(mult for _, mult, _ in groups) == len(n)


def test_pairs_and_spacegroup():
    cu = bulk("Cu", "fcc", a=3.6, cubic=True).repeat(2)
    perms = atom_permutations(cu)
    assert "Fm-3m" in spacegroup(cu)
    assert orbit_size([0], perms) == len(cu)
    pairs = [(0, j) for j in range(1, len(cu))]
    groups = reduce(pairs, lambda p: p, perms)
    # vacancy pairs in fcc 2x2x2: 1st, 2nd, 3rd, 4th, 5th neighbour shells
    assert len(groups) == 5
    assert canonical([3], perms) == canonical([5], perms)


def test_relax_symmetric_keeps_cubic():
    from ase.calculators.emt import EMT

    from reticore.calc import relax_symmetric

    cu = bulk("Cu", "fcc", a=3.7, cubic=True)
    r = relax_symmetric(cu, EMT(), fmax=0.01, steps=200)
    assert r.converged
    assert "Fm-3m" in spacegroup(r.atoms)
