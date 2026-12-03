from ase.calculators.lj import LennardJones

from reticore.calc.ml import local_mask, relax


def test_local_relax_freezes_far_atoms(porphine):
    m = local_mask(porphine, 0, 3.0)
    assert m.any() and not m.all()
    start = porphine.positions.copy()
    r = relax(
        porphine, LennardJones(sigma=1.5, epsilon=0.01, rc=4.0), steps=5, center_index=0, radius=3.0
    )
    moved = ((r.atoms.positions - start) ** 2).sum(1) > 1e-12
    assert not moved[m].any()
    assert r.steps <= 5


def test_rattle_and_cell_relax():
    from ase.build import bulk
    from ase.calculators.emt import EMT

    cu = bulk("Cu", "fcc", a=3.8, cubic=True)
    r = relax(cu, EMT(), center_index=None, cell=True, fmax=0.01, steps=200)
    assert r.converged and abs(r.atoms.cell.lengths()[0] - 3.8) > 0.05
    start = cu.positions.copy()
    rr = relax(cu, EMT(), center_index=None, rattle=0.05, steps=0)
    assert ((rr.atoms.positions - start) ** 2).sum() > 0
    m = local_mask(cu.repeat(2), 0, 2.0)
    big = cu.repeat(2)
    r2 = relax(big, EMT(), center_index=0, radius=2.0, rattle=0.05, steps=0)
    assert (abs(r2.atoms.positions[m] - big.positions[m]) < 1e-12).all()
