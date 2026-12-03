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
