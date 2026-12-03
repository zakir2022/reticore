import warnings

import numpy as np
import pytest

from reticore.adsorbates import add_adsorbate, available, template
from reticore.metalate import place_metal
from reticore.sites import find_macrocycle_pockets


def test_metalation_removes_inner_h(porphine):
    s = find_macrocycle_pockets(porphine)[0]
    m = place_metal(porphine, s, "Co")
    assert len(m.removed_hydrogens) == 2
    assert m.formal_charge == 0
    assert m.atoms.get_chemical_formula() == "C20H12CoN4"
    d = m.atoms.get_distances(m.metal_index, list(range(len(m.atoms))), mic=True)
    n = [i for i, a in enumerate(m.atoms) if a.symbol == "N"]
    assert np.allclose(d[n], 2.05, atol=0.02)


def test_chelate_metalation_is_charged(bipyridine):
    from reticore.sites import find_chelating_pairs

    s = find_chelating_pairs(bipyridine)[0]
    m = place_metal(bipyridine, s, "Ni")
    assert m.removed_hydrogens == [] and m.formal_charge == 2


@pytest.mark.parametrize("name", available())
def test_templates_have_sane_bonds(name):
    a = template(name)
    if len(a) > 1:
        d = a.get_all_distances()
        d[d == 0] = 9
        assert d.min() > 0.9


def test_adsorbate_height(porphine):
    s = find_macrocycle_pockets(porphine)[0]
    m = place_metal(porphine, s, "Co")
    a = add_adsorbate(m.atoms, m.metal_index, "COOH", s.normal)
    c = len(m.atoms)  # first adsorbate atom = binding C
    assert a[c].symbol == "C"
    assert abs(a.get_distance(m.metal_index, c, mic=True) - 1.85) < 1e-6
    assert (a.get_tags()[c:] == 1).all()


def test_crowded_adsorbate_warns(porphine):
    s = find_macrocycle_pockets(porphine)[0]
    m = place_metal(porphine, s, "Co")
    stacked = m.atoms.copy()
    stacked.cell[2, 2] = 3.4  # AA-stacked layers 3.4 A apart: no room for *COOH
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        add_adsorbate(stacked, m.metal_index, "COOH", s.normal)
    assert any("check interlayer" in str(x.message) for x in w)


def test_register_custom_adsorbate():
    from reticore.adsorbates import register

    register(
        "OCH3_test",
        "OCHHH",
        [(0, 0, 0), (0, 0, 1.42), (1.03, 0, 1.78), (-0.51, 0.89, 1.78), (-0.51, -0.89, 1.78)],
    )
    assert template("OCH3_test").get_chemical_formula() == "CH3O"
    with pytest.raises(KeyError):
        register("OCH3_test", "O", [(0, 0, 0)])
    with pytest.raises(ValueError):
        register("bad", "OH", [(0, 0, 0)], overwrite=True)
