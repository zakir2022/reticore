import numpy as np
import pytest
from ase import Atoms

from reticore.cluster import carve, grow
from reticore.metalate import place_metal
from reticore.sites import find_macrocycle_pockets


@pytest.fixture
def ppp():
    """Poly(para-phenylene), one ring per cell along x."""
    c = [
        (1.40, 0, 0),
        (0.70, 1.212, 0),
        (-0.70, 1.212, 0),
        (-1.40, 0, 0),
        (-0.70, -1.212, 0),
        (0.70, -1.212, 0),
    ]
    h = [(1.245, 2.156, 0), (-1.245, 2.156, 0), (-1.245, -2.156, 0), (1.245, -2.156, 0)]
    a = Atoms("C6H4", positions=c + h, cell=[4.28, 12, 12], pbc=True)
    a.translate([2.14, 6, 6])
    a.wrap()
    return a


@pytest.fixture
def co_porphine(porphine):
    s = find_macrocycle_pockets(porphine)[0]
    m = place_metal(porphine, s, "Co")
    return m.atoms, m.metal_index


def test_carve_whole_molecule_needs_no_caps(co_porphine):
    atoms, co = co_porphine
    f = carve(atoms, co, shells=30)
    assert f.cap_indices == []
    assert f.atoms.get_chemical_formula() == atoms.get_chemical_formula()
    assert f.atoms[f.center_index].symbol == "Co"
    # Co(II) porphyrin: odd electrons -> doublet by default
    assert f.multiplicity == 2 and f.n_electrons % 2 == 1
    # fragment is contiguous even though the pocket straddles the cell edge
    d = f.atoms.get_all_distances()
    np.fill_diagonal(d, 9)
    assert d.min(axis=1).max() < 2.1


def test_carve_small_fragment_is_h_capped(ppp):
    f = carve(ppp, 1, shells=1)
    # ring completion pulls in the whole phenylene; the two inter-ring bonds are capped
    assert f.atoms.get_chemical_formula() == "C6H6"
    assert len(f.cap_indices) == 2
    assert all(f.atoms[i].symbol == "H" for i in f.cap_indices)
    assert all(f.parent_indices[i] == -1 for i in f.cap_indices)
    assert (f.atoms.get_tags()[f.cap_indices] == 1).all()
    for inside, _ in f.cut_bonds:
        assert ppp[inside].symbol != "H"
    d = f.atoms.get_all_distances()
    for i in f.cap_indices:
        others = [j for j in range(len(f.atoms)) if j != i]
        assert d[i][others].min() == pytest.approx(1.09, abs=0.02)


def test_ring_rule_can_be_switched_off(ppp):
    f = carve(ppp, 1, shells=1, ring_max=0)
    assert f.atoms.get_chemical_symbols().count("C") == 3


def test_carve_methyl_caps(ppp):
    fh = carve(ppp, 1, shells=1)
    fm = carve(ppp, 1, shells=1, cap="CH3")
    assert len(fm.cap_indices) == 4 * len(fh.cap_indices)
    assert fm.atoms.get_chemical_formula() == "C8H10"  # p-xylene


def test_multiple_bonds_are_not_cut():
    # propene in a box: carving from the methyl carbon must not cap across C=C
    a = Atoms(
        "C3H6",
        positions=[
            (0, 0, 0),
            (1.50, 0, 0),
            (2.17, 1.16, 0),
            (-0.36, -1.03, 0),
            (-0.36, 0.51, 0.89),
            (-0.36, 0.51, -0.89),
            (2.04, -0.94, 0),
            (3.25, 1.16, 0),
            (1.63, 2.10, 0),
        ],
        cell=[15, 15, 15],
        pbc=True,
    )
    assert carve(a, 0, shells=1).atoms.get_chemical_symbols().count("C") == 3
    loose = carve(a, 0, shells=1, multiple_bond_ratio=0)
    assert loose.atoms.get_chemical_symbols().count("C") == 2


def test_carve_from_point_and_radius(porphine):
    s = find_macrocycle_pockets(porphine)[0]
    f = carve(porphine, s.center, radius=3.5)
    syms = f.atoms.get_chemical_symbols()
    assert syms.count("N") == 4
    assert f.center_index is None


def test_multiplicity_check(co_porphine):
    atoms, co = co_porphine
    with pytest.raises(ValueError, match="inconsistent"):
        carve(atoms, co, shells=30, multiplicity=1)
    assert carve(atoms, co, shells=30, charge=1, multiplicity=3).multiplicity == 3


def test_metal_bonds_are_not_capped(co_porphine):
    atoms, co = co_porphine
    n = [a.index for a in atoms if a.symbol == "N"][0]
    with pytest.warns(UserWarning, match="metal bond"):
        f = carve(atoms, n, shells=1, ring_max=0, close_shared=False)
    assert f.uncapped and all("Co" in (atoms[a].symbol, atoms[b].symbol) for a, b in f.uncapped)


def test_grow_is_monotonic(co_porphine, ppp):
    atoms, co = co_porphine
    assert len(grow(atoms, co, max_shells=4)) == 1  # the macrocycle is never cut
    frags = grow(atoms, co, max_shells=12, ring_max=0)
    heavy = [sum(p >= 0 for p in f.parent_indices) for f in frags]
    assert heavy == sorted(heavy) and len(set(heavy)) == len(heavy)
    assert frags[-1].cap_indices == []


def test_fragment_write(co_porphine, tmp_path):
    from ase.io import read

    atoms, co = co_porphine
    f = carve(atoms, co, shells=2, ring_max=0)
    p = f.write(tmp_path / "frag.xyz")
    assert len(read(p)) == len(f.atoms)
    assert f.to_dict()["ncaps"] == len(f.cap_indices)


def test_bad_arguments(co_porphine):
    atoms, co = co_porphine
    with pytest.raises(ValueError):
        carve(atoms, co)
    with pytest.raises(ValueError):
        carve(atoms, co, shells=1, cap="F")


def test_periodic_chain_carve():
    # polyethylene-like zigzag carbon chain along x
    a = Atoms(
        "C2H4",
        positions=[
            (0, 0, 0),
            (1.26, 0.85, 0),
            (0, -0.63, 0.89),
            (0, -0.63, -0.89),
            (1.26, 1.48, 0.89),
            (1.26, 1.48, -0.89),
        ],
        cell=[2.52, 12, 12],
        pbc=True,
    )
    f = carve(a, 0, shells=2)
    syms = f.atoms.get_chemical_symbols()
    # 5 carbons (centre + 2 each side) with their H, capped by 2 H: C5H12 (pentane)
    assert syms.count("C") == 5
    assert syms.count("H") == 12
