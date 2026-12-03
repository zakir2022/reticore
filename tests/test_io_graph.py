import json
import warnings

import numpy as np
import pytest
from ase import Atoms

from reticore.graph import bond_graph, connected_components, dimensionality, unwrapped_shells
from reticore.io import provenance, read_structure, validate, write_provenance

from .conftest import DATA


def test_read_structure_records_source(tmp_path):
    a = read_structure(DATA / "porphine.cif")
    assert a.info["source"].endswith("porphine.cif")
    assert len(a.info["sha256"]) == 64
    rec = provenance(a, tool="test", density=25.0)
    assert rec["structure"]["sha256"] == a.info["sha256"]
    assert rec["software"]["reticore"]
    p = write_provenance(tmp_path, rec)
    assert json.loads(p.read_text())["parameters"]["density"] == 25.0


def test_validate_clean(porphine):
    rep = validate(porphine)
    assert rep.ok and rep.periodic and rep.min_distance > 0.9


def test_validate_overlap_and_isolated():
    a = Atoms("CCO", positions=[(0, 0, 0), (0.3, 0, 0), (5, 5, 5)], cell=[10, 10, 10], pbc=True)
    rep = validate(a)
    assert not rep.ok and "overlapping" in rep.errors[0]
    assert any("isolated" in w for w in rep.warnings)


def test_read_structure_warns(tmp_path):
    a = Atoms("CC", positions=[(0, 0, 0), (0.2, 0, 0)], cell=[8, 8, 8], pbc=True)
    p = tmp_path / "bad.xyz"
    a.write(p, format="extxyz")
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        read_structure(p)
    assert any("overlapping" in str(x.message) for x in w)


def test_bond_graph_and_components(porphine):
    g = bond_graph(porphine)
    deg = g.degree()
    assert deg.max() <= 4
    assert len(connected_components(g)) == 1


def test_unwrapped_shells_cross_boundary(porphine):
    n = [a.index for a in porphine if a.symbol == "N"][0]
    shells = unwrapped_shells(porphine, n, 2)
    assert shells[(n, (0, 0, 0))] == 0
    assert max(shells.values()) == 2
    assert len(shells) > 4


def test_dimensionality_molecule_in_box(porphine):
    assert dimensionality(porphine) == "0D"


def test_dimensionality_chain():
    a = Atoms("C", positions=[(0, 0, 0)], cell=[1.5, 10, 10], pbc=True)
    assert dimensionality(a) == "1D"


@pytest.mark.parametrize("n", [1, 3])
def test_shells_monotonic(porphine, n):
    s = unwrapped_shells(porphine, 0, n)
    assert all(v <= n for v in s.values())


def test_periodic_components_and_subset():
    from reticore.graph import periodic_components

    # 2D carbon sheet (graphene-like) plus an isolated molecule, plus a 1D metal chain
    a = Atoms(
        "C2",
        scaled_positions=[(0, 0, 0.5), (1 / 3, 2 / 3, 0.5)],
        cell=[[2.46, 0, 0], [-1.23, 2.13, 0], [0, 0, 15]],
        pbc=True,
    )
    g = bond_graph(a)
    comps = periodic_components(g)
    assert len(comps) == 1 and comps[0].rank == 2
    assert g.d is not None and np.allclose(g.d, 1.42, atol=0.01)
    iso = periodic_components(g.subset(atoms_mask=[True, False]))
    assert [c.rank for c in iso] == [0, 0]
    chain = Atoms("Cu", positions=[(0, 0, 0)], cell=[2.5, 10, 10], pbc=True)
    assert periodic_components(bond_graph(chain))[0].rank == 1
    short = bond_graph(a).subset(bond_mask=bond_graph(a).d < 1.0)
    assert len(short.i) == 0
