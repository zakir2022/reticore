import numpy as np

from reticore.sites import (
    find_chelating_pairs,
    find_macrocycle_pockets,
    find_open_metal_sites,
    find_sites,
    unique_sites,
)


def test_porphine_n4_pocket_across_boundary(porphine):
    sites = find_macrocycle_pockets(porphine)
    assert len(sites) == 1
    s = sites[0]
    assert s.kind == "N4"
    d = porphine.get_distances(list(s.donors), list(s.donors), mic=True)
    # the pocket straddles the cell edge; distances must still be molecular
    assert d.max() < 4.5
    assert abs(abs(s.normal[2]) - 1) < 1e-6


def test_porphine_n_not_reused_as_chelate(porphine):
    sites = find_sites(porphine)
    assert [s.kind for s in sites] == ["N4"]


def test_bipyridine_pocket(bipyridine):
    sites = find_chelating_pairs(bipyridine)
    assert len(sites) == 1
    s = sites[0]
    for i in s.donors:
        v = bipyridine.positions[i] - s.center
        v -= bipyridine.cell.array.diagonal() * np.round(v / bipyridine.cell.array.diagonal())
        assert abs(np.linalg.norm(v) - 2.0) < 0.05


def test_open_metal_site(cu_square_planar):
    sites = find_open_metal_sites(cu_square_planar)
    assert len(sites) == 1
    assert sites[0].kind == "OMS"
    assert abs(abs(sites[0].normal[2]) - 1) < 1e-6


def test_occupied_pocket_is_not_a_pocket(porphine):
    from reticore.metalate import place_metal

    s = find_macrocycle_pockets(porphine)[0]
    co = place_metal(porphine, s, "Co").atoms
    assert find_macrocycle_pockets(co) == []
    oms = find_open_metal_sites(co)
    assert len(oms) == 1 and co[oms[0].donors[0]].symbol == "Co"


def test_unique_sites_merges_translated_copies(porphine):
    big = porphine.repeat((2, 1, 1))
    sites = find_macrocycle_pockets(big)
    assert len(sites) == 2
    u = unique_sites(big, sites)
    assert len(u) == 1 and u[0].multiplicity == 2
