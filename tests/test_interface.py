import numpy as np
import pytest

from reticore.interface import (
    find_matches,
    green_lagrange,
    hnf_matrices,
    lattice_symmetry_order,
    pareto_front,
    reduce_cell,
    rotation_matrix,
    split_strain,
)


def sigma(n):
    return sum(d for d in range(1, n + 1) if n % d == 0)


@pytest.mark.parametrize("n", [1, 2, 3, 4, 6, 12])
def test_hnf_count_is_sigma(n):
    H = hnf_matrices(n, n)
    assert len(H) == sigma(n)
    assert all(round(np.linalg.det(h)) == n for h in H)
    # distinct sublattices: no two HNFs related by a unimodular transform
    keys = {tuple(np.round(np.linalg.solve(H[0].T, h.T).ravel(), 6)) for h in H}
    assert len(keys) == len(H)


def test_reduce_cell_is_unimodular_and_reduced():
    c = np.array([[3.0, 0.0], [7.0, 2.0]])
    U = reduce_cell(c)
    assert round(abs(np.linalg.det(U))) == 1
    r = U @ c
    assert np.linalg.det(r) > 0
    a, b = r
    assert a @ a <= b @ b + 1e-9
    assert abs(a @ b) <= 0.5 * (a @ a) + 1e-9


def test_symmetry_order():
    assert lattice_symmetry_order(hexcell(3.0)) == 6
    assert lattice_symmetry_order(np.diag([5.0, 5.0])) == 4
    assert lattice_symmetry_order(np.diag([5.0, 6.0])) == 2


def test_green_lagrange_ignores_rotation():
    ref = hexcell(3.0)
    R = rotation_matrix(17.0)
    assert np.allclose(green_lagrange(ref, ref @ R.T), 0, atol=1e-12)
    E = green_lagrange(ref, 1.01 * ref)
    assert np.allclose(E, 0.5 * (1.01**2 - 1) * np.eye(2))


def test_split_strain_force_balance():
    A, B = np.eye(2) * 10.0, np.eye(2) * 10.05
    C = split_strain(A, B, 300.0, 100.0)
    ea = green_lagrange(A, C)[0, 0]
    eb = green_lagrange(B, C)[0, 0]
    # stiff layer strains less, and forces roughly balance (small-strain)
    assert abs(ea) < abs(eb)
    assert 300 * ea == pytest.approx(-100 * eb, rel=0.03)
    assert np.allclose(split_strain(A, B, 1.0, 0.0), A)
    with pytest.raises(ValueError):
        split_strain(A, B, 0.0, 0.0)


def test_identical_lattices_match_without_strain():
    ms = find_matches(hexcell(2.46), hexcell(2.46), 2, 2, max_top_det=1, angles=[0.0])
    assert ms and ms[0].n_bottom == 1 and ms[0].n_top == 1
    assert ms[0].max_strain_top < 1e-12 and ms[0].max_strain_bottom < 1e-12


def test_graphene_on_ti3c2_5x5_on_4x4():
    ms = find_matches(
        hexcell(3.07),
        hexcell(2.46),
        7,
        2,
        max_strain=0.005,
        max_top_det=25,
        angles=[0.0],
        stiffness_bottom=330,
        stiffness_top=340,
    )
    m = next(m for m in ms if m.n_top == 25)
    assert m.n_bottom == 16
    assert m.n_atoms == 16 * 7 + 25 * 2
    # 12.28 vs 12.30 A: 0.16 % mismatch split about evenly
    assert m.max_strain_top == pytest.approx(0.0008, abs=2e-4)
    assert m.max_strain_bottom == pytest.approx(0.0008, abs=2e-4)
    assert np.isclose(m.area, abs(np.linalg.det(m.cell)))
    assert m.as_dict()["n_atoms"] == m.n_atoms


def test_cells_consistent():
    A, B = hexcell(3.03), np.diag([25.8, 25.8])
    ms = find_matches(A, B, 7, 105, max_strain=0.04, max_top_det=1, max_atoms=1000)
    assert ms
    for m in ms[:5]:
        assert np.allclose(m.bottom_matrix @ A, m.bottom_cell)
        Bt = B @ rotation_matrix(m.angle).T
        assert np.allclose(m.top_matrix @ Bt, m.top_cell)
        assert m.max_strain_top <= 0.04 + 1e-12
        assert np.linalg.det(m.cell) > 0
    # the soft COF takes most of the strain
    assert all(m.max_strain_top > m.max_strain_bottom for m in ms)


def test_pareto_front_monotone():
    ms = find_matches(hexcell(3.07), hexcell(2.46), 7, 2, max_strain=0.02, max_top_det=30)
    front = pareto_front(ms)
    tot = [m.max_strain_top + m.max_strain_bottom for m in front]
    atoms = [m.n_atoms for m in front]
    assert atoms == sorted(atoms)
    assert all(x > y for x, y in zip(tot, tot[1:], strict=False))


def hexcell(a):
    return np.array([[a, 0.0], [-a / 2, a * np.sqrt(3) / 2]])
