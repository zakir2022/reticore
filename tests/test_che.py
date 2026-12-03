import pytest

from reticore.che import (
    adsorption_energies,
    free_energy_diagram,
    harmonic_correction,
    hydrogen_binding_free_energy,
    limiting_potential,
)
from reticore.spin import multiplicities, state_unpaired_options, unpaired_electron_options

GAS = {"H2": -6.80, "H2O": -14.20, "CO2": -22.95, "CO": -14.40, "epoxide": -30.0}


def test_her_symmetric_volcano():
    # dG_H = +0.20 eV: U_L = -0.20 V, first step is potential determining
    e = {"*": -100.0, "*H": -100.0 + 0.5 * GAS["H2"] + 0.20}
    r = limiting_potential("HER", e, GAS)
    assert r["U_L"] == pytest.approx(-0.20)
    assert r["potential_determining_step"] == "* -> *H"
    assert r["diagram"][-1][1] == pytest.approx(0.0)


def test_her_negative_binding():
    e = {"*": -100.0, "*H": -100.0 + 0.5 * GAS["H2"] - 0.30}
    assert limiting_potential("HER", e, GAS)["U_L"] == pytest.approx(-0.30)


def test_potential_shifts_diagram():
    e = {"*": -100.0, "*H": -100.0 + 0.5 * GAS["H2"] + 0.20}
    d0 = free_energy_diagram("HER", e, GAS, U=0)
    d1 = free_energy_diagram("HER", e, GAS, U=-0.2)
    assert d1[1][1] == pytest.approx(d0[1][1] - 0.2)
    assert d1[2][1] == pytest.approx(d0[2][1] - 0.4)


def test_co2rr_overall_reaction_energy():
    e = {"*": 0.0, "*COOH": -20.0, "*CO": -15.0}
    d = free_energy_diagram("CO2RR_CO", e, GAS)
    overall = GAS["CO"] + GAS["H2O"] - GAS["CO2"] - GAS["H2"]
    assert d[-1][1] == pytest.approx(overall)


def test_adsorption_energies():
    e = {"*": -50.0, "*epoxide": -80.5, "*CO2": -73.2}
    r = adsorption_energies("CO2_cycloaddition", e, GAS)
    assert r["*epoxide"] == pytest.approx(-0.5)
    assert r["*CO2"] == pytest.approx(-0.25)


def test_hydrogen_binding():
    assert hydrogen_binding_free_energy(-3.5, 0.0, -6.8, correction=0.24) == pytest.approx(0.14)


def test_harmonic_correction_positive_for_stiff_modes():
    assert harmonic_correction([3000.0]) > 0.15


@pytest.mark.parametrize(
    "el,ox,expected",
    [("Co", 2, [3, 1]), ("Fe", 2, [4, 2, 0]), ("Ni", 2, [2, 0]), ("Cu", 2, [1]), ("Zn", 2, [0])],
)
def test_spin_options(el, ox, expected):
    assert unpaired_electron_options(el, ox) == expected
    assert multiplicities(el, ox) == [u + 1 for u in expected]


def test_state_parity_shift():
    # odd total electron count with a d6 metal -> odd unpaired counts only
    assert state_unpaired_options("Fe", 2, [1], 0) == [5, 3, 1]


def test_overpotential_and_ideal_gas():
    from ase import Atoms

    from reticore.che import ideal_gas_correction, overpotential

    assert overpotential(-0.5, -0.1) == pytest.approx(0.4)
    assert overpotential(1.8, 1.23, reduction=False) == pytest.approx(0.57)
    h2 = Atoms("H2", positions=[(0, 0, 0), (0, 0, 0.74)])
    g = ideal_gas_correction([4400.0], h2, "linear", 2, spin=0)
    # ZPE ~0.27 eV, -TS ~-0.40 eV at 298 K and 1 bar: net slightly negative
    assert -0.2 < g < 0.0


def test_register_pathway():
    from reticore.reactions import Pathway, State, get_pathway, register_pathway

    pw = Pathway("OER_test", (State(None, 0), State("OH", -1)))
    register_pathway(pw)
    assert get_pathway("OER_test") is pw
    with pytest.raises(KeyError):
        register_pathway(pw)


@pytest.mark.parametrize("name", ["HER", "CO2RR_CO", "NO3RR_NH3", "CO2_cycloaddition"])
def test_first_state_is_zero(name):
    from reticore.reactions import get_pathway

    pw = get_pathway(name)
    e = {"*": -100.0, **{f"*{a}": -110.0 for a in pw.adsorbates}}
    gas = {**GAS, "HNO3": -28.0, "NH3": -19.5}
    assert free_energy_diagram(name, e, gas)[0][1] == pytest.approx(0.0)


def test_co2rr_first_step_can_limit():
    # *COOH 0.8 eV uphill, *CO formation downhill: the first step must be the PDS
    e = {"*": 0.0}
    e["*COOH"] = GAS["CO2"] + 0.5 * GAS["H2"] + 0.8
    e["*CO"] = e["*COOH"] + 0.5 * GAS["H2"] - GAS["H2O"] - 0.5
    r = limiting_potential("CO2RR_CO", e, GAS)
    assert r["potential_determining_step"] == "* -> *COOH"
    assert r["U_L"] == pytest.approx(-0.8)
