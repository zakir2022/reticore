import pytest

from reticore.ml import potentials


def test_emt_and_aliases():
    assert potentials.get_calculator("EMT").__class__.__name__ == "EMT"
    assert potentials.REGISTRY["mace"] is potentials.REGISTRY["mace-mp"]
    assert potentials.REGISTRY["7net"].name == "sevennet"


def test_unknown_name_lists_known():
    with pytest.raises(ValueError, match="mace-mp"):
        potentials.get_calculator("no-such-model")


def test_missing_package_says_what_to_install(monkeypatch):
    pot = potentials.REGISTRY["orb"]
    monkeypatch.setattr(potentials.Potential, "installed", lambda self: False)
    with pytest.raises(ImportError, match="orb-models"):
        potentials.get_calculator("orb")
    assert pot.licence == "Apache-2.0"


def test_available_lists_each_model_once():
    av = potentials.available()
    assert av["emt"] is True
    assert set(av) >= {"mace-mp", "orb", "mattersim", "sevennet", "uma", "emt"}
    assert "mace" not in av  # aliases are not separate models


def test_register_custom_model():
    from ase.calculators.lj import LennardJones

    potentials.register("lj-test", lambda device=None, **kw: LennardJones(**kw), licence="LGPL")
    try:
        calc = potentials.get_calculator("lj-test", sigma=2.0)
        assert calc.parameters.sigma == 2.0
    finally:
        potentials.REGISTRY.pop("lj-test")


def test_calc_ml_get_calculator_delegates():
    from reticore.calc.ml import get_calculator

    assert get_calculator("emt").__class__.__name__ == "EMT"
    with pytest.raises(ValueError):
        get_calculator("nope")
