import numpy as np
import pytest
from ase import Atoms
from ase.units import Hartree

from reticore.molcalc import read_gaussian, read_orca, spectrum, write_gaussian, write_orca

from .conftest import DATA

OUT = DATA / "outputs"


@pytest.fixture
def water():
    return Atoms("OH2", positions=[(0, 0, 0), (0.76, 0.59, 0), (-0.76, 0.59, 0)])


def test_write_orca(water, tmp_path):
    p = write_orca(
        water,
        tmp_path / "orca.inp",
        tddft={"nroots": 10, "tda": False},
        nprocs=4,
        blocks={"scf": {"maxiter": 300}, "basis": 'NewGTO Co "def2-TZVP" end'},
    )
    t = p.read_text()
    assert t.startswith("! PBE0 def2-SVP D3BJ RIJCOSX def2/J TightSCF")
    assert "%pal nprocs 4 end" in t and "%tddft\n  nroots 10\n  tda false\nend" in t
    assert "%scf\n  maxiter 300\nend" in t and "NewGTO" in t
    assert "* xyz 0 1" in t and t.rstrip().endswith("*")


def test_write_orca_open_shell_adds_uks(water, tmp_path):
    t = write_orca(water, tmp_path / "o.inp", charge=1, multiplicity=2).read_text()
    assert "UKS" in t.splitlines()[0]
    with pytest.raises(ValueError, match="inconsistent"):
        write_orca(water, tmp_path / "bad.inp", multiplicity=2)


def test_write_gaussian(water, tmp_path):
    t = write_gaussian(
        water,
        tmp_path / "g.com",
        charge=1,
        multiplicity=2,
        tddft="NStates=5,TDA",
        nprocs=8,
        chk="g.chk",
    ).read_text()
    lines = t.splitlines()
    assert lines[0] == "%chk=g.chk" and lines[1] == "%nprocshared=8"
    assert lines[3].startswith("#p UPBE1PBE/def2SVP") and "TD=(NStates=5,TDA)" in lines[3]
    assert "1 2" in lines and t.endswith("\n\n")


def test_read_orca_v5():
    r = read_orca(OUT / "orca.out")
    assert r.converged and r.energy == pytest.approx(-1000 * Hartree)
    assert [e.index for e in r.excitations] == [1, 2]
    e1, e2 = r.excitations
    assert e1.energy_ev == pytest.approx(2.311) and e1.f_osc == pytest.approx(0.012345678)
    assert e2.f_osc == pytest.approx(1.23456789)  # length gauge, not the velocity table
    assert e1.transitions[0] == ("116a", "118a", 0.45)
    assert e1.wavelength_nm == pytest.approx(536.5, abs=0.2)


def test_read_orca_v6_table():
    r = read_orca(OUT / "orca6.out")
    assert r.excitations[0].f_osc == pytest.approx(0.05)


def test_read_gaussian():
    r = read_gaussian(OUT / "gaussian.log")
    assert r.converged and r.energy == pytest.approx(-1000.5 * Hartree)
    assert len(r.excitations) == 2
    e1 = r.excitations[0]
    assert e1.multiplicity == 1 and e1.f_osc == pytest.approx(0.0123)
    w = sum(t[2] for t in e1.transitions)
    assert w == pytest.approx(0.95, abs=0.01)  # 2 c^2 for restricted


def test_spectrum_peaks_at_bright_state():
    r = read_orca(OUT / "orca.out")
    x, y = spectrum(r.excitations, fwhm_ev=0.2)
    assert x[np.argmax(y)] == pytest.approx(414, abs=3)
    assert r.to_dict()["excitations"][1]["f_osc"] == pytest.approx(1.23456789)


# ---------------------------------------------------------------- GAMESS
def test_write_gamess_inline_basis(tmp_path):
    from ase.build import molecule

    from reticore.molcalc import write_gamess

    t = write_gamess(molecule("H2O"), tmp_path / "g.inp", opt=True, solvent="water").read_text()
    assert "RUNTYP=OPTIMIZE" in t and "SCFTYP=RHF" in t and "IDCVER=4" in t
    assert "SOLVNT=WATER" in t and "DLC=.TRUE." in t and "\nC1\n" in t
    assert t.count("0.12194962") == 2  # def2-SVP H shell on both H
    assert all(len(ln) <= 80 for ln in t.splitlines())


def test_write_gamess_uhf_td_has_no_pcm(tmp_path):
    from ase import Atoms

    from reticore.molcalc import write_gamess

    a = Atoms("Cu", positions=[[0, 0, 0]])
    t = write_gamess(a, tmp_path / "g.inp", multiplicity=2, tddft=5, solvent="water").read_text()
    assert "SCFTYP=UHF" in t and "TDDFT=EXCITE" in t and "$PCM" not in t


def test_write_gamess_rejects_heavy_elements(tmp_path):
    from ase import Atoms

    from reticore.molcalc import write_gamess

    with pytest.raises(ValueError, match="H-Kr"):
        write_gamess(Atoms("Pd", positions=[[0, 0, 0]]), tmp_path / "x.inp")


def test_read_gamess_opt():
    from reticore.molcalc import read_gamess, read_gamess_geometry

    path = DATA / "gamess_opt_h2o.log"
    r = read_gamess(path)
    assert r.converged and r.program == "gamess"
    assert r.energy == pytest.approx(-76.41 * Hartree)
    atoms = read_gamess_geometry(path)
    assert atoms.get_chemical_symbols() == ["O", "H", "H"]
    assert atoms.positions[1][1] == pytest.approx(0.7632)


def test_write_gamess_pcm_radius_for_metals(tmp_path):
    from ase import Atoms

    from reticore.molcalc import write_gamess

    zn = Atoms("ZnClH", positions=[[0, 0, 0], [2.2, 0, 0], [3.5, 0, 0]])
    text = write_gamess(zn, tmp_path / "zn.inp", solvent="toluene").read_text()
    assert " $PCMCAV RIN(1)=1.3815 $END" in text
