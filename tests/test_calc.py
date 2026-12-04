import shutil

import numpy as np
import pytest
from ase import Atoms
from ase.units import Hartree, Ry

from reticore.calc import (
    detect_code,
    kpoint_grid,
    read_cp2k,
    read_qe,
    read_result,
    read_vasp,
    write_cp2k,
    write_inputs,
    write_qe,
    write_vasp,
)

from .conftest import DATA

OUT = DATA / "outputs"


@pytest.fixture
def slab():
    a = Atoms(
        "CoN4",
        positions=[(0, 0, 0), (2, 0, 0), (-2, 0, 0), (0, 2, 0), (0, -2, 0)],
        cell=[8.0, 12.0, 20.0],
        pbc=[True, True, False],
    )
    a.center()
    return a


def test_kpoint_grid(slab):
    assert kpoint_grid(slab) == (4, 3, 1)
    slab.pbc = True
    assert kpoint_grid(slab, density=40) == (5, 4, 2)


def test_vasp_writer_species_sorted_and_magmom(slab, tmp_path):
    d = write_vasp(slab, tmp_path / "v", metal_index=0, unpaired=3)
    incar = (d / "INCAR").read_text()
    assert "NUPDOWN = 3" in incar
    assert "MAGMOM = 3.5 4*0" in incar
    poscar = (d / "POSCAR").read_text().splitlines()
    assert poscar[5].split() == ["Co", "N"]
    assert (d / "KPOINTS").read_text().splitlines()[3] == "4 3 1"


def test_vasp_ldau_and_nelect(slab, tmp_path):
    srt = Atoms("N4Co", positions=slab.positions[[1, 2, 3, 4, 0]], cell=slab.cell, pbc=slab.pbc)
    d = write_vasp(
        srt,
        tmp_path / "v",
        charge=1,
        zval={"Co": 9, "N": 5},
        ldau={"Co": (2, 3.3)},
        incar={"ENCUT": 450},
    )
    incar = (d / "INCAR").read_text()
    assert "NELECT = 28" in incar
    assert "LDAUL = -1 2" in incar and "LDAUU = 0 3.3" in incar
    assert "ENCUT = 450" in incar
    assert "set NELECT" not in incar
    d2 = write_vasp(srt, tmp_path / "v2", charge=1)
    assert "set NELECT" in (d2 / "INCAR").read_text()


def test_vasp_explicit_magmoms(slab, tmp_path):
    d = write_vasp(slab, tmp_path, magmoms=[1, 0, 0, 0, 2])
    assert "MAGMOM = 1 3*0 2" in (d / "INCAR").read_text()


def test_qe_and_cp2k(slab, tmp_path):
    p = write_qe(slab, tmp_path / "pw.in", metal_index=0, unpaired=1, charge=-1)
    t = p.read_text()
    assert "tot_magnetization" in t and "tot_charge" in t and "K_POINTS" in t
    c = write_cp2k(
        slab,
        tmp_path / "cp2k.inp",
        unpaired=2,
        charge=1,
        run_type="ENERGY",
        extra="  &PRINT\n  &END PRINT\n",
    ).read_text()
    assert "MULTIPLICITY 3" in c and "CHARGE 1" in c and "RUN_TYPE ENERGY" in c
    assert "PERIODIC XY" in c and "&PRINT" in c


@pytest.mark.parametrize("code,fname", [("vasp", "INCAR"), ("qe", "pw.in"), ("cp2k", "cp2k.inp")])
def test_write_inputs_dispatch(slab, tmp_path, code, fname):
    d = write_inputs(slab, tmp_path / code, code, metal_index=0, unpaired=1)
    assert (d / fname).exists()
    with pytest.raises(ValueError):
        write_inputs(slab, tmp_path, "abinit")


def test_read_vasp(tmp_path):
    for f in ("OUTCAR", "OSZICAR"):
        shutil.copy(OUT / f, tmp_path / f)
    r = read_vasp(tmp_path)
    assert r.energy == pytest.approx(-350.995)
    assert r.converged and r.magnetization == pytest.approx(1.0)
    assert r.magmoms == [0.93, 0.029]
    assert r.version == "vasp.6.4.2" and r.n_ionic_steps == 2
    assert detect_code(tmp_path) == "vasp"
    assert read_vasp(tmp_path / "missing").messages == ["OUTCAR not found"]


def test_read_qe():
    r = read_qe(OUT / "pw.out")
    assert r.energy == pytest.approx(-500.1 * Ry)
    assert r.converged and r.magnetization == pytest.approx(1.0)
    assert r.version == "v.7.2" and r.n_ionic_steps == 2
    assert detect_code(OUT / "pw.out") == "qe"


def test_read_cp2k(tmp_path):
    r = read_cp2k(OUT / "cp2k.out")
    assert r.energy == pytest.approx(-100.6 * Hartree)
    assert r.converged and not r.messages
    assert r.version == "2024.1" and r.n_ionic_steps == 2
    shutil.copy(OUT / "cp2k.out", tmp_path / "cp2k.out")
    assert read_result(tmp_path, "cp2k").energy == pytest.approx(r.energy)


def test_unfinished_qe_not_converged(tmp_path):
    text = (OUT / "pw.out").read_text().split("     bfgs converged")[0]
    (tmp_path / "pw.out").write_text(text)
    r = read_qe(tmp_path / "pw.out")
    assert not r.converged and "run did not finish" in r.messages
    assert np.isfinite(r.energy)


# ---------------------------------------------------------------- QuantumATK
def _run_atk(script, workdir):
    import os

    from tests.atk_mock import namespace

    ns = namespace()
    cwd = os.getcwd()
    os.chdir(workdir)
    try:
        exec(compile(script.read_text(), str(script), "exec"), ns)
    finally:
        os.chdir(cwd)
    return ns


def test_write_atk_lcao_pbeu_runs_in_mock(tmp_path):
    from ase.build import bulk

    from reticore.calc import read_atk, read_result, write_inputs

    a = bulk("FeO", "rocksalt", a=4.3)
    d = write_inputs(
        a, tmp_path / "job", "atk", metal_index=0, unpaired=4, ldau={"Fe": (2, 5.3)}, kpts=(4, 4, 4)
    )
    script = d / "atk.py"
    text = script.read_text()
    assert "'hubbard': {'Fe': 5.3}" in text and "'mode': 'lcao'" in text
    assert "'scaled_spins': [0.9, 0.0]" in text
    ns = _run_atk(script, d)
    assert ns["result"]["converged"], ns["result"]["messages"]
    r = read_result(d)
    assert r.code == "atk" and r.energy == -123.4 and r.converged
    assert r.magnetization == 1.0 and r.atoms.get_chemical_formula() == "FeO"
    assert read_atk(d / "atk_result.json").energy == -123.4


def test_write_atk_pw_hse_scf(tmp_path):
    from ase.build import molecule

    from reticore.calc import write_atk

    p = write_atk(
        molecule("H2O"),
        tmp_path / "atk.py",
        mode="pw",
        functional="HSE06",
        task="scf",
        spin=False,
        dispersion=False,
    )
    t = p.read_text()
    assert "'functional': 'HSE06'" in t and "'periodic': False" in t
    ns = _run_atk(p, tmp_path)
    assert ns["result"]["energy_ev"] == -123.4


def test_write_atk_rejects_bad_options(tmp_path):
    from ase.build import molecule

    from reticore.calc import write_atk

    with pytest.raises(ValueError):
        write_atk(molecule("H2O"), tmp_path / "a.py", mode="fd")
    with pytest.raises(ValueError):
        write_atk(molecule("H2O"), tmp_path / "a.py", functional="B3LYP")


def test_atk_job_bundle(tmp_path):
    from ase.build import bulk

    from reticore.jobs import bundle, collect, make_job

    j = make_job(tmp_path, "feo", bulk("FeO", "rocksalt", a=4.3), "atk", unpaired=4, metal_index=0)
    bundle([j], tmp_path, scheduler="slurm")
    assert "atkpython atk.py" in (tmp_path / "run_one.sh").read_text()
    rows = collect(tmp_path)
    assert rows[0]["code"] == "atk" and rows[0]["energy"] is None


def test_write_atk_band_gap(tmp_path):
    from ase.build import bulk

    from reticore.calc import write_atk

    p = write_atk(
        bulk("Si", "diamond", a=5.43),
        tmp_path / "atk.py",
        functional="HSE06",
        task="scf",
        spin=False,
        kpts=(2, 2, 2),
        band_gap=True,
        gap_kpoints=[[0.5, 0.0, 0.0]],
    )
    assert "'band_gap': True" in p.read_text()
    ns = _run_atk(p, tmp_path)
    r = ns["result"]
    assert r["band_gap_ev"] == pytest.approx(1.5) and r["vbm_ev"] == pytest.approx(-0.2)


def test_write_atk_structure_from(tmp_path):
    import json

    from ase.build import bulk

    from reticore.calc import write_atk

    (tmp_path / "relax").mkdir()
    (tmp_path / "relax" / "atk_result.json").write_text(
        json.dumps(
            {
                "converged": True,
                "positions": [[0, 0, 0], [1.4, 1.4, 1.4]],
                "cell": [[0, 2.8, 2.8], [2.8, 0, 2.8], [2.8, 2.8, 0]],
            }
        )
    )
    p = write_atk(
        bulk("Si", "diamond", a=5.43),
        tmp_path / "hse" / "atk.py",
        task="scf",
        spin=False,
        structure_from="../relax/atk_result.json",
    )
    ns = _run_atk(p, tmp_path / "hse")
    assert ns["result"]["positions"][1] == [1.4, 1.4, 1.4]


def test_write_atk_slab_cellrelax(tmp_path):
    from ase.build import graphene

    from reticore.calc import write_atk
    from tests.atk_mock import Any_

    g = graphene(vacuum=8.0)
    p = write_atk(g, tmp_path / "atk.py", task="cellrelax", spin=False, kpts=(6, 6, 1), slab=True)
    assert "'slab': True" in p.read_text()
    _run_atk(p, tmp_path)
    assert ("FixStrain", {"x": False, "y": False, "z": True}) in Any_.calls
    solver = [k for n, k in Any_.calls if n == "LCAOCalculator"]
    assert any("poisson_solver" in k for k in solver)
