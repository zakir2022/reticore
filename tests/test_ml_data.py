import json
from pathlib import Path

import numpy as np
import pytest
from ase.build import bulk, molecule
from ase.calculators.emt import EMT
from ase.io import write
from ase.units import Bohr, Hartree

from reticore.ml import collect, read_frames, read_gamess_frames, split, write_dataset
from reticore.ml.data import ENERGY_KEY, FORCES_KEY, detect_format, label, metals_in

DATA = Path(__file__).parent / "data"
LOG = DATA / "gamess_opt_h2o_frames.log"


def test_gamess_frames_one_per_gradient():
    fr = read_gamess_frames(LOG)
    assert len(fr) == 2
    a, b = fr
    assert a.get_chemical_symbols() == ["O", "H", "H"]
    assert a.info[ENERGY_KEY] == pytest.approx(-76.4012345678 * Hartree)
    assert b.info[ENERGY_KEY] == pytest.approx(-76.41 * Hartree)
    # forces are minus the gradient, in eV/A
    assert a.arrays[FORCES_KEY][0, 2] == pytest.approx(-0.02 * Hartree / Bohr)
    assert a.positions[0, 2] == pytest.approx(0.12)
    assert b.positions[0, 2] == pytest.approx(0.1173)
    assert (a.info["step"], b.info["step"]) == (0, 1)
    assert a.info["charge"] == 0 and a.info["spin_multiplicity"] == 1
    assert a.info["code"] == "gamess" and a.info["metal"] == ""


def test_old_gamess_fixture_without_gradients_gives_no_frames():
    assert read_gamess_frames(DATA / "gamess_opt_h2o.log") == []


def _traj(tmp_path, name, n=4, metal="Cu"):
    atoms = bulk(metal, "fcc", a=3.6).repeat(2)
    frames = []
    for k in range(n):
        a = atoms.copy()
        a.rattle(0.02 * (k + 1), seed=k)
        a.calc = EMT()
        a.get_potential_energy()
        frames.append(a)
    p = tmp_path / f"{name}.extxyz"
    write(p, frames, format="extxyz")
    return p


def test_extxyz_with_calculator_results(tmp_path):
    p = _traj(tmp_path, "cu")
    fr = read_frames(p)
    assert len(fr) == 4
    assert fr[0].info["metal"] == "Cu" and fr[0].info["code"] == "extxyz"
    assert fr[0].arrays[FORCES_KEY].shape == (8, 3)
    # a written dataset reads back with its REF_ labels intact
    write(tmp_path / "again.extxyz", fr, format="extxyz")
    back = read_frames(tmp_path / "again.extxyz")
    assert np.allclose(back[1].arrays[FORCES_KEY], fr[1].arrays[FORCES_KEY])
    assert back[1].info[ENERGY_KEY] == pytest.approx(fr[1].info[ENERGY_KEY])


def test_collect_every_keeps_last_and_drops_huge_forces(tmp_path):
    p = _traj(tmp_path, "cu", n=5)
    fr = collect([p], every=2)
    assert [a.info["step"] for a in fr] == [0, 2, 4]
    fr = collect([p], every=3, info={"config_type": "bulk"})
    assert [a.info["step"] for a in fr] == [0, 3, 4]
    assert fr[0].info["config_type"] == "bulk"
    assert collect([p], max_force=1e-9) == []


def test_collect_skips_unreadable_files(tmp_path):
    bad = tmp_path / "notes.txt"
    bad.write_text("nothing here")
    with pytest.warns(UserWarning, match="skipped"):
        fr = collect([bad, LOG])
    assert len(fr) == 2
    with pytest.raises(ValueError):
        collect([bad], on_error="raise")


def _labelled(source, metal, n=3):
    m = molecule("H2O")
    out = []
    for k in range(n):
        a = label(m, -10.0 - k, np.zeros((3, 3)), source=source, step=k)
        a.info["metal"] = metal
        out.append(a)
    return out


def test_split_keeps_runs_together_and_holds_out_metals():
    frames = []
    for i, metal in enumerate(["Co", "Fe", "Ni", "Co", "Fe", "Ni", "Mn", "Co", "Fe", "Ni"]):
        frames += _labelled(f"run{i}", metal)
    parts = split(frames, valid=0.2, test=0.2, seed=1)
    seen = {}
    for name, fr in parts.items():
        for a in fr:
            assert seen.setdefault(a.info["source"], name) == name
    assert sum(len(v) for v in parts.values()) == len(frames)
    assert all(parts[k] for k in ("train", "valid", "test"))

    held = split(frames, valid=0.1, test=0.0, hold_out={"metal": ["Mn"]})
    assert {a.info["metal"] for a in held["test"]} == {"Mn"}
    assert "Mn" not in {a.info["metal"] for a in held["train"] + held["valid"]}


def test_write_dataset_manifest(tmp_path):
    frames = []
    for i in range(6):
        frames += _labelled(f"run{i}", "Co" if i % 2 else "")
    man = write_dataset(frames, tmp_path / "ds", valid=0.2, test=0.2)
    on_disk = json.loads((tmp_path / "ds" / "manifest.json").read_text())
    assert on_disk == man
    assert man["energy_key"] == "REF_energy"
    total = sum(s["n_frames"] for s in man["sets"].values())
    assert total == len(frames)
    assert (tmp_path / "ds" / "train.extxyz").exists()
    assert len(man["sets"]["train"]["sha256"]) == 64


def test_detect_format(tmp_path):
    assert detect_format(LOG) == "gamess"
    (tmp_path / "OUTCAR").write_text("")
    assert detect_format(tmp_path) == "vasp"
    assert detect_format(tmp_path / "OUTCAR") == "vasp"
    assert detect_format(DATA / "outputs" / "pw.out") == "qe"
    with pytest.raises(ValueError):
        detect_format(DATA / "porphine.cif")


def test_metals_in():
    assert metals_in(molecule("H2O")) == ""
    assert metals_in(bulk("Cu")) == "Cu"


def test_cli_ml_dataset(tmp_path, capsys):
    from reticore.cli import main

    assert (
        main(["ml-dataset", str(LOG), "-o", str(tmp_path / "ds"), "--valid", "0", "--test", "0"])
        == 0
    )
    assert "train" in capsys.readouterr().out
    man = json.loads((tmp_path / "ds" / "manifest.json").read_text())
    assert man["sets"]["train"]["n_frames"] == 2
