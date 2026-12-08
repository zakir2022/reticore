import json

import numpy as np
import pytest
from ase.build import bulk
from ase.calculators.emt import EMT
from ase.calculators.lj import LennardJones

from reticore.ml import Committee
from reticore.ml.data import label, write_dataset
from reticore.ml.finetune import FinetuneConfig, evaluate, find_models, write_finetune_bundle


def _frames(n=12):
    out = []
    for k in range(n):
        a = bulk("Cu", "fcc", a=3.6).repeat(2)
        a.rattle(0.03, seed=k)
        a.calc = EMT()
        out.append(label(a, a.get_potential_energy(), a.get_forces(), source=f"run{k // 2}"))
    return out


def test_bundle_layout_and_flags(tmp_path):
    write_dataset(_frames(), tmp_path / "ds", valid=0.2, test=0.2)
    cfg = FinetuneConfig(E0s={29: -0.5}, extra={"max_num_epochs": 5})
    root = write_finetune_bundle(tmp_path / "ds", tmp_path / "ft", cfg, seeds=(0, 1))
    assert (root / "data" / "train.extxyz").exists()
    assert (root / "jobs.txt").read_text() == "finetune_s0\tmace\nfinetune_s1\tmace\n"
    sh = (root / "finetune_s1" / "train.sh").read_text()
    assert "mace.cli.run_train" in sh
    for flag in (
        "--seed=1",
        "--foundation_model=medium",
        "--multiheads_finetuning=True",
        "--energy_key=REF_energy",
        "--forces_key=REF_forces",
        "--train_file=../data/train.extxyz",
        "--test_file=../data/test.extxyz",
        "--max_num_epochs=5",
    ):
        assert flag in sh
    assert '{"29": -0.5}' in sh
    assert "--ema \\" in sh and "--swa \\" in sh and "--ema=True" not in sh
    assert "#SBATCH --array=1-2" in (root / "submit.sh").read_text()
    assert "mace) ./train.sh" in (root / "run_one.sh").read_text()
    man = json.loads((root / "manifest.json").read_text())
    assert man["kind"] == "mace-finetune" and man["seeds"] == [0, 1]
    assert man["dataset"]["energy_key"] == "REF_energy"
    assert find_models(root) == []
    (root / "finetune_s0" / "model").mkdir()
    (root / "finetune_s0" / "model" / "finetune_s0.model").write_text("")
    (root / "finetune_s0" / "model" / "finetune_s0_stagetwo.model").write_text("")
    assert [p.name for p in find_models(root)] == ["finetune_s0_stagetwo.model"]


def test_plain_finetune_and_missing_data(tmp_path):
    write_dataset(_frames(), tmp_path / "ds", valid=0.2, test=0.0)
    root = write_finetune_bundle(
        tmp_path / "ds",
        tmp_path / "ft",
        FinetuneConfig(multihead=False),
        seeds=(3,),
        scheduler="local",
    )
    sh = (root / "finetune_s3" / "train.sh").read_text()
    assert "--multiheads_finetuning=False" in sh and "--test_file" not in sh
    no_swa = FinetuneConfig(extra={"swa": False}).flags("x", "d", 0, False)
    assert "--swa" not in no_swa and "--ema" in no_swa
    with pytest.raises(FileNotFoundError):
        write_finetune_bundle(tmp_path / "nothing", tmp_path / "x")


def test_evaluate_exact_and_committee():
    fr = _frames(4)
    res = evaluate(EMT(), fr)
    assert res["energy_mae"] == pytest.approx(0, abs=1e-10) and res["forces_rmse"] < 1e-10
    com = Committee([EMT(), LennardJones(sigma=2.3, epsilon=0.4, rc=5.0)])
    r2 = evaluate(com, fr, per_atom=False)
    assert r2["energy_unit"] == "eV" and r2["forces_mae"] > 0
    assert "forces_calibration" in r2 and np.isfinite(r2["forces_calibration"]["scale"])
