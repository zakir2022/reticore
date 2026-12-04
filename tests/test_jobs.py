import json
import shutil
import tarfile

import pytest
from ase import Atoms

from reticore.cli import main
from reticore.jobs import Job, SchedulerConfig, bundle, collect, make_job

from .conftest import DATA

OUT = DATA / "outputs"


@pytest.fixture
def cell():
    a = Atoms(
        "CoN4",
        positions=[(0, 0, 0), (2, 0, 0), (-2, 0, 0), (0, 2, 0), (0, -2, 0)],
        cell=[10, 10, 10],
        pbc=True,
    )
    a.center()
    return a


def test_bundle_and_collect(cell, tmp_path):
    root = tmp_path / "b"
    mol = Atoms("OH2", positions=[(0, 0, 0), (0.76, 0.59, 0), (-0.76, 0.59, 0)])
    jobs = [
        make_job(
            root,
            "co_S3",
            cell,
            "vasp",
            metadata={"metal": "Co", "spin": 3},
            metal_index=0,
            unpaired=3,
        ),
        make_job(root, "co_qe", cell, "qe", unpaired=1, metal_index=0),
        make_job(root, "water", mol, "orca", tddft=5),
    ]
    cfg = SchedulerConfig(
        header=["#SBATCH -p normal"],
        setup=["module load vasp"],
        commands={"vasp": "srun vasp_std > vasp.out"},
        max_parallel=2,
    )
    bundle(jobs, root, scheduler=cfg, name="test")
    sub = (root / "submit.sh").read_text()
    assert "#SBATCH --array=1-3%2" in sub and "#SBATCH -p normal" in sub
    run = (root / "run_one.sh").read_text()
    assert "vasp) srun vasp_std > vasp.out ;;" in run and "module load vasp" in run
    assert "orca) " in run and "cp2k)" not in run
    assert (root / "jobs.txt").read_text().splitlines()[0] == "co_S3\tvasp"
    assert (
        json.loads((root / "co_S3" / "provenance.json").read_text())["parameters"]["code"] == "vasp"
    )

    # pretend the cluster ran two of them
    for f in ("OUTCAR", "OSZICAR"):
        shutil.copy(OUT / f, root / "co_S3" / f)
    (root / "co_S3" / "DONE").touch()
    shutil.copy(OUT / "orca.out", root / "water" / "orca.out")
    (root / "water" / "DONE").touch()

    rows = {r["name"]: r for r in collect(root)}
    assert rows["co_S3"]["status"] == "done" and rows["co_S3"]["converged"]
    assert rows["co_S3"]["meta.metal"] == "Co"
    assert rows["co_qe"]["status"] == "pending" and not rows["co_qe"]["converged"]
    assert rows["water"]["n_excitations"] == 2
    assert (root / "results.csv").read_text().startswith("name,code,status")


def test_pbs_local_archive_and_toml(cell, tmp_path):
    root = tmp_path / "p"
    jobs = [make_job(root, "a", cell, "cp2k")]
    assert "#PBS -J 1-1" in (bundle(jobs, root, "pbs") / "submit.sh").read_text()
    assert "seq 1 1" in (bundle(jobs, root, "local") / "submit.sh").read_text()
    toml = tmp_path / "server.toml"
    toml.write_text(
        'kind = "slurm"\nheader = ["#SBATCH -A myacct"]\n[commands]\ncp2k = "cp2k.popt"\n'
    )
    tgz = bundle(jobs, root, toml, archive=True)
    assert tgz.name == "p.tar.gz"
    with tarfile.open(tgz) as t:
        assert "p/a/cp2k.inp" in t.getnames()
    assert "cp2k.popt" in (root / "run_one.sh").read_text()


def test_job_validation(tmp_path):
    with pytest.raises(ValueError):
        Job("x", "abinit", "x")
    with pytest.raises(ValueError):
        bundle([], tmp_path)
    with pytest.raises(ValueError):
        bundle([Job("a", "vasp", "a"), Job("b", "vasp", "a")], tmp_path)


def test_cli(tmp_path, capsys):
    assert main(["check", str(DATA / "porphine.cif")]) == 0
    assert "OK" in capsys.readouterr().out
    assert main(["sites", str(DATA / "porphine.cif")]) == 0
    assert json.loads(capsys.readouterr().out)[0]["kind"] == "N4"
    out = tmp_path / "f.xyz"
    assert main(["carve", str(DATA / "porphine.cif"), "0", "-o", str(out), "--shells", "2"]) == 0
    assert out.exists()


def test_atk_smoke_jobs(tmp_path):
    from reticore.jobs import atk_smoke_jobs, bundle

    jobs = atk_smoke_jobs(tmp_path)
    assert [j.name for j in jobs] == ["smoke_lcao_pbeu", "smoke_pw_pbe", "smoke_lcao_hse"]
    bundle(jobs, tmp_path, scheduler="slurm")
    t = (tmp_path / "smoke_lcao_hse" / "atk.py").read_text()
    assert "'functional': 'HSE06'" in t and "'max_steps': 2" in t
