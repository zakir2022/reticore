import json

import pytest
from ase import Atoms

from reticore.protocol import MP_U_VALUES, Protocol, variant


@pytest.fixture
def cell():
    a = Atoms(
        "CoN4",
        positions=[(0, 0, 0), (2, 0, 0), (-2, 0, 0), (0, 2, 0), (0, -2, 0)],
        cell=[10, 10, 15],
        pbc=True,
    )
    a.center()
    return a


def test_hash_is_stable_and_content_based():
    a, b = Protocol(name="P"), Protocol(name="P")
    assert a.hash == b.hash and len(a.hash) == 12
    assert variant(a, "P", encut=600.0).hash != a.hash
    assert Protocol.from_dict(a.to_dict()).hash == a.hash


def test_vasp_incar_u_and_r2scan():
    p = Protocol(name="P")
    tags = p.vasp_incar(["Co", "N"])
    assert tags["LDAUL"] == "2 -1" and tags["LDAUU"] == f"{MP_U_VALUES['Co']:g} 0"
    assert tags["IVDW"] == 12 and tags["EDIFFG"] == -0.03
    assert "LDAU" not in p.vasp_incar(["Cu", "N"])
    r = variant(p, "R", functional="R2SCAN", hubbard_u={})
    t = r.vasp_incar(["Co", "N"])
    assert t["METAGGA"] == "R2SCAN" and "GGA" not in t and "VDW_A1" in t and "LDAU" not in t


def test_write_vasp_stamps_protocol(cell, tmp_path):
    p = Protocol(name="P", kpoint_density=40)
    d = p.write_vasp(cell, tmp_path / "run", metal_index=0, unpaired=1, incar={"NSW": 0})
    incar = (d / "INCAR").read_text()
    assert "ENCUT = 520.0" in incar and "LDAU = .TRUE." in incar and "NSW = 0" in incar
    assert (d / "KPOINTS").read_text().splitlines()[3] == "4 4 3"
    rec = json.loads((d / "protocol.json").read_text())
    assert rec["hash"] == p.hash and rec["potcars"] == ["Co", "N"]
    assert p.potcar_symbols(["Co", "N"]) == ["Co", "N"]
    with pytest.raises(KeyError):
        p.potcar_symbols(["Xe"])
