"""Regenerate the test fixtures (needs RDKit). Not run by the test suite."""

from pathlib import Path

import numpy as np
from ase import Atoms
from ase.io import write

HERE = Path(__file__).parent
SMILES = {"bipyridine": "c1ccnc(c1)-c2ccccn2"}


def porphine() -> Atoms:
    """Idealised planar D4h free-base porphine built from standard bond lengths.

    Force-field embedding does not keep the macrocycle planar, so the core is
    built geometrically: N-Ca 1.37, Ca-Cb 1.44, Cb-Cb 1.36, Ca-Cmeso 1.41 A.
    """
    quarter = {
        "N": [(2.05, 0.0)],
        "C": [(2.87, 1.10), (2.87, -1.10), (4.25, 0.68), (4.25, -0.68), (2.44, 2.44)],
        "H": [(5.13, 1.31), (5.13, -1.31), (3.20, 3.20)],
    }
    sym, pos = [], []
    for k in range(4):
        c, s = np.cos(k * np.pi / 2), np.sin(k * np.pi / 2)
        for el, pts in quarter.items():
            for x, y in pts:
                sym.append(el)
                pos.append((c * x - s * y, s * x + c * y, 0.0))
    # inner N-H on two opposite pyrroles (free base)
    sym += ["H", "H"]
    pos += [(1.04, 0.0, 0.0), (-1.04, 0.0, 0.0)]
    return Atoms(sym, positions=pos)


def bipyridine() -> Atoms:
    """2,2'-bipyridine in the cis (chelating) conformation."""
    from rdkit import Chem
    from rdkit.Chem import AllChem, rdMolTransforms

    mol = Chem.AddHs(Chem.MolFromSmiles(SMILES["bipyridine"]))
    AllChem.EmbedMolecule(mol, randomSeed=7)
    AllChem.MMFFOptimizeMolecule(mol)
    conf = mol.GetConformer()
    rdMolTransforms.SetDihedralDeg(conf, 3, 4, 6, 11, 0.0)  # N3-C4-C6-N11 cis
    return Atoms([x.GetSymbol() for x in mol.GetAtoms()], positions=conf.GetPositions())


def main():
    structures = {"porphine": porphine(), "bipyridine": bipyridine()}
    for name, a in structures.items():
        a.cell = np.diag([22.0, 22.0, 15.0])
        a.pbc = True
        a.center()
        # shift so the molecule straddles the cell boundary: tests minimum image
        a.translate([11.0, 0.0, 0.0])
        a.wrap()
        write(HERE / f"{name}.cif", a)
        print(name, len(a))


if __name__ == "__main__":
    main()
