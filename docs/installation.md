# Installation

reticore needs Python 3.11 or newer. Its only required dependencies are
ASE, NumPy and SciPy, so it installs on a laptop in seconds.

## pip

```bash
pip install reticore                 # once released on PyPI
pip install "reticore[plot]"         # + matplotlib for free-energy diagrams
pip install "reticore[mace]"         # + MACE-MP universal potential
pip install "reticore[pymatgen]"     # + bond-valence oxidation states
pip install "reticore[symmetry]"     # + spglib for exact symmetry reduction
```

From a clone of the repository:

```bash
git clone https://github.com/zakir2022/reticore
cd reticore
pip install -e ".[dev]"
pytest -q
```

## conda

```bash
conda create -n reticore -c conda-forge python=3.12 ase numpy scipy matplotlib
conda activate reticore
pip install reticore
```

## Optional external programs

reticore only writes inputs and reads outputs. It never runs a DFT code
itself, so none of these is needed to install or test it:

| Program | Used for | Notes |
| --- | --- | --- |
| VASP | periodic DFT | supply your own POTCARs |
| Quantum ESPRESSO (pw.x) | periodic DFT | supply pseudopotentials |
| CP2K | periodic DFT (GPW) | `BASIS_MOLOPT`, `GTH_POTENTIALS`, `dftd3.dat` from the CP2K data directory |
| ORCA, Gaussian, GAMESS-US | cluster DFT and TD-DFT | GAMESS def2 basis sets ship with reticore |
| QuantumATK | periodic DFT (LCAO or plane waves) | jobs run with `atkpython` |

## Checking the install

```bash
reticore --version
reticore check my_framework.cif
```
