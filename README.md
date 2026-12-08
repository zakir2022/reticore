# reticore

[![CI](https://github.com/zakir2022/reticore/actions/workflows/ci.yml/badge.svg)](https://github.com/zakir2022/reticore/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
![Python](https://img.shields.io/badge/python-3.11%20%7C%203.12%20%7C%203.13-blue)
[![Docs](https://readthedocs.org/projects/reticore/badge/?version=latest)](https://reticore.readthedocs.io)
[![PyPI](https://img.shields.io/pypi/v/reticore)](https://pypi.org/project/reticore/)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24965611.svg)](https://doi.org/10.5281/zenodo.24965611)

**reticore** ("reticular core") is the shared core library for a family of
computational tools on metal sites in covalent and metal-organic frameworks
and their hybrids. It holds the parts every tool needs, so a fix or a new DFT
code reaches all of them at once.

| Module | What it does |
| --- | --- |
| `reticore.io` | read any ASE format, validate (overlaps, isolated atoms, disordered H), provenance records with file hashes |
| `reticore.graph` | periodic bond graphs, connected components, bonded dimensionality |
| `reticore.sites` | N4/N2O2 macrocycle pockets, bidentate chelates, open metal sites; symmetry-unique merging |
| `reticore.metalate`, `adsorbates`, `spin` | place metals and HER/CO2RR/NO3RR/cycloaddition intermediates; enumerate spin states |
| `reticore.reactions`, `che` | reaction pathways and computational hydrogen electrode free energies, limiting potentials, ZPE-TS corrections |
| `reticore.calc` | VASP, Quantum ESPRESSO, CP2K and QuantumATK inputs (spin, DFT+U, NELECT), output parsers, ML-potential relaxation |
| `reticore.cluster` | carve H- or CH3-capped clusters from periodic cells, with charge/spin bookkeeping and size-convergence series |
| `reticore.molcalc` | ORCA, Gaussian and GAMESS-US inputs (incl. TD-DFT), output and excited-state parsers, broadened spectra |
| `reticore.interface` | coincidence-lattice search and stiffness-weighted strain split for 2D heterostructures |
| `reticore.protocol` | frozen DFT protocols with a content hash, stamped into every input |
| `reticore.symmetry` | spglib atom permutations and exact orbit reduction of candidate sites or defects |
| `reticore.jobs` | bundle many jobs for SLURM/PBS with resumable array scripts; collect results to CSV/JSON |

## Install

```bash
pip install reticore                  # Python >= 3.11
pip install "reticore[symmetry,plot]" # + spglib and matplotlib
```

Only ASE, NumPy and SciPy are required. reticore writes inputs and reads
outputs; it never runs a DFT code itself. For development:

```bash
git clone https://github.com/zakir2022/reticore && cd reticore
pip install -e ".[dev]"
pytest -q
```

See the [installation guide](https://reticore.readthedocs.io/en/latest/installation.html).

## Thirty-second example

```python
from reticore import read_structure, find_sites, unique_sites, place_metal, carve
from reticore.calc import write_inputs
from reticore.data import example_path

atoms = read_structure(example_path("porphine"))
site = unique_sites(atoms, find_sites(atoms))[0]          # N4 pocket
m = place_metal(atoms, site, "Co")
write_inputs(m.atoms, "runs/Co_S1", "vasp", metal_index=m.metal_index, unpaired=1)
frag = carve(m.atoms, m.metal_index, shells=2)             # capped cluster for ORCA/Gaussian
```

## Documentation

The user manual is at **https://reticore.readthedocs.io** (sources in
[`docs/`](docs/)): installation, a ten-minute
quickstart, a user guide per module, four tutorials that run on a laptop,
the API reference, the command line and a FAQ. Build it with

```bash
pip install -e ".[docs]"
sphinx-build -b html docs docs/_build/html
```

`docs/manual-template/` is the skeleton that tools built on reticore copy
for their own manuals.

## Citing

If reticore helps your research, please cite it:

> Zakir Ullah. *reticore: shared core library for reticular-framework
> catalysis tools*. Zenodo. https://doi.org/10.5281/zenodo.24965611

```bibtex
@software{reticore,
  author    = {Ullah, Zakir},
  title     = {reticore: shared core library for reticular-framework catalysis tools},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.24965611},
  url       = {https://doi.org/10.5281/zenodo.24965611}
}
```

This DOI always points to the latest version; each release also has its own
DOI on Zenodo. GitHub's "Cite this repository" button gives the same from
[CITATION.cff](CITATION.cff).

## Contributing

Bug reports, questions and pull requests are welcome; see
[CONTRIBUTING.md](CONTRIBUTING.md).

## License

MIT. See [LICENSE](LICENSE).
