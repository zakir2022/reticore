# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses
[semantic versioning](https://semver.org/).

## [Unreleased]

## [0.4.0] - 2026-12-08

### Added
- `reticore.ml.potentials`: one registry of ML interatomic potentials
  (`mace-mp`, `mace:<model file>`, `orb`, `mattersim`, `sevennet`, `uma`,
  `emt`) with licences, `available()` and `register()` for new models, so the
  tools stop keeping their own `get_calculator`. Optional extras `orb`,
  `mattersim`, `sevennet` and `uma`.
- `reticore.ml.data`: labelled training sets for fine-tuning ML potentials.
  Reads every gradient step of GAMESS-US optimisations (with charge and
  multiplicity), VASP and Quantum ESPRESSO runs and labelled extended XYZ;
  `split` keeps the steps of one run together and can hold out whole metals;
  `write_dataset` writes `train/valid/test.extxyz` and a manifest with hashes.
- `reticore ml-dataset` command.
- `reticore.ml.uncertainty`: `Committee` calculator (mean of several models,
  with energy and per-atom force spread), `flag_uncertain`, and `calibrate`
  (scale factor, coverage, rank correlation of spread with error).
- `reticore.ml.tabular`: `EnsembleRegressor` (a bootstrap tree
  ensemble, for any property) and `GPRegressor` (Gaussian process for small
  data), both with mean and standard deviation, fine-tuning, group-aware
  cross-validation and save/load; `conformal_scale` for intervals with a set
  coverage. New extra `ml` (scikit-learn, joblib).
- `reticore.ml.active`: acquisition functions (uncertainty, UCB, expected
  improvement, greedy) and `select`, which picks a diverse batch of next DFT
  runs under a core-hour budget.
- `reticore.ml.finetune`: `write_finetune_bundle` writes MACE fine-tuning
  jobs (multihead replay of MACE-MP-0 by default, one model per seed for a
  committee) in the `reticore.jobs` bundle layout; `find_models` lists the
  trained models; `evaluate` reports energy and force errors and the
  calibration of a committee's spread.
- Release tooling: a tag-triggered `Release` workflow (version checks, wheel
  tests, PyPI trusted publishing, GitHub release from the changelog),
  `scripts/check_release.py`, `RELEASING.md` and issue templates.

### Changed
- `calc.ml.get_calculator` now uses the shared registry; same names and
  defaults, plus the new models.
- README, manual and package metadata cover the QuantumATK and GAMESS-US back
  ends; documentation links point to Read the Docs; `CITATION.cff` matches the
  package version.

### Fixed
- `molcalc.write_gamess` with a solvent now gives metal atoms explicit PCM
  radii (`$PCMCAV RIN`); GAMESS's default VANDW table has none for transition
  metals and stops with "PCM SPHERE(S) MUST HAVE A POSITIVE RADIUS".

## [0.3.1] - 2026-12-04

### Added
- `write_atk(band_gap=True, gap_kpoints=...)`: band structure on the SCF mesh
  plus extra k-points (DOS fallback) gives `band_gap_ev`, `vbm_ev` and `cbm_ev`
  in `atk_result.json`.
- `write_atk(structure_from=...)`: start from the converged structure of an
  earlier job (e.g. HSE06 single point after a PBE relaxation).
- `write_atk(slab=True)`: Neumann boundary conditions at both vacuum ends
  (LCAO; QuantumATK's counterpart of a dipole correction) and, for
  `task="cellrelax"`, a fixed c axis so only the in-plane cell relaxes.

## [0.3.0] - 2026-12-04

### Added
- QuantumATK back end: `calc.write_atk` writes a self-contained `atkpython`
  job script (LCAO with the PseudoDojo Medium basis or plane waves; PBE or
  HSE06; spin from `metal_index`/`unpaired`/`magmoms`; DFT+U from `ldau`; D3;
  relax, cell relax or SCF) that saves `atk_result.json`, read by
  `calc.read_atk`. `write_inputs`, `read_result`, `jobs.make_job` and job
  bundles accept `code="atk"`. Version-dependent API calls try each known
  spelling and log the one used; `jobs.atk_smoke_jobs` checks a new install.
- `molcalc.write_gamess` / `read_gamess` / `read_gamess_geometry`: GAMESS-US
  inputs with in-line def2-SVP/def2-TZVP basis sets (H-Kr, shipped), D3(BJ),
  PCM, TD-DFT and delocalised-coordinate optimisations, for XMVB Cloud's
  XEDA(GAMESS) job type. `jobs.make_job(..., code="gamess")` and `collect`
  support it.

## [0.2.2] - 2026-12-03

### Added
- `symmetry`: spglib operations as atom permutations, canonical forms, orbit
  sizes and orbit reduction of candidate sets (optional extra `symmetry`).
- `calc.relax_symmetric`: rattle and cell-relax, refine the found space
  group, relax again under `FixSymmetry`.

## [0.2.1] - 2026-12-03

### Changed
- `cluster.carve` never cuts rings of up to `ring_max=6` atoms and never caps
  across multiple bonds (`multiple_bond_ratio=0.9`), so fragments stay
  chemically sensible (whole pyrroles, phenyls, imines). Set either to 0 for
  the old behaviour. Rules suggested during cluster-model development.

## [0.2.0] - 2026-12-03

### Added
- `interface`: coincidence-lattice search for 2D heterostructures
  (Hermite-normal-form supercells, rotation scan, stiffness-weighted strain
  split, Green-Lagrange strain, Gauss reduction, Pareto front).
- `calc.relax`: `cell=True` (FrechetCellFilter), `rattle`/`seed` to leave
  symmetric saddle points, and a choice of ASE optimizer.

## [0.1.2] - 2026-12-03

### Added
- `protocol`: frozen `Protocol` with a content hash, VASP tags (PBE+U with
  Materials Project U values, D3(BJ), r2SCAN-D3(BJ)), PAW-set table,
  `write_vasp` that stamps `protocol.json`, and `variant` for test protocols.

## [0.1.1] - 2026-12-03

### Added
- `graph.periodic_components`: per-component periodic dimensionality (rank of
  the translation lattice) for any sub-network; `BondGraph.d` bond lengths and
  `BondGraph.subset(atoms_mask, bond_mask)`.
- `CalcResult.magmoms` (VASP per-atom moments), `version` and `n_ionic_steps`
  for all three periodic codes.

### Changed
- `io.validate` finds overlaps with a neighbour list instead of an N x N
  distance matrix, so 10^4-atom cells are cheap.

## [0.1.0] - 2026-12-03

First release, carved out of the metal-site workflow code and extended.

### Added
- `io`: structure reading with source hashes, validation reports, provenance
  records, optional pymatgen/MOFChecker hooks.
- `geometry`, `graph`: minimum-image helpers, periodic bond graphs,
  image-aware breadth-first walks, connected components, dimensionality.
- `sites`, `metalate`, `adsorbates`, `spin`, `reactions`, `che`: site
  detection, metalation, intermediates, spin enumeration, CHE analysis;
  custom adsorbates and pathways can be registered; `overpotential` and
  `ideal_gas_correction`.
- `calc`: VASP/QE/CP2K writers with explicit MAGMOM, Dudarev DFT+U, NELECT
  from ZVAL, CP2K run types; `write_inputs` dispatcher; regex-based output
  parsers; ML-potential relaxation.
- `cluster`: bond-graph fragment carving with H/CH3 caps, shared-neighbour
  closing, metal-bond handling, charge/multiplicity checks, size series.
- `molcalc`: ORCA and Gaussian writers and parsers (energies, TD-DFT states,
  oscillator strengths for ORCA 5 and 6 tables), spectrum broadening.
- `jobs`: job bundles with SLURM/PBS/local submit scripts, TOML server
  configs, resumable `run_one.sh`, result collection to JSON/CSV.
- `reticore` command line: `check`, `sites`, `carve`, `collect`.
- Sphinx user manual, four tutorials, manual template for downstream tools.

### Fixed
- The clean-site state of the CO2RR and NO3RR pathways no longer counts the
  reactant as already consumed, so the first step's free energy is right and
  it can be the potential-determining step.
