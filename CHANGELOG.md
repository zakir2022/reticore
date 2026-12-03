# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses
[semantic versioning](https://semver.org/).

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
