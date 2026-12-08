# Ten-minute quickstart

This walk-through goes from a framework CIF to spin-resolved DFT inputs,
then from (pretend) results to a limiting potential. Every step runs on a
laptop in well under a second.

## 1. Read and check a structure

```python
from reticore import read_structure, validate

atoms = read_structure("porphine.cif")      # warns about overlaps, isolated atoms, ...
report = validate(atoms)
print(report.ok, report.formula, report.min_distance)
```

`read_structure` stores the file path and its SHA-256 in `atoms.info`, so
every input written later can be traced back to the exact source file.

## 2. Find metal sites

```python
from reticore import find_sites, unique_sites

sites = unique_sites(atoms, find_sites(atoms))
for s in sites:
    print(s.kind, s.multiplicity, s.center)
```

Three families are detected: four-donor macrocycle pockets (`N4`, `N2O2`, ...),
bidentate chelating pairs (`N2`, ...) and open metal sites (`OMS`).
Equivalent sites are merged, with a multiplicity count.

## 3. Place a metal and an adsorbate

```python
from reticore import place_metal, add_adsorbate

m = place_metal(atoms, sites[0], "Co", oxidation_state=2)
cooh = add_adsorbate(m.atoms, m.metal_index, "COOH", sites[0].normal)
```

## 4. Enumerate spin states and write inputs

```python
from reticore.spin import state_unpaired_options
from reticore.calc import write_inputs

for u in state_unpaired_options("Co", 2, cooh.numbers, m.formal_charge):
    write_inputs(cooh, f"runs/Co_COOH/S{u}", "vasp",
                 metal_index=m.metal_index, unpaired=u, charge=m.formal_charge)
```

Each spin state gets its own directory, with `NUPDOWN` fixed, so the states
are compared explicitly rather than left to the SCF.

## 5. Bundle for the cluster

```python
from reticore.jobs import make_job, bundle

jobs = [make_job("bundle", f"Co_COOH_S{u}", cooh, "vasp",
                 metal_index=m.metal_index, unpaired=u)
        for u in state_unpaired_options("Co", 2, cooh.numbers)]
bundle(jobs, "bundle", scheduler="slurm", archive=True)   # -> bundle.tar.gz
```

Copy `bundle.tar.gz` to the cluster, untar, `sbatch submit.sh`. When it is
done, copy it back and run `reticore collect bundle`.

## 6. Free energies

```python
from reticore import limiting_potential

gas = {"H2": -6.77, "H2O": -14.22, "CO2": -22.96, "CO": -14.43}   # your own references
energies = {"*": -100.0, "*COOH": -126.1, "*CO": -115.5}
r = limiting_potential("CO2RR_CO", energies, gas)
print(r["U_L"], r["potential_determining_step"])
```

The numbers above are placeholders. Use your own gas-phase free energies
and add ZPE - TS corrections (see the [thermochemistry guide](guide/thermochemistry.md)).
