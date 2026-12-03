# Tutorial 2: carving clusters and testing size convergence

Cluster methods (TD-DFT, valence bond, multireference) need a finite
fragment. This tutorial carves Co-porphine fragments of growing size and
writes an ORCA TD-DFT input for each.

```python
from reticore import carve, find_sites, grow, place_metal, read_structure
from reticore.data import example_path
from reticore.molcalc import write_orca

atoms = read_structure(example_path("porphine"))
site = find_sites(atoms)[0]
m = place_metal(atoms, site, "Co")

for f in grow(m.atoms, m.metal_index, max_shells=4):
    print(f.shells, f.atoms.get_chemical_formula(), len(f.cap_indices), f.multiplicity)
    write_orca(f.atoms, f"frag/shell{f.shells}/orca.inp",
               charge=f.charge, multiplicity=f.multiplicity, tddft=20)
```

Output:

```
1 H8CoN4 8 2
2 C12H12CoN4 8 2
3 C20H12CoN4 0 2
```

Shell 3 is the whole molecule. In a real COF the fragments keep growing
along the linkers, and you stop when the property you care about (an
excitation energy, a VB weight) stops changing.

Carving around an empty pocket works with a point instead of an atom:

```python
f = carve(atoms, site.center, radius=3.5)   # the four N and their neighbours, H-capped
```

Use `cap="CH3"` for methyl caps, and pass `charge=` for charged fragments;
an inconsistent `multiplicity` raises an error before any input is written.
