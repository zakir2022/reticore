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
1 C20H12CoN4 0 2
```

Even one shell gives the whole Co-porphine. The carver never cuts through a
ring of six or fewer atoms (`ring_max=6`), never caps across a double bond
(`multiple_bond_ratio=0.9`), and pulls in any atom bonded to two fragment
atoms. Here that closes every pyrrole and then every meso carbon, so the
macrocycle stays intact. In a real porphyrin COF, the next shells add the
phenyl linkers and imine groups one chemically sensible step at a time. You
stop growing when the property you care about (an excitation energy, a VB
weight) stops changing.

To see raw bond-shell fragments, switch the rules off:

```python
for f in grow(m.atoms, m.metal_index, max_shells=4, ring_max=0, multiple_bond_ratio=0):
    print(f.shells, f.atoms.get_chemical_formula(), len(f.cap_indices))
```

Carving around an empty pocket works with a point instead of an atom:

```python
f = carve(atoms, site.center, radius=3.5)   # starts from the four N; ring rules complete the macrocycle
```

Use `cap="CH3"` for methyl caps, and pass `charge=` for charged fragments;
an inconsistent `multiplicity` raises an error before any input is written.
