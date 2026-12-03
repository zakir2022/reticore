# Tutorial 1: from a framework to spin-resolved DFT inputs

Runs on a laptop in about a second. Uses the bundled free-base porphine
cell, whose N4 pocket straddles the cell boundary.

```python
from reticore import add_adsorbate, find_sites, place_metal, read_structure, unique_sites
from reticore.calc import write_inputs
from reticore.data import example_path
from reticore.reactions import get_pathway
from reticore.spin import state_unpaired_options

atoms = read_structure(example_path("porphine"))
site = unique_sites(atoms, find_sites(atoms))[0]
print(site.kind, site.multiplicity)                  # N4 1

pathway = get_pathway("CO2RR_CO")
for metal in ["Fe", "Co", "Ni"]:
    m = place_metal(atoms, site, metal)
    states = {"clean": m.atoms}
    for ads in pathway.adsorbates:                   # COOH, CO
        states[ads] = add_adsorbate(m.atoms, m.metal_index, ads, site.normal)
    for label, a in states.items():
        for u in state_unpaired_options(metal, 2, a.numbers, m.formal_charge):
            write_inputs(a, f"runs/{metal}_{label}/S{u}", "vasp",
                         metal_index=m.metal_index, unpaired=u, charge=m.formal_charge)
```

`runs/` now holds one directory per metal, intermediate and spin state.
Co(II) porphyrin gets S1 and S3 for the clean site, while *COOH (a radical)
flips the parity and gets S0, S2 and S4.

Swap `"vasp"` for `"qe"` or `"cp2k"` to get the same set for another code.
