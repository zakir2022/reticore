# Sites, metals, adsorbates and spin

| Site found in free-base porphine | Co placed, OH added |
|:---:|:---:|
| ![The N4 pocket of porphine, marked in orange](../figures/porphine-n4-site.png) | ![Cobalt in the pocket with an OH adsorbate](../figures/co-porphyrin-oh.png) |

*Left: `find_sites` finds the N4 pocket (orange marker). Right: after
`place_metal` (Co, pocket N-H removed) and `add_adsorbate` (OH). Pictures
from [Reticore Studio](https://github.com/zakir2022/reticore-studio), which
runs these same functions.*

## Site detection

{func}`reticore.sites.find_sites` runs three finders, all with
minimum-image distances so pockets across the cell boundary are found:

`find_macrocycle_pockets`
: two donors 3.4-4.6 A apart whose midpoint has exactly four roughly coplanar
  donors at 1.7-2.4 A, and no metal in the centre (porphyrin, phthalocyanine,
  salen-like N2O2 with `donors=("N", "O")`).

`find_chelating_pairs`
: two sp2 donors 2.4-3.0 A apart, each with at most two heavy neighbours and
  no H or metal (bipyridine, phenanthroline, imine-pyridine). The metal goes
  2.0 A from both, away from the donors' own neighbours. Crowded sites are
  dropped.

`find_open_metal_sites`
: metals with five or fewer non-metal neighbours. The open direction is
  opposite the sum of the bond vectors, or the donor-plane normal for square
  planar centres.

{func}`~reticore.sites.unique_sites` merges sites with the same local
environment fingerprint and keeps a multiplicity. It is geometric rather than
space-group based, which is robust for the P1 cells framework builders emit.

## Placing metals

{func}`reticore.metalate.place_metal` returns a
{class}`~reticore.metalate.MetalatedModel` with the new structure, the metal
index and a suggested cell charge:

- macrocycle pockets lose their N-H hydrogens, so N4(2-) + M(II) is neutral;
- chelating pairs stay neutral, so the suggested charge equals the oxidation state;
- open metal sites are transmetalated in place.

## Adsorbates

{func}`reticore.adsorbates.add_adsorbate` places one of the built-in
templates (`reticore.adsorbates.available()`) on the metal along the site
normal, choosing the side with more room (important for stacked 2D layers),
and warns if it ends up closer than 1.3 A to the framework. Add your own with
{func}`~reticore.adsorbates.register`.

## Spin states

{mod}`reticore.spin` lists all plausible numbers of unpaired d electrons
(`unpaired_electron_options("Fe", 2) == [4, 2, 0]`).
{func}`~reticore.spin.state_unpaired_options` shifts them by one for radical
adsorbates so the parity matches the model's total electron count.

## Exact symmetry reduction

{mod}`reticore.symmetry` (needs `pip install "reticore[symmetry]"`) turns the
spglib operations of a cell into atom permutations.
{func}`~reticore.symmetry.reduce` groups any candidates defined by atom sets
(sites, vacancy pairs, substitutions) into orbits, with one representative
and its multiplicity each. Relax idealised frameworks with
{func}`reticore.calc.relax_symmetric` first: a plain rattled relaxation leaves
a P1 cell, and every orbit then splits.
