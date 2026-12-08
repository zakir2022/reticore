# Clusters and molecular codes

## Carving fragments

{func}`reticore.cluster.carve` grows a fragment along the bond graph from an
atom (for example the metal) or a point (an empty pocket), so the fragment
is always one connected piece, even across cell boundaries.

- `shells=n` walks n bonds out; `radius=r` limits by distance; give either or both.
- Terminal atoms (H, carbonyl O) always come with their neighbour.
- An outside atom bonded to two fragment atoms is taken in, so two caps never
  land on the same spot (`close_shared=True`).
- Rings of up to `ring_max=6` atoms are never cut: the rest of the ring is
  pulled in, including a phenyl hanging from a single fragment atom.
- Bonds shorter than `multiple_bond_ratio=0.9` times the sum of covalent
  radii (C=C, C=N, C=O) are never capped; the outside atom is pulled in, so
  caps never leave radicals. Set either option to 0 to switch it off.
- Cut bonds are capped with H at standard X-H lengths or with methyl groups
  (`cap="CH3"`). Bonds to metals are left uncapped by default and listed in
  `Fragment.uncapped`.
- You give the total `charge`. The electron count follows, and
  `multiplicity` defaults to 1 or 2 by parity, or is checked if you give it.

{func}`~reticore.cluster.grow` returns fragments of increasing size for a
convergence test of any property against fragment size.

## ORCA, Gaussian and GAMESS

{func}`~reticore.molcalc.write_orca` and {func}`~reticore.molcalc.write_gaussian`
write single-point, optimisation or TD-DFT inputs. Open shells switch to
UKS / unrestricted automatically, and a multiplicity inconsistent with the
electron count raises an error before anything is written.

{func}`~reticore.molcalc.read_orca` and {func}`~reticore.molcalc.read_gaussian`
return the final energy (eV), convergence and the excited states with
energies, oscillator strengths (length gauge) and orbital transitions.
{func}`~reticore.molcalc.spectrum` broadens them into a UV-vis curve.

{func}`~reticore.molcalc.write_gamess` writes GAMESS-US inputs with the
def2-SVP or def2-TZVP basis written in line (H-Kr, shipped with reticore),
D3(BJ), PCM solvation (metals get explicit cavity radii), TD-DFT and
optimisations in delocalised coordinates.
{func}`~reticore.molcalc.read_gamess` and
{func}`~reticore.molcalc.read_gamess_geometry` read energies, excited states
and the final geometry.
