# Periodic DFT inputs, parsing and ML relaxation

## Writers

| Function | Files | Spin | Charge |
| --- | --- | --- | --- |
| {func}`~reticore.calc.write_vasp` | POSCAR, INCAR, KPOINTS | `NUPDOWN`, `MAGMOM` | `NELECT` from `zval`, else flagged in the header |
| {func}`~reticore.calc.write_qe` | pw.x input | `tot_magnetization` | `tot_charge` |
| {func}`~reticore.calc.write_cp2k` | cp2k.inp | `MULTIPLICITY`, UKS | `CHARGE` |

Defaults are spin-polarised PBE with D3 dispersion, Gaussian smearing and a
Gamma-centred k-grid of `ceil(25 / |a_i|)` along periodic axes
({func}`~reticore.calc.kpoint_grid`). They are starting points: choose
POTCARs, pseudopotentials and Hubbard U values yourself.

```python
from reticore.calc import write_vasp

write_vasp(atoms, "run", metal_index=i, unpaired=3,
           ldau={"Co": (2, 3.3)},            # Dudarev U_eff on Co d
           zval={"Co": 9, "C": 4, "N": 5, "H": 1}, charge=1,   # -> NELECT
           incar={"LDIPOL": True, "IDIPOL": 3})               # slab dipole correction
```

{func}`~reticore.calc.write_inputs` dispatches by code name and drops
keywords a writer does not take, so one call site serves all three codes.

## Parsers

{func}`~reticore.calc.read_vasp`, {func}`~reticore.calc.read_qe` and
{func}`~reticore.calc.read_cp2k` return a {class}`~reticore.calc.CalcResult`
with the final energy (eV), a convergence flag, the total magnetisation and,
when ASE can read it, the final structure and largest force. The core
fields come from plain regular expressions, so they also work on truncated
or running outputs. A relaxation counts as converged only if the optimiser
says so; a static run only if it finished.

## ML-potential relaxation

{func}`reticore.calc.relax` relaxes with any ASE calculator, optionally
freezing everything beyond a radius from the metal.
{func}`~reticore.calc.get_calculator` returns MACE-MP (`"mace-mp"`, needs
`mace-torch`) or EMT for tests. Treat ML potentials as a ranking filter:
they are unreliable for open-shell metal centres and spin states, so keep a
DFT check on the top candidates.

## Protocols

A {class}`reticore.protocol.Protocol` freezes every setting of a DFT protocol
(functional, Hubbard U values, dispersion, cutoff, k-point density, force
threshold, extra INCAR tags, PAW sets) and gives it a 12-character content
hash. {meth}`~reticore.protocol.Protocol.write_vasp` writes inputs with those
settings and a `protocol.json` holding the name and hash, so every result can
be traced to the exact protocol. {func}`~reticore.protocol.variant` makes a
renamed copy with changed settings for convergence or sensitivity tests.
Defaults are PBE + Dudarev U with Materials Project U values, D3(BJ), 520 eV
and 0.03 eV/A. `functional="R2SCAN"` sets r2SCAN-D3(BJ).
