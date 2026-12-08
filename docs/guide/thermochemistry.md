# Thermochemistry (computational hydrogen electrode)

{mod}`reticore.che` follows Norskov et al., *J. Phys. Chem. B* 108, 17886
(2004): the proton-electron pair has chemical potential
$\mu(\mathrm{H^+} + e^-) = \tfrac12 G(\mathrm{H_2}) - eU - k_BT\ln 10\,\mathrm{pH}$.

![A CO2RR free-energy diagram drawn with plot_diagram](../figures/co2rr.png)

*A CO2-to-CO diagram at 0 V and at the limiting potential, from
[Tutorial 4](../tutorials/04-free-energy-diagram.md).*

## Pathways

A {class}`~reticore.reactions.Pathway` is a list of states with cumulative
proton-electron pairs and gas species. Built in: `HER`, `CO2RR_CO`,
`NO3RR_NH3` (N-end via *NOH) and `CO2_cycloaddition` (non-electrochemical
binding descriptors). Add your own with
{func}`~reticore.reactions.register_pathway`.

## Functions

| Function | Returns |
| --- | --- |
| {func}`~reticore.che.free_energy_diagram` | relative G of every state at potential U and pH |
| {func}`~reticore.che.limiting_potential` | U_L, the potential-determining step, the largest chemical step |
| {func}`~reticore.che.overpotential` | eta from U_L and U_eq |
| {func}`~reticore.che.hydrogen_binding_free_energy` | the HER descriptor dG_H* |
| {func}`~reticore.che.adsorption_energies` | binding energies for non-electrochemical pathways |
| {func}`~reticore.che.harmonic_correction` | ZPE - TS for adsorbates from frequencies (soft modes raised to 50 cm-1) |
| {func}`~reticore.che.ideal_gas_correction` | ZPE + Cp dT - TS for gas molecules |
| {func}`~reticore.che.plot_diagram` | a step diagram with matplotlib |

The constant 0.24 eV correction for *H on metals is available as
`NORSKOV_H_CORRECTION` but is opt-in: for molecular metal sites compute
your own from frequencies.
