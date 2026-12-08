# Tutorial 4: free-energy diagrams and limiting potentials

```python
from reticore.che import (free_energy_diagram, harmonic_correction,
                          limiting_potential, plot_diagram)

# total energies from your DFT runs (eV); placeholders here
energies = {"*": -100.00, "*COOH": -126.10, "*CO": -115.50}
gas = {"H2": -6.77, "H2O": -14.22, "CO2": -22.96, "CO": -14.43}

# ZPE - TS for adsorbates from their vibrational frequencies (cm-1)
corr = {
    "*COOH": harmonic_correction([3600, 1650, 1250, 1050, 650, 550, 420, 300, 150]),
    "*CO": harmonic_correction([2000, 450, 350, 300, 150, 120]),
}

r = limiting_potential("CO2RR_CO", energies, gas, corrections=corr)
print(f"U_L = {r['U_L']:.2f} V, PDS: {r['potential_determining_step']}")   # U_L = -0.81 V, PDS: * -> *COOH

ax = plot_diagram(free_energy_diagram("CO2RR_CO", energies, gas, U=0.0, corrections=corr),
                  label="U = 0 V")
plot_diagram(free_energy_diagram("CO2RR_CO", energies, gas, U=r["U_L"], corrections=corr),
             ax=ax, label="U = U_L", color="C1")
ax.legend()
ax.figure.savefig("co2rr.png", dpi=200, bbox_inches="tight")
```

The saved `co2rr.png`:

![CO2-to-CO free-energy diagram at 0 V and at the limiting potential](../figures/co2rr.png)

Gas-phase molecules need ZPE + Cp dT - TS from
{func}`~reticore.che.ideal_gas_correction`, with 0.035 bar for H2O.
