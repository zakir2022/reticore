"""Computational hydrogen electrode (CHE) analysis.

Free energies follow Norskov et al., J. Phys. Chem. B 108, 17886 (2004):
the chemical potential of a proton-electron pair is
``mu(H+ + e-) = 0.5 G(H2) - eU - kT ln(10) pH``.

Inputs are free energies (or electronic energies plus your own
corrections) for the clean metal site, each adsorbed state and the gas
references. All values in eV.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np

from .reactions import Pathway, get_pathway

KT_LN10_298 = 0.0591  # eV, kT ln(10) at 298.15 K
CM_TO_EV = 1.239841984e-4

#: Widely used constant ZPE - TS correction for ``*H`` on metals
#: (Norskov et al., J. Electrochem. Soc. 152, J23 (2005)). Opt-in only:
#: for molecular metal sites, compute your own with :func:`harmonic_correction`.
NORSKOV_H_CORRECTION = 0.24


@dataclass
class StepResult:
    initial: str
    final: str
    delta_g: float
    n_pe: int

    @property
    def per_electron(self) -> float | None:
        return self.delta_g / self.n_pe if self.n_pe > 0 else None


def _key(adsorbate: str | None) -> str:
    return "*" if adsorbate is None else f"*{adsorbate}"


def free_energy_diagram(
    pathway: Pathway | str,
    energies: Mapping[str, float],
    gas: Mapping[str, float],
    U: float = 0.0,
    pH: float = 0.0,
    corrections: Mapping[str, float] | None = None,
) -> list[tuple[str, float]]:
    """Relative free energy of every state in ``pathway``.

    ``energies`` maps ``"*"`` and ``"*<adsorbate>"`` to total energies of the
    site models; ``gas`` maps species (``"H2"``, ``"H2O"``, ``"CO2"`` ...) to
    their free energies; ``corrections`` maps the same state keys to
    ZPE - TS (+ solvation) terms that are added to ``energies``.
    """
    pw = get_pathway(pathway) if isinstance(pathway, str) else pathway
    corr = dict(corrections or {})
    mu_pe = 0.5 * gas["H2"] - U - KT_LN10_298 * pH
    g0 = energies["*"] + corr.get("*", 0.0)
    out = []
    for s in pw.states:
        k = _key(s.adsorbate)
        if k not in energies:
            raise KeyError(f"Missing energy for {k}")
        g = energies[k] + corr.get(k, 0.0) - g0
        g += sum(gas[sp] * c for sp, c in s.gas_out.items())
        g -= sum(gas[sp] * c for sp, c in s.gas_in.items())
        g -= s.n_pe * mu_pe
        out.append((s.label, float(g)))
    return out


def steps(pathway: Pathway | str, diagram: Sequence[tuple[str, float]]) -> list[StepResult]:
    pw = get_pathway(pathway) if isinstance(pathway, str) else pathway
    res = []
    for (a, ga), (b, gb), sa, sb in zip(
        diagram, diagram[1:], pw.states, pw.states[1:], strict=False
    ):
        res.append(StepResult(a, b, gb - ga, sb.n_pe - sa.n_pe))
    return res


def limiting_potential(
    pathway: Pathway | str,
    energies: Mapping[str, float],
    gas: Mapping[str, float],
    pH: float = 0.0,
    corrections: Mapping[str, float] | None = None,
) -> dict:
    """Limiting potential U_L (V vs RHE at pH 0, or vs SHE with ``pH``).

    U_L = -max(dG_i / n_i) over proton-coupled steps at U = 0. Multi-electron
    steps are averaged per electron. Purely chemical steps (n = 0) do not
    depend on U; the largest one is reported separately because it can still
    limit the rate.
    """
    diag = free_energy_diagram(pathway, energies, gas, U=0.0, pH=pH, corrections=corrections)
    st = steps(pathway, diag)
    echem = [s for s in st if s.n_pe > 0]
    chem = [s for s in st if s.n_pe <= 0]
    pds = max(echem, key=lambda s: s.per_electron)
    return {
        "U_L": -pds.per_electron,
        "potential_determining_step": f"{pds.initial} -> {pds.final}",
        "max_chemical_step": max((s.delta_g for s in chem), default=None),
        "diagram": diag,
    }


def adsorption_energies(
    pathway: Pathway | str,
    energies: Mapping[str, float],
    gas: Mapping[str, float],
) -> dict[str, float]:
    """E(*X) - E(*) - E(X) for every adsorbate in a (non-electrochemical) pathway."""
    pw = get_pathway(pathway) if isinstance(pathway, str) else pathway
    return {f"*{a}": float(energies[f"*{a}"] - energies["*"] - gas[a]) for a in pw.adsorbates}


def hydrogen_binding_free_energy(
    e_h: float, e_clean: float, g_h2: float, correction: float = NORSKOV_H_CORRECTION
) -> float:
    """dG_H* = E(*H) - E(*) - 0.5 E(H2) + correction. The HER descriptor (ideal ~0)."""
    return e_h - e_clean - 0.5 * g_h2 + correction


def harmonic_correction(
    frequencies_cm: Sequence[float], temperature: float = 298.15, floor_cm: float = 50.0
) -> float:
    """ZPE - TS (eV) from adsorbate vibrational frequencies in cm^-1.

    Imaginary or soft modes below ``floor_cm`` are raised to ``floor_cm``,
    a common convention that stops them dominating the entropy.
    """
    from ase.thermochemistry import HarmonicThermo

    f = np.abs(np.asarray(frequencies_cm, float))
    f = np.maximum(f, floor_cm)
    thermo = HarmonicThermo(vib_energies=f * CM_TO_EV, potentialenergy=0.0)
    return float(thermo.get_helmholtz_energy(temperature, verbose=False))


def plot_diagram(diagram: Sequence[tuple[str, float]], ax=None, label: str | None = None, **kw):
    """Draw a step-style free-energy diagram with matplotlib."""
    import matplotlib.pyplot as plt

    if ax is None:
        _, ax = plt.subplots(figsize=(1.0 + 0.9 * len(diagram), 3.5))
    for i, (_, g) in enumerate(diagram):
        ax.hlines(g, i - 0.35, i + 0.35, lw=2.5, label=label if i == 0 else None, **kw)
        if i:
            ax.plot([i - 0.65, i - 0.35], [diagram[i - 1][1], g], ls=":", lw=1, **kw)
    ax.set_xticks(range(len(diagram)))
    ax.set_xticklabels([lab for lab, _ in diagram], rotation=30, ha="right")
    ax.set_ylabel("Free energy (eV)")
    ax.axhline(0, color="0.8", lw=0.8, zorder=0)
    return ax


def overpotential(U_L: float, U_eq: float, reduction: bool = True) -> float:
    """Thermodynamic overpotential from a limiting potential.

    For reductions eta = U_eq - U_L; for oxidations eta = U_L - U_eq. Both
    potentials on the same scale (e.g. V vs RHE).
    """
    return (U_eq - U_L) if reduction else (U_L - U_eq)


def ideal_gas_correction(
    frequencies_cm: Sequence[float],
    atoms,
    geometry: str,
    symmetrynumber: int,
    spin: float = 0.0,
    temperature: float = 298.15,
    pressure: float = 101325.0,
) -> float:
    """ZPE + integral(Cp dT) - TS (eV) for a gas molecule, via ASE ``IdealGasThermo``.

    ``geometry`` is ``"monatomic"``, ``"linear"`` or ``"nonlinear"``. Use the
    real vibrational modes only (3N-5 or 3N-6). ``pressure`` is in Pa; the
    usual CHE choices are 101325 Pa for H2 and CO2 and 3534 Pa (0.035 bar) for
    H2O, the vapour pressure at 298 K.
    """
    from ase.thermochemistry import IdealGasThermo

    f = np.abs(np.asarray(frequencies_cm, float)) * CM_TO_EV
    thermo = IdealGasThermo(
        vib_energies=f,
        potentialenergy=0.0,
        atoms=atoms,
        geometry=geometry,
        symmetrynumber=symmetrynumber,
        spin=spin,
    )
    return float(thermo.get_gibbs_energy(temperature, pressure, verbose=False))
