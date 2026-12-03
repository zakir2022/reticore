"""Reaction pathways as sequences of intermediate states.

Each :class:`State` records, relative to the clean site plus reactants:

* ``adsorbate``: the bound species (``None`` for the clean site),
* ``n_pe``: cumulative number of proton-electron pairs consumed
  (negative if released),
* ``gas_in`` / ``gas_out``: cumulative gas-phase species consumed / released.

The first state is the clean site with nothing consumed yet, so its free
energy is zero by construction.

This is the bookkeeping the computational hydrogen electrode needs; see
:mod:`reticore.che`.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class State:
    adsorbate: str | None
    n_pe: int
    gas_in: dict = field(default_factory=dict, hash=False, compare=False)
    gas_out: dict = field(default_factory=dict, hash=False, compare=False)

    @property
    def label(self) -> str:
        return "*" if self.adsorbate is None else f"*{self.adsorbate}"


@dataclass(frozen=True)
class Pathway:
    name: str
    states: tuple[State, ...]
    electrochemical: bool = True
    description: str = ""

    @property
    def adsorbates(self) -> list[str]:
        seen: list[str] = []
        for s in self.states:
            if s.adsorbate and s.adsorbate not in seen:
                seen.append(s.adsorbate)
        return seen


S = State

PATHWAYS: dict[str, Pathway] = {
    "HER": Pathway(
        "HER",
        (S(None, 0), S("H", 1), S(None, 2, gas_out={"H2": 1})),
        description="2(H+ + e-) -> H2 via *H (Volmer-Heyrovsky)",
    ),
    "CO2RR_CO": Pathway(
        "CO2RR_CO",
        (
            S(None, 0),
            S("COOH", 1, gas_in={"CO2": 1}),
            S("CO", 2, gas_in={"CO2": 1}, gas_out={"H2O": 1}),
            S(None, 2, gas_in={"CO2": 1}, gas_out={"H2O": 1, "CO": 1}),
        ),
        description="CO2 + 2(H+ + e-) -> CO + H2O via *COOH and *CO",
    ),
    "NO3RR_NH3": Pathway(
        "NO3RR_NH3",
        (
            S(None, 0),
            S("NO3", -1, gas_in={"HNO3": 1}),
            S("NO2", 1, gas_in={"HNO3": 1}, gas_out={"H2O": 1}),
            S("NO", 3, gas_in={"HNO3": 1}, gas_out={"H2O": 2}),
            S("NOH", 4, gas_in={"HNO3": 1}, gas_out={"H2O": 2}),
            S("N", 5, gas_in={"HNO3": 1}, gas_out={"H2O": 3}),
            S("NH", 6, gas_in={"HNO3": 1}, gas_out={"H2O": 3}),
            S("NH2", 7, gas_in={"HNO3": 1}, gas_out={"H2O": 3}),
            S("NH3", 8, gas_in={"HNO3": 1}, gas_out={"H2O": 3}),
            S(None, 8, gas_in={"HNO3": 1}, gas_out={"H2O": 3, "NH3": 1}),
        ),
        description=(
            "HNO3 + 8(H+ + e-) -> NH3 + 3H2O, N-end path via *NOH. HNO3(g) is the "
            "usual nitrate reference; apply your own solvation/reference correction."
        ),
    ),
    "CO2_cycloaddition": Pathway(
        "CO2_cycloaddition",
        (S(None, 0), S("epoxide", 0), S("CO2", 0)),
        electrochemical=False,
        description=(
            "Lewis-acid binding descriptors for epoxide + CO2 cycloaddition: "
            "epoxide and CO2 adsorption energies at the metal."
        ),
    ),
}


def register_pathway(pathway: Pathway, overwrite: bool = False) -> None:
    """Add a custom pathway so it can be looked up by name."""
    if pathway.name in PATHWAYS and not overwrite:
        raise KeyError(f"Pathway {pathway.name!r} already exists; pass overwrite=True")
    PATHWAYS[pathway.name] = pathway


def get_pathway(name: str) -> Pathway:
    if name not in PATHWAYS:
        raise KeyError(f"Unknown pathway {name!r}; choose from {sorted(PATHWAYS)}")
    return PATHWAYS[name]
