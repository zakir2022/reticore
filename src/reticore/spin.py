"""Spin-state enumeration for transition-metal centres.

Spin states are the most common silent error in single-site DFT. reticore
lists every plausible number of unpaired d electrons for a metal in a given
oxidation state so each one can be computed explicitly (e.g. with VASP
``NUPDOWN`` or CP2K ``MULTIPLICITY``) instead of trusting whatever state the
SCF happens to converge to.
"""

from __future__ import annotations

from .elements import D_BLOCK_GROUP as _GROUP


def d_electron_count(element: str, oxidation_state: int) -> int:
    """Formal d-electron count, e.g. Co(II) -> 7."""
    if element not in _GROUP:
        raise ValueError(f"{element} is not a d-block metal known to reticore")
    n = _GROUP[element] - oxidation_state
    if not 0 <= n <= 10:
        raise ValueError(f"{element}({oxidation_state}) gives an impossible d count ({n})")
    return n


def unpaired_electron_options(element: str, oxidation_state: int) -> list[int]:
    """All plausible numbers of unpaired d electrons, high spin first.

    >>> unpaired_electron_options("Co", 2)
    [3, 1]
    >>> unpaired_electron_options("Fe", 2)
    [4, 2, 0]
    """
    n = d_electron_count(element, oxidation_state)
    high = n if n <= 5 else 10 - n
    return list(range(high, n % 2 - 1, -2))


def multiplicities(element: str, oxidation_state: int) -> list[int]:
    """Spin multiplicities 2S+1, high spin first."""
    return [u + 1 for u in unpaired_electron_options(element, oxidation_state)]


def electron_parity(numbers, charge: int = 0) -> int:
    """0 if the total electron count is even, 1 if odd."""
    return (int(sum(numbers)) - charge) % 2


def state_unpaired_options(
    element: str, oxidation_state: int, numbers, charge: int = 0
) -> list[int]:
    """Spin options for a whole model (metal site plus any adsorbate).

    Radical adsorbates (``*H``, ``*COOH``, ``*NO2`` ...) change the electron count by one,
    so the metal-only options are shifted by +/-1 to match the parity of the
    model's total electron count. Returned high spin first.
    """
    base = unpaired_electron_options(element, oxidation_state)
    parity = electron_parity(numbers, charge)
    opts = {u + d for u in base for d in (-1, 0, 1) if u + d >= 0 and (u + d) % 2 == parity}
    return sorted(opts, reverse=True)
