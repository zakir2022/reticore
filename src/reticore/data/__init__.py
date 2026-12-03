"""Small example structures used in the tutorials and tests."""

from __future__ import annotations

from pathlib import Path

_HERE = Path(__file__).parent


def available() -> list[str]:
    return sorted(p.stem for p in _HERE.glob("*.cif"))


def example_path(name: str) -> Path:
    """Path to a bundled example structure, e.g. ``example_path("porphine")``."""
    p = _HERE / f"{name}.cif"
    if not p.exists():
        raise KeyError(f"No example {name!r}; choose from {available()}")
    return p
