"""One registry of ML interatomic potentials for every tool.

:func:`get_calculator` turns a short name into an ASE calculator, so the tools
built on reticore no longer each keep their own copy.
None of the model packages is a hard dependency: install the one you use.

==================  ======================  ================  ==========================
Name                Package                 Licence           Notes
==================  ======================  ================  ==========================
``mace-mp``         ``mace-torch``          MIT               MACE-MP-0 medium + D3
``mace:<path>``     ``mace-torch``          (your model)      any MACE model file, e.g.
                                                              one fine-tuned here
``orb``             ``orb-models``          Apache-2.0        Orb v3 (conservative)
``mattersim``       ``mattersim``           MIT               MatterSim v1 5M
``sevennet``        ``sevenn``              GPL-3.0           SevenNet-0
``uma``             ``fairchem-core``       FAIR Chemistry    gated weights; optional
``emt``             (ASE)                   LGPL              tests only
==================  ======================  ================  ==========================

ML potentials rank and pre-relax; they do not replace DFT. They are known to be
unreliable for open-shell metal centres and spin states, so keep a DFT check on
anything reported.
"""

from __future__ import annotations

import importlib.util
from collections.abc import Callable
from dataclasses import dataclass


@dataclass(frozen=True)
class Potential:
    """A registered model: how to build it and what it needs."""

    name: str
    package: str | None
    module: str | None
    licence: str
    loader: Callable
    description: str = ""

    def installed(self) -> bool:
        return self.module is None or importlib.util.find_spec(self.module) is not None


def _dev(device: str | None) -> dict:
    return {} if device is None else {"device": device}


def _torch_device(device: str | None) -> str:
    if device is not None:
        return device
    try:
        import torch

        return "cuda" if torch.cuda.is_available() else "cpu"
    except ImportError:
        return "cpu"


def _mace_mp(device: str | None = None, **kw):
    from mace.calculators import mace_mp

    return mace_mp(**({"model": "medium", "dispersion": True} | _dev(device) | kw))


def _mace_file(path: str, device: str | None = None, **kw):
    from mace.calculators import MACECalculator

    return MACECalculator(model_paths=path, device=_torch_device(device), **kw)


def _orb(device: str | None = None, **kw):
    device = _torch_device(device)
    from orb_models.forcefield import pretrained
    from orb_models.forcefield.calculator import ORBCalculator

    loader = getattr(pretrained, kw.pop("model", "orb_v3_conservative_inf_omat"))
    return ORBCalculator(loader(device=device), device=device, **kw)


def _mattersim(device: str | None = None, **kw):
    device = _torch_device(device)
    from mattersim.forcefield import MatterSimCalculator

    return MatterSimCalculator(**({"load_path": "MatterSim-v1.0.0-5M.pth", "device": device} | kw))


def _sevennet(device: str | None = None, **kw):
    device = _torch_device(device)
    from sevenn.calculator import SevenNetCalculator

    return SevenNetCalculator(**({"model": "7net-0", "device": device} | kw))


def _uma(device: str | None = None, **kw):
    device = _torch_device(device)
    from fairchem.core import FAIRChemCalculator, pretrained_mlip

    unit = pretrained_mlip.get_predict_unit(kw.pop("model", "uma-s-1"), device=device)
    return FAIRChemCalculator(unit, task_name=kw.pop("task_name", "omat"), **kw)


def _emt(device: str | None = None, **kw):
    from ase.calculators.emt import EMT

    return EMT(**kw)


REGISTRY: dict[str, Potential] = {}


def register(
    name: str,
    loader: Callable,
    package: str | None = None,
    module: str | None = None,
    licence: str = "",
    description: str = "",
    aliases: tuple[str, ...] = (),
) -> Potential:
    """Add a model to the registry. ``loader(device=None, **kwargs)`` returns an ASE calculator."""
    pot = Potential(name, package, module, licence, loader, description)
    for key in (name, *aliases):
        REGISTRY[key.lower()] = pot
    return pot


register(
    "mace-mp",
    _mace_mp,
    "mace-torch",
    "mace",
    "MIT",
    "MACE-MP-0 medium with D3 dispersion",
    aliases=("mace", "mace_mp"),
)
register("orb", _orb, "orb-models", "orb_models", "Apache-2.0", "Orb v3 conservative (OMat)")
register("mattersim", _mattersim, "mattersim", "mattersim", "MIT", "MatterSim v1 5M")
register("sevennet", _sevennet, "sevenn", "sevenn", "GPL-3.0", "SevenNet-0", aliases=("7net",))
register(
    "uma",
    _uma,
    "fairchem-core",
    "fairchem",
    "FAIR Chemistry licence (gated)",
    "UMA small, OMat task",
)
register("emt", _emt, None, None, "LGPL (ASE)", "effective medium theory, tests only")


def get_calculator(name: str, device: str | None = None, **kwargs):
    """ASE calculator for a registered model name, or ``mace:<path>`` for a MACE model file.

    ``device`` is ``"cpu"``, ``"cuda"`` or ``None`` (GPU if one is visible).
    Other keyword arguments go to the model's own calculator (for example
    ``model="small"`` or ``dispersion=False`` for MACE-MP).

    >>> get_calculator("emt").__class__.__name__
    'EMT'
    """
    if name.lower().startswith("mace:"):
        return _mace_file(name.split(":", 1)[1], device=device, **kwargs)
    pot = REGISTRY.get(name.lower())
    if pot is None:
        known = ", ".join(sorted({p.name for p in REGISTRY.values()}))
        raise ValueError(
            f"Unknown potential {name!r}. Known: {known}, or mace:<model file>; "
            "or pass any ASE calculator object directly."
        )
    if not pot.installed():
        raise ImportError(
            f"{pot.name} needs the {pot.package!r} package: pip install {pot.package}"
        )
    return pot.loader(device=device, **kwargs)


def available() -> dict[str, bool]:
    """Registered model names and whether their package is installed."""
    return {p.name: p.installed() for p in {id(p): p for p in REGISTRY.values()}.values()}
