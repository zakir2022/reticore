"""reticore: shared core for reticular-framework catalysis tools.

Modules
-------
io          structure reading, validation and provenance
geometry    minimum-image helpers
graph       periodic bond graphs, components, dimensionality
sites       metal anchoring site detection (N4 pockets, chelates, open metal sites)
metalate    placing metals into sites
adsorbates  reaction-intermediate templates and placement
spin        spin-state enumeration for d-block centres
reactions   reaction pathways (HER, CO2RR, NO3RR, cycloaddition)
che         computational hydrogen electrode free energies
calc        VASP / QE / CP2K inputs, output parsers, ML-potential relaxations
cluster     carving capped fragments from periodic cells
molcalc     ORCA / Gaussian / GAMESS inputs and outputs, broadened spectra
jobs        bundling jobs for a cluster and collecting results
protocol    frozen, hashable DFT protocols (functional, U, dispersion, cutoffs)
interface   coincidence-lattice search and strain split for 2D heterostructures
symmetry    spglib atom permutations and orbit reduction of candidate sets
"""

__version__ = "0.4.0.dev0"

from .adsorbates import add_adsorbate
from .che import free_energy_diagram, limiting_potential
from .cluster import Fragment, carve, grow
from .io import provenance, read_structure, validate, write_structure
from .metalate import place_metal
from .reactions import PATHWAYS, get_pathway
from .sites import Site, find_sites, unique_sites
from .spin import unpaired_electron_options

__all__ = [
    "PATHWAYS",
    "Fragment",
    "Site",
    "__version__",
    "add_adsorbate",
    "carve",
    "find_sites",
    "free_energy_diagram",
    "get_pathway",
    "grow",
    "limiting_potential",
    "place_metal",
    "provenance",
    "read_structure",
    "unique_sites",
    "unpaired_electron_options",
    "validate",
    "write_structure",
]
