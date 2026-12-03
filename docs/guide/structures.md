# Structures, validation and provenance

## Reading

{func}`reticore.io.read_structure` reads any format ASE knows (CIF, POSCAR,
XYZ, extxyz, ...). It records `atoms.info["source"]` and
`atoms.info["sha256"]` and, unless `check=False`, warns about anything
{func}`~reticore.io.validate` finds.

## Validation

{func}`~reticore.io.validate` returns a {class}`~reticore.io.ValidationReport`:

| Check | Severity | Typical cause |
| --- | --- | --- |
| atoms closer than 0.6 A | error | disorder, symmetry-expanded duplicates |
| zero-volume periodic cell | error | broken CIF |
| isolated atoms | warning | solvent, counter-ions, disorder leftovers |
| hydrogen bonded to more than one atom | warning | partial occupancy |
| non-periodic structure | warning | cluster model given where a framework was expected |

`report.ok` is false only for errors. Use `reticore check *.cif` to screen a
folder from the shell.

Optional deeper checks run when the extra packages are installed:
{func}`~reticore.io.guess_oxidation_states` (pymatgen bond valence) and
{func}`~reticore.io.mofchecker_report` (MOFChecker).

## Provenance

{func}`~reticore.io.provenance` builds a JSON record with software versions,
time (UTC), platform, the source structure and its hash, and any parameters
you pass. {func}`reticore.jobs.make_job` writes one into every job directory,
so any number in a paper can be traced back to its inputs.

## Bond graphs

{mod}`reticore.graph` builds periodic bond graphs with image offsets.
{func}`~reticore.graph.unwrapped_shells` walks bonds across cell boundaries,
{func}`~reticore.graph.connected_components` lists molecules or framework
pieces, and {func}`~reticore.graph.dimensionality` labels the bonded
dimensionality (0D-3D).
