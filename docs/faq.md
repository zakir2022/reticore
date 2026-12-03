# FAQ

**No sites are found in my COF.**
Check that hydrogens are present (many CIFs omit them) and that
`reticore check` reports no overlaps. Free-base pockets need their N-H
hydrogens or an empty centre; a pocket that already holds a metal is
reported as an open metal site instead.

**The same pocket is listed several times.**
Use {func}`~reticore.sites.unique_sites`, which merges equivalent sites and
keeps a multiplicity.

**The adsorbate warning says "check interlayer space".**
In AA-stacked 2D COFs the next layer is about 3.4 A away. Use a bigger
c-axis (or a single layer with vacuum) for adsorption studies.

**VASP complains about NELECT for a charged cell.**
Pass `zval` (valence electrons per element of your POTCARs) to
`write_vasp`, or set `NELECT` yourself in `incar=`.

**My cluster has a cap closer than 0.9 A to another atom.**
Grow the fragment by one shell; the cut is going through a crowded ring.

**Multiplicity is inconsistent with the electron count.**
The charge or the capping changed the electron parity. Check `charge=` and
`Fragment.n_electrons`.

**`collect` shows a job as pending although it ran.**
`run_one.sh` writes `DONE` only if the launch command exited with status 0.
Check `logs/` and the job's output file.

**Which ML potential should I use for prescreening?**
Any ASE calculator works with {func}`reticore.calc.relax`. Universal
potentials are a ranking filter only; they are unreliable for open-shell
metal centres.
