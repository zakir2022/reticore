# 2D interfaces (coincidence lattices)

{mod}`reticore.interface` finds commensurate supercells of a soft,
large-cell layer (a COF or 2D MOF) on a stiff, small-cell layer (an MXene,
graphene, ...) and splits the remaining mismatch between them.

```python
import numpy as np
from reticore.interface import find_matches, pareto_front, STIFFNESS_2D

hexcell = lambda a: np.array([[a, 0.0], [-a / 2, a * np.sqrt(3) / 2]])
mxene, cof = hexcell(3.05), hexcell(22.5)

matches = find_matches(mxene, cof, n_atoms_bottom=7, n_atoms_top=108,
                       max_strain=0.02, max_top_det=4, sort="balanced",
                       stiffness_bottom=STIFFNESS_2D["mxene"], stiffness_top=STIFFNESS_2D["cof"])
for m in pareto_front(matches)[:5]:
    print(m.summary())
```

How it works:

1. The top layer is rotated through the angles allowed by its symmetry.
2. Every top supercell up to index `max_top_det` is enumerated through its
   Hermite normal form; the nearest bottom supercell is found by rounding.
3. The two cells are merged by force balance,
   `(Y_b S_b + Y_t S_t) / (Y_b + Y_t)` ({func}`~reticore.interface.split_strain`),
   so the soft framework takes most of the strain.
4. Strain is reported as the Green-Lagrange tensor of each layer, which does
   not depend on rigid rotation; cells are Gauss-reduced and right-handed.

`STIFFNESS_2D` holds order-of-magnitude 2D moduli (N/m). Replace them with
your own values, for example from an ML-potential strain scan, when the
split matters.
