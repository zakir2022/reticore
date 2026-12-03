# Tutorial 3: bundle jobs for a cluster and collect the results

```python
from reticore import find_sites, place_metal, read_structure
from reticore.data import example_path
from reticore.jobs import SchedulerConfig, bundle, make_job
from reticore.spin import unpaired_electron_options

atoms = read_structure(example_path("porphine"))
site = find_sites(atoms)[0]

jobs = []
for metal in ["Mn", "Fe", "Co", "Ni", "Cu"]:
    m = place_metal(atoms, site, metal)
    for u in unpaired_electron_options(metal, 2):
        jobs.append(make_job("bundle", f"{metal}_S{u}", m.atoms, "vasp",
                             metadata={"metal": metal, "unpaired": u},
                             metal_index=m.metal_index, unpaired=u))

cfg = SchedulerConfig(kind="slurm",
                      header=["#SBATCH -p normal", "#SBATCH -N 1", "#SBATCH -t 24:00:00"],
                      setup=["module load vasp"], max_parallel=10)
bundle(jobs, "bundle", scheduler=cfg, name="mn-cu-porphine", archive=True)
```

On the cluster:

```bash
tar xzf bundle.tar.gz && cd bundle
# add POTCARs to each job directory (or a line in setup= that does it)
sbatch submit.sh
```

Back on your machine:

```bash
reticore collect bundle
```

`bundle/results.csv` has one row per job with status, energy, convergence,
magnetisation and the `meta.metal` / `meta.unpaired` columns, ready for
pandas. Comparing energies across `meta.unpaired` for each metal gives the
ground spin state.
