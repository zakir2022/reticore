# Bundling jobs for a cluster

A bundle is a plain directory you can tar, copy and submit anywhere:

```
bundle/
  manifest.json     jobs, scheduler settings, provenance
  jobs.txt          one "directory<TAB>code" line per job
  run_one.sh        runs job N; skips it if DONE exists; writes DONE or FAILED
  submit.sh         SLURM or PBS array (or a local loop)
  logs/
  <job>/            inputs + structure.xyz + provenance.json
```

## Server settings

Keep the site-specific part in a TOML file and reuse it for every bundle:

```toml
kind = "slurm"                     # or "pbs" or "local"
header = ["#SBATCH -p normal", "#SBATCH -N 1", "#SBATCH --ntasks-per-node=64",
          "#SBATCH -t 48:00:00"]
setup = ["module purge", "module load vasp/6.4.2"]
max_parallel = 20                  # array throttle

[commands]
vasp = "mpirun vasp_std > vasp.out 2>&1"
cp2k = "srun cp2k.psmp -i cp2k.inp -o cp2k.out"
```

```python
from reticore.jobs import bundle
bundle(jobs, "bundle", scheduler="~/server.toml", archive=True)
```

Re-submitting a bundle is safe: finished jobs are skipped.

## Collecting

`reticore collect bundle` (or {func}`reticore.jobs.collect`) parses every
job and writes `results.json` and `results.csv` with status, energy,
convergence, magnetisation or excited-state count, and the job metadata.
