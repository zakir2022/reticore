# Machine learning

`reticore.ml` holds the machine-learning pieces that every tool shares.

## ML potentials

```python
from reticore.ml import available, get_calculator

print(available())            # {'mace-mp': True, 'orb': False, ...}
calc = get_calculator("mace-mp")                 # MACE-MP-0 medium + D3
calc = get_calculator("mace:models/cof_ft.model") # a fine-tuned MACE model
calc = get_calculator("orb", device="cuda")
```

| Name | Install | Licence |
| --- | --- | --- |
| `mace-mp`, `mace:<file>` | `pip install "reticore[mace]"` | MIT |
| `orb` | `pip install "reticore[orb]"` | Apache-2.0 |
| `mattersim` | `pip install "reticore[mattersim]"` | MIT |
| `sevennet` | `pip install "reticore[sevennet]"` | GPL-3.0 |
| `uma` | `pip install "reticore[uma]"` (gated weights on Hugging Face) | FAIR Chemistry licence |
| `emt` | built into ASE | tests only |

Add your own model with `reticore.ml.register(name, loader)`, where
`loader(device=None, **kwargs)` returns an ASE calculator.

ML potentials rank candidates and pre-relax structures. They are not reliable
for open-shell metal centres and spin states, so every reported number still
comes from DFT.

## Training sets from your own runs

Each ionic step of a relaxation has an energy and forces, so the
optimisations you already ran are training data for fine-tuning:

```bash
reticore ml-dataset calculations/*/opt.log dft/*/OUTCAR -o ml_dataset \
    --every 2 --hold-out metal=Mn
```

```python
from reticore.ml import collect, write_dataset

frames = collect(paths, every=2, info={"config_type": "cluster"})
write_dataset(frames, "ml_dataset", valid=0.1, test=0.1, hold_out={"metal": ["Mn"]})
```

- Supported: GAMESS-US `RUNTYP=OPTIMIZE` and `GRADIENT` logs, VASP `OUTCAR`
  and `vasprun.xml`, Quantum ESPRESSO `pw.out`, and extended XYZ.
- Labels are stored as `REF_energy` (eV) and `REF_forces` (eV/Å), so MACE
  fine-tuning reads them with `--energy_key=REF_energy --forces_key=REF_forces`.
- Every frame carries `source`, `step`, `code`, `metal`, and for GAMESS
  `charge` and `spin_multiplicity`.
- Splits never put steps of the same run in two sets; `hold_out` moves a whole
  metal (or any `info` key) into the test set to measure transfer.
- `manifest.json` lists counts, elements, metals, source files and SHA-256
  hashes of each set.

Molecular (cluster) and periodic data have different energy references.
Fine-tune on one kind at a time, or give them different `config_type` values
and per-head reference energies.

## Fine-tuning on the server

```python
from reticore.ml.finetune import FinetuneConfig, write_finetune_bundle

write_finetune_bundle("ml_dataset", "ft_bundle", FinetuneConfig(device="cuda"),
                      seeds=(0, 1, 2), scheduler="~/.config/reticore/server.toml")
```

Copy `ft_bundle` to the server and run `sbatch submit.sh`. Each seed trains
one model with `python -m mace.cli.run_train`; by default it is multihead
replay fine-tuning of MACE-MP-0 medium, which keeps a replay sample of the
original training data so the model does not forget general chemistry. Set
`E0s` to your own isolated-atom energies when your functional or reference
differs from the foundation model's (always for molecular cluster data).
`extra={...}` passes any other `run_train` option. Back home:

```python
from reticore.ml.finetune import evaluate, find_models
from reticore.ml.uncertainty import committee_from_files
from ase.io import read

calc = committee_from_files(find_models("ft_bundle"))
evaluate(calc, read("ml_dataset/test.extxyz", ":"))   # errors + spread calibration
```

## Uncertainty

A committee of 3 to 5 fine-tuned models (different seeds) tells you when a
structure is outside what the models learned:

```python
from reticore.ml import Committee, flag_uncertain
from reticore.ml.uncertainty import committee_from_files

calc = committee_from_files(["ft_s0.model", "ft_s1.model", "ft_s2.model"])
atoms.calc = calc
atoms.get_potential_energy()
calc.results["energy_std"], calc.results["max_force_std"]
send_to_dft = flag_uncertain(structures, calc, max_force_std=0.1)
```

`calibrate(y_true, y_pred, y_std)` checks a spread against real errors on a
test set: it returns the factor that makes the spread a calibrated standard
deviation, the coverage at one and two sigma, and how well the spread ranks
the bad predictions.

## Property models

```python
from reticore.ml.tabular import EnsembleRegressor, GPRegressor, conformal_scale

model = GPRegressor(target="dG_COOH").fit(X_train, y_train)   # tens to hundreds of points
model = EnsembleRegressor(target="band_gap").fit(X, y)          # thousands of points
mean, std = model.predict(X_new)
cv = model.cross_validate(X, y, groups=framework_ids)            # metrics + calibration
q = conformal_scale(model, X_cal, y_cal, coverage=0.9)          # mean ± q*std covers 90 %
```

For a correction to a cheap method (Δ-learning), fit on the difference, for
example TD-DFT minus sTDA excitation energies, and add the prediction back.

## Choosing the next DFT runs

```python
from reticore.ml import select

pick = select(mean, std, n=20, strategy="ei", goal="min",
              X=features, X_train=features_done, cost=core_hours, budget=5000)
pick.indices   # candidates to bundle and run next
```

Strategies: `uncertainty` (improve the model), `ucb` and `ei` (find the best
candidates while learning), `greedy` (final check of the best predictions).
With features, each batch is spread out so it does not spend the budget on
near duplicates.
