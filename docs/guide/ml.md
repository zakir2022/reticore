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
