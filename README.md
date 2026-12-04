# Fin Ray grasp prediction

The model predicts both finger contact forces and deformed finger surfaces during a rigid-sphere grasp. It forms a load from the geometric contact estimate and the network's learned residual. When both fingers contact a lifted sphere and the Z equilibrium solver returns a usable solution, the decoder projects the loads onto the supported force and moment balance constraints. A second-order expansion around each finger's gravity-sag configuration maps those loads to surface displacements. The same decoder runs during training and inference. Training uses the PGR position loss. SOFA contact forces are used for validation.

## Validation

Each seed used 42,000 updates on 14 training conditions. Each checkpoint was evaluated on the same eight validation conditions, with 650 queries per condition.

| Seed | Grip error | Force vector error (mN) | Y force MAE (mN) | Near-contact node MAE (µm) | False force (mN) | Grasp outcomes |
|---|---:|---:|---:|---:|---:|---:|
| [11](results/seed_11.json) | 2.52% | 0.464 | 0.018 | 37.55 | 2.84 | 8/8 |
| [23](results/seed_23.json) | 4.65% | 0.635 | 0.016 | 56.18 | 0.00 | 8/8 |
| [47](results/seed_47.json) | 3.71% | 0.595 | 0.019 | 51.70 | 1.49 | 8/8 |

## Run the model

The three [final checkpoints](checkpoints) include SHA-256 seals. The [input guide](docs/FINRAY_SOFA_DATA.md) lists the separately supplied SOFA dataset, mechanics tables and matched initialization needed for training. [Model code](model) contains the decoder and entry points. [src/pgr](src/pgr) supplies the graph network, data adapter and loss.

From the repository root, use a CUDA-enabled PyTorch environment. Training and replay were tested with Python 3.10, PyTorch 2.1 and PyTorch Geometric 2.2. Replace the example paths with your input directories. Select the GPU with `CUDA_VISIBLE_DEVICES`.

```sh
python -m pip install -e .
python model/run.py replay --seed 11 --surface-dir data/tables --quadratic-dir data/tables/quadratic --output predictions/seed_11
python model/score.py predictions/seed_11/validation/update_042000 --checkpoint checkpoints/seed_11/update_042000.pt --output scores_11.json
```

For a matched training run, supply the seed's step-zero initialization. Use a new output directory.

```sh
python model/run.py train --seed 11 --init-dir data/initial/seed_11 --surface-dir data/tables --quadratic-dir data/tables/quadratic --output training/seed_11
```
