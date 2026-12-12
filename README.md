# Fin Ray grasp prediction

## Current sphere model

The contact GNN advances both deformable fingers and the rigid sphere in 10 ms steps. It predicts a local displacement correction at each candidate finger contact, then solves finger and floor contact impulses together. Sustained supported grasps use the matching seed's projected force prediction. The release includes inference code and paired checkpoints for seeds 11, 23 and 47.

See the [replay instructions and validation results](docs/CONTACT_ROLLOUT.md). The three seeds reproduced the first weak contact and release in the reported validation case and predicted the subsequent recontact 150–190 ms early.

## Mesh decoder

The model predicts finger contact forces and deformed finger surfaces during a rigid-object grasp. Spheres and hollow cups use the same triangle-mesh contact decoder during training and inference. Each finger load combines a geometric contact estimate with a learned residual. When both fingers support a lifted object and the closing-axis equilibrium solve succeeds, the decoder projects the loads onto the supported force and moment balance constraints. A second-order expansion around each finger's gravity-sag configuration maps those loads to surface displacements. Training uses the PGR position loss. SOFA contact forces are evaluation labels.

## Published sphere checkpoints

The three released checkpoints and the metrics below come from the analytic-sphere decoder. Each seed used 42,000 updates on 14 training conditions and was evaluated on eight validation conditions, with 650 queries per condition. Replaying these weights on the current mesh decoder is a new evaluation. The [original code and results](https://github.com/naranaranara/Finray/tree/188e5592fc0da7fad93917379472f60ff56bcc1b) remain available for reproduction.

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

For a sphere-mesh training run, supply the seed's step-zero initialization and a new output directory. The [input guide](docs/FINRAY_SOFA_DATA.md) also gives the cup training and replay commands.

```sh
python model/run.py train --seed 11 --init-dir data/initial/seed_11 --surface-dir data/tables --quadratic-dir data/tables/quadratic --output training/seed_11
```
