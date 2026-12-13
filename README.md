# Fin Ray grasp prediction

## One-shot sphere model

The default one-shot replay of the three released 42k sphere checkpoints suppresses the learned XYZ force correction on each finger whenever its geometric load is exactly zero. The rule is evaluated after the static closing-axis balance. The resulting loads drive both the wrench projection and the quadratic finger-shape decoder. Each frame uses the initial state and its own query. The original weights were trained on positions.

The default replay also uses the bundled unloaded finger-surface history for the first second. On eight validation conditions at 10 ms, this reduced the mean first-second surface error from 842.38 to 0.163 µm with zero predicted contact force. Across seeds the full-trajectory surface error was 17.26 µm, full-trajectory force-vector error was 1.344 mN and loaded hold force-vector error was 0.565 mN. The largest missed contact was 8.65 mN. The [force ablation with static sag](docs/ONE_SHOT_VALIDATION.md) gives the earlier comparison.

The frozen sphere configuration uses first-second settling and leaves closing-axis interpolation off. On the previously evaluated eight-condition test split, all three seeds were replayed with this configuration. Relative to the archived additive, static-sag model with identical checkpoints, mean full-trajectory force-vector error fell from 12.213 to 1.602 mN and finger-surface position error from 108.89 to 23.04 µm. Near-contact surface-node error was 63.77 → 63.91 µm and loaded hold grip error was 6.63% in both. The unloaded false-contact rate fell from 43.23% to 1.91%. Among 4,892 finger-frames per seed with reference force above 1 mN, mean missed contacts rose from 0 to 318.

## Dynamic contact comparison

The contact GNN advances both deformable fingers and the rigid sphere in 10 ms steps. It predicts a local displacement correction at each candidate finger contact, then solves finger and floor contact impulses together. Sustained supported grasps use the matching seed's projected force prediction. The release includes inference code and paired checkpoints for seeds 11, 23 and 47.

See the [replay instructions and validation results](docs/CONTACT_ROLLOUT.md). The three seeds reproduced the first weak contact and release in the reported validation case and predicted the subsequent recontact 150–190 ms early.

## Mesh decoder

The model predicts finger contact forces and deformed finger surfaces during a rigid-object grasp. Spheres and hollow cups use the same triangle-mesh contact decoder during training and inference. Each finger load combines a geometric contact estimate with a learned residual. When both fingers support a lifted object and the closing-axis equilibrium solve succeeds, the decoder projects the loads onto the supported force and moment balance constraints. A second-order expansion around each finger's gravity-sag configuration maps those loads to surface displacements. Training uses the PGR position loss. SOFA contact forces are evaluation labels.

## Published sphere checkpoints

The following table gives the **original additive analytic-sphere baseline**. Grip, vector and Y errors use SOFA-loaded fingers during hold (frames 451–650, resultant above 0.001 mN). False force uses unloaded fingers during hold. Near-contact node error uses eligible nodes throughout the trajectory. Each seed used 42,000 updates on 14 training conditions and was evaluated on eight validation conditions, with 650 queries per condition. See the [original code and results](https://github.com/naranaranara/Finray/tree/188e5592fc0da7fad93917379472f60ff56bcc1b).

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

The replay command selects the supported residual and analytic solver for the released sphere weights. Add `--release-residual legacy` to reproduce the additive analytic baseline. Explicit `--object-surfaces` selects the mesh experiment. Each replay requires a fresh output directory. The scorer reports `full_trajectory` alongside `hold`.

Supported replay uses [the first-second settling table](checkpoints/sphere_settling.npz) for contact and shape on the published 10 ms schedule. Use `--static-sag` to reproduce the supported-force ablation, or `--settling-table PATH` to override the bundled table. Legacy replay uses its original static sag by default.

Closing-axis interpolation is opt-in. Build the TRAIN tables with `python experiments/build_sphere_priors.py PATH_TO_DATASET data/sphere_priors`, then pass `--closing-table data/sphere_priors/closing.npz` to replay. It requires the same radius and initial axial offset, and interpolates by the current command within the sampled stroke range. For an unrepresented diameter the GNN supplies sphere Z on every frame.

For a sphere-mesh training run, supply the seed's step-zero initialization and a new output directory. The [input guide](docs/FINRAY_SOFA_DATA.md) also gives the cup training and replay commands.

```sh
python model/run.py train --seed 11 --init-dir data/initial/seed_11 --surface-dir data/tables --quadratic-dir data/tables/quadratic --output training/seed_11
```
