# Fin Ray grasp prediction

## Repository guide

| Run from the repository root | Purpose |
|---|---|
| [train.py](train.py) | Train weights from a matched initialization with the PGR shape loss. |
| [predict.py](predict.py) | Load a checkpoint and write per-frame forces, positions and rotations. |
| [evaluate.py](evaluate.py) | Score saved predictions against the matching SOFA trajectories. |

The implementation lives under [src/pgr](src/pgr). [models](src/pgr/models) contains the GNN and the force-to-shape decoders, [contact](src/pgr/contact) the contact laws and equilibrium, and [geometry](src/pgr/geometry) the object surfaces and geometric prior. The [training loop](src/pgr/training/finray.py), [prediction loop](src/pgr/replay.py) and [metrics](src/pgr/metrics.py) are separate.

The [configs](configs) directory holds the released data split (`protocol.json`), frozen grasp-decision values (`pi_values.json`), matched training query sequence (`training_plan.json`), and checksums of the external mechanics tables (`tables_manifest.json`). The [checkpoints](checkpoints) directory holds the weights and first-second settling table.

## One-shot sphere model

The default one-shot replay of the three released 42k sphere checkpoints suppresses the learned XYZ force correction on each finger whenever its geometric load is exactly zero. The rule is evaluated after the static closing-axis balance. The resulting loads drive both the wrench projection and the quadratic finger-shape decoder. Each frame uses the initial state and its own query. The original weights were trained on positions.

The default replay also uses the bundled unloaded finger-surface history for the first second. On eight validation conditions at 10 ms, this reduced the mean first-second surface error from 842.38 to 0.163 µm with zero predicted contact force. Across seeds the full-trajectory surface error was 17.26 µm, full-trajectory force-vector error was 1.344 mN and loaded hold force-vector error was 0.565 mN. The largest missed contact was 8.65 mN.

The frozen sphere configuration uses first-second settling and leaves closing-axis interpolation off. On the previously evaluated eight-condition test split, all three seeds were replayed with this configuration. Relative to the archived additive, static-sag model with identical checkpoints, mean full-trajectory force-vector error fell from 12.213 to 1.602 mN and finger-surface position error from 108.89 to 23.04 µm. Near-contact surface-node error was 63.77 → 63.91 µm and loaded hold grip error was 6.63% in both. The unloaded false-contact rate fell from 43.23% to 1.91%. Among 4,892 finger-frames per seed with reference force above 1 mN, mean missed contacts rose from 0 to 318.

## Mesh decoder

The model predicts finger contact forces and deformed finger surfaces during a rigid-object grasp. Spheres and hollow cups use the same triangle-mesh contact decoder during training and inference. Each finger load combines a geometric contact estimate with a learned residual. When both fingers support a lifted object and the closing-axis equilibrium solve succeeds, the decoder projects the loads onto the supported force and moment balance constraints. A second-order expansion around each finger's gravity-sag configuration maps those loads to surface displacements. Training uses the PGR position loss. SOFA contact forces are evaluation labels.

## Run the model

The released weights were trained with the [original analytic-sphere training code](https://github.com/naranaranara/Finray/tree/188e5592fc0da7fad93917379472f60ff56bcc1b). The training command below runs the mesh decoder.

The three [final checkpoints](checkpoints) include SHA-256 seals. The [input guide](docs/FINRAY_SOFA_DATA.md) lists the separately supplied SOFA dataset, mechanics tables and matched initialization needed for training. [src/pgr](src/pgr) supplies the graph network, data adapter and loss.

From the repository root, use a CUDA-enabled PyTorch environment. Training and replay were tested with Python 3.10, PyTorch 2.1 and PyTorch Geometric 2.2. Replace the example paths with your input directories. Select the GPU with `CUDA_VISIBLE_DEVICES`.

```sh
python -m pip install -e .
python predict.py --seed 11 --surface-dir data/tables --quadratic-dir data/tables/quadratic --output predictions/seed_11
python evaluate.py predictions/seed_11/validation/update_042000 --checkpoint checkpoints/seed_11/update_042000.pt --output scores_11.json
```

The replay command selects the supported residual and analytic solver for the released sphere weights. Add `--release-residual legacy` to reproduce the additive analytic baseline. Explicit `--object-surfaces` selects the mesh experiment. Each replay requires a fresh output directory. The scorer reports `full_trajectory` alongside `hold`.

Supported replay uses [the first-second settling table](checkpoints/sphere_settling.npz) for contact and shape on the published 10 ms schedule. Use `--static-sag` to reproduce the supported-force ablation, or `--settling-table PATH` to override the bundled table. Legacy replay uses its original static sag by default.

Closing-axis interpolation is opt-in. Build the TRAIN tables with `python scripts/build_sphere_priors.py PATH_TO_DATASET data/sphere_priors`, then pass `--closing-table data/sphere_priors/closing.npz` to replay. It requires the same radius and initial axial offset, and interpolates by the current command within the sampled stroke range. For an unrepresented diameter the GNN supplies sphere Z on every frame.

For a sphere-mesh training run, supply the seed's step-zero initialization and a new output directory. The [input guide](docs/FINRAY_SOFA_DATA.md) also gives the cup training and replay commands.

```sh
python train.py --seed 11 --init-dir data/initial/seed_11 --surface-dir data/tables --quadratic-dir data/tables/quadratic --output training/seed_11
```
