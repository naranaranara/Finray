# Reproduce Fin Ray predictions and scores

For the cup, use the [prepared cup workflow](dataset.md#prepared-rigid-cup-dataset). Run `python -m unittest discover -s tests -v` from the repository root for the synthetic mechanics, replay and release checks.

## Sphere

The released weights were trained with the [original analytic-sphere training code](https://github.com/naranaranara/Finray/tree/188e5592fc0da7fad93917379472f60ff56bcc1b). The training command below runs the mesh decoder.

The three [final checkpoints](../checkpoints/sphere) include SHA-256 seals. The [input guide](dataset.md) lists the separately supplied SOFA dataset, mechanics tables and matched initialization needed for training. [src/pgr](../src/pgr) supplies the graph network, data adapter and loss.

From the repository root, use a CUDA-enabled PyTorch environment. Training and replay were tested with Python 3.10, PyTorch 2.1 and PyTorch Geometric 2.2. Replace the example paths with your input directories. Select the GPU with `CUDA_VISIBLE_DEVICES`.

```sh
python -m pip install -e .
python predict.py --seed 11 --surface-dir data/tables --quadratic-dir data/tables/quadratic --output predictions/seed_11
python evaluate.py predictions/seed_11/validation/update_042000 --checkpoint checkpoints/sphere/seed_11/update_042000.pt --output scores_11.json
```

The replay command selects the supported residual and analytic sphere contact path for the released sphere weights. Add `--release-residual legacy` to reproduce the additive analytic baseline. Explicit `--object-surfaces` selects the mesh experiment. Each replay requires a fresh output directory. The scorer reports `full_trajectory` alongside `hold`.

Supported replay uses [the first-second settling table](../assets/priors/sphere_settling.npz) for contact and shape on the published 10 ms schedule. Use `--static-sag` to reproduce the supported-force ablation, or `--settling-table PATH` to override the bundled table. Legacy replay uses its original static sag by default.

Closing-axis interpolation is opt-in. Build the TRAIN tables with `python scripts/build_sphere_priors.py PATH_TO_DATASET data/sphere_priors`, then pass `--closing-table data/sphere_priors/closing.npz` to replay. It requires the same radius and initial axial offset, and interpolates by the current command within the sampled stroke range. For an unrepresented diameter the GNN supplies sphere Z on every frame.

For a sphere-mesh training run, supply the seed's step-zero initialization and a new output directory. The [input guide](dataset.md) also gives the cup training and replay commands.

```sh
python train.py --seed 11 --init-dir data/initial/seed_11 --surface-dir data/tables --quadratic-dir data/tables/quadratic --output training/seed_11
```

New runs write each completed query trajectory to a case directory with `prediction.json` metadata. The scorer also accepts the historical `rollout.json` record. Checkpoint files retain their original SHA-256 seals. The release configuration records the reference Git commit, the three weight hashes and the settling table hash.
