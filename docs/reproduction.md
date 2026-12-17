# Reproduce the PGR runs

Run from the repository root using Python 3.10, CUDA-enabled PyTorch, PyTorch Geometric, NumPy, SciPy, h5py and threadpoolctl. Install with `python -m pip install -e .` in the prepared environment. The examples below use PowerShell and seed 11. For seeds 23 and 47, change both the seed and its directories.

## Inputs

- Set `FINRAY_DATA` to one prepared dataset at a time. Its root contains `manifest.json`, the complete `cases/<id>/` directories and `source_contacts/<id>.h5` for scoring. Keep the original geometry, controls, metadata, trajectory files and input hashes. The sphere split has 14 training and eight validation cases. The cup split has 40 training and six validation cases.
- Supply the two sag-state compliance files `force_decoder_tables_left.npz` and `force_decoder_tables_right.npz` in `data/tables`, and the two quadratic operators `left.npz` and `right.npz` in `data/tables/quadratic`. Their hashes must match the [table manifest](../configs/tables_manifest.json).
- For training, supply `data/initial/seed_11` with the matched `update_000000.pt`, its JSON seal and `setup.json` containing the initial parameter digest. The initial Adam state must be empty. Cup normalization is fitted on its training set.
- Prediction requires a checkpoint and the matching JSON seal. Use a new output directory for each run. An independently trained model may have a different digest. The prediction record identifies whether the weights match the reference.

## Sphere

The [sphere configuration](../configs/sphere/release.json) selects 42,000 updates. These weights were produced by the [original analytic-sphere implementation](https://github.com/naranaranara/Finray/tree/188e5592fc0da7fad93917379472f60ff56bcc1b). The current training path also uses analytic contact with a differentiable closing-axis correction. A complete retraining run is not guaranteed to reproduce an identical weight file.

```powershell
$env:FINRAY_DATA = (Resolve-Path data/finray_sofa_settled_floor_v2).Path
python predict.py --seed 11 --surface-dir data/tables --quadratic-dir data/tables/quadratic --output predictions/sphere_11
python evaluate.py predictions/sphere_11/validation/update_042000 --checkpoint checkpoints/sphere/seed_11/update_042000.pt --output predictions/sphere_11/metrics.json
```

For a new run, train first and supply `--checkpoint-dir training/sphere_11` to prediction. Use the same training directory for the evaluation checkpoint.

```powershell
python train.py --seed 11 --init-dir data/initial/seed_11 --surface-dir data/tables --quadratic-dir data/tables/quadratic --output training/sphere_11
```

## Cup

The [cup configuration](../configs/cup.json) selects 63,000 updates. The three reference models use the same endpoint. If you have a trained checkpoint directory, skip training and substitute its path in the remaining commands.

```powershell
$env:FINRAY_DATA = (Resolve-Path data/finray_cup_v1).Path
$manifest = Join-Path $env:FINRAY_DATA 'manifest.json'
python train.py --seed 11 --dataset-protocol $manifest --init-dir data/initial/seed_11 --surface-dir data/tables --quadratic-dir data/tables/quadratic --output training/cup_11
python predict.py --seed 11 --dataset-protocol $manifest --checkpoint-dir training/cup_11 --surface-dir data/tables --quadratic-dir data/tables/quadratic --output predictions/cup_11
python evaluate.py predictions/cup_11/validation/update_063000 --dataset-protocol $manifest --checkpoint training/cup_11/update_063000.pt --output predictions/cup_11/metrics.json
```

Both models save intermediate checkpoints at 4,200, 14,000 and 28,000 updates. The cup also saves at 42,000. To resume a run created by this version, replace `--init-dir ...` with `--resume 28000` or another saved intermediate update and keep the same output directory, seed and inputs.

## Prediction and scoring

The network starts from the initial state and the command for the requested time. Training uses static sag, additive residuals, a quadratic response and full projection on eligible queries. During prediction, both models use the [settling table](../configs/sphere/settling.npz) in the first second. It records each finger's surface displacement relative to frame zero after subtracting base translation on the first sphere TRAIN trajectory. Prediction zeroes the residual where the geometric load is zero.

- **Sphere.** The force law uses the analytic radius. The frozen grasp margin comes from the [known-input table](../configs/sphere/pi_values.json). The mesh is used for surface scoring. Closing-axis equilibrium and force/moment projection require bilateral support and predicted lift above 10 mm.
- **Cup.** The mesh decoder predicts an independent state for each query. The point layer uses adjacent mesh states to find sample-to-triangle contacts, solves for nonnegative loads, adds the tangential correction and refines Z balance. It uses full projection on eligible frames. Other bilaterally supported frames use lateral balance, yaw balance and an upper bound on vertical support. The final point loads act through linear compliance. The preceding mesh state comes from the model, with the initial geometry used at the first query.

Array index 0 corresponds to frame 1. Positions are in metres. The shared file `force_on_sphere_N.npy` stores the two forces on the object in newtons for either geometry. Full-trajectory force error averages the Euclidean error over both fingers and all 650 frames. Loaded hold grip uses absolute closing-axis forces in frames 451–650 where SOFA force magnitude exceeds 0.001 mN. Relative error excludes zero reference grip. Cup near-contact error uses nodes within 3 mm of a recorded contact point. Sphere scoring uses its original face-gap and surface-node metrics.

Validation is the default. Test prediction requires explicit approval via `--split test --approve-test`. Both test splits have previously been used. Do not treat a rerun as an independent first evaluation.

Run `python -m unittest discover -s tests -v` to check the code and packaged inputs without opening the datasets.
