# Inputs for the Fin Ray model

## Prepared rigid-cup dataset

Set `FINRAY_DATA` to the verified cup dataset root. Pass its `manifest.json` as `--dataset-protocol` to training, replay and scoring. The cup split contains 40 TRAIN, six validation and 18 test conditions. Training takes the seed's step-zero parameters and empty Adam state, fits normalization on the cup TRAIN trajectories and stores those scales with each checkpoint. Replay and scoring use that run's checkpoints and its six validation IDs. The cup grasp thresholds come from each case's `source_metadata/config.json` under `scenario.decision`. Positions and contact forces for scoring use matching physical times for both native time steps.

For seed 11, run these commands from the repository root with the separate mechanics and initialization directories described below. Create the output parent directories as needed.

```powershell
$manifest = Join-Path $env:FINRAY_DATA 'manifest.json'
python train.py --seed 11 --dataset-protocol $manifest --init-dir data/initial/seed_11 --surface-dir data/tables --quadratic-dir data/tables/quadratic --output training/cup_seed11
python predict.py --seed 11 --dataset-protocol $manifest --checkpoint-dir training/cup_seed11 --surface-dir data/tables --quadratic-dir data/tables/quadratic --output predictions/cup_seed11
python evaluate.py predictions/cup_seed11/validation/update_042000 --dataset-protocol $manifest --checkpoint training/cup_seed11/update_042000.pt --output predictions/cup_seed11/scores.json
```

The defaults reproduce the 42k cup comparison. To use an existing run, replace the training directory in both commands and skip training. For a longer run, pass the desired checkpoint schedule to training and the corresponding `--update` to prediction. The three 42k reference SHA-256 values are in [training.json](../configs/cup/training.json).

Cup prediction uses `--cup-decoder point` by default. The original mesh-only path remains available with `--cup-decoder mesh`. Use the mesh option for custom surfaces and linear ablations. Cup point replay also needs the prepared `base_command_xyz_m.npy`, `source_metadata/reference.npz` and `source_metadata/common_config.json` for each case. Contact records are used only by the evaluator.

For point replay, the default evaluator reports the mean Euclidean force error over all finger-frames, absolute and relative closing-force errors on loaded fingers in frames 451–650, and mean surface distances over all finger nodes and those within 3 mm of recorded contact points. A loaded finger has force magnitude above 0.001 mN. Relative grip error excludes zero reference closing force. In the shared output schema `force_on_sphere_N.npy` denotes the two forces on the cup. The optional mesh-gap extras use the separate mesh scoring convention.

## Published sphere inputs

| Input | Expected location and contents |
|---|---|
| Prepared SOFA dataset | `data/finray_sofa_settled_floor_v2/` or the directory set by `FINRAY_DATA`. Keep `manifest.json` and the complete `cases/<condition_id>/` trees with their original hashes. The [protocol](../configs/sphere/protocol.json) lists the 14 training and eight validation conditions. |
| SOFA reference forces for scoring | `source_contacts/<condition_id>.h5` under the dataset root. The scorer reads the forces on the sphere over frames 1–650, including the hold window at frames 451–650. |
| Sag-state surface compliance | Pass the directory containing `force_decoder_tables_left.npz` and `force_decoder_tables_right.npz` as `--surface-dir`. Each contains the compliance matrix, sag configuration and observed surface indices. |
| Quadratic response operators | Pass the directory containing `left.npz` and `right.npz` as `--quadratic-dir`. Both the compliance and curvature archives are checked against the [SHA-256 manifest](../configs/tables_manifest.json). |
| Matched training initialization | Pass the seed-specific directory containing `update_000000.pt`, its `.json` seal and `setup.json` with the initial parameter digest. Replay uses the final checkpoint included in this repository. |

The prepared dataset, mechanics arrays and original step-zero checkpoints are external inputs. The repository includes final weights and a [per-seed sphere test summary](../results/sphere/test_repeat.json). Each replay writes positions in metres, rotation matrices and left/right forces on the sphere in newtons. The query index in these arrays is zero-based. Index 0 corresponds to SOFA frame 1.

## Rigid contact meshes

The mesh decoder and geometry scorer use closed triangle meshes. The released sphere predictor evaluates analytic contact. Published sphere cases automatically build a sphere with 128 polar subdivisions and 256 azimuthal sectors using the radius from the case controls. Cases with matching input seals retain their published Π. To change mesh resolution or declare a new sphere, pass `--object-surfaces surfaces.json` with a mapping such as `{"default":{"kind":"sphere_mesh","rings":128,"segments":256}}`. The older `"sphere"` input name also selects a triangle mesh.

For a cup, specify the shape per condition. For example, a 38 mm cup accepts `{"kind":"cup","outer_diameter_m":0.038,"height_m":0.040,"wall_thickness_m":0.0012,"base_thickness_m":0.002,"com_above_base_m":0.014983533882203926}`. Put this object under a condition ID in the same JSON mapping, or in the prepared case record's `object_surface` field. An arbitrary closed, outward-oriented triangle mesh accepts `{"kind":"mesh","path":"object.npz"}`. The archive contains `vertices` in metres about the centre of mass and integer `faces`. Relative paths resolve from the case directory. Rigid poses use `world = R @ local + t`, with `t` at the centre of mass.

A new dataset needs the same prepared SOFA schema, finger topology, material, clamping, control channels and 650-query timeline. Rigid translations of the finger bases are recovered from the clamped nodes. Set `FINRAY_DATA` and pass `--dataset-protocol split.json` to training, replay and scoring with the chosen `train_ids` and `validation_ids`. For a new object, Π uses known reference geometry and elastic compliance at the scheduled end of closure. Replay stores the resolved surface specification and Π in each case's `prediction.json`. Scoring rebuilds that mesh for both the predicted and SOFA poses and uses a 2 µm spatial tolerance for finger-face gap minima. It requires PyTorch and h5py.

For mesh contact, the recorded closing-axis stroke identifies which wall a finger entered. When the nearest surface faces away from the approaching finger, the decoder traces the finite closing segment to recover its first entering face. This also covers a node that crossed a thin wall into a cavity. The method assumes the prescribed straight closing stroke; it does not reconstruct an arbitrary contact history. Distance queries used for scoring still measure the nearest surface.

The closing-axis equilibrium solver accepts a root only with bilateral geometric load and residual at most 0.1 µN. It tries a local stiffness step first, then searches outward from 0.05 mm up to the original 1 mm limit. A trial whose load cannot clear the entry face is invalid for the root solve.
