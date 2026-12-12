# Contact GNN sphere rollout

The released predictor advances 650 steps of 10 ms from the design initial state and prescribed actuator motion. The local graph uses 49 movable surface nodes near each candidate sphere sample and finger triangle. Its three outputs correct normal and tangential free relative displacement inside the coupled friction solve. The same impulses move the sphere and load the fingers. The floor uses sphere surface samples. After two consecutive eligible projection steps, the existing seed-specific decoder supplies the supported grasp forces and sphere pose.

## Replay

Install the Python package and build the CPU contact solver with CMake and a C++ compiler. On Windows the solver builds with Visual Studio Build Tools. The release was checked on Windows with CUDA-enabled PyTorch. The sphere decoder uses the settled-floor sphere dataset and the two sets of mechanics tables described in the [input guide](FINRAY_SOFA_DATA.md). The bundled boundary arrays contain prescribed clamp positions and velocities for the eight validation cases.

```sh
python -m pip install -e .
cmake -S model/contact_rollout -B model/contact_rollout/build -DCMAKE_BUILD_TYPE=Release
cmake --build model/contact_rollout/build --config Release
python model/replay_contact_gnn.py --seed 11 --data data/finray_sofa_settled_floor_v2 --surface-dir data/tables --quadratic-dir data/tables/quadratic --output predictions/contact_seed11
```

Omit `--cases` for all eight validation trajectories, or pass one or more IDs such as `--cases d31_m150_c01 d29_m075_c06`. Each case archive contains the force **on the sphere** in N for left and right fingers in world XYZ, sphere center in m and world rotation matrix, active hold-branch flag and nearest sample/face IDs. Candidate IDs can exist at zero force. The two finger surface arrays are in m and follow the dataset surface ordering. Array row 0 corresponds to SOFA frame 1. A finished output directory includes `completed.json`.

## Training and validation

Each seed used 4,200 position-supervised updates to fit its transient sphere model. The contact graph was initialized from its own encoder and fitted for five passes on TRAIN data using PGR and 10 ms local XYZ displacement. Two rounds of output-layer fitting used self-fed 16- and 128-step TRAIN windows. The force labels were reserved for evaluation. The [paired checkpoints](../checkpoints/contact_rollout) include digests for both stages.

To refit the contact GNN from its released 4,200-update base, use the TRAIN partition of the same prepared dataset. This command builds the one-step records, fits the graph and runs both rollout-training rounds. Supply the output directory to replay with `--checkpoint-dir`.

```sh
python model/train_contact_gnn.py --seed 23 --data data/finray_sofa_settled_floor_v2 --surface-dir data/tables --quadratic-dir data/tables/quadratic --output training/contact_seed23
```

| Seed | Loaded hold grip error | Loaded hold vector error (mN) | All-frame vector error (mN) | Start of contact continuing through 319 | Left force at 319 (µN) |
|---|---:|---:|---:|---:|---:|
| 11 | 1.249% | 0.387 | 1.139 | 304 | 505.8 |
| 23 | 1.955% | 0.500 | 1.227 | 300 | 547.8 |
| 47 | 4.732% | 0.697 | 1.299 | 300 | 541.1 |

Force errors cover eight validation trajectories per seed. Loaded hold covers 1,600 finger-frames per seed in frames 451–650. Timing and frame-319 force refer to the left finger in one trajectory, `d31_m150_c01`, at a 1 µN threshold. All three seeds reproduced contact on 215–218 and release on 219. SOFA recontacted at 319 with 65.7 µN. Switching to a smooth floor after predicted release brought onset to 314 for all seeds but increased validation-wide vector error for every seed. The published models use the original sampled floor. [Validation metrics](../results/contact_rollout/validation.json)
