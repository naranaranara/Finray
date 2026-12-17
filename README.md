# Fin Ray grasp prediction

Predict contact forces and deformed finger surfaces from the initial grasp state and commanded motion. Both models train with the **PGR position loss only**. SOFA forces are evaluation labels. The quadratic deformation response remains part of the mechanics decoder. No curvature loss is used.

| Command | Purpose |
|---|---|
| [train.py](train.py) | Train a model from a matched initialization. |
| [predict.py](predict.py) | Write per-frame forces, positions and rotations. |
| [evaluate.py](evaluate.py) | Compare a saved trajectory with SOFA forces and geometry. |

[Dataset and external inputs](docs/dataset.md) · [Run and reproduce](docs/reproduction.md) · [Method and code walkthrough](docs/method.md)

## Implementation

| Directory | Responsibility |
|---|---|
| [models](src/pgr/models) | Graph neural network, conditioning and construction |
| [geometry](src/pgr/geometry) | Rigid surfaces, distances and grasp geometry |
| [contact](src/pgr/contact) | Geometric loads, residual support, equilibrium and projection |
| [mechanics](src/pgr/mechanics) | Reference compliance and force-to-shape response |
| [inference](src/pgr/inference) | Point-in-time queries, rigid pose and trajectory prediction |
| [data](src/pgr/data), [losses](src/pgr/losses), [training](src/pgr/training), [evaluation](src/pgr/evaluation) | Dataset adapters, PGR supervision, fitting and reference metrics |

## Cup validation

Use the [cup commands](docs/dataset.md#prepared-rigid-cup-dataset) with a separately trained checkpoint. The [cup configuration](configs/cup/training.json) records the three reference weight hashes. The default cup path uses supported mesh predictions followed by pointwise contact, tangential correction, Z balance and force/moment projection. A previous mesh prediction supplies contact candidates. Final predictions never feed back into the network.

The 42k PGR reference averaged 1.637 mN full-trajectory force-vector error, 26.49 µm finger surface error, 52.78 µm near-contact error and 10.58% loaded hold grip error over seeds 11, 23 and 47 on six validation conditions. These are validation measurements. Cup weights and trajectories remain external.

## Frozen sphere model

The three 42k [sphere checkpoints](checkpoints/sphere) share the [release configuration](configs/sphere/release.json). The [unloaded settling table](assets/priors/sphere_settling.npz) supplies the first second of finger motion. The release suppresses unsupported force residuals and leaves closing-axis interpolation off.

On the previously evaluated eight-condition sphere test, the mean full-trajectory force-vector error across seeds 11, 23 and 47 fell from 12.213 to 1.602 mN relative to the original additive static-sag model. Finger surface error fell from 108.89 to 23.04 µm. Loaded hold grip error was 6.63% in both. Near-contact node error was 63.77 → 63.91 µm. Unloaded false positives fell from 43.23% to 1.91%, while detections missed above 1 mN rose from 0 to 318 of 4,892 strong finger-frames per seed. [Per-seed evaluation](results/sphere/test_repeat.json)
