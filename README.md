# Fin Ray grasp prediction

Predict finger deformation and 3D contact forces from the initial grasp, object properties and commanded motion. Both datasets use the **PGR position loss only**. SOFA forces are reserved for evaluation.

| Dataset | Updates | Training | Prediction | Weights |
|---|---:|---|---|---|
| [Sphere](configs/sphere/release.json) | 42,000 | Analytic sphere contact | Analytic sphere contact | [Seeds 11, 23, 47](checkpoints/sphere) |
| [Cup](configs/cup.json) | 63,000 | Cup mesh contact | Pointwise contact with tangential correction | External, with SHA-256 values in the config |

## Run

1. [Train](train.py) from a matched initialization, or use an existing checkpoint.
2. [Predict](predict.py) forces, rotations and positions for the 650 queries of each validation trajectory.
3. [Evaluate](evaluate.py) the saved predictions against SOFA.

The dataset determines the update count. See the [commands and required inputs](docs/reproduction.md) before running. The datasets, initialization files and mechanics tables are external.

## Read the code

| File | Purpose |
|---|---|
| [model.py](src/finray/model.py) | Mesh and world messages, grasp conditioning, pose and load heads |
| [pgr_loss.py](src/finray/pgr_loss.py) · [training.py](src/finray/training.py) | PGR supervision, query schedule and optimization |
| [decoder.py](src/finray/decoder.py) | Initial state, rigid motion, contact loads and equilibrium |
| [mechanics.py](src/finray/mechanics.py) | Precomputed compliance and quadratic deformation response |
| [inference.py](src/finray/inference.py) · [evaluation.py](src/finray/evaluation.py) | Trajectory prediction and scoring |

[Contact laws](src/finray/contact) and [dataset readers](src/finray/data) are the two subpackages. The [tests](tests) cover the released inputs, contact laws, derivatives and replay order.

## What the model uses

The GNN predicts a pose correction and nodal load corrections. A static balance calculation adjusts the closing axis. The decoder applies force and moment constraints and maps loads to finger positions. The quadratic response describes deformation. It adds no curvature term to the loss.

Prediction uses a shared TRAIN settling table for the first second and suppresses unsupported force corrections. Closing-axis interpolation is disabled. For the cup, contact search also uses the preceding independent mesh prediction. The refined output never feeds back into the GNN. [Details and metric definitions](docs/reproduction.md#prediction-and-scoring)

The [sphere results](docs/sphere_test.json) are a repeat evaluation of a previously used test split. The 63k cup test split has also been evaluated previously.
