# Inputs for the rigid-sphere model

| Input | Expected location and contents |
|---|---|
| Prepared SOFA dataset | `data/finray_sofa_settled_floor_v2/` or the directory set by `FINRAY_DATA`. Keep `manifest.json` and the complete `cases/<condition_id>/` trees with their original hashes. The [protocol](../model/protocol.json) lists the 14 training and eight validation conditions. |
| SOFA reference forces for scoring | `source_contacts/<condition_id>.h5` under the dataset root. The scorer reads the forces on the sphere during hold frames 451–650. |
| Sag-state surface compliance | Pass the directory containing `force_decoder_tables_left.npz` and `force_decoder_tables_right.npz` as `--surface-dir`. Each contains the compliance matrix, sag configuration and observed surface indices. |
| Quadratic response operators | Pass the directory containing `left.npz` and `right.npz` as `--quadratic-dir`. Both the compliance and curvature archives are checked against the [SHA-256 manifest](../model/tables_manifest.json). |
| Matched training initialization | Pass the seed-specific directory containing `update_000000.pt`, its `.json` seal and `setup.json` with the initial parameter digest. Replay uses the final checkpoint included in this repository. |

The prepared dataset, mechanics arrays and original step-zero checkpoints are external inputs. Saved validation metrics and final weights for all three seeds are included. Each replay writes positions in metres, rotation matrices and left/right forces on the sphere in newtons. The query index in these arrays is zero-based. Index 0 corresponds to SOFA frame 1.
