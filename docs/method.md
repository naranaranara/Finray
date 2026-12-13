# One-shot contact prediction

Each query starts with the recorded initial state, physical properties, and the commanded base positions for its time. The trained graph network predicts a rigid-pose correction and node-level load corrections. The decoder evaluates the rigid pose and contact patches, combines each patch's geometric force with the learned component, and obtains finger surfaces from the final loads.

| Step | Implementation |
|---|---|
| Initial geometry, inputs and queries | [SOFA adapter](../src/pgr/data/sofa.py), [query preparation](../src/pgr/inference/queries.py) |
| GNN and conditioning | [grip network](../src/pgr/models/grip.py), [FiLM](../src/pgr/models/conditioning.py), [pose correction](../src/pgr/inference/pose.py) |
| Geometry and force | [object surfaces](../src/pgr/geometry/object_surface.py), [mesh loads](../src/pgr/contact/loads.py), [balance projection](../src/pgr/contact/projection.py) |
| Force to finger deformation | [linear and quadratic decoding](../src/pgr/mechanics/response.py), [quadratic operator](../src/pgr/mechanics/quadratic_response.py) |
| Training and evaluation | [PGR position loss](../src/pgr/losses/pgr.py), [trainer](../src/pgr/training/trainer.py), [SOFA metrics](../src/pgr/evaluation/metrics.py) |

A finger surface is its unloaded shape plus the commanded translation, the linear compliance response to the patch load, and the quadratic correction to that response. The output force and surface share this load. SOFA forces enter evaluation only.

The [released sphere path](../src/pgr/inference/sphere_decoder.py) preserves analytic contact and the original static equilibrium and wrench projection. During the first second it uses the TRAIN settling history. A finger with exactly zero post-balance geometric load receives zero learned load correction. Closing-axis interpolation is opt-in. The [mesh path](../src/pgr/inference/oneshot.py) supports objects such as hollow cups using the same GNN and mechanical response. Cup weights require their own training.

For published sphere conditions, the grasp decision uses the frozen Π table after checking its input seals. For a new mesh the [geometric prior](../src/pgr/geometry/mesh_prior.py) uses a [reference stiffness factorization and compliance solve](../src/pgr/mechanics/compliance.py) during setup. Per-query deformation uses precomputed response operators. Timing reports should distinguish setup from per-query prediction.
