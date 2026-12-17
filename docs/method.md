# PGR contact prediction

Each network query starts with the recorded initial state, physical properties, and the commanded base positions for its time. The graph network predicts a rigid-pose correction and node-level load corrections. The decoder evaluates the rigid pose and contact patches, combines geometric and learned loads, and obtains finger surfaces from those loads. Training uses the original PGR position objective. The force labels, pressure centres and local curvature measurements are excluded from supervision.

| Step | Implementation |
|---|---|
| Initial geometry, inputs and queries | [SOFA adapter](../src/pgr/data/sofa.py), [query preparation](../src/pgr/inference/queries.py) |
| GNN and conditioning | [grip network](../src/pgr/models/grip.py), [FiLM](../src/pgr/models/conditioning.py), [pose correction](../src/pgr/inference/pose.py) |
| Geometry and force | [object surfaces](../src/pgr/geometry/object_surface.py), [mesh loads](../src/pgr/contact/loads.py), [balance projection](../src/pgr/contact/projection.py) |
| Force to finger deformation | [linear and quadratic decoding](../src/pgr/mechanics/response.py), [quadratic operator](../src/pgr/mechanics/quadratic_response.py) |
| Training and evaluation | [PGR position loss](../src/pgr/losses/pgr.py), [trainer](../src/pgr/training/trainer.py), [SOFA metrics](../src/pgr/evaluation/metrics.py) |

The training decoder and sphere predictor add the commanded translation, linear compliance response and quadratic response to the unloaded surface. The quadratic response is a precomputed deformation operator. It is independent of the loss function.

The [released sphere path](../src/pgr/inference/sphere_decoder.py) preserves analytic contact and the original static equilibrium and wrench projection. During the first second it uses the TRAIN settling history. A finger with exactly zero post-balance geometric load receives zero learned load correction. Closing-axis interpolation is opt-in. The [mesh path](../src/pgr/inference/oneshot.py) supports objects such as hollow cups using the same GNN and mechanical response. Cup weights require their own training.

For published sphere conditions, the grasp decision uses the frozen Π table after checking its input seals. For a new mesh the [geometric prior](../src/pgr/geometry/mesh_prior.py) uses a [reference stiffness factorization and compliance solve](../src/pgr/mechanics/compliance.py) during setup. Per-query deformation uses precomputed response operators. Timing reports should distinguish setup from per-query prediction.

## Cup inference

1. Predict the current rigid pose and mesh surfaces. Use the first second of unloaded settling, then the static sag. Suppress unsupported residuals. Leave closing interpolation off.
2. The [cup decoder](../src/pgr/inference/cup.py) retains the preceding independent mesh prediction for sample-to-face candidate search. Frame 1 starts at the initial geometry. For a finer native step it interpolates the two independent predictions. This makes the final cup output a two-query calculation. It needs no measured pose, force history or feedback of refined outputs.
3. The [point layer](../src/pgr/contact/cup.py) solves for nonnegative normal loads, searches once more on the deformed surface and adds the tangential part of the predicted residual. Bilateral contacts eligible for axial balance use a bounded static Z correction and full force/moment projection. Other bilateral contacts use lateral and yaw balance with an upper bound on total vertical support.
4. Distribute the resulting correction over the loaded triangles and reconstruct the final finger surfaces using linear point compliance. The CPU refines one frame while the GPU predicts the next. Only the preceding mesh state and one pending refinement are needed.
