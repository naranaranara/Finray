# Prepared SOFA data layout

The training and validation commands consume processed SOFA data under \`data/finray_sofa_settled_floor_v2/\`. Keep the original \`manifest.json\` and each selected case at \`cases/<condition_id>/\`. The guide lists the required partitions and checkpoint paths.

Each case directory contains \`case.json\`, \`geometry.npz\`, the stored NumPy arrays, and \`source_metadata/\`. Keep every file listed in that case's manifest entry. The loader checks all recorded hashes for the requested split. The energy module reads the volume reference mesh and material parameters from \`source_metadata/reference.npz\` and \`source_metadata/common_config.json\`. The validation scorer also reads case outcome metadata.

The separate friction sweep belongs under \`data/finray_friction_sweep_v1/\`. Its six \`mu_test\` cases are reserved for a single evaluation of frozen models.
