"""Frame-zero query preparation and contact-decoder selection."""
from dataclasses import replace
import numpy as np
import torch

from pgr.contact import equilibrium as E
from pgr.data.protocol import CONFIG_DIR, SPHERE_CONFIG, ROOT, pi_table, read
from pgr.data.sofa import file_hash, inputs
from pgr.geometry.grip import build_contact_edges
from pgr.geometry.mesh_prior import case_surface
from pgr.mechanics.quadratic_response import QuadraticResponse


class DirectQueries:
    def __init__(self, problem, initial, conditions):
        self.problem = problem
        self.initial = initial.detached()
        self.conditions = conditions
        origin = conditions[0].graph_features
        self.origin_time = float(origin[0])
        if self.origin_time != 0.:
            raise ValueError("Direct queries require the recorded zero origin")
        self.origin_command = origin[3:9].clone()

    def condition(self, index):
        if not 0 <= index < len(self.conditions):
            raise IndexError(index)
        endpoint = self.conditions[index]
        graph = endpoint.graph_features.clone()
        graph[0] = self.origin_time
        graph[2] = graph[1] - graph[0]
        graph[3:9] = self.origin_command
        return replace(endpoint, graph_features=graph, dt=float(graph[2]))

    def __len__(self):
        return len(self.conditions)


class MatchedQueries(DirectQueries):
    def __init__(self, case, row, norm):
        super().__init__(case.problem, case.initial, case.conditions)
        self.sphere = (self.problem.body_id == 2).nonzero(as_tuple=True)[0]
        self.world = build_contact_edges(
            self.initial.q, self.problem.body_id, self.problem.world_radius, max_neighbors=32
        )
        self.node, _, self.reference, _, self.scale = inputs(
            self.problem, self.initial, self.condition(0), norm
        )
        raw = torch.stack([c.graph_features for c in self.conditions])
        raw[:, 0] = self.origin_time
        raw[:, 2] = raw[:, 1] - raw[:, 0]
        raw[:, 3:9] = self.origin_command
        self.durations = raw[:, 2].cpu().tolist()
        self.raw = raw
        self.graphs = (raw - norm.values[4]) / norm.values[5]
        self.delta = raw[:, 9:15].reshape(-1, 2, 3) - self.origin_command.reshape(2, 3)
        commands = raw[:, (9, 12)].double().mean(1) - self.origin_command[[0, 3]].double().mean()
        pi, gate = row["pi"], row["gate"]
        self.conditioning = torch.stack((
            torch.full_like(commands, pi / (1 + pi)),
            torch.full_like(commands, gate),
            commands / 0.02,
        ), dim=1).to(self.node)
        self.offset = commands.cpu().tolist() if gate else [0.] * len(self.conditions)
        self.finger_roles = self.problem.body_id < 2
        self.finger_index = self.problem.body_id.clamp(max=1)


def make_queries(cases, norm, tables, quadratic_dir, row_layout=False, writer=None, phase="check", object_surfaces=None,
                 tables_manifest=None, project_in_training=True, quadratic=True, release_residual=None,
                 settling_table=None, closing_table=None, static_sag=False, cup_supported=False):
    from pgr.inference.oneshot import FullQueries

    manifest = read(tables_manifest or CONFIG_DIR / "tables_manifest.json")
    surface_cls, query_cls = E.ContactSurface, FullQueries
    if release_residual is not None:
        if release_residual not in ("supported", "legacy"):
            raise ValueError(f"Unknown released sphere residual rule: {release_residual}")
        from pgr.inference.sphere_decoder import ReleasedQueries, SphereSurface
        surface_cls, query_cls = SphereSurface, ReleasedQueries
    for side, table in zip(("left", "right"), tables):
        surface = table["surface"] = surface_cls(table)
        if row_layout:
            surface.response_rows = surface.G.T.contiguous()
        # quadratic=False is the linear sag-state ablation: same loads, balance and projection.
        table["quadratic"] = (QuadraticResponse(quadratic_dir / f"{side}.npz", manifest[side]["sha256"], table["G"])
                              if quadratic else torch.zeros_like)
    pi = pi_table()
    if cup_supported and (release_residual is not None or closing_table or static_sag):
        raise ValueError("Cup replay requires mesh contact, settling and no closing interpolation")
    if (settling_table or closing_table) and release_residual is None and not cup_supported:
        raise ValueError("Sphere lookup tables require released one-shot inference")
    if static_sag and settling_table:
        raise ValueError("Choose either static sag or a settling table")
    default_settling = (release_residual == "supported" or cup_supported) and not static_sag and settling_table is None
    if default_settling:
        release = read(SPHERE_CONFIG / "release.json")
        settling_table = ROOT / release["settling_table"]
    prior_hashes = {name: file_hash(path) for name, path in
                    (("settling", settling_table), ("closing", closing_table)) if path}
    if default_settling and prior_hashes["settling"] != release["settling_sha256"]:
        raise ValueError("Bundled settling table differs from its released SHA-256")
    if settling_table:
        from pgr.data.sphere_priors import load_settling
        settling = load_settling(settling_table, tables)
    if closing_table:
        from pgr.data.sphere_priors import closing_targets
        with np.load(closing_table) as a:
            closing = dict(a)
    cache, queries = {}, {}
    for cid, case in cases.items():
        mesh, row, spec = case_surface(cid, case, object_surfaces, cache, pi)
        if release_residual is not None and spec["kind"] != "sphere_mesh":
            raise ValueError(f"Released sphere contact requires a sphere for {cid}")
        q = query_cls(case, row, norm, tables, mesh)
        queries[cid] = q
        if release_residual is not None:
            q.release_residual = release_residual
        if cup_supported:
            if spec["kind"] != "cup":
                raise ValueError(f"Expected a cup for {cid}")
            q.cup_supported = True
        if prior_hashes:
            q.prior_hashes = prior_hashes
        if settling_table:
            for j, (f, h) in enumerate(zip(q.fingers, settling)):
                reference = q.problem.X[f["obs"]]
                if cup_supported:
                    reference = reference - q.finger_offsets[j]
                if not torch.allclose(h[0], reference, rtol=0, atol=1e-7):
                    raise ValueError("Settling table and initial finger mesh differ")
            q.settling_shapes = settling
        if closing_table:
            q.closing_targets = closing_targets(closing, q.radii[0], float(q.rest_com[2]),
                                                float(q.raw[0,19]), q.raw[:,[11,14]].cpu().numpy(), q.durations)
        q.surface_spec = spec
        q.pi_row = row
        q.case_id, q.row_layout, q.writer, q.phase = cid, row_layout, writer, phase
        q.project_in_training = project_in_training
    return queries
