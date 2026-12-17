"""Known-input friction margin for a rigid object and the two Fin Ray fingers."""
import hashlib
import json

import numpy as np
import torch
from finray.data.protocol import SPHERE_CONFIG, read
from finray.mechanics import factor_reference_finger, normal_compliance

from finray.contact.surface import build_surface, mesh_spec


@torch.no_grad()
def deepest_surface_point(mesh, triangles, rotation, center, tolerance=2e-6):
    """Minimum signed gap over finger triangles, bounded in metres by tolerance."""
    tri = triangles
    best = torch.inf
    while True:
        mid = tri.mean(1)
        gap, normals, _ = mesh.query(mid, rotation, center)
        i = gap.argmin()
        if gap[i] < best:
            best, point, normal = gap[i], mid[i], normals[i]
        # Lipschitz lower bound, tightened by a supporting plane when the
        # closest normal also supports the entire object (outer cup wall etc.).
        radius = (tri-mid[:,None]).norm(dim=2).amax(1)
        lower = gap-radius
        near = lower < best-tolerance
        tri, lower = tri[near], lower[near]
        if not len(tri):
            return best, point, normal
        local_n = normals[near] @ rotation
        lows = []
        for n, faces in zip(local_n.split(128), tri.split(128)):
            support = (mesh.V @ n.T).amax(0)
            world_n = n @ rotation.T
            plane = ((faces-center) * world_n[:,None]).sum(-1).amin(1)-support
            lows.append(plane)
        tri = tri[torch.maximum(lower, torch.cat(lows)) < best-tolerance]
        if not len(tri):
            return best, point, normal
        a,b,c = tri.unbind(1)
        ab,bc,ca = (a+b)/2,(b+c)/2,(c+a)/2
        tri = torch.cat([torch.stack(v,1) for v in ((a,ab,ca),(ab,b,bc),(ca,bc,c),(ab,bc,ca))])


def mesh_pi(mesh, case, cache):
    raw = case.metadata["arrays"]
    meta = raw.folder / "source_metadata"
    mass_kg, finger_mu = map(float, raw.arrays["controls"][0,19:21])
    if mass_kg <= 0 or finger_mu < 0:
        raise ValueError("Invalid mass or finger friction for the known-input Pi prior")
    cfg = json.loads((meta/"common_config.json").read_text(encoding="utf8"))["effective_sofa_model"]
    center = mesh.V.new_tensor(raw.geometry["sphere_initial_center_m"])
    rotation = mesh.V.new_tensor(raw.geometry["sphere_initial_rotation"])
    interference, compliance = 0., 0.
    with np.load(meta/"reference.npz", allow_pickle=False) as ref:
        # The solver applies the command at the start of each interval.
        # Subsampling its recorded states can omit the 2.5 s command.
        times = ref["command_key_times_s"]
        frame = int(np.argmin(abs(times - 2.5)))
        if abs(times[frame] - 2.5) > 1e-8:
            raise ValueError("Pi requires the planned end-of-close command at 2.5 s")
        commands = ref["base_command_xyz_m"][frame]
        for i,side in enumerate(("left","right")):
            digest=hashlib.sha256()
            for key in ("_X_m","_tetrahedra","_surface_triangles","_constrained_indices"):
                digest.update(np.ascontiguousarray(ref[side+key]).tobytes())
            key=("elastic", digest.digest(), cfg["young_pa"],cfg["poisson"])
            if key not in cache:
                cache[key]=factor_reference_finger(ref,side,*key[-2:])
            x,tri,surf,free,lu=cache[key]
            command=mesh.V.new_tensor(commands[i])
            gap, point, normal=deepest_surface_point(mesh,mesh.V.new_tensor(x[tri])+command,rotation,center)
            compliance += normal_compliance(x, surf, free, lu, point - command, normal)
            interference+=cfg["contact_distance_m"]-float(gap)
    force=max(0.,interference)/compliance
    pi = 2 * finger_mu * force / (mass_kg * 9.81)
    return dict(pi=pi,gate=int(pi>=1),normal_force_mN=1000*force)


def case_surface(cid, case, cache, frozen):
    raw = case.metadata["arrays"]
    spec = raw.record.get("object_surface")
    unspecified = spec is None
    sphere = unspecified or spec["kind"] in ("sphere", "sphere_mesh")
    radius = float(raw.arrays["controls"][0,18])
    # Match the known inputs to the published condition before reusing a gate.
    # The frozen table is verified by pi_table before it reaches this code.
    if "seals" not in cache:
        cache["seals"] = read(SPHERE_CONFIG/"pi_values.json")["input_sha256"]
    seals = cache["seals"]
    matched = sphere and cid in frozen and all(
        f"{cid}/{name}" in seals and raw.record["files"].get("source_metadata/"+name) == seals[f"{cid}/{name}"]
        for name in ("reference.npz","condition.csv","common_config.json"))
    if unspecified and not matched:
        raise ValueError(f"Supply object_surface for the new condition {cid}")
    spec = mesh_spec({"kind": "sphere_mesh"} if unspecified else spec, radius)
    folder = raw.folder
    key = (json.dumps(spec,sort_keys=True),str(case.problem.X.device),
           str((folder/spec["path"]).resolve()) if spec["kind"]=="mesh" else None)
    if key not in cache:
        cache[key] = build_surface(spec, case.problem.X.device, folder)
    mesh = cache[key]
    # Frozen published Pi is part of the matched sphere experiment. New objects
    # use their actual signed gaps and normals in the original compliance rule.
    row = frozen[cid] if matched else mesh_pi(mesh,case,cache)
    return mesh, row, spec


def load_settling(path, tables):
    with np.load(path) as a:
        t, rest, delta = a["time_s"], a["rest_m"], a["displacement_m"]
    counts = [len(table["x_sag"]) for table in tables]
    if (t.shape != (101,) or not np.allclose(t, np.arange(101)*.01)
            or rest.shape != (sum(counts), 3) or counts[0] != counts[1]
            or delta.shape != (101, 2, counts[0], 3) or not np.isfinite(delta).all()):
        raise ValueError("Incompatible settling surface table")
    trajectories = []
    for j, table in enumerate(tables):
        ids = table["obs_local"].cpu().numpy()
        x = rest[j*counts[0]:(j+1)*counts[0]][ids]
        surface = x[None] + delta[:, j][:, ids]
        trajectories.append(torch.as_tensor(surface, device=table["x_sag"].device))
    return trajectories
