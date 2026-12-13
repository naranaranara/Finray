"""Known-input friction margin for a rigid object and the two Fin Ray fingers."""
import hashlib
import json

import numpy as np
import torch
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import splu

from pgr.geometry.object_surface import build_surface, mesh_spec


def _reference_finger(reference, side, young, poisson):
    # At the undeformed reference the frozen QR stiffness is the standard
    # isotropic small-strain tetrahedral stiffness, with clamped DOFs removed.
    x = reference[side + "_X_m"].astype(np.float64)
    tet = reference[side + "_tetrahedra"]
    vertices = x[tet]
    edges = vertices[:, 1:] - vertices[:, :1]
    grad = np.linalg.inv(edges).transpose(0, 2, 1)
    grad = np.concatenate((-grad.sum(1, keepdims=True), grad), axis=1)
    volume = np.abs(np.linalg.det(edges)) / 6.
    mu = young / (2*(1+poisson))
    lam = young*poisson / ((1+poisson)*(1-2*poisson))
    block = (lam*np.einsum("eia,ejb->eiajb", grad, grad)
             + mu*np.einsum("eib,eja->eiajb", grad, grad)
             + mu*np.einsum("eij,ab->eiajb", grad @ grad.transpose(0,2,1), np.eye(3)))
    idx = (3*tet[:,:,None]+np.arange(3)).reshape(-1,12)
    rows, cols = np.broadcast_arrays(idx[:,:,None], idx[:,None,:])
    k = coo_matrix(((volume[:,None,None]*block.reshape(-1,12,12)).ravel(),
                    (rows.ravel(),cols.ravel())),shape=(x.size,x.size)).tocsc()
    free = np.ones(x.shape, bool)
    free[reference[side + "_constrained_indices"]] = False
    tri = reference[side + "_surface_triangles"]
    return x, tri, np.unique(tri), free, splu(k[free.ravel()][:,free.ravel()])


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
                cache[key]=_reference_finger(ref,side,*key[-2:])
            x,tri,surf,free,lu=cache[key]
            command=mesh.V.new_tensor(commands[i])
            gap, point, normal=deepest_surface_point(mesh,mesh.V.new_tensor(x[tri])+command,rotation,center)
            w=np.linalg.norm(x[surf]-(point-command).cpu().numpy(),axis=1)
            w=np.where(w<=.006,np.exp(-.5*(w/.002)**2),0.)
            w/=w.sum()
            load=np.zeros_like(x)
            load[surf]=w[:,None]*normal.cpu().numpy()
            f=load[free]
            compliance+=float(f @ lu.solve(f))
            interference+=cfg["contact_distance_m"]-float(gap)
    force=max(0.,interference)/compliance
    pi = 2 * finger_mu * force / (mass_kg * 9.81)
    return dict(pi=pi,gate=int(pi>=1),normal_force_mN=1000*force)


def case_surface(cid, case, specs, cache, frozen):
    raw = case.metadata["arrays"]
    if specs is not None:
        spec = specs.get(cid, specs.get("default"))
        if spec is None:
            raise ValueError(f"Missing object surface for {cid}")
    else:
        spec = raw.record.get("object_surface")
    unspecified = spec is None
    sphere = unspecified or spec["kind"] in ("sphere", "sphere_mesh")
    radius = float(raw.arrays["controls"][0,18])
    # Match the known inputs to the published condition before reusing a gate.
    # The frozen table is verified by base.pi_table before it reaches this code.
    if "seals" not in cache:
        from pgr import finray as base
        cache["seals"] = base.read(base.CONFIG_DIR/"pi_values.json")["input_sha256"]
    seals = cache["seals"]
    matched = sphere and cid in frozen and all(
        f"{cid}/{name}" in seals and raw.record["files"].get("source_metadata/"+name) == seals[f"{cid}/{name}"]
        for name in ("reference.npz","condition.csv","common_config.json"))
    if unspecified and not matched:
        raise ValueError(f"Supply object_surface or --object-surfaces for the new condition {cid}")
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
