"""Build the two optional 10 ms lookup tables from the released training split."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import h5py
import numpy as np


def build(dataset, output, exclude_diameter_mm=None):
    ids = json.loads((Path(__file__).resolve().parents[1]/"configs/sphere/protocol.json").read_bytes())["train_ids"]
    if not set(ids) <= set(json.loads((dataset/"manifest.json").read_bytes())["split"]["train"]):
        raise ValueError("Published training cases must belong to the dataset training split")
    if exclude_diameter_mm is not None:
        kept = [cid for cid in ids if not np.isclose(
            2000*np.load(dataset/"cases"/cid/"controls.npy", mmap_mode="r")[0,18], exclude_diameter_mm)]
        if not kept or len(kept) == len(ids):
            raise ValueError("Diameter exclusion must leave a nonempty proper subset")
        ids = kept
    source = ids[0]
    sides = ("left", "right")
    with h5py.File(dataset/"source_contacts"/f"{source}.h5") as h:
        for f in range(1, 101):
            for s in sides:
                if len(h[f"frames/{f:06d}/forces/{s}_sphere/force_on_sphere_world_N"]):
                    raise ValueError(f"Reference finger has a force row at {s}, frame {f}")
    folder = dataset/"cases"/source
    t = np.load(folder/"time_s.npy")[:101]
    cmds = np.load(folder/"base_command_xyz_m.npy")[:101]
    disp = []
    with np.load(folder/"geometry.npz") as g:
        for j,s in enumerate(sides):
            ids_side = g[f"{s}_surface_indices"]
            xyz = np.load(folder/f"{s}_position_m.npy", mmap_mode="r")[:101, ids_side]
            disp.append(xyz-xyz[:1]-(cmds[:,j]-cmds[:1,j])[:,None,:])
        rest = g["X"][g["body_id"] < 2].astype("f4")
    bank = dict(radius=[], mass=[], z0=[], command=[], dz=[])
    times = np.arange(1,251)*.01
    for cid in ids:
        folder = dataset/"cases"/cid
        c = np.load(folder/"controls.npy")[:250]
        if not np.allclose(c[:,1], times, rtol=0, atol=1e-7):
            raise ValueError(f"Incompatible closing schedule for {cid}")
        z = np.load(folder/"sphere_pose_xyz_xyzw.npy")[:251,2]
        bank["radius"].append(c[0,18])
        bank["mass"].append(c[0,19])
        bank["z0"].append(z[0])
        bank["command"].append(c[:,[11,14]])
        bank["dz"].append(z[1:]-z[0])
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise FileExistsError(output)
    with TemporaryDirectory(dir=output.parent) as tmp:
        folder = Path(tmp)/"tables"
        folder.mkdir()
        np.savez_compressed(folder/"settling.npz", time_s=t, displacement_m=np.stack(disp,1).astype("f4"),
                            source=source, rest_m=rest)
        np.savez_compressed(folder/"closing.npz", time_s=c[:,1], train_ids=ids, **bank)
        folder.rename(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--exclude-diameter-mm", type=float, help="Omit every training case with this diameter")
    args = parser.parse_args()
    build(args.dataset, args.output, args.exclude_diameter_mm)
