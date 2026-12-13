"""Optional TRAIN lookup tables for the released 10 ms sphere schedule."""
import numpy as np
import torch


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


def closing_targets(table, radius, initial_z, mass, commands, times):
    """Return (absolute Z, blend weight) using only the current query and TRAIN bank."""
    match = np.isclose(table["radius"], radius, atol=1e-8, rtol=0) & np.isclose(
        table["z0"], initial_z, atol=1e-8, rtol=0)
    out = np.zeros((len(times), 2))
    for i, (t, cmd) in enumerate(zip(times, commands)):
        if not 1. < t < 2.5:
            continue
        frame = round(t*100) - 1
        if abs(t-table["time_s"][frame]) > 1e-6:
            raise ValueError("Closing table requires the 10 ms reference schedule")
        samples = table["command"][:, frame]
        # Only interpolate along a common left/right command direction.
        # Query commands may have been rounded to float32 by the model.
        same_direction = np.isclose(samples[:, 1]*cmd[0], samples[:, 0]*cmd[1],
                                    rtol=8*np.finfo(np.float32).eps, atol=1e-16)
        ids = np.flatnonzero(match & same_direction)
        if not len(ids):
            continue
        xs = samples[ids, 0]
        if not xs.min()-1e-9 <= cmd[0] <= xs.max()+1e-9:
            continue
        values = []
        strokes = np.unique(xs)
        for stroke in strokes:
            group = ids[xs == stroke]
            distance = np.abs(table["mass"][group]-mass)
            values.append(table["dz"][group[distance == distance.min()], frame].mean())
        z = initial_z + np.interp(cmd[0], strokes, values)
        u = np.clip(min((t-1.)/.1, (2.5-t)/.1), 0., 1.)
        out[i] = z, u*u*(3-2*u)
    return out
