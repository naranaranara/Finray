"""Floor lower bound as an output structure (no loss): the sphere bottom may not go below the floor plane.

For each predicted frame, gap = center_x - radius - floor_top (floor_top and radius from the known
controls). If gap < 0 the whole rigid sphere is translated up by -gap along +X; fingers and rotation are
unchanged. Applied identically to any arm after prediction. This script writes clamped copies of an
arm's validation replay (positions/rotations/rollout record) for scoring with the frozen benchmark.
"""

import argparse
import json
from pathlib import Path
import shutil
import sys

import numpy as np

OUT = Path(__file__).resolve().parent
RUNS = OUT.parent
sys.path.insert(0, str(RUNS / "finray_contact_benchmark"))
from contact import Trajectories, protocol  # noqa: E402

SOURCES = {"A_s11": RUNS / "finray_lift_decomposition_long" / "output_s11" / "validation" / "update_042000",
           "B_s11": OUT / "B_s11" / "validation" / "update_042000"}


def floor_lower_bound(center_x, radius, floor_top):
    """Return the upward shift (>= 0) that keeps the sphere bottom on or above the floor."""
    return np.maximum(0.0, floor_top + radius - center_x)


def clamp_case(src, dst, cid):
    t = Trajectories(cid, src)
    positions = np.load(src / "positions.npy")
    shifts = np.zeros(len(positions))
    for frame in range(1, len(positions) + 1):
        q, center, _ = t.prediction(frame)
        shift = float(floor_lower_bound(center[0], float(t.controls[frame - 1, 18]), float(t.controls[frame - 1, 22])))
        if shift > 0:
            positions[frame - 1, t.sphere, 0] += np.float32(shift)
            shifts[frame - 1] = shift
    dst.mkdir(parents=True, exist_ok=False)
    np.save(dst / "positions.npy", positions)
    shutil.copy2(src / "rotations.npy", dst / "rotations.npy")
    shutil.copy2(src / "rollout.json", dst / "rollout.json")
    return dict(frames_shifted=int((shifts > 0).sum()), max_shift_um=1e6 * float(shifts.max()))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("arms", nargs="+", choices=sorted(SOURCES))
    a = p.parse_args()
    report = {}
    for arm in a.arms:
        root = OUT / "floor_structure_check" / arm / "validation" / "update_042000"
        report[arm] = {cid: clamp_case(SOURCES[arm] / cid, root / cid, cid) for cid in protocol()["cases"]}
        print(arm, json.dumps(report[arm]), flush=True)
    (OUT / "floor_structure_check" / f"shifts_{'_'.join(a.arms)}.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
