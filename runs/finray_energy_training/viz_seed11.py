"""Seed-11 visual comparison of FEM, A (PGR only) and B (PGR + physics loss) on validation."""

from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT = Path(__file__).resolve().parent
RUNS = OUT.parent
sys.path.insert(0, str(RUNS / "finray_contact_benchmark"))
from contact import Trajectories, query  # noqa: E402

ROOTS = {"A": RUNS / "finray_lift_decomposition_long" / "output_s11" / "validation" / "update_042000",
         "B": OUT / "B_s11" / "validation" / "update_042000"}
COLORS = {"FEM": "#222222", "A": "#d1762f", "B": "#2f74b5"}
NS = 7104


def trajs(cid):
    return {k: Trajectories(cid, v / cid) for k, v in ROOTS.items()}


def floor_series(cid):
    t = trajs(cid)
    common = t["A"]
    floor = float(common.controls[0, 22])
    radius = float(common.controls[0, 18])
    out = {"FEM": [], "A": [], "B": []}
    for i in range(1, 651):
        out["FEM"].append(common.fem(i)[1][0] - radius - floor)
        for k in ("A", "B"):
            out[k].append(t[k].prediction(i)[1][0] - radius - floor)
    return {k: 1e3 * np.array(v) for k, v in out.items()}


def section(ax, cid, frame, title):
    t = trajs(cid)
    fem = t["A"].fem(frame)
    center = fem[1]; radius = float(t["A"].controls[frame - 1, 18])
    th = np.linspace(0, 2 * np.pi, 400)
    for name, (q, c) in (("FEM", (fem[0], fem[1])), ("A", t["A"].prediction(frame)[:2]), ("B", t["B"].prediction(frame)[:2])):
        pts = q[:2 * NS]
        band = np.abs(pts[:, 1] - c[1]) < 0.6e-3
        rel = (pts[band] - center) * 1e3
        ax.scatter(rel[:, 2], rel[:, 0], s=3, color=COLORS[name], label=name, alpha=0.8 if name != "FEM" else 0.6)
        if name != "FEM":
            cc = (c - center) * 1e3
            ax.plot(cc[2] + 1e3 * radius * np.cos(th), cc[0] + 1e3 * radius * np.sin(th), color=COLORS[name], lw=0.8, ls="--")
    ax.plot(1e3 * radius * np.cos(th), 1e3 * radius * np.sin(th), color=COLORS["FEM"], lw=1.2)
    ax.set_aspect("equal"); ax.set_title(title, fontsize=10)
    ax.set_xlabel("closing axis z (mm, sphere-centered)"); ax.set_ylabel("up x (mm)")


def zoom_section(ax, cid, frame, side, title):
    t = trajs(cid)
    fem = t["A"].fem(frame)
    center = fem[1]; radius = float(t["A"].controls[frame - 1, 18])
    th = np.linspace(0, 2 * np.pi, 800)
    sl = slice(0, NS) if side == 0 else slice(NS, 2 * NS)
    for name, (q, c) in (("FEM", (fem[0], fem[1])), ("A", t["A"].prediction(frame)[:2]), ("B", t["B"].prediction(frame)[:2])):
        pts = q[sl]
        band = np.abs(pts[:, 1] - c[1]) < 0.6e-3
        rel = (pts[band] - center) * 1e3
        ax.scatter(rel[:, 2], rel[:, 0], s=10, color=COLORS[name], label=name)
    ax.plot(1e3 * radius * np.cos(th), 1e3 * radius * np.sin(th), color="#444444", lw=1.2, label="FEM sphere")
    zc = (-1 if side == 0 else 1) * 1e3 * radius
    ax.set_xlim(zc - 2.5, zc + 2.5); ax.set_ylim(-4, 4); ax.set_aspect("equal")
    ax.set_title(title, fontsize=10); ax.set_xlabel("z (mm)"); ax.set_ylabel("x (mm)")


def gap_map(ax, cid, frame, arm, vmax=500):
    t = trajs(cid)[arm]
    fem = t.fem(frame); pred = t.prediction(frame)
    radius = float(t.controls[frame - 1, 18])
    fem_gap, pts = query(fem[0][t.faces], fem[1], radius, 1e-3)
    near = np.flatnonzero((fem_gap <= 1e-3) & (t.side == 0))
    gap, _ = query(pred[0][t.faces], pred[1], radius, 5e-5, fem_gap <= 1e-3)
    err = 1e6 * (gap[near] - fem_gap[near])
    centroid = t.rest[t.faces[near]].mean(1) * 1e3
    sc = ax.scatter(centroid[:, 1], centroid[:, 0], c=err, cmap="RdBu", vmin=-vmax, vmax=vmax, s=14)
    act = fem_gap[near] <= 5e-5
    ax.scatter(centroid[act, 1], centroid[act, 0], facecolors="none", edgecolors="k", s=40, lw=0.8)
    ax.set_title(f"{arm}: predicted - FEM gap (um)\nmean |err| {np.abs(err).mean():.0f} um", fontsize=10)
    ax.set_xlabel("y (mm, reference)"); ax.set_ylabel("x (mm, reference)"); ax.set_aspect("equal")
    return sc


def main():
    fig = plt.figure(figsize=(16, 12))
    gs = fig.add_gridspec(3, 4, height_ratios=[1, 1.05, 1.05])
    lifted, frame_close, frame_hold = "d29_m075_c06", 250, 550
    ax = fig.add_subplot(gs[0, :2]); section(ax, lifted, frame_close, f"{lifted} t={frame_close/100:.2f}s: finger surface slice through sphere center")
    ax.legend(markerscale=4, fontsize=8, loc="upper right")
    ax = fig.add_subplot(gs[0, 2]); zoom_section(ax, lifted, frame_close, 0, "left contact, zoom")
    ax = fig.add_subplot(gs[0, 3]); zoom_section(ax, lifted, frame_hold, 0, f"left contact at t={frame_hold/100:.2f}s (hold)")
    ax.legend(fontsize=7, loc="lower left")
    ax1 = fig.add_subplot(gs[1, 0]); ax2 = fig.add_subplot(gs[1, 1])
    sc = gap_map(ax1, lifted, frame_close, "A"); gap_map(ax2, lifted, frame_close, "B")
    fig.colorbar(sc, ax=[ax1, ax2], shrink=0.8, label="pred - FEM signed gap (um); blue = into sphere")
    ax = fig.add_subplot(gs[1, 2:]); zoom_section(ax, "d31_m150_c04", 250, 1, "d31_m150_c04 t=2.50s right contact (no-lift case)")
    ax.legend(fontsize=7, loc="lower left")
    series = floor_series("d31_m150_c04")
    ax = fig.add_subplot(gs[2, :])
    tt = np.arange(1, 651) / 100
    for k in ("FEM", "A", "B"):
        ax.plot(tt, series[k], color=COLORS[k], label=k, lw=1.2)
    ax.axhline(-0.1, color="red", ls=":", lw=1, label="-0.1 mm penetration screen")
    ax.set_ylim(-0.15, 0.25); ax.set_xlabel("time (s)"); ax.set_ylabel("sphere bottom above floor (mm)")
    ax.set_title("d31_m150_c04 (FEM: not lifted): sphere-floor gap", fontsize=10); ax.legend(fontsize=8)
    fig.suptitle("Seed 11 validation: FEM vs A (PGR) vs B (PGR + energy/non-penetration loss), 42,000 updates", fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    out = OUT / "figures"; out.mkdir(exist_ok=True)
    fig.savefig(out / "seed11_A_vs_B.png", dpi=130)
    i = int(np.argmin(series["B"]))
    print("B min floor gap %.3f mm at t=%.2f s; frames below -0.1: %d; A min %.3f; FEM min %.3f"
          % (series["B"].min(), (i + 1) / 100, int((series["B"] < -0.1).sum()), series["A"].min(), series["FEM"].min()))


if __name__ == "__main__":
    main()
