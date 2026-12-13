"""Train the final Fin Ray model or replay a checkpoint on validation."""

import argparse
from functools import partial
from pathlib import Path
import sys

import numpy as np
import torch
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import base
from decoder import make_queries
from dataset_config import load_protocol
import training


def load_tables(device, surface_dir, quadratic_dir, manifest_path=None):
    manifest = base.read(manifest_path or base.OUT / "tables_manifest.json")
    tables = []
    for side, entry in manifest.items():
        surface = surface_dir / f"force_decoder_tables_{side}.npz"
        curvature = quadratic_dir / f"{side}.npz"
        for path, digest in ((surface, entry["sha256"]), (curvature, entry["quadratic_sha256"])):
            if base.file_hash(path) != digest:
                raise ValueError(f"Unexpected mechanics table: {path}")
        with np.load(surface) as data:
            tables.append(dict(G=torch.as_tensor(data["G"], device=device),
                               x_sag=torch.as_tensor(data["x_sag_surface"], device=device, dtype=torch.float32),
                               obs_local=torch.as_tensor(data["obs_local"], device=device)))
    return tables


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("train", "replay"))
    parser.add_argument("--seed", required=True, type=int, choices=(11, 23, 47))
    parser.add_argument("--surface-dir", required=True, type=Path)
    parser.add_argument("--quadratic-dir", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--checkpoint-dir", type=Path, help="Defaults to the released weights for this seed")
    parser.add_argument("--init-dir", type=Path, help="Matched step-zero checkpoint and setup for training")
    parser.add_argument("--object-surfaces", type=Path,
                        help="JSON mapping condition IDs (or default) to rigid surface specifications")
    parser.add_argument("--dataset-protocol", type=Path,
                        help="Split protocol with train_ids/validation_ids, or the prepared cup manifest.json")
    parser.add_argument("--tables-manifest", type=Path,
                        help="SHA-256 manifest of the mechanics tables (defaults to model/tables_manifest.json)")
    parser.add_argument("--projection-training", choices=("on", "off"), default="on",
                        help="off trains the comparison arm: Z balance only, full projection at inference")
    parser.add_argument("--quadratic", choices=("on", "off"), default="on",
                        help="off uses the linear sag-state shape response (ablation)")
    parser.add_argument("--split-tail", action="store_true",
                        help="Train with four shared blocks and separate two-block force and pose tails")
    parser.add_argument("--contact-energy", choices=("off", "graph", "points"), default="off",
                        help="Use a learned axial contact law instead of R2 (default off)")
    parser.add_argument("--energy-weights", type=Path,
                        help="Matching pilot encoder weights for initialization or frozen validation")
    parser.add_argument("--arm", default="G_equilibrium_quadratic_full", help="Label stored in setup.json")
    parser.add_argument("--sag-profile", type=Path,
                        help="Training-only JSON with time_s and fraction for unloaded sag. Stored in checkpoint.")
    parser.add_argument("--checkpoints", help="Comma-separated update schedule overriding 4200,14000,28000,42000 (smoke tests)")
    parser.add_argument("--update", type=int, help="Replay this checkpoint (defaults to the last scheduled update)")
    parser.add_argument("--release-residual", choices=("supported", "legacy"),
                        help="Published one-shot sphere replay: suppress residuals at zero R2 load (default), or use the original additive output")
    settling = parser.add_mutually_exclusive_group()
    settling.add_argument("--settling-table", type=Path, help="Override the released first-second TRAIN surface table")
    settling.add_argument("--static-sag", action="store_true", help="Use the static sag shape throughout the replay")
    parser.add_argument("--closing-table", type=Path, help="Optional TRAIN sphere-Z table for the closing stroke")
    parser.add_argument("--split", choices=("validation", "test"), default="validation", help="Replay split")
    parser.add_argument("--approve-test", action="store_true", help="Required for a test-split replay")
    parser.add_argument("--telemetry", type=Path, help="Replay only: write per-query equilibrium/projection CSV")
    args = parser.parse_args()
    release_options = args.release_residual or args.settling_table or args.static_sag or args.closing_table
    if args.command != "replay" and release_options:
        parser.error("Released sphere options apply to replay only")
    if args.sag_profile and args.command != "train":
        parser.error("Replay uses the sag profile stored in the checkpoint")
    if args.command == "replay" and args.contact_energy != "off" and (
            args.split != "validation" or not args.energy_weights):
        parser.error("An external energy encoder requires validation replay and --energy-weights")
    if args.energy_weights and args.contact_energy == "off":
        parser.error("--energy-weights requires --contact-energy graph or points")
    if args.command == "replay" and args.split_tail:
        parser.error("Replay reads the branch structure from the checkpoint. Omit --split-tail.")
    if args.checkpoints:
        training.CHECKPOINTS = tuple(int(x) for x in args.checkpoints.split(","))
        if list(training.CHECKPOINTS) != sorted(set(training.CHECKPOINTS)) or training.CHECKPOINTS[0] < 1:
            parser.error("--checkpoints must be increasing positive updates")
    if args.split == "test" and not (args.command == "replay" and args.approve_test):
        parser.error("Test replay requires the replay command and --approve-test")
    settings = load_protocol(args.dataset_protocol) if args.dataset_protocol else base.SPLITS
    if args.split == "test":
        settings = dict(settings, test_ids=base.read(base.DATA / "manifest.json")["split"]["test"])
    if settings.get("object_class") == "rigid_cup" and args.dataset_protocol.resolve() != (base.DATA / "manifest.json").resolve():
        parser.error("Use the manifest.json from FINRAY_DATA for the cup run")
    if settings.get("object_class") == "rigid_cup" and args.command == "replay" and not args.checkpoint_dir:
        parser.error("Cup replay requires --checkpoint-dir from the trained cup run")
    surfaces = base.read(args.object_surfaces) if args.object_surfaces else None
    tables = partial(load_tables, surface_dir=args.surface_dir, quadratic_dir=args.quadratic_dir,
                     manifest_path=args.tables_manifest)
    queries = partial(make_queries, quadratic_dir=args.quadratic_dir, object_surfaces=surfaces,
                      tables_manifest=args.tables_manifest,
                      project_in_training=args.projection_training == "on",
                      quadratic=args.quadratic == "on")
    torch.set_num_threads(2)
    with threadpool_limits(limits=1):
        if args.command == "train":
            if not args.init_dir:
                parser.error("training requires --init-dir")
            training.train(args.seed, args.output, args.init_dir, queries, tables, settings=settings,
                           arm=args.arm, tables_manifest=args.tables_manifest,
                           projection_training=args.projection_training, quadratic=args.quadratic,
                           split_tail=args.split_tail, contact_energy=args.contact_energy,
                           energy_weights=args.energy_weights,
                           sag_profile=base.read(args.sag_profile) if args.sag_profile else None)
        else:
            if args.output.exists():
                parser.error("--output must be a new directory for each replay")
            folder = args.checkpoint_dir or ROOT / "checkpoints" / f"seed_{args.seed}"
            update = args.update or training.CHECKPOINTS[-1]
            if (update == 42000 and surfaces is None and args.contact_energy == "off"
                    and settings.get("object_class") != "rigid_cup"):
                seal = f"update_{update:06d}.json"
                published = ROOT / "checkpoints" / f"seed_{args.seed}" / seal
                is_release = base.read(folder / seal)["checkpoint_sha256"] == base.read(published)["checkpoint_sha256"]
            else:
                is_release = False
            if release_options and not is_release:
                parser.error("Released sphere options require the published weights and original object geometry")
            if is_release:
                queries = partial(queries, release_residual=args.release_residual or "supported",
                                  settling_table=args.settling_table, closing_table=args.closing_table,
                                  static_sag=args.static_sag)
            replay = partial(training.replay, update=update, settings=settings, split=args.split,
                             contact_energy=args.contact_energy, energy_weights=args.energy_weights)
            if args.telemetry is None:
                replay(folder, args.output, queries, tables)
                return
            import csv
            with args.telemetry.open("x", newline="", encoding="utf-8") as stream:
                writer = csv.writer(stream)
                writer.writerow(("phase", "case", "frame", "status", "projection", "shift_mm",
                                 "residual_left_mN", "residual_right_mN", "raw_left_mN", "raw_right_mN",
                                 "load_left_mN", "load_right_mN", "projection_change_left_mN",
                                 "projection_change_right_mN"))
                logged = partial(queries, writer=writer, phase=args.split)
                replay(folder, args.output, logged, tables)


if __name__ == "__main__":
    main()
