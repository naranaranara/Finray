"""Predict Fin Ray forces and shapes for a validation or approved test split."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from functools import partial
from threadpoolctl import threadpool_limits

from pgr.cli import input_parser, inputs
from pgr.data.protocol import DATA, ROOT, SPHERE_CONFIG, read
from pgr.inference.replay import replay as replay_checkpoint


def main():
    parser = input_parser(__doc__)
    parser.add_argument("--checkpoint-dir", type=Path, help="Required for cups. Defaults to the released sphere weights.")
    parser.add_argument("--update", type=int, help="Checkpoint update (default 42000)")
    parser.add_argument("--cup-decoder", choices=("point", "mesh"),
                        help="Cup contact at inference. Use point (default) or the original mesh-only baseline.")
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
    if args.split == "test" and not args.approve_test:
        parser.error("Test replay requires --approve-test")
    settings, queries, tables = inputs(args, parser)
    if args.split == "test":
        settings = dict(settings, test_ids=read(DATA / "manifest.json")["split"]["test"])
    cup = settings.get("object_class") == "rigid_cup"
    if args.cup_decoder and not cup:
        parser.error("--cup-decoder requires a cup dataset protocol")
    if cup and not args.checkpoint_dir:
        parser.error("Cup replay requires --checkpoint-dir from the trained cup run")
    release_options = args.release_residual or args.settling_table or args.static_sag or args.closing_table
    release = read(SPHERE_CONFIG / "release.json")
    with threadpool_limits(limits=1):
        if args.output.exists():
            parser.error("--output must be a new directory for each replay")
        folder = args.checkpoint_dir or ROOT / "checkpoints" / "sphere" / f"seed_{args.seed}"
        update = args.update or release["updates"]
        if update == release["updates"] and args.object_surfaces is None and not cup:
            seal = f"update_{update:06d}.json"
            published = ROOT / "checkpoints" / "sphere" / f"seed_{args.seed}" / seal
            is_release = read(folder / seal)["checkpoint_sha256"] == read(published)["checkpoint_sha256"]
        else:
            is_release = False
        if release_options and not is_release:
            parser.error("Released sphere options require the published weights and original object geometry")
        if is_release:
            queries = partial(queries, release_residual=args.release_residual or release["residual_rule"],
                              settling_table=args.settling_table, closing_table=args.closing_table,
                              static_sag=args.static_sag)
        elif cup and args.cup_decoder != "mesh":
            if args.object_surfaces or args.quadratic != "on":
                parser.error("Select --cup-decoder mesh for custom surfaces or the linear ablation")
            tables = partial(tables, point_contact=True)
            queries = partial(queries, cup_supported=True)
        replay = partial(replay_checkpoint, update=update, settings=settings, split=args.split,
                         expected_seed=args.seed)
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
