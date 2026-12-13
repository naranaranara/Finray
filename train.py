"""Train a Fin Ray checkpoint using the PGR shape loss."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from threadpoolctl import threadpool_limits
from pgr.data.protocol import read
from pgr.cli import input_parser, inputs
from pgr.training import trainer as training


def main():
    parser = input_parser(__doc__)
    parser.add_argument("--init-dir", required=True, type=Path, help="Matched step-zero initialization")
    parser.add_argument("--projection-training", choices=("on", "off"), default="on",
                        help="off trains the comparison arm: Z balance only, full projection at inference")
    parser.add_argument("--split-tail", action="store_true",
                        help="Train with four shared blocks and separate two-block force and pose tails")
    parser.add_argument("--arm", default="G_equilibrium_quadratic_full", help="Label stored in setup.json")
    parser.add_argument("--sag-profile", type=Path,
                        help="Training-only JSON with time_s and fraction for unloaded sag. Stored in checkpoint.")
    parser.add_argument("--checkpoints", help="Comma-separated update schedule overriding 4200,14000,28000,42000 (smoke tests)")
    args = parser.parse_args()
    if args.checkpoints:
        training.CHECKPOINTS = tuple(int(x) for x in args.checkpoints.split(","))
        if list(training.CHECKPOINTS) != sorted(set(training.CHECKPOINTS)) or training.CHECKPOINTS[0] < 1:
            parser.error("--checkpoints must be increasing positive updates")
    settings, queries, tables = inputs(args, parser, project_in_training=args.projection_training == "on")
    with threadpool_limits(limits=1):
        training.train(args.seed, args.output, args.init_dir, queries, tables, settings=settings,
                       arm=args.arm, tables_manifest=args.tables_manifest,
                       projection_training=args.projection_training, quadratic=args.quadratic,
                       split_tail=args.split_tail,
                       sag_profile=read(args.sag_profile) if args.sag_profile else None)


if __name__ == "__main__":
    main()
