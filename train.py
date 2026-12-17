"""Train a Fin Ray checkpoint using the PGR shape loss."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from threadpoolctl import threadpool_limits
from finray.cli import input_parser, inputs
from finray.training import train


def main():
    parser = input_parser(__doc__)
    parser.add_argument("--init-dir", type=Path, help="Matched step-zero initialization")
    parser.add_argument("--resume", type=int, default=0, help="Continue a saved update from --output")
    args = parser.parse_args()
    if bool(args.init_dir) == bool(args.resume):
        parser.error("Choose --init-dir for a new run or --resume for a saved training step")
    settings, queries, tables = inputs(args, parser)
    with threadpool_limits(limits=1):
        train(args.seed, args.output, args.init_dir, queries, tables, settings, start=args.resume)


if __name__ == "__main__":
    main()
