"""Predict Fin Ray forces and shapes for a validation or approved test split."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from threadpoolctl import threadpool_limits

from finray.cli import input_parser, inputs
from finray.data.protocol import DATA, ROOT, read
from finray.inference import replay


def main():
    parser = input_parser(__doc__)
    parser.add_argument("--checkpoint-dir", type=Path, help="Required for cups. Defaults to released sphere weights.")
    parser.add_argument("--split", choices=("validation", "test"), default="validation")
    parser.add_argument("--approve-test", action="store_true", help="Required for a test replay")
    args = parser.parse_args()
    if args.split == "test" and not args.approve_test:
        parser.error("Test replay requires --approve-test")
    if args.output.exists():
        parser.error("--output must be a new directory for each replay")
    settings, queries, tables = inputs(args, parser, inference=True)
    if settings.get("object_class") == "rigid_cup" and not args.checkpoint_dir:
        parser.error("Cup replay requires --checkpoint-dir from the trained cup run")
    if args.split == "test":
        settings = dict(settings, test_ids=read(DATA / "manifest.json")["split"]["test"])
    folder = args.checkpoint_dir or ROOT / "checkpoints" / "sphere" / f"seed_{args.seed}"
    with threadpool_limits(limits=1):
        replay(folder, args.output, queries, tables, settings, args.seed, split=args.split)


if __name__ == "__main__":
    main()
