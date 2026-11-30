"""Score one step-2 arm's 42,000-update validation replay with the frozen contact benchmark and grasp task."""

from pathlib import Path
import sys

OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(OUT.parent / "finray_label_curve"))
from score_curve import score_validation  # noqa: E402

if __name__ == "__main__":
    score_validation(OUT / sys.argv[1], 42000, 4)
    print("done", sys.argv[1], flush=True)
