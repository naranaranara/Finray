"""Score a saved Fin Ray replay against SOFA."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from pgr.evaluation.metrics import main


if __name__ == "__main__":
    main()
