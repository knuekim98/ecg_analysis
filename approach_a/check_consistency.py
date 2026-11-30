"""Original and matched-token crop-offset evaluation, with one view at inference."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from approach_a.check_alignment import main
from approach_a.consistency import ConsistencyModel, MODEL_NAMES

if __name__ == "__main__":
    main(ConsistencyModel, MODEL_NAMES, family="consistency")
