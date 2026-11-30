"""Original and matched-token crop-offset validation for the readout study."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from approach_a.check_alignment import main
from approach_a.readout import ReadoutModel, MODEL_NAMES

if __name__ == "__main__":
    main(ReadoutModel, MODEL_NAMES, family="readout")
