"""Fixed-checkpoint crop robustness for temporal-scale models; validation only."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from approach_a.temporal_scale import TemporalScaleModel, MODEL_NAMES
from approach_a.check_alignment import main


if __name__ == "__main__":
    main(TemporalScaleModel, MODEL_NAMES, family="scale")
