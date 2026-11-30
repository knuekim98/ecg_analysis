"""Fixed-checkpoint crop robustness for temporal-scale models; validation only."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from experiments.archive.temporal_scale.model import TemporalScaleModel, MODEL_NAMES
from ecg.beat.check_alignment import main


if __name__ == "__main__":
    main(TemporalScaleModel, MODEL_NAMES, family="scale")
