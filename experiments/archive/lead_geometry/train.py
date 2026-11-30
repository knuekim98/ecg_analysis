"""Train lead models with the established folds, scaling, jitter, BCE and tqdm."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from ecg.beat.train import main
from experiments.archive.lead_geometry.models import LeadBeatModel, MODEL_NAMES


if __name__ == "__main__":
    main(LeadBeatModel, MODEL_NAMES, family="b")
