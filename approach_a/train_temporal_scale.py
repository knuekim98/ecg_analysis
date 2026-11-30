"""Train one temporal-scale control/candidate with the unchanged A training loop."""
from pathlib import Path
import sys
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from approach_a.temporal_scale import TemporalScaleModel, MODEL_NAMES
from approach_a.train import main


if __name__ == "__main__":
    torch.set_num_threads(4)
    main(TemporalScaleModel, MODEL_NAMES, family="scale")
