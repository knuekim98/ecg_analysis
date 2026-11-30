"""Train the fixed readout study with two supervised crops and JS weight 1."""
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from approach_a.readout import ReadoutModel, MODEL_NAMES, WEIGHTS
from approach_a.train import main

if __name__ == "__main__":
    torch.set_num_threads(4)
    main(ReadoutModel, MODEL_NAMES, family="readout", pair_weights=WEIGHTS)
