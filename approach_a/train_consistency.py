"""Train one of the pre-specified two-view consistency arms."""
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from approach_a.consistency import ConsistencyModel, MODEL_NAMES
from approach_a.train import main

if __name__ == "__main__":
    torch.set_num_threads(4)
    main(ConsistencyModel, MODEL_NAMES, family="consistency")
