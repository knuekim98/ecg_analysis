"""Train one JS trajectory and export online/EMA checkpoints."""
from pathlib import Path
import sys
import torch
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from ecg.beat.train import main
from experiments.active.weight_averaging.model import AverageModel, MODEL_NAMES, WEIGHTS

if __name__=='__main__':
    torch.set_num_threads(4)
    main(AverageModel, MODEL_NAMES, family='ema', pair_weights=WEIGHTS)
