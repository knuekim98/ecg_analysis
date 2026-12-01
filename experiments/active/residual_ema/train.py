"""Train the residual/EMA factorial comparison with unchanged two-view BCE + JS."""
from pathlib import Path
import sys
import torch
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from ecg.beat.train import main
from experiments.active.residual_ema.model import CombinedModel, MODEL_NAMES, WEIGHTS

if __name__ == '__main__':
    torch.set_num_threads(4)
    main(CombinedModel, MODEL_NAMES, family='combo', pair_weights=WEIGHTS)
