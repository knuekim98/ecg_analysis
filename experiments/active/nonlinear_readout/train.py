"""Train the fixed readout comparison with unchanged two-view BCE + JS."""
from pathlib import Path
import sys
import torch
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from ecg.beat.train import main
from experiments.active.nonlinear_readout.model import ReadoutModel, MODEL_NAMES, WEIGHTS

if __name__ == '__main__':
    torch.set_num_threads(4)
    main(ReadoutModel, MODEL_NAMES, family='head', pair_weights=WEIGHTS)
