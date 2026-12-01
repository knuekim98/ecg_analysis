"""Train uniform and bounded BCE arms with unchanged JS and unweighted validation."""
from pathlib import Path
import sys
import torch
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from ecg.beat.train import main
from experiments.active.class_balance.model import BalanceModel, MODEL_NAMES, WEIGHTS

if __name__ == '__main__':
    torch.set_num_threads(4)
    main(BalanceModel, MODEL_NAMES, family='balance', pair_weights=WEIGHTS)
