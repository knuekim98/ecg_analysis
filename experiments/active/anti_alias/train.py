"""Train the fixed downsampling comparison with unchanged two-view BCE + JS."""
from pathlib import Path
import sys
import torch
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from ecg.beat.train import main
from experiments.active.anti_alias.model import AntiAliasModel, MODEL_NAMES, WEIGHTS

if __name__ == '__main__':
    torch.set_num_threads(4)
    main(AntiAliasModel, MODEL_NAMES, family='alias', pair_weights=WEIGHTS)
