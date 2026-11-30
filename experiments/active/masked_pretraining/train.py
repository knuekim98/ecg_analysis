"""Compare random versus masked-pretrained initialization with the same JS fine-tuning."""
from pathlib import Path
import sys

import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[3]))
from experiments.active.masked_pretraining.model import PretrainModel, MODEL_NAMES, WEIGHTS
from ecg.beat.train import main

if __name__=='__main__':
    torch.set_num_threads(4)
    main(PretrainModel,MODEL_NAMES,family='pretrain',pair_weights=WEIGHTS)
