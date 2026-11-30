from pathlib import Path
import sys
import torch
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from ecg.beat.check_alignment import main
from experiments.active.weight_averaging.model import AverageModel, DECAY_MODEL_NAMES

if __name__=='__main__':
    torch.set_num_threads(4)
    main(AverageModel, DECAY_MODEL_NAMES, family='ema')
