from pathlib import Path
import sys
import torch
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from ecg.beat.train import main
from experiments.active.representation_mixup.model import MixupModel, MODEL_NAMES, WEIGHTS
if __name__ == '__main__':
    torch.set_num_threads(4)
    main(MixupModel, MODEL_NAMES, 'mix', WEIGHTS)
