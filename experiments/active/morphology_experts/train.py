from pathlib import Path
import sys
import torch
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from ecg.beat.train import main
from experiments.active.morphology_experts.model import ExpertModel, MODEL_NAMES, WEIGHTS
if __name__ == '__main__':
    torch.set_num_threads(4)
    main(ExpertModel, MODEL_NAMES, 'experts', WEIGHTS)
