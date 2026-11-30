"""Train the pre-specified template morphology comparison."""
from pathlib import Path
import sys
import torch
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from ecg.beat.train import main
from experiments.active.template_morphology.model import TemplateModel, MODEL_NAMES, WEIGHTS

if __name__ == '__main__':
    torch.set_num_threads(4)
    main(TemplateModel, MODEL_NAMES, family='template', pair_weights=WEIGHTS)
