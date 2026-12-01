"""Train the context comparison with unchanged two-view BCE + JS."""
from pathlib import Path
import sys
import torch
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from ecg.beat.train import main
from experiments.active.extended_context.model import ContextModel, MODEL_NAMES, WEIGHTS

from experiments.active.extended_context.data import build_context_loaders

if __name__ == '__main__':
    torch.set_num_threads(4)
    main(ContextModel, MODEL_NAMES, family='context', pair_weights=WEIGHTS, loader_builder=build_context_loaders)
