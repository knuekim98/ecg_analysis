"""Train both arms from scratch; select by the requested validation fold's BCE."""
from pathlib import Path
import sys
import torch
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from ecg.beat.train import main
from experiments.active.quantitative_features.data import build_feature_loaders
from experiments.active.quantitative_features.model import QuantModel, MODEL_NAMES, WEIGHTS

if __name__ == '__main__':
    torch.set_num_threads(4)
    main(QuantModel, MODEL_NAMES, family='quant', pair_weights=WEIGHTS, loader_builder=build_feature_loaders)
