"""Replay and crop sensitivity on internal fold 8; fixed whole-record features."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from ecg.beat.check_alignment import main
from experiments.active.quantitative_features.data import build_feature_loaders
from experiments.active.quantitative_features.model import QuantModel, MODEL_NAMES

if __name__ == '__main__':
    main(QuantModel, MODEL_NAMES, family='quant', loader_builder=build_feature_loaders)
