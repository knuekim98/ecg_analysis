"""Validate the frozen encoder-depth checkpoints under matched crop shifts."""
from pathlib import Path
import sys
import torch
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from ecg.beat.check_alignment import main
from experiments.active.encoder_depth.model import DepthModel, MODEL_NAMES

if __name__ == '__main__':
    torch.set_num_threads(4)
    main(DepthModel, MODEL_NAMES, family='depth')
