"""Train matched JS objectives, selecting by original-window validation BCE."""
from pathlib import Path
import sys
import torch
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from ecg.beat.train import main
from experiments.active.ranking_loss.model import RankingModel, MODEL_NAMES, WEIGHTS

if __name__ == '__main__':
    torch.set_num_threads(4)
    main(RankingModel, MODEL_NAMES, family='rank', pair_weights=WEIGHTS)
