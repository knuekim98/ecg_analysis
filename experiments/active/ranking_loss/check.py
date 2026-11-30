"""Replay saved weights and compare identical shifted tokens on the saved fold."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from ecg.beat.check_alignment import main
from experiments.active.ranking_loss.model import RankingModel, MODEL_NAMES

if __name__ == '__main__':
    main(RankingModel, MODEL_NAMES, family='rank')
