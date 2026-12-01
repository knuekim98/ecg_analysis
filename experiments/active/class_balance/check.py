"""Replay weights and evaluate matched crop offsets on the saved internal fold."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from ecg.beat.check_alignment import main
from experiments.active.class_balance.model import BalanceModel, MODEL_NAMES

if __name__ == '__main__':
    main(BalanceModel, MODEL_NAMES, family='balance')
