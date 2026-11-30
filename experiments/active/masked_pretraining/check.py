"""Fold-9 single-view and matched-token shift checks for pretrained/random encoders."""
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[3]))
from ecg.beat.check_alignment import main
from experiments.active.masked_pretraining.model import PretrainModel, MODEL_NAMES

if __name__=='__main__':
    main(PretrainModel,MODEL_NAMES,family='pretrain')
