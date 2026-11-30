"""Fold-9 single-view and matched-token shift checks for pretrained/random encoders."""
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from approach_a.check_alignment import main
from approach_a.pretrain import PretrainModel, MODEL_NAMES

if __name__=='__main__':
    main(PretrainModel,MODEL_NAMES,family='pretrain')
