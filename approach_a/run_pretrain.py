"""Pretrain on train folds, then compare two matched downstream initialization arms."""
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from approach_a.run_consistency import main

if __name__=='__main__':
    main(study='pretrain')
