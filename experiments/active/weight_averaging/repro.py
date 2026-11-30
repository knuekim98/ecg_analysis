"""Aggregate the paired EMA seeds or replay their checkpoints."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[3]))
from ecg.beat.reproduce_study import main

if __name__=='__main__':
    main(study='ema')
