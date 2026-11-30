"""Aggregate the fixed ranking study and optionally replay checkpoints."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[3]))
from ecg.beat.reproduce_study import main, summarize, seed_patient_bootstrap

if __name__=='__main__':
    main(study='rank')
