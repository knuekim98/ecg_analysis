"""Reuse seed 42; train one shared online/EMA trajectory per new seed."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[3]))
from ecg.beat.repeat_study import main

if __name__=='__main__':
    main(study='ema')
