"""Replay context checkpoints and measure three paired robustness contrasts."""
import argparse
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[3]))
from ecg.beat.audit_study import audit

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint-dir',type=Path,required=True)
    args=parser.parse_args()
    audit(args.checkpoint_dir.resolve(),'context')
