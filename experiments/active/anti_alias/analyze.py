"""CPU replay and paired robustness of the pre-specified anti-alias contrasts."""
import argparse
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[3]))
from ecg.beat.audit_study import audit

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint-dir',type=Path,required=True)
    parser.add_argument('--precision-dir',type=Path,help='Verified full GPU TF32/IEEE replay; retains both 2e-5 tolerances')
    args=parser.parse_args()
    audit(args.checkpoint_dir.resolve(),'alias',precision_dir=args.precision_dir)
