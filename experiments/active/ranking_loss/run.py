"""Run the two pre-specified ranking arms and validation checks."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from ecg.beat.run_study import main

if __name__ == '__main__':
    main(study='rank')
