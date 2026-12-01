"""Compare paired predictions on internal fold 8."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from ecg.beat.summarize_study import main

if __name__ == '__main__':
    main(study='balance')
