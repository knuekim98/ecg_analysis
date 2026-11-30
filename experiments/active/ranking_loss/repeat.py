"""Repeat the fixed ranking study at seeds 43/44, reusing seed 42."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[3]))
from ecg.beat.repeat_study import main, SEEDS, TRAINING_FILES, file_hashes, preserve_reference, unchanged_training_source

if __name__=='__main__':
    main(study='rank')
