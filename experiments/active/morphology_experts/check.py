from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from ecg.beat.check_alignment import main
from experiments.active.morphology_experts.model import ExpertModel, MODEL_NAMES
if __name__ == '__main__':
    main(ExpertModel, MODEL_NAMES, 'experts')
