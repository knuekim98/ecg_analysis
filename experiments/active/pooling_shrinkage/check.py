from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from ecg.beat.check_alignment import main
from experiments.active.pooling_shrinkage.model import PoolingModel, MODEL_NAMES
if __name__ == '__main__':
    main(PoolingModel, MODEL_NAMES, 'pool')
