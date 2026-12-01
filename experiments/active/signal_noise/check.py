from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[3]))
from ecg.beat.check_alignment import main
from experiments.active.signal_noise.model import NoiseModel,MODEL_NAMES
if __name__=='__main__':main(NoiseModel,MODEL_NAMES,'noise')
