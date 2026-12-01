from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[3]))
from ecg.beat.check_alignment import main
from experiments.active.sharpness.model import SharpnessModel,MODEL_NAMES
if __name__=='__main__':main(SharpnessModel,MODEL_NAMES,'sam')
