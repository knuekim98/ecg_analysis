from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[3]))
from ecg.beat.check_alignment import main
from experiments.active.latent_pretraining.model import LatentModel,MODEL_NAMES
if __name__=='__main__':main(LatentModel,MODEL_NAMES,'ssl')
