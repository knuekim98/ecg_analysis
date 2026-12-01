from pathlib import Path
import sys
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[3]))
from ecg.beat.train import main
from experiments.active.sharpness.model import SharpnessModel,MODEL_NAMES,WEIGHTS
from experiments.active.sharpness.step import epoch_loss
if __name__=='__main__':
    torch.set_num_threads(4)
    main(SharpnessModel,MODEL_NAMES,'sam',WEIGHTS,training_epoch=epoch_loss)
