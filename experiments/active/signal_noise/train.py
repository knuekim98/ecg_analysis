from functools import partial
from pathlib import Path
import argparse
import sys
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[3]))
from ecg.beat.train import main
from experiments.active.signal_noise.model import NoiseModel,MODEL_NAMES,WEIGHTS,noise_settings
from experiments.active.signal_noise.data import build_noise_loaders

if __name__=='__main__':
    parser=argparse.ArgumentParser(add_help=False)
    parser.add_argument('--model',choices=MODEL_NAMES,default=MODEL_NAMES[0])
    args,_=parser.parse_known_args()
    torch.set_num_threads(4)
    main(NoiseModel,MODEL_NAMES,'noise',WEIGHTS,
         loader_builder=partial(build_noise_loaders,std_mv=noise_settings(args.model)['std_mv']))
