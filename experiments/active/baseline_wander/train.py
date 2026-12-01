from functools import partial
from pathlib import Path
import argparse
import sys
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[3]))
from ecg.beat.train import main
from experiments.active.baseline_wander.model import WanderModel,MODEL_NAMES,WEIGHTS,wander_settings
from experiments.active.baseline_wander.data import build_wander_loaders

if __name__=='__main__':
    parser=argparse.ArgumentParser(add_help=False)
    parser.add_argument('--model',choices=MODEL_NAMES,default=MODEL_NAMES[0])
    args,_=parser.parse_known_args()
    torch.set_num_threads(4)
    main(WanderModel,MODEL_NAMES,'wander',WEIGHTS,
         loader_builder=partial(build_wander_loaders,peak_mv=wander_settings(args.model)['peak_mv']))
