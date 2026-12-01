from functools import partial
from pathlib import Path
import argparse
import sys
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[3]))
from ecg.beat.train import main
from experiments.active.input_resolution.model import ResolutionModel,MODEL_NAMES,WEIGHTS,resolution_settings
from experiments.active.input_resolution.data import build_resolution_loaders

if __name__=='__main__':
    parser=argparse.ArgumentParser(add_help=False)
    parser.add_argument('--model',choices=MODEL_NAMES,default=MODEL_NAMES[0])
    args,_=parser.parse_known_args()
    torch.set_num_threads(4)
    main(ResolutionModel,MODEL_NAMES,'hz',WEIGHTS,
         loader_builder=partial(build_resolution_loaders,arm=resolution_settings(args.model)['arm']))
