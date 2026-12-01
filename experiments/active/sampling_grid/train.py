from functools import partial
from pathlib import Path
import argparse
import sys
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[3]))
from ecg.beat.train import main
from experiments.active.sampling_grid.model import GridModel,MODEL_NAMES,WEIGHTS,grid_settings
from experiments.active.sampling_grid.data import build_grid_loaders
if __name__=='__main__':
    parser=argparse.ArgumentParser(add_help=False);parser.add_argument('--model',choices=MODEL_NAMES,default=MODEL_NAMES[0]);args,_=parser.parse_known_args()
    torch.set_num_threads(4)
    main(GridModel,MODEL_NAMES,'grid',WEIGHTS,loader_builder=partial(build_grid_loaders,arm=grid_settings(args.model)['arm']))
