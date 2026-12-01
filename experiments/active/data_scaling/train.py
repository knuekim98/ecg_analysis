from functools import partial
from pathlib import Path
import argparse
import sys
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[3]))
from ecg.beat.train import main
from experiments.active.data_scaling.model import ScalingModel,MODEL_NAMES,WEIGHTS,FRACTIONS
from experiments.active.data_scaling.data import build_scaling_loaders
if __name__=='__main__':
    parser=argparse.ArgumentParser(add_help=False);parser.add_argument('--model',choices=MODEL_NAMES,default=MODEL_NAMES[0])
    args,_=parser.parse_known_args();torch.set_num_threads(4)
    main(ScalingModel,MODEL_NAMES,'curve',WEIGHTS,loader_builder=partial(build_scaling_loaders,fraction=FRACTIONS[args.model]))
