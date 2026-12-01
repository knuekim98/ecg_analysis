from functools import partial
from pathlib import Path
import argparse
import sys
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[3]))
from ecg.beat.train import main
from experiments.active.annotation_weighting.model import ConfidenceModel,MODEL_NAMES,WEIGHTS
from experiments.active.annotation_weighting.data import build_confidence_loaders
if __name__=='__main__':
    parser=argparse.ArgumentParser(add_help=False);parser.add_argument('--model',choices=MODEL_NAMES,default=MODEL_NAMES[0])
    args,_=parser.parse_known_args();torch.set_num_threads(4)
    main(ConfidenceModel,MODEL_NAMES,'confidence',WEIGHTS,loader_builder=partial(build_confidence_loaders,name=args.model))
