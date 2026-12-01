from functools import partial
from pathlib import Path
import argparse
import sys
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[3]))
from ecg.beat.check_alignment import main
from experiments.active.input_resolution.model import ResolutionModel,MODEL_NAMES
from experiments.active.input_resolution.data import build_resolution_loaders,ShiftedResolution

if __name__=='__main__':
    parser=argparse.ArgumentParser(add_help=False);parser.add_argument('--checkpoint',type=Path,required=True)
    args,_=parser.parse_known_args();state=torch.load(args.checkpoint,map_location='cpu')
    main(ResolutionModel,MODEL_NAMES,'hz',
         loader_builder=partial(build_resolution_loaders,arm=state['resolution']['arm']),
         shifted_dataset_class=ShiftedResolution)
