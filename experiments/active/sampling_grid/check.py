from functools import partial
from pathlib import Path
import argparse
import sys
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[3]))
from ecg.beat.check_alignment import main
from experiments.active.sampling_grid.model import GridModel,MODEL_NAMES
from experiments.active.sampling_grid.data import build_grid_loaders,ShiftedGrid
if __name__=='__main__':
    parser=argparse.ArgumentParser(add_help=False);parser.add_argument('--checkpoint',type=Path,required=True);args,_=parser.parse_known_args()
    state=torch.load(args.checkpoint,map_location='cpu')
    main(GridModel,MODEL_NAMES,'grid',loader_builder=partial(build_grid_loaders,arm=state['sampling_grid']['arm']),shifted_dataset_class=ShiftedGrid)
