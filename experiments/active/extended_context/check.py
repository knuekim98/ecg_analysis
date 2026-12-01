"""Replay checkpoints and evaluate matched crop offsets."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from ecg.beat.check_alignment import main
from experiments.active.extended_context.model import ContextModel, MODEL_NAMES

from experiments.active.extended_context.data import build_context_loaders, ShiftedContext

if __name__ == '__main__':
    main(ContextModel, MODEL_NAMES, family='context', loader_builder=build_context_loaders, shifted_dataset_class=ShiftedContext)
