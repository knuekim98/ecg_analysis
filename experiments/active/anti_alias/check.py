"""Replay checkpoints and evaluate matched crop offsets."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from ecg.beat.check_alignment import main
from experiments.active.anti_alias.model import AntiAliasModel, MODEL_NAMES

if __name__ == '__main__':
    main(AntiAliasModel, MODEL_NAMES, family='alias')
