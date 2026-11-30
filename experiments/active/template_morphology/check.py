"""Evaluate fixed template models under matched crop offsets on fold 9."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from ecg.beat.check_alignment import main
from experiments.active.template_morphology.model import TemplateModel, MODEL_NAMES

if __name__ == '__main__':
    main(TemplateModel, MODEL_NAMES, family='template')
