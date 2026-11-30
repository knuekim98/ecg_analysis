"""Apply the same fixed-weight matched-token offsets to the lead models."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from ecg.beat.check_alignment import main
from experiments.archive.lead_geometry.models import LeadBeatModel, MODEL_NAMES


if __name__ == "__main__":
    main(LeadBeatModel, MODEL_NAMES, family="b")
