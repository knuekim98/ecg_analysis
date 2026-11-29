"""Evaluate saved lead models on fold 9, using their saved scale and QRS hash."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from approach_a.evaluate import main
from approach_b.models import LeadBeatModel


if __name__ == "__main__":
    main(LeadBeatModel)
