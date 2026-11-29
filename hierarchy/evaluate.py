"""Evaluate the five primary outputs on fold 9, using the saved normalization."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from approach_a.evaluate import main
from hierarchy.models import SubclassModel

if __name__ == "__main__":
    main(SubclassModel)
