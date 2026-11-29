"""Apply the unchanged matched-token offsets to the five primary outputs."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from approach_a.check_alignment import main
from hierarchy.models import MODEL_NAMES, SubclassModel

if __name__ == "__main__":
    main(SubclassModel, MODEL_NAMES, family="hierarchy")
