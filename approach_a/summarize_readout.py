"""Compare fixed readout arms with paired patient confidence intervals."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from approach_a.summarize_consistency import main

if __name__ == "__main__":
    main(study="readout")
