"""Pack physical-unit PTB-XL records locally; upload .npy and .json to Drive."""
import argparse
from pathlib import Path

import pandas as pd

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from ecg.baseline.cache_utils import prepare_signal_cache

DATA_DIR = Path(__file__).resolve().parents[2] / "data/ptb-xl/1.0.3"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--output-dir", type=Path, default=Path("data/cache"))
    parser.add_argument("--sampling-rate", type=int, choices=[100, 500], default=100)
    args = parser.parse_args()

    metadata = pd.read_csv(args.data_dir / "ptbxl_database.csv", index_col="ecg_id")
    cache_path = prepare_signal_cache(metadata, args.data_dir, args.sampling_rate, args.output_dir)
    print(f"Cache ready: {cache_path}")
    print(f"Upload metadata too: {cache_path.with_suffix('.json')}")


if __name__ == "__main__":
    main()
