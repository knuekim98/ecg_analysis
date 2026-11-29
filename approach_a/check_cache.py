"""Verify all train/validation windows and summarize coverage without fitting models."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from tqdm.auto import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from approach_a.cache import PEAK_FILE, ROOT, load_peak_cache, read_metadata
from approach_a.tokenization import extract_windows
from baseline.cache_utils import load_signal_cache


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data/ptb-xl/1.0.3")
    parser.add_argument("--cache-dir", type=Path, default=ROOT / "data/cache")
    args = parser.parse_args()
    metadata, frame, _ = read_metadata(args.data_dir)
    cache = load_peak_cache(args.cache_dir / PEAK_FILE, metadata, frame)
    signals = load_signal_cache(metadata, 100, args.cache_dir)
    indices = metadata.index.get_indexer(frame.index)
    rows = []
    for (ecg_id, row), index in tqdm(zip(frame.iterrows(), indices), total=len(frame), desc="Verifying windows"):
        record = cache["records"][str(ecg_id)]
        # Scale 1 leaves mV unchanged; this check verifies slicing, timing and shape only.
        token = extract_windows(signals[index], record["qrs500"], 1.0)
        n = len(token["beats"])
        if n != record["n_complete"] or token["beats"].shape != (n, 12, 80):
            raise ValueError(f"Token/cache mismatch: {ecg_id}")
        if not np.isfinite(token["timing"]).all():
            raise ValueError(f"Invalid timing: {ecg_id}")
        rows.append({"split": "train" if row.strat_fold <= 8 else "val",
                     "source": record["source"], "n_complete": n})
    quality = pd.DataFrame(rows)
    summary = {"records": len(frame), "wfdb_version": cache["wfdb_version"], "by_split": {}}
    for name, group in quality.groupby("split"):
        summary["by_split"][name] = {"records": len(group), "source_counts": group.source.value_counts().to_dict(),
            "total_windows": int(group.n_complete.sum()), "median_windows": float(group.n_complete.median()),
            "min_windows": int(group.n_complete.min()), "max_windows": int(group.n_complete.max()),
            "zero_windows": int(group.n_complete.eq(0).sum()), "fewer_than_three": int(group.n_complete.lt(3).sum())}
    path = args.cache_dir / "ptbxl_qrs500_consensus_v1_summary.json"
    path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
