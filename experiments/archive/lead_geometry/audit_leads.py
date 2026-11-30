"""Measure physical-unit reconstruction residuals on train/validation only."""
import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from tqdm.auto import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from ecg.beat.cache import ROOT, read_metadata
from experiments.archive.lead_geometry.models import INDEPENDENT_INDICES, RECONSTRUCTION
from ecg.baseline.cache_utils import LEADS, load_signal_cache


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data/ptb-xl/1.0.3")
    parser.add_argument("--cache-dir", type=Path, default=ROOT / "data/cache")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs/archive/lead_geometry/stage1_audit")
    args = parser.parse_args()
    metadata, frame, _ = read_metadata(args.data_dir)
    raw = load_signal_cache(metadata, 100, args.cache_dir)
    indices = metadata.index.get_indexer(frame.index)
    matrix = np.asarray(RECONSTRUCTION, dtype=np.float64)
    parts = []
    for start in tqdm(range(0, len(frame), 128), desc="Lead reconstruction audit", mininterval=1):
        signal = np.asarray(raw[indices[start:start + 128]], dtype=np.float64)
        if not np.isfinite(signal).all():
            raise ValueError("Non-finite physical-unit signal")
        restored = matrix @ signal[:, INDEPENDENT_INDICES, :]
        if not np.array_equal(restored[:, INDEPENDENT_INDICES], signal[:, INDEPENDENT_INDICES]):
            raise ValueError("Reconstruction changed an independent lead")
        error = np.sqrt(np.square(signal[:, 2:6] - restored[:, 2:6]).mean(axis=-1))
        sd = signal[:, 2:6].std(axis=-1)
        records = frame.iloc[start:start + len(signal)]
        part = pd.DataFrame({"ecg_id": records.index, "split": np.where(records.strat_fold.le(8), "train", "val")})
        for k, lead in enumerate(LEADS[2:6]):
            part[lead + "_rms_mv"] = error[:, k]
            part[lead + "_relative_sd"] = error[:, k] / np.maximum(sd[:, k], 1e-8)
            part[lead + "_near_constant"] = sd[:, k] < 1e-8
        parts.append(part)
    records = pd.concat(parts, ignore_index=True)
    summary = []
    for split, group in records.groupby("split", sort=False):
        for lead in LEADS[2:6]:
            relative = group.loc[~group[lead + "_near_constant"], lead + "_relative_sd"]
            summary.append({"split": split, "lead": lead, "records": len(group),
                "rms_mv_median": group[lead + "_rms_mv"].median(),
                "rms_mv_p95": group[lead + "_rms_mv"].quantile(.95),
                "relative_sd_median": relative.median(), "relative_sd_p95": relative.quantile(.95),
                "near_constant": int(group[lead + "_near_constant"].sum())})
    args.output_dir.mkdir(parents=True, exist_ok=True)
    records.to_csv(args.output_dir / "per_record.csv", index=False)
    pd.DataFrame(summary).to_csv(args.output_dir / "summary.csv", index=False)
    print(pd.DataFrame(summary).to_string(index=False))


if __name__ == "__main__":
    main()
