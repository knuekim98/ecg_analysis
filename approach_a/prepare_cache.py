"""Build a resumable QRS index cache locally; never train a model."""
import os
for variable in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"]:
    os.environ[variable] = "1"

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import wfdb
from tqdm.auto import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from approach_a.cache import PEAK_FILE, ROOT, load_peak_cache, peak_manifest, read_metadata
from approach_a.tokenization import complete_mask, detect_qrs


def process_record(job):
    ecg_id, path = job
    try:
        signal, fields = wfdb.rdsamp(path, channels=[1, 7, 10])
        if (fields["fs"] != 500 or fields["sig_name"] != ["II", "V2", "V5"]
                or fields["units"] != ["mV"] * 3):
            raise ValueError("Unexpected waveform units, leads or sampling rate")
        result = detect_qrs(signal)
        qrs = result["qrs500"]
        support = (result["support"] if np.array_equal(qrs, result["consensus"])
                   else np.ones(len(qrs), dtype=np.int8))
        record = {"qrs500": qrs.tolist(), "support": support.tolist(), "source": result["source"],
                  "n_complete": int(complete_mask(qrs).sum())}
    except (OSError, ValueError, FloatingPointError) as error:
        # Keep the ECG in training/evaluation with an explicit missing-local-input flag.
        record = {"qrs500": [], "support": [], "source": "detector_error", "n_complete": 0,
                  "error": str(error)}
    return str(ecg_id), record


def save_partial(path, cache):
    writing = path.with_suffix(".writing.json")
    writing.write_text(json.dumps(cache, separators=(",", ":")), encoding="utf-8")
    writing.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data/ptb-xl/1.0.3")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "data/cache")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    metadata, frame, _ = read_metadata(args.data_dir)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    target = args.output_dir / PEAK_FILE
    partial = target.with_suffix(".partial.json")
    manifest = peak_manifest(metadata, frame)
    if target.exists():
        cache = load_peak_cache(target, metadata, frame)
    else:
        cache = {"manifest": manifest, "wfdb_version": wfdb.__version__, "records": {}}
        if partial.exists():
            cache = json.loads(partial.read_text(encoding="utf-8"))
            if cache["manifest"] != manifest or cache["wfdb_version"] != wfdb.__version__:
                raise ValueError("Partial cache has another configuration/version; choose a new output folder")
        jobs = [(i, str(args.data_dir / row.filename_hr)) for i, row in frame.iterrows()
                if str(i) not in cache["records"]]
        print(f"QRS cache: {len(frame)} train/val records, {len(jobs)} remaining, workers={args.workers}", flush=True)
        try:
            with ProcessPoolExecutor(max_workers=args.workers) as executor:
                for index, (ecg_id, record) in enumerate(tqdm(
                        executor.map(process_record, jobs, chunksize=8), total=len(jobs), desc="Caching QRS"), 1):
                    cache["records"][ecg_id] = record
                    if index % 256 == 0:
                        save_partial(partial, cache)
        finally:
            save_partial(partial, cache)
        load_peak_cache(partial, metadata, frame)
        partial.replace(target)

    quality = pd.DataFrame.from_dict(cache["records"], orient="index")
    quality.index.name = "ecg_id"
    quality[[c for c in ["source", "n_complete", "error"] if c in quality]].to_csv(
        target.with_name(target.stem + "_quality.csv"))
    print(quality.source.value_counts().to_string())
    print("Records without complete windows:", int(quality.n_complete.eq(0).sum()))
    print(f"Upload this file to Drive's ecg_data/cache: {target}", flush=True)


if __name__ == "__main__":
    main()
