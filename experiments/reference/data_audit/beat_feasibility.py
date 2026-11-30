"""Pilot QRS tokenization audit; compares 100/500 Hz detections, not accuracy."""
import ast
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import wfdb
from wfdb.processing import xqrs_detect
from tqdm.auto import tqdm

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from ecg.baseline.cache_utils import load_signal_cache


def match_count(a, b, tolerance=8):
    """One-to-one chronological matching; tolerance is 80 ms at 100 Hz."""
    i, j, count = 0, 0, 0
    while i < len(a) and j < len(b):
        if abs(a[i] - b[j]) <= tolerance:
            count += 1
            i, j = i + 1, j + 1
        elif a[i] < b[j]:
            i += 1
        else:
            j += 1
    return count


def main():
    data = ROOT / "data/ptb-xl/1.0.3"
    metadata = pd.read_csv(data / "ptbxl_database.csv", index_col="ecg_id")
    statements = pd.read_csv(data / "scp_statements.csv", index_col=0)
    mapping = statements.loc[statements.diagnostic.eq(1), "diagnostic_class"].dropna().to_dict()
    labeled = metadata.scp_codes.map(lambda s: bool(set(ast.literal_eval(s)).intersection(mapping)))
    train = metadata.loc[labeled & metadata.strat_fold.le(8)]
    val = metadata.loc[labeled & metadata.strat_fold.eq(9)]
    # Sampling is fixed before inspecting detector outputs or model predictions.
    sample = pd.concat([train.sample(n=128, random_state=42), val.sample(n=64, random_state=42)])
    raw = load_signal_cache(metadata, 100, ROOT / "data/cache")
    out = ROOT / "outputs/reference/data_audit/beat_feasibility"
    out.mkdir(parents=True, exist_ok=True)
    records, candidates, exceptions = [], {}, []
    for ecg_id, row in tqdm(sample.iterrows(), total=len(sample), desc="QRS pilot: 100 vs 500 Hz"):
        low = np.array(raw[metadata.index.get_loc(ecg_id), 1], dtype=np.float64)
        try:
            high, fields = wfdb.rdsamp(str(data / row.filename_hr), channels=[1])
            if fields["fs"] != 500 or fields["sig_name"][0].upper() != "II":
                raise ValueError("Unexpected 500 Hz lead metadata")
            q100 = xqrs_detect(low, fs=100, verbose=False)
            native500 = xqrs_detect(high[:, 0], fs=500, verbose=False)
            # This scaling is for fiducial detection only, never for model input.
            detection_signal = (high[:, 0] - high[:, 0].mean()) / (high[:, 0].std() + 1e-6)
            q500 = xqrs_detect(detection_signal, fs=500, verbose=False)
            projected = np.rint(q500 / 5).astype(int)
            matched = match_count(q100, projected)
            denominator = len(q100) + len(projected)
            agreement = 2 * matched / denominator if denominator else 0.0
            usable = projected[(projected >= 25) & (projected + 45 <= 1000)]
            records.append({"ecg_id": ecg_id, "split": "val" if row.strat_fold == 9 else "train",
                            "n_qrs_100": len(q100), "n_qrs_500": len(q500),
                            "n_qrs_500_native_mv": len(native500),
                            "cross_resolution_agreement": agreement,
                            "complete_beats_250ms_before_450ms_after": len(usable),
                            "HYP": int("HYP" in {mapping.get(c) for c in ast.literal_eval(row.scp_codes)})})
            candidates[str(ecg_id)] = {"qrs100": q100.tolist(), "qrs500": q500.tolist(),
                                       "projected_to_100hz": projected.tolist()}
        except (ValueError, OSError, IndexError) as error:
            exceptions.append({"ecg_id": ecg_id, "error": str(error)})
    frame = pd.DataFrame(records)
    if frame.empty:
        raise RuntimeError(f"No pilot detections available: {exceptions[:3]}")
    frame.to_csv(out / "detections.csv", index=False)
    (out / "qrs_candidates.json").write_text(json.dumps(candidates), encoding="utf-8")
    pd.DataFrame(exceptions, columns=["ecg_id", "error"]).to_csv(out / "exceptions.csv", index=False)
    summary = frame.groupby("split").agg(n=("ecg_id", "size"), median_qrs100=("n_qrs_100", "median"),
                                         median_qrs500=("n_qrs_500", "median"),
                                         median_agreement=("cross_resolution_agreement", "median"))
    lines = ["# Beat tokenization feasibility pilot", "",
             "Seed 42: 128 train and 64 validation records, sampled before inspecting results. No fold 10 records.",
             "Lead II is passed to WFDB XQRS at 100 Hz (native mV), and at 500 Hz with detector-only unit-SD scaling; the latter positions are projected to 100 Hz. Classification input scaling is unchanged.",
             "Native-mV 500-Hz detections are also retained as a control. Detector scaling was added after observing missing candidates in 10 of 128 training records.",
             "One-to-one matching tolerance is 80 ms. This measures cross-resolution consistency, not detection accuracy.",
             "", "```text", summary.to_string(), "```", "",
             f"Detector/file exceptions: {len(exceptions)} / {len(sample)}.",
             f"Native-mV 500 Hz: zero candidates in {int(frame.n_qrs_500_native_mv.eq(0).sum())} / {len(frame)} records.",
             f"Detector-scaled 500 Hz: zero candidates in {int(frame.n_qrs_500.eq(0).sum())} / {len(frame)} records.",
             f"Agreement below 0.90: {int(frame.cross_resolution_agreement.lt(.9).sum())} / {len(frame)}.",
             f"At least 3 complete 0.70-s beats using 500-Hz positions: {int(frame['complete_beats_250ms_before_450ms_after'].ge(3).sum())} / {len(frame)}.",
             "", "No expert peak annotations were used. Agreement and available window counts cannot establish that peaks are correct or that P/QRS/T information is fully covered.",
             "Beat windows are a feasibility choice; fixed-duration windows may crop waves at unusual rates. Preserve a full-signal branch and RR information in subsequent experiments.",
             "", "Detector documentation: https://wfdb.readthedocs.io/en/latest/processing.html#qrs-detectors", ""]
    examples = frame.sort_values(["cross_resolution_agreement", "ecg_id"]).head(3)
    fig, axes = plt.subplots(3, 1, figsize=(13, 7), sharex=True)
    for ax, (_, row) in zip(axes, examples.iterrows()):
        signal = raw[metadata.index.get_loc(int(row.ecg_id)), 1]
        peaks = candidates[str(int(row.ecg_id))]
        ax.plot(np.arange(1000) / 100, signal, lw=.7, label="Lead II (mV)")
        for key, color, label in [("qrs100", "tab:red", "100 Hz XQRS"),
                                  ("projected_to_100hz", "tab:green", "500 Hz XQRS, mapped")]:
            for i, peak in enumerate(peaks[key]):
                ax.axvline(peak / 100, color=color, alpha=.55, lw=.8, label=label if i == 0 else None)
        ax.set_title(f"ECG {int(row.ecg_id)} | cross-resolution agreement {row.cross_resolution_agreement:.3f}")
    axes[0].legend(loc="upper right", ncol=3)
    axes[-1].set_xlabel("Time (s)")
    fig.tight_layout()
    fig.savefig(out / "disagreement_examples.png", dpi=160)
    plt.close(fig)
    lines += ["![Disagreement examples](disagreement_examples.png)", ""]
    (out / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines[:17]))


if __name__ == "__main__":
    main()
