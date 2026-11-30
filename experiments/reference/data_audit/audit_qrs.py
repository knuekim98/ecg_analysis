"""Check detector choices and token extraction on the frozen 192-record pilot."""
import ast
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import wfdb
from tqdm.auto import tqdm

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from ecg.beat.tokenization import (BEFORE, AFTER, complete_mask, detect_qrs,
                                    detect_standardized, extract_windows, uniform_control)
from ecg.baseline.cache_utils import load_signal_cache
from ecg.baseline.normalization import fit_train_rms


def agreement(a, b, tolerance=8):
    i, j, matches = 0, 0, 0
    while i < len(a) and j < len(b):
        if abs(a[i] - b[j]) <= tolerance:
            matches += 1
            i, j = i + 1, j + 1
        elif a[i] < b[j]:
            i += 1
        else:
            j += 1
    return 2 * matches / (len(a) + len(b)) if len(a) + len(b) else 0.0


def main():
    data = ROOT / "data/ptb-xl/1.0.3"
    metadata = pd.read_csv(data / "ptbxl_database.csv", index_col="ecg_id")
    statements = pd.read_csv(data / "scp_statements.csv", index_col=0)
    codes = set(statements.index[statements.diagnostic.eq(1) & statements.diagnostic_class.notna()])
    labeled = metadata.scp_codes.map(lambda s: bool(set(ast.literal_eval(s)).intersection(codes)))
    eligible_train = metadata.loc[labeled & metadata.strat_fold.le(8)]
    train = eligible_train.sample(n=128, random_state=42)
    val = metadata.loc[labeled & metadata.strat_fold.eq(9)].sample(n=64, random_state=42)
    sample = pd.concat([train, val])
    raw = load_signal_cache(metadata, 100, ROOT / "data/cache")
    scale = fit_train_rms(raw, metadata.index.get_indexer(eligible_train.index))["scale_mv"]
    out = ROOT / "outputs/reference/data_audit/qrs_pilot"
    out.mkdir(parents=True, exist_ok=True)
    rows, candidates = [], {}
    for ecg_id, row in tqdm(sample.iterrows(), total=len(sample), desc="Matched detector and window audit"):
        high, fields = wfdb.rdsamp(str(data / row.filename_hr), channels=[1, 7, 10])
        if (fields["fs"] != 500 or fields["sig_name"] != ["II", "V2", "V5"]
                or fields["units"] != ["mV"] * 3):
            raise ValueError(f"Unexpected high-resolution signal metadata: {ecg_id}")
        x = raw[metadata.index.get_loc(ecg_id)]
        result = detect_qrs(high)
        q100 = detect_standardized(x[1], fs=100)
        q500ii = result["per_lead"][0]
        selected = result["qrs500"]
        token = extract_windows(x, selected, scale)
        control = uniform_control(x, len(token["beats"]), scale)
        if control["beats"].shape != token["beats"].shape:
            raise AssertionError("Uniform control must match token count/shape")
        centres = np.rint(selected / 5).astype(int)
        rows.append({"ecg_id": int(ecg_id), "split": "val" if row.strat_fold == 9 else "train",
                     "qrs100_standardized_ii": len(q100), "qrs500_standardized_ii": len(q500ii),
                     "matched_resolution_agreement": agreement(q100, np.rint(q500ii / 5).astype(int)),
                     "consensus_qrs": len(result["consensus"]), "selected_source": result["source"],
                     "selected_qrs": len(selected), "complete_800ms_tokens": len(token["beats"]),
                     "edge_windows_removed": int(len(selected) - len(token["beats"])),
                     "complete_700ms_tokens": int(((centres >= 25) & (centres + 45 <= 1000)).sum()),
                     "shorter_than_window_rr_fraction": float((np.diff(selected) / 500 < .8).mean()) if len(selected) > 1 else np.nan})
        candidates[str(ecg_id)] = {"selected_500": selected.tolist(), "source": result["source"],
                                   "qrs500_ii": q500ii.tolist(), "consensus": result["consensus"].tolist(),
                                   "support": result["support"].tolist(), "centres100": token["centres100"].tolist()}
    frame = pd.DataFrame(rows)
    frame.to_csv(out / "audit.csv", index=False)
    config = {"detector": "wfdb_xqrs", "wfdb_version": wfdb.__version__,
              "detector_fs": 500, "detector_leads": ["II", "V2", "V5"],
              "detector_normalization": "record_lead_zscore", "consensus_max_span_ms": 50,
              "input_fs": 100, "window_samples": [BEFORE, AFTER], "model_rms_mv": scale,
              "records": candidates}
    (out / "pilot_qrs.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    stats = frame.groupby("split").agg(n=("ecg_id", "size"),
        median_100hz_qrs=("qrs100_standardized_ii", "median"),
        median_500hz_qrs=("qrs500_standardized_ii", "median"),
        median_resolution_agreement=("matched_resolution_agreement", "median"),
        median_tokens=("complete_800ms_tokens", "median"))
    lines = ["# Approach A: detector and token audit", "",
        "The frozen pilot contains train 128 / validation 64 records (seed 42). No test inference or training.",
        "The 100/500 Hz comparison now uses the same detector-only standardization on lead II.",
        "", "```text", stats.to_string(), "```", "",
        f"Cross-resolution agreement <0.9: {int(frame.matched_resolution_agreement.lt(.9).sum())}/{len(frame)}.",
        f"At least 3 complete 800-ms tokens: {int(frame.complete_800ms_tokens.ge(3).sum())}/{len(frame)}.",
        f"No complete tokens: {int(frame.complete_800ms_tokens.eq(0).sum())}/{len(frame)}.",
        f"Source counts: {frame.selected_source.value_counts().to_dict()}.",
        f"Complete 700-ms / 800-ms windows: {frame.complete_700ms_tokens.sum()} / {frame.complete_800ms_tokens.sum()}.",
        "", "No expert QRS annotations were used. Agreement, consensus and coverage measure consistency/usability, not detection accuracy.",
        "800-ms windows preserve time and voltage without warping; at fast rates they can include neighbouring beats. All 12 input leads share the same centres.",
        "Incomplete edge windows are excluded; RR values use the full selected sequence before edge removal. Batch token padding must be masked separately.", ""]

    # Review difficult training cases; validation records do not choose this display subset.
    examples = frame.loc[frame.split.eq("train")].sort_values("matched_resolution_agreement").head(4)
    fig, axes = plt.subplots(4, 2, figsize=(14, 11))
    for (left, right), (_, row) in zip(axes, examples.iterrows()):
        ecg_id = int(row.ecg_id)
        x = raw[metadata.index.get_loc(ecg_id)]
        selected = np.asarray(candidates[str(ecg_id)]["selected_500"])
        token = extract_windows(x, selected, scale)
        left.plot(np.arange(1000) / 100, x[1], lw=.7)
        for centre in token["centres100"]:
            left.axvline(centre / 100, color="tab:red", lw=.7, alpha=.7)
        left.set_title(f"ECG {ecg_id}, {row.selected_source}, {len(token['beats'])} tokens")
        for beat in token["beats"][:8]:
            right.plot((np.arange(BEFORE + AFTER) - BEFORE) / 100, beat[1] * scale, alpha=.6, lw=.8)
        right.axvline(0, color="black", lw=.7)
        right.set_title("Lead II windows (first <=8); original mV")
        left.set_ylabel("mV")
        right.set_ylabel("mV")
    axes[-1, 0].set_xlabel("Time in recording (s)")
    axes[-1, 1].set_xlabel("Time relative to QRS fiducial (s)")
    fig.tight_layout()
    fig.savefig(out / "token_examples.png", dpi=150)
    plt.close(fig)
    lines += ["![Token examples](token_examples.png)", ""]
    (out / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines[:19]))


if __name__ == "__main__":
    main()
