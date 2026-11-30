"""Audit fixed ECG windows against public automatic ECGDeli fiducials, not expert truth."""
import argparse
import ast
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import sys
import threading

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests
from tqdm.auto import tqdm
import wfdb

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from ecg.beat.tokenization import BEFORE, AFTER, complete_mask

SOURCE = "https://physionet.org/files/ptb-xl-plus/1.0.1/fiducial_points/ecgdeli"
POLICIES = {"current": (BEFORE * 5, AFTER * 5), "pre_long": (250, 250), "post_long": (150, 350)}
HTTP = threading.local()


def match_peaks(centres, reference, tolerance=50):
    """Greedy one-to-one nearest pairs within 100 ms at 500 Hz; no accuracy claim."""
    pairs = sorted((abs(int(a) - int(b)), i, j) for i, a in enumerate(centres)
                   for j, b in enumerate(reference) if abs(int(a) - int(b)) <= tolerance)
    used_a, used_b, matched = set(), set(), []
    for delta, i, j in pairs:
        if i not in used_a and j not in used_b:
            matched.append((i, j, delta))
            used_a.add(i)
            used_b.add(j)
    return sorted(matched)


def beat_intervals(points, index):
    """Pair wave marks within adjacent reference R peaks; absent marks stay unknown."""
    r = points.get("r peak", [])
    centre = r[index]
    previous = r[index - 1] if index else -1
    following = r[index + 1] if index + 1 < len(r) else 5000

    def choose(label, lo, hi, last=False):
        values = [t for t in points.get(label, []) if lo <= t <= hi]
        return (values[-1] if last else values[0]) if values else None

    onset = choose("qrs onset", previous + 1, centre, last=True)
    offset = choose("qrs offset", centre, following - 1)
    result = {"qrs": (onset, offset) if onset is not None and offset is not None and onset < offset else None}
    for wave, lo, hi, last in [("p", previous + 1, onset, True), ("t", offset, following - 1, False)]:
        interval = None
        if lo is not None and hi is not None:
            peak = choose(f"{wave}-wave peak", lo, hi, last=last)
            if peak is not None:
                start = choose(f"{wave}-wave onset", lo, peak, last=True)
                end = choose(f"{wave}-wave offset", peak, hi)
                if start is not None and end is not None and 0 < start < end < 4999:
                    interval = (start, end)
        result[wave] = interval
    return result


def window_bounds(qrs500, before, after):
    # Reproduce classification's rounding at 100 Hz; hypothetical wider windows keep these tokens.
    centres = np.rint(np.asarray(qrs500) / 5).astype(int) * 5
    return np.maximum(centres - before, 0), np.minimum(centres + after, 5000)


def coverage(interval, lo, hi, own_index):
    """Distinguish same-beat context, any intact token and distributed union coverage."""
    start, end = interval
    own = bool(lo[own_index] <= start and end < hi[own_index])
    any_token = bool(np.any((lo <= start) & (end < hi)))
    union = np.zeros(5000, dtype=bool)
    for left, right in zip(lo, hi):
        union[left:right] = True
    return own, any_token, bool(union[start:end + 1].all())


def load_annotation(ecg_id, cache_dir, download):
    group = f"{ecg_id // 1000 * 1000:05d}"
    path = cache_dir / group / f"{ecg_id:05d}_points_global.atr"
    url = f"{SOURCE}/{group}/{path.name}"
    status = {"ecg_id": ecg_id, "url": url}
    try:
        if not path.exists():
            if not download:
                return {**status, "status": "not_cached"}, None
            if not hasattr(HTTP, "session"):
                HTTP.session = requests.Session()
            with HTTP.session.get(url, timeout=(10, 30)) as response:
                response.raise_for_status()
                data = response.content
            if len(data) > 65536:
                raise ValueError("Unexpectedly large global annotation")
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
        ann = wfdb.rdann(str(path.with_suffix("")), "atr")
        if ann.fs != 500 or np.any(ann.sample < 0) or np.any(ann.sample > 5000):
            raise ValueError("Unexpected annotation sample coordinates")
        points = {}
        for sample, note in zip(ann.sample, ann.aux_note):
            points.setdefault(note.lower().strip(), []).append(int(sample))
        for key in points:
            points[key] = sorted(set(points[key]))
        if not points.get("r peak"):
            raise ValueError("No reference R peaks")
        return {**status, "status": "ok", "bytes": path.stat().st_size,
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}, points
    except (OSError, ValueError, IndexError, EOFError) as error:
        return {**status, "status": type(error).__name__, "detail": str(error)}, None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download", action="store_true", help="Cache only fold-9 global annotations from PhysioNet")
    args = parser.parse_args()
    output = ROOT / "outputs/reference/context_windows"
    output.mkdir(parents=True, exist_ok=True)
    cache_dir = ROOT / "data/ptb-xl-plus/1.0.1/fiducial_points/ecgdeli"
    meta = pd.read_csv(ROOT / "data/ptb-xl/1.0.3/ptbxl_database.csv", index_col="ecg_id")
    reference = pd.read_csv(ROOT / "checkpoints/reference/beat_models/a_beat-class-attention-jitter_qrs-v1_seed42_validation/validation_predictions.csv").set_index("ecg_id")
    assert reference.index.is_unique and meta.loc[reference.index].strat_fold.eq(9).all()
    qrs_path = ROOT / "data/cache/ptbxl_qrs500_consensus_v1.json"
    peaks = json.loads(qrs_path.read_text(encoding="utf-8"))
    run = json.loads((ROOT / "checkpoints/reference/beat_models/a_beat-class-attention-jitter_qrs-v1_seed42_validation/run.json").read_text())
    assert hashlib.sha256(qrs_path.read_bytes()).hexdigest() == run["qrs_cache_sha256"]
    assert peaks["manifest"] == run["qrs_manifest"]
    ids = reference.index.astype(int).tolist()
    statuses, records, beats = [], [], []
    with ThreadPoolExecutor(max_workers=4) as pool:
        annotations = pool.map(lambda i: load_annotation(i, cache_dir, args.download), ids)
        for ecg_id, (status, points) in tqdm(zip(ids, annotations), total=len(ids), desc="ECGDeli context audit", mininterval=1):
            statuses.append(status)
            raw_qrs = np.asarray(peaks["records"][str(ecg_id)]["qrs500"])
            qrs = raw_qrs[complete_mask(raw_qrs)]
            assert len(qrs) == reference.loc[ecg_id, "n_beats"]
            codes = ast.literal_eval(meta.loc[ecg_id, "scp_codes"])
            row = {"ecg_id": ecg_id, "annotation_available": points is not None, "windows": len(qrs),
                   "code_1AVB": codes.get("1AVB", 0) > 0, "code_IVCD": codes.get("IVCD", 0) > 0,
                   "p_CD": reference.loc[ecg_id, "p_CD"]}
            row.update({"true_" + c: reference.loc[ecg_id, "true_" + c] for c in ("CD", "HYP", "MI", "NORM", "STTC")})
            records.append(row)
            if points is None:
                continue
            matches = match_peaks(qrs, points["r peak"])
            row.update(reference_R=len(points["r peak"]), matched_R=len(matches))
            bounds = {policy: window_bounds(qrs, *limits) for policy, limits in POLICIES.items()}
            for own, other, error in matches:
                intervals = beat_intervals(points, other)
                centre = int(np.rint(qrs[own] / 5)) * 5
                for policy, (lo, hi) in bounds.items():
                    entry = {"ecg_id": ecg_id, "qrs500": int(qrs[own]), "centre500": centre,
                             "reference_R500": points["r peak"][other], "match_error_ms": error * 2, "policy": policy}
                    for wave, interval in intervals.items():
                        if interval is None:
                            continue
                        entry[wave + "_on_ms"] = (interval[0] - centre) * 2
                        entry[wave + "_off_ms"] = (interval[1] - centre) * 2
                        own_full, any_full, union_full = coverage(interval, lo, hi, own)
                        entry.update({wave + "_same_full": own_full, wave + "_any_full": any_full,
                                      wave + "_union_full": union_full})
                    beats.append(entry)
    pd.DataFrame(statuses).to_csv(output / "annotation_status.csv", index=False)
    record_frame = pd.DataFrame(records).set_index("ecg_id")
    beat_frame = pd.DataFrame(beats)
    for wave in ("p", "qrs", "t"):
        for mode in ("same", "any", "union"):
            if wave + "_" + mode + "_full" not in beat_frame:
                beat_frame[wave + "_" + mode + "_full"] = np.nan
    record_frame.to_csv(output / "records.csv")
    beat_frame.to_csv(output / "beats.csv", index=False)
    if beat_frame.empty:
        raise ValueError("No matched annotations; use --download or inspect annotation_status.csv")
    cohorts = {"all": np.ones(len(record_frame), dtype=bool),
               **{c: record_frame["true_" + c].eq(1) for c in ("CD", "HYP", "MI", "NORM", "STTC")},
               "1AVB": record_frame.code_1AVB, "IVCD": record_frame.code_IVCD}
    summaries = []
    for cohort, keep in cohorts.items():
        selected = record_frame.index[keep]
        for policy in POLICIES:
            frame = beat_frame[beat_frame.ecg_id.isin(selected) & beat_frame.policy.eq(policy)]
            row = {"cohort": cohort, "policy": policy, "requested_records": len(selected),
                   "annotated_records": int(record_frame.loc[selected, "annotation_available"].sum()),
                   "matched_records": frame.ecg_id.nunique(), "matched_beats": len(frame)}
            for wave in ("p", "qrs", "t"):
                available = frame[frame[wave + "_same_full"].notna()]
                row[wave + "_available_beats"] = len(available)
                row[wave + "_available_records"] = available.ecg_id.nunique()
                for mode in ("same", "any", "union"):
                    col = wave + "_" + mode + "_full"
                    numeric = available[["ecg_id", col]].copy()
                    numeric[col] = numeric[col].astype(float)
                    row[col] = float(numeric[col].mean())
                    row[col + "_record_mean"] = float(numeric.groupby("ecg_id")[col].mean().mean())
            summaries.append(row)
    summary_frame = pd.DataFrame(summaries)
    summary_frame.to_csv(output / "coverage.csv", index=False)
    provenance = {"source": SOURCE, "source_type": "automatic ECGDeli global fiducials; not expert annotations",
                  "wfdb_version": wfdb.__version__, "split": "fold9", "record_count": len(ids),
                  "ecg_ids_sha256": hashlib.sha256(json.dumps(ids).encode()).hexdigest(),
                  "qrs_cache_sha256": hashlib.sha256(qrs_path.read_bytes()).hexdigest(),
                  "policies_500hz": POLICIES, "match_tolerance_ms": 100,
                  "annotation_status_counts": pd.Series([r["status"] for r in statuses]).value_counts().to_dict(),
                  "match_error_ms_quantiles": beat_frame.query("policy == 'current'").match_error_ms.quantile([.5, .95, 1]).to_dict(),
                  "interpretation": "Available-mark conditional coverage; missing marks are unknown. Wider policies keep original tokens and clip at record bounds. No training or inference with modified inputs."}
    (output / "provenance.json").write_text(json.dumps(provenance, indent=2), encoding="utf-8")
    print(summary_frame[["cohort", "policy", "requested_records", "annotated_records", "p_available_beats", "p_same_full", "p_union_full", "t_same_full", "t_union_full"]].to_string(index=False), flush=True)
    current = summary_frame[summary_frame.policy.eq("current")].set_index("cohort")
    fig, ax = plt.subplots(figsize=(9, 4))
    x = np.arange(len(current))
    ax.bar(x - .16, current.p_same_full_record_mean, .32, label="P interval: own beat token")
    ax.bar(x + .16, current.p_union_full_record_mean, .32, label="P interval: union of all tokens")
    ax.set(xticks=x, xticklabels=current.index, ylim=(0, 1.05), ylabel="Mean per-record fully covered fraction", title="Automatic fiducials: context association vs missing input")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(output / "p_coverage.png", dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    main()
