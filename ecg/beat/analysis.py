"""Read-only fold-9 error analysis and a pre-specified equal-weight ensemble."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
from tqdm.auto import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from ecg.beat.cache import CLASSES, ROOT, read_metadata
from ecg.beat.evaluate import score_predictions
from ecg.baseline.cache_utils import load_signal_cache

NAMES = ("beat-mean-jitter", "beat-class-attention-jitter")


OFFSETS=(-40,-20,0,20,40)


def robustness_bootstrap(y, predictions, patients, repetitions=500, offsets=OFFSETS):
    """Paired patients across both models AND offsets, including within-model drops."""
    offsets=np.asarray(offsets)
    if offsets.ndim!=1 or len(set(offsets))!=len(offsets) or np.count_nonzero(offsets==0)!=1 or len(offsets)<2:
        raise ValueError('Offsets must be unique and include zero and a shift')
    _,group=np.unique(patients,return_inverse=True)
    members=[np.flatnonzero(group==i) for i in range(group.max()+1)]
    def statistics(index):
        values=[]
        for name in ('control','multi'):
            auc=np.array([roc_auc_score(y[index],predictions[name][o][index],average='macro')
                          for o in offsets])
            values.append([auc.min(),auc[offsets!=0].mean(),auc[offsets==0].item()-auc.min()])
        return np.asarray(values)[1]-np.asarray(values)[0]
    estimate=statistics(np.arange(len(y)))
    rng=np.random.default_rng(42)
    samples=[]
    for _ in tqdm(range(repetitions),desc='Robustness paired patients',mininterval=1):
        index=np.concatenate([members[i] for i in rng.integers(0,len(members),len(members))])
        if all(len(np.unique(y[index,k]))==2 for k in range(5)):
            samples.append(statistics(index))
    low,high=np.quantile(samples,[.025,.975],axis=0)
    return pd.DataFrame([dict(metric=metric,delta=estimate[k],ci95_low=low[k],ci95_high=high[k],
                              replicates=len(samples)) for k,metric in enumerate(
        ('worst_offset_auroc','mean_nonzero_offset_auroc','matched_zero_to_worst_drop'))])


def load_exports(folder, data_dir, stems, validation_fold=9):
    metadata, frame, labels = read_metadata(data_dir)
    keep = frame.strat_fold.eq(validation_fold).to_numpy()
    expected = frame.index[keep]
    runs, frames = {}, {}
    for name, stem in stems.items():
        directory = Path(folder) / (stem + "_validation")
        run = json.loads((directory / "run.json").read_text())
        if not stem.endswith(f"{run['model_name']}_qrs-v1_seed{run['seed']}"):
            raise ValueError(f"Run identity does not match filename: {name}")
        pred = pd.read_csv(directory / "validation_predictions.csv").set_index("ecg_id")
        if not pred.index.is_unique or set(pred.index) != set(expected):
            raise ValueError(f"Expected the complete labeled fold {validation_fold}: {name}")
        pred = pred.loc[expected]
        if run["classes"] != CLASSES or not np.array_equal(pred[["true_" + c for c in CLASSES]], labels[keep]):
            raise ValueError(f"Label mismatch: {name}")
        p = pred[["p_" + c for c in CLASSES]].to_numpy()
        if not np.isfinite(p).all() or ((p < 0) | (p > 1)).any():
            raise ValueError(f"Invalid probabilities: {name}")
        scores = score_predictions(labels[keep], p)
        if any(not np.isclose(scores[k], run["validation"][k], atol=1e-7, rtol=0) for k in scores):
            raise ValueError(f"Export/metric mismatch: {name}")
        if run.get('family') == 'balance':
            from experiments.active.class_balance.model import fit_settings
            train = frame.strat_fold.lt(8).to_numpy()
            if validation_fold != 8 or run['balancing'] != fit_settings(labels[train], frame.index[train], run['model_name']):
                raise ValueError('Combination weights were not fit on the expected training records')
        if run.get('family')=='curve':
            from experiments.active.data_scaling.data import validate_cohort
            validate_cohort(run,frame,labels)
        if run.get('family')=='confidence':
            from experiments.active.annotation_weighting.data import make_weights
            train=frame.strat_fold.lt(8).to_numpy()
            statements=pd.read_csv(Path(data_dir)/'scp_statements.csv',index_col=0)
            _,expected_weights=make_weights(frame.loc[train],labels[train],statements,run['model_name'])
            if validation_fold!=8 or run['confidence_weights']!=expected_weights:
                raise ValueError('Annotation weights were not fitted to the expected training cohort')
        runs[name], frames[name] = run, pred
    reference = next(iter(runs))
    for name in runs:
        for key in ("classes", "seed", "normalization", "qrs_manifest", "qrs_cache_sha256", "augmentation"):
            if key=='normalization' and runs[name].get('family')==runs[reference].get('family')=='curve':
                continue  # Each verified nested training cohort must fit its own RMS.
            if runs[name][key] != runs[reference][key]:
                raise ValueError(f"Unmatched setting {name}/{key}")
        if not frames[name][["source", "n_beats"]].equals(frames[reference][["source", "n_beats"]]):
            raise ValueError("Mismatched tokens")
    return metadata, frame, labels, frames, runs


def binary_scores(y, p):
    clipped = np.clip(p, 1e-7, 1 - 1e-7)
    both = len(np.unique(y)) == 2
    return {"n": len(y), "positive": int(y.sum()),
            "auroc": float(roc_auc_score(y, p)) if both else np.nan,
            "ap": float(average_precision_score(y, p)) if both else np.nan,
            "bce": float(-(y * np.log(clipped) + (1-y) * np.log1p(-clipped)).mean()) if len(y) else np.nan,
            "fp_at_0.5": int(((p >= .5) & (y == 0)).sum()),
            "fn_at_0.5": int(((p < .5) & (y == 1)).sum())}


def overlap_counts(y, mean, attention):
    a, b = (mean >= .5) == y, (attention >= .5) == y
    return {"both_correct": int((a & b).sum()), "mean_only_correct": int((a & ~b).sum()),
            "attention_only_correct": int((~a & b).sum()), "both_wrong": int((~a & ~b).sum())}


def alignment_summary(folder, stems, ids, y):
    rows, counts = [], None
    for offset in (0, -40, -20, 20, 40):
        predictions = {}
        for name, stem in stems.items():
            path = Path(folder) / (stem + "_alignment") / f"offset_{offset:+d}ms.csv"
            frame = pd.read_csv(path).set_index("ecg_id")
            if not frame.index.is_unique or set(frame.index) != set(ids):
                raise ValueError("Alignment record mismatch")
            frame = frame.loc[ids]
            if not np.array_equal(frame[["true_"+c for c in CLASSES]], y):
                raise ValueError("Alignment labels differ")
            if counts is None:
                counts = frame.n_beats.to_numpy()
            if not np.array_equal(counts, frame.n_beats):
                raise ValueError("Alignment must use matched tokens for all offsets/models")
            predictions[name] = frame[["p_"+c for c in CLASSES]].to_numpy()
        predictions["equal_ensemble"] = (predictions["mean"] + predictions["attention"]) / 2
        for name, p in predictions.items():
            if not np.isfinite(p).all() or ((p < 0) | (p > 1)).any():
                raise ValueError("Invalid alignment probabilities")
            rows.append({"model": name, "offset_ms": offset, "tokens": int(counts.sum()),
                         "macro_auroc": roc_auc_score(y,p,average="macro"),
                         "macro_ap": average_precision_score(y,p,average="macro")})
    return pd.DataFrame(rows)


def paired_deltas(y, predictions, patient_ids, repetitions=500, contrasts=None, interactions=None):
    """Resample entire patients together; no threshold search in bootstrap."""
    _, group = np.unique(patient_ids, return_inverse=True)
    members = [np.flatnonzero(group == i) for i in range(group.max() + 1)]
    rng = np.random.default_rng(42)
    def vector(index, p):
        auc = [roc_auc_score(y[index, k], p[index, k]) for k in range(5)]
        return np.array([np.mean(auc), average_precision_score(y[index], p[index], average="macro"), *auc])
    estimates = {n: vector(np.arange(len(y)), p) for n, p in predictions.items()}
    samples = {n: [] for n in predictions}
    for _ in tqdm(range(repetitions), desc="Paired patients", mininterval=1):
        index = np.concatenate([members[i] for i in rng.integers(0, len(members), len(members))])
        if any(len(np.unique(y[index, k])) != 2 for k in range(5)):
            continue
        for n, p in predictions.items():
            samples[n].append(vector(index, p))
    rows = []
    pairs = contrasts if contrasts is not None else [("attention", "mean"), ("equal_ensemble", "mean"), ("equal_ensemble", "attention")]
    comparisons = [(f'{a} minus {b}', {a:0.} if a==b else {a:1.,b:-1.}) for a,b in pairs]
    comparisons.extend((interactions or {}).items())
    for label, coefficients in comparisons:
        delta = sum(weight*np.asarray(samples[name]) for name,weight in coefficients.items())
        estimate = sum(weight*estimates[name] for name,weight in coefficients.items())
        low, high = np.quantile(delta, [.025, .975], axis=0)
        for k, metric in enumerate(["macro_auroc", "macro_ap", *[c + "_auroc" for c in CLASSES]]):
            rows.append({"contrast": label, "metric": metric,
                         "delta": estimate[k], "ci95_low": low[k],
                         "ci95_high": high[k], "replicates": len(delta)})
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint-dir", type=Path, default=ROOT / "checkpoints/reference/beat_models")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data/ptb-xl/1.0.3")
    parser.add_argument("--cache-dir", type=Path, default=ROOT / "data/cache")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs/reference/beat_models/complementarity")
    args = parser.parse_args()
    stems = {key: f"a_{name}_qrs-v1_seed42" for key, name in zip(("mean", "attention"), NAMES)}
    metadata, all_frame, all_y, frames, runs = load_exports(args.checkpoint_dir, args.data_dir, stems)
    base = frames["mean"]
    meta = metadata.loc[base.index]
    y = base[["true_" + c for c in CLASSES]].to_numpy()
    predictions = {n: f[["p_" + c for c in CLASSES]].to_numpy() for n, f in frames.items()}
    predictions["equal_ensemble"] = (predictions["mean"] + predictions["attention"]) / 2
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    aggregate = pd.DataFrame([{"model": n, **score_predictions(y, p)} for n, p in predictions.items()])
    aggregate.to_csv(output / "comparison.csv", index=False)
    classes, overlap = [], []
    for k, c in enumerate(CLASSES):
        for n, p in predictions.items():
            classes.append({"model": n, "class": c, **binary_scores(y[:, k], p[:, k])})
        a, b = predictions["mean"][:, k], predictions["attention"][:, k]
        overlap.append({"class": c, **overlap_counts(y[:, k], a, b),
                        "residual_correlation": np.corrcoef(a-y[:, k], b-y[:, k])[0, 1],
                        "positive_score_correlation": np.corrcoef(a[y[:, k]==1], b[y[:, k]==1])[0, 1],
                        "negative_score_correlation": np.corrcoef(a[y[:, k]==0], b[y[:, k]==0])[0, 1]})
    pd.DataFrame(classes).to_csv(output / "per_class.csv", index=False)
    pd.DataFrame(overlap).to_csv(output / "error_overlap.csv", index=False)
    deltas = paired_deltas(y, predictions, meta.patient_id.to_numpy())
    deltas.to_csv(output / "paired_deltas.csv", index=False)
    alignment_summary(args.checkpoint_dir, stems, base.index, y).to_csv(output / "alignment.csv", index=False)

    # Voltage bins come from training records, without loading all signals into RAM.
    signals = load_signal_cache(metadata, 100, args.cache_dir)
    voltage = np.empty(len(all_frame))
    indices = metadata.index.get_indexer(all_frame.index)
    for start in tqdm(range(0, len(indices), 256), desc="Record voltage", mininterval=1):
        raw = signals[indices[start:start+256]].astype(np.float64)
        voltage[start:start+len(raw)] = np.sqrt((raw**2).mean(axis=(1, 2)))
    train = all_frame.strat_fold.le(8).to_numpy()
    cutoffs = np.quantile(voltage[train], [1/3, 2/3])
    voltage_val = pd.Series(voltage, index=all_frame.index).loc[base.index].to_numpy()
    groups = {"voltage_train_tertile": np.searchsorted(cutoffs, voltage_val),
              "beats": pd.cut(base.n_beats, [-1, 7, 12, np.inf], labels=["0-7", "8-12", "13+"]).astype(str),
              "age": pd.cut(meta.age, [-1, 39, 64, 89, np.inf], labels=["0-39", "40-64", "65-89", "90+/censored"]).astype(str),
              "sex": meta.sex.fillna("unknown").astype(str), "device": meta.device.fillna("unknown"),
              "qrs_source": base.source}
    for column in ["baseline_drift", "static_noise", "burst_noise", "electrodes_problems"]:
        groups[column] = meta[column].fillna("").astype(str).str.strip().ne("")
    for k, c in enumerate(CLASSES):
        groups[c + "_present"] = y[:, k].astype(int)
    slices = []
    for attribute, values in groups.items():
        values = np.asarray(values).astype(str)
        for value in sorted(set(values)):
            keep = values == value
            for k, c in enumerate(CLASSES):
                if attribute == c + "_present":
                    continue
                for n, p in predictions.items():
                    scores = binary_scores(y[keep, k], p[keep, k])
                    slices.append({"attribute": attribute, "value": value, "model": n, "class": c,
                                   "small_support": min(scores["positive"], scores["n"]-scores["positive"]) < 20,
                                   **scores})
    pd.DataFrame(slices).to_csv(output / "slices.csv", index=False)
    details = base[["true_" + c for c in CLASSES] + ["source", "n_beats"]].copy()
    details["patient_id"] = meta.patient_id
    details["raw_rms_mv"] = voltage_val
    for n, p in predictions.items():
        for k, c in enumerate(CLASSES):
            details[f"{n}_p_{c}"] = p[:, k]
        details[n + "_bce"] = -(y*np.log(np.clip(p, 1e-7, 1)) + (1-y)*np.log(np.clip(1-p, 1e-7, 1))).mean(1)
    details.to_csv(output / "record_errors.csv")
    provenance = {"split": "fold9", "records": len(y), "patients": meta.patient_id.nunique(),
                  "ensemble": "fixed 0.5 probability mean; no weights fitted", "voltage_train_cutoffs_mv": cutoffs.tolist(),
                  "threshold_errors": "fixed 0.5, descriptive; Fmax separately tuned on same validation",
                  "bootstrap": "500 paired patients; excludes seed and model-selection uncertainty",
                  "exports_sha256": {n: hashlib.sha256((args.checkpoint_dir / (s + "_validation") /
                      "validation_predictions.csv").read_bytes()).hexdigest() for n, s in stems.items()}}
    (output / "provenance.json").write_text(json.dumps(provenance, indent=2), encoding="utf-8")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for n in predictions:
        part = pd.DataFrame(classes).query("model == @n")
        axes[0].plot(part["class"], part.auroc, marker="o", label=n)
        axes[1].plot(part["class"], part.ap, marker="o", label=n)
    for ax, title in zip(axes, ["Validation AUROC", "Validation average precision"]):
        ax.set_title(title)
        ax.grid(alpha=.2)
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(output / "complementarity.png", dpi=160)
    plt.close(fig)
    print(aggregate.to_string(index=False))
    print(deltas.query("metric == 'macro_auroc'").to_string(index=False))


if __name__ == "__main__":
    main()
