"""Analyze frozen 5-label baseline checkpoints on PTB-XL fold 9.

Requires torch, numpy, pandas, scikit-learn, matplotlib and tqdm. Uses the
existing normalized cache without reading WFDB signals or training models.
"""
import argparse
import ast
import hashlib
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score
from tqdm.auto import tqdm

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from ecg.baseline.ae_tf_model import ECGAutoencoder, ECGTransformer
from ecg.baseline.cnn_model import ECGCNN
from ecg.baseline.metrics import evaluate
from ecg.baseline.cache_utils import load_signal_cache
from ecg.baseline.normalization import normalize_signal

CLASSES = ["CD", "HYP", "MI", "NORM", "STTC"]
LEADS = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]
CHECKPOINTS = {"cnn": "cnn_superdiag5_100hz.pt",
               "transformer": "ae_tf_superdiag5_100hz_mixup0.2.pt"}


def validation_data(data_dir, cache_path, raw=False):
    metadata = pd.read_csv(data_dir / "ptbxl_database.csv", index_col="ecg_id")
    statements = pd.read_csv(data_dir / "scp_statements.csv", index_col=0)
    mapping = statements.loc[statements.diagnostic.eq(1), "diagnostic_class"].dropna().to_dict()
    frame = metadata.loc[metadata.strat_fold.eq(9)].copy()
    labels = np.asarray([[int(c in {mapping.get(code) for code in ast.literal_eval(s)})
                          for c in CLASSES] for s in frame.scp_codes], dtype=np.int8)
    keep = labels.sum(axis=1) > 0
    frame, labels = frame.loc[keep], labels[keep]
    train_patients = set(metadata.loc[metadata.strat_fold.le(8), "patient_id"])
    if train_patients.intersection(frame.patient_id):
        raise ValueError("Train and validation share patients")
    signals = (load_signal_cache(metadata, 100, cache_path.parent) if raw
               else np.load(cache_path, mmap_mode="r"))
    if signals.shape != (len(metadata), 12, 1000) or signals.dtype != np.float32:
        raise ValueError("Expected the original all-record 100 Hz float32 cache")
    # Index before filtering: packed rows follow the full metadata, not fold 9.
    x = np.array(signals[metadata.index.get_indexer(frame.index)], copy=True)
    if not np.isfinite(x).all():
        raise ValueError("Non-finite cached validation signals")
    return frame, labels, x


@torch.inference_mode()
def predict(model, x, device, reconstruction=False, normalization=None):
    model.to(device).eval()
    outputs = []
    for start in tqdm(range(0, len(x), 64), desc=model.__class__.__name__):
        batch = x[start:start + 64]
        if normalization is not None:
            batch = normalize_signal(batch, normalization)
        batch = torch.from_numpy(batch).to(device)
        output = model(batch)
        output = (output - batch).square().mean((1, 2)) if reconstruction else output.sigmoid()
        outputs.append(output.cpu().numpy())
    return np.concatenate(outputs)


def class_metrics(y, p):
    rows = []
    for k, label in enumerate(CLASSES):
        truth, pred = y[:, k].astype(bool), p[:, k] >= 0.5
        tp, fp = int((truth & pred).sum()), int((~truth & pred).sum())
        fn, tn = int((truth & ~pred).sum()), int((~truth & ~pred).sum())
        rows.append({"class": label, "positive": int(truth.sum()),
                     "prevalence": float(truth.mean()),
                     "auroc": roc_auc_score(truth, p[:, k]),
                     "auprc_ap": average_precision_score(truth, p[:, k]),
                     "tp": tp, "fp": fp, "fn": fn, "tn": tn,
                     "precision": tp / max(tp + fp, 1), "recall": tp / max(tp + fn, 1),
                     "f1": 2 * tp / max(2 * tp + fp + fn, 1)})
    return rows


def subgroup_metrics(frame, y, predictions):
    quality = ["baseline_drift", "static_noise", "burst_noise", "electrodes_problems"]
    annotated = frame[quality].fillna("").astype(str).apply(lambda c: c.str.strip().ne(""))
    hyp, sttc = y[:, 1].astype(bool), y[:, 4].astype(bool)
    groups = {"single_label": y.sum(axis=1) == 1, "multiple_labels": y.sum(axis=1) > 1,
              "noise_annotated": annotated.any(axis=1).to_numpy(),
              "no_noise_annotation": ~annotated.any(axis=1).to_numpy(),
              "extra_beats_annotated": frame.extra_beats.notna().to_numpy(),
              "pacemaker_annotated": frame.pacemaker.notna().to_numpy()}
    for name in quality:
        groups[name] = annotated[name].to_numpy()
    rows = []
    for name, mask in groups.items():
        if not mask.any():
            continue
        for model, p in predictions.items():
            errors = (p >= 0.5) != y
            valid = [k for k in range(5) if len(np.unique(y[mask, k])) == 2]
            rows.append({"group": name, "model": model, "n": int(mask.sum()),
                         "label_error_rate": float(errors[mask].mean()),
                         "any_label_error_rate": float(errors[mask].any(axis=1).mean()),
                         "micro_f1": f1_score(y[mask], p[mask] >= 0.5, average="micro"),
                         "macro_auroc": (float(np.mean([roc_auc_score(y[mask, k], p[mask, k])
                                                      for k in valid])) if len(valid) == 5 else np.nan)})
    # Recall among positives, stratified by co-label, using each model's same 0.5 cutoff.
    for model, p in predictions.items():
        for target, target_mask, companion, companion_mask in [
                ("HYP", hyp, "STTC", sttc), ("STTC", sttc, "HYP", hyp),
                ("MI", y[:, 2].astype(bool), "STTC", sttc)]:
            for present in [False, True]:
                mask = target_mask & (companion_mask == present)
                rows.append({"group": f"{target}+_{companion}{'+' if present else '-'}",
                             "model": model, "n": int(mask.sum()),
                             "positive_class_recall": float((p[mask, CLASSES.index(target)] >= .5).mean())})
    return pd.DataFrame(rows)


def paired_bootstrap(frame, y, predictions, repetitions):
    rng = np.random.default_rng(42)
    _, patient_index = np.unique(frame.patient_id.to_numpy(), return_inverse=True)
    records = [np.flatnonzero(patient_index == i) for i in range(patient_index.max() + 1)]
    scores = {name: [] for name in predictions}
    for _ in tqdm(range(repetitions), desc="Patient bootstrap"):
        index = np.concatenate([records[i] for i in rng.integers(0, len(records), len(records))])
        if any(len(np.unique(y[index, k])) != 2 for k in range(5)):
            continue
        for name, p in predictions.items():
            scores[name].append(roc_auc_score(y[index], p[index], average="macro"))
    if not scores["cnn"]:
        raise ValueError("No valid bootstrap samples")
    summary = {name: np.quantile(values, [.025, .975]).tolist() for name, values in scores.items()}
    delta = np.asarray(scores["transformer"]) - np.asarray(scores["cnn"])
    summary["transformer_minus_cnn"] = np.quantile(delta, [.025, .975]).tolist()
    summary["valid_samples"] = len(delta)
    return summary


def hyp_strata(y, predictions):
    rows = []
    for present in [0, 1]:
        mask = y[:, 4] == present
        truth = y[mask, 1]
        for name, p in predictions.items():
            scores = p[mask, 1]
            rows.append({"STTC_label": present, "model": name, "n": int(mask.sum()),
                         "HYP_positive": int(truth.sum()), "prevalence": float(truth.mean()),
                         "auroc": roc_auc_score(truth, scores),
                         "auprc_ap": average_precision_score(truth, scores),
                         "recall_at_0.5": float((scores[truth == 1] >= .5).mean())})
    return pd.DataFrame(rows)


def table(frame, columns):
    def format_value(value):
        if pd.isna(value):
            return "—"
        return f"{value:.4f}" if isinstance(value, (float, np.floating)) else str(value)
    rows = ["| " + " | ".join(columns) + " |", "| " + " | ".join(["---"] * len(columns)) + " |"]
    rows.extend("| " + " | ".join(format_value(row[c]) for c in columns) + " |"
                for _, row in frame.iterrows())
    return "\n".join(rows)


def figures(out, per_class, hard, frame, x, y, predictions,
            waveform_units="per-record/per-lead z-score"):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for shift, (name, group) in zip([-.18, .18], per_class.groupby("model", sort=False)):
        for ax, metric in zip(axes, ["auroc", "auprc_ap"]):
            ax.bar(np.arange(5) + shift, group[metric], width=.36, label=name)
            ax.set_xticks(np.arange(5), CLASSES)
            ax.set_ylim(0, 1)
            ax.set_title(metric.upper())
    axes[0].legend(loc="lower left")
    fig.suptitle("Frozen baselines: fold 9 validation")
    fig.tight_layout()
    fig.savefig(out / "class_metrics.png", dpi=180)
    plt.close(fig)
    # Show one shared high-confidence FN and FP, as model errors relative to labels.
    for kind in ["FN", "FP"]:
        case = hard.loc[hard.kind.eq(kind)].sort_values("wrong_confidence", ascending=False).iloc[0]
        index = frame.index.get_loc(int(case.ecg_id))
        fig, axes = plt.subplots(12, 1, figsize=(12, 10), sharex=True)
        for lead, ax in enumerate(axes):
            ax.plot(np.arange(1000) / 100, x[index, lead], lw=.65)
            ax.set_ylabel(LEADS[lead], rotation=0, ha="right")
            ax.grid(alpha=.2)
        axes[-1].set_xlabel(f"Time (s); waveform units: {waveform_units}")
        truth = ", ".join(c for c, value in zip(CLASSES, y[index]) if value)
        fig.suptitle(f"Shared {kind}: ECG {int(case.ecg_id)}, target {case['class']}, labels: {truth}\n"
                     f"P({case['class']}): CNN {case.cnn_probability:.3f}, "
                     f"Transformer {case.transformer_probability:.3f}")
        fig.tight_layout(rect=(0, 0, 1, .95))
        fig.savefig(out / f"shared_{kind.lower()}_example.png", dpi=160)
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data/ptb-xl/1.0.3")
    parser.add_argument("--variant", choices=["record-zscore", "train-rms-v1"], default="record-zscore")
    parser.add_argument("--cache", type=Path, default=None)
    parser.add_argument("--checkpoint-dir", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--bootstrap", type=int, default=500)
    args = parser.parse_args()
    if args.bootstrap < 1:
        parser.error("--bootstrap must be positive")
    torch.manual_seed(42)
    torch.set_num_threads(4)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    raw = args.variant == "train-rms-v1"
    cohort = "train_rms" if raw else "record_zscore"
    args.checkpoint_dir = args.checkpoint_dir or ROOT / "checkpoints/reference/baselines" / cohort
    cache = args.cache or ROOT / "data/cache" / (
        "ptbxl_100hz_raw_mv_v1.npy" if raw else "ptbxl_100hz_f32.npy")
    frame, y, x = validation_data(args.data_dir, cache, raw=raw)
    print(f"Validation: {len(frame)} records, {frame.patient_id.nunique()} patients, {device}", flush=True)
    out = args.output_dir or ROOT / "outputs/reference/baselines" / cohort
    out.mkdir(parents=True, exist_ok=True)
    predictions, provenance = {}, {}
    anomaly_scores = None
    for name, filename in CHECKPOINTS.items():
        if raw:
            filename = filename.replace(".pt", "_train-rms-v1.pt")
        path = args.checkpoint_dir / filename
        state = torch.load(path, map_location="cpu")
        if list(state["classes"]) != CLASSES or state["sampling_rate"] != 100:
            raise ValueError(f"Checkpoint label/rate mismatch: {path}")
        normalization = state.get("normalization") if raw else None
        if raw and (normalization is None or normalization["method"] != "train_rms_v1"):
            raise ValueError(f"Missing train RMS configuration: {path}")
        model = ECGCNN(5) if name == "cnn" else ECGTransformer(5)
        model.load_state_dict(state["model"] if name == "cnn" else state["transformer"])
        predictions[name] = predict(model, x, device, normalization=normalization)
        provenance[name] = {"file": filename, "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                            "seed": int(state["seed"]), "sampling_rate": 100,
                            "normalization": normalization or {"method": "record_zscore"},
                            "training_settings": {k: state[k] for k in
                                ["batch_size", "lr", "epochs", "patience", "mixup_alpha"] if k in state}}
        if name == "transformer":
            ae = ECGAutoencoder()
            ae.load_state_dict(state["autoencoder"])
            anomaly_scores = predict(ae, x, device, reconstruction=True, normalization=normalization)

    records = frame[["patient_id", "age", "sex", "scp_codes", "report", "baseline_drift",
                     "static_noise", "burst_noise", "electrodes_problems", "extra_beats", "pacemaker"]].copy()
    per_class, aggregate = [], {}
    for name, p in predictions.items():
        for row in class_metrics(y, p):
            per_class.append({"model": name, **row})
        aggregate[name] = {**evaluate(y, p), "macro_auprc_ap": average_precision_score(y, p, average="macro"),
                           "micro_f1_at_0.5": f1_score(y, p >= .5, average="micro"),
                           "exact_match_at_0.5": float(((p >= .5) == y).all(axis=1).mean())}
        for k, c in enumerate(CLASSES):
            records[f"true_{c}"] = y[:, k]
            records[f"{name}_p_{c}"] = p[:, k]
    records["ae_reconstruction_mse"] = anomaly_scores
    records.to_csv(out / "validation_predictions.csv", encoding="utf-8-sig")
    per_class = pd.DataFrame(per_class)
    per_class.to_csv(out / "class_metrics.csv", index=False)
    subgroups = subgroup_metrics(frame, y, predictions)
    subgroups.to_csv(out / "subgroups.csv", index=False)
    hyp_groups = hyp_strata(y, predictions)
    hyp_groups.to_csv(out / "hyp_strata.csv", index=False)

    wrong = {name: (p >= .5) != y for name, p in predictions.items()}
    overlap, hard = [], []
    for k, c in enumerate(CLASSES):
        a, b = wrong["cnn"][:, k], wrong["transformer"][:, k]
        overlap.append({"class": c, "both_wrong": int((a & b).sum()),
                        "cnn_only_wrong": int((a & ~b).sum()), "transformer_only_wrong": int((~a & b).sum()),
                        "both_correct": int((~a & ~b).sum())})
        for kind, truth in [("FN", 1), ("FP", 0)]:
            indices = np.flatnonzero(a & b & (y[:, k] == truth))
            mean_p = (predictions["cnn"][:, k] + predictions["transformer"][:, k]) / 2
            confidence = 1 - mean_p if truth else mean_p
            for index in sorted(indices, key=lambda i: -confidence[i])[:3]:
                hard.append({"ecg_id": int(frame.index[index]), "class": c, "kind": kind,
                             "true_labels": ",".join(label for label, value in zip(CLASSES, y[index]) if value),
                             "cnn_probability": float(predictions["cnn"][index, k]),
                             "transformer_probability": float(predictions["transformer"][index, k]),
                             "wrong_confidence": float(confidence[index]), "report": frame.iloc[index]["report"]})
    overlap, hard = pd.DataFrame(overlap), pd.DataFrame(hard)
    overlap.to_csv(out / "error_overlap.csv", index=False)
    hard.to_csv(out / "shared_hard_cases.csv", index=False, encoding="utf-8-sig")
    ci = paired_bootstrap(frame, y, predictions, args.bootstrap)
    anomaly_truth = y[:, [0, 1, 2, 4]].any(axis=1)
    anomaly = {"auroc": roc_auc_score(anomaly_truth, anomaly_scores),
               "auprc_ap": average_precision_score(anomaly_truth, anomaly_scores),
               "positive_prevalence": float(anomaly_truth.mean())}
    summary = {"split": "fold9", "preprocessing": args.variant,
               "n_records": len(frame), "n_patients": frame.patient_id.nunique(),
               "classes": CLASSES, "checkpoint_provenance": provenance, "metrics": aggregate,
               "patient_bootstrap_macro_auroc_ci95": ci, "ae_anomaly": anomaly,
               "environment": {"torch": torch.__version__, "numpy": np.__version__, "device": str(device)}}
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    metric_table = pd.DataFrame([{"model": name, **metrics} for name, metrics in aggregate.items()])
    text = ["# Frozen baseline error analysis: validation fold 9", "",
            f"Preprocessing variant: {args.variant}.", "",
            f"Records: {len(frame)}; patients: {frame.patient_id.nunique()}. No fold 10 inference or retraining.",
            "", "## Aggregate scores", "", table(metric_table, ["model", "macro_auroc", "macro_auprc_ap", "fmax", "fmax_threshold", "micro_f1_at_0.5"]),
            "", "Fmax is optimized on these same validation labels; it is descriptive, not an independent estimate of a deployed threshold. All error counts below use 0.5 without tuning.",
            "", "## Per-class scores and errors", "", table(per_class, ["model", "class", "positive", "auroc", "auprc_ap", "fp", "fn", "precision", "recall"]),
            "", "## Paired patient bootstrap", "", f"95% percentile intervals, seed 42, {ci['valid_samples']} paired resamples:", ""]
    text += [f"- {name}: [{limits[0]:.4f}, {limits[1]:.4f}]" for name, limits in ci.items() if isinstance(limits, list)]
    text += ["", "These intervals reflect validation patient sampling, not variability across training seeds.",
             "", "## Shared and model-specific errors", "", table(overlap, list(overlap.columns)),
             "", "## Subgroups", "", table(subgroups, ["group", "model", "n", "label_error_rate", "any_label_error_rate", "positive_class_recall"]),
             "", "Subgroups overlap. No quality annotation means no recorded annotation, not proven clean signals. Differences may reflect diagnosis mix, prevalence and group size, rather than a causal quality effect.",
             "", "## Exploratory HYP ranking within STTC strata", "",
             table(hyp_groups, list(hyp_groups.columns)),
             "", "This follow-up tests whether the observed HYP recall gap also appears in threshold-free ranking. STTC is the true co-label, not a model prediction. AP is prevalence-sensitive; subgroup differences do not prove that the model relies on STTC cues.",
             "", "## Autoencoder (separate from classification)", "",
             f"Anomaly = any CD/HYP/MI/STTC label. Reconstruction MSE AUROC={anomaly['auroc']:.4f}; AP={anomaly['auprc_ap']:.4f}; prevalence={anomaly['positive_prevalence']:.4f}.",
             "The AE neither supplies features to the Transformer nor gates its predictions in this evaluation.",
             "", "## Shared high-confidence disagreements with labels", "",
             table(hard, ["ecg_id", "class", "kind", "true_labels", "cnn_probability", "transformer_probability"]),
             "", "These are disagreements with dataset labels, not adjudicated clinical errors. ECG reports and waveforms require expert review before inferring label mistakes.",
             "", "![Class metrics](class_metrics.png)", "", "![Shared FN](shared_fn_example.png)", "", "![Shared FP](shared_fp_example.png)", ""]
    (out / "REPORT.md").write_text("\n".join(text), encoding="utf-8")
    figures(out, per_class, hard, frame, x, y, predictions,
            waveform_units="mV (before checkpoint RMS scaling)" if raw else "per-record/per-lead z-score")
    print(metric_table.to_string(index=False), flush=True)
    print(f"Artifacts: {out}", flush=True)


if __name__ == "__main__":
    main()
