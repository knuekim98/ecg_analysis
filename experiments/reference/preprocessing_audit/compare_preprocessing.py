"""Compare stored fold-9 predictions using paired patient bootstrap."""
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from tqdm.auto import tqdm

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from experiments.reference.preprocessing_audit.error_analysis import CLASSES, ROOT, table


def main():
    old_dir = ROOT / "outputs/reference/baselines/record_zscore"
    new_dir = ROOT / "outputs/reference/baselines/train_rms"
    old = pd.read_csv(old_dir / "validation_predictions.csv").set_index("ecg_id")
    new = pd.read_csv(new_dir / "validation_predictions.csv").set_index("ecg_id")
    if not old.index.is_unique or not new.index.is_unique or set(old.index) != set(new.index):
        raise ValueError("Prediction records differ")
    new = new.loc[old.index]
    label_columns = ["true_" + c for c in CLASSES]
    if not old[label_columns + ["patient_id"]].equals(new[label_columns + ["patient_id"]]):
        raise ValueError("Labels or patient assignments differ")
    y = old[label_columns].to_numpy()
    summaries = [json.loads((d / "summary.json").read_text()) for d in [old_dir, new_dir]]
    for summary in summaries:
        for info in summary["checkpoint_provenance"].values():
            cohort = "train_rms" if "train-rms-v1" in info["file"] else "record_zscore"
            path = ROOT / "checkpoints/reference/baselines" / cohort / info["file"]
            if hashlib.sha256(path.read_bytes()).hexdigest() != info["sha256"]:
                raise ValueError(f"Checkpoint changed since predictions were generated: {path}")
    _, patient_index = np.unique(old.patient_id, return_inverse=True)
    members = [np.flatnonzero(patient_index == i) for i in range(patient_index.max() + 1)]
    predictions = {model: [df[[f"{model}_p_{c}" for c in CLASSES]].to_numpy() for df in [old, new]]
                   for model in ["cnn", "transformer"]}
    rng = np.random.default_rng(42)
    differences = {model: [] for model in predictions}
    for _ in tqdm(range(500), desc="Old/new paired patient bootstrap"):
        index = np.concatenate([members[i] for i in rng.integers(0, len(members), len(members))])
        if any(len(np.unique(y[index, k])) != 2 for k in range(5)):
            continue
        no_sttc = index[y[index, 4] == 0]
        if len(np.unique(y[no_sttc, 1])) != 2:
            continue
        for model, pair in predictions.items():
            scores = []
            for p in pair:
                auc = roc_auc_score(y[index], p[index], average=None)
                scores.append(np.r_[auc.mean(), auc[1], roc_auc_score(y[no_sttc, 1], p[no_sttc, 1])])
            differences[model].append(scores[1] - scores[0])

    rows = []
    for model, pair in predictions.items():
        for metric_index, metric in enumerate(["macro_auroc", "HYP_auroc", "HYP_auroc_STTC0"]):
            values = []
            for p in pair:
                auc = roc_auc_score(y, p, average=None)
                values.append([auc.mean(), auc[1], roc_auc_score(y[y[:, 4] == 0, 1], p[y[:, 4] == 0, 1])][metric_index])
            lo, hi = np.quantile(np.asarray(differences[model])[:, metric_index], [.025, .975])
            rows.append({"model": model, "metric": metric, "record_zscore": values[0],
                         "train_rms": values[1], "delta": values[1] - values[0],
                         "delta_ci95_low": lo, "delta_ci95_high": hi})
    delta = pd.DataFrame(rows)
    delta.to_csv(new_dir / "preprocessing_comparison.csv", index=False)
    classes = pd.read_csv(old_dir / "class_metrics.csv").merge(
        pd.read_csv(new_dir / "class_metrics.csv"), on=["model", "class"], suffixes=["_old", "_new"])
    classes["auroc_delta"] = classes.auroc_new - classes.auroc_old
    classes["ap_delta"] = classes.auprc_ap_new - classes.auprc_ap_old
    classes.to_csv(new_dir / "class_preprocessing_comparison.csv", index=False)
    fig, ax = plt.subplots(figsize=(9, 4))
    for shift, (name, group) in zip([-.18, .18], classes.groupby("model", sort=False)):
        ax.bar(np.arange(5) + shift, group.auroc_delta, width=.36, label=name)
    ax.axhline(0, color="black", lw=.6)
    ax.set_xticks(np.arange(5), CLASSES)
    ax.set_ylabel("AUROC change: train RMS minus record z-score")
    ax.legend()
    ax.set_title("Preprocessing comparison: validation fold 9")
    fig.tight_layout()
    fig.savefig(new_dir / "preprocessing_delta.png", dpi=180)
    plt.close(fig)
    overall = pd.DataFrame([{"model": model, "preprocessing": variant, **summary["metrics"][model]}
                            for variant, summary in zip(["record-zscore", "train-rms-v1"], summaries)
                            for model in predictions])
    report = ["# Preprocessing comparison: validation fold 9", "",
              table(overall, ["model", "preprocessing", "macro_auroc", "macro_auprc_ap", "fmax"]), "",
              "## Paired deltas (new minus old)", "", table(delta, list(delta.columns)), "",
              "500 paired patient bootstrap samples, seed 42. These confidence intervals do not include training-seed variability.", "",
              "## Per-class ranking", "", table(classes, ["model", "class", "auroc_old", "auroc_new", "auroc_delta", "auprc_ap_old", "auprc_ap_new"]), "",
              "Both checkpoint pairs use seed 42. Historical checkpoints do not record all training settings; comparisons use the archived Colab settings as context.", "",
              "Fmax is optimized on validation, so it is descriptive rather than a held-out threshold performance estimate.", "",
              "![AUROC change](preprocessing_delta.png)", ""]
    (new_dir / "COMPARISON.md").write_text("\n".join(report), encoding="utf-8")
    print(overall.to_string(index=False))
    print(delta.to_string(index=False))


if __name__ == "__main__":
    main()
