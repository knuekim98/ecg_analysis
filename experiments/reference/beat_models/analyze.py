"""Compare uploaded Approach A predictions using paired validation patients."""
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
from sklearn.metrics import average_precision_score, f1_score, precision_recall_curve, roc_auc_score
from tqdm.auto import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from ecg.beat.cache import CLASSES, ROOT
from ecg.beat.evaluate import score_predictions
from ecg.beat.models import ATTENTION_NAMES

STAGE1 = ["global-cnn", "beat-mean", "fusion-mean", "fusion-uniform"]
STAGE2 = ["beat-transformer", "beat-transformer-no-rr", "fusion-transformer"]


def f1_diagnostics(labels, probabilities, fmax_threshold):
    """Descriptive validation F1; per-class thresholds are fitted on these labels."""
    per_class = []
    for k in range(labels.shape[1]):
        precision, recall, thresholds = precision_recall_curve(labels[:, k], probabilities[:, k])
        scores = 2 * precision[:-1] * recall[:-1] / np.maximum(precision[:-1] + recall[:-1], 1e-12)
        per_class.append(float(thresholds[np.argmax(scores)]))
    rows = []
    for policy, threshold in [("fixed_0.5", .5), ("validation_sample_Fmax", fmax_threshold),
                              ("validation_per_class_F1", per_class)]:
        predicted = probabilities >= threshold
        rows.append({"threshold_policy": policy, "thresholds": threshold,
                     "micro_f1": float(f1_score(labels, predicted, average="micro", zero_division=0)),
                     "macro_f1": float(f1_score(labels, predicted, average="macro", zero_division=0))})
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", type=int, choices=(1, 2, 3, 4), default=1)
    parser.add_argument("--checkpoint-dir", type=Path, default=ROOT / "checkpoints/reference/beat_models")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data/ptb-xl/1.0.3")
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args()
    args.output_dir = args.output_dir or ROOT / f"outputs/reference/beat_models/stage{args.stage}"
    names = STAGE1 + (STAGE2 if args.stage >= 2 else [])
    if args.stage >= 3:
        names += ["beat-mean-jitter"]
    if args.stage == 4:
        names += list(ATTENTION_NAMES)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    metadata = pd.read_csv(args.data_dir / "ptbxl_database.csv", index_col="ecg_id")
    runs, predictions, aggregate, per_class, provenance, f1_rows = {}, {}, [], [], {}, []
    reference = None
    for name in names:
        stem = f"a_{name}_qrs-v1_seed42"
        folder = args.checkpoint_dir / (stem + "_validation")
        run = json.loads((folder / "run.json").read_text())
        frame = pd.read_csv(folder / "validation_predictions.csv").set_index("ecg_id")
        if run["model_name"] != name or run["classes"] != CLASSES or not frame.index.is_unique:
            raise ValueError(f"Unexpected model/labels/record IDs: {name}")
        if reference is None:
            reference = frame
        else:
            columns = ["true_" + c for c in CLASSES] + ["source", "n_beats"]
            if not frame.index.equals(reference.index) or not frame[columns].equals(reference[columns]):
                raise ValueError("Experiments do not share records/labels/window counts")
        if not metadata.loc[frame.index].strat_fold.eq(9).all():
            raise ValueError("Only fold 9 predictions may be compared")
        y = frame[["true_" + c for c in CLASSES]].to_numpy()
        p = frame[["p_" + c for c in CLASSES]].to_numpy()
        if not np.isfinite(p).all() or ((p < 0) | (p > 1)).any():
            raise ValueError("Invalid probabilities")
        metrics = score_predictions(y, p)
        if any(not np.isclose(metrics[k], run["validation"][k], atol=1e-7) for k in metrics):
            raise ValueError(f"Exported predictions and metrics disagree: {name}")
        runs[name], predictions[name] = run, p
        f1_rows.extend({"model": name, **row} for row in f1_diagnostics(y, p, metrics["fmax_threshold"]))
        aggregate.append({"model": name, "parameters": run["parameters"], "best_epoch": run["best_epoch"],
                          "training_seconds": run["training_seconds"], **metrics})
        for k, c in enumerate(CLASSES):
            per_class.append({"model": name, "class": c, "positive": int(y[:, k].sum()),
                              "auroc": roc_auc_score(y[:, k], p[:, k]),
                              "ap": average_precision_score(y[:, k], p[:, k])})
        provenance[name] = {"file": stem + ".pt", "sha256": hashlib.sha256(
            (args.checkpoint_dir / (stem + ".pt")).read_bytes()).hexdigest()}
    for field in ["seed", "normalization", "qrs_cache_sha256", "batch_size", "lr", "weight_decay",
                  "max_epochs", "patience", "torch_version"]:
        if any(runs[name][field] != runs[names[0]][field] for name in names):
            raise ValueError(f"Unmatched training setting: {field}")
    patient_ids = metadata.loc[reference.index, "patient_id"].to_numpy()
    _, group = np.unique(patient_ids, return_inverse=True)
    members = [np.flatnonzero(group == i) for i in range(group.max() + 1)]
    rng = np.random.default_rng(42)
    samples = {name: [] for name in names}
    for _ in tqdm(range(500), desc="Paired patient bootstrap", mininterval=1):
        index = np.concatenate([members[i] for i in rng.integers(0, len(members), len(members))])
        if any(len(np.unique(y[index, k])) != 2 for k in range(5)):
            continue
        for name, p in predictions.items():
            samples[name].append(roc_auc_score(y[index], p[index], average="macro"))
    pairs = [("beat-mean", "global-cnn"), ("fusion-mean", "fusion-uniform"),
             ("fusion-mean", "beat-mean"), ("fusion-uniform", "global-cnn")]
    if args.stage >= 2:
        pairs += [("beat-transformer", "beat-mean"),
                  ("beat-transformer-no-rr", "beat-mean"),
                  ("beat-transformer", "beat-transformer-no-rr"),
                  ("fusion-transformer", "fusion-mean")]
    if args.stage >= 3:
        pairs += [("beat-mean-jitter", "beat-mean"), ("beat-mean-jitter", "global-cnn")]
    if args.stage == 4:
        pairs += [(name, "beat-mean-jitter") for name in ATTENTION_NAMES]
        pairs += [("beat-class-attention-jitter", "beat-attention-jitter")]
    comparisons = []
    for a, b in pairs:
        delta = np.asarray(samples[a]) - np.asarray(samples[b])
        low, high = np.quantile(delta, [.025, .975])
        comparisons.append({"contrast": f"{a} minus {b}",
            "delta_macro_auroc": runs[a]["validation"]["macro_auroc"] - runs[b]["validation"]["macro_auroc"],
            "ci95_low": float(low), "ci95_high": float(high)})
    summary = {"split": "fold9", "records": len(y), "patients": len(members),
               "paired_bootstrap_samples": len(samples[names[0]]), "checkpoint_provenance": provenance,
               "aggregate": aggregate, "comparisons": comparisons}
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    pd.DataFrame(aggregate).to_csv(args.output_dir / "comparison.csv", index=False)
    pd.DataFrame(comparisons).to_csv(args.output_dir / "paired_deltas.csv", index=False)
    pd.DataFrame(per_class).to_csv(args.output_dir / "class_metrics.csv", index=False)
    pd.DataFrame(f1_rows).to_csv(args.output_dir / "f1_definitions.csv", index=False)

    fig, axes = plt.subplots(1, 3, figsize=(17, 4.5))
    for name in names:
        history = runs[name]["history"]
        epochs = [v["epoch"] for v in history]
        axes[0].plot(epochs, [v["train_loss"] for v in history], label=name)
        axes[1].plot(epochs, [v["val_loss"] for v in history], label=name)
        group = pd.DataFrame(per_class).query("model == @name")
        axes[2].plot(group["class"], group.auroc, marker="o", label=name)
    for ax, title in zip(axes, ["Train BCE", "Validation BCE", "Per-class AUROC"]):
        ax.set_title(title)
        ax.grid(alpha=.2)
    axes[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(args.output_dir / f"stage{args.stage}_comparison.png", dpi=180)
    plt.close(fig)
    print(pd.DataFrame(aggregate).to_string(index=False))
    print(pd.DataFrame(comparisons).to_string(index=False))


if __name__ == "__main__":
    main()
