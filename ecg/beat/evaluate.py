"""Evaluate a saved Approach A model on validation fold 9 without refitting scaling."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, roc_auc_score
from tqdm.auto import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from ecg.beat.cache import CLASSES, PEAK_FILE, ROOT
from ecg.beat.models import ApproachAModel
from ecg.beat.preprocessing import build_dataloaders
from ecg.baseline.metrics import evaluate


def move_batch(batch, device):
    return {k: value.to(device, non_blocking=True) if torch.is_tensor(value) else value
            for k, value in batch.items()}


def score_predictions(labels, probabilities):
    metrics = {**evaluate(labels, probabilities),
               "macro_ap": float(average_precision_score(labels, probabilities, average="macro"))}
    no_sttc = labels[:, 4] == 0
    metrics["hyp_auroc_without_sttc"] = (
        float(roc_auc_score(labels[no_sttc, 1], probabilities[no_sttc, 1]))
        if len(np.unique(labels[no_sttc, 1])) == 2 else None)
    return metrics


@torch.inference_mode()
def evaluate_model(model, loader, device, output_dir, show_progress=True, split="fold9"):
    model.eval()
    labels, probabilities, ids, sources, counts = [], [], [], [], []
    for batch in tqdm(loader, desc="Validation predictions", leave=False, mininterval=1,
                       disable=not show_progress):
        probabilities.append(model(move_batch(batch, device)).sigmoid().cpu().numpy())
        labels.append(batch["labels"].numpy())
        ids.extend(batch["ecg_id"])
        sources.extend(batch["source"])
        counts.extend(batch["beat_mask"].sum(dim=1).tolist())
    y, p = np.concatenate(labels), np.concatenate(probabilities)
    metrics = {"split": split, "n_records": len(y), "overall": score_predictions(y, p),
               "records_without_beats": int(np.sum(np.asarray(counts) == 0)),
               "median_beats": float(np.median(counts)), "per_class": {}, "by_source": {}}
    for k, c in enumerate(CLASSES):
        pred = p[:, k] >= .5
        truth = y[:, k].astype(bool)
        metrics["per_class"][c] = {"positive": int(truth.sum()),
            "auroc": float(roc_auc_score(truth, p[:, k])),
            "ap": float(average_precision_score(truth, p[:, k])),
            "fp_at_0.5": int((pred & ~truth).sum()), "fn_at_0.5": int((~pred & truth).sum())}
    for source in sorted(set(sources)):
        keep = np.asarray(sources) == source
        metrics["by_source"][source] = {"n_records": int(keep.sum()), "macro_auroc":
            float(roc_auc_score(y[keep], p[keep], average="macro"))
            if all(len(np.unique(y[keep, k])) == 2 for k in range(5)) else None}
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    predictions = pd.DataFrame({"ecg_id": ids, "source": sources, "n_beats": counts})
    for k, c in enumerate(CLASSES):
        predictions[f"true_{c}"] = y[:, k]
        predictions[f"p_{c}"] = p[:, k]
    predictions.to_csv(output_dir / "validation_predictions.csv", index=False)
    (output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    pd.DataFrame(metrics["per_class"]).T.to_csv(output_dir / "class_metrics.csv")
    print("validation:", metrics["overall"], flush=True)
    return metrics


def main(model_class=ApproachAModel):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data/ptb-xl/1.0.3")
    parser.add_argument("--cache-dir", type=Path, default=ROOT / "data/cache")
    parser.add_argument("--local-cache-dir", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--num-workers", type=int, default=0)
    args = parser.parse_args()
    state = torch.load(args.checkpoint, map_location="cpu")
    if state["classes"] != CLASSES:
        raise ValueError("Checkpoint classes differ")
    digest = hashlib.sha256((args.cache_dir / PEAK_FILE).read_bytes()).hexdigest()
    if digest != state["qrs_cache_sha256"]:
        raise ValueError("Use the exact QRS cache used for training")
    loaders, _, manifest = build_dataloaders(
        args.data_dir, args.cache_dir, args.local_cache_dir, args.batch_size, state["seed"],
        args.num_workers, uniform=state["model_name"] == "fusion-uniform",
        normalization=state["normalization"])
    if manifest != state["qrs_manifest"]:
        raise ValueError("Checkpoint tokenization settings differ")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model_class(state["model_name"]).to(device)
    model.load_state_dict(state["model"])
    evaluate_model(model, loaders["val"], device,
                   args.output_dir or args.checkpoint.parent / (args.checkpoint.stem + "_validation"))


if __name__ == "__main__":
    main()
