"""Train/evaluate CNN or AE anomaly gate + Transformer classifier."""
import argparse
from pathlib import Path

import numpy as np
import torch
from torch import nn
from sklearn.metrics import f1_score, fbeta_score, precision_score, recall_score
from tqdm.auto import tqdm

from models import ECGAutoencoder, ECGCNN, ECGTransformer, ECGTransformerLegacy
from preprocessing import DATA_DIR, SEED, build_dataloaders, seed_everything


def train_epoch(model, loader, optimizer, device, criterion, mode="classifier",
                normal_only=False, progress="train", mixup_alpha=0.0):
    model.train()
    total, batches = 0.0, 0
    bar = tqdm(loader, desc=progress, leave=False)
    for x, y, is_normal in bar:
        if normal_only:
            keep = is_normal.bool()
            x = x[keep]
            if not len(x):
                continue
        x = x.to(device, non_blocking=True)
        if mode == "ae":
            target = x
        else:
            target = y.to(device, non_blocking=True)
            if mixup_alpha > 0:
                lam = float(np.random.beta(mixup_alpha, mixup_alpha))
                perm = torch.randperm(x.size(0), device=device)
                x = lam * x + (1 - lam) * x[perm]
                target = lam * target + (1 - lam) * target[perm]
        optimizer.zero_grad(set_to_none=True)
        loss = criterion(model(x), target)
        loss.backward()
        optimizer.step()
        total += loss.item()
        batches += 1
        bar.set_postfix(loss=f"{loss.item():.4f}")
    return total / max(1, batches)


@torch.no_grad()
def reconstruction_scores(model, loader, device):
    model.eval()
    scores, normals = [], []
    for x, _, is_normal in loader:
        x = x.to(device, non_blocking=True)
        scores.extend((model(x) - x).square().mean((1, 2)).cpu().tolist())
        normals.extend(is_normal.tolist())
    return np.asarray(scores), np.asarray(normals, dtype=bool)


@torch.no_grad()
def collect_predictions(model, loader, device):
    model.eval()
    labels, probs = [], []
    for x, y, _ in loader:
        logits = model(x.to(device, non_blocking=True))
        labels.append(y.numpy())
        probs.append(torch.sigmoid(logits).cpu().numpy())
    return np.concatenate(labels), np.concatenate(probs)


def f1_thresholds(labels, probs, step=0.05):
    thresholds = []
    for i in range(labels.shape[1]):
        if labels[:, i].sum() == 0:
            thresholds.append(0.5)
            continue
        candidates = np.arange(0.1, 0.901, step)
        scores = [f1_score(labels[:, i], probs[:, i] >= t, zero_division=0) for t in candidates]
        thresholds.append(float(candidates[int(np.argmax(scores))]))
    return np.asarray(thresholds)


def micro_f1_thresholds(labels, probs, step=0.01):
    """Coordinate-search per-class cutoffs against validation micro-F1."""
    candidates = np.arange(0.1, 0.901, step)
    thresholds = np.full(labels.shape[1], 0.5)
    best = f1_score(labels, probs >= thresholds, average="micro", zero_division=0)
    for _ in range(3):
        improved = False
        for i in range(labels.shape[1]):
            scores = []
            for candidate in candidates:
                trial = thresholds.copy()
                trial[i] = candidate
                scores.append(f1_score(labels, probs >= trial, average="micro", zero_division=0))
            j = int(np.argmax(scores))
            if scores[j] > best:
                thresholds[i] = candidates[j]
                best = scores[j]
                improved = True
        if not improved:
            break
    return thresholds


def best_anomaly_threshold(scores, is_normal, beta=0.5):
    is_anomaly = ~is_normal
    candidates = np.quantile(scores, np.linspace(0.01, 0.99, 99))
    scores_f = [fbeta_score(is_anomaly, scores >= t, beta=beta, zero_division=0)
                for t in candidates]
    return float(candidates[int(np.argmax(scores_f))])


def best_pipeline_threshold(scores, labels, probs, class_thresholds):
    candidates = np.quantile(scores, np.linspace(0.01, 0.99, 99))
    class_preds = probs >= class_thresholds
    f1s = [f1_score(labels, class_preds & (scores >= t)[:, None],
                     average="micro", zero_division=0) for t in candidates]
    return float(candidates[int(np.argmax(f1s))])


def train_classifier(model, loader, val_loader, device, epochs, lr, patience, mixup_alpha):
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    criterion = nn.BCEWithLogitsLoss()
    best_val, best_state, stale = float("inf"), None, 0
    for epoch in range(1, epochs + 1):
        loss = train_epoch(model, loader, optimizer, device, criterion,
                           progress=f"Transformer {epoch}/{epochs}",
                           mixup_alpha=mixup_alpha)
        model.eval()
        val_loss, n = 0.0, 0
        with torch.no_grad():
            for x, y, _ in val_loader:
                x, y = x.to(device), y.to(device)
                val_loss += criterion(model(x), y).item()
                n += 1
        val_loss /= max(n, 1)
        print(f"classifier epoch {epoch:02d}/{epochs}: train_loss={loss:.4f} val_loss={val_loss:.4f}")
        if val_loss < best_val:
            best_val, stale = val_loss, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            stale += 1
            if stale >= patience:
                break
    model.load_state_dict(best_state)


@torch.no_grad()
def evaluate_classifier(model, loader, device, anomaly_model=None, threshold=None,
                        thresholds=None):
    model.eval()
    true, pred = [], []
    abnormal_true, abnormal_pred = [], []
    anomaly_true, anomaly_pred = [], []
    for x, y, is_normal in loader:
        x = x.to(device)
        logits = model(x)
        detected = torch.ones(len(x), dtype=torch.bool, device=device)
        if anomaly_model is not None:
            anomaly_model.eval()
            error = (anomaly_model(x) - x).square().mean((1, 2))
            detected = error > threshold
            anomaly_true.extend((~is_normal.bool()).tolist())
            anomaly_pred.extend(detected.cpu().tolist())
        # Gated anomalies below threshold produce an all-zero label vector.
        cutoff = torch.tensor(0.5 if thresholds is None else thresholds,
                              device=device, dtype=logits.dtype)
        class_pred = torch.sigmoid(logits) >= cutoff
        p = class_pred & detected[:, None]
        true.append(y.numpy())
        pred.append(p.cpu().numpy())
        abnormal = ~is_normal.bool()
        abnormal_true.extend(y[abnormal].numpy())
        abnormal_pred.extend(class_pred[abnormal].cpu().numpy())
    y_true, y_pred = np.concatenate(true), np.concatenate(pred)
    metrics = {
        "micro_f1": f1_score(y_true, y_pred, average="micro", zero_division=0),
        "macro_f1": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "micro_precision": precision_score(y_true, y_pred, average="micro", zero_division=0),
        "micro_recall": recall_score(y_true, y_pred, average="micro", zero_division=0),
    }
    if anomaly_true:
        metrics["anomaly_precision"] = precision_score(anomaly_true, anomaly_pred, zero_division=0)
        metrics["anomaly_recall"] = recall_score(anomaly_true, anomaly_pred, zero_division=0)
        metrics["anomaly_f1"] = f1_score(anomaly_true, anomaly_pred, zero_division=0)
    if abnormal_true:
        metrics["abnormal_only_micro_f1"] = f1_score(abnormal_true, abnormal_pred,
                                                       average="micro", zero_division=0)
    return metrics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["cnn", "ae-transformer"], default="cnn")
    parser.add_argument("--transformer-arch", choices=["cnn-stem", "legacy"], default="cnn-stem")
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--output-dir", type=Path, default=Path("checkpoints"))
    parser.add_argument("--sampling-rate", type=int, choices=[100, 500], default=100)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--cache-dir", type=Path, default=None,
                        help="Persistent directory for a packed float16 ECG cache")
    parser.add_argument("--local-cache-dir", type=Path, default=None,
                        help="Copy the packed cache here for faster training")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--mixup-alpha", type=float, default=0.2,
                        help="MixUp strength for the AE-Transformer classifier; 0 disables it")
    parser.add_argument("--eval-only", action="store_true",
                        help="Re-evaluate a saved AE-Transformer checkpoint without retraining")
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--lr", type=float, default=3e-4)
    args = parser.parse_args()
    seed_everything(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    loaders, classes = build_dataloaders(args.data_dir, args.batch_size,
                                         args.sampling_rate, args.seed,
                                         num_workers=args.num_workers,
                                         cache_dir=args.cache_dir,
                                         local_cache_dir=args.local_cache_dir)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_name = (f"cnn_{args.sampling_rate}hz.pt" if args.model == "cnn" else
                       f"ae-transformer-{args.transformer_arch}-mixup{args.mixup_alpha:g}_"
                       f"{args.sampling_rate}hz.pt")
    checkpoint = args.output_dir / checkpoint_name

    if args.eval_only:
        if args.model != "ae-transformer":
            parser.error("--eval-only currently supports only ae-transformer")
        state = torch.load(checkpoint, map_location=device, weights_only=False)
        transformer_class = ECGTransformerLegacy if args.transformer_arch == "legacy" else ECGTransformer
        ae, transformer = ECGAutoencoder().to(device), transformer_class(len(classes)).to(device)
        ae.load_state_dict(state["autoencoder"])
        transformer.load_state_dict(state["transformer"])
        val_scores, val_normal = reconstruction_scores(ae, loaders["val"], device)
        val_y, val_p = collect_predictions(transformer, loaders["val"], device)
        class_thresholds = micro_f1_thresholds(val_y, val_p)
        pipeline_threshold = best_pipeline_threshold(val_scores, val_y, val_p, class_thresholds)
        recall_balanced_threshold = best_anomaly_threshold(val_scores, val_normal, beta=0.75)
        precision_threshold = best_anomaly_threshold(val_scores, val_normal)
        print(f"validation micro-F1 gate threshold: {pipeline_threshold:.6f}")
        print(f"validation anomaly F0.75 gate threshold: {recall_balanced_threshold:.6f}")
        print(f"validation anomaly F0.5 gate threshold: {precision_threshold:.6f}")
        print("test (ungated Transformer):", evaluate_classifier(
            transformer, loaders["test"], device, thresholds=class_thresholds))
        print("test (micro-F1 threshold):", evaluate_classifier(
            transformer, loaders["test"], device, ae, pipeline_threshold, class_thresholds))
        print("test (anomaly F0.75 threshold):", evaluate_classifier(
            transformer, loaders["test"], device, ae, recall_balanced_threshold, class_thresholds))
        print("test (anomaly F0.5 threshold):", evaluate_classifier(
            transformer, loaders["test"], device, ae, precision_threshold, class_thresholds))
        return

    if args.model == "cnn":
        model = ECGCNN(len(classes)).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
        criterion = nn.BCEWithLogitsLoss()
        best_val = float("inf")
        stale = 0
        for epoch in range(1, args.epochs + 1):
            loss = train_epoch(model, loaders["train"], optimizer, device, criterion,
                               progress=f"CNN {epoch}/{args.epochs}")
            model.eval()
            val_loss, n = 0.0, 0
            with torch.no_grad():
                for x, y, _ in loaders["val"]:
                    x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
                    val_loss += criterion(model(x), y).item()
                    n += 1
            val_loss /= max(n, 1)
            print(f"epoch {epoch:02d}/{args.epochs}: train_loss={loss:.4f} val_loss={val_loss:.4f}")
            if val_loss < best_val:
                best_val = val_loss
                stale = 0
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                val_y, val_p = collect_predictions(model, loaders["val"], device)
                thresholds = f1_thresholds(val_y, val_p)
                torch.save({"model": best_state, "classes": classes,
                            "thresholds": thresholds, "seed": args.seed,
                            "sampling_rate": args.sampling_rate}, checkpoint)
            else:
                stale += 1
                if stale >= args.patience:
                    print(f"early stopping after {args.patience} epochs without validation improvement")
                    break
        state = torch.load(checkpoint, map_location=device, weights_only=False)
        model.load_state_dict(state["model"])
        print("test:", evaluate_classifier(model, loaders["test"], device,
                                            thresholds=state["thresholds"]))
    else:
        ae = ECGAutoencoder().to(device)
        ae_optimizer = torch.optim.AdamW(ae.parameters(), lr=args.lr)
        best_val, best_state, stale = float("inf"), None, 0
        for epoch in range(1, args.epochs + 1):
            loss = train_epoch(ae, loaders["train"], ae_optimizer, device,
                               nn.MSELoss(), mode="ae", normal_only=True,
                               progress=f"Autoencoder {epoch}/{args.epochs}")
            print(f"autoencoder epoch {epoch:02d}/{args.epochs}: normal_train_mse={loss:.4f}")
            val_scores, val_normal = reconstruction_scores(ae, loaders["val"], device)
            normal_val_loss = float(val_scores[val_normal].mean())
            if normal_val_loss < best_val:
                best_val, stale = normal_val_loss, 0
                best_state = {k: v.detach().cpu().clone() for k, v in ae.state_dict().items()}
            else:
                stale += 1
                if stale >= args.patience:
                    print(f"autoencoder early stopping after {args.patience} validation checks without improvement")
                    break
        ae.load_state_dict(best_state)
        val_scores, val_normal = reconstruction_scores(ae, loaders["val"], device)
        if not val_normal.any() or val_normal.all():
            raise RuntimeError("Validation split contains no NORM records; cannot set anomaly threshold.")
        threshold = best_anomaly_threshold(val_scores, val_normal)
        # Include normal records as all-zero diagnostic targets so false gate
        # positives can be rejected by the classifier.
        transformer_class = ECGTransformerLegacy if args.transformer_arch == "legacy" else ECGTransformer
        transformer = transformer_class(len(classes)).to(device)
        train_classifier(transformer, loaders["train"], loaders["val"],
                         device, args.epochs, args.lr, args.patience, args.mixup_alpha)
        val_all_y, val_all_p = collect_predictions(transformer, loaders["val"], device)
        class_thresholds = micro_f1_thresholds(val_all_y, val_all_p)
        threshold = best_pipeline_threshold(val_scores, val_all_y, val_all_p, class_thresholds)
        recall_balanced_threshold = best_anomaly_threshold(val_scores, val_normal, beta=0.75)
        precision_threshold = best_anomaly_threshold(val_scores, val_normal)
        torch.save({"autoencoder": ae.state_dict(), "transformer": transformer.state_dict(),
                    "classes": classes, "threshold": threshold,
                    "recall_balanced_threshold": recall_balanced_threshold,
                    "precision_threshold": precision_threshold,
                    "class_thresholds": class_thresholds, "seed": args.seed,
                    "sampling_rate": args.sampling_rate}, checkpoint)
        print(f"validation micro-F1 gate threshold: {threshold:.6f}")
        print(f"validation anomaly F0.75 gate threshold: {recall_balanced_threshold:.6f}")
        print(f"validation anomaly F0.5 gate threshold: {precision_threshold:.6f}")
        print("test (ungated Transformer):", evaluate_classifier(
            transformer, loaders["test"], device, thresholds=class_thresholds))
        print("test (micro-F1 threshold):", evaluate_classifier(
            transformer, loaders["test"], device, ae, threshold, class_thresholds))
        print("test (anomaly F0.75 threshold):", evaluate_classifier(
            transformer, loaders["test"], device, ae, recall_balanced_threshold, class_thresholds))
        print("test (anomaly F0.5 threshold):", evaluate_classifier(
            transformer, loaders["test"], device, ae, precision_threshold, class_thresholds))
    print(f"saved: {checkpoint}")


if __name__ == "__main__":
    main()
