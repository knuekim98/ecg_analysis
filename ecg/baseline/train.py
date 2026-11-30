"""Train the PTB-XL CNN or AE-Transformer baseline; select checkpoints on validation."""
import argparse
from pathlib import Path

import numpy as np
import torch
from torch import nn
from tqdm.auto import tqdm

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from ecg.baseline.ae_tf_model import ECGAutoencoder, ECGTransformer
from ecg.baseline.cnn_model import ECGCNN
from ecg.baseline.metrics import evaluate
from ecg.baseline.preprocessing import DATA_DIR, SEED, build_dataloaders, seed_everything


def train_epoch(model, loader, optimizer, device, criterion, task, mixup_alpha=0.0):
    model.train()
    total, batches = 0.0, 0
    for x, y, is_normal in tqdm(loader, desc=task, leave=False):
        if task == "Autoencoder":
            x = x[is_normal.bool()]
            if not len(x):
                continue
            target = x.to(device, non_blocking=True)
        else:
            target = y.to(device, non_blocking=True)
        x = x.to(device, non_blocking=True)
        if task == "Transformer" and mixup_alpha > 0:
            lam = float(np.random.beta(mixup_alpha, mixup_alpha))
            perm = torch.randperm(len(x), device=device)
            x = lam * x + (1 - lam) * x[perm]
            target = lam * target + (1 - lam) * target[perm]
        optimizer.zero_grad(set_to_none=True)
        loss = criterion(model(x), target)
        loss.backward()
        optimizer.step()
        total += loss.item()
        batches += 1
    return total / max(batches, 1)


@torch.no_grad()
def validation_loss(model, loader, device, criterion, normal_only=False, reconstruction=False):
    model.eval()
    total, batches = 0.0, 0
    for x, y, is_normal in loader:
        if normal_only:
            keep = is_normal.bool()
            x, y = x[keep], y[keep]
            if not len(x):
                continue
        x = x.to(device, non_blocking=True)
        target = x if reconstruction else y.to(device, non_blocking=True)
        total += criterion(model(x), target).item()
        batches += 1
    return total / max(batches, 1)


def fit(model, train_loader, val_loader, device, epochs, patience, lr,
        task, normal_only=False, mixup_alpha=0.0):
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    criterion = nn.MSELoss() if task == "Autoencoder" else nn.BCEWithLogitsLoss()
    best_loss, best_state, stale = float("inf"), None, 0
    for epoch in range(1, epochs + 1):
        train_loss = train_epoch(model, train_loader, optimizer, device, criterion,
                                 task, mixup_alpha)
        val_loss = validation_loss(model, val_loader, device, criterion,
                                   normal_only, task == "Autoencoder")
        print(f"{task.lower()} epoch {epoch:02d}/{epochs}: train_loss={train_loss:.4f} val_loss={val_loss:.4f}")
        if val_loss < best_loss:
            best_loss, stale = val_loss, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            stale += 1
            if stale >= patience:
                print(f"early stopping after {patience} validation checks without improvement")
                break
    model.load_state_dict(best_state)
    return model


@torch.no_grad()
def validation_metrics(model, loader, device):
    model.eval()
    labels, probabilities = [], []
    for x, y, _ in loader:
        logits = model(x.to(device, non_blocking=True))
        labels.append(y.numpy())
        probabilities.append(torch.sigmoid(logits).cpu().numpy())
    return evaluate(np.concatenate(labels), np.concatenate(probabilities))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=["cnn", "ae-transformer"], default="cnn")
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--cache-dir", type=Path, default=None)
    parser.add_argument("--local-cache-dir", type=Path, default=None)
    parser.add_argument("--sampling-rate", type=int, choices=[100, 500], default=100)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--mixup-alpha", type=float, default=0.2,
                        help="AE-Transformer MixUp strength; 0 disables MixUp")
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--normalization", choices=["train_rms_v1", "record_zscore"],
                        default="train_rms_v1", help="Preprocessing control for paired-seed experiments")
    args = parser.parse_args()

    cohort = "train_rms" if args.normalization == "train_rms_v1" else "record_zscore"
    args.output_dir = args.output_dir or Path(__file__).resolve().parents[2] / "checkpoints/reference/baselines" / cohort
    seed_everything(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    loaders, classes = build_dataloaders(
        args.data_dir, args.batch_size, args.sampling_rate, args.seed,
        args.num_workers, args.cache_dir, args.local_cache_dir,
        normalization={"method": "record_zscore"} if args.normalization == "record_zscore" else None,
    )
    normalization = loaders["train"].dataset.normalization
    print("preprocessing:", normalization)
    settings = {"classes": classes, "sampling_rate": args.sampling_rate, "seed": args.seed,
                "normalization": normalization, "batch_size": args.batch_size,
                "lr": args.lr, "epochs": args.epochs, "patience": args.patience}
    args.output_dir.mkdir(parents=True, exist_ok=True)
    variant = "train-rms-v1" if args.normalization == "train_rms_v1" else "record-zscore"
    seed_tag = "" if args.seed == 42 else f"_seed{args.seed}"

    if args.model == "cnn":
        model = ECGCNN(len(classes)).to(device)
        fit(model, loaders["train"], loaders["val"], device, args.epochs,
            args.patience, args.lr, "CNN")
        checkpoint = args.output_dir / f"cnn_superdiag5_{args.sampling_rate}hz_{variant}{seed_tag}.pt"
        torch.save({"model": model.state_dict(), **settings}, checkpoint)
    else:
        autoencoder = ECGAutoencoder().to(device)
        fit(autoencoder, loaders["train"], loaders["val"], device, args.epochs,
            args.patience, args.lr, "Autoencoder", normal_only=True)
        transformer = ECGTransformer(len(classes)).to(device)
        fit(transformer, loaders["train"], loaders["val"], device, args.epochs,
            args.patience, args.lr, "Transformer", mixup_alpha=args.mixup_alpha)
        checkpoint = args.output_dir / (
            f"ae_tf_superdiag5_{args.sampling_rate}hz_mixup{args.mixup_alpha:g}_{variant}{seed_tag}.pt"
        )
        torch.save({"autoencoder": autoencoder.state_dict(),
                    "transformer": transformer.state_dict(), "mixup_alpha": args.mixup_alpha,
                    **settings}, checkpoint)
        model = transformer

    print("validation:", validation_metrics(model, loaders["val"], device))
    print(f"saved: {checkpoint}")


if __name__ == "__main__":
    main()
