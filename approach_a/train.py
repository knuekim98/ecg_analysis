"""Train QRS-context/global classifiers; validation loss selects the checkpoint."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

import torch
from torch import nn
from tqdm.auto import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from approach_a.cache import PEAK_FILE, ROOT
from approach_a.evaluate import evaluate_model, move_batch
from approach_a.models import ApproachAModel, MODEL_NAMES
from approach_a.preprocessing import build_dataloaders


def epoch_loss(model, loader, device, criterion, optimizer=None, description="Validation"):
    model.train(optimizer is not None)
    total, count = 0.0, 0
    with torch.set_grad_enabled(optimizer is not None):
        bar = tqdm(loader, desc=description, leave=False)
        for batch in bar:
            batch = move_batch(batch, device)
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(batch), batch["labels"])
            if not torch.isfinite(loss):
                raise ValueError("Non-finite loss")
            if optimizer is not None:
                loss.backward()
                optimizer.step()
            n = len(batch["labels"])
            total += loss.item() * n
            count += n
            bar.set_postfix(loss=f"{loss.item():.4f}")
    return total / count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=MODEL_NAMES, default="beat-mean")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data/ptb-xl/1.0.3")
    parser.add_argument("--cache-dir", type=Path, default=ROOT / "data/cache")
    parser.add_argument("--local-cache-dir", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "checkpoints/approach_a")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if min(args.epochs, args.patience, args.batch_size) < 1 or args.lr <= 0:
        parser.error("epochs, patience, batch size and learning rate must be positive")
    loaders, classes, manifest = build_dataloaders(
        args.data_dir, args.cache_dir, args.local_cache_dir, args.batch_size, args.seed,
        args.num_workers, uniform=args.model == "fusion-uniform")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = ApproachAModel(args.model).to(device)
    parameters = sum(p.numel() for p in model.parameters())
    normalization = loaders["train"].dataset.normalization
    print(f"{args.model}: device={device}, parameters={parameters:,}, normalization={normalization}", flush=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=.01)
    criterion = nn.BCEWithLogitsLoss()
    best_loss, best_state, best_epoch, stale = float("inf"), None, 0, 0
    history = []
    started = time.perf_counter()
    for epoch in range(1, args.epochs + 1):
        train_loss = epoch_loss(model, loaders["train"], device, criterion, optimizer,
                                 f"{args.model} {epoch}/{args.epochs}")
        val_loss = epoch_loss(model, loaders["val"], device, criterion)
        history.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss})
        print(f"epoch {epoch:02d}/{args.epochs}: train_loss={train_loss:.4f} val_loss={val_loss:.4f}", flush=True)
        if val_loss < best_loss:
            best_loss, best_epoch, stale = val_loss, epoch, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            stale += 1
            if stale >= args.patience:
                print("early stopping", flush=True)
                break
    model.load_state_dict(best_state)
    settings = {"model_name": args.model, "classes": classes, "seed": args.seed,
                "normalization": normalization, "qrs_manifest": manifest,
                "qrs_cache_sha256": hashlib.sha256((args.cache_dir / PEAK_FILE).read_bytes()).hexdigest(),
                "batch_size": args.batch_size, "lr": args.lr, "weight_decay": .01,
                "max_epochs": args.epochs, "patience": args.patience, "best_epoch": best_epoch,
                "parameters": parameters, "training_seconds": time.perf_counter() - started,
                "history": history, "torch_version": str(torch.__version__)}
    args.output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = args.output_dir / f"a_{args.model}_qrs-v1_seed{args.seed}.pt"
    torch.save({"model": best_state, **settings}, checkpoint)
    report_dir = checkpoint.parent / (checkpoint.stem + "_validation")
    metrics = evaluate_model(model, loaders["val"], device, report_dir)
    (report_dir / "run.json").write_text(json.dumps({**settings, "validation": metrics["overall"]}, indent=2),
                                         encoding="utf-8")
    print(f"saved: {checkpoint}", flush=True)


if __name__ == "__main__":
    main()
