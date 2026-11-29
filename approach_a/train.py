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


def epoch_loss(model, loader, device, criterion, optimizer=None, progress=None,
               postfix=None, metric_name="val", batch_loss=None):
    model.train(optimizer is not None)
    total, count = 0.0, 0
    if postfix is None:
        postfix = {}
    with torch.set_grad_enabled(optimizer is not None):
        for batch in loader:
            batch = move_batch(batch, device)
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(batch), batch["labels"]) if batch_loss is None else batch_loss(model, batch)
            if not torch.isfinite(loss):
                raise ValueError("Non-finite loss")
            if optimizer is not None:
                loss.backward()
                optimizer.step()
            n = len(batch["labels"])
            total += loss.item() * n
            count += n
            if progress is not None:
                postfix[metric_name] = f"{total / count:.4f}"
                progress.set_postfix(postfix, refresh=False)
                progress.update(1)
    return total / count


def main(model_class=ApproachAModel, model_names=MODEL_NAMES, family="a", setup=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=model_names,
                        default="beat-mean" if family == "a" else model_names[0])
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data/ptb-xl/1.0.3")
    parser.add_argument("--cache-dir", type=Path, default=ROOT / "data/cache")
    parser.add_argument("--local-cache-dir", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=ROOT / f"checkpoints/approach_{family}")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if min(args.epochs, args.patience, args.batch_size) < 1 or args.lr <= 0:
        parser.error("epochs, patience, batch size and learning rate must be positive")
    jitter = 4 if args.model.endswith("-jitter") else 0
    loaders, classes, manifest = build_dataloaders(
        args.data_dir, args.cache_dir, args.local_cache_dir, args.batch_size, args.seed,
        args.num_workers, uniform=args.model == "fusion-uniform", train_jitter=jitter)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, batch_loss, extra = ((model_class(args.model), None, {}) if setup is None else setup(args, classes))
    model = model.to(device)
    parameters = sum(p.numel() for p in model.parameters())
    normalization = loaders["train"].dataset.normalization
    print(f"{args.model}: device={device}, parameters={parameters:,}, normalization={normalization}", flush=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=.01)
    criterion = nn.BCEWithLogitsLoss()
    best_loss, best_state, best_epoch, stale = float("inf"), None, 0, 0
    history = []
    started = time.perf_counter()
    postfix = {}
    maximum_batches = args.epochs * (len(loaders["train"]) + len(loaders["val"]))
    with tqdm(total=maximum_batches, unit="batch", mininterval=1, dynamic_ncols=True) as progress:
        for epoch in range(1, args.epochs + 1):
            progress.set_description(f"{args.model} {epoch}/{args.epochs} train", refresh=False)
            train_loss = epoch_loss(model, loaders["train"], device, criterion, optimizer,
                                    progress, postfix, "train", batch_loss=batch_loss)
            progress.set_description(f"{args.model} {epoch}/{args.epochs} val", refresh=False)
            val_loss = epoch_loss(model, loaders["val"], device, criterion,
                                  progress=progress, postfix=postfix, batch_loss=batch_loss)
            history.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss})
            if val_loss < best_loss:
                best_loss, best_epoch, stale = val_loss, epoch, 0
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            else:
                stale += 1
            postfix["best"] = f"{best_loss:.4f}@{best_epoch}"
            progress.set_postfix(postfix, refresh=False)
            if stale >= args.patience:
                break
        progress.total = progress.n
        status = "early stop" if stale >= args.patience else "done"
        progress.set_description(f"{args.model} {status} {epoch}/{args.epochs}", refresh=False)
    model.load_state_dict(best_state)
    settings = {"family": family, "model_name": args.model, "classes": classes, "seed": args.seed,
                "augmentation": {"train_qrs_crop_jitter_samples_100hz": jitter,
                                 "validation_jitter_samples": 0},
                "normalization": normalization, "qrs_manifest": manifest,
                "qrs_cache_sha256": hashlib.sha256((args.cache_dir / PEAK_FILE).read_bytes()).hexdigest(),
                "batch_size": args.batch_size, "lr": args.lr, "weight_decay": .01,
                "max_epochs": args.epochs, "patience": args.patience, "best_epoch": best_epoch,
                "parameters": parameters, "training_seconds": time.perf_counter() - started,
                "history": history, "torch_version": str(torch.__version__)}
    settings.update(extra)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = args.output_dir / f"{family}_{args.model}_qrs-v1_seed{args.seed}.pt"
    torch.save({"model": best_state, **settings}, checkpoint)
    report_dir = checkpoint.parent / (checkpoint.stem + "_validation")
    metrics = evaluate_model(model, loaders["val"], device, report_dir, show_progress=False)
    (report_dir / "run.json").write_text(json.dumps({**settings, "validation": metrics["overall"]}, indent=2),
                                         encoding="utf-8")
    print(f"saved: {checkpoint}", flush=True)


if __name__ == "__main__":
    main()
