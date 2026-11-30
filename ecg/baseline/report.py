"""Save a training ECG example, model architecture, and validation metrics."""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from ecg.baseline.ae_tf_model import ECGAutoencoder, ECGTransformer
from ecg.baseline.cnn_model import ECGCNN
from ecg.baseline.metrics import evaluate
from ecg.baseline.preprocessing import DATA_DIR, SEED, build_dataloaders, seed_everything


LEADS = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=["cnn", "ae-transformer"], default="cnn")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--cache-dir", type=Path, default=None)
    parser.add_argument("--local-cache-dir", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/reference/baselines/report"))
    parser.add_argument("--sampling-rate", type=int, choices=[100, 500], default=100)
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()

    seed_everything(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    state = torch.load(args.checkpoint, map_location=device, weights_only=False)
    if state["sampling_rate"] != args.sampling_rate:
        raise ValueError("Sampling rate must match the checkpoint")
    loaders, classes = build_dataloaders(
        args.data_dir, batch_size=64, sampling_rate=args.sampling_rate, seed=args.seed,
        cache_dir=args.cache_dir, local_cache_dir=args.local_cache_dir,
        normalization=state.get("normalization", {"method": "record_zscore"}),
    )
    if state["classes"] != classes:
        raise ValueError(f"Checkpoint labels {state['classes']} do not match dataset labels {classes}")

    model = ECGCNN(len(classes)) if args.model == "cnn" else ECGTransformer(len(classes))
    model.load_state_dict(state["model"] if args.model == "cnn" else state["transformer"])
    model.to(device).eval()
    architecture = f"{model.__class__.__name__}\n{model}\n"
    if args.model == "ae-transformer":
        autoencoder = ECGAutoencoder()
        autoencoder.load_state_dict(state["autoencoder"])
        architecture = f"{autoencoder.__class__.__name__}\n{autoencoder}\n\n{architecture}"

    labels, probabilities = [], []
    with torch.no_grad():
        for x, y, _ in loaders["val"]:
            probabilities.append(torch.sigmoid(model(x.to(device))).cpu().numpy())
            labels.append(y.numpy())
    metrics = evaluate(np.concatenate(labels), np.concatenate(probabilities))
    x, y, _ = next(iter(loaders["train"]))
    signal = x[0].numpy()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    prefix = args.checkpoint.stem
    (args.output_dir / f"{prefix}_architecture.txt").write_text(architecture, encoding="utf-8")
    fig, axes = plt.subplots(12, 1, figsize=(14, 12), sharex=True)
    time = np.arange(signal.shape[1]) / args.sampling_rate
    for lead, ax in enumerate(axes):
        ax.plot(time, signal[lead], linewidth=0.65)
        ax.set_ylabel(LEADS[lead], rotation=0, ha="right", va="center")
        ax.grid(alpha=0.2)
    axes[-1].set_xlabel("Time (s)")
    fig.suptitle(
        f"PTB-XL training ECG | labels: {', '.join(classes[i] for i, v in enumerate(y[0]) if v)}\n"
        f"Validation macro-AUROC={metrics['macro_auroc']:.4f} | "
        f"Fmax={metrics['fmax']:.4f} (threshold={metrics['fmax_threshold']:.3f})"
    )
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(args.output_dir / f"{prefix}_report.png", dpi=160)
    plt.close(fig)
    print(architecture)
    print("validation:", metrics)
    print(f"report saved: {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
