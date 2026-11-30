"""Fixed-budget learning-rate controls and their post-training comparison."""
import math

MODELS = ("beat-mean-jitter", "beat-class-attention-jitter")
POLICIES = ("constant", "cosine")
HOLD_EPOCHS = 10
MIN_LR_RATIO = .01


def epoch_lr(policy, epoch, epochs, base_lr):
    if policy not in POLICIES or epochs <= HOLD_EPOCHS or not 1 <= epoch <= epochs or base_lr <= 0:
        raise ValueError("LR study requires a valid policy, positive LR and more than 10 epochs")
    if policy == "constant" or epoch <= HOLD_EPOCHS:
        return base_lr
    progress = (epoch - HOLD_EPOCHS) / (epochs - HOLD_EPOCHS)
    return base_lr * (MIN_LR_RATIO + (1-MIN_LR_RATIO) * (1 + math.cos(math.pi*progress)) / 2)


def checkpoint_stem(model, policy, seed):
    return f"a_lr-{policy}_{model}_qrs-v1_seed{seed}"


def summarize(folder, data_dir, seed=42, output_dir=None):
    import json
    from pathlib import Path
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    from approach_a.analyze_complementarity import load_exports, paired_deltas
    from approach_a.cache import CLASSES

    folder = Path(folder)
    output_dir = Path(output_dir) if output_dir is not None else folder
    output_dir.mkdir(parents=True, exist_ok=True)
    stems = {f"{model}/{policy}": checkpoint_stem(model, policy, seed)
             for model in MODELS for policy in POLICIES}
    metadata, _, _, frames, runs = load_exports(folder, data_dir, stems)
    rows, differences, replay = [], [], []
    reference = next(iter(runs.values()))
    for key, run in runs.items():
        model, policy = key.split("/")
        history = run["history"]
        if (run["model_name"] != model or run["lr_study"]["policy"] != policy
                or run["patience"] is not None or len(history) != run["max_epochs"]):
            raise ValueError(f"Incomplete/misconfigured fixed-budget run: {key}")
        for field in ("batch_size", "num_workers", "lr", "weight_decay", "max_epochs", "torch_version", "seed"):
            if run[field] != reference[field]:
                raise ValueError(f"Unmatched {field}: {key}")
        if not np.allclose([h["lr"] for h in history],
                           [epoch_lr(policy, e, len(history), run["lr"]) for e in range(1,len(history)+1)],
                           rtol=0, atol=1e-12):
            raise ValueError(f"Incorrect applied LR sequence: {key}")
        best = min(history, key=lambda h: h["val_loss"])["epoch"]
        if run["best_epoch"] != best:
            raise ValueError(f"Checkpoint selection differs from primary validation BCE: {key}")
        rows.append({"model": model, "policy": policy, "parameters": run["parameters"],
                     "best_epoch": best, "epochs_run": len(history), "training_seconds": run["training_seconds"],
                     **run["validation"]})
    for model in MODELS:
        a, b = [runs[f"{model}/{p}"] for p in POLICIES]
        if a["initial_state_sha256"] != b["initial_state_sha256"] or a["parameters"] != b["parameters"]:
            raise ValueError("The LR pair must start from identical weights and architecture")
        error = max(abs(x[k]-z[k]) for x,z in zip(a["history"][:10], b["history"][:10])
                    for k in ("train_loss", "val_loss"))
        replay.append({"model": model, "first_10_loss_max_error": error})
        if error > 1e-6:
            raise ValueError(f"Identical first-10-epoch control failed: {model}, error={error}")
        frame = frames[f"{model}/constant"]
        y = frame[["true_"+c for c in CLASSES]].to_numpy()
        p = {policy: frames[f"{model}/{policy}"][["p_"+c for c in CLASSES]].to_numpy() for policy in POLICIES}
        # Reuse patient bootstrap, without fitting ensemble weights or thresholds.
        delta = paired_deltas(y, p, metadata.loc[frame.index].patient_id.to_numpy(),
                              contrasts=[("cosine", "constant")])
        delta.insert(0, "model", model)
        differences.append(delta)
    pd.DataFrame(rows).to_csv(output_dir / "comparison.csv", index=False)
    pd.concat(differences, ignore_index=True).to_csv(output_dir / "paired_deltas.csv", index=False)
    (output_dir / "prefix_replay.json").write_text(json.dumps(replay, indent=2), encoding="utf-8")
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    for key, run in runs.items():
        h = pd.DataFrame(run["history"])
        for ax, col in zip(axes, ["lr", "train_loss", "val_loss"]):
            ax.plot(h.epoch, h[col], label=key)
            ax.set(xlabel="Epoch", title=col)
            ax.grid(alpha=.2)
    axes[-1].legend(fontsize=6)
    fig.tight_layout()
    fig.savefig(output_dir / "learning_curves.png", dpi=160)
    plt.close(fig)
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    import argparse
    from pathlib import Path
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from approach_a.cache import ROOT
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint-dir", type=Path, default=ROOT / "checkpoints/approach_a/lr_study")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data/ptb-xl/1.0.3")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    summarize(args.checkpoint_dir, args.data_dir, args.seed)
