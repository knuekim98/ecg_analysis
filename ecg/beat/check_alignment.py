"""Measure fixed beat mean/attention crop sensitivity on validation fold 9."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset
from tqdm.auto import tqdm
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from ecg.beat.cache import PEAK_FILE, ROOT
from ecg.paths import checkpoint_dir, output_dir
from ecg.beat.evaluate import move_batch, score_predictions
from ecg.beat.models import ATTENTION_NAMES, ApproachAModel
from ecg.beat.preprocessing import build_dataloaders, collate_records
from ecg.beat.tokenization import AFTER, BEFORE, extract_windows


def shifted_windows(raw, qrs500, scale_mv, offset):
    """Keep the same original tokens for every offset in [-4,+4] at 100 Hz."""
    if offset not in (-4, -2, 0, 2, 4):
        raise ValueError("The alignment check uses only -40/-20/0/+20/+40 ms")
    tokens = extract_windows(raw, qrs500, scale_mv)
    centres = tokens["centres100"]
    keep = (centres >= BEFORE + 4) & (centres + AFTER + 4 <= raw.shape[1])
    selected = centres[keep] + offset
    beats = np.empty((len(selected), 12, BEFORE + AFTER), dtype=np.float32)
    for i, centre in enumerate(selected):
        beats[i] = raw[:, centre - BEFORE:centre + AFTER] / scale_mv
    # This experiment changes the crop, not the physiological RR/timestamp.
    return beats, tokens["timing"][keep]


class ShiftedValidation(Dataset):
    def __init__(self, base, offset):
        self.base, self.offset = base, offset

    def __len__(self):
        return len(self.base)

    def __getitem__(self, index):
        row = self.base[index]
        raw = self.base.signals[self.base.signal_indices[index]]
        peaks = self.base.records[str(row["ecg_id"])]["qrs500"]
        beats, timing = shifted_windows(raw, peaks, self.base.normalization["scale_mv"], self.offset)
        return {**row, "beats": torch.from_numpy(beats), "timing": torch.from_numpy(timing)}


@torch.inference_mode()
def predict(model, loader, device, description):
    probabilities, labels, ids, counts = [], [], [], []
    for batch in tqdm(loader, desc=description, mininterval=1, leave=False):
        probabilities.append(model(move_batch(batch, device)).sigmoid().cpu().numpy())
        labels.append(batch["labels"].numpy())
        ids.extend(batch["ecg_id"])
        counts.extend(batch["beat_mask"].sum(1).tolist())
    return np.concatenate(probabilities), np.concatenate(labels), ids, counts


def main(model_class=ApproachAModel, supported_names=("beat-mean", "beat-mean-jitter") + ATTENTION_NAMES,
         family="a", loader_builder=None, shifted_dataset_class=ShiftedValidation):
    parser = argparse.ArgumentParser(description=__doc__)
    default_name = "beat-mean" if family == "a" else supported_names[0]
    parser.add_argument("--checkpoint", type=Path, default=checkpoint_dir(family) /
                        f"{family}_{default_name}_qrs-v1_seed42.pt")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data/ptb-xl/1.0.3")
    parser.add_argument("--cache-dir", type=Path, default=ROOT / "data/cache")
    parser.add_argument("--local-cache-dir", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args()
    args.output_dir = args.output_dir or output_dir(family) / "alignment" / args.checkpoint.stem
    torch.set_num_threads(4)
    state = torch.load(args.checkpoint, map_location="cpu")
    if state["model_name"] not in supported_names:
        raise ValueError("This crop-only check is defined for beat mean/attention models")
    if hashlib.sha256((args.cache_dir / PEAK_FILE).read_bytes()).hexdigest() != state["qrs_cache_sha256"]:
        raise ValueError("Use the training QRS cache")
    extra = {'feature_settings':state['quantitative'], 'validation_fold':state['quantitative']['validation_fold']} if family=='quant' else {}
    if family == 'depth':
        from experiments.active.encoder_depth.model import configure_precision
        configure_precision()
    if family == 'hz':
        from experiments.active.input_resolution.model import configure_precision
        configure_precision()
    if family == 'width':
        from experiments.active.encoder_capacity.model import configure_precision
        configure_precision()
    if family == 'grid':
        from experiments.active.sampling_grid.model import configure_precision
        configure_precision()
    if family == 'ssl':
        from experiments.active.latent_pretraining.model import configure_precision
        configure_precision()
    if family == 'experts':
        from experiments.active.morphology_experts.model import configure_precision
        configure_precision()
    if family == 'mix':
        from experiments.active.representation_mixup.model import configure_precision
        configure_precision()
    if family == 'pool':
        from experiments.active.pooling_shrinkage.model import configure_precision
        configure_precision()
    if family == 'confidence':
        from experiments.active.annotation_weighting.model import configure_precision
        configure_precision()
    if family == 'curve':
        from experiments.active.data_scaling.model import configure_precision
        configure_precision()
    if family == 'sam':
        from experiments.active.sharpness.model import configure_precision
        configure_precision()
    if family == 'wander':
        from experiments.active.baseline_wander.model import configure_precision
        configure_precision()
    if family == 'noise':
        from experiments.active.signal_noise.model import configure_precision
        configure_precision()
    if family == 'asl':
        from experiments.active.asymmetric_loss.model import configure_precision
        configure_precision()
    if family in ('rank','ema','balance','head','context','combo','alias','depth','hz','asl','ssl','noise','wander','sam','curve','confidence','experts','mix','pool','grid','width'):
        from ecg.beat.summarize_study import validate_run
        validate_run(state, state['model_name'], family, state['seed'])
        field = {'rank':'ranking','ema':'averaging','balance':'balancing','head':'head_readout','context':'context','combo':'averaging','alias':'anti_alias','depth':'encoder_depth','hz':'resolution','asl':'asymmetric_loss','ssl':'latent','noise':'signal_noise','wander':'baseline_wander','sam':'sharpness','curve':'data_scaling','confidence':'confidence_weights','experts':'morphology_experts','mix':'representation_mixup','pool':'pooling','grid':'sampling_grid','width':'encoder_capacity'}[family]
        extra['validation_fold'] = state[field]['validation_fold']
    loaders, classes, manifest = (loader_builder or build_dataloaders)(args.data_dir, args.cache_dir, batch_size=64,
        local_cache_dir=args.local_cache_dir, seed=state["seed"], normalization=state["normalization"], **extra)
    if classes != state["classes"] or manifest != state["qrs_manifest"]:
        raise ValueError("Checkpoint data configuration differs")
    if family == 'quant' and loaders['train'].dataset.settings != state['quantitative']:
        raise ValueError('Quantitative features or fitting split differ')
    if family == 'hz' and loaders['train'].dataset.resolution_cache != state['resolution_cache']:
        raise ValueError('Resolution cache differs from training')
    if family == 'balance':
        from experiments.active.class_balance.model import fit_settings
        dataset = loaders['train'].dataset
        if state['balancing'] != fit_settings(dataset.labels, dataset.frame.index, state['model_name']):
            raise ValueError('Training combination fit differs')
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model_class(state["model_name"]).to(device).eval()
    model.load_state_dict(state["model"])
    args.output_dir.mkdir(parents=True, exist_ok=True)
    base = loaders["val"].dataset
    original, labels, ids, original_counts = predict(model, loaders["val"], device, "Original windows")
    saved = pd.read_csv(args.checkpoint.parent / (args.checkpoint.stem + "_validation") / "validation_predictions.csv")
    if saved.ecg_id.tolist() != ids or not np.array_equal(saved[["true_" + c for c in classes]], labels):
        raise ValueError("Saved validation records/labels differ")
    error = float(np.max(np.abs(saved[["p_" + c for c in classes]].to_numpy() - original)))
    if error > 2e-5:
        raise ValueError(f"Checkpoint does not reproduce predictions: {error}")
    rows = [{"condition": "original", "offset_ms": None, "windows": sum(original_counts),
             "records_without_beats": int((np.asarray(original_counts) == 0).sum()),
             **score_predictions(labels, original)}]
    same_counts, class_rows = None, []
    for offset in (0, -4, -2, 2, 4):
        loader = DataLoader(shifted_dataset_class(base, offset), batch_size=64, collate_fn=loaders['val'].collate_fn)
        p, y, condition_ids, counts = predict(model, loader, device, f"Offset {offset * 10:+d} ms")
        if condition_ids != ids or not np.array_equal(y, labels):
            raise ValueError("Perturbation changed validation records/labels")
        if same_counts is None:
            same_counts = counts
        if counts != same_counts:
            raise ValueError("Perturbation changed token counts")
        rows.append({"condition": "matched_tokens", "offset_ms": offset * 10,
                     "windows": sum(counts), "records_without_beats": int((np.asarray(counts) == 0).sum()),
                     **score_predictions(y, p)})
        frame = pd.DataFrame({"ecg_id": ids, "n_beats": counts})
        for k, c in enumerate(classes):
            frame["true_" + c], frame["p_" + c] = y[:, k], p[:, k]
            class_rows.append({"offset_ms": offset * 10, "class": c,
                               "auroc": float(roc_auc_score(y[:, k], p[:, k]))})
        frame.to_csv(args.output_dir / f"offset_{offset * 10:+d}ms.csv", index=False)
    pd.DataFrame(rows).to_csv(args.output_dir / "comparison.csv", index=False)
    pd.DataFrame(class_rows).to_csv(args.output_dir / "class_auroc.csv", index=False)
    (args.output_dir / "summary.json").write_text(json.dumps({
        "split": state.get('validation_split','fold9'), "records": len(ids), "model": state["model_name"], "seed": state["seed"],
        "checkpoint_sha256": hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
        "max_checkpoint_replay_error": error, "conditions": rows,
        "interpretation": "Fixed weights, shared crop offset within each condition; no detector accuracy claim. "
                          "Compare shifts with matched_tokens offset 0, not the unfiltered original. "
                          "All validation records retained; no model fitting or fold 10 evaluation."
    }, indent=2), encoding="utf-8")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    matched = pd.DataFrame(rows).query("condition == 'matched_tokens'").sort_values("offset_ms")
    axes[0].plot(matched.offset_ms, matched.macro_auroc, marker="o")
    axes[0].set(title=f"{state['model_name']}: matched crops", ylabel="Macro-AUROC")
    for c, group in pd.DataFrame(class_rows).groupby("class", sort=False):
        group = group.sort_values("offset_ms")
        axes[1].plot(group.offset_ms, group.auroc, marker="o", label=c)
    axes[1].set(title="Per-class sensitivity", ylabel="AUROC")
    axes[1].legend(fontsize=8)
    for ax in axes:
        ax.set_xlabel("QRS crop offset (ms)")
        ax.grid(alpha=.2)
    fig.tight_layout()
    fig.savefig(args.output_dir / "alignment.png", dpi=180)
    plt.close(fig)
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()
