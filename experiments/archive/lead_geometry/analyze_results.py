"""Verify B validation exports, patient uncertainty and fixed-weight ablations."""
import argparse
import ast
import hashlib
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
import torch
from torch import nn
from tqdm.auto import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from ecg.beat.cache import CLASSES, PEAK_FILE, ROOT
from ecg.beat.check_alignment import predict
from ecg.beat.evaluate import score_predictions
from ecg.beat.preprocessing import build_dataloaders
from experiments.archive.lead_geometry.geometry import STAGE2_NAMES as SPATIAL_NAMES, TIME_NAMES
from experiments.archive.lead_geometry.models import LeadBeatModel
from experiments.archive.lead_geometry.contrast import CONTRAST_NAMES

RUNS = [("a", "beat-mean-jitter"), ("a", "beat-class-attention-jitter"),
        ("b", "beat-reconstructed-jitter")] + [("b", name) for name in SPATIAL_NAMES]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", type=int, choices=(2, 3, 4), default=2)
    parser.add_argument("--checkpoint-dir", type=Path, default=ROOT / "checkpoints")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data/ptb-xl/1.0.3")
    parser.add_argument("--cache-dir", type=Path, default=ROOT / "data/cache")
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--replay", action="store_true", help="Also replay candidate weights and ablations; no fitting")
    args = parser.parse_args()
    args.output_dir = args.output_dir or ROOT / f"outputs/archive/lead_geometry/stage{args.stage}"
    args.output_dir.mkdir(parents=True, exist_ok=True)
    specs = [(name, family, {"a":"reference/beat_models", "b":"archive/lead_geometry/stage1_2"}[family], name) for family, name in RUNS]
    if args.stage == 3:
        specs = [(name, "a", "reference/beat_models", name) for _, name in RUNS[:2]]
        specs += [("stage2/" + name, "b", "archive/lead_geometry/stage1_2", name) for name in SPATIAL_NAMES[1:]]
        specs += [("stage3/" + name, "b", "archive/lead_geometry/stage3_temporal", name) for name in SPATIAL_NAMES[2:] + TIME_NAMES]
    if args.stage == 4:
        specs = [(name, "a", "reference/beat_models", name) for _, name in RUNS[:2]]
        specs += [("stage2/" + SPATIAL_NAMES[1], "b", "archive/lead_geometry/stage1_2", SPATIAL_NAMES[1])]
        specs += [("stage3/" + SPATIAL_NAMES[2], "b", "archive/lead_geometry/stage3_temporal", SPATIAL_NAMES[2])]
        specs += [("stage4/" + name, "b", "archive/lead_geometry/stage4_contrast", name) for name in CONTRAST_NAMES]
    metadata = pd.read_csv(args.data_dir / "ptbxl_database.csv", index_col="ecg_id")
    runs, predictions, paths, provenance = {}, {}, {}, {}
    aggregate, per_class, alignments, histories = [], [], [], []
    reference, alignment_reference = None, None
    for name, family, subdir, model_name in tqdm(specs, desc="Verify validation exports", mininterval=1):
        path = args.checkpoint_dir / subdir / f"{family}_{model_name}_qrs-v1_seed42.pt"
        folder = path.with_name(path.stem + "_validation")
        run = json.loads((folder / "run.json").read_text())
        frame = pd.read_csv(folder / "validation_predictions.csv").set_index("ecg_id")
        assert run["model_name"] == model_name and run["classes"] == CLASSES
        assert frame.index.is_unique and metadata.loc[frame.index].strat_fold.eq(9).all()
        columns = ["true_" + c for c in CLASSES] + ["source", "n_beats"]
        if reference is None:
            reference = frame
        pd.testing.assert_frame_equal(frame[columns], reference[columns])
        y = frame[["true_" + c for c in CLASSES]].to_numpy()
        p = frame[["p_" + c for c in CLASSES]].to_numpy()
        assert np.isfinite(p).all() and ((p >= 0) & (p <= 1)).all()
        metrics = score_predictions(y, p)
        for key, value in metrics.items():
            assert np.isclose(value, run["validation"][key], atol=2e-7, rtol=0), (name, key)
        runs[name], predictions[name], paths[name] = run, p, path
        provenance[name] = hashlib.sha256(path.read_bytes()).hexdigest()
        aggregate.append({"model": name, "parameters": run["parameters"], "best_epoch": run["best_epoch"],
                          "max_epochs": run["max_epochs"], "epochs_run": len(run["history"]),
                          "training_seconds": run["training_seconds"], **metrics})
        histories.extend({"model": name, **row} for row in run["history"])
        for k, label in enumerate(CLASSES):
            per_class.append({"model": name, "class": label, "positive": int(y[:, k].sum()),
                "auroc": roc_auc_score(y[:, k], p[:, k]), "ap": average_precision_score(y[:, k], p[:, k])})
        folder = path.with_name(path.stem + "_alignment")
        summary = json.loads((folder / "summary.json").read_text())
        assert summary["checkpoint_sha256"] == provenance[name]
        common = None
        for row in summary["conditions"]:
            if row["condition"] != "matched_tokens":
                continue
            offset = row["offset_ms"]
            shifted = pd.read_csv(folder / f"offset_{offset:+d}ms.csv").set_index("ecg_id")
            columns = ["true_" + c for c in CLASSES] + ["n_beats"]
            if common is None:
                common = shifted[columns]
            pd.testing.assert_frame_equal(shifted[columns], common)
            if alignment_reference is None:
                alignment_reference = shifted[columns]
            pd.testing.assert_frame_equal(shifted[columns], alignment_reference)
            assert shifted.index.equals(reference.index)
            assert np.array_equal(shifted[["true_" + c for c in CLASSES]], y)
            assert shifted.n_beats.sum() == row["windows"] == 24246
            shifted_p = shifted[["p_" + c for c in CLASSES]].to_numpy()
            assert np.isfinite(shifted_p).all() and ((shifted_p >= 0) & (shifted_p <= 1)).all()
            assert abs(roc_auc_score(y, shifted_p, average="macro") - row["macro_auroc"]) < 2e-7
            assert abs(average_precision_score(y, shifted_p, average="macro") - row["macro_ap"]) < 2e-7
            alignments.append({"model": name, **row})
        matched = [r for r in alignments if r["model"] == name]
        assert sorted(r["offset_ms"] for r in matched) == [-40, -20, 0, 20, 40]
        baseline = next(r["macro_auroc"] for r in matched if r["offset_ms"] == 0)
        aggregate[-1].update(worst_shift_auroc=min(r["macro_auroc"] for r in matched),
            max_shift_drop=baseline - min(r["macro_auroc"] for r in matched))
    first = runs[RUNS[0][1]]
    for key in ["seed", "normalization", "qrs_manifest", "qrs_cache_sha256", "augmentation", "batch_size",
                "lr", "weight_decay", "patience", "torch_version"]:
        assert all(run[key] == first[key] for run in runs.values()), key
    assert all(run["max_epochs"] == (60 if name.startswith(("stage3/", "stage4/")) else 20) for name, run in runs.items())
    patient_ids = metadata.loc[reference.index, "patient_id"].to_numpy()
    _, group = np.unique(patient_ids, return_inverse=True)
    members = [np.flatnonzero(group == i) for i in range(group.max() + 1)]
    rng = np.random.default_rng(42)
    samples = {name: [] for name in runs}
    for _ in tqdm(range(500), desc="Paired patient bootstrap", mininterval=1):
        index = np.concatenate([members[i] for i in rng.integers(0, len(members), len(members))])
        if any(len(np.unique(y[index, k])) != 2 for k in range(len(CLASSES))):
            continue
        for name, p in predictions.items():
            samples[name].append(roc_auc_score(y[index], p[index], average="macro"))
    pairs = [(SPATIAL_NAMES[1], SPATIAL_NAMES[0]), (SPATIAL_NAMES[3], SPATIAL_NAMES[2])]
    pairs += [(name, "beat-class-attention-jitter") for name in SPATIAL_NAMES]
    if args.stage == 3:
        pairs = [("stage3/" + name, "stage2/" + name) for name in SPATIAL_NAMES[2:]]
        pairs += [("stage3/" + name, "stage3/" + control) for name, control in zip(TIME_NAMES, SPATIAL_NAMES[2:])]
        pairs += [("stage3/" + geometric, "stage3/" + free) for free, geometric in [SPATIAL_NAMES[2:], TIME_NAMES]]
        pairs += [("stage3/" + name, "beat-class-attention-jitter") for name in TIME_NAMES]
    if args.stage == 4:
        pairs = [("stage4/" + CONTRAST_NAMES[0], "stage4/" + CONTRAST_NAMES[1])]
        pairs += [("stage4/" + name, control) for name in CONTRAST_NAMES
                  for control in ("beat-class-attention-jitter", "beat-mean-jitter")]
    deltas = []
    for candidate, control in pairs:
        low, high = np.quantile(np.asarray(samples[candidate]) - samples[control], [.025, .975])
        deltas.append({"candidate": candidate, "control": control,
            "delta_macro_auroc": runs[candidate]["validation"]["macro_auroc"] - runs[control]["validation"]["macro_auroc"],
            "ci95_low": low, "ci95_high": high})
    for filename, rows in [("comparison", aggregate), ("per_class", per_class), ("paired_deltas", deltas),
                           ("alignment", alignments), ("history", histories)]:
        pd.DataFrame(rows).to_csv(args.output_dir / f"{filename}.csv", index=False)
    # Exploratory CD-positive subgroups share all CD-negative controls; subgroups overlap.
    statements = pd.read_csv(args.data_dir / "scp_statements.csv", index_col=0)
    codes = metadata.loc[reference.index, "scp_codes"].map(ast.literal_eval)
    negative = reference.true_CD.eq(0).to_numpy()
    cohorts = []
    for code in statements.index[statements.diagnostic.eq(1) & statements.diagnostic_class.eq("CD")]:
        positive = codes.map(lambda row: row.get(code, 0) > 0).to_numpy() & reference.true_CD.eq(1).to_numpy()
        if positive.sum() < 20:
            continue
        keep = positive | negative
        row = {"code": code, "positive": int(positive.sum()), "CD_negative_controls": int(negative.sum())}
        names = ("beat-class-attention-jitter",) + (SPATIAL_NAMES[2:] if args.stage == 2 else
                 tuple("stage3/" + name for name in SPATIAL_NAMES[2:] + TIME_NAMES))
        if args.stage == 4:
            names = ("beat-class-attention-jitter",) + tuple("stage4/" + name for name in CONTRAST_NAMES)
        for name in names:
            row[name] = roc_auc_score(positive[keep], predictions[name][keep, CLASSES.index("CD")])
        cohorts.append(row)
    pd.DataFrame(cohorts).to_csv(args.output_dir / "cd_cohorts.csv", index=False)
    summary = {"split": "fold9", "records": len(reference), "patients": len(members),
        "paired_bootstrap_samples": len(samples[RUNS[0][1]]), "checkpoint_sha256": provenance,
        "interpretation": "Patient intervals condition on these fitted weights; training-seed uncertainty is excluded."}
    if args.stage == 3:
        budget_checks = []
        for name in SPATIAL_NAMES[2:]:
            old, new = (torch.load(paths[stage + name], map_location="cpu") for stage in ("stage2/", "stage3/"))
            budget_checks.append({"model": name,
                "first20_history_identical": old["history"] == new["history"][:20],
                "selected_weights_identical": old["model"].keys() == new["model"].keys() and
                    all(torch.equal(value, new["model"][key]) for key, value in old["model"].items()),
                "validation_predictions_identical": bool(np.array_equal(predictions["stage2/" + name], predictions["stage3/" + name]))})
        summary["budget_checks"] = budget_checks
        pd.DataFrame(budget_checks).to_csv(args.output_dir / "budget_checks.csv", index=False)
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(pd.DataFrame(aggregate).to_string(index=False), flush=True)
    print(pd.DataFrame(deltas).to_string(index=False), flush=True)
    fig, axes = plt.subplots(1, 3, figsize=(17, 4.5))
    plot_names = list(SPATIAL_NAMES) if args.stage == 2 else ["stage3/" + name for name in SPATIAL_NAMES[2:] + TIME_NAMES]
    if args.stage == 4:
        plot_names = ["stage4/" + name for name in CONTRAST_NAMES]
    for name in [RUNS[1][1]] + plot_names:
        history = runs[name]["history"]
        axes[0].plot([r["epoch"] for r in history], [r["val_loss"] for r in history], label=name)
        frame = pd.DataFrame(per_class).query("model == @name")
        axes[1].plot(frame["class"], frame.auroc, marker="o", label=name)
        frame = pd.DataFrame(alignments).query("model == @name").sort_values("offset_ms")
        axes[2].plot(frame.offset_ms, frame.macro_auroc, marker="o", label=name)
    for ax, title in zip(axes, ["Validation BCE", "Per-class AUROC", "Matched-token offset (ms)"]):
        ax.set_title(title)
        ax.grid(alpha=.2)
    axes[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(args.output_dir / f"stage{args.stage}_comparison.png", dpi=170)
    plt.close(fig)
    if args.replay:
        torch.set_num_threads(4)
        assert hashlib.sha256((args.cache_dir / PEAK_FILE).read_bytes()).hexdigest() == first["qrs_cache_sha256"]
        loaders, classes, manifest = build_dataloaders(args.data_dir, args.cache_dir, batch_size=64,
            normalization=first["normalization"])
        assert classes == CLASSES and manifest == first["qrs_manifest"]
        counterfactuals, coefficients = [], None
        for name in plot_names:
            state = torch.load(paths[name], map_location="cpu")
            for key, value in runs[name].items():
                if key != "validation":
                    assert state[key] == value, (name, key)
            model = LeadBeatModel(state["model_name"]).eval()
            model.load_state_dict(state["model"])
            assert sum(p.numel() for p in model.parameters()) == state["parameters"]
            p, replay_y, ids, counts = predict(model, loaders["val"], torch.device("cpu"), f"Replay {name}")
            assert ids == reference.index.tolist() and np.array_equal(replay_y, y)
            assert counts == reference.n_beats.tolist()
            error = float(np.max(np.abs(p - predictions[name])))
            assert error < 2e-5, (name, error)
            counterfactuals.append({"model": name, "condition": "replay", "max_replay_error": error,
                                    **score_predictions(y, p)})
            encoder = model.backbone.local.encoder
            identity_names = (SPATIAL_NAMES[1], SPATIAL_NAMES[2]) if args.stage == 2 else ("stage3/" + TIME_NAMES[0],)
            geometry_name = SPATIAL_NAMES[3] if args.stage == 2 else "stage3/" + TIME_NAMES[1]
            if args.stage == 4:
                with torch.no_grad():
                    encoder.projection.weight.zero_()
                    encoder.projection.bias.zero_()
                condition = "contrast_projection_zero_same_raw_encoder"
            elif name in identity_names:
                encoder.mixer = nn.Identity()
                condition = "mixer_identity_same_encoder"
            elif name == geometry_name:
                coefficients = encoder.mixer.strength.detach().tanh().numpy().tolist()
                with torch.no_grad():
                    encoder.mixer.strength.zero_()
                condition = "geometry_bias_zero_same_encoder"
            else:
                continue
            p, _, _, _ = predict(model, loaders["val"], torch.device("cpu"), condition)
            counterfactuals.append({"model": name, "condition": condition, **score_predictions(y, p)})
        pd.DataFrame(counterfactuals).to_csv(args.output_dir / "counterfactuals.csv", index=False)
        if coefficients is not None:
            (args.output_dir / "geometry_coefficients.json").write_text(json.dumps({
                "columns": ["frontal_cosine", "chest_ordinal", "same_plane"],
                "effective_tanh_strength": coefficients,
                "interpretation": "Fixed-weight ablations test reliance, not benefit after retraining or clinical causality."
            }, indent=2), encoding="utf-8")
        print(pd.DataFrame(counterfactuals).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
