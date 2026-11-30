"""Verify uploaded LR study exports, checkpoints and fold-9 CPU predictions; no fitting."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score, average_precision_score

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from ecg.beat.cache import ROOT, CLASSES, PEAK_FILE
from ecg.beat.check_alignment import predict
from experiments.archive.lr_schedule.study import MODELS, POLICIES, checkpoint_stem, summarize
from ecg.beat.models import ApproachAModel
from ecg.beat.preprocessing import build_dataloaders


def main():
    folder = ROOT / "checkpoints/archive/lr_schedule"
    output = ROOT / "outputs/archive/lr_schedule"
    data = ROOT / "data/ptb-xl/1.0.3"
    cache = ROOT / "data/cache"
    summarize(folder, data, output_dir=output)
    torch.set_num_threads(4)
    loaders = None
    rows, alignment, histories = [], [], []
    matched_counts = None
    for name in MODELS:
        for policy in POLICIES:
            stem = checkpoint_stem(name, policy, 42)
            path = folder / (stem + ".pt")
            state = torch.load(path, map_location="cpu")
            run = json.loads((folder/(stem+"_validation")/"run.json").read_text())
            if {k:v for k,v in state.items() if k != "model"} != {k:v for k,v in run.items() if k != "validation"}:
                raise ValueError("Checkpoint metadata and run disagree")
            if hashlib.sha256((cache/PEAK_FILE).read_bytes()).hexdigest() != state["qrs_cache_sha256"]:
                raise ValueError("Different QRS cache")
            if loaders is None:
                loaders, classes, manifest = build_dataloaders(data, cache, batch_size=128,
                    normalization=state["normalization"], num_workers=0)
            if classes != state["classes"] or manifest != state["qrs_manifest"]:
                raise ValueError("Different input settings")
            model = ApproachAModel(name).eval()
            model.load_state_dict(state["model"], strict=True)
            p,y,ids,counts = predict(model, loaders["val"], torch.device("cpu"), f"Replay {name}/{policy}")
            saved = pd.read_csv(folder/(stem+"_validation")/"validation_predictions.csv")
            if saved.ecg_id.tolist() != ids or not np.array_equal(saved[["true_"+c for c in CLASSES]],y):
                raise ValueError("Replay ID/label mismatch")
            if not np.array_equal(saved.n_beats, counts):
                raise ValueError("Replay token mismatch")
            error = float(np.max(np.abs(saved[["p_"+c for c in CLASSES]].to_numpy()-p)))
            if error > 2e-5:
                raise ValueError(f"Replay error {error}")
            archived_equal = None
            if policy == "constant":
                archived = torch.load((ROOT/'checkpoints/reference/beat_models')/f"a_{name}_qrs-v1_seed42.pt",map_location="cpu")
                archived_equal = all(torch.equal(v,archived["model"][k]) for k,v in state["model"].items())
            rows.append({"model":name,"policy":policy,"max_probability_error":error,
                         "constant_equals_archived_state":archived_equal,
                         "checkpoint_sha256":hashlib.sha256(path.read_bytes()).hexdigest()})
            for h in run["history"]:
                histories.append({"model":name,"policy":policy,**h})
            for offset in (0,-40,-20,20,40):
                frame = pd.read_csv(folder/(stem+"_alignment")/f"offset_{offset:+d}ms.csv")
                if frame.ecg_id.tolist()!=ids or not np.array_equal(frame[["true_"+c for c in CLASSES]],y):
                    raise ValueError("Alignment labels/IDs differ")
                if matched_counts is None:
                    matched_counts = frame.n_beats.to_numpy()
                if not np.array_equal(matched_counts,frame.n_beats):
                    raise ValueError("Alignment tokens differ")
                q=frame[["p_"+c for c in CLASSES]].to_numpy()
                if not np.isfinite(q).all() or ((q<0)|(q>1)).any():
                    raise ValueError("Invalid alignment probabilities")
                alignment.append({"model":name,"policy":policy,"offset_ms":offset,"tokens":int(frame.n_beats.sum()),
                    "macro_auroc":roc_auc_score(y,q,average="macro"),
                    "macro_ap":average_precision_score(y,q,average="macro")})
    pd.DataFrame(alignment).to_csv(output/"alignment.csv",index=False)
    pd.DataFrame(histories).to_csv(output/"history.csv",index=False)
    (output/"replay.json").write_text(json.dumps(rows,indent=2),encoding="utf-8")
    print(json.dumps(rows,indent=2))


if __name__ == "__main__":
    main()
