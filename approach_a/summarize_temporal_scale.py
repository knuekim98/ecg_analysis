"""Compare the two locally or Colab-trained temporal-scale models on fold 9."""
import argparse
from pathlib import Path
import sys

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from approach_a.analyze_complementarity import load_exports, paired_deltas, binary_scores
from approach_a.cache import ROOT, CLASSES
from approach_a.temporal_scale import MODEL_NAMES


def summarize(folder, data_dir, output_dir=None):
    folder=Path(folder)
    output=Path(output_dir) if output_dir is not None else folder
    output.mkdir(parents=True,exist_ok=True)
    stems={key:f"scale_{name}_qrs-v1_seed42" for key,name in zip(("control","multi"),MODEL_NAMES)}
    metadata,_,_,frames,runs=load_exports(folder,data_dir,stems)
    rows, per_class=[],[]
    reference=runs["control"]
    for key,run in runs.items():
        for field in ("batch_size","lr","weight_decay","max_epochs","patience","parameters","torch_version"):
            if run[field]!=reference[field]:
                raise ValueError(f"Unmatched setting {field}")
        for field in ("num_workers","cpu_threads","device"):
            if run[field]!=reference[field]:
                raise ValueError(f"Unmatched execution environment {field}")
        if run['parameters']!=215461 or run['max_epochs']!=40 or run['patience']!=5:
            raise ValueError("Wrong capacity or training budget")
        if run['best_epoch']!=min(run['history'],key=lambda h:h['val_loss'])['epoch']:
            raise ValueError("Checkpoint was not selected by validation BCE")
        rows.append({"model":key,"best_epoch":run['best_epoch'],"epochs_run":len(run['history']),
                     "training_seconds":run['training_seconds'],**run['validation']})
        y=frames[key][["true_"+c for c in CLASSES]].to_numpy()
        p=frames[key][["p_"+c for c in CLASSES]].to_numpy()
        for k,c in enumerate(CLASSES):
            per_class.append({"model":key,"class":c,**binary_scores(y[:,k],p[:,k])})
    p={key:frame[["p_"+c for c in CLASSES]].to_numpy() for key,frame in frames.items()}
    delta=paired_deltas(y,p,metadata.loc[frames['control'].index].patient_id.to_numpy(),
                        contrasts=[("multi","control")])
    pd.DataFrame(rows).to_csv(output/"comparison.csv",index=False)
    pd.DataFrame(per_class).to_csv(output/"per_class.csv",index=False)
    delta.to_csv(output/"paired_deltas.csv",index=False)
    print(pd.DataFrame(rows).to_string(index=False))
    print(delta.to_string(index=False))


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint-dir",type=Path,default=ROOT/"checkpoints/approach_a/temporal_scale_local")
    parser.add_argument("--data-dir",type=Path,default=ROOT/"data/ptb-xl/1.0.3")
    args=parser.parse_args()
    summarize(args.checkpoint_dir,args.data_dir)
