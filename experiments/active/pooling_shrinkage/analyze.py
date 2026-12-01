"""Replay both checkpoints and describe learned pooling without changing predictions."""
import argparse
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[3]))
import numpy as np
import pandas as pd
import torch
from tqdm.auto import tqdm
from ecg.beat.audit_study import audit
from ecg.beat.cache import ROOT, CLASSES
from ecg.beat.preprocessing import build_dataloaders
from ecg.beat.summarize_study import checkpoint_stem
from ecg.paths import output_dir
from experiments.active.pooling_shrinkage.model import PoolingModel, MODEL_NAMES, KEYS


@torch.no_grad()
def weight_summary(weights, mask):
    """Effective fraction is 1 for a uniform distribution; missing rows are excluded."""
    present=mask.any(1);weights=weights[present];mask=mask[present]
    n=mask.sum(1,keepdim=True)
    uniform=mask.to(weights.dtype)/n
    effective=1/(n*weights.square().sum(1)).clamp_min(1e-12)
    tv=.5*(weights-uniform[...,None]).abs().sum(1)
    return effective.cpu().numpy(),tv.cpu().numpy()


def analyze(folder):
    audit(folder,'pool')
    out=output_dir('pool')/folder.name
    rows=[]
    for key,name in zip(KEYS,MODEL_NAMES):
        state=torch.load(folder/(checkpoint_stem(name,'pool')+'.pt'),map_location='cpu')
        model=PoolingModel(name).eval();model.load_state_dict(state['model'])
        loaders,_,_=build_dataloaders(ROOT/'data/ptb-xl/1.0.3',ROOT/'data/cache',
                                     batch_size=128,normalization=state['normalization'],validation_fold=8)
        values={kind:[[],[]] for kind in ('learned','effective')}
        with torch.no_grad():
            for batch in tqdm(loaders['val'],desc='Pooling weights '+key):
                mask=batch['beat_mask'];encoded=model.local.encoder(batch['beats'],mask)
                _,raw=model.attention(encoded,mask);_,effective=model.pooled_features(encoded,mask)
                for kind,w in (('learned',raw),('effective',effective)):
                    a,b=weight_summary(w,mask);values[kind][0].append(a);values[kind][1].append(b)
        for kind,(a,b) in values.items():
            a,b=np.concatenate(a),np.concatenate(b)
            for c,label in enumerate(CLASSES):
                rows.append(dict(model=key,weights=kind,diagnostic=label,records=len(a),
                                 mean_effective_fraction=float(a[:,c].mean()),
                                 median_effective_fraction=float(np.median(a[:,c])),
                                 mean_total_variation_from_uniform=float(b[:,c].mean())))
    pd.DataFrame(rows).to_csv(out/'pooling_weights.csv',index=False)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint-dir',type=Path,required=True)
    analyze(parser.parse_args().checkpoint_dir.resolve())
