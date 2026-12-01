"""Audit trained weights, quantify the training contribution shift, and apply the fixed gate."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score

sys.path.insert(0,str(Path(__file__).resolve().parents[3]))
from ecg.beat.audit_study import audit
from ecg.beat.analysis import load_exports
from ecg.beat.cache import ROOT, CLASSES
from ecg.beat.summarize_study import checkpoint_stem
from ecg.paths import output_dir
from experiments.active.class_balance.model import MODEL_NAMES


def hyp_pair_strata(frames):
    """Decompose pooled HYP AUROC into within- and cross-STTC pair contributions."""
    pairs=[]
    for key,f in frames.items():
        y=f[['true_'+c for c in CLASSES]].to_numpy()
        p=f.p_HYP.to_numpy()
        total_pairs=int((y[:,1]==1).sum()*(y[:,1]==0).sum())
        pooled=0.
        for positive_sttc in (0,1):
            for negative_sttc in (0,1):
                positive=(y[:,1]==1)&(y[:,4]==positive_sttc)
                negative=(y[:,1]==0)&(y[:,4]==negative_sttc)
                selected=positive|negative;count=int(positive.sum()*negative.sum())
                auc=roc_auc_score(y[selected,1],p[selected])
                pooled+=count/total_pairs*auc
                pairs.append(dict(model=key,positive_sttc=positive_sttc,negative_sttc=negative_sttc,
                    pairs=count,pair_share=count/total_pairs,hyp_auroc=auc))
        assert np.isclose(pooled,roc_auc_score(y[:,1],p),atol=1e-12,rtol=0)
    return pd.DataFrame(pairs)


def analyze(folder):
    out=output_dir('balance')/folder.name
    audit(folder,'balance',destination=out)
    stems={k:checkpoint_stem(n,'balance') for k,n in zip(('control','bounded'),MODEL_NAMES)}
    metadata,_,_,frames,runs=load_exports(folder,ROOT/'data/ptb-xl/1.0.3',stems,validation_fold=8)
    counts=np.asarray(runs['bounded']['balancing']['counts'])
    weights=np.asarray(runs['bounded']['balancing']['weights'])
    bits=(np.arange(32)[:,None] & (1<<np.arange(5)))>0
    labels=['+'.join(np.asarray(CLASSES)[row]) for row in bits]
    assert np.isclose(counts@weights/counts.sum(),1.,atol=1e-12,rtol=0)
    assert ((weights>=.5)&(weights<=2)).all() and (weights[counts<30]==1).all()
    table=pd.DataFrame(dict(combination=labels,train_records=counts,weight=weights,
        record_share=counts/counts.sum(),weighted_loss_share=counts*weights/counts.sum()))
    table[table.train_records>0].to_csv(out/'training_weights.csv',index=False)
    pd.DataFrame(dict(label=CLASSES,unweighted_positive_share=counts@bits/counts.sum(),
        weighted_positive_share=(counts*weights)@bits/counts.sum())).to_csv(out/'label_contributions.csv',index=False)
    groups,strata=[],[]
    for key,f in frames.items():
        y=f[['true_'+c for c in CLASSES]].to_numpy()
        p=f[['p_'+c for c in CLASSES]].to_numpy()
        clipped=np.clip(p,1e-7,1-1e-7)
        bce=-(y*np.log(clipped)+(1-y)*np.log1p(-clipped))
        combos=np.asarray(labels)[y.astype(int)@(1<<np.arange(5))]
        part=pd.DataFrame(dict(combination=combos,record_bce=bce.mean(axis=1)))
        group=part.groupby('combination').record_bce.agg(['size','mean']).reset_index()
        groups.append(group.rename(columns={'size':'records','mean':'record_bce'}).assign(model=key))
        for sttc in (0,1):
            mask=y[:,4]==sttc;positive=mask&(y[:,1]==1)
            strata.append(dict(model=key,sttc=sttc,records=int(mask.sum()),
                patients=int(metadata.loc[f.index[mask]].patient_id.nunique()),hyp_positive=int(positive.sum()),
                hyp_auroc=roc_auc_score(y[mask,1],p[mask,1]),hyp_ap=average_precision_score(y[mask,1],p[mask,1]),
                positive_hyp_bce=float(bce[positive,1].mean())))
    pd.concat(groups).to_csv(out/'combination_errors.csv',index=False)
    pd.DataFrame(strata).to_csv(out/'hyp_sttc_strata.csv',index=False)
    hyp_pair_strata(frames).to_csv(out/'hyp_pair_strata.csv',index=False)
    paired=pd.read_csv(folder/'paired_deltas.csv').set_index('metric')
    robust=pd.read_csv(out/'robustness_paired_deltas.csv').set_index('metric')
    checks=dict(auroc_ci_above_zero=bool(paired.loc['macro_auroc','ci95_low']>0),
        ap_nonnegative=bool(paired.loc['macro_ap','delta']>=0),
        no_class_entire_ci_below_zero=bool((paired.loc[[c+'_auroc' for c in CLASSES],'ci95_high']>=0).all()),
        worst_offset_not_entirely_below_zero=bool(robust.loc['worst_offset_auroc','ci95_high']>=0))
    decision=dict(further_seed_candidate=all(checks.values()),checks=checks,
        validation_fold=8,seed=42,fold9_used=False,fold10_used=False)
    (out/'decision.json').write_text(json.dumps(decision,indent=2)+'\n')
    print(table[table.train_records>0].to_string(index=False));print(json.dumps(decision,indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint-dir',type=Path,required=True)
    args=parser.parse_args();analyze(args.checkpoint_dir.resolve())
