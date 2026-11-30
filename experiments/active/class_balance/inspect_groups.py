"""Describe training label combinations and fixed fold-8 JS errors before reweighting."""
import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score

sys.path.insert(0,str(Path(__file__).resolve().parents[3]))
from ecg.beat.cache import ROOT, CLASSES, read_metadata
from ecg.beat.analysis import load_exports
from ecg.beat.summarize_study import checkpoint_stem, validate_run


def inspect(folder,data_dir,output):
    metadata,frame,y=read_metadata(data_dir)
    labels=lambda a:['+'.join(np.asarray(CLASSES)[row.astype(bool)]) for row in a]
    train=frame.strat_fold.lt(8).to_numpy()
    counts=pd.Series(labels(y[train])).value_counts().rename_axis('combination').reset_index(name='train_records')
    assert counts.train_records.sum()==int(train.sum())
    rows,strata=[],[]
    for seed in (42,43,44):
        name='beat-avg-online'
        meta,_,_,frames,runs=load_exports(folder/f'seed{seed}',data_dir,{'control':checkpoint_stem(name,'ema',seed)},validation_fold=8)
        validate_run(runs['control'],name,'ema',seed)
        assert runs['control']['averaging']['validation_fold']==8
        f=frames['control'];target=f[['true_'+c for c in CLASSES]].to_numpy()
        p=np.clip(f[['p_'+c for c in CLASSES]].to_numpy(),1e-7,1-1e-7)
        bce=-(target*np.log(p)+(1-target)*np.log1p(-p))
        part=pd.DataFrame({'combination':labels(target),'record_bce':bce.mean(axis=1)})
        group=part.groupby('combination').record_bce.agg(['size','mean']).rename(columns={'size':'validation_records','mean':'mean_record_bce'})
        rows.append(group.reset_index().assign(seed=seed))
        for sttc in (0,1):
            mask=target[:,4]==sttc;positive=mask&(target[:,1]==1)
            strata.append(dict(seed=seed,sttc=sttc,records=int(mask.sum()),patients=int(meta.loc[f.index[mask]].patient_id.nunique()),
                hyp_positive=int(positive.sum()),hyp_auroc=roc_auc_score(target[mask,1],p[mask,1]),
                hyp_ap=average_precision_score(target[mask,1],p[mask,1]),positive_hyp_bce=float(bce[positive,1].mean())))
    groups=pd.concat(rows)
    summary=groups.groupby('combination').agg(validation_records=('validation_records','first'),
        mean_record_bce=('mean_record_bce','mean'),seed_sd=('mean_record_bce','std')).reset_index()
    summary=counts.merge(summary,on='combination',how='outer').sort_values('train_records',ascending=False)
    output.mkdir(parents=True,exist_ok=True)
    summary.to_csv(output/'combinations.csv',index=False)
    groups.to_csv(output/'combination_seeds.csv',index=False)
    pd.DataFrame(strata).to_csv(output/'hyp_sttc_strata.csv',index=False)
    print(summary.to_string(index=False));print(pd.DataFrame(strata).to_string(index=False))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint-dir',type=Path,required=True,help='Folder containing completed seed42/43/44 bundles')
    parser.add_argument('--data-dir',type=Path,default=ROOT/'data/ptb-xl/1.0.3')
    parser.add_argument('--output-dir',type=Path,default=ROOT/'outputs/active/class_balance')
    args=parser.parse_args();inspect(args.checkpoint_dir,args.data_dir,args.output_dir)
