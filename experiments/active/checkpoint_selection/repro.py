"""Aggregate three selection trajectories; resample common patients and seeds."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score,roc_auc_score
from tqdm.auto import tqdm

sys.path.insert(0,str(Path(__file__).resolve().parents[3]))
from ecg.beat.cache import ROOT,CLASSES,read_metadata
from ecg.beat.analysis import OFFSETS
from experiments.active.checkpoint_selection.run import SELECTORS
from experiments.active.checkpoint_selection.analyze import verify_history

METRICS=('macro_auroc','macro_ap','worst_offset_auroc')


def joint_bootstrap(y,p,patients,repetitions=1000):
    """p=[seed,selector,original+five offsets,record,class]; no prediction averaging."""
    p=np.asarray(p)
    if p.ndim!=5 or p.shape[1:]!=(3,6,*y.shape) or len(patients)!=len(y):
        raise ValueError('Unexpected paired prediction dimensions')
    _,groups=np.unique(patients,return_inverse=True)
    members=[np.flatnonzero(groups==i) for i in range(groups.max()+1)]
    def metrics(index):
        values=[]
        for seed in p:
            arms=[]
            for arm in seed:
                auc=[roc_auc_score(y[index],a[index],average='macro') for a in arm]
                arms.append([auc[0],average_precision_score(y[index],arm[0,index],average='macro'),min(auc[1:])])
            values.append(np.asarray(arms)[1:]-np.asarray(arms)[0])
        return np.asarray(values)
    estimate=metrics(np.arange(len(y))).mean(axis=0)
    rng=np.random.default_rng(42);samples=[]
    for _ in tqdm(range(repetitions),desc='Selection paired patients + seeds',mininterval=1):
        index=np.concatenate([members[i] for i in rng.integers(0,len(members),len(members))])
        if any(len(np.unique(y[index,k]))<2 for k in range(y.shape[1])):continue
        values=metrics(index)
        seeds=rng.integers(0,len(p),len(p))
        samples.append(values[seeds].mean(axis=0))
    if len(samples)<2:raise ValueError('Too few valid resamples')
    low,high=np.quantile(samples,[.025,.975],axis=0)
    return pd.DataFrame([dict(contrast=SELECTORS[a+1]+' minus bce',metric=m,delta=estimate[a,k],
        ci95_low=low[a,k],ci95_high=high[a,k],replicates=len(samples)) for a in range(2) for k,m in enumerate(METRICS)])


def summarize(reference,additional,output):
    metadata,frame,labels=read_metadata(ROOT/'data/ptb-xl/1.0.3')
    keep=frame.strat_fold.eq(8).to_numpy();expected=frame.index[keep].tolist();y=labels[keep]
    patients=metadata.loc[expected].patient_id.to_numpy()
    tables=ROOT/'experiments/active/checkpoint_selection/tables'
    predictions=[];rows=[];class_rows=[];hashes=[];reference_run=None
    for seed in (42,43,44):
        folder=reference if seed==42 else additional
        audit_dir=tables if seed==42 else tables/f'seed{seed}'
        checks={r['selector']:r for r in json.loads((audit_dir/'verification.json').read_text())['checks']}
        arms=[];within=None
        for selector in SELECTORS:
            stem=f'selection_{selector}_seed{seed}'
            checkpoint=folder/(stem+'.pt')
            assert hashlib.sha256(checkpoint.read_bytes()).hexdigest()==checks[selector]['checkpoint_sha256']
            run=json.loads((folder/(stem+'_validation')/'run.json').read_text());verify_history(run)
            assert run['seed']==seed and run['selector']==selector
            if within is None:within=run
            for key in ('history','initial_state_sha256','final_state_sha256','training_seconds'):
                assert run[key]==within[key]
            if reference_run is None:reference_run=run
            for key in ('normalization','splits','qrs_cache_sha256','qrs_manifest','precision','device','torch_version','num_workers'):
                assert run[key]==reference_run[key]
            f=pd.read_csv(folder/(stem+'_validation')/'validation_predictions.csv')
            assert f.ecg_id.tolist()==expected and np.array_equal(f[['true_'+c for c in CLASSES]],y)
            conditions=[f[['p_'+c for c in CLASSES]].to_numpy()]
            counts=None
            for offset in OFFSETS:
                f=pd.read_csv(folder/(stem+'_alignment')/f'offset_{offset:+d}ms.csv')
                assert f.ecg_id.tolist()==expected and np.array_equal(f[['true_'+c for c in CLASSES]],y)
                if counts is not None:assert counts==f.n_beats.tolist()
                counts=f.n_beats.tolist();conditions.append(f[['p_'+c for c in CLASSES]].to_numpy())
            arms.append(np.stack(conditions))
            auc=[roc_auc_score(y,p,average='macro') for p in conditions]
            rows.append(dict(seed=seed,selector=selector,selected_epoch=run['best_epoch'],
                epochs=len(run['history']),training_seconds=run['training_seconds'],
                macro_auroc=auc[0],macro_ap=average_precision_score(y,conditions[0],average='macro'),
                worst_offset_auroc=min(auc[1:]),fmax=run['validation']['fmax']))
        hashes.append(within['initial_state_sha256']);predictions.append(np.stack(arms))
        class_rows.append(pd.read_csv(audit_dir/'per_class.csv').assign(seed=seed))
    assert len(set(hashes))==3
    output.mkdir(parents=True,exist_ok=True)
    table=pd.DataFrame(rows);table.to_csv(output/'per_seed.csv',index=False)
    table.groupby('selector')[[*METRICS,'fmax']].agg(['mean','std']).to_csv(output/'model_summary.csv')
    deltas=[]
    for seed in (42,43,44):
        part=table.query('seed==@seed').set_index('selector')
        for selector in SELECTORS[1:]:
            deltas.append(dict(seed=seed,contrast=selector+' minus bce',
                **{m:part.loc[selector,m]-part.loc['bce',m] for m in (*METRICS,'fmax')}))
    delta=pd.DataFrame(deltas);delta.to_csv(output/'per_seed_deltas.csv',index=False)
    summaries=[]
    for contrast,group in delta.groupby('contrast'):
        for metric in (*METRICS,'fmax'):
            summaries.append(dict(contrast=contrast,metric=metric,mean_delta=group[metric].mean(),
                min_delta=group[metric].min(),max_delta=group[metric].max(),positive_seeds=int((group[metric]>0).sum()),
                new_seeds_mean_delta=group.loc[group.seed.ne(42),metric].mean()))
    pd.DataFrame(summaries).to_csv(output/'delta_summary.csv',index=False)
    pd.concat(class_rows).to_csv(output/'per_class.csv',index=False)
    intervals=joint_bootstrap(y,np.stack(predictions),patients);intervals.to_csv(output/'bootstrap.csv',index=False)
    (output/'verification.json').write_text(json.dumps(dict(seeds=[42,43,44],records=len(y),patients=len(np.unique(patients)),
        shared_within_seed_trajectory=True,distinct_initializations=True,original_primary='auroc minus bce',
        references=[str(reference),str(additional)],training_seconds=float(table.query("selector=='bce'").training_seconds.sum()),
        interpretation='Per-seed mean effects, no ensemble; seed42 motivated follow-up; exploratory intervals.'),indent=2))
    print(table.to_string(index=False));print(intervals.to_string(index=False))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reference-dir',type=Path,required=True)
    parser.add_argument('--additional-dir',type=Path,required=True)
    parser.add_argument('--output-dir',type=Path,default=ROOT/'experiments/active/checkpoint_selection/repro_tables')
    args=parser.parse_args();summarize(args.reference_dir,args.additional_dir,args.output_dir)
